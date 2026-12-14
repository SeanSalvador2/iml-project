import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import polynomial_kernel, rbf_kernel
from sklearn.svm import SVC

import kernels
from dataset import load, validate


class KernelTest(unittest.TestCase):
    def test_precomputed_predictions_and_geometry(self):
        x = np.random.default_rng(7).normal(size=(45, 5))
        y = np.arange(30) % 3
        rbf = kernels.gram(x, 30, "rbf", 0.5)
        np.testing.assert_allclose(rbf, rbf_kernel(x, x[:30], gamma=0.1))
        np.testing.assert_array_equal(kernels.predict(rbf, y, 3),
                                      SVC(C=3, gamma=0.1).fit(x[:30], y).predict(x[30:]))
        np.testing.assert_allclose(kernels.gram(x, 30, "poly", 1),
                                   polynomial_kernel(x, x[:30], degree=2))
        groups = np.array(["a", "a", "a", "b", "b"])
        balanced = kernels.gram(x, 30, "balanced", 1, groups)
        expected = (rbf_kernel(x[:, :3], x[:30, :3]) + rbf_kernel(x[:, 3:], x[:30, 3:])) / 2
        np.testing.assert_allclose(balanced, expected)

    def test_fourier_unit_diagonal_and_nested_frequencies(self):
        x = np.random.default_rng(9).normal(size=(12, 4))
        z = kernels.fourier(x, 0.4, 32768, 0)
        np.testing.assert_allclose(z @ z.T, rbf_kernel(x, gamma=0.4), atol=0.025)
        np.testing.assert_allclose(kernels.fourier(x, 0.4, 8, 0),
                                   np.c_[z[:, :4], z[:, 16384:16388]] * 64)
        np.testing.assert_allclose(np.sum(z ** 2, axis=1), 1)
        with self.assertRaises(ValueError):
            kernels.fourier(x, 0.4, 7, 0)

    def test_split_and_ties(self):
        frame = pd.DataFrame(dict(val_acc=[0.5, 0.5, 0.5, 0.4], C=[3, 1, 1, 0.3],
                                  scale=[0.5, 1, 0.5, 0.125]))
        self.assertEqual(kernels.choose(frame).name, 2)
        tracks = pd.DataFrame(dict(genre=["a", "b"] * 3, artist_id=range(6),
                                   split=np.repeat(["training", "validation", "test"], 2)))
        validate(tracks)
        tracks.loc[5, "artist_id"] = 0
        with self.assertRaisesRegex(ValueError, "artist"):
            validate(tracks)

    def test_csv_alignment_and_test_isolation(self):
        rng = np.random.default_rng(11)
        idx = pd.Index(rng.permutation(36), name="track_id")
        tracks = pd.DataFrame({("set", "subset"): "small", ("artist", "id"): range(36),
                               ("track", "genre_top"): ["a", "b", "c"] * 12,
                               ("set", "split"): ["training"] * 24 + ["validation"] * 6
                               + ["test"] * 6}, index=idx)
        columns = pd.MultiIndex.from_tuples([("mfcc", "mean", "01"), ("zcr", "std", "01")])
        feats = pd.DataFrame(rng.normal(size=(36, 2)), index=idx, columns=columns)
        with TemporaryDirectory() as tmp, patch("dataset.FEATURE_GROUPS", {"mfcc": 1, "zcr": 2}), \
                patch.multiple(kernels, C_GRID=(1,), SCALES=(0.5,), DIMS=(8, 16), SEEDS=(0,)):
            path = Path(tmp)
            tracks.to_csv(path / "tracks.csv")
            feats.iloc[::-1].to_csv(path / "features.csv")
            meta, x = load(path)
            np.testing.assert_allclose(x, feats)
            kernels.run(meta, x, path / "a")
            x.loc[meta.split == "test"] += 1e4
            meta.loc[meta.split == "test", "genre"] = "unseen"
            kernels.run(meta, x, path / "b")
            for name in ("grid.csv", "fourier.csv", "ablation.csv"):
                self.assertEqual((path / "a" / name).read_bytes(), (path / "b" / name).read_bytes())
