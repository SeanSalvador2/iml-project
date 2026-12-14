"""Checks on the matched SVM comparison and the two CNN fitting stages."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import SVC
import torch

from dataset import SPLITS, validate
from kernels import compare, embeddings, kernel, select
from spectrogram import duplicate_report, run


class CourseTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.rng = np.random.default_rng(3650)
        self.ids = pd.Index(range(12))
        self.train, self.val = self.ids[:8], self.ids[8:]
        self.features = pd.DataFrame(self.rng.normal(size=(12, 5)))
        self.hidden = pd.DataFrame(self.rng.normal(size=(12, 3)))
        self.labels = pd.DataFrame({"genre": ["a", "b"] * 6})

    def test_kernel_scale_and_training_only_standardization(self):
        a, (scaler, _, gamma) = kernel(self.features, self.train, self.val)
        self.assertAlmostEqual(gamma, 0.1)
        np.testing.assert_allclose(scaler.mean_, self.features.loc[self.train].mean())
        changed = self.features.copy()
        changed.loc[self.val] *= 1000
        b, _ = kernel(changed, self.train, self.val)
        np.testing.assert_allclose(a[:8], b[:8])
        self.assertFalse(np.allclose(a[8:], b[8:]))

    def test_equal_kernel_average_and_common_penalty(self):
        a, _ = kernel(self.features, self.train, self.val)
        b, _ = kernel(self.hidden, self.train, self.val)
        k = (a + b) / 2
        np.testing.assert_allclose(k[:8].diagonal(), 1)
        self.assertGreaterEqual(np.linalg.eigvalsh(k[:8]).min(), -1e-10)
        c = select(self.features, self.hidden, self.labels.iloc[:8], self.labels.iloc[8:], self.root)
        grid = pd.read_csv(self.root / "kernel_grid.csv")
        self.assertEqual(c, grid.groupby("C").val_acc.mean().idxmax())
        self.assertEqual(grid.selected.sum(), 3)
        y = self.labels.genre.to_numpy()[:8]
        expected = SVC(C=c, kernel="precomputed").fit(k[:8], y).predict(k[8:])
        preds = {name: p for name, _, p in compare(a, b, y, [c])}
        np.testing.assert_array_equal(preds["combined"], expected)

    def test_cnn_selection_and_refit_have_distinct_data(self):
        old = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old)
        torch.set_num_threads(1)
        data = {s: (torch.tensor(self.rng.normal(size=(4, 64, 300)), dtype=torch.float32),
                    self.labels.iloc[4*i:4*i+4]) for i, s in enumerate(SPLITS)}
        run(data, self.root, epochs=1)
        dev = embeddings(self.root / "selection.npz", self.train[::-1])
        self.assertTrue(dev.index.equals(self.train[::-1]))
        full = embeddings(self.root / "refit.npz", self.ids)
        self.assertEqual(full.shape, (12, 192))
        self.assertFalse(np.allclose(dev, full.loc[dev.index]))
        with self.assertRaisesRegex(ValueError, "track IDs"):
            embeddings(self.root / "refit.npz", self.train)
        data["test"][0][0] = data["training"][0][0]
        with self.assertRaisesRegex(ValueError, "across splits"):
            duplicate_report(data)

    def test_reject_artist_overlap(self):
        tracks = self.labels.assign(artist_id=self.ids.to_numpy().copy(), split=np.repeat(SPLITS, 4))
        validate(tracks)
        tracks.loc[11, "artist_id"] = 1
        with self.assertRaisesRegex(ValueError, "artist"):
            validate(tracks)

    def test_reference_against_sklearn(self):
        root = Path(__file__).parent / "reference"
        test = pd.read_csv(root / "predictions.csv", index_col="track_id")
        self.assertEqual(test.index.nunique(), 800)
        self.assertEqual(test.artist_id.nunique(), 202)
        np.testing.assert_array_equal(test.genre.value_counts(), [100] * 8)
        for row in pd.read_csv(root / "metrics.csv").itertuples():
            p = test[row.model]
            self.assertAlmostEqual(accuracy_score(test.genre, p), row.accuracy)
            self.assertAlmostEqual(f1_score(test.genre, p, average="macro"), row.macro_f1)
