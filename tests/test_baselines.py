"""Small independent checks of the two descriptor models and the recorded run."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import fma
from sparse_logistic import fit_l1, SparseLogistic
from stats import artist_bootstrap, paired_difference


class BaselineTests(unittest.TestCase):
    def test_soft_thresholding_against_saga(self):
        rng = np.random.default_rng(3650)
        x = rng.normal(size=(180, 10))
        y = (x[:, :3] + rng.normal(size=(180, 3)) + [0.7, 0, -0.4]).argmax(axis=1)
        X = np.column_stack((x, np.ones(len(x))))
        w, info = fit_l1(X, np.eye(3)[y], C=0.25, tol=1e-9)
        model = LogisticRegression(solver="saga", l1_ratio=1.0, C=0.25, random_state=0,
                                   max_iter=5000, tol=1e-10).fit(x, y)
        self.assertLessEqual(info["max_kkt"], 1e-9)
        self.assertLess(info["n_nonzero_coefs"], 30)
        np.testing.assert_allclose(softmax(X @ w, axis=1), model.predict_proba(x), atol=1e-6)
        np.testing.assert_array_equal(SparseLogistic().fit(x, y, 0.25).predict(x), model.predict(x))

    def test_grid_and_direct_svm_agree(self):
        x = np.random.default_rng(3).normal(size=(60, 8))
        train, val, y = x[:48], x[48:], np.arange(48) % 3
        gamma = 0.25 / x.shape[1]
        svm = SVC(C=10, gamma=gamma).fit(train, y)
        grid = SVC(C=10, kernel="precomputed").fit(rbf_kernel(train, gamma=gamma), y)
        np.testing.assert_array_equal(svm.predict(val), grid.predict(rbf_kernel(val, train, gamma=gamma)))

    def test_splits_and_scaling(self):
        m = pd.DataFrame({"genre": fma.GENRES * 3, "artist_id": range(24),
                          "split": np.repeat(fma.SPLITS, 8)})
        fma.validate_meta(m)
        x = pd.DataFrame({"a": range(24), "b": np.arange(24)**2}, dtype=float)
        before = fma.split_xy(m, x)
        x.iloc[8:] += 1e6
        after = fma.split_xy(m, x)
        np.testing.assert_array_equal(before["training"]["X"], after["training"]["X"])
        with self.assertRaises(ValueError):
            fma.split_xy(m, x.iloc[::-1])
        m.loc[8, "artist_id"] = 0
        with self.assertRaisesRegex(ValueError, "artist"):
            fma.validate_meta(m)

    def test_prediction_alignment(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(fma, "RESULTS", tmp):
            path = fma.out_path("predictions", "p.csv")
            p = pd.DataFrame({"track_id": [10, 9], "pred": ["Folk", "Pop"]})
            p.to_csv(path, index=False)
            self.assertEqual(fma.load_predictions("p.csv", [9, 10]).tolist(), ["Pop", "Folk"])
            for invalid in [p.iloc[:1], p.assign(track_id=[10, 10]), p.assign(pred=["Folk", "Unknown"])]:
                invalid.to_csv(path, index=False)
                with self.assertRaises(ValueError):
                    fma.load_predictions("p.csv", [9, 10])


class RecordedRunTests(unittest.TestCase):
    def test_validation_choices(self):
        ref = ROOT / "reference"
        settings = json.loads((ref / "chosen_settings.json").read_text())
        path = pd.read_csv(ref / "02_l1_path.csv")
        self.assertAlmostEqual(path.loc[path["validation accuracy"].idxmax(), "C"], settings["l1_C"])
        grid = pd.read_csv(ref / "02_svm_grid.csv", index_col=0)
        i, j = np.unravel_index(grid.to_numpy().argmax(), grid.shape)
        self.assertEqual(grid.index[i], settings["svm_C"])
        self.assertEqual(float(grid.columns[j]), settings["svm_gamma_times_p"])

    def test_saved_predictions_and_artist_intervals(self):
        ref = ROOT / "reference"
        x = pd.read_csv(ref / "02_test_predictions.csv", index_col="track_id")
        self.assertEqual(len(x), 800)
        self.assertTrue(x.index.is_unique)
        self.assertEqual(x.artist_id.nunique(), 202)
        self.assertEqual(x.genre.value_counts().to_dict(), dict.fromkeys(fma.GENRES, 100))
        table = pd.read_csv(ref / "02_test_accuracy.csv", index_col="model")
        for name in table.index:
            self.assertTrue(x[name].isin(fma.GENRES).all())
            np.testing.assert_allclose(artist_bootstrap(x[name] == x.genre, x.artist_id), table.loc[name])
        paired = paired_difference(x["RBF SVM"] == x.genre, x["L1 logistic regression"] == x.genre, x.artist_id)
        np.testing.assert_allclose(paired, pd.read_csv(ref / "02_paired.csv", index_col=0).iloc[0])
        sensitivity = pd.read_csv(ref / "03_test_artist_sensitivity.csv")
        kept = x.artist_id != x.artist_id.value_counts().idxmax()
        self.assertEqual(kept.sum(), sensitivity.clips.iloc[1])
        self.assertAlmostEqual((x["RBF SVM"] == x.genre)[kept].mean(), sensitivity.accuracy.iloc[1])
