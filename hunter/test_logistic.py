"""Checks against an independent optimizer and split-specific preprocessing."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from packaging.version import Version
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression

from logistic import export_coefficients, fit_l1, run


class TestL1(unittest.TestCase):
    def test_class_contrasts_are_invariant_to_a_common_logit_shift(self):
        coefficients = pd.DataFrame({"genre": ["a", "b", "c"], "feature": "mfcc",
                                     "statistic": "mean", "number": "01", "coefficient": [2, -1, 0]})
        with tempfile.TemporaryDirectory() as tmp:
            for shift in (0, 5):
                table = coefficients.assign(coefficient=coefficients.coefficient + shift)
                export_coefficients(table, Path(tmp))
                np.testing.assert_allclose(table.vs_rest_mean, [2.5, -2, -0.5])

    def test_matches_saga_probabilities(self):
        rng = np.random.default_rng(3650)
        x = rng.normal(size=(180, 10))
        y = (x[:, :3] + rng.normal(size=(180, 3)) + [0.7, 0, -0.4]).argmax(axis=1)
        X = np.column_stack((x, np.ones(len(x))))
        w, info = fit_l1(X, np.eye(3)[y], C=0.25, tol=1e-9)
        # sklearn <1.8 requires penalty='l1', newer versions use l1_ratio.
        penalty = ({"penalty": "l1"} if Version(sklearn.__version__) < Version("1.8")
                   else {"l1_ratio": 1.0})
        model = LogisticRegression(solver="saga", C=0.25, random_state=0, max_iter=5000,
                                   tol=1e-10, **penalty).fit(x, y)
        self.assertLessEqual(info["max_kkt"], 1e-9)
        self.assertLess(info["n_nonzero_coefs"], 30)
        np.testing.assert_allclose(softmax(X @ w, axis=1), model.predict_proba(x), atol=1e-6)

    def test_test_data_cannot_influence_model(self):
        tracks = pd.DataFrame({"split": ["training"] * 36 + ["validation"] * 9 + ["test"] * 6,
                               "genre": ["a", "b", "c"] * 17})
        columns = pd.MultiIndex.from_tuples([("mfcc", "mean", "01"), ("zcr", "max", "01")])
        features = pd.DataFrame(np.random.default_rng(42).normal(size=(51, 2)), columns=columns)
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            run(tracks, features, a, [2, 0.01])
            features.loc[tracks.split == "test"] *= 1000
            tracks.loc[tracks.split == "test", "genre"] = "unseen"
            run(tracks, features, b, [2, 0.01])
            for file in ("path.csv", "refit.csv", "coefficients.csv", "importance.csv"):
                self.assertEqual((a / file).read_bytes(), (b / file).read_bytes())
            self.assertEqual(pd.read_csv(a / "predictions.csv").track_id.tolist(), list(range(45, 51)))
