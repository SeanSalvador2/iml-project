import unittest

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.preprocessing import QuantileTransformer

from extra_fma import classify, cohorts


class ExpansionTest(unittest.TestCase):
    def test_sequential_exclusions_and_fixed_extra_tracks(self):
        frame = pd.DataFrame({
            "subset": ["small"] * 5 + ["large"] * 6,
            "split": ["training", "training", "validation", "validation", "test"] + ["training"] * 6,
            "artist": [1, 2, 3, 4, 5, 3, 6, 7, 8, 9, 10],
            "album": [1, 3, 3, 4, 4, 3, 4, -1, 8, 9, 10],
            "finite": [True] * 8 + [False, True, True],
            "fingerprint": list(range(9)) + [2, 10],
        })
        train, dev, extra, audit = cohorts(frame)
        np.testing.assert_array_equal(np.flatnonzero(train), [0])
        np.testing.assert_array_equal(np.flatnonzero(dev), [0, 1, 2])
        np.testing.assert_array_equal(np.flatnonzero(extra), [10])
        np.testing.assert_array_equal(audit.iloc[-1, 1:].values, [6, 1, 1, 1, 1, 1, 1])
        frame.loc[7, "split"] = "validation"
        with self.assertRaisesRegex(ValueError, "training"):
            cohorts(frame)

    def test_full_landmarks_match_kernel_ridge(self):
        rng = np.random.default_rng(42)
        x, query = rng.normal(size=(12, 6)), rng.normal(size=(3, 6))
        classes = np.array(["a", "b", "c"])
        y = np.tile(classes, 4)
        probs = classify(x.copy(), y, query.copy(), classes, per_class=4)
        normalize = QuantileTransformer(n_quantiles=len(x), output_distribution="normal",
                                        subsample=len(x))
        a = np.clip(normalize.fit_transform(x), -3, 3)
        b = np.clip(normalize.transform(query), -3, 3)
        target = (y[:, None] == classes) - 1 / len(classes)
        scores = []
        for scale in [0.35, 1.0]:
            gram = rbf_kernel(a, gamma=scale / a.shape[1])
            coeff = np.linalg.solve(gram + 0.3 * np.eye(len(x)), target)
            scores.append(rbf_kernel(b, a, gamma=scale / a.shape[1]) @ coeff)
        np.testing.assert_allclose(probs, softmax(5 * np.mean(scores, axis=0), axis=1), atol=2e-5)
        np.testing.assert_allclose(probs.sum(axis=1), 1)
