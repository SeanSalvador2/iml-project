import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from evaluation import evaluate


class EvaluationTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.labels = ["rock", "folk", "pop"]
        self.test = pd.DataFrame({
            "artist_id": [9, 7, 9, 7, 9, 5],
            "genre": ["rock", "folk", "rock", "folk", "rock", "pop"],
        }, index=[30, 20, 40, 50, 60, 10])
        self.pred = {"rbf": np.array(["rock", "rock", "folk", "folk", "rock", "folk"]),
                     "combined": np.array(["folk", "folk", "rock", "folk", "rock", "pop"])}

    def test_track_order_counts_and_rates(self):
        evaluate(self.test, self.pred, self.labels, self.out, draws=50)
        saved = pd.read_csv(self.out / "predictions.csv", index_col="track_id")
        np.testing.assert_array_equal(saved.index, self.test.index)
        np.testing.assert_array_equal(saved.rbf, self.pred["rbf"])
        cm = pd.read_csv(self.out / "confusion_rbf.csv", index_col="true_genre")
        np.testing.assert_array_equal(cm, [[2, 1, 0], [1, 1, 0], [0, 1, 0]])
        rates = pd.read_csv(self.out / "confusion_normalized_rbf.csv", index_col=0)
        np.testing.assert_allclose(rates.sum(axis=1), 1)
        errors = pd.read_csv(self.out / "per_genre.csv").set_index(["model", "genre"])
        folk = errors.loc["rbf", "folk"]
        np.testing.assert_array_equal(folk[["tp", "fp", "tn", "fn"]], [1, 2, 2, 1])
        self.assertAlmostEqual(folk.fpr, 2 / 4)
        self.assertAlmostEqual(folk.precision, 1 / 3)
        self.assertAlmostEqual(folk.fnr, 1 / 2)
        self.assertEqual(errors.loc[("rbf", "pop"), "f1"], 0)

    def test_paired_intervals_against_literal_artist_resampling(self):
        evaluate(self.test, self.pred, self.labels, self.out, draws=50, seed=10)
        metrics = pd.read_csv(self.out / "metrics.csv").set_index("model")
        paired = pd.read_csv(self.out / "paired.csv").iloc[0]
        counts = np.random.default_rng(10).multinomial(3, [1 / 3] * 3, size=50)
        ids = self.test.artist_id.to_numpy()
        indices = [np.arange(len(ids))]
        for row in counts:
            picked = np.repeat(np.unique(ids), row)
            indices.append(np.concatenate([np.flatnonzero(ids == a) for a in picked]))
        truth = self.test.genre.to_numpy()
        for metric, scorer in [("accuracy", accuracy_score),
                               ("macro_f1", lambda y, p: f1_score(
                                   y, p, labels=self.labels, average="macro", zero_division=0))]:
            scores = {name: np.array([scorer(truth[i], p[i]) for i in indices])
                      for name, p in self.pred.items()}
            for actual, expected in [(metrics.loc["rbf"], scores["rbf"]),
                                     (paired, scores["rbf"] - scores["combined"])]:
                self.assertAlmostEqual(actual[metric], expected[0])
                np.testing.assert_allclose(actual[[metric + "_lo", metric + "_hi"]].astype(float),
                                           np.percentile(expected[1:], [2.5, 97.5]), atol=1e-12)

    def test_reject_unknown_predictions_and_duplicate_tracks(self):
        self.pred["combined"][0] = "bad"
        with self.assertRaisesRegex(ValueError, "genre"):
            evaluate(self.test, self.pred, self.labels, self.out)
        with self.assertRaisesRegex(ValueError, "track ID"):
            evaluate(self.test.iloc[[1, 1]], self.pred, self.labels, self.out)


if __name__ == "__main__":
    unittest.main()
