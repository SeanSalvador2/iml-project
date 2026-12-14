"""Audit the recorded results independently, with no access to FMA needed."""
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


class ReferenceTest(unittest.TestCase):
    def test_snapshot(self):
        path = Path(__file__).resolve().parent / "reference/test"
        table = pd.read_csv(path / "predictions.csv", index_col="track_id")
        metrics = pd.read_csv(path / "metrics.csv", index_col="model")
        errors = pd.read_csv(path / "per_genre.csv").set_index(["model", "genre"])
        self.assertEqual((len(table), table.index.nunique(), table.artist_id.nunique()), (800, 800, 202))
        self.assertEqual(table.genre.value_counts().tolist(), [100] * 8)
        self.assertEqual(set(metrics.index), set(table) - {"artist_id", "genre"})
        labels = sorted(table.genre.unique())
        for name, row in metrics.iterrows():
            pred = table[name]
            self.assertAlmostEqual(row.accuracy, accuracy_score(table.genre, pred))
            self.assertAlmostEqual(row.macro_f1, f1_score(table.genre, pred, average="macro"))
            cm = confusion_matrix(table.genre, pred, labels=labels)
            actual = errors.loc[name].loc[labels]
            np.testing.assert_array_equal(actual.tp, cm.diagonal())
            np.testing.assert_allclose(actual.fpr, (cm.sum(0) - cm.diagonal()) / 700)
            np.testing.assert_allclose(actual.fnr, 1 - cm.diagonal() / 100)
            if name == "rbf":
                np.testing.assert_array_equal(pd.read_csv(path / "confusion_rbf.csv", index_col=0), cm)
