"""Small, synthetic checks for the artist audit. No downloads or audio required."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from stats import artist_bootstrap, biggest_artists, cv_predict, paired_difference


class ArtistTests(unittest.TestCase):
    def test_resample_whole_artists_and_keep_models_paired(self):
        artists = [1, 1, 1, 2]
        correct = [True, True, True, False]
        self.assertEqual(artist_bootstrap(correct, artists), (.75, 0, 1))
        self.assertEqual(paired_difference(correct, correct, artists), (0, 0, 0))
        with self.assertRaises(ValueError):
            artist_bootstrap(correct, [1, 1, 1, np.nan])

    def test_distinct_ids_with_same_name(self):
        meta = pd.DataFrame({"split": "test", "genre": "Folk", "artist": "Unknown",
                             "artist_id": [2, 1, 1, 1]})
        row = biggest_artists(meta).iloc[0]
        self.assertEqual((row.artists, row.artist_id, row["their share"]), (2, 1, .75))

    def test_fold_membership_and_local_scaling(self):
        artists = np.repeat(np.arange(20), 3)
        y = np.where(artists % 2, "Rock", "Pop")
        x = np.arange(len(y), dtype=float)[:, None] ** 2

        class Probe:
            def fit(self, X, y):
                np.testing.assert_allclose(X.mean(0), 0, atol=1e-12)
                np.testing.assert_allclose(X.std(0), 1)
                return self

            def predict(self, X):
                return X[:, 0]

        for groups in (None, artists):
            pred, folds = cv_predict(Probe, x, y, groups, return_folds=True)
            self.assertEqual(set(folds), {1, 2, 3, 4, 5})
            for fold in range(1, 6):
                mask = folds == fold
                a, b = x[~mask, 0], x[mask, 0]
                np.testing.assert_allclose(pred[mask].astype(float), (b - a.mean()) / a.std())
                if groups is not None:
                    self.assertFalse(set(artists[mask]) & set(artists[~mask]))
                else:
                    self.assertEqual((y[mask] == "Rock").sum(), 6)
                    self.assertTrue(set(artists[mask]) & set(artists[~mask]))
