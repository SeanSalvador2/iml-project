from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
import torch

from compare import align, audit, notebook_predictions
from evaluation import evaluate
from spectrogram import ClipNet, infer, run


class CompareTest(unittest.TestCase):
    def test_strict_id_join_and_notebook(self):
        test = pd.DataFrame({"genre": ["folk", "rock"]}, index=[10, 20])
        with self.assertRaises(ValueError):
            align(test.iloc[[0, 0]], test)
        with self.assertRaises(ValueError):
            align(test.iloc[:1], test)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "pred.npz"
            np.savez(path, classes=["folk", "rock"], test=np.eye(2), test_ids=[20, 10], y_test=[1, 0])
            np.testing.assert_array_equal(notebook_predictions(path, test), ["rock", "folk"])
            test.index = [20, 10]
            with self.assertRaisesRegex(ValueError, "labels"):
                notebook_predictions(path, test)

    def test_artist_weights_and_matched_contrast(self):
        test = pd.DataFrame({"genre": ["a", "a", "b", "b"], "artist_id": [1, 1, 1, 2]})
        pred = {"rbf": ["a", "a", "b", "a"], "matched": ["b", "b", "a", "a"],
                "hybrid": ["a", "a", "b", "b"]}
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            evaluate(test, pred, ["a", "b"], path, draws=25)
            audit(test, pred, path)
            pair = pd.read_csv(path / "paired.csv").iloc[-1]
            self.assertEqual((pair.reference, pair.alternative), ("hybrid", "matched"))
            self.assertEqual(pair.accuracy_lo, 1)
            sens = pd.read_csv(path / "artist_sensitivity.csv").iloc[0]
            self.assertEqual((sens.artist_accuracy, sens.track_accuracy), (0.5, 0.75))

    def test_window_averaging_and_refit(self):
        torch.set_num_threads(1)
        model = ClipNet(2)
        x = torch.rand(6, 64, 300)
        p, h = infer(model, x, 0, 1)
        self.assertEqual(h.shape, (6, 192))
        np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
        np.testing.assert_allclose(infer(model, x.roll(100, 2), 0, 1)[0], p, atol=1e-6)
        data = {}
        for i, key in enumerate(["training", "validation", "test"]):
            index = pd.Index([2 * i, 2 * i + 1], name="track_id")
            data[key] = x[i * 2:i * 2 + 2], pd.DataFrame({"genre": ["a", "b"]}, index=index)
        with TemporaryDirectory() as tmp:
            run(data, Path(tmp), epochs=1)
            with np.load(Path(tmp) / "embeddings.npz") as saved:
                np.testing.assert_array_equal(saved["track_id"], np.arange(6))
            saved = pd.read_csv(Path(tmp) / "predictions.csv")
            self.assertEqual(saved.track_id.tolist(), [4, 5])
