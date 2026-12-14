"""Checks for transfer learning, selection, secondary evaluation and recorded results."""
from io import BytesIO
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
import soundfile as sf

from evaluation import evaluate
from medium_check import holdout
from transfer import aligned, fit, infer, read_scores, representation, select, CANDIDATES
from transfer_audio import bands, patches


class TransferTest(unittest.TestCase):
    def test_audio_frontend(self):
        # Reference for the same random frames using Essentia TensorflowInputMusiCNN.
        x = np.random.default_rng(0).standard_normal((100, 512)).astype("f") * 0.1
        np.testing.assert_allclose(bands(x)[0, :5],
                                   [3.0252795, 2.4777534, 2.2044437, 2.398501, 2.5686984],
                                   atol=1e-4)
        raw = BytesIO()
        t = np.arange(30 * 16000) / 16000
        sf.write(raw, np.sin(2 * np.pi * np.where(t < 15, 250, 2000) * t), 16000, format="WAV")
        p = patches(raw.getvalue())
        self.assertEqual(p.shape, (15, 128, 96))
        self.assertLess(p[0].mean(0).argmax(), p[-1].mean(0).argmax())

    def test_training_center_and_head_sign(self):
        x = np.random.default_rng(0).normal(size=(18, 2960))
        x[:, 2560:] = np.abs(x[:, 2560:])
        z, center = representation(x, None)
        self.assertEqual(z.shape, x.shape)
        np.testing.assert_allclose((z[:, :1280] ** 2).sum(1), 0.6)
        np.testing.assert_allclose(representation(x[:1], center)[0], z[:1])
        y = np.repeat(["a", "b", "c"], 6)
        for j, label in enumerate(np.unique(y)):
            x[y == label, j] += 300
        models = fit(x, y, CANDIDATES)
        predictions = infer(models, x)
        for p in predictions.values():
            np.testing.assert_allclose(p.sum(1), 1)
            np.testing.assert_array_equal(models["classes"][p.argmax(1)], y)

    def test_alignment_and_wrong_class_order(self):
        ids = pd.Index([2, 1])
        np.testing.assert_array_equal(aligned(np.eye(2), [1, 2], ids), np.eye(2)[::-1])
        with self.assertRaises(ValueError):
            aligned(np.eye(2), [1, 1], ids)
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "scores.npz"
            np.savez(f, track_id=[1, 2], classes=["b", "a"], probs=np.eye(2))
            with self.assertRaisesRegex(ValueError, "Class order"):
                read_scores(f, ids, ["a", "b"])

    def test_validation_ties_prefer_unblended(self):
        val = pd.DataFrame(dict(genre=["a", "b"], artist=[2, 3]))
        p = {key: np.eye(2) for key in CANDIDATES}
        head, w, grid = select(p, np.eye(2), np.array(["a", "b"]), val)
        self.assertEqual(head, CANDIDATES[0])
        self.assertEqual(w, 0)
        self.assertEqual(grid.selected.sum(), 1)
        self.assertTrue((grid.criterion == 1).all())

    def test_disjoint_medium_holdout(self):
        frame = pd.DataFrame(dict(
            subset=["small", "large"] + ["medium"] * 5,
            split=["test", "training"] + ["test"] * 5,
            artist=[1, 2, 3, 1, 4, 5, 6], album=[7, 8, 9, 10, 8, 11, -1],
            finite=True, fingerprint=[11, 12, 13, 14, 15, 12, 16]))
        known, fresh = holdout(frame)
        self.assertEqual(known.index.tolist(), [0, 1])
        self.assertEqual(fresh.index.tolist(), [2])

    def test_frozen_predictions_and_paired_interval(self):
        ref = Path(__file__).parent / "reference"
        prior = pd.read_csv(ref / "test/predictions.csv", index_col="track_id")
        upgrade = ref / "upgrade"
        pred = pd.read_csv(upgrade / "frozen_predictions.csv", index_col="track_id")
        self.assertEqual(len(pred), 800)
        self.assertTrue(pred.index.equals(prior.index))
        saved = pd.read_csv(upgrade / "metrics.csv", index_col="model")
        for key in pred:
            self.assertAlmostEqual(saved.loc[key, "accuracy"], pred[key].eq(prior.genre).mean())
            self.assertAlmostEqual(saved.loc[key, "macro_f1"],
                                   f1_score(prior.genre, pred[key], average="macro"))
        with tempfile.TemporaryDirectory() as tmp:
            contrast = ("blend", "hybrid")
            evaluate(prior, dict(hybrid=prior.hybrid, blend=pred.blend),
                     sorted(prior.genre.unique()), Path(tmp), contrasts=[contrast])
            pairs = pd.read_csv(upgrade / "paired.csv", index_col=[0, 1])
            observed = pd.read_csv(Path(tmp) / "paired.csv", index_col=[0, 1])
            np.testing.assert_allclose(pairs.loc[contrast], observed.loc[contrast])

    def test_secondary_snapshot(self):
        ref = Path(__file__).parent / "reference"
        old = pd.read_csv(ref / "test/predictions.csv")
        folder = ref / "upgrade/medium"
        fresh = pd.read_csv(folder / "predictions.csv")
        self.assertEqual((fresh.track_id.nunique(), fresh.artist_id.nunique()), (741, 153))
        self.assertFalse(fresh.artist_id.isin(old.artist_id).any())
        self.assertFalse(fresh.track_id.isin(old.track_id).any())
        self.assertEqual(set(old.genre) - set(fresh.genre), {"Instrumental"})
        for row in pd.read_csv(folder / "metrics.csv").itertuples():
            self.assertAlmostEqual(row.accuracy, fresh.genre.eq(fresh[row.model]).mean())
