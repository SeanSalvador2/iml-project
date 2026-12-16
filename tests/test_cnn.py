"""Small checks of the spectrogram, seed and track contracts, with no FMA download."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cnn import SEEDS, clip_probabilities, load_runs, read_cache
from fma import GENRES, SPLITS
from make_melspecs import N_FRAMES, N_MELS, SR, logmel


class CNNTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.meta = pd.DataFrame({"genre": GENRES * 3, "artist_id": range(24),
                                  "split": np.repeat(SPLITS, 8)}, index=pd.Index(range(24), name="track_id"))

    def test_missing_and_short_audio(self):
        path = self.root / "fake.mp3"
        with self.assertRaises(FileNotFoundError):
            logmel(path)
        path.touch()
        with patch("librosa.load", return_value=(np.ones(SR), SR)):
            with self.assertRaisesRegex(ValueError, "shorter"):
                logmel(path)

    def test_cache_checks(self):
        pd.DataFrame(columns=["track_id", "split"]).to_csv(self.root / "skipped.csv", index=False)
        for s in SPLITS:
            labels = self.meta.loc[self.meta.split == s, ["genre", "artist_id"]]
            labels.to_csv(self.root / f"{s}_y.csv")
            clips = np.zeros((8, N_MELS, N_FRAMES), dtype=np.float16)
            clips[:, 0, 0] = labels.index
            np.save(self.root / f"{s}_X.npy", clips)
        _, y, ids = read_cache(self.root, self.meta)
        np.testing.assert_array_equal(y["test"], range(8))
        np.testing.assert_array_equal(ids["test"], range(16, 24))
        leak = self.meta.copy()
        leak.loc[16, "artist_id"] = 0
        with self.assertRaisesRegex(ValueError, "multiple splits"):
            read_cache(self.root, leak)
        labels.iloc[::-1].to_csv(self.root / "test_y.csv")
        with self.assertRaisesRegex(ValueError, "order"):
            read_cache(self.root, self.meta)
        labels.to_csv(self.root / "test_y.csv")
        for value, reason in ((np.nan, "Nonfinite"), (0, "across splits")):
            clips[0, 0, 0] = value
            np.save(self.root / "test_X.npy", clips)
            with self.assertRaisesRegex(ValueError, reason):
                read_cache(self.root, self.meta)

    def test_average_probabilities_per_crop(self):
        scores = np.zeros((1, 10, 8), dtype=np.float32)
        scores[0, 0, 0] = 1000
        p = clip_probabilities(scores, 1)
        self.assertAlmostEqual(p[0, 0], (1 + 9 / 8) / 10, places=6)
        with self.assertRaises(ValueError):
            clip_probabilities(scores[:, :9], 1)
        scores[0, 0, 0] = np.inf
        with self.assertRaises(ValueError):
            clip_probabilities(scores, 1)

    def test_runs_require_complete_seeds_matching_history_and_ids(self):
        marker = self.root / "complete.json"
        settings = dict(complete=True, epochs=1, width=32, seeds=SEEDS)
        marker.write_text(json.dumps(settings))
        for seed in SEEDS:
            path = self.root / f"seed{seed}"
            path.mkdir()
            pd.DataFrame({"epoch": [1], "train_loss": [2.1], "val_acc": [1/8]}).to_csv(
                path / "history.csv", index=False)
            for split in ("validation", "test"):
                ids = self.meta.index[self.meta.split == split]
                np.save(path / f"{split}_track_id.npy", ids)
                np.save(path / f"{split}_crop_logits.npy", np.zeros((8, 10, 8), dtype=np.float32))
        self.assertEqual(list(load_runs(self.root, self.meta, epochs=1)), SEEDS)
        for change in (dict(complete=False), dict(seeds=[0])):
            marker.write_text(json.dumps(settings | change))
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                load_runs(self.root, self.meta, epochs=1)
        marker.write_text(json.dumps(settings))
        np.save(path / "test_track_id.npy", np.repeat(ids[0], len(ids)))
        with self.assertRaisesRegex(ValueError, "IDs"):
            load_runs(self.root, self.meta, epochs=1)
        (path / "test_track_id.npy").unlink()
        with self.assertRaises(FileNotFoundError):
            load_runs(self.root, self.meta, epochs=1)
