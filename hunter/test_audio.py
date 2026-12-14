"""Synthetic signal checks for the lightweight spectrogram cache."""

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import numpy as np
import pandas as pd
import soundfile as sf

from audio import BAD_SMALL, SR, build, decode, logmel


class AudioTest(unittest.TestCase):
    def test_stereo_inversion_does_not_erase_audio(self):
        signal = np.sin(np.arange(1000)).astype(np.float32)
        raw = BytesIO()
        sf.write(raw, np.column_stack((signal, -signal)), SR, format="WAV", subtype="FLOAT")
        mono, _ = decode(raw.getvalue())
        np.testing.assert_array_equal(mono, signal)

    def test_tones_and_padding(self):
        rate = 24000
        t = np.arange(13 * rate) / rate
        clip = np.r_[np.sin(2 * np.pi * 250 * t), np.sin(2 * np.pi * 2000 * t)]
        mel = logmel(clip.astype(np.float32), rate)
        self.assertEqual(mel.shape, (64, 300))
        self.assertEqual(mel.dtype, np.float16)
        self.assertLess(mel[:, 60].argmax(), mel[:, 190].argmax())
        self.assertTrue(np.all(mel[:, 270:] == -80))
        self.assertEqual(mel.max(), 0)
        with self.assertRaisesRegex(ValueError, "shorter"):
            logmel(clip[:rate], rate)

    def test_archive_order_and_explicit_skips(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            tracks = pd.DataFrame({
                ("set", "subset"): ["small"] * 5 + ["medium"],
                ("set", "split"): ["training"] * 3 + ["validation", "test", "test"],
                ("track", "genre_top"): ["Rock", "Pop", "Pop", "Folk", "Pop", "Rock"]
            }, index=pd.Index([7, BAD_SMALL[0], 3, 9, 2, 8], name="track_id"))
            tracks.to_csv(root / "tracks.csv")
            # Use lossless WAV bytes under the expected names so no MP3 codec is required.
            raw = BytesIO()
            sf.write(raw, np.zeros((30 * SR, 2)), SR, format="WAV")
            with ZipFile(root / "audio.zip", "w") as z:
                for tid in [2, 7, 9]:
                    z.writestr(f"fma_small/000/{tid:06d}.mp3", raw.getvalue())
            build(root, root / "audio.zip", root, 1)
            for split, tid in [("training", 7), ("validation", 9), ("test", 2)]:
                index = pd.read_csv(root / f"{split}_y.csv")
                self.assertEqual(index.track_id.tolist(), [tid])
                self.assertEqual(index.genre.tolist(), [tracks.loc[tid, ("track", "genre_top")]])
                self.assertEqual(np.load(root / f"{split}_X.npy").shape, (1, 64, 300))
            skips = pd.read_csv(root / "skipped.csv")
            self.assertEqual(skips.reason.tolist(), ["BAD_SMALL", "missing MP3"])
