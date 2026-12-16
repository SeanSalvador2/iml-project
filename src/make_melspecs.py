"""Decode the official FMA-small clips into a disk-backed log-mel array per split.

Run from the repository root, after extracting the metadata and audio archives:
python src/make_melspecs.py --meta-dir data/fma_metadata --audio-dir data/fma_small --out data/mels

Only the six known bad clips may be excluded. On any other failure, repair
the indicated audio file or decoder and rerun before starting the CNN.
"""
import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from fma import SPLITS, load_meta

SR, N_FFT, HOP, N_MELS, N_FRAMES = 22050, 2048, 512, 128, 1292


def audio_path(audio_dir, tid):
    name = f"{tid:06d}"
    return Path(audio_dir) / name[:3] / (name + ".mp3")


def logmel(path):
    """Use power relative to the clip's own peak and pad at its lowest dB value."""
    import librosa

    if not Path(path).is_file():
        raise FileNotFoundError(f"Missing audio file {path}")
    try:
        y, _ = librosa.load(path, sr=SR, mono=True, duration=30.0)
        if len(y) < SR * 25:
            raise ValueError("shorter than 25 seconds")
        if not np.any(y):
            # Exact stereo phase inversion can cancel the signal when mixed to mono.
            channels, _ = librosa.load(path, sr=SR, mono=False, duration=30.0)
            if channels.ndim == 2:
                y = channels[0]
        if not np.any(y) or not np.isfinite(y).all():
            raise ValueError("silent or nonfinite audio")
        power = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS)
        mel = librosa.power_to_db(power, ref=np.max).astype(np.float16)
        if not np.isfinite(mel).all():
            raise ValueError("nonfinite spectrogram")
        out = np.full((N_MELS, N_FRAMES), mel.min(), dtype=np.float16)
        out[:, :min(N_FRAMES, mel.shape[1])] = mel[:, :N_FRAMES]
        return out
    except Exception as exc:
        raise ValueError(f"Cannot process {path} ({exc})") from exc


def build(meta, audio_dir, out, workers):
    """Pool.imap preserves metadata order while workers decode different clips."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    # The old cache format also wrote this file last. Only an empty list of
    # skipped clips certifies that every expected row was written successfully.
    completed = out / "skipped.csv"
    completed.unlink(missing_ok=True)
    with Pool(workers) as pool:
        for split in SPLITS:
            labels = meta.loc[meta.split == split, ["genre", "artist_id"]]
            # A full training array takes about 2 GB. Write one spectrogram at a time.
            X = np.lib.format.open_memmap(out / f"{split}_X.npy", mode="w+", dtype=np.float16,
                                         shape=(len(labels), N_MELS, N_FRAMES))
            paths = [audio_path(audio_dir, tid) for tid in labels.index]
            for i, mel in enumerate(pool.imap(logmel, paths, chunksize=8)):
                X[i] = mel
            X.flush()
            del X
            labels.to_csv(out / f"{split}_y.csv", index_label="track_id")
            print(split, len(labels), "clips", flush=True)
    pd.DataFrame(columns=["track_id", "split"]).to_csv(completed, index=False)


def main():
    ap = argparse.ArgumentParser(description="Build the FMA-small log-mel cache for src/cnn.py")
    ap.add_argument("--meta-dir", required=True)
    ap.add_argument("--audio-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8, help="Parallel decoders. Reduce if memory is limited.")
    a = ap.parse_args()
    build(load_meta(a.meta_dir), a.audio_dir, a.out, a.workers)


if __name__ == "__main__":
    main()
