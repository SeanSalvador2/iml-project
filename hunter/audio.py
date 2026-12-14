"""Small log-mel cache for the CPU CNN. Read the original FMA ZIP in place."""

import argparse
from io import BytesIO
from multiprocessing import Pool
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.fft import rfft, rfftfreq
from scipy.signal import resample_poly, windows
from scipy.sparse import csr_matrix
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fma_data import BAD_SMALL, load_tracks

SR, FFT, HOP = 12000, 512, 240
BANDS, FRAMES, POOL = 64, 300, 5
WINDOW = windows.hann(FFT, sym=False).astype(np.float32)


def mel_bank():
    """Unit-sum triangular filters with edges evenly spaced in HTK mel."""
    edges = 700 * np.expm1(np.linspace(0, np.log1p((SR / 2) / 700), BANDS + 2))
    freq = rfftfreq(FFT, 1 / SR)
    edges = edges[:, None]
    up = (freq - edges[:-2]) / (edges[1:-1] - edges[:-2])
    down = (edges[2:] - freq) / (edges[2:] - edges[1:-1])
    bank = np.maximum(0, np.minimum(up, down))
    return csr_matrix((bank / bank.sum(axis=1, keepdims=True)).astype(np.float32))


MEL = mel_bank()


def decode(raw):
    """Decode up to 30 s of mono audio. FFmpeg is optional for unsupported MP3s."""
    try:
        with sf.SoundFile(BytesIO(raw)) as src:
            y = src.read(30 * src.samplerate, dtype="float32", always_2d=True)
            mono = (y[:, 0] + y[:, 1]) * 0.5 if src.channels == 2 else y.mean(axis=1)
            # Exact phase inversion can cancel an entire recording (FMA 107535).
            if src.channels == 2 and not np.any(mono):
                mono = y[:, 0]
            return mono, src.samplerate
    except RuntimeError:
        if not shutil.which("ffmpeg"):
            raise
        result = subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-f", "mp3", "-i", "pipe:0", "-t", "30",
             "-ac", "1", "-ar", str(SR), "-f", "f32le", "pipe:1"],
            input=raw, capture_output=True, check=True, timeout=30,
        )
        return np.frombuffer(result.stdout, dtype="<f4"), SR


def logmel(y, rate):
    """Return 64 by 300 float16 dB relative to the peak, clipped at -80 dB."""
    if len(y) < 25 * rate:
        raise ValueError("shorter than 25 s")
    y = resample_poly(y[:30 * rate], SR, rate)
    if not np.isfinite(y).all():
        raise ValueError("nonfinite audio")
    # Pad shorter clips to 30 s, center 20 ms hops at 10, 30, ..., 29990 ms.
    margin = (FFT - HOP) // 2
    y = np.pad(y, (margin, margin + 30 * SR - len(y)))
    frames = np.lib.stride_tricks.sliding_window_view(y, FFT)[::HOP]
    power = np.abs(rfft(frames * WINDOW, axis=1)) ** 2
    # Average five frames in linear power before taking logs (100 ms bins).
    mel = MEL @ power.reshape(FRAMES, POOL, -1).mean(axis=1).T
    peak = max(float(mel.max()), 1e-20)
    return (10 * np.log10(np.clip(mel / peak, 1e-8, 1))).astype(np.float16)


def _open_archive(path):
    # Each process needs its own seek position in the archive.
    global archive
    archive = ZipFile(path)


def _process(track_id):
    if track_id in BAD_SMALL:
        return None, "BAD_SMALL"
    name = f"{track_id:06d}"
    try:
        raw = archive.read(f"fma_small/{name[:3]}/{name}.mp3")
    except KeyError:
        return None, "missing MP3"
    try:
        return logmel(*decode(raw)), ""
    except (RuntimeError, ValueError, subprocess.SubprocessError) as error:
        return None, str(error)


def build(meta_dir, archive_path, out, workers):
    """Write one array and corresponding track/genre index per official split."""
    with ZipFile(archive_path) as source:
        if not any(name.endswith(".mp3") for name in source.namelist()):
            raise ValueError("No MP3s in archive")
    tracks = load_tracks(meta_dir)
    tracks = tracks.loc[tracks["set", "subset"] == "small"]
    out.mkdir(parents=True, exist_ok=True)
    skipped = []
    with Pool(workers, initializer=_open_archive, initargs=(archive_path,)) as pool:
        for split in ("training", "validation", "test"):
            labels = tracks.loc[tracks["set", "split"] == split, ("track", "genre_top")]
            X = np.empty((len(labels), BANDS, FRAMES), dtype=np.float16)
            kept = []
            results = pool.imap(_process, labels.index, chunksize=8)
            for tid, (mel, reason) in zip(labels.index, results, strict=True):
                if mel is None:
                    skipped.append((tid, split, reason))
                else:
                    X[len(kept)] = mel
                    kept.append(tid)
            print(f"{split}: {len(kept)}/{len(labels)} tracks", flush=True)
            np.save(out / f"{split}_X.npy", X[:len(kept)])
            labels.loc[kept].rename("genre").to_csv(out / f"{split}_y.csv", index_label="track_id")
    pd.DataFrame(skipped, columns=["track_id", "split", "reason"]).to_csv(
        out / "skipped.csv", index=False
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--meta-dir", type=Path, default=Path("data/fma_metadata"))
    parser.add_argument("--archive", type=Path, default=Path("data/fma_small.zip"))
    parser.add_argument("--out", type=Path, default=Path("data/course_mels"))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    build(args.meta_dir, args.archive, args.out, args.workers)
