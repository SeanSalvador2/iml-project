"""Optional input for notebook 05. Requires ffmpeg on PATH.

Decode each FMA-small clip to 30 seconds of mono int16 samples. Store each split
as an array on disk (~9.85 GiB total). Its matching CSV maps each array row to
a track ID, genre and artist ID. Only publish the CSV after all rows succeed.

python src/make_audio_cache.py --meta-dir data/fma_metadata --audio-dir data/fma_small --out data/audio22k
"""
import argparse
import subprocess
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from fma import SPLITS, load_meta

SECONDS = 30


def decode(args):
    path, sr = args
    # Let ffmpeg fail loudly for missing or unreadable clips. A skipped row
    # would shift the labels of every subsequent embedding in that split.
    result = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(sr),
         "-t", str(SECONDS), "-f", "s16le", "-"],
        stdout=subprocess.PIPE, check=True,
    )
    y = np.frombuffer(result.stdout, dtype="<i2")
    if len(y) < sr * 25:
        raise ValueError(f"{path} decoded to less than 25 seconds")
    out = np.zeros(sr * SECONDS, dtype=np.int16)
    out[:len(y)] = y[:len(out)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta-dir", required=True)
    ap.add_argument("--audio-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--sr", type=int, default=22050, choices=[22050])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    meta = load_meta(a.meta_dir)
    a.out.mkdir(parents=True, exist_ok=True)
    # On an interrupted rerun, old labels must never certify a partial array.
    for split in SPLITS:
        (a.out / f"{split}_y.csv").unlink(missing_ok=True)
    for split in SPLITS:
        labels = meta.loc[meta.split == split, ["genre", "artist_id"]].copy()
        paths = [a.audio_dir / f"{i:06d}"[:3] / f"{i:06d}.mp3" for i in labels.index]
        audio = np.lib.format.open_memmap(a.out / f"{split}_audio.npy", mode="w+", dtype=np.int16,
                                          shape=(len(paths), a.sr * SECONDS))
        # imap preserves metadata order even when workers finish out of order.
        with Pool(a.workers) as pool:
            for k, y in enumerate(pool.imap(decode, [(p, a.sr) for p in paths], chunksize=16)):
                audio[k] = y
        audio.flush()
        del audio
        labels.insert(0, "row", np.arange(len(labels)))
        labels.to_csv(a.out / f"{split}_y.csv", index_label="track_id")
        print(split, len(labels), "clips", flush=True)


if __name__ == "__main__":
    main()
