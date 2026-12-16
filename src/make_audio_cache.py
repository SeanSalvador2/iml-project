"""Decode the fma_small mp3s once with ffmpeg and keep them as one int16 array per split.

Why: decoding mp3 is the slow part. With the decoded audio on disk, spectrograms and pretrained
embeddings can both be computed without touching the mp3s again.

Output (per split): {split}_audio.npy  int16, shape (n, SR * 30), mono, zero-padded at the end
                    {split}_y.csv      track_id, row (row of the array), genre, artist_id

Usage: python src/make_audio_cache.py --meta-dir data/fma_metadata --audio-dir data/fma_small --out data/audio22k
"""
import argparse
import os
import subprocess
from multiprocessing import Pool

import numpy as np
import pandas as pd

from fma import BAD_SMALL

SECONDS = 30


def decode(args):
    path, sr = args
    r = subprocess.run(["ffmpeg", "-v", "quiet", "-i", path, "-ac", "1", "-ar", str(sr), "-t", str(SECONDS),
                        "-f", "s16le", "-"], capture_output=True)
    y = np.frombuffer(r.stdout, dtype=np.int16)
    if len(y) < sr * 25:                              # too short to be a real 30 s clip
        return None
    out = np.zeros(sr * SECONDS, dtype=np.int16)
    out[:len(y)] = y[:sr * SECONDS]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta-dir", required=True); ap.add_argument("--audio-dir", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--sr", type=int, default=22050)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t = pd.read_csv(os.path.join(a.meta_dir, "tracks.csv"), index_col=0, header=[0, 1], low_memory=False)
    t = t[t[("set", "subset")] == "small"].drop(index=BAD_SMALL, errors="ignore")
    for split in ["training", "validation", "test"]:
        ts = t[t[("set", "split")] == split]
        paths = [os.path.join(a.audio_dir, f"{i:06d}"[:3], f"{i:06d}.mp3") for i in ts.index]
        X = np.lib.format.open_memmap(os.path.join(a.out, f"{split}_audio.npy"), mode="w+", dtype=np.int16,
                                      shape=(len(paths), a.sr * SECONDS))
        ok = []
        with Pool(a.workers) as pool:                 # imap keeps order and writes one clip at a time (low memory)
            for k, y in enumerate(pool.imap(decode, [(p, a.sr) for p in paths], chunksize=16)):
                if y is not None:
                    X[k] = y
                    ok.append(k)
        X.flush()
        rows = ts.iloc[ok]
        pd.DataFrame({"track_id": rows.index, "row": ok, "genre": rows[("track", "genre_top")].values,
                      "artist_id": rows[("artist", "id")].values}).to_csv(os.path.join(a.out, f"{split}_y.csv"), index=False)
        print(split, len(ok), "ok,", len(paths) - len(ok), "skipped", flush=True)


if __name__ == "__main__":
    main()
