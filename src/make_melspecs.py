"""Turn fma_small mp3s into log-mel spectrograms (one .npy array per split).

sr=22050, n_fft=2048, hop=512, n_mels=128 -> about 128 x 1292 frames per 30 s clip, stored float16.
Corrupted / short clips (FMA wiki) are skipped and listed in skipped.csv.

Usage: python src/make_melspecs.py --meta-dir data/fma_metadata --audio-dir data/fma_small --out data/mels --workers 16
"""
import argparse
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

from fma_data import BAD_SMALL, load_tracks

SR, N_FFT, HOP, N_MELS, N_FRAMES = 22050, 2048, 512, 128, 1292


def audio_path(audio_dir, tid):
    s = f"{tid:06d}"
    return os.path.join(audio_dir, s[:3], s + ".mp3")


def logmel(args):
    path, = args
    import librosa
    try:
        y, _ = librosa.load(path, sr=SR, mono=True, duration=30.0)
        if len(y) < SR * 25:                      # too short to be a real 30 s clip
            return None
        m = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS)
        m = librosa.power_to_db(m, ref=np.max).astype(np.float16)
        out = np.full((N_MELS, N_FRAMES), m.min(), dtype=np.float16)
        out[:, :min(N_FRAMES, m.shape[1])] = m[:, :N_FRAMES]
        return out
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta-dir", required=True); ap.add_argument("--audio-dir", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t = load_tracks(a.meta_dir)
    t = t[t[("set", "subset")] == "small"].drop(index=BAD_SMALL, errors="ignore")
    skipped = []
    for split in ["training", "validation", "test"]:
        ts = t[t[("set", "split")] == split]
        ids = list(ts.index)
        with Pool(a.workers) as pool:
            mels = pool.map(logmel, [(audio_path(a.audio_dir, i),) for i in ids], chunksize=8)
        ok = [k for k, m in enumerate(mels) if m is not None]
        skipped += [(ids[k], split) for k, m in enumerate(mels) if m is None]
        np.save(os.path.join(a.out, f"{split}_X.npy"), np.stack([mels[k] for k in ok]))
        pd.DataFrame({"track_id": [ids[k] for k in ok],
                      "genre": [ts.loc[ids[k], ("track", "genre_top")] for k in ok]}).to_csv(
            os.path.join(a.out, f"{split}_y.csv"), index=False)
        print(split, len(ok), "ok,", len(ids) - len(ok), "skipped")
    pd.DataFrame(skipped, columns=["track_id", "split"]).to_csv(os.path.join(a.out, "skipped.csv"), index=False)


if __name__ == "__main__":
    main()
