"""Turn fma_small mp3s into log-mel spectrograms (one .npy array per split).

sr=22050, n_fft=2048, hop=512, n_mels=128 -> about 128 x 1292 frames per 30 s clip, stored float16.
Each clip is scaled to its own loudest point (ref=np.max), so absolute loudness is NOT in the spectrogram.
The six known-bad clips (FMA wiki) are left out before decoding. Any other clip that fails to decode or is shorter
than 25 s is skipped, listed in skipped.csv and reported loudly at the end: on real fma_small that list should be
empty. Rows are written straight to disk one clip at a time, so memory use stays small whatever the split size.
Each <split>_y.csv has track_id, genre and artist_id (the artist id is what later code groups by).

Usage: python src/make_melspecs.py --meta-dir data/fma_metadata --audio-dir data/fma_small --out data/mels --workers 16
"""
import argparse
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

from fma import BAD_SMALL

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
    t = pd.read_csv(os.path.join(a.meta_dir, "tracks.csv"), index_col=0, header=[0, 1], low_memory=False)
    t = t[t[("set", "subset")] == "small"].drop(index=BAD_SMALL, errors="ignore")
    skipped = []
    for split in ["training", "validation", "test"]:
        ts = t[t[("set", "split")] == split]
        ids = list(ts.index)
        path = os.path.join(a.out, f"{split}_X.npy")
        # Write each spectrogram straight into a .npy file on disk instead of keeping all of them in a Python list
        # (6,394 clips x 128 x 1292 float16 is 2.1 GB, and the list + np.stack needed twice that).
        X = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=(len(ids), N_MELS, N_FRAMES))
        ok = []
        with Pool(a.workers) as pool:
            for k, m in enumerate(pool.imap(logmel, [(audio_path(a.audio_dir, i),) for i in ids], chunksize=8)):
                if m is None:
                    skipped.append((ids[k], split))
                else:
                    X[len(ok)] = m; ok.append(k)
        X.flush(); del X
        if len(ok) < len(ids):                      # some clips were skipped: keep only the rows that were filled
            full = np.load(path, mmap_mode="r")
            trimmed = np.lib.format.open_memmap(path + ".tmp", mode="w+", dtype=np.float16,
                                                shape=(len(ok), N_MELS, N_FRAMES))
            for i in range(0, len(ok), 256):
                j = min(i + 256, len(ok))
                trimmed[i:j] = full[i:j]
            trimmed.flush(); del trimmed, full
            os.replace(path + ".tmp", path)
        pd.DataFrame({"track_id": [ids[k] for k in ok],
                      "genre": [ts.loc[ids[k], ("track", "genre_top")] for k in ok],
                      "artist_id": [ts.loc[ids[k], ("artist", "id")] for k in ok]}).to_csv(
            os.path.join(a.out, f"{split}_y.csv"), index=False)
        print(split, len(ok), "ok,", len(ids) - len(ok), "skipped", flush=True)
    pd.DataFrame(skipped, columns=["track_id", "split"]).to_csv(os.path.join(a.out, "skipped.csv"), index=False)
    if skipped:
        print(f"WARNING: {len(skipped)} clips could not be decoded or were shorter than 25 s; see skipped.csv. "
              "On real fma_small this should be 0 (the six known-bad clips are removed before decoding).")
    else:
        print("no clips skipped")


if __name__ == "__main__":
    main()
