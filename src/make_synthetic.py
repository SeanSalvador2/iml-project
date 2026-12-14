"""Write a FAKE fma_metadata folder (and optionally fake mp3s) with the exact FMA file layout, for
smoke-testing the scripts and notebooks where the real FMA download is not available.

What is planted, so every notebook has something to find:
  * genre signal in some MFCC / spectral-contrast means,
  * an artist "fingerprint" (random offset per artist) in many columns, so artist leakage is visible,
  * artists nested in genres and the split done by artist, like the real artist-filtered split,
  * listens that depend on genre and time online, genres_all with sub-genres, a partial echonest table,
  * with --audio-dir: 30 s mono mp3s whose pitch and beat depend on genre and whose timbre depends on artist.
Numbers produced on this data mean NOTHING about FMA.

Usage: python src/make_synthetic.py data/fake_meta [--n 1600] [--audio-dir data/fake_audio]
"""
import argparse
import os
import subprocess

import numpy as np
import pandas as pd

GENRES = ["Electronic", "Experimental", "Folk", "Hip-Hop", "Instrumental", "International", "Pop", "Rock"]
TOP_IDS = [15, 38, 17, 21, 1235, 2, 10, 12]               # real FMA top-level genre ids
DIMS = {"chroma_cens": 12, "chroma_cqt": 12, "chroma_stft": 12, "mfcc": 20, "rmse": 1, "spectral_bandwidth": 1,
        "spectral_centroid": 1, "spectral_contrast": 7, "spectral_rolloff": 1, "tonnetz": 6, "zcr": 1}
STATS = ["kurtosis", "max", "mean", "median", "min", "skew", "std"]


def write_audio(path, genre, artist_rng, rng, sr=22050, sec=30):
    """Genre sets base pitch and beat rate; the artist sets harmonic weights (timbre)."""
    t = np.arange(sr * sec) / sr
    f0 = [110, 150, 196, 82, 262, 220, 330, 147][genre] * (1 + 0.03 * rng.normal())
    bpm = [128, 90, 70, 92, 60, 100, 118, 140][genre]
    harm = artist_rng.dirichlet(np.ones(6))
    y = sum(h * np.sin(2 * np.pi * f0 * (k + 1) * t) for k, h in enumerate(harm))
    beat = (np.sin(2 * np.pi * bpm / 60 * t) > 0.95) * rng.normal(size=t.size) * (0.2 + 0.1 * (genre % 3))
    y = 0.3 * y + beat + 0.02 * rng.normal(size=t.size)
    y = (0.8 * y / np.abs(y).max()).astype(np.float32)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "pipe:0",
                    "-b:a", "64k", path], input=y.tobytes(), check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--n", type=int, default=1600)
    ap.add_argument("--audio-dir", default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); rng = np.random.default_rng(0)
    n = a.n - a.n % 8
    ids = np.arange(2, 2 + n)
    g = np.repeat(np.arange(8), n // 8); rng.shuffle(g)

    # Artists nested in genres: about 8 tracks per artist, each artist has one genre.
    artist = np.empty(n, int); nxt = 0
    for k in range(8):
        idx = np.where(g == k)[0]
        n_art = max(3, len(idx) // 8)
        artist[idx] = nxt + rng.integers(0, n_art, len(idx)); nxt += n_art
    arts = np.unique(artist)
    # Artist-filtered split: whole artists go to one split, about 80/10/10 of each genre's artists
    # (at least one artist per genre in validation and test, like the real balanced split).
    art_split = {}
    for k in range(8):
        a_k = rng.permutation(np.unique(artist[g == k])); n_hold = max(1, round(0.1 * len(a_k)))
        for j, x in enumerate(a_k):
            art_split[x] = "test" if j < n_hold else "validation" if j < 2 * n_hold else "training"
    split = np.array([art_split[x] for x in artist])

    cols = pd.MultiIndex.from_tuples([(f, s, f"{k + 1:02d}") for f, d in DIMS.items() for s in STATS for k in range(d)],
                                     names=["feature", "statistics", "number"])
    X = rng.normal(size=(n, len(cols)))
    art_off = {x: rng.normal(scale=0.9, size=len(cols)) for x in arts}
    X += np.stack([art_off[x] for x in artist]) * (rng.random(len(cols)) < 0.5)
    for j, c in enumerate(cols):
        if c[0] in ("mfcc", "spectral_contrast") and c[1] == "mean":
            X[:, j] += 0.8 * np.sin(g * (j % 5 + 1))
    pd.DataFrame(X, index=pd.Index(ids, name="track_id"), columns=cols).to_csv(os.path.join(a.out, "features.csv"))

    # tracks.csv: same 2-row header as FMA, only the columns the notebooks use.
    days = rng.integers(30, 3000, n)
    created = pd.Timestamp("2017-04-01") - pd.to_timedelta(days, unit="D")
    listens = rng.poisson(np.exp(5 + 0.3 * (g % 4) + 0.4 * np.log(days / 365) + rng.normal(scale=0.8, size=n)))
    sub = [str([TOP_IDS[k]] + ([int(1000 + 10 * k + rng.integers(3))] if rng.random() < .6 else [])) for k in g]
    t = pd.DataFrame({
        ("set", "split"): split, ("set", "subset"): "small",
        ("track", "genre_top"): np.array(GENRES)[g], ("track", "genres"): sub, ("track", "genres_all"): sub,
        ("track", "listens"): listens, ("track", "favorites"): rng.poisson(listens / 200),
        ("track", "duration"): rng.integers(60, 600, n),
        ("track", "date_created"): created.strftime("%Y-%m-%d %H:%M:%S"),
        ("track", "title"): [f"Track {i}" for i in ids],
        ("album", "id"): artist * 3 + rng.integers(0, 3, n),
        ("artist", "id"): artist, ("artist", "name"): [f"Artist {x}" for x in artist],
        ("artist", "location"): rng.choice(["Brooklyn, NY", "Berlin", "", "Mexico City"], n),
    }, index=pd.Index(ids, name="track_id"))
    t.columns = pd.MultiIndex.from_tuples(t.columns)
    t.to_csv(os.path.join(a.out, "tracks.csv"))

    gen = [(i, 100, 0, name, i) for i, name in zip(TOP_IDS, GENRES)]
    gen += [(1000 + 10 * k + j, 30, TOP_IDS[k], f"{GENRES[k]} sub {j}", TOP_IDS[k]) for k in range(8) for j in range(3)]
    pd.DataFrame(gen, columns=["genre_id", "#tracks", "parent", "title", "top_level"]).set_index("genre_id").to_csv(
        os.path.join(a.out, "genres.csv"))

    # echonest.csv covers only part of the tracks, like the real file (3-row header).
    m = rng.random(n) < 0.35
    names = ["acousticness", "danceability", "energy", "instrumentalness", "liveness", "speechiness", "tempo", "valence"]
    E = rng.random((m.sum(), len(names)))
    E[:, 1] = np.clip(0.3 + 0.08 * g[m] + 0.1 * rng.normal(size=m.sum()), 0, 1)
    E[:, 6] = 60 + 120 * E[:, 6]
    pd.DataFrame(E, index=pd.Index(ids[m], name="track_id"),
                 columns=pd.MultiIndex.from_tuples([("echonest", "audio_features", c) for c in names])).to_csv(
        os.path.join(a.out, "echonest.csv"))

    if a.audio_dir:
        art_rng = {x: np.random.default_rng(int(x) + 1) for x in arts}
        for tid, k, x in zip(ids, g, artist):
            s = f"{tid:06d}"
            write_audio(os.path.join(a.audio_dir, s[:3], s + ".mp3"), k, art_rng[x], rng)
        print("wrote", n, "mp3s to", a.audio_dir)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
