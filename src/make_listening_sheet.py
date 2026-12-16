"""A human baseline: how often does a person, hearing a clip once, pick the genre FMA assigned to it?

Why. Every model here sits near 50% on the official test set and the best pretrained one near 60%. Without a human
number we cannot say whether 60% is far from what the labels allow. Artists picked their own genre when uploading, so
some labels are arguable; a listener's accuracy against those labels is a rough ceiling for any model that only hears
the audio. Listening studies on other collections (for example Gjerdingen and Perrott 2008, Lippens et al. 2004,
Seyerlehner et al. 2010) report agreement with the labels well below 100%, roughly 55 to 75% depending on how many
genres there are. Check the papers before quoting a number.

Two steps.

1) make: draw the clips and write the answer sheets.
     python src/make_listening_sheet.py make --meta-dir data/fma_metadata --audio-dir data/fma_small --out listening
   Draws 10 clips per genre (80 in total), AT MOST ONE PER ARTIST, so the 80 answers are 80 separate artists and a
   plain binomial interval is honest (no Big-Blood effect). Clips come from the validation split by default, where
   every notebook already saves predictions; pass --split test only at the very end.
   Writes into OUT:
     clips_3s/item_001.mp3 ...    3-second excerpts from the middle of each clip (needs ffmpeg)
     clips_30s/item_001.mp3 ...   the full clips, in a DIFFERENT random order
     sheet_3s.csv, sheet_30s.csv  one row per item with an empty `answer` column
     key.csv                      item -> track_id, genre, artist. Do not open it before everyone has answered.
   File names are item numbers, not track ids, so the label cannot be looked up while listening.

2) Each listener copies the sheets to sheet_3s_<name>.csv and sheet_30s_<name>.csv, plays each clip once, and types
   one of the eight genre names (or its first three letters) in `answer`. Do the 3-second round first.

3) score: accuracy per listener with a 95% interval, per-genre recall, the confusion table, how often two listeners
   agree with each other, and (with --pred) the same clips scored for a model, with an exact paired test.
     python src/make_listening_sheet.py score listening [--pred results/notebooks/some_predictions.csv]
   The --pred file needs columns track_id and pred (a genre name).
"""
import argparse
import glob
import os
import shutil
import subprocess

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from fma_data import BAD_SMALL, load_tracks

GENRES = ["Electronic", "Experimental", "Folk", "Hip-Hop", "Instrumental", "International", "Pop", "Rock"]


def draw(meta_dir, split, per_genre, seed):
    """per_genre clips of each genre from one split, no artist used twice (across all genres)."""
    t = load_tracks(meta_dir)
    t = t[(t[("set", "subset")] == "small") & (t[("set", "split")] == split)]
    t = t.drop(index=[i for i in BAD_SMALL if i in t.index])
    d = pd.DataFrame({"track_id": t.index, "genre": t[("track", "genre_top")].astype(str).to_numpy(),
                      "artist_id": t[("artist", "id")].to_numpy()})
    rng = np.random.default_rng(seed)
    d = d.iloc[rng.permutation(len(d))].drop_duplicates("artist_id")      # one random clip per artist
    picked = d.groupby("genre", sort=True).head(per_genre)
    short = picked.genre.value_counts()
    for g in GENRES:
        if short.get(g, 0) < per_genre:
            print(f"warning: only {short.get(g, 0)} separate {g} artists in the {split} split (asked for {per_genre})")
    return picked.reset_index(drop=True)


def make(a):
    picked = draw(a.meta_dir, a.split, a.per_genre, a.seed)
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed + 1)
    key = []
    for name, seconds in [("3s", 3.0), ("30s", None)]:
        order = rng.permutation(len(picked))                             # a new order for each round
        folder = os.path.join(a.out, f"clips_{name}"); os.makedirs(folder, exist_ok=True)
        missing = 0
        for item, row in enumerate(picked.iloc[order].itertuples(), start=1):
            src = os.path.join(a.audio_dir or "", f"{row.track_id:06d}"[:3], f"{row.track_id:06d}.mp3")
            dst = os.path.join(folder, f"item_{item:03d}.mp3")
            if a.audio_dir and os.path.exists(src):
                if seconds is None:
                    shutil.copyfile(src, dst)
                else:                                                    # the middle of the clip, re-encoded so the cut is exact
                    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", "13.5", "-t", str(seconds), "-i", src,
                                    "-map_metadata", "-1", dst], check=True)
            else:
                missing += 1
            key.append({"round": name, "item": item, "track_id": row.track_id, "genre": row.genre,
                        "artist_id": row.artist_id})
        pd.DataFrame({"item": np.arange(1, len(picked) + 1), "file": [f"clips_{name}/item_{i:03d}.mp3"
                      for i in range(1, len(picked) + 1)], "answer": ""}).to_csv(
            os.path.join(a.out, f"sheet_{name}.csv"), index=False)
        if missing:
            print(f"round {name}: {missing} of {len(picked)} audio files not found; sheets written without them")
    pd.DataFrame(key).to_csv(os.path.join(a.out, "key.csv"), index=False)
    print(f"{len(picked)} clips from {picked.artist_id.nunique()} artists ({a.split} split) -> {a.out}")
    print("genres to choose from:", ", ".join(GENRES))
    print("each listener: copy sheet_3s.csv to sheet_3s_<name>.csv (same for 30s), fill in `answer`, then run `score`")


def clean(ans):
    """Accept a full genre name or any unambiguous start of one ('hip', 'int', 'ins', 'exp', 'ele')."""
    s = str(ans).strip().lower()
    hits = [g for g in GENRES if s and g.lower().startswith(s)]
    return hits[0] if len(hits) == 1 else None


def score(a):
    key = pd.read_csv(os.path.join(a.out, "key.csv"))
    rows, answers = [], {}
    for path in sorted(glob.glob(os.path.join(a.out, "sheet_*_*.csv"))):
        rnd, who = os.path.basename(path)[len("sheet_"):-len(".csv")].split("_", 1)
        k = key[key["round"] == rnd].set_index("item")
        s = pd.read_csv(path).set_index("item")
        got = s.answer.map(clean).reindex(k.index)
        if got.isna().any():
            print(f"{os.path.basename(path)}: {int(got.isna().sum())} answers empty or not a genre name (counted as wrong)")
        ok = (got == k.genre).to_numpy()
        ci = binomtest(int(ok.sum()), len(ok)).proportion_ci(0.95)       # exact; fine because one clip per artist
        rows.append({"round": rnd, "listener": who, "accuracy": ok.mean(), "lo": ci.low, "hi": ci.high, "clips": len(ok)})
        answers[(rnd, who)] = pd.Series(got.to_numpy(dtype=object), index=k.track_id.to_numpy())
    if not rows:
        raise SystemExit(f"no filled-in sheets found in {a.out} (expected files named sheet_3s_<name>.csv, sheet_30s_<name>.csv)")
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    truth = key.drop_duplicates("track_id").set_index("track_id").genre
    for rnd in sorted({r for r, _ in answers}):
        A = pd.DataFrame({who: s for (r, who), s in answers.items() if r == rnd})
        t = truth.reindex(A.index)
        print(f"\n--- round {rnd}: {A.shape[1]} listener(s) ---")
        recall = pd.DataFrame({who: (A[who] == t).groupby(t).mean() for who in A}).round(2)
        print("share right, by true genre:"); print(recall.to_string())
        pooled = pd.crosstab(np.repeat(t.to_numpy(dtype=object), A.shape[1]), A.fillna("(no answer)").to_numpy().ravel(),
                             rownames=["true"], colnames=["answered"])
        print("\nall answers pooled (rows: FMA label, columns: what was answered):"); print(pooled.to_string())
        if A.shape[1] > 1:
            pairs = [(u, v, (A[u] == A[v]).mean()) for i, u in enumerate(A) for v in list(A)[i + 1:]]
            print("\ntwo listeners give the same answer:", ", ".join(f"{u}/{v} {p:.2f}" for u, v, p in pairs))
            vote = A.mode(axis=1)[0]                                        # most common answer (ties: alphabetical)
            print(f"most common answer is the FMA label on {(vote == t).mean():.3f} of clips;"
                  f" at least one listener is right on {(A.eq(t, axis=0)).any(axis=1).mean():.3f}")
        if a.pred:
            P = pd.read_csv(a.pred).set_index("track_id").pred.reindex(A.index)
            if P.isna().any():
                print(f"\n--pred: {int(P.isna().sum())} of these clips have no model prediction; skipping the comparison")
                continue
            m_ok = (P == t).to_numpy()
            print(f"\nmodel on the same {len(t)} clips: {m_ok.mean():.3f}")
            for who in A:
                h_ok = (A[who] == t).to_numpy()
                b, c = int((h_ok & ~m_ok).sum()), int((~h_ok & m_ok).sum())
                p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0     # exact McNemar test on the clips they split on
                print(f"  {who}: {h_ok.mean():.3f}; listener right and model wrong on {b}, the reverse on {c}; p = {p:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make"); m.add_argument("--meta-dir", required=True); m.add_argument("--audio-dir", default=None)
    m.add_argument("--out", default="listening"); m.add_argument("--split", default="validation")
    m.add_argument("--per-genre", type=int, default=10); m.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("score"); s.add_argument("out"); s.add_argument("--pred", default=None)
    a = ap.parse_args()
    make(a) if a.cmd == "make" else score(a)
