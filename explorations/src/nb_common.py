"""Shared helpers for the notebooks in notebooks/: config, loading, plotting, artist-aware bootstrap.

Paths come from environment variables so the same notebooks run on the cluster and on fake data:
  FMA_META    folder with tracks.csv, features.csv, genres.csv, echonest.csv   (default data/fma_metadata)
  FMA_AUDIO   folder with the fma_small mp3s (000/000002.mp3 ...)              (default data/fma_small)
  FMA_MELS    output of src/make_melspecs.py                                   (default data/mels)
  RESULTS     where notebooks save figures, tables, checkpoints               (default results/notebooks)
  QUICK=1     tiny grids / few epochs, for a smoke test only
"""
import ast
import os
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fma_data import BAD_SMALL, FEATURE_GROUPS, FEATURE_SETS  # noqa: F401  (re-exported for notebooks)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GENRES = ["Electronic", "Experimental", "Folk", "Hip-Hop", "Instrumental", "International", "Pop", "Rock"]
SPLITS = ["training", "validation", "test"]


@dataclass
class Config:
    meta: str = os.environ.get("FMA_META", os.path.join(ROOT, "data", "fma_metadata"))
    audio: str = os.environ.get("FMA_AUDIO", os.path.join(ROOT, "data", "fma_small"))
    mels: str = os.environ.get("FMA_MELS", os.path.join(ROOT, "data", "mels"))
    results: str = os.environ.get("RESULTS", os.path.join(ROOT, "results", "notebooks"))
    quick: bool = os.environ.get("QUICK", "0") == "1"
    seed: int = 0

    def out(self, *parts):
        """Path inside the results folder (created on demand)."""
        p = os.path.join(self.results, *parts)
        os.makedirs(os.path.dirname(p) if os.path.splitext(p)[1] else p, exist_ok=True)
        return p


CFG = Config()


def describe_config(cfg=CFG):
    for k, v in vars(cfg).items():
        ok = "" if not isinstance(v, str) else ("  (found)" if os.path.exists(v) else "  (MISSING)")
        print(f"{k:8s} {v}{ok}")
    if cfg.quick:
        print("QUICK=1: tiny settings for a smoke test. Numbers are not meaningful.")


# ---------------------------------------------------------------- metadata ----------
def load_tracks(meta_dir=None):
    """tracks.csv with list columns parsed and dates converted (as in mdeff/fma utils.load)."""
    meta_dir = meta_dir or CFG.meta
    t = pd.read_csv(os.path.join(meta_dir, "tracks.csv"), index_col=0, header=[0, 1], low_memory=False)
    for c in [("track", "genres"), ("track", "genres_all"), ("track", "tags"), ("album", "tags"), ("artist", "tags")]:
        if c in t.columns:
            t[c] = t[c].map(lambda s: ast.literal_eval(s) if isinstance(s, str) else [])
    for c in [("track", "date_created"), ("track", "date_recorded"), ("album", "date_created"),
              ("album", "date_released"), ("artist", "date_created")]:
        if c in t.columns:
            t[c] = pd.to_datetime(t[c], errors="coerce")
    return t


def load_small(meta_dir=None, drop_bad=True):
    """One flat row per fma_small track: split, genre, artist, album, listens, dates, sub-genres."""
    t = load_tracks(meta_dir)
    t = t[t[("set", "subset")] == "small"]
    if drop_bad:
        t = t.drop(index=[i for i in BAD_SMALL if i in t.index])
    flat = pd.DataFrame({
        "split": t[("set", "split")], "genre": t[("track", "genre_top")].astype(str),
        "artist_id": t[("artist", "id")], "artist": t[("artist", "name")].astype(str),
        "album_id": t[("album", "id")], "listens": t[("track", "listens")],
        "favorites": t.get(("track", "favorites")), "duration": t.get(("track", "duration")),
        "date_created": t[("track", "date_created")], "genres_all": t[("track", "genres_all")],
        "location": t.get(("artist", "location")),
    }, index=t.index)
    return flat


def load_genres(meta_dir=None):
    return pd.read_csv(os.path.join(meta_dir or CFG.meta, "genres.csv"), index_col=0)


def load_echonest(meta_dir=None):
    p = os.path.join(meta_dir or CFG.meta, "echonest.csv")
    if not os.path.exists(p):
        return None
    e = pd.read_csv(p, index_col=0, header=[0, 1, 2])
    return e["echonest", "audio_features"]


def load_features(meta_dir=None, feature_set="all"):
    f = pd.read_csv(os.path.join(meta_dir or CFG.meta, "features.csv"), index_col=0, header=[0, 1, 2])
    return f[FEATURE_SETS[feature_set]]


def feature_splits(meta=None, feature_set="all", standardize=True, stat=None):
    """Return meta (flat small-track table) plus dict split -> (X array, y array, artist array, index).
    stat='mean' keeps only one statistic (74 columns for all features). Standardized with training stats."""
    meta = load_small() if meta is None else meta
    F = load_features(feature_set=feature_set).loc[meta.index]
    if stat is not None:
        F = F.xs(stat, axis=1, level=1, drop_level=False)
    out = {}
    for s in SPLITS:
        idx = meta.index[meta.split == s]
        out[s] = dict(X=F.loc[idx].values.astype(np.float64), y=meta.loc[idx, "genre"].to_numpy(dtype=object),
                      artist=meta.loc[idx, "artist_id"].to_numpy(), index=idx)
    if standardize:
        mu, sd = out["training"]["X"].mean(0), out["training"]["X"].std(0) + 1e-9
        for s in SPLITS:
            out[s]["X"] = (out[s]["X"] - mu) / sd
    return meta, out, F.columns


# ---------------------------------------------------------------- mel spectrograms --
def load_mels(mels_dir=None):
    """dict split -> (X memmap of shape (n, 128, 1292) float16, frame with track_id, genre)."""
    mels_dir = mels_dir or CFG.mels
    return {s: (np.load(os.path.join(mels_dir, f"{s}_X.npy"), mmap_mode="r"),
                pd.read_csv(os.path.join(mels_dir, f"{s}_y.csv"))) for s in SPLITS}


def audio_path(tid, audio_dir=None):
    s = f"{int(tid):06d}"
    return os.path.join(audio_dir or CFG.audio, s[:3], s + ".mp3")


# ---------------------------------------------------------------- evaluation --------
def plot_confusion(y_true, y_pred, classes, ax=None, title=""):
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    ax = ax or plt.subplots(figsize=(6, 5))[1]
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(classes)), classes, fontsize=8)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if cmn[i, j] > .5 else "black")
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title, fontsize=9)
    return cm


def cluster_bootstrap(stat_fn, groups, n_boot=1000, seed=0):
    """Bootstrap that resamples whole groups (artists), not tracks. stat_fn(idx) -> float.
    Tracks by one artist are correlated, so a track-level bootstrap gives intervals that are too narrow."""
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    members = {g: np.where(groups == g)[0] for g in ug}
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(ug, len(ug), replace=True)
        vals.append(stat_fn(np.concatenate([members[g] for g in pick])))
    vals = np.array(vals)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)), vals


def save_fig(fig, name, cfg=CFG):
    fig.savefig(cfg.out("figures", name), dpi=150, bbox_inches="tight")
