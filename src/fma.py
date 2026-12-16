"""Loading the FMA files and a few small helpers shared by the notebooks.

Folders (change DATA with the FMA_DATA environment variable if your data lives elsewhere):
  data/fma_metadata   tracks.csv, features.csv   (from scripts/download_data.py)
  data/fma_small      the 8,000 mp3 clips
  data/mels           log-mel spectrograms, made by src/make_melspecs.py
  data/embeddings     pretrained-network features, made by src/make_embeddings.py
  results/            figures and tables written by the notebooks
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.environ.get("FMA_DATA", os.path.join(ROOT, "data"))
META, AUDIO = os.path.join(DATA, "fma_metadata"), os.path.join(DATA, "fma_small")
MELS, EMBEDDINGS = os.path.join(DATA, "mels"), os.path.join(DATA, "embeddings")
RESULTS = os.environ.get("FMA_RESULTS", os.path.join(ROOT, "results"))

GENRES = ["Electronic", "Experimental", "Folk", "Hip-Hop", "Instrumental", "International", "Pop", "Rock"]
SPLITS = ["training", "validation", "test"]
BAD_SMALL = [98565, 98567, 98569, 99134, 108925, 133297]     # six broken mp3s in fma_small (FMA issue #41)

# The 11 feature types in features.csv, grouped into 5 families for the "what is predictive" questions.
FAMILY = {"mfcc": "timbre (MFCC)",
          "spectral_contrast": "spectral shape", "spectral_centroid": "spectral shape",
          "spectral_bandwidth": "spectral shape", "spectral_rolloff": "spectral shape",
          "chroma_stft": "harmony (chroma)", "chroma_cqt": "harmony (chroma)", "chroma_cens": "harmony (chroma)",
          "tonnetz": "harmony (tonnetz)",
          "rmse": "loudness / noisiness", "zcr": "loudness / noisiness"}


def load_tracks(meta_dir=META):
    """Read the two-level header shipped with the FMA track metadata."""
    return pd.read_csv(os.path.join(meta_dir, "tracks.csv"), index_col=0, header=[0, 1], low_memory=False)


def check_ids(actual, expected):
    """Check before reindexing so that a missing prediction never becomes a silent error."""
    actual, expected = pd.Index(actual), pd.Index(expected)
    if (actual.hasnans or expected.hasnans or not actual.is_unique or not expected.is_unique
            or not actual.sort_values().equals(expected.sort_values())):
        raise ValueError("Expected the same unique track IDs in both tables")


def validate_meta(meta):
    if meta.index.hasnans or not meta.index.is_unique or meta[["genre", "split", "artist_id"]].isna().any().any():
        raise ValueError("Missing labels, artist IDs or track IDs, or duplicate tracks")
    if set(meta.split) != set(SPLITS) or set(meta.genre) != set(GENRES):
        raise ValueError("Expected the three official splits and eight genres")
    if (pd.crosstab(meta.genre, meta.split) == 0).any().any():
        raise ValueError("Every genre must occur in each split")
    if (meta.groupby("artist_id").split.nunique() > 1).any():
        raise ValueError("An artist occurs in multiple splits")


def load_meta(meta_dir=META):
    """Keep the official order. The six documented exclusions apply to every model."""
    tracks = load_tracks(meta_dir)
    t = tracks.loc[tracks["set", "subset"] == "small"].drop(index=BAD_SMALL, errors="ignore")
    meta = pd.DataFrame({"split": t["set", "split"], "genre": t["track", "genre_top"],
                         "artist_id": t["artist", "id"], "artist": t["artist", "name"].fillna("Unknown")})
    meta.index.name = "track_id"
    validate_meta(meta)
    return meta


def load_features(meta, meta_dir=META):
    """Read features.csv in chunks. Preserve Sean's original column order and align track IDs."""
    with pd.read_csv(os.path.join(meta_dir, "features.csv"), index_col=0, header=[0, 1, 2],
                     chunksize=4096) as chunks:
        f = pd.concat([part.loc[part.index.isin(meta.index)] for part in chunks])
    check_ids(f.index, meta.index)
    if f.shape[1] != 518 or set(f.columns.get_level_values(0)) != set(FAMILY):
        raise ValueError("Expected 518 FMA descriptors in 11 groups")
    if not np.isfinite(f.to_numpy()).all():
        raise ValueError("Nonfinite FMA features")
    return f.loc[meta.index]


def load_predictions(name, expected):
    """Read a saved prediction in the exact track order requested by the caller."""
    path = os.path.join(RESULTS, "predictions", name)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Missing {path}. Run notebook 02 first.")
    pred = pd.read_csv(path, index_col="track_id").pred
    check_ids(pred.index, expected)
    if not pred.isin(GENRES).all():
        raise ValueError(f"Unknown or missing genre in {name}")
    return pred.loc[expected]


def split_xy(meta, F):
    """Cut features and labels into the three official splits and standardize every column
    with the TRAINING mean and standard deviation (so nothing about validation or test leaks in).
    Returns {"training": {"X", "y", "artist"}, "validation": {...}, "test": {...}}."""
    if not F.index.equals(meta.index):
        raise ValueError("Metadata and features must have matching track order")
    tr = (meta.split == "training").values
    mu, sd = F.values[tr].mean(0), F.values[tr].std(0) + 1e-9
    out = {}
    for s in SPLITS:
        k = (meta.split == s).values
        out[s] = {"X": (F.values[k] - mu) / sd, "y": meta.genre.values[k], "artist": meta.artist_id.values[k],
                  "track_id": meta.index.values[k]}
    return out


def audio_path(track_id):
    s = f"{int(track_id):06d}"
    return os.path.join(AUDIO, s[:3], s + ".mp3")


def out_path(kind, name):
    """results/<kind>/<name>, creating the folder if needed. kind is 'figures', 'tables' or 'predictions'."""
    os.makedirs(os.path.join(RESULTS, kind), exist_ok=True)
    return os.path.join(RESULTS, kind, name)


def save_fig(fig, name):
    fig.savefig(out_path("figures", name), dpi=150, bbox_inches="tight")


def plot_confusion(y_true, y_pred, ax, title=""):
    """Row-normalized confusion matrix: row = true genre, column = predicted genre, each row sums to 1.
    The diagonal is the share of each genre we get right (recall)."""
    cm = pd.crosstab(pd.Categorical(y_true, GENRES), pd.Categorical(y_pred, GENRES), dropna=False).values
    cm = cm / cm.sum(1, keepdims=True)
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(8), GENRES, rotation=45, ha="right", fontsize=8); ax.set_yticks(range(8), GENRES, fontsize=8)
    for i in range(8):
        for j in range(8):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if cm[i, j] > .5 else "black")
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title, fontsize=10)
