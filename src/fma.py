"""Loading the FMA files and a few small helpers shared by the notebooks.

Folders (change DATA with the FMA_DATA environment variable if your data lives elsewhere):
  data/fma_metadata   tracks.csv, features.csv, genres.csv   (from scripts/download_data.sh)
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

# The 11 feature types in features.csv, grouped into 4 families for the "what is predictive" questions.
FAMILY = {"mfcc": "timbre (MFCC)",
          "spectral_contrast": "spectral shape", "spectral_centroid": "spectral shape",
          "spectral_bandwidth": "spectral shape", "spectral_rolloff": "spectral shape",
          "chroma_stft": "harmony (chroma)", "chroma_cqt": "harmony (chroma)", "chroma_cens": "harmony (chroma)",
          "tonnetz": "harmony (tonnetz)",
          "rmse": "loudness / noisiness", "zcr": "loudness / noisiness"}


def load_tracks():
    """tracks.csv as the FMA authors ship it. It has two header rows, hence header=[0, 1]."""
    return pd.read_csv(os.path.join(META, "tracks.csv"), index_col=0, header=[0, 1], low_memory=False)


def load_meta():
    """One row per fma_small clip (broken clips dropped): split, genre, artist id and name."""
    t = load_tracks()
    t = t[t[("set", "subset")] == "small"].drop(index=BAD_SMALL, errors="ignore")
    text = lambda col: t[col].astype(str).astype(object)          # plain Python strings, so numpy comparisons work
    return pd.DataFrame({"split": text(("set", "split")), "genre": text(("track", "genre_top")),
                         "artist_id": t[("artist", "id")], "artist": text(("artist", "name"))}, index=t.index)


def load_features(meta):
    """The 518 precomputed features for the clips in meta. features.csv has three header rows:
    feature type (e.g. mfcc), statistic (e.g. mean), and number (e.g. 01)."""
    f = pd.read_csv(os.path.join(META, "features.csv"), index_col=0, header=[0, 1, 2])
    return f.loc[meta.index]


def split_xy(meta, F):
    """Cut features and labels into the three official splits and standardize every column
    with the TRAINING mean and standard deviation (so nothing about validation or test leaks in).
    Returns {"training": {"X", "y", "artist"}, "validation": {...}, "test": {...}}."""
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


def l1_logistic(C, **kwargs):
    """Multinomial logistic regression with an L1 (lasso) penalty. C = 1/lambda: small C = strong penalty.
    scikit-learn renamed the way to ask for L1 in recent versions, so we ask in whichever way this version accepts."""
    import inspect
    from sklearn.linear_model import LogisticRegression
    args = dict(C=C, solver="saga", tol=1e-4, max_iter=5000, random_state=0, **kwargs)
    if "penalty" in inspect.signature(LogisticRegression).parameters:
        return LogisticRegression(penalty="l1", **args)
    return LogisticRegression(l1_ratio=1.0, **args)
