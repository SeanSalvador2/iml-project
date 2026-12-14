"""Load FMA metadata + precomputed librosa features with the official artist-filtered split.

The loader mirrors mdeff/fma utils.load(): tracks.csv has a 2-row header,
features.csv a 3-row header (feature, statistic, number).
"""
import ast
import os
import pandas as pd

# Tracks with empty/very short mp3s in fma_small (FMA wiki). Drop for audio work.
BAD_SMALL = [98565, 98567, 98569, 99134, 108925, 133297]

FEATURE_GROUPS = {  # feature -> coarse group used for interpretability tables
    "mfcc": "timbre (MFCC)",
    "spectral_contrast": "spectral shape",
    "spectral_centroid": "spectral shape",
    "spectral_bandwidth": "spectral shape",
    "spectral_rolloff": "spectral shape",
    "chroma_stft": "harmony (chroma)",
    "chroma_cqt": "harmony (chroma)",
    "chroma_cens": "harmony (chroma)",
    "tonnetz": "harmony (tonnetz)",
    "rmse": "energy / rhythm",
    "zcr": "energy / rhythm",
}

# Named feature sets for ablations (cf. FMA paper Table 6).
FEATURE_SETS = {
    "mfcc": ["mfcc"],
    "contrast": ["spectral_contrast"],
    "chroma": ["chroma_cens"],
    "tonnetz": ["tonnetz"],
    "mfcc+contrast": ["mfcc", "spectral_contrast"],
    "all": list(FEATURE_GROUPS),
}


def load_tracks(meta_dir):
    tracks = pd.read_csv(os.path.join(meta_dir, "tracks.csv"), index_col=0, header=[0, 1])
    subsets = pd.CategoricalDtype(["small", "medium", "large"], ordered=True)
    tracks[("set", "subset")] = tracks[("set", "subset")].astype(subsets)
    return tracks


def load_features(meta_dir):
    return pd.read_csv(os.path.join(meta_dir, "features.csv"), index_col=0, header=[0, 1, 2])


def get_split(meta_dir, subset="small", feature_set="all", drop_bad=False):
    """Return dict split -> (X DataFrame, y Series) using the official split column."""
    tracks = load_tracks(meta_dir)
    feats = load_features(meta_dir)
    keep = tracks[("set", "subset")] <= subset
    if subset == "small":
        keep &= tracks[("set", "subset")] == "small"
    tracks = tracks[keep]
    if drop_bad:
        tracks = tracks.drop(index=[t for t in BAD_SMALL if t in tracks.index])
    y_all = tracks[("track", "genre_top")]
    tracks = tracks[y_all.notna()]
    cols = FEATURE_SETS[feature_set]
    X_all = feats.loc[tracks.index, cols]
    out = {}
    for split in ["training", "validation", "test"]:
        idx = tracks.index[tracks[("set", "split")] == split]
        out[split] = (X_all.loc[idx], tracks.loc[idx, ("track", "genre_top")].astype(str))
    return out


def column_groups(X):
    """Map each column of a features DataFrame to its coarse group and its feature name."""
    feat = X.columns.get_level_values(0)
    return pd.Series([FEATURE_GROUPS[f] for f in feat], index=X.columns), pd.Series(list(feat), index=X.columns)
