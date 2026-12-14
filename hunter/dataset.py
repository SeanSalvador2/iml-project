"""Shared ID and split checks for the FMA-small experiments."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fma_data import FEATURE_GROUPS, load_tracks

SPLITS = ("training", "validation", "test")


def validate(tracks):
    if not tracks.index.is_unique or tracks.index.hasnans or tracks.isna().any().any():
        raise ValueError("Missing IDs/labels or duplicate tracks")
    if set(tracks.split) != set(SPLITS):
        raise ValueError("Expected the three official splits")
    if tracks.groupby("artist_id").split.nunique().max() > 1:
        raise ValueError("An artist occurs in multiple splits")
    if (pd.crosstab(tracks.genre, tracks.split) == 0).any().any():
        raise ValueError("Every genre must occur in each split")


def small_tracks(meta_dir):
    tracks = load_tracks(meta_dir)
    columns = [("artist", "id"), ("track", "genre_top"), ("set", "split")]
    small = tracks.loc[tracks["set", "subset"] == "small", columns].copy()
    small.columns = ["artist_id", "genre", "split"]
    small.index.name = "track_id"
    validate(small)
    return small


def load(meta_dir):
    """Load only FMA-small feature rows, in metadata order, without imputing or scaling."""
    tracks = small_tracks(meta_dir)
    chunks = pd.read_csv(Path(meta_dir) / "features.csv", header=[0, 1, 2],
                         index_col=0, chunksize=4096)
    with chunks:
        features = pd.concat([chunk.loc[chunk.index.isin(tracks.index)] for chunk in chunks])
    if not features.index.is_unique or not features.columns.is_unique:
        raise ValueError("Duplicate IDs or descriptors in features.csv")
    features = features.loc[tracks.index, list(FEATURE_GROUPS)]
    if not np.isfinite(features.values).all():
        raise ValueError("Non-finite features in FMA-small")
    return tracks, features
