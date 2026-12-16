"""Artist-level resampling and fold construction for the genre notebooks."""

import numpy as np
import pandas as pd


def _artist_interval(values, artist, n_boot, seed):
    """Keep every clip of a sampled artist, including repeats of that artist."""
    values, artist = np.asarray(values, float), np.asarray(artist)
    if values.ndim != 1 or values.shape != artist.shape or not len(values):
        raise ValueError("Give one score and artist ID per clip.")
    if pd.isna(artist).any() or not np.isfinite(values).all() or n_boot < 1:
        raise ValueError("Use complete scores, artist IDs and a positive number of draws.")
    by_artist = pd.DataFrame({"score": values, "artist": artist}).groupby("artist").score
    totals, clips = by_artist.sum().to_numpy(), by_artist.size().to_numpy()
    pick = np.random.default_rng(seed).integers(0, len(totals), (n_boot, len(totals)))
    # The sample size in clips varies because artist catalogues have different sizes.
    means = totals[pick].sum(1) / clips[pick].sum(1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(values.mean()), float(low), float(high)


def artist_bootstrap(correct, artist, n_boot=2000, seed=0):
    """Return clip accuracy and the 95% artist-bootstrap percentile limits.

    Supply one correctness flag and artist ID per clip in the same order.
    Resampling treats artists as independent units and keeps the fitted model fixed.
    """
    return _artist_interval(correct, artist, n_boot, seed)


def paired_difference(correct_a, correct_b, artist, n_boot=2000, seed=0):
    """Return accuracy A minus B and its 95% artist-bootstrap percentile limits.

    Align both sets of correctness flags by track ID first. Differencing within
    each clip ensures each bootstrap draw uses the same artists for both models.
    """
    if np.shape(correct_a) != np.shape(correct_b):
        raise ValueError("Align both sets of predictions on the same clips.")
    delta = np.asarray(correct_a, float) - np.asarray(correct_b, float)
    return _artist_interval(delta, artist, n_boot, seed)


def cv_predict(make_model, X, y, groups=None, n_splits=5, seed=0, *, return_folds=False):
    """Predict each row from a model trained on the other folds.

    Pass raw features. Each fold fits its own scaler and a fresh classifier.
    With no groups (or one group per clip), stratify by genre. With repeated
    artist IDs, keep each artist together and approximate the genre proportions.
    Set return_folds=True to also receive each clip's held-out fold number.
    """
    from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
    from sklearn.preprocessing import StandardScaler

    X, y = np.asarray(X), np.asarray(y)
    if groups is not None:
        groups = np.asarray(groups)
        if groups.shape != (len(y),) or pd.isna(groups).any():
            raise ValueError("Give one complete group ID per clip.")
    if groups is None or len(np.unique(groups)) == len(y):
        splits = StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(X, y)
    else:
        cv = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
        splits = cv.split(X, y, groups)

    pred = np.empty(len(y), dtype=object)
    folds = np.empty(len(y), dtype=int)
    for fold, (train, held_out) in enumerate(splits, start=1):
        scaler = StandardScaler().fit(X[train])
        model = make_model().fit(scaler.transform(X[train]), y[train])
        pred[held_out] = model.predict(scaler.transform(X[held_out]))
        folds[held_out] = fold
    return (pred, folds) if return_folds else pred


def biggest_artists(meta):
    """Count distinct artists by ID within each split and genre.

    Names are display labels. Two different artists can share the same name.
    """
    rows = []
    for (split, genre), d in meta.groupby(["split", "genre"], observed=True):
        counts = d.artist_id.value_counts().sort_index()
        biggest = counts.idxmax()  # Lowest ID wins a tie.
        name = d.loc[d.artist_id == biggest, "artist"].iloc[0] if "artist" in d else biggest
        rows.append({"split": split, "genre": genre, "clips": len(d), "artists": len(counts),
                     "artist_id": biggest, "biggest artist": name, "their share": counts.max() / len(d)})
    return pd.DataFrame(rows)
