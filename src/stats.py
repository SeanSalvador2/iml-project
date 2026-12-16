"""Error bars and cross-validation that respect artists.

Clips by one artist are not independent: they share a voice, instruments and a studio, so a model tends to get an
artist's clips all right or all wrong. If we treated the 800 test clips as 800 independent coin flips, every error
bar would be too narrow. So everywhere in this project we resample (or hold out) whole ARTISTS, not single clips.
"""
import numpy as np
import pandas as pd


def artist_bootstrap(correct, artist, n_boot=2000, seed=0):
    """Accuracy with a 95% interval from resampling whole artists.
    correct: True/False per clip. artist: artist id per clip. Returns (accuracy, low, high).
    Each bootstrap round draws artists with replacement, keeps all clips of the drawn artists,
    and recomputes the accuracy; the interval is the middle 95% of those values."""
    g = pd.DataFrame({"c": np.asarray(correct, float), "a": np.asarray(artist)}).groupby("a").c
    right, clips = g.sum().values, g.size().values             # per artist: clips right, clips in total
    pick = np.random.default_rng(seed).integers(0, len(right), (n_boot, len(right)))
    acc = right[pick].sum(1) / clips[pick].sum(1)
    return float(np.mean(correct)), float(np.percentile(acc, 2.5)), float(np.percentile(acc, 97.5))


def paired_difference(correct_a, correct_b, artist, n_boot=2000, seed=0):
    """Accuracy of model A minus model B on the SAME clips, with a 95% interval from resampling artists.
    Comparing on the same clips cancels most of the luck of which artists are in the set,
    so this interval is much narrower than the one around either accuracy. Returns (difference, low, high).
    If the interval excludes 0, the data can tell the two models apart."""
    d = np.asarray(correct_a, float) - np.asarray(correct_b, float)
    g = pd.DataFrame({"d": d, "a": np.asarray(artist)}).groupby("a").d
    net, clips = g.sum().values, g.size().values
    pick = np.random.default_rng(seed).integers(0, len(net), (n_boot, len(net)))
    diff = net[pick].sum(1) / clips[pick].sum(1)
    return float(d.mean()), float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))


def cv_predict(make_model, X, y, groups, n_splits=5, seed=0):
    """5-fold cross-validation: returns one prediction per clip, each made by a model that did not train on that
    clip's fold. `groups` says which clips must stay together in a fold:
      groups = artist ids     -> every artist's clips are in one fold, so each clip is predicted by a model that
                                 never heard its artist (like the official split);
      groups = np.arange(n)   -> every clip on its own, i.e. ordinary random folds, where other songs by the same
                                 artist are usually in the training folds.
    StratifiedGroupKFold also keeps the 8 genres balanced across folds. Columns are standardized inside each
    training fold. make_model() must return a fresh, unfitted scikit-learn model."""
    from joblib import Parallel, delayed
    from sklearn.model_selection import StratifiedGroupKFold

    def one_fold(train, held_out):
        mu, sd = X[train].mean(0), X[train].std(0) + 1e-9
        model = make_model().fit((X[train] - mu) / sd, y[train])
        return held_out, model.predict((X[held_out] - mu) / sd)

    pred = np.empty(len(y), dtype=object)
    cv = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
    # The five folds do not depend on each other, so they run at the same time (one per CPU core). Same numbers
    # as a plain loop, about four times sooner. Threads, not processes, so make_model can be a lambda.
    for held_out, p in Parallel(n_jobs=-1, prefer="threads")(delayed(one_fold)(tr, ho) for tr, ho in cv.split(X, y, groups)):
        pred[held_out] = p
    return pred


def biggest_artists(meta):
    """For each split and genre: number of clips, number of artists, and the artist with the most clips
    together with the share of that genre's clips they made."""
    rows = []
    for (split, genre), d in meta.groupby(["split", "genre"]):
        counts = d.artist.value_counts()
        rows.append({"split": split, "genre": genre, "clips": len(d), "artists": len(counts),
                     "biggest artist": counts.index[0], "their share": counts.iloc[0] / len(d)})
    return pd.DataFrame(rows)
