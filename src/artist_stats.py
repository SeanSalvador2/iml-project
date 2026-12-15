"""Artist-aware statistics used by the data-story notebook and later for model comparisons.

Why this file exists: clips by the same artist are not independent (same voice, instruments, studio). The official
test set has 800 clips but they come from far fewer artists, and a few artists own most of some genres. Treating the
800 clips as 800 independent coin flips makes every error bar too small. These helpers measure that and correct it.
"""
import numpy as np
import pandas as pd


def effective_count(counts):
    """(sum of counts)^2 / (sum of squared counts).
    Equals the number of groups when all groups are the same size, and is close to 1 when one group has almost
    everything. Used as 'effective number of artists' (same formula as the inverse Herfindahl index)."""
    c = np.asarray(counts, float)
    return c.sum() ** 2 / (c ** 2).sum()


def split_composition(meta):
    """One row per split and genre: clips, artists, the biggest artist and its share, effective artists."""
    rows = []
    for (s, g), d in meta.groupby(["split", "genre"]):
        n = d.artist_id.value_counts()
        rows.append(dict(split=s, genre=g, clips=len(d), artists=len(n),
                         biggest_artist=d.artist[d.artist_id == n.index[0]].iloc[0],
                         biggest_share=n.iloc[0] / len(d), effective_artists=effective_count(n.values)))
    return pd.DataFrame(rows)


def naive_se(correct):
    """Standard error of an accuracy if every clip were an independent coin flip: sqrt(p(1-p)/n)."""
    p = np.mean(correct)
    return np.sqrt(p * (1 - p) / len(correct))


def cluster_se(correct, groups):
    """Standard error of an accuracy when clips in one group (artist) are correlated.
    This is the cluster-robust ('sandwich') formula from Linear Models applied to the mean:
    sum the residuals inside each artist first, then treat those sums as the independent pieces."""
    correct = np.asarray(correct, float)
    e = pd.Series(correct - correct.mean()).groupby(np.asarray(groups)).sum().values
    G, n = len(e), len(correct)
    return np.sqrt(G / (G - 1) * (e ** 2).sum()) / n


def design_effect(correct, groups):
    """(cluster SE / naive SE)^2: how many times larger the variance is than the independent-clips formula says.
    n / design effect is the 'effective sample size'."""
    return (cluster_se(correct, groups) / naive_se(correct)) ** 2


def paired_diff(correct_a, correct_b, groups, n_boot=5000, seed=0):
    """Accuracy of model A minus model B on the same clips, with a 95% interval that resamples whole artists."""
    g = pd.DataFrame(dict(d=np.asarray(correct_a, float) - np.asarray(correct_b, float),
                          a=np.asarray(groups))).groupby("a").d
    d, m = g.sum().values, g.size().values
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(d), (n_boot, len(d)))
    bs = d[pick].sum(1) / m[pick].sum(1)
    return d.sum() / m.sum(), np.percentile(bs, [2.5, 97.5])


def variance_shares(X, genre, artist):
    """For each column of X: share of its variance between genres, and between artists within a genre.
    Nested one-way ANOVA: total = between-genre + between-artist-within-genre + within-artist.
    A column with a big genre share helps tell genres apart; a column with a big artist share mostly
    identifies the artist (a 'fingerprint')."""
    X = np.asarray(X, float)
    df = pd.DataFrame(X)
    grand = X.mean(0)
    tot = ((X - grand) ** 2).sum(0)
    gmean = df.groupby(np.asarray(genre)).transform("mean").values
    key = pd.Series(np.asarray(genre).astype(str)) + "|" + pd.Series(np.asarray(artist).astype(str))
    amean = df.groupby(key.values).transform("mean").values
    between_genre = ((gmean - grand) ** 2).sum(0) / tot
    between_artist = ((amean - gmean) ** 2).sum(0) / tot
    return pd.DataFrame({"genre_share": between_genre, "artist_within_genre_share": between_artist})


def knn_same_genre(Xq, yq, aq, Xref, yref, aref, k=10, exclude_same_artist=False, exclude_self=False):
    """Share of each query clip's k nearest reference clips (Euclidean, standardized features) with the same genre.
    exclude_same_artist=True forbids neighbours by the query's own artist: the gap between the two versions
    shows how much 'closeness' is really 'same artist'."""
    from sklearn.neighbors import NearestNeighbors
    extra = 1 if exclude_self else 0
    kk = min(len(Xref), k + extra + (200 if exclude_same_artist else 0))
    nn = NearestNeighbors(n_neighbors=kk).fit(Xref)
    _, idx = nn.kneighbors(Xq)
    out = np.empty(len(Xq))
    for i in range(len(Xq)):
        cand = idx[i, extra:]
        if exclude_same_artist:
            cand = cand[aref[cand] != aq[i]]
        out[i] = np.mean(yref[cand[:k]] == yq[i])
    return out
