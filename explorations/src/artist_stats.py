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


def artist_bootstrap(correct, groups, n_boot=5000, seed=0, level=0.95):
    """Accuracy with a percentile interval that resamples whole artists (keeps every clip of a drawn artist).
    Returns (accuracy, lo, hi, bootstrap standard deviation)."""
    g = pd.DataFrame(dict(c=np.asarray(correct, float), a=np.asarray(groups))).groupby("a").c
    k, m = g.sum().values, g.size().values
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(k), (n_boot, len(k)))
    bs = k[pick].sum(1) / m[pick].sum(1)
    lo, hi = np.percentile(bs, [50 * (1 - level), 100 - 50 * (1 - level)])
    return k.sum() / m.sum(), lo, hi, bs.std()


def artist_average(correct, groups):
    """Accuracy where every artist counts once: average the per-artist accuracies.
    An artist with 91 clips then weighs the same as an artist with 1 clip."""
    return pd.Series(np.asarray(correct, float)).groupby(np.asarray(groups)).mean().mean()


def leave_one_artist_out(correct, groups):
    """For each artist: accuracy of the split with that artist removed, minus the accuracy with everyone in.
    Large values mean one artist moves the headline number by that much on its own (a jackknife by artist)."""
    correct, groups = np.asarray(correct, float), np.asarray(groups)
    g = pd.DataFrame(dict(c=correct, a=groups)).groupby("a").c
    k, m = g.sum(), g.size()
    return ((k.sum() - k) / (m.sum() - m) - k.sum() / m.sum()).sort_values()


def planned_se(p, rho, clips_per_artist, n_clips):
    """Standard error a test set WOULD have with n_clips spread evenly, clips_per_artist each, if two clips of one
    artist are right or wrong together with correlation rho (Kish's design effect 1 + (m - 1) rho)."""
    return np.sqrt(p * (1 - p) / n_clips * (1 + (clips_per_artist - 1) * rho))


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


# ---------------------------------------------------------------- grouped cross-validation ----------
def artist_folds(y, groups, n_splits=5, seed=0):
    """Fold number (0..n_splits-1) for every clip, keeping each group (artist) in a single fold and the genres
    balanced across folds. Same splitter and seed as oof_scores below, so scores from different models (518-column
    models here, the CNN in src/cnn.py, pretrained embeddings) line up fold for fold when they are given the same
    clips in the same order."""
    from sklearn.model_selection import StratifiedGroupKFold
    fold = np.empty(len(y), int)
    cv = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
    for k, (_, te_i) in enumerate(cv.split(np.zeros((len(y), 1)), y, groups)):
        fold[te_i] = k
    return fold


def oof_scores(make_model, X, y, groups, n_splits=5, repeats=1, seed=0):
    """Out-of-fold class scores for every clip.
    `groups` decides what must stay together in one fold: artist ids (honest), album ids, or np.arange(n)
    (every clip alone = an ordinary random split, which lets same-artist clips sit on both sides).
    Standardization is fit inside each training fold, so no information from the held-out fold leaks in.
    Returns S (repeats, n, classes), fold (repeats, n), classes."""
    from sklearn.model_selection import StratifiedGroupKFold
    classes = np.unique(y)
    S = np.zeros((repeats, len(y), len(classes))); fold = np.zeros((repeats, len(y)), int)
    for r in range(repeats):
        cv = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed + r)
        for k, (tr_i, te_i) in enumerate(cv.split(X, y, groups)):
            mu, sd = X[tr_i].mean(0), X[tr_i].std(0) + 1e-9
            m = make_model().fit((X[tr_i] - mu) / sd, y[tr_i])
            Xt = (X[te_i] - mu) / sd
            S[r, te_i] = m.predict_proba(Xt) if hasattr(m, "predict_proba") else m.decision_function(Xt)
            fold[r, te_i] = k
    return S, fold, classes


def softmax(S, T=1.0):
    Z = S / T
    Z = Z - Z.max(1, keepdims=True)
    P = np.exp(Z)
    return P / P.sum(1, keepdims=True)


def fit_temperature(S, y_idx, log_scores=False):
    """Temperature T minimizing the negative log-likelihood of softmax(S / T) (temperature scaling).
    For probability outputs pass log_scores=True so S is turned into log-probabilities first."""
    from scipy.optimize import minimize_scalar
    L = np.log(np.clip(S, 1e-12, 1)) if log_scores else S
    nll = lambda logT: -np.log(softmax(L, np.exp(logT))[np.arange(len(y_idx)), y_idx] + 1e-12).mean()
    return float(np.exp(minimize_scalar(nll, bounds=(-4, 4), method="bounded").x))


def ece(P, y_idx, n_bins=10):
    """Expected calibration error: average |confidence - accuracy| over confidence bins, weighted by bin size."""
    conf, pred = P.max(1), P.argmax(1)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    return sum(np.abs(conf[bins == b].mean() - (pred[bins == b] == y_idx[bins == b]).mean()) * (bins == b).mean()
               for b in range(n_bins) if (bins == b).any())


def fit_betabinom(k, n):
    """Beta-binomial model for per-artist correct counts (k correct out of n clips per artist).
    Each artist has its own accuracy drawn from a Beta with mean mu and within-artist correlation rho.
    mu estimates the accuracy on a NEW artist (each artist counts once, not each clip). The likelihood-ratio test
    compares with the plain binomial (rho = 0, clips independent); rho = 0 is on the boundary, so the p-value uses
    a 50:50 mixture of a point mass at 0 and chi-square(1)."""
    from scipy.special import betaln
    from scipy.optimize import minimize
    from scipy.stats import chi2
    k, n = np.asarray(k, float), np.asarray(n, float)

    def nll(t):
        mu, rho = 1 / (1 + np.exp(-t[0])), 1 / (1 + np.exp(-t[1]))
        a, b = mu * (1 - rho) / rho, (1 - mu) * (1 - rho) / rho
        return -(betaln(k + a, n - k + b) - betaln(a, b)).sum()
    r = minimize(nll, [0.0, -1.0], method="Nelder-Mead")
    mu, rho = 1 / (1 + np.exp(-r.x))
    p = k.sum() / n.sum()
    ll_binom = (k * np.log(p) + (n - k) * np.log(1 - p)).sum()      # binomial coefficients cancel in the ratio
    lrt = max(0.0, 2 * (-r.fun - ll_binom))
    return dict(new_artist_accuracy=mu, clip_accuracy=p, rho=rho, lrt=lrt, p_value=0.5 * chi2.sf(lrt, 1))


def conformal_sets(P_cal, y_cal, art_cal, P_new, alpha=0.10):
    """Split-conformal prediction sets calibrated ACROSS ARTISTS.
    Score = 1 - probability of the true genre. Clips are not exchangeable (one artist's clips move together),
    artists are, so every calibration artist gets total weight 1. Returns a boolean matrix (clip x genre)."""
    s = 1 - P_cal[np.arange(len(y_cal)), y_cal]
    art = pd.Series(np.asarray(art_cal))
    w = 1 / art.map(art.value_counts()).values
    G = art.nunique()
    q_level = min(1.0, (1 - alpha) * (G + 1) / G)
    o = np.argsort(s)
    cw = np.cumsum(w[o]) / w.sum()
    q = s[o][min(np.searchsorted(cw, q_level), len(s) - 1)]
    return P_new >= 1 - q
