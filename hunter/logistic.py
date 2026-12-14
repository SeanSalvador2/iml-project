"""L1 multinomial softmax benchmark on standardized FMA features."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import log_softmax
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from dataset import FEATURE_GROUPS, load, validate
from fma_data import BAD_SMALL


def fit_l1(X, y, C, initial=None, tol=1e-6, max_iter=10000):
    """Minimize mean NLL + ||W||_1/(n*C) with an unpenalized intercept.

    X includes a final column of ones, y is one-hot. Accelerated proximal
    gradient uses a quadratic upper bound on the smooth loss. Check the
    largest absolute KKT violation on the actual, unextrapolated iterate.
    """
    n = len(X)
    penalty = np.full((X.shape[1], 1), 1.0 / (n * C))
    penalty[-1] = 0.0
    w = np.zeros((X.shape[1], y.shape[1])) if initial is None else initial.copy()
    z, logits = w, X @ w
    extrapolated = logits
    step = 1.0
    rows = np.arange(n), y.argmax(axis=1)
    for iteration in range(1, max_iter + 1):
        logp = log_softmax(extrapolated, axis=1)
        loss = -logp[rows].mean()
        grad = X.T @ (np.exp(logp) - y) / n
        step *= 1.05
        while True:
            u = z - step * grad
            candidate = np.sign(u) * np.maximum(np.abs(u) - step * penalty, 0)
            delta = candidate - z
            scores = X @ candidate
            log_new = log_softmax(scores, axis=1)
            new_loss = -log_new[rows].mean()
            bound = loss + (grad * delta).sum() + (delta * delta).sum() / (2 * step)
            if new_loss <= bound + 1e-14:
                break
            step *= 0.5
            if step < 1e-14:
                raise ArithmeticError("L1 line search failed")

        if iteration == 1 or iteration % 10 == 0 or iteration == max_iter:
            g = X.T @ (np.exp(log_new) - y) / n
            residual = np.where(candidate == 0, np.maximum(np.abs(g) - penalty, 0),
                                np.abs(g + penalty * np.sign(candidate))).max()
            if residual <= tol:
                return candidate, dict(
                    iterations=iteration, max_kkt=residual,
                    objective=new_loss + (penalty * np.abs(candidate)).sum(),
                    n_features_used=np.any(candidate[:-1] != 0, axis=1).sum(),
                    n_nonzero_coefs=np.count_nonzero(candidate[:-1]),
                )
        # Restart acceleration if momentum points uphill.
        momentum = 0 if (delta * (candidate - w)).sum() < 0 else (iteration - 1) / (iteration + 2)
        z = candidate + momentum * (candidate - w)
        extrapolated = scores + momentum * (scores - logits)
        w, logits = candidate, scores
    raise RuntimeError(f"L1 did not converge for C={C}, KKT residual {residual}")


def design(features, fit, predict):
    """Fit preprocessing on the current estimation sample alone."""
    scaler = StandardScaler().fit(features.loc[fit])
    return tuple(np.column_stack((scaler.transform(features.loc[idx]), np.ones(idx.sum())))
                 for idx in (fit, predict))


def export_coefficients(coefs, out):
    """A one-SD change shifts each logit. Only differences affect probabilities."""
    by_feature = coefs.groupby(["feature", "statistic", "number"])["coefficient"]
    k = coefs.genre.nunique()
    # Average change in log(p_genre / p_other) over every other class.
    coefs["vs_rest_mean"] = (k * coefs.coefficient - by_feature.transform("sum")) / (k - 1)
    coefs.to_csv(out / "coefficients.csv", index=False)
    ranked = coefs.sort_values("vs_rest_mean", key=np.abs, ascending=False)
    ranked[ranked.vs_rest_mean != 0].groupby("genre").head(5).sort_values(
        "genre", kind="stable").to_csv(out / "top_coefficients.csv", index=False)


def run(tracks, features, out, grid=np.logspace(-3, 0, 9)):
    out.mkdir(parents=True, exist_ok=True)
    train, val, test = (tracks.split == split for split in ("training", "validation", "test"))
    labels = np.unique(tracks.loc[train, "genre"])

    def targets(idx):
        return (tracks.loc[idx, "genre"].to_numpy()[:, None] == labels).astype(float)

    X, V = design(features, train, val)
    y = targets(train)
    truth = tracks.loc[val, "genre"].to_numpy()
    path, w = [], None
    fitted = []
    for C in sorted(grid):
        w, info = fit_l1(X, y, C, initial=w)
        fitted.append(w)
        pred = labels[(V @ w).argmax(axis=1)]
        path.append(dict(C=C, val_acc=np.mean(pred == truth),
                         val_macro_f1=f1_score(truth, pred, average="macro"), **info))
        print(f"L1 C={C:.5g}, val_acc={path[-1]['val_acc']:.5f}, "
              f"max_kkt={info['max_kkt']:.2e}", flush=True)
    path = pd.DataFrame(path)
    best = path.val_acc.idxmax()  # Smallest C in an accuracy tie.
    path["selected"] = path.index == best
    path.to_csv(out / "path.csv", index=False)
    # Keep all columns within a family together when shuffling validation tracks.
    w_val = fitted[best]
    base = np.mean(labels[(V @ w_val).argmax(1)] == truth)
    groups = np.array([FEATURE_GROUPS[col[0]] for col in features.columns] + [None], dtype=object)
    rng = np.random.default_rng(3650)
    order = [rng.permutation(len(V)) for _ in range(20)]
    importance = []
    for family in sorted(set(groups[:-1])):
        mask = groups == family
        drops = []
        for perm in order:
            shuffled = V.copy()
            shuffled[:, mask] = V[perm][:, mask]
            drops.append(base - np.mean(labels[(shuffled @ w_val).argmax(1)] == truth))
        importance.append(dict(family=family, columns=mask.sum(), accuracy_drop=np.mean(drops)))
    pd.DataFrame(importance).to_csv(out / "importance.csv", index=False)

    C = path.loc[best, "C"]
    X, T = design(features, train | val, test)
    w, info = fit_l1(X, targets(train | val), C)
    pd.DataFrame([dict(C=C, **info)]).to_csv(out / "refit.csv", index=False)
    pred = labels[(T @ w).argmax(axis=1)]
    pd.DataFrame({"track_id": tracks.index[test], "l1": pred}).to_csv(out / "predictions.csv", index=False)
    coefs = pd.DataFrame([
        (genre, FEATURE_GROUPS[f], f, stat, number, w[i, j])
        for j, genre in enumerate(labels)
        for i, (f, stat, number) in enumerate(features.columns)
    ], columns=["genre", "group", "feature", "statistic", "number", "coefficient"])
    export_coefficients(coefs, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--meta-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tracks, features = load(args.meta_dir)
    tracks = tracks.drop(index=BAD_SMALL, errors="ignore")
    validate(tracks)
    run(tracks, features.loc[tracks.index], args.out)
