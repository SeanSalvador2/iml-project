"""Validation-only kernel study with a single refit per selected model."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from dataset import load
from fma_data import column_groups

C_GRID = (0.3, 1, 3, 10, 30)
SCALES = (0.125, 0.25, 0.5, 1, 2)
DIMS = (32, 128, 512, 2048, 8192)
SEEDS = (0, 1, 2)


def gram(x, n, kind, scale, groups=None):
    """Rows = all observations, columns = fitting observations only."""
    if kind == "poly":
        return (1 + (x @ x[:n].T) / x.shape[1]) ** 2
    if kind == "rbf":
        d = euclidean_distances(x, x[:n], squared=True)
        d *= -scale / x.shape[1]
        return np.exp(d, out=d)
    if kind == "balanced":
        # Each family contributes one PSD kernel regardless of its column count.
        total = np.zeros((len(x), n))
        names = np.unique(groups)
        for name in names:
            total += gram(x[:, groups == name], n, "rbf", scale)
        return total / len(names)
    raise ValueError(kind)


def fourier(x, gamma, dim, seed):
    """Paired sine and cosine map. Smaller D uses the same first D/2 frequencies."""
    if dim <= 0 or dim % 2:
        raise ValueError("D must be positive and even")
    rng = np.random.default_rng(seed)
    omega = rng.normal(scale=np.sqrt(2 * gamma), size=(dim // 2, x.shape[1]))
    angles = x @ omega.T
    return np.hstack([np.cos(angles), np.sin(angles)]) / np.sqrt(dim / 2)


def predict(k, y, c):
    n = len(y)
    model = SVC(kernel="precomputed", C=c, cache_size=256).fit(k[:n], y)
    return model.predict(k[n:])


def scores(y, pred):
    return dict(val_acc=np.mean(y == pred), val_macro_f1=f1_score(y, pred, average="macro"))


def choose(frame):
    # Predeclared order for accuracy ties.
    return frame.sort_values(["val_acc", "C", "scale"], ascending=[False, True, True]).iloc[0]


def tune(x, y, val, groups, out):
    rows = []
    for kind in ("rbf", "poly", "balanced"):
        for scale in (SCALES if kind != "poly" else (1,)):
            k = gram(x, len(y), kind, scale, groups)
            for c in (C_GRID if kind != "poly" else (0.1, 1, 10)):
                row = dict(model=kind, C=c, scale=scale, **scores(val, predict(k, y, c)))
                rows.append(row)
                print(row, flush=True)
            del k
    grid = pd.DataFrame(rows)
    best = {key: choose(frame) for key, frame in grid.groupby("model")}
    grid["selected"] = grid.index.isin([row.name for row in best.values()])
    grid.to_csv(out / "grid.csv", index=False)
    return best


def approximate(x, y, val, best, out):
    """Keep the SVM loss, C, and RBF bandwidth fixed across all approximations."""
    n = len(y)
    exact = gram(x, n, "rbf", best.scale)[n:].copy()
    rows = []
    for dim in DIMS:
        for seed in SEEDS:
            z = fourier(x, best.scale / x.shape[1], dim, seed)
            k = z @ z[:n].T
            rmse = np.sqrt(np.mean((k[n:] - exact) ** 2))
            row = dict(D=dim, seed=seed, kernel_rmse=rmse, **scores(val, predict(k, y, best.C)))
            rows.append(row)
            print(row, flush=True)
            del z, k
    runs = pd.DataFrame(rows)
    # Choose D on mean validation accuracy. Never select a lucky seed.
    dim = int(runs.groupby("D", sort=True).val_acc.mean().idxmax())
    runs["selected_dimension"] = runs.D == dim
    runs.to_csv(out / "fourier.csv", index=False)
    return dim


def ablate(x, y, val, groups, best, out):
    rows = []
    for group in np.unique(groups):
        for mode, mask in [("only", groups == group), ("without", groups != group)]:
            k = gram(x[:, mask], len(y), "rbf", best.scale)
            row = dict(group=group, mode=mode, columns=mask.sum(),
                       **scores(val, predict(k, y, best.C)))
            row["full_minus_subset"] = best.val_acc - row["val_acc"]
            rows.append(row)
            print(row, flush=True)
            del k
    pd.DataFrame(rows).to_csv(out / "ablation.csv", index=False)


def run(tracks, features, out):
    out.mkdir(parents=True, exist_ok=True)
    train, val, test = [tracks.loc[tracks.split == s] for s in ("training", "validation", "test")]
    dev = pd.concat([train, val])
    groups = column_groups(features)[0].to_numpy()
    x = StandardScaler().fit(features.loc[train.index]).transform(features.loc[dev.index])
    y, v = train.genre.to_numpy(), val.genre.to_numpy()
    best = tune(x, y, v, groups, out)
    dim = approximate(x, y, v, best["rbf"], out)
    ablate(x, y, v, groups, best["rbf"], out)

    # Final training includes validation. Do not consult test labels here.
    x = StandardScaler().fit(features.loc[dev.index]).transform(
        features.loc[dev.index.append(test.index)])
    y = dev.genre.to_numpy()
    preds = pd.DataFrame(index=test.index)
    preds["majority"] = dev.genre.mode().iloc[0]
    for kind, params in best.items():
        k = gram(x, len(y), kind, params.scale, groups)
        preds[kind] = predict(k, y, params.C)
        del k
    z = fourier(x, best["rbf"].scale / x.shape[1], dim, SEEDS[0])
    preds["rff"] = predict(z @ z[:len(y)].T, y, best["rbf"].C)
    preds.to_csv(out / "predictions.csv", index_label="track_id")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--meta-dir", type=Path, default=Path("data/fma_metadata"))
    p.add_argument("--out", type=Path, default=Path("results/hunter/kernels"))
    args = p.parse_args()
    run(*load(args.meta_dir), args.out)
