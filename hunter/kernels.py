"""One SVM comparison with three Mercer kernels on the same tracks."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from dataset import load, validate
from fma_data import BAD_SMALL

PENALTIES = (0.3, 1, 3, 10)


def embeddings(path, expected):
    """Reject refit features in the training-only stage, and align by track ID."""
    with np.load(path) as cache:
        table = pd.DataFrame(cache["embedding"], index=cache["track_id"])
    if not table.index.is_unique or not table.index.sort_values().equals(expected.sort_values()):
        raise ValueError(f"Unexpected track IDs for {path.name}")
    if not np.isfinite(table.values).all():
        raise ValueError("Nonfinite CNN features")
    return table.loc[expected]


def kernel(table, fit_ids, query_ids):
    """Training Gram matrix followed by query-to-training rows."""
    scaler = StandardScaler().fit(table.loc[fit_ids])
    data = scaler.transform(table.loc[fit_ids.append(query_ids)]).astype(np.float64)
    basis = data[:len(fit_ids)]
    width = 0.5 / data.shape[1]
    return rbf_kernel(data, basis, gamma=width), (scaler, basis, width)


def compare(descriptors, learned, labels, penalties, save=None):
    """Change only the representation. The combined kernel is a convex sum."""
    n = len(labels)
    for name in ("rbf", "cnn_svm", "combined"):
        if name == "combined":
            matrix = (descriptors + learned) / 2
        else:
            matrix = descriptors if name == "rbf" else learned
        for c in penalties:
            model = SVC(kernel="precomputed", C=c).fit(matrix[:n], labels)
            if save is not None and name == "cnn_svm":
                save(model)
            yield name, c, model.predict(matrix[n:])


def select(features, hidden, train, val, out):
    """Choose one common penalty by mean validation accuracy over the three kernels."""
    a, _ = kernel(features, train.index, val.index)
    b, _ = kernel(hidden, train.index, val.index)
    rows = []
    for name, c, pred in compare(a, b, train.genre.to_numpy(), PENALTIES):
        rows.append(dict(kernel=name, C=c, val_acc=val.genre.eq(pred).mean()))
        print(rows[-1], flush=True)
    grid = pd.DataFrame(rows)
    best = grid.groupby("C", sort=True).val_acc.mean().idxmax()
    grid["selected"] = grid.C == best
    grid.to_csv(out / "kernel_grid.csv", index=False)
    return float(best)


def run(tracks, features, folder, out):
    out.mkdir(parents=True, exist_ok=True)
    tracks = tracks.drop(index=BAD_SMALL, errors="ignore")
    validate(tracks)
    train, val, test = (tracks[tracks.split == s] for s in ("training", "validation", "test"))
    dev = pd.concat([train, val])
    selection = embeddings(folder / "selection.npz", dev.index)
    c = select(features, selection, train, val, out)

    # The final CNN, both scalers and all three SVMs now use the same development IDs.
    refit = embeddings(folder / "refit.npz", dev.index.append(test.index))
    a, _ = kernel(features, dev.index, test.index)
    b, transform = kernel(refit, dev.index, test.index)

    def save(model):
        joblib.dump((model, *transform), out / "audio_svm.joblib")

    result = pd.DataFrame(index=test.index)
    for name, _, pred in compare(a, b, dev.genre.to_numpy(), [c], save):
        result[name] = pred
    result.to_csv(out / "predictions.csv", index_label="track_id")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--meta-dir", type=Path, default=Path("data/fma_metadata"))
    p.add_argument("--cnn", type=Path, default=Path("results/course/cnn"))
    p.add_argument("--out", type=Path, default=Path("results/course/kernels"))
    args = p.parse_args()
    run(*load(args.meta_dir), args.cnn, args.out)
