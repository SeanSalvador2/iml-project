"""Controlled FMA training-set expansion using only the 518 audio descriptors."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.special import softmax
from sklearn.metrics import f1_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.preprocessing import QuantileTransformer

from dataset import FEATURE_GROUPS, load_tracks


def candidates(meta_dir, *, include_medium_test=False):
    raw = load_tracks(meta_dir)
    frame = raw.loc[:, [("artist", "id"), ("album", "id"), ("track", "genre_top"),
                        ("set", "split"), ("set", "subset")]].copy()
    del raw
    frame.columns = ["artist", "album", "genre", "split", "subset"]
    if not frame.index.is_unique or frame.index.hasnans:
        raise ValueError("Missing or duplicate track IDs")
    small = frame.subset == "small"
    train = frame.split == "training"
    classes = frame.loc[small & train, "genre"].unique()
    extra = frame.subset.isin(["medium", "large"]) & train & frame.genre.isin(classes)
    if include_medium_test:
        extra |= (frame.subset == "medium") & (frame.split == "test") & frame.genre.isin(classes)
    frame = frame.loc[small | extra].copy()
    chunks = pd.read_csv(Path(meta_dir) / "features.csv", index_col=0, header=[0, 1, 2],
                         chunksize=2048)
    with chunks:
        x = pd.concat([c.loc[c.index.isin(frame.index), list(FEATURE_GROUPS)].copy()
                       for c in chunks])
    if not x.index.is_unique or not x.columns.is_unique or x.shape[1] != 518:
        raise ValueError("Expected 518 unique FMA descriptors and unique track IDs")
    x = x.reindex(frame.index)
    frame["finite"] = np.isfinite(x.values).all(axis=1)
    frame["fingerprint"] = pd.util.hash_pandas_object(x, index=False)
    return frame, x


def cohorts(frame):
    """Freeze additional rows once. Exclude duplicate IDs, artists, albums and descriptor rows."""
    small = frame.subset == "small"
    train = small & (frame.split == "training")
    val = small & (frame.split == "validation")
    test = small & (frame.split == "test")
    if not frame.index.is_unique or not frame.loc[small, "finite"].all():
        raise ValueError("Invalid small track IDs or descriptors")
    if (frame.loc[~small, "split"] != "training").any():
        raise ValueError("Only additional training rows are permitted")
    audit = []

    def purge(label, keep, heldout):
        # Counts are sequential, hence disjoint even when exclusion reasons overlap.
        row = dict(cohort=label, candidates=int(keep.sum()))
        reasons = {
            "invalid_features": ~frame.finite,
            "unknown_group": ~(frame.artist.gt(0) & frame.album.gt(0)),
            **{f"shared_{col}": frame[col].isin(frame.loc[heldout, col])
               for col in ("artist", "album", "fingerprint")},
        }
        for name, exclude in reasons.items():
            row[name] = int((keep & exclude).sum())
            keep = keep & ~exclude
        audit.append({**row, "kept": int(keep.sum())})
        return keep

    base = purge("small_train", train, val | test)
    dev = purge("small_refit", train | val, test)
    extra = purge("extra", ~small, val | test)
    return base, dev, extra, pd.DataFrame(audit)


def classify(x, y, query, classes, per_class=192):
    """Class-balanced Nyström kernel ridge with a fixed score-to-softmax scale.

    For m landmarks L and A = K(X,L), solve
    (A'WA + 0.3 K(L,L) + 1e-6 I) B = A'W(Y - 1/k).
    W has unit mean and equal total weight per class. Fit rank normalization
    on the training matrix only. Return normalized scores, not calibrated odds.
    """
    normalize = QuantileTransformer(n_quantiles=min(len(x), 500), output_distribution="normal",
                                    subsample=len(x), random_state=3650)
    x = np.ascontiguousarray(np.clip(normalize.fit_transform(x), -3, 3))
    query = np.ascontiguousarray(np.clip(normalize.transform(query), -3, 3))
    target = (y[:, None] == classes).astype(float)
    count = target.sum(axis=0)
    if count.min() == 0:
        raise ValueError("Missing training class")
    weight = (target @ (len(y) / (len(classes) * count))) ** 0.5
    target -= 1 / len(classes)
    target *= weight[:, None]
    scores = []
    for seed, scale in [(3650, 0.35), (3651, 1.0)]:
        rng = np.random.default_rng(seed)
        indices = [rng.choice(np.flatnonzero(y == c), min(per_class, int(count.min())),
                              replace=False) for c in classes]
        centers = x[np.concatenate(indices)]
        gamma = scale / x.shape[1]
        lhs = 0.3 * rbf_kernel(centers, gamma=gamma)
        lhs.flat[::len(centers) + 1] += 1e-6
        rhs = np.zeros((len(centers), len(classes)))
        for start in range(0, len(y), 2048):
            rows = slice(start, start + 2048)
            a = rbf_kernel(x[rows], centers, gamma=gamma)
            a *= weight[rows, None]
            lhs += a.T @ a
            rhs += a.T @ target[rows]
        beta = solve(lhs, rhs, assume_a="pos")
        scores.append(rbf_kernel(query, centers, gamma=gamma) @ beta)
    return softmax(5 * np.mean(scores, axis=0), axis=1)


def run(meta_dir, out):
    out.mkdir(parents=True, exist_ok=True)
    frame, x = candidates(meta_dir)
    train, dev, extra, audit = cohorts(frame)
    audit.to_csv(out / "audit.csv", index=False)
    print(audit.to_string(index=False), flush=True)
    classes = np.array(sorted(frame.loc[train, "genre"].unique()), dtype=str)
    records = []
    for split, pool in [("validation", train), ("test", dev)]:
        held = frame.loc[frame.split == split]
        for name, rows in [("small", pool), ("expanded", pool | extra)]:
            fit = frame.loc[rows]
            counts = fit.groupby(["subset", "genre"], observed=True).size()
            counts.rename("n").to_csv(out / f"{name}_{split}_counts.csv")
            probs = classify(x.loc[rows].to_numpy(), fit.genre.to_numpy(),
                             x.loc[held.index].to_numpy(), classes)
            np.savez(out / f"{name}_{split}.npz", track_id=held.index.to_numpy(),
                     classes=classes, probs=probs)
            if split == "validation":
                pred = classes[probs.argmax(1)]
                correct = held.genre.eq(pred)
                records.append(dict(model=name, tracks=len(fit), artists=fit.artist.nunique(),
                                    accuracy=correct.mean(), macro_f1=f1_score(held.genre, pred, average="macro"),
                                    artist_accuracy=correct.groupby(held.artist).mean().mean()))
                print(records[-1], flush=True)
                pd.DataFrame(records).to_csv(out / "validation.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--meta-dir", type=Path, default=Path("data/fma_metadata"))
    p.add_argument("--out", type=Path, default=Path("results/extra"))
    args = p.parse_args()
    run(args.meta_dir, args.out)
