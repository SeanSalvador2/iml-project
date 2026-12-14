"""Validation selection and final fit for the frozen-audio and expanded-FMA experiments."""
from pathlib import Path
import argparse
import json

import joblib
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.preprocessing import normalize
from sklearn.svm import SVC

from audio import BAD_SMALL
from extra_fma import candidates, cohorts

# Keep these settings fixed before seeing the new test predictions.
CANDIDATES = ("mean_logit", "pooled_logit", "pooled_svm", "average")
BLENDS = (0.0, 0.25, 0.50, 0.75)


def representation(x, center, mean_only=False):
    """Center on training data. Allocate squared length 60/20/20 across blocks."""
    x = x.astype(np.float64)
    x[:, 2560:] = np.sqrt(np.maximum(x[:, 2560:], 0))
    if center is None:
        center = x.mean(axis=0)
    x -= center
    mu = normalize(x[:, :1280])
    if mean_only:
        return mu, center
    sd = normalize(x[:, 1280:2560])
    tags = normalize(x[:, 2560:])
    return np.hstack([np.sqrt(0.6) * mu, np.sqrt(0.2) * sd, np.sqrt(0.2) * tags]), center


def fit(x, labels, names):
    """Fit the requested heads. The average uses just the two pooled heads."""
    models = {}
    needed = set(names)
    if "average" in needed:
        needed.update(["pooled_logit", "pooled_svm"])
    for mean_only, key in [(True, "mean_logit"), (False, "pooled_logit")]:
        z, center = representation(x, None, mean_only)
        if key in needed:
            model = LogisticRegression(C=10, class_weight="balanced", max_iter=800, tol=1e-6)
            models[key] = model.fit(z, labels)
    if "pooled_svm" in needed:
        svm = SVC(kernel="precomputed", C=3, class_weight="balanced", decision_function_shape="ovo")
        models["pooled_svm"] = svm.fit(rbf_kernel(z, gamma=0.5), labels)
        models["basis"] = z.astype(np.float32)
    models["center"] = center
    models["classes"] = np.unique(labels)
    return models


def svm_scores(margins, k):
    """Each pair contributes opposite signed margins to its two classes.

    Softmax with a fixed scale makes normalized votes for blending. These
    scores are not calibrated probabilities.
    """
    a, b = np.triu_indices(k, 1)
    votes = np.eye(k)[a] - np.eye(k)[b]
    return softmax(4 * (margins @ votes) / (k - 1), axis=1)


def infer(models, features):
    out = {}
    for key in ("mean_logit", "pooled_logit", "pooled_svm"):
        if key not in models:
            continue
        z, _ = representation(features, models["center"], key == "mean_logit")
        if key == "pooled_svm":
            kernel = rbf_kernel(z, models["basis"], gamma=0.5)
            margins = models[key].decision_function(kernel)
            out[key] = svm_scores(margins, len(models["classes"]))
        else:
            out[key] = models[key].predict_proba(z)
    if "pooled_svm" in out and "pooled_logit" in out:
        out["average"] = (out["pooled_logit"] + out["pooled_svm"]) / 2
    return out


def aligned(values, ids, expected):
    index = pd.Index(ids)
    if not index.is_unique or not index.sort_values().equals(expected.sort_values()):
        raise ValueError("Track IDs do not exactly cover the expected split")
    if not np.isfinite(values).all() or len(values) != len(ids):
        raise ValueError("Invalid arrays")
    return values[index.get_indexer(expected)]


def read_scores(path, expected, classes):
    with np.load(path) as file:
        if not np.array_equal(file["classes"], classes):
            raise ValueError("Class order mismatch")
        scores = aligned(file["probs"], file["track_id"], expected)
    if scores.shape != (len(expected), len(classes)) or (scores < 0).any() or not np.allclose(
            scores.sum(1), 1):
        raise ValueError("Invalid class scores")
    return scores


def read_audio(folder, frame, split):
    expected = frame.index[(frame.subset == "small") & (frame.split == split)
                           & ~frame.index.isin(BAD_SMALL)]
    with np.load(folder / f"{split}.npz") as data:
        x = aligned(data["features"], data["track_id"], expected)
    if x.shape != (len(expected), 2960):
        raise ValueError("Invalid audio representation")
    return pd.DataFrame(x, index=expected)


def select(audio, expanded, classes, val):
    """Select the audio head first, then choose a blend with the expanded model."""
    records = []

    def measure(name, w, p):
        pred = classes[p.argmax(axis=1)]
        correct = val.genre.eq(pred)
        artist = correct.groupby(val.artist).mean().mean()
        records.append(dict(head=name, expanded_weight=w, accuracy=correct.mean(),
                            artist_accuracy=artist, macro_f1=f1_score(val.genre, pred, average="macro"),
                            criterion=0.75 * correct.mean() + 0.25 * artist))

    def rank(row):
        return (row["criterion"], row["macro_f1"], -row["expanded_weight"])

    for name in CANDIDATES:
        measure(name, 0.0, audio[name])
    best = max(records, key=rank)["head"]
    for w in BLENDS[1:]:
        measure(best, w, (1 - w) * audio[best] + w * expanded)
    chosen = max(records, key=rank)
    for row in records:
        row["selected"] = row is chosen
    return best, chosen["expanded_weight"], pd.DataFrame(records)


def run(meta, extra, root, select_only=False):
    root.mkdir(exist_ok=True, parents=True)
    frame, features = candidates(meta)
    train, dev, _, _ = cohorts(frame)
    del features
    folder = root / "embeddings"
    small = frame.subset == "small"
    val = frame.loc[small & (frame.split == "validation")]
    base = frame.loc[train & ~frame.index.isin(BAD_SMALL)]
    x = read_audio(folder, frame, "training")
    v = read_audio(folder, frame, "validation")
    models = fit(x.loc[base.index].values, base.genre.to_numpy(), CANDIDATES)
    classes = models["classes"]
    val_scores = infer(models, v.loc[val.index].values)
    expanded = read_scores(extra / "expanded_validation.npz", val.index, classes)
    head, weight, grid = select(val_scores, expanded, classes, val)
    grid.to_csv(root / "validation.csv", index=False)
    refit = frame.loc[dev & ~frame.index.isin(BAD_SMALL)]
    choice = dict(head=head, expanded_weight=weight, n_train=len(base), n_refit=len(refit))
    (root / "selection.json").write_text(json.dumps(choice, indent=2) + "\n")
    print(grid.to_string(index=False), flush=True)
    print(choice, flush=True)
    if select_only:
        return

    # Only after writing the selection, refit and open the test arrays.
    del models
    fitted = fit(pd.concat([x, v]).loc[refit.index].values, refit.genre.to_numpy(), [head])
    fitted["head"] = head
    joblib.dump(fitted, root / "audio.joblib")
    test_ids = frame.index[small & (frame.split == "test")]
    t = read_audio(folder, frame, "test")
    audio = infer(fitted, t.loc[test_ids].values)[head]
    predictions = pd.DataFrame(index=test_ids)
    small_scores = read_scores(extra / "small_test.npz", test_ids, classes)
    extra_scores = read_scores(extra / "expanded_test.npz", test_ids, classes)
    predictions["small"] = classes[small_scores.argmax(axis=1)]
    predictions["expanded"] = classes[extra_scores.argmax(axis=1)]
    predictions["transfer"] = classes[audio.argmax(axis=1)]
    if weight:
        blend = (1 - weight) * audio + weight * extra_scores
        predictions["blend"] = classes[blend.argmax(axis=1)]
    predictions.to_csv(root / "frozen_predictions.csv", index_label="track_id")
    pd.DataFrame(audio, index=test_ids, columns=classes).to_csv(root / "audio_scores.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--meta-dir", type=Path, default=Path("data/fma_metadata"))
    p.add_argument("--extra", type=Path, default=Path("results/extra"))
    p.add_argument("--root", type=Path, default=Path("results/transfer"))
    p.add_argument("--select-only", action="store_true")
    args = p.parse_args()
    run(args.meta_dir, args.extra, args.root, args.select_only)
