"""Track-level genre errors and paired confidence intervals by artist."""

import numpy as np
import pandas as pd


def _ratio(numer, denom):
    # Use the same fixed label set and zero-division convention as sklearn.
    return np.divide(numer, denom, out=np.zeros_like(numer, dtype=float), where=denom != 0)


def _scores(matrices):
    """Accuracy and macro-F1 for a batch of confusion matrices."""
    tp = matrices.diagonal(axis1=1, axis2=2)
    actual, predicted = matrices.sum(axis=2), matrices.sum(axis=1)
    return {
        "accuracy": tp.sum(axis=1) / actual.sum(axis=1),
        "macro_f1": _ratio(2 * tp, actual + predicted).mean(axis=1),
    }


def _intervals(scores):
    row = {}
    for metric, values in scores.items():
        row[metric] = values[0]
        row[metric + "_lo"], row[metric + "_hi"] = np.quantile(values[1:], [0.025, 0.975])
    return row


def _genre_errors(model, labels, cm):
    tp = cm.diagonal()
    fn, fp = cm.sum(axis=1) - tp, cm.sum(axis=0) - tp
    tn = cm.sum() - tp - fp - fn
    return pd.DataFrame({
        "model": model, "genre": labels, "support": tp + fn,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "fpr": _ratio(fp, fp + tn), "fnr": _ratio(fn, fn + tp),
        "precision": _ratio(tp, tp + fp), "recall": _ratio(tp, tp + fn),
        "f1": _ratio(2 * tp, 2 * tp + fp + fn),
    })


def evaluate(test, predictions, labels, out, *, draws=5000, seed=3650, contrasts=None):
    """Write test tables. Predictions must follow test row order.

    Resample artists uniformly with replacement, carrying along all their
    tracks. Scores remain track-weighted. Shared draws give paired intervals
    conditional on the fitted models. Each contrast is (reference, alternative).
    The original experiment defaults to the RBF comparisons.
    """
    if test.empty or test.index.hasnans or not test.index.is_unique:
        raise ValueError("Expected one test row per track ID")
    if test.artist_id.isna().any() or draws < 1:
        raise ValueError("Bootstrap requires complete artist IDs and positive draws")
    if not predictions or set(predictions) & {"track_id", "genre", "artist_id"}:
        raise ValueError("Provide model names distinct from metadata columns")
    if contrasts is None:
        if "rbf" not in predictions:
            raise ValueError("Include rbf or provide explicit contrasts")
        contrasts = [("rbf", name) for name in predictions if name != "rbf"]
        if "hybrid" in predictions and "matched" in predictions:
            contrasts.append(("hybrid", "matched"))
    if any(a not in predictions or b not in predictions for a, b in contrasts):
        raise ValueError("Unknown model in requested contrast")

    def encode(values):
        if np.shape(values) != (len(test),):
            raise ValueError("Expected one genre per test track")
        codes = pd.Categorical(values, categories=labels).codes
        if (codes < 0).any():
            raise ValueError("Unknown or missing genre")
        return codes

    table = test[["artist_id", "genre"]].copy()
    truth = encode(table.genre)
    guesses = {model: encode(values) for model, values in predictions.items()}
    artists, group = np.unique(table.artist_id, return_inverse=True)
    n, k = len(artists), len(labels)
    # Each row counts how often each artist was drawn. Row zero represents
    # the observed test set, with every artist present exactly once.
    weights = np.ones((draws + 1, n))
    weights[1:] = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=draws)

    out.mkdir(parents=True, exist_ok=True)
    scores, errors = {}, []
    for model, pred in guesses.items():
        table[model] = np.asarray(predictions[model])
        by_artist = np.zeros((n, k, k), dtype=int)
        np.add.at(by_artist, (group, truth, pred), 1)
        sampled = (weights @ by_artist.reshape(n, k * k)).reshape(-1, k, k)
        scores[model] = _scores(sampled)
        cm = by_artist.sum(axis=0)
        errors.append(_genre_errors(model, labels, cm))
        frame = pd.DataFrame(cm, index=pd.Index(labels, name="true_genre"), columns=labels)
        frame.to_csv(out / f"confusion_{model}.csv")
        normalized = frame.div(frame.sum(axis=1), axis=0).fillna(0)
        normalized.to_csv(out / f"confusion_normalized_{model}.csv")

    table.to_csv(out / "predictions.csv", index_label="track_id")
    pd.concat(errors).to_csv(out / "per_genre.csv", index=False)
    metrics = [{"model": name, **_intervals(values)} for name, values in scores.items()]
    pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)
    paired = []
    for reference, name in contrasts:
        delta = {metric: scores[reference][metric] - v for metric, v in scores[name].items()}
        paired.append({"reference": reference, "alternative": name, **_intervals(delta)})
    columns = ["reference", "alternative", *_intervals(next(iter(scores.values())))]
    pd.DataFrame(paired, columns=columns).to_csv(out / "paired.csv", index=False)
