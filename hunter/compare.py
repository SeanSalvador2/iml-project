"""Join frozen predictions by track ID and audit sensitivity to artist composition."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from dataset import load, small_tracks
from evaluation import evaluate
from kernels import gram, predict


def align(frame, test):
    if not frame.index.is_unique or not frame.index.sort_values().equals(test.index.sort_values()):
        raise ValueError("Predictions must cover exactly the official test track IDs")
    return frame.reindex(test.index)


def notebook_predictions(path, test):
    """Optional adapter for notebook 04's cnn_probs.npz."""
    with np.load(path, allow_pickle=False) as data:
        classes, ids, p, y = (data[k] for k in ("classes", "test_ids", "test", "y_test"))
    if p.shape != (len(ids), len(classes)) or (p < 0).any() or not np.allclose(p.sum(1), 1):
        raise ValueError("Invalid class probabilities")
    if set(classes) != set(test.genre) or len(classes) != test.genre.nunique():
        raise ValueError("Unexpected notebook genres")
    table = align(pd.DataFrame({"genre": classes[y], "notebook_cnn": classes[p.argmax(1)]},
                               index=ids), test)
    if not table.genre.equals(test.genre):
        raise ValueError("Notebook labels disagree with the official test set")
    return table.notebook_cnn.to_numpy()


def fusion(tracks, features, root):
    """Compare feature kernels with identical training rows and frozen hyperparameters."""
    with np.load(root / "cnn/embeddings.npz") as data:
        h = pd.DataFrame(data["embedding"], index=data["track_id"])
    if not h.index.is_unique or not h.index.isin(tracks.index).all():
        raise ValueError("Unexpected CNN embedding IDs")
    expected = tracks.index.difference(pd.read_csv(root / "cnn/skipped.csv").track_id)
    if not expected.equals(h.index.sort_values()):
        raise ValueError("Embeddings must cover all retained tracks")
    dev = tracks.loc[(tracks.split != "test") & tracks.index.isin(h.index)]
    test = tracks.index[tracks.split == "test"]
    grid = pd.read_csv(root / "kernels/grid.csv")
    params = grid[(grid.model == "rbf") & grid.selected].iloc[0]

    def kernel(table):
        x = StandardScaler().fit(table.loc[dev.index]).transform(table.loc[dev.index.append(test)])
        return gram(x, len(dev), "rbf", params.scale)

    k = kernel(features)
    y = dev.genre.to_numpy()
    matched = predict(k, y, params.C)
    k += kernel(h)
    k *= 0.5
    return {"matched": matched, "hybrid": predict(k, y, params.C)}


def audit(test, predictions, out):
    """Distinguish drawing a track uniformly from drawing an artist uniformly."""
    groups = test.groupby("genre")
    rows = []
    for genre, block in groups:
        counts = block.artist_id.value_counts()
        rows.append(dict(genre=genre, tracks=len(block), artists=len(counts),
                         top_artist_id=counts.index[0], top_tracks=counts.iloc[0],
                         top_share=counts.iloc[0] / len(block)))
    pd.DataFrame(rows).to_csv(out / "concentration.csv", index=False)
    artists = []
    per_genre = []
    for name, pred in predictions.items():
        correct = test.genre.eq(pred)
        by_artist = correct.groupby(test.artist_id).agg(["sum", "size", "mean"])
        loo = (correct.sum() - by_artist["sum"]) / (len(test) - by_artist["size"])
        artists.append(dict(model=name, track_accuracy=correct.mean(),
                            artist_accuracy=by_artist["mean"].mean(),
                            min_leave_one_out=loo.min(), max_leave_one_out=loo.max()))
        for genre, block in groups:
            score = correct.loc[block.index]
            per_genre.append(dict(model=name, genre=genre, track_recall=score.mean(),
                                  artist_recall=score.groupby(block.artist_id).mean().mean()))
    pd.DataFrame(artists).to_csv(out / "artist_sensitivity.csv", index=False)
    pd.DataFrame(per_genre).to_csv(out / "recall_weighting.csv", index=False)


def run(meta_dir, root, out, audio=False, notebook=None):
    tracks, features = load(meta_dir) if audio else (small_tracks(meta_dir), None)
    test = tracks[tracks.split == "test"]
    predictions = {}
    sources = ["kernels", "l1"] + (["cnn"] if audio else [])
    for source in sources:
        frame = pd.read_csv(root / source / "predictions.csv", index_col="track_id")
        if set(predictions).intersection(frame.columns):
            raise ValueError("Duplicate model names")
        predictions.update({col: s.to_numpy() for col, s in align(frame, test).items()})
    if audio:
        predictions.update(fusion(tracks, features, root))
    if notebook is not None:
        predictions["notebook_cnn"] = notebook_predictions(notebook, test)

    labels = sorted(tracks.genre.unique())
    evaluate(test, predictions, labels, out)
    audit(test, predictions, out)
    split = tracks.groupby(["split", "genre"]).artist_id.agg(tracks="size", artists="nunique")
    split.to_csv(out / "split.csv")
    print(pd.read_csv(out / "metrics.csv").round(4).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--meta-dir", type=Path, default=Path("data/fma_metadata"))
    p.add_argument("--root", type=Path, default=Path("results/hunter"))
    p.add_argument("--out", type=Path, default=Path("results/hunter/test"))
    p.add_argument("--audio", action="store_true")
    p.add_argument("--notebook", type=Path, help="Notebook 04 cnn_probs.npz")
    args = p.parse_args()
    run(args.meta_dir, args.root, args.out, args.audio, args.notebook)
