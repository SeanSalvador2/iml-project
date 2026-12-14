"""Additional evaluation on new artists in the official FMA-medium test split."""
import argparse
import json
import subprocess
from multiprocessing import Pool
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import euclidean_distances
from threadpoolctl import threadpool_limits

from audio import decode, logmel
from compare import audit
from dataset import load
from evaluation import evaluate
from extra_fma import candidates, cohorts, classify
from kernels import gram, predict
from run import REPO
from transfer import infer
from transfer_audio import MODEL, pool_patches, session, waveform_patches


def holdout(frame):
    """Require new artists, albums and audio descriptor rows versus both experiments."""
    new = (frame.subset == "medium") & (frame.split == "test")
    known = frame[~new]
    keep = new & frame.finite & (frame.album > 0) & (frame.artist > 0)
    for key in ("artist", "album", "fingerprint"):
        keep &= ~frame[key].isin(known[key])
    return known, frame[keep].rename(columns={"artist": "artist_id"})


def _start(archive, model):
    global source, network
    source, network = ZipFile(archive), session(model)


def _audio(tid):
    raw = source.read(f"fma_medium/{tid // 1000:03d}/{tid:06d}.mp3")
    try:
        x, rate = decode(raw)
        inputs = waveform_patches(x, rate)
    except (RuntimeError, ValueError, subprocess.SubprocessError) as err:
        return None, None, str(err)
    return pool_patches(network, inputs), logmel(x, rate), None


def baseline(root, meta, x, test, mels):
    """Use the original CNN checkpoint and reproduce the original hybrid SVM fit."""
    import torch
    from spectrogram import ClipNet, infer as cnn_infer
    torch.set_num_threads(3)
    checkpoint = torch.load(root / "cnn/clipnet.pt", map_location="cpu", weights_only=True)
    cnn = ClipNet(len(checkpoint["classes"]))
    cnn.load_state_dict(checkpoint["weights"])
    _, embeddings = cnn_infer(cnn, torch.from_numpy(mels).float(), checkpoint["mean"],
                              checkpoint["std"])
    with np.load(root / "cnn/embeddings.npz") as file:
        h = pd.DataFrame(file["embedding"], index=file["track_id"])
    known, descriptors = load(meta)
    dev = known[(known.split != "test") & known.index.isin(h.index)]
    old_ids = known.index[known.split == "test"]
    order = dev.index.append(old_ids)
    grid = pd.read_csv(root / "kernels/grid.csv")
    params = grid[(grid.model == "rbf") & grid.selected].iloc[0]

    def kernel(table, fresh):
        scaler = StandardScaler().fit(table.loc[dev.index])
        z = scaler.transform(table.loc[order])
        # Match compare.fusion's NumPy scalar and float32 distance arithmetic.
        # A Python float literal can round the embedding kernel differently.
        k = gram(z, len(dev), "rbf", params.scale)
        dist = euclidean_distances(scaler.transform(fresh), z[:len(dev)], squared=True)
        dist *= -params.scale / z.shape[1]
        return np.vstack([k, np.exp(dist, out=dist)])

    with threadpool_limits(limits=1, user_api="blas"):
        k = kernel(descriptors, x.loc[test.index])
        k += kernel(h, pd.DataFrame(embeddings, index=test.index))
        y = predict(k * 0.5, dev.genre.to_numpy(), params.C)
    prior = pd.read_csv(root / "test/predictions.csv", index_col="track_id")
    np.testing.assert_array_equal(y[:len(old_ids)], prior.loc[old_ids, "hybrid"])
    return y[len(old_ids):]


def score(test, guesses, classes, out):
    contrasts = [("transfer", "hybrid"), ("blend", "hybrid"), ("blend", "transfer")]
    evaluate(test, guesses, classes, out, contrasts=contrasts)
    audit(test, guesses, out)
    # Only seven target genres are represented. Avoid comparing eight-class
    # macro-F1 with a score that assigns a zero to the unsupported genre.
    for name in ("metrics", "paired"):
        path = out / f"{name}.csv"
        stats = pd.read_csv(path)
        stats.loc[:, ~stats.columns.str.startswith("macro_f1")].to_csv(path, index=False)
    print(pd.read_csv(out / "metrics.csv").round(4).to_string(index=False))


def replay(folder, out):
    saved = pd.read_csv(folder / "predictions.csv", index_col="track_id")
    old = pd.read_csv(folder.parents[1] / "test/predictions.csv", index_col="track_id")
    if saved.index.isin(old.index).any() or saved.artist_id.isin(old.artist_id).any():
        raise ValueError("Expected distinct test tracks and artists")
    guesses = {key: saved[key].to_numpy() for key in ("hybrid", "expanded", "transfer", "blend")}
    score(saved, guesses, sorted(old.genre.unique()), out)


def run(data, archive, results, workers):
    out = results / "transfer/medium"
    out.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as source:
        if not source.namelist():
            raise ValueError("Empty archive")
    session(data / "models" / MODEL)
    frame, x = candidates(data / "fma_metadata", include_medium_test=True)
    known, test = holdout(frame)
    _, dev, extra, _ = cohorts(known)
    print("Eligible", len(test), "tracks,", test.artist_id.nunique(), "artists", flush=True)
    with Pool(workers, initializer=_start, initargs=(archive, data / "models" / MODEL)) as pool:
        rows = pool.map(_audio, test.index, chunksize=4)
    skips = [(tid, err) for tid, (_, _, err) in zip(test.index, rows) if err is not None]
    pd.DataFrame(skips, columns=["track_id", "reason"]).to_csv(out / "skipped.csv", index=False)
    test = test.drop(index=[tid for tid, _ in skips])
    features, mels = zip(*[(x, mel) for x, mel, err in rows if err is None])
    trained = joblib.load(results / "transfer/audio.joblib")
    classes = trained["classes"]
    transfer = infer(trained, np.stack(features))[trained["head"]]
    fit = known.loc[dev | extra]
    # Recompute the same descriptor fit and check its original predictions before use.
    prior = pd.read_csv(results / "transfer/frozen_predictions.csv", index_col="track_id")
    query = prior.index.append(test.index)
    scores = classify(x.loc[fit.index].values, fit.genre.to_numpy(), x.loc[query].values, classes)
    np.testing.assert_array_equal(classes[scores[:len(prior)].argmax(1)], prior.expanded)
    expanded = scores[len(prior):]
    settings = json.loads((results / "transfer/selection.json").read_text())
    w = settings["expanded_weight"]
    guesses = {
        "hybrid": baseline(results / "hunter", data / "fma_metadata", x, test, np.stack(mels)),
        "expanded": classes[expanded.argmax(1)],
        "transfer": classes[transfer.argmax(1)],
        "blend": classes[((1 - w) * transfer + w * expanded).argmax(1)],
    }
    score(test, guesses, classes.tolist(), out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=REPO / "data")
    p.add_argument("--archive", type=Path, help="Path to official fma_medium.zip")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--replay", action="store_true")
    args = p.parse_args()
    if args.replay:
        replay(REPO / "hunter/reference/upgrade/medium", REPO / "results/transfer_replay/medium")
    else:
        run(args.data, args.archive or args.data / "fma_medium.zip", REPO / "results", args.workers)
