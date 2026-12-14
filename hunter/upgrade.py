"""Fit the new models, replay their predictions or classify a local clip."""
import argparse
from pathlib import Path

import pandas as pd

from compare import align, audit
from evaluation import evaluate
from run import HERE, REPO, script
from transfer_figures import draw

OUT = REPO / "results" / "transfer"
REF = HERE / "reference"


def compare(frozen, out):
    prior = pd.read_csv(REF / "test/predictions.csv", index_col="track_id")
    new = align(pd.read_csv(frozen, index_col="track_id"), prior)
    expected = {"small", "expanded", "transfer"}
    if set(new.columns) not in (expected, expected | {"blend"}):
        raise ValueError("Expected the two FMA controls, transfer, and optionally their blend")
    pairs = [("expanded", "small"), ("expanded", "hybrid"), ("transfer", "hybrid"),
             ("transfer", "expanded")]
    if "blend" in new:
        pairs.extend([("blend", "hybrid"), ("blend", "transfer")])
    predictions = {"hybrid": prior.hybrid.to_numpy(), **{k: new[k].to_numpy() for k in new}}
    evaluate(prior, predictions, sorted(prior.genre.unique()), out, contrasts=pairs)
    audit(prior, predictions, out)
    draw(out, out)
    print(pd.read_csv(out / "metrics.csv").round(4).to_string(index=False))
    print(pd.read_csv(out / "paired.csv").round(4).to_string(index=False))


def classify(path, data):
    # Only use the artifact trained in this local checkout.
    import joblib
    from transfer import infer
    from transfer_audio import encode, MODEL, session
    trained = joblib.load(OUT / "audio.joblib")
    x = encode(session(data / "models" / MODEL), path.read_bytes())
    scores = infer(trained, x[None, :])[trained["head"]][0]
    return pd.Series(scores, index=trained["classes"]).sort_values(ascending=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--replay", action="store_true", help="Use checked-in predictions only")
    modes.add_argument("--clip", type=Path, help="Run the locally fitted raw-audio head")
    modes.add_argument("--rescore", action="store_true", help="Score a local run without retraining")
    p.add_argument("--download", action="store_true", help="Fetch missing official archives and ONNX graph")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--data", type=Path, default=REPO / "data")
    args = p.parse_args()
    if args.replay:
        compare(REF / "upgrade/frozen_predictions.csv", REPO / "results/transfer_replay")
    elif args.clip:
        print(classify(args.clip, args.data).to_string(float_format="{:.2%}".format))
    else:
        if not args.rescore:
            script("transfer_audio", "--data", args.data, "--out", OUT / "embeddings",
                   "--workers", str(args.workers), *(["--download"] if args.download else []))
            meta = args.data / "fma_metadata"
            extra = OUT.parent / "extra"
            script("extra_fma", "--meta-dir", meta, "--out", extra, threads=2)
            script("transfer", "--meta-dir", meta, "--extra", extra, "--root", OUT, threads=2)
        compare(OUT / "frozen_predictions.csv", OUT / "test")
