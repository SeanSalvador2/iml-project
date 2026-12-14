"""Reproduce the FMA experiments from the team checkout or replay the saved predictions."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from urllib.request import urlretrieve
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
SHA1 = {"fma_metadata.zip": "f0df49ffe5f2a6008d7dc83c6915b31835dfe733",
        "fma_small.zip": "ade154f733639d52e35e32f5593efe5be76c6d70"}


def verify(path, digest):
    h = hashlib.sha1()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    if h.hexdigest() != digest:
        raise ValueError(f"Checksum mismatch for {path}. Check the file before retrying.")


def archive(folder, name, download):
    path = folder / name
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"Missing {path}. Pass --download to fetch the official archive.")
        folder.mkdir(parents=True, exist_ok=True)
        print("Downloading", name, flush=True)
        temp = path.with_suffix(".zip.part")
        urlretrieve("https://os.unil.cloud.switch.ch/fma/" + name, temp)
        verify(temp, SHA1[name])
        temp.replace(path)
    else:
        verify(path, SHA1[name])
    return path


def metadata(folder, download):
    meta = folder / "fma_metadata"
    files = {"tracks.csv": "e65cfe18cbba4e37921b58ea5293c2510329de75",
             "features.csv": "b7f2339016af1c31e0293cef18383906992b160c"}
    missing = [key for key in files if not (meta / key).is_file()]
    if missing:
        with ZipFile(archive(folder, "fma_metadata.zip", download)) as source:
            # Keep a fresh FMA metadata directory usable by the shared notebooks.
            for name in source.namelist():
                if name.startswith("fma_metadata/") and not (folder / name).exists():
                    source.extract(name, folder)
    for key, digest in files.items():
        verify(meta / key, digest)
    return meta


def script(name, *args, threads=1):
    env = dict(os.environ, OPENBLAS_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
               OMP_NUM_THREADS="1")
    subprocess.run([sys.executable, HERE / (name + ".py"), *args], env=env, check=True)


def score(data, plot_data, out):
    from evaluation import evaluate
    from figures import draw
    models = ["l1", "rbf", "cnn_svm", "combined"]
    predictions = {name: data[name].to_numpy() for name in models}
    evaluate(data, predictions, sorted(data.genre.unique()), out,
             contrasts=[("combined", "rbf"), ("combined", "cnn_svm"), ("rbf", "l1")])
    draw(plot_data, out)
    print((out / "metrics.csv").read_text())


def summarize(meta, root):
    """Join on IDs and require the same test tracks for every method."""
    import pandas as pd
    from dataset import small_tracks
    tracks = small_tracks(meta)
    test = tracks.loc[tracks.split == "test", ["artist_id", "genre"]]
    for folder in ("l1", "kernels"):
        pred = pd.read_csv(root / folder / "predictions.csv", index_col="track_id")
        if not pred.index.is_unique or not pred.index.sort_values().equals(test.index.sort_values()):
            raise ValueError(f"Test IDs do not match in {folder}")
        test = test.join(pred)
    tables = root / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    for name in ("l1/path", "l1/refit", "l1/importance", "l1/top_coefficients",
                 "kernels/kernel_grid", "cnn/history"):
        source = root / (name + ".csv")
        (tables / source.name).write_bytes(source.read_bytes())
    score(test, tables, tables)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=REPO / "data")
    p.add_argument("--download", action="store_true", help="Fetch missing official archives")
    p.add_argument("--workers", type=int, default=4, help="Parallel audio decoders")
    p.add_argument("--replay", action="store_true", help="Recalculate tables and figure without fitting")
    p.add_argument("--rescore", action="store_true", help="Evaluate local fits without retraining")
    args = p.parse_args()
    root = REPO / "results/course"
    if args.replay:
        import pandas as pd
        saved = HERE / "reference"
        data = pd.read_csv(saved / "predictions.csv", index_col="track_id")
        score(data, saved, REPO / "results/course_replay")
        return
    meta = metadata(args.data, args.download)
    if not args.rescore:
        raw = archive(args.data, "fma_small.zip", args.download)
        mels = args.data / "course_mels"
        script("audio", "--meta-dir", meta, "--archive", raw, "--out", mels,
               "--workers", str(args.workers))
        script("spectrogram", "--meta-dir", meta, "--mels", mels, "--out", root / "cnn")
        script("logistic", "--meta-dir", meta, "--out", root / "l1", threads=2)
        script("kernels", "--meta-dir", meta, "--cnn", root / "cnn", "--out", root / "kernels")
    summarize(meta, root)


if __name__ == "__main__":
    main()
