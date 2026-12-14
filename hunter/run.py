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


def replay(out):
    """Only the recorded predictions and metadata are needed to recompute test statistics."""
    import pandas as pd
    from compare import audit
    from evaluation import evaluate

    ref = HERE / "reference"
    table = pd.read_csv(ref / "test/predictions.csv", index_col="track_id")
    predictions = {k: table[k].to_numpy() for k in table.columns if k not in ("artist_id", "genre")}
    evaluate(table, predictions, sorted(table.genre.unique()), out / "test")
    audit(table, predictions, out / "test")
    script("figures", "--root", ref, "--test", out / "test", "--out", out / "figures")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--replay", action="store_true", help="No training or FMA download")
    modes.add_argument("--features-only", action="store_true", help="Skip all audio steps")
    p.add_argument("--data", type=Path, default=REPO / "data")
    p.add_argument("--download", action="store_true", help="Fetch missing archives from FMA")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    suffix = "_replay" if args.replay else ("_features" if args.features_only else "")
    out = args.out or REPO / "results" / ("hunter" + suffix)
    if args.replay:
        replay(out)
        return
    meta = metadata(args.data, args.download)
    audio = []
    if not args.features_only:
        raw = archive(args.data, "fma_small.zip", args.download)
        mels = args.data / "light_mels"
        script("audio", "--meta-dir", meta, "--archive", raw, "--out", mels, "--workers", "5")
        script("spectrogram", "--meta-dir", meta, "--mels", mels, "--out", out / "cnn", "--threads", "5")
        audio = ["--audio"]
    script("kernels", "--meta-dir", meta, "--out", out / "kernels", threads=3)
    script("logistic", "--meta-dir", meta, "--out", out / "l1", threads=2)
    script("compare", "--meta-dir", meta, "--root", out, "--out", out / "test", *audio)
    script("figures", "--root", out, "--test", out / "test", "--out", out / "figures")


if __name__ == "__main__":
    main()
