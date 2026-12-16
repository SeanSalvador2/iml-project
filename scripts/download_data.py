"""Fetch and verify FMA files, or reuse the official ZIPs already in the data folder."""
import argparse
import hashlib
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

BASE = "https://os.unil.cloud.switch.ch/fma/"
SHA1 = {"fma_metadata.zip": "f0df49ffe5f2a6008d7dc83c6915b31835dfe733",
        "fma_small.zip": "ade154f733639d52e35e32f5593efe5be76c6d70"}
METADATA = {"tracks.csv": "e65cfe18cbba4e37921b58ea5293c2510329de75",
            "features.csv": "b7f2339016af1c31e0293cef18383906992b160c"}


def verify(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha1").hexdigest()
    if actual != expected:
        raise ValueError(f"Checksum mismatch for {path}. Check the file before retrying.")


def archive(folder, name):
    path = folder / name
    if not path.exists():
        part = path.with_suffix(".zip.part")
        print("Downloading", BASE + name, flush=True)
        urlretrieve(BASE + name, part)
        verify(part, SHA1[name])
        part.replace(path)
    else:
        print("Checking", path, flush=True)
        verify(path, SHA1[name])
    return path


def prepare(folder, audio):
    folder.mkdir(parents=True, exist_ok=True)
    meta = folder / "fma_metadata"
    missing = [name for name in METADATA if not (meta / name).is_file()]
    if missing:
        with ZipFile(archive(folder, "fma_metadata.zip")) as z:
            for name in missing:
                z.extract("fma_metadata/" + name, folder)
    for name, digest in METADATA.items():
        verify(meta / name, digest)
    print("Metadata ready", meta, flush=True)
    if not audio:
        return
    with ZipFile(archive(folder, "fma_small.zip")) as z:
        for info in z.infolist():
            target = folder / info.filename
            if target.is_file():
                if target.stat().st_size != info.file_size:
                    raise ValueError(f"Unexpected file length for {target}. Move it aside before retrying.")
                continue
            z.extract(info, folder)
    print("Audio ready", folder / "fma_small")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=Path("data"))
    parser.add_argument("--audio", action="store_true", help="Also download and extract the 7.2 GiB MP3 archive")
    args = parser.parse_args()
    prepare(args.folder, args.audio)
