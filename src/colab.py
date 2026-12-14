"""Get the FMA data in place on Google Colab (also works on any machine with internet).

Called from the first cell of each notebook when it runs on Colab:

    from colab import setup
    setup(audio="sample")

What it does:
  1. Installs the few packages Colab does not have.
  2. Optionally mounts Google Drive and keeps the downloaded zips there (Drive/MyDrive/fma_cache), so the
     342 MiB metadata zip and the 7.2 GiB audio zip are downloaded once, not every session. You can also put
     fma_metadata.zip and fma_small.zip in that folder yourself; they are checked and used as they are.
  3. Unzips into the repo's data/ folder on the Colab machine (fast local disk), which is where the
     notebooks look by default.
  4. Points results/ at Drive (Drive/MyDrive/iml-results) so figures and checkpoints survive a reset.

audio:
  None      metadata and precomputed features only (notebooks 02-03, most of 01). Smallest download.
  "sample"  metadata + a few clips per genre to listen to in notebook 01 (still needs the 7.2 GiB zip once).
  "all"     metadata + all 8,000 clips.

mels=True (notebooks 04-07): uses the log-mel spectrograms saved in Drive/MyDrive/fma_cache/mels, copying them to
the Colab disk. If they are not there yet, it gets all the audio and makes them once (about an hour on Colab's
2 CPU cores, 2.6 GB on Drive).
"""
import hashlib
import shutil
import importlib.util
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile

BASE = "https://os.unil.cloud.switch.ch/fma"
FILES = {
    "fma_metadata.zip": "f0df49ffe5f2a6008d7dc83c6915b31835dfe733",
    "fma_small.zip": "ade154f733639d52e35e32f5593efe5be76c6d70",
}
META_KEEP = ("tracks.csv", "features.csv", "genres.csv", "echonest.csv")
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
IN_COLAB = "google.colab" in sys.modules
NEEDED = {"librosa": "librosa", "soundfile": "soundfile", "hmmlearn": "hmmlearn", "statsmodels": "statsmodels"}


def install_missing():
    missing = [pip for mod, pip in NEEDED.items() if importlib.util.find_spec(mod) is None]
    if missing:
        print("installing:", " ".join(missing))
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)


def _sha1(path, chunk=1 << 22):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def download(name, cache_dir):
    """Download BASE/name into cache_dir (resumes a partial file) and check its SHA-1 once."""
    os.makedirs(cache_dir, exist_ok=True)
    dest, ok = os.path.join(cache_dir, name), os.path.join(cache_dir, name + ".ok")
    if os.path.exists(ok):
        return dest
    if os.path.exists(dest):                # maybe you put the zip there by hand: check it before downloading
        print(f"  checking {name} ...", flush=True)
        if _sha1(dest) == FILES[name]:
            open(ok, "w").close()
            return dest
    have = os.path.getsize(dest) if os.path.exists(dest) else 0
    req = urllib.request.Request(f"{BASE}/{name}", headers={"Range": f"bytes={have}-"} if have else {})
    try:
        r = urllib.request.urlopen(req)
    except urllib.error.HTTPError as e:
        if e.code != 416:
            raise
        have, r = 0, urllib.request.urlopen(f"{BASE}/{name}")   # local file is not a prefix of the real one
    with r:
        if have and r.status != 206:      # server ignored the range: start over
            have = 0
        total = have + int(r.headers.get("Content-Length", 0))
        t0, last = time.time(), 0
        with open(dest, "ab" if have else "wb") as f:
            done = have
            while True:
                b = r.read(1 << 22)
                if not b:
                    break
                f.write(b); done += len(b)
                if time.time() - last > 10:
                    rate = (done - have) / max(time.time() - t0, 1e-6) / 2**20
                    print(f"  {name}: {done / 2**30:.2f} / {total / 2**30:.2f} GiB ({rate:.0f} MiB/s)", flush=True)
                    last = time.time()
    print(f"  checking {name} ...", flush=True)
    if _sha1(dest) != FILES[name]:
        os.remove(dest)
        raise RuntimeError(f"{name} failed its checksum and was deleted; run setup() again")
    open(ok, "w").close()
    return dest


def _extract_metadata(zip_path, data_dir):
    out = os.path.join(data_dir, "fma_metadata")
    if all(os.path.exists(os.path.join(out, f)) for f in META_KEEP[:3]):
        return out
    with zipfile.ZipFile(zip_path) as z:
        for m in z.namelist():
            if os.path.basename(m) in META_KEEP:
                z.extract(m, data_dir)
    return out


def _sample_ids(meta_dir, per_genre, seed):
    import pandas as pd
    t = pd.read_csv(os.path.join(meta_dir, "tracks.csv"), index_col=0, header=[0, 1], low_memory=False)
    t = t[t[("set", "subset")] == "small"]
    bad = {98565, 98567, 98569, 99134, 108925, 133297}
    t = t[~t.index.isin(bad)]
    g = t[("track", "genre_top")]
    return [i for _, idx in g.groupby(g).groups.items()
            for i in pd.Index(idx).to_series().sample(min(per_genre, len(idx)), random_state=seed)]


def _extract_audio(zip_path, data_dir, ids=None):
    out = os.path.join(data_dir, "fma_small")
    with zipfile.ZipFile(zip_path) as z:
        if ids is None:
            if os.path.isdir(out) and sum(len(f) for _, _, f in os.walk(out)) >= 7990:
                return out
            print("  unzipping all 8,000 clips (a few minutes) ...", flush=True)
            if subprocess.run(["unzip", "-q", "-n", zip_path, "-d", data_dir]).returncode not in (0, 1):
                z.extractall(data_dir)
        else:
            names = set(z.namelist())
            for tid in ids:
                s = f"{int(tid):06d}"
                m = f"fma_small/{s[:3]}/{s}.mp3"
                if m in names and not os.path.exists(os.path.join(data_dir, m)):
                    z.extract(m, data_dir)
    return out


def setup(audio="sample", mels=False, per_genre=25, drive=True, seed=0, data_dir=None, cache_dir=None,
          results_dir=None):
    """Install, download (or reuse the Drive copy), unzip, and set paths. Safe to run again."""
    if IN_COLAB:
        install_missing()
    if drive and IN_COLAB and cache_dir is None:
        from google.colab import drive as gdrive
        gdrive.mount("/content/drive")
        cache_dir = "/content/drive/MyDrive/fma_cache"
        results_dir = results_dir or "/content/drive/MyDrive/iml-results"
    cache_dir = cache_dir or os.path.join(REPO, "data", "_downloads")
    data_dir = data_dir or os.path.join(REPO, "data")
    os.makedirs(data_dir, exist_ok=True)

    print("metadata:", flush=True)
    meta_dir = _extract_metadata(download("fma_metadata.zip", cache_dir), data_dir)
    os.environ["FMA_META"] = meta_dir
    if audio:
        print("audio:", flush=True)
        z = download("fma_small.zip", cache_dir)
        ids = _sample_ids(meta_dir, per_genre, seed) if audio == "sample" else None
        os.environ["FMA_AUDIO"] = _extract_audio(z, data_dir, ids)
    saved = os.path.join(cache_dir, "mels")
    if mels:
        if not os.path.exists(os.path.join(saved, "test_y.csv")):
            print("spectrograms: none saved yet, making them once (about an hour) ...", flush=True)
            audio_dir = os.environ.get("FMA_AUDIO") if audio == "all" else None
            if audio_dir is None:
                audio_dir = _extract_audio(download("fma_small.zip", cache_dir), data_dir)
            subprocess.run([sys.executable, os.path.join(REPO, "src", "make_melspecs.py"), "--meta-dir", meta_dir,
                            "--audio-dir", audio_dir, "--out", saved, "--workers", str(os.cpu_count() or 2)],
                           check=True)
        local = os.path.join(data_dir, "mels")
        if os.path.abspath(saved) != os.path.abspath(local) and not os.path.exists(os.path.join(local, "test_y.csv")):
            print("  copying spectrograms to the local disk ...", flush=True)
            shutil.copytree(saved, local, dirs_exist_ok=True)
        os.environ["FMA_MELS"] = local
    if results_dir:
        os.environ["RESULTS"] = results_dir
    print("ready. data in", data_dir, "| downloads kept in", cache_dir,
          "| results in", os.environ.get("RESULTS", os.path.join(REPO, "results", "notebooks")))
