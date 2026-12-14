"""Frozen Discogs-EffNet audio features, computed directly from fma_small.zip."""
import argparse
import hashlib
from multiprocessing import Pool
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np
from scipy.fft import rfft, rfftfreq
from scipy.signal import resample_poly
from scipy.sparse import csr_matrix

from audio import BAD_SMALL, decode
from dataset import small_tracks

MODEL = "discogs-effnet-bsdynamic-1.onnx"
BASE = "https://essentia.upf.edu/models/feature-extractors/discogs-effnet/"
DIGEST = "a280825b334797cf677939db8cd5762c0392aedd0ca6415dbc1cd083f045e43c"
RATE, FFT, HOP = 16000, 512, 256


def mel_filters():
    """Slaney-spaced, unit-area triangles as used by Essentia TensorflowInputMusiCNN."""
    log_step = np.log(6.4) / 27
    m = np.linspace(0, 15 + np.log(8) / log_step, 98)
    hz = np.where(m < 15, m * (200 / 3), 1000 * np.exp((m - 15) * log_step))[:, None]
    f = rfftfreq(FFT, 1 / RATE)
    left = (f - hz[:-2]) / (hz[1:-1] - hz[:-2])
    right = (hz[2:] - f) / (hz[2:] - hz[1:-1])
    bank = np.maximum(0, np.minimum(left, right)) * (2 / (hz[2:] - hz[:-2]))
    return csr_matrix(bank.astype(np.float32))


WINDOW = np.hanning(FFT).astype(np.float32)
BANK = mel_filters()


def bands(frames):
    power = np.abs(rfft(frames * WINDOW, axis=1)) ** 2
    return np.log10(1 + 10000 * (BANK @ power.T).T)


def waveform_patches(x, rate):
    if len(x) < rate * 25 or not np.isfinite(x).all():
        raise ValueError("Expected at least 25 seconds of finite audio")
    y = resample_poly(x, RATE, rate)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(y, FFT // 2), FFT)[::HOP]
    mel = bands(frames)
    # Equal coverage including both ends, with slight overlap on a 30 s track.
    starts = np.linspace(0, len(mel) - 128, 15).round().astype(int)
    return np.stack([mel[i:i + 128] for i in starts])


def patches(raw):
    return waveform_patches(*decode(raw))


def session(path):
    import onnxruntime as ort
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError(f"Unexpected model checksum for {path}")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def pool_patches(network, inputs):
    tags, hidden = network.run(["activations", "embeddings"], {"melspectrogram": inputs})
    return np.concatenate([hidden.mean(0), hidden.std(0), tags.mean(0)])


def encode(network, raw):
    return pool_patches(network, patches(raw))


def _init(archive, model):
    global source, network
    source, network = ZipFile(archive), session(model)


def _track(tid):
    name = f"{tid:06d}"
    return encode(network, source.read(f"fma_small/{name[:3]}/{name}.mp3"))


def extract(meta, archive, model, out, workers):
    # Check the runtime in the parent so a missing dependency cannot cause a worker respawn loop.
    session(model)
    with ZipFile(archive) as source:
        if not source.namelist():
            raise ValueError("Empty archive")
    tracks = small_tracks(meta).drop(index=BAD_SMALL, errors="ignore")
    out.mkdir(exist_ok=True, parents=True)
    with Pool(workers, initializer=_init, initargs=(archive, model)) as pool:
        for split in ("training", "validation", "test"):
            ids = tracks.index[tracks.split == split].to_numpy()
            features = np.empty((len(ids), 2960), dtype=np.float32)
            for i, value in enumerate(pool.imap(_track, ids, chunksize=4)):
                features[i] = value
                if (i + 1) % 400 == 0:
                    print(split, i + 1, "of", len(ids), flush=True)
            if not np.isfinite(features).all():
                raise ValueError(f"Nonfinite embedding on {split}")
            np.savez(out / f"{split}.npz", track_id=ids, features=features)
            print(split, "complete", len(ids), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path, default=Path("results/transfer/embeddings"))
    p.add_argument("--download", action="store_true", help="Download missing data and model")
    args = p.parse_args()
    from run import metadata, archive
    model = args.data / "models" / MODEL
    if not model.exists() and args.download:
        model.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve(BASE + MODEL, model)
    extract(metadata(args.data, args.download), archive(args.data, "fma_small.zip", args.download),
            model, args.out, args.workers)
