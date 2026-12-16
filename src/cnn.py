"""Train the short-chunk CNN. Run from the repository root after make_melspecs.py.

python src/cnn.py --mels data/mels --out results/cnn --seeds 0 1 2

Each seed folder contains history.csv and scores for validation and test clips,
with the track IDs in row order. Notebook 04 checks the files, averages crop
probabilities and compares the three classifiers. Training never scores test
accuracy or uses it to choose the model.
"""
import argparse
import json
from hashlib import sha256
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from fma import GENRES, META, SPLITS, load_meta, validate_meta
from make_melspecs import N_FRAMES, N_MELS

CROP = 128  # 128 frames * 512 samples / 22050 Hz gives about three seconds.
SEEDS = [0, 1, 2]


def read_cache(folder, meta):
    """Check the cache against the official rows before using any data for fitting."""
    validate_meta(meta)
    folder = Path(folder)
    skipped = folder / "skipped.csv"
    if not skipped.is_file() or len(pd.read_csv(skipped)):
        raise ValueError("Incomplete cache or skipped tracks. Rebuild with src/make_melspecs.py.")
    X, y, track_id, seen = {}, {}, {}, {}
    for split in SPLITS:
        expected = meta.loc[meta.split == split, ["genre", "artist_id"]]
        labels = pd.read_csv(folder / f"{split}_y.csv", index_col="track_id")
        if (not labels.index.is_unique or labels.index.hasnans or not labels.index.equals(expected.index)
                or not labels.genre.equals(expected.genre) or not labels.artist_id.equals(expected.artist_id)):
            raise ValueError(f"Wrong track order, artist or genre in {split}_y.csv")
        # Memory-map the array so validation and fitting need only a few rows at once.
        data = np.load(folder / f"{split}_X.npy", mmap_mode="r")
        if data.shape != (len(labels), N_MELS, N_FRAMES) or data.dtype != np.float16:
            raise ValueError(f"Wrong shape or dtype in {split}_X.npy")
        for tid, clip in zip(labels.index, data):
            if not np.isfinite(clip).all():
                raise ValueError(f"Nonfinite spectrogram for track {tid}")
            digest = sha256(clip).digest()
            if seen.setdefault(digest, split) != split:
                raise ValueError(f"Identical spectrograms across splits for track {tid}")
        X[split] = data
        y[split] = pd.Categorical(labels.genre, categories=GENRES).codes.astype(np.int64)
        track_id[split] = labels.index.to_numpy()
    return X, y, track_id


class Crops(torch.utils.data.Dataset):
    """Draw a new masked 128-frame crop whenever a training clip is used."""

    def __init__(self, X, y, mean, std):
        self.X, self.y, self.mean, self.std = X, y, mean, std

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        start = np.random.randint(0, self.X.shape[2] - CROP + 1)
        x = (self.X[i, :, start:start + CROP].astype(np.float32) - self.mean) / self.std
        # SpecAugment masks in standardized units. Zero is the training mean.
        for _ in range(2):
            f = np.random.randint(0, 16)
            f0 = np.random.randint(0, x.shape[0] - f + 1)
            x[f0:f0 + f] = 0
            t = np.random.randint(0, 20)
            t0 = np.random.randint(0, CROP - t + 1)
            x[:, t0:t0 + t] = 0
        return torch.from_numpy(x)[None], self.y[i]


def block(c_in, c_out):
    """3x3 convolution, batch normalization, ReLU, then halve height and width."""
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(), nn.MaxPool2d(2))


class ShortChunkCNN(nn.Module):
    def __init__(self, n_classes=len(GENRES), width=32):
        super().__init__()
        channels = [1, width, width, 2 * width, 2 * width, 4 * width]
        self.features = nn.Sequential(*[block(a, b) for a, b in zip(channels[:-1], channels[1:])])
        self.classifier = nn.Sequential(nn.Dropout(0.5), nn.Linear(4 * width, n_classes))

    def forward(self, x):
        h = self.features(x)  # After five halvings the spatial dimensions are 4 x 4.
        h = h.mean((2, 3)) + h.amax((2, 3))
        return self.classifier(h)


@torch.no_grad()
def crop_logits(model, X, mean, std, device, batch=64):
    """Score ten consecutive crops per clip, leaving the final 12 frames unused."""
    model.eval()
    out = []
    n_pieces = N_FRAMES // CROP
    for i in range(0, len(X), batch):
        x = (torch.from_numpy(np.asarray(X[i:i + batch], dtype=np.float32)) - mean) / std
        x = x[:, :, :n_pieces * CROP].reshape(len(x), N_MELS, n_pieces, CROP).permute(0, 2, 1, 3)
        scores = model(x.reshape(-1, 1, N_MELS, CROP).to(device))
        out.append(scores.reshape(len(x), n_pieces, -1).cpu().numpy())
    return np.concatenate(out)


def clip_probabilities(logits, n_tracks):
    """Apply softmax separately to each crop, then average across crops."""
    if logits.shape != (n_tracks, N_FRAMES // CROP, len(GENRES)) or not np.isfinite(logits).all():
        raise ValueError("Expected finite scores with shape (tracks, 10, 8)")
    return torch.softmax(torch.from_numpy(logits), -1).mean(1).numpy()


def train_one_seed(X, y, track_id, a, seed, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    out = a.out / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    # Use the same training-only sample to normalize every run.
    n = len(y["training"])
    ids = np.sort(np.random.default_rng(0).choice(n, min(500, n), replace=False))
    sample = np.stack([np.asarray(X["training"][i], dtype=np.float32) for i in ids])
    mean, std = float(sample.mean()), float(sample.std())
    del sample
    if std == 0:
        raise ValueError("Cannot standardize a constant training sample")

    loader = torch.utils.data.DataLoader(Crops(X["training"], y["training"], mean, std), batch_size=a.batch,
                                         shuffle=True, num_workers=a.workers, drop_last=True)
    if not len(loader):
        raise ValueError("Choose a batch size no larger than the training set")
    model = ShortChunkCNN(width=a.width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-3)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=a.lr, total_steps=a.epochs * len(loader))
    history = []
    for epoch in range(1, a.epochs + 1):
        model.train()
        total = 0
        for xb, yb in loader:
            loss = F.cross_entropy(model(xb.to(device)), yb.to(device), label_smoothing=0.1)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            total += loss.item()
        val_logits = crop_logits(model, X["validation"], mean, std, device)
        val_pred = clip_probabilities(val_logits, len(y["validation"])).argmax(1)
        val = float((val_pred == y["validation"]).mean())
        history.append({"epoch": epoch, "train_loss": total / len(loader), "val_acc": val})
        print(f"seed {seed}", history[-1], flush=True)

    # Keep the last epoch, regardless of the validation curve. Reuse its scores.
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    for split in ("validation", "test"):
        scores = val_logits if split == "validation" else crop_logits(model, X[split], mean, std, device)
        np.save(out / f"{split}_crop_logits.npy", scores)
        np.save(out / f"{split}_track_id.npy", track_id[split])


def load_runs(folder, meta, epochs=30, width=32):
    """Read exactly the three planned fits and verify rows before combining any predictions."""
    validate_meta(meta)
    folder = Path(folder)
    manifest = folder / "complete.json"
    if manifest.exists():
        run = json.loads(manifest.read_text())
        if not run["complete"] or run["seeds"] != SEEDS or run["epochs"] != epochs or run["width"] != width:
            raise ValueError("Incomplete or mismatched CNN run. Train seeds 0 1 2 together with the requested settings.")
        splits = ["validation", "test"]
    else:
        # Older complete runs also stored training scores but did not record the width.
        if not (folder / "seed0/training_track_id.npy").exists():
            raise FileNotFoundError(f"Missing {manifest}. Run src/cnn.py before notebook 04.")
        warnings.warn("Legacy CNN files. Verify the original width and settings before using these results.")
        splits = SPLITS

    runs = {}
    for seed in SEEDS:
        path = folder / f"seed{seed}"
        history = pd.read_csv(path / "history.csv")
        if (not np.array_equal(history.epoch, np.arange(1, epochs + 1))
                or not np.isfinite(history.train_loss).all() or not history.val_acc.between(0, 1).all()):
            raise ValueError(f"Invalid or incomplete history in {path}")
        probabilities = {}
        for split in splits:
            expected = meta.index[meta.split == split]
            ids = np.load(path / f"{split}_track_id.npy")
            if not np.array_equal(ids, expected):
                raise ValueError(f"Unexpected {split} track IDs or order in {path}")
            logits = np.load(path / f"{split}_crop_logits.npy")
            p = clip_probabilities(logits, len(expected))
            probabilities[split] = pd.DataFrame(p, index=expected, columns=GENRES)
        val = probabilities["validation"].idxmax(axis=1)
        if not np.isclose(val.eq(meta.loc[val.index, "genre"]).mean(), history.val_acc.iloc[-1]):
            raise ValueError(f"Validation scores disagree with final epoch in {path}")
        runs[seed] = history, probabilities["validation"], probabilities["test"]
    return runs


def main():
    ap = argparse.ArgumentParser(description="Train the three spectrogram CNNs for notebook 04.")
    ap.add_argument("--mels", type=Path, required=True, help="Folder written by src/make_melspecs.py")
    ap.add_argument("--meta-dir", default=META, help="Extracted fma_metadata directory used for the cache")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=4, help="DataLoader processes. Use 0 on memory-limited systems.")
    a = ap.parse_args()
    if a.epochs < 1 or len(set(a.seeds)) != len(a.seeds):
        ap.error("Choose positive epochs and distinct seeds")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    a.out.mkdir(parents=True, exist_ok=True)
    # Invalidate any previous run before replacing individual seed files. A failed
    # or partial rerun must never be combined with leftover seeds by notebook 04.
    manifest = a.out / "complete.json"
    settings = dict(complete=False, seeds=sorted(a.seeds), epochs=a.epochs, width=a.width, batch=a.batch, lr=a.lr)
    manifest.write_text(json.dumps(settings))
    X, y, track_id = read_cache(a.mels, load_meta(a.meta_dir))
    print("device", device, "| clips", {s: len(y[s]) for s in SPLITS}, flush=True)
    for seed in a.seeds:
        train_one_seed(X, y, track_id, a, seed, device)
    settings["complete"] = True
    manifest.write_text(json.dumps(settings))


if __name__ == "__main__":
    main()
