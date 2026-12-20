"""A small CNN on log-mel spectrograms (the "short-chunk CNN" of Won et al. 2020), official split.

Train on random 3-second crops of the training clips; predict a clip by scoring its ten 3-second pieces.
For every seed this writes, into OUT/seed<k>/:
  history.csv                   training loss and validation accuracy after each epoch
  <split>_crop_logits.npy       the network's 8 scores for each of the ten pieces of every clip (clips, 10, 8)
  <split>_track_id.npy          which clip each row is
Notebook 04 reads these files and computes accuracies; this script never reports test accuracy itself.

Usage: python src/cnn.py --mels data/mels --out results/cnn --seeds 0 1 2
About an hour per seed on a 4-core CPU with the default settings, a few minutes on a GPU.

Comparison run, whole clips instead of 3-second crops (about 10 times slower per epoch):
  python src/cnn.py --mels data/mels --out results/cnn_whole --seeds 0 --whole
With --whole the network trains on the full 30 s image (1,280 frames) and predicts each clip from one look at the
whole image, so <split>_crop_logits.npy has shape (clips, 1, 8). Everything else is the same.
A run saves a checkpoint after every epoch and continues from it if it is started again with the same command.
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

CROP = 128                     # frames in one training crop: 128 frames * 512 samples / 22050 Hz = about 3 seconds
WHOLE = 10 * CROP              # the whole clip: 1,280 frames, about 30 seconds (the last few frames are dropped)
SPLITS = ["training", "validation", "test"]


class Crops(torch.utils.data.Dataset):
    """Training data: each time a clip is asked for, return a random 3-second crop of its spectrogram."""

    def __init__(self, X, y, mean, std, crop=CROP):
        self.X, self.y, self.mean, self.std, self.crop = X, y, mean, std, crop

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = (np.asarray(self.X[i], dtype=np.float32) - self.mean) / self.std
        start = np.random.randint(0, x.shape[1] - self.crop + 1)
        x = x[:, start:start + self.crop].copy()
        for _ in range(2):     # SpecAugment: blank out a random band of pitches
            f = np.random.randint(0, 16); f0 = np.random.randint(0, x.shape[0] - f + 1); x[f0:f0 + f] = 0
        for _ in range(2 * self.crop // CROP):   # ... and random stretches of time (two per 3 seconds)
            t = np.random.randint(0, 20); t0 = np.random.randint(0, self.crop - t + 1); x[:, t0:t0 + t] = 0
        return torch.from_numpy(x)[None], self.y[i]


def block(c_in, c_out):
    """3x3 convolution, batch normalization, ReLU, then halve height and width."""
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(), nn.MaxPool2d(2))


class ShortChunkCNN(nn.Module):
    def __init__(self, n_classes=8, width=32):
        super().__init__()
        channels = [1, width, width, 2 * width, 2 * width, 4 * width]
        self.features = nn.Sequential(*[block(a, b) for a, b in zip(channels[:-1], channels[1:])])
        self.classifier = nn.Sequential(nn.Dropout(0.5), nn.Linear(4 * width, n_classes))

    def forward(self, x):
        h = self.features(x)                               # (batch, channels, 4, 4) after five halvings of 128 x 128
        h = h.mean((2, 3)) + h.amax((2, 3))                # summarize the whole image: average plus maximum
        return self.classifier(h)


@torch.no_grad()
def crop_logits(model, X, mean, std, device, batch=64, piece=CROP):
    """Scores for the non-overlapping pieces of every clip: array (clips, 10, 8) for 3-second pieces,
    (clips, 1, 8) when piece=WHOLE."""
    model.eval(); out = []
    n_pieces = X.shape[2] // piece
    for i in range(0, len(X), batch):
        x = (torch.from_numpy(np.asarray(X[i:i + batch], dtype=np.float32)) - mean) / std
        x = x[:, :, :n_pieces * piece].reshape(len(x), x.shape[1], n_pieces, piece).permute(0, 2, 1, 3)
        scores = model(x.reshape(-1, 1, x.shape[2], piece).to(device))
        out.append(scores.reshape(len(x), n_pieces, -1).cpu().numpy())
    return np.concatenate(out)


def clip_accuracy(logits, y):
    """Predict each clip by averaging the softmax probabilities of its pieces."""
    prob = torch.softmax(torch.from_numpy(logits), -1).mean(1).numpy()
    return float((prob.argmax(1) == y).mean())


def train_one_seed(X, y, a, seed, device):
    torch.manual_seed(seed); np.random.seed(seed)
    out = os.path.join(a.out, f"seed{seed}"); os.makedirs(out, exist_ok=True)
    # Normalize with the mean and standard deviation of 500 random training clips (the full array is 2 GB).
    sample = np.sort(np.random.default_rng(0).choice(len(y["training"]), min(500, len(y["training"])), replace=False))
    sample = np.stack([np.asarray(X["training"][i], dtype=np.float32) for i in sample])
    mean, std = float(sample.mean()), float(sample.std())

    piece = WHOLE if a.whole else CROP
    loader = torch.utils.data.DataLoader(Crops(X["training"], y["training"], mean, std, piece), batch_size=a.batch,
                                         shuffle=True, num_workers=a.workers, drop_last=True)
    model = ShortChunkCNN(8, a.width).to(device)
    # Standard training settings from Won et al.: AdamW optimizer, a learning rate that ramps up and then down
    # over the whole run (one cycle), and label smoothing (targets of 0.9 instead of 1) against overconfidence.
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-3)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=a.lr, total_steps=a.epochs * len(loader))
    history, first = [], 1
    checkpoint = os.path.join(out, "checkpoint.pt")
    if os.path.exists(checkpoint):                         # continue a run that was stopped
        c = torch.load(checkpoint, weights_only=False)
        for obj, key in [(model, "model"), (optimizer, "optimizer"), (schedule, "schedule")]:
            obj.load_state_dict(c[key])
        history, first = c["history"], c["epoch"] + 1
        torch.set_rng_state(c["torch_rng"]); np.random.set_state(c["numpy_rng"])
        print(f"seed {seed}: continuing after epoch {c['epoch']}", flush=True)
    for epoch in range(first, a.epochs + 1):                   # fixed number of epochs; the last model is the one we keep
        model.train(); total = 0
        for xb, yb in loader:
            loss = F.cross_entropy(model(xb.to(device)), yb.to(device), label_smoothing=0.1)
            optimizer.zero_grad(); loss.backward(); optimizer.step(); schedule.step(); total += loss.item()
        val = clip_accuracy(crop_logits(model, X["validation"], mean, std, device, piece=piece), y["validation"])
        history.append({"epoch": epoch, "train_loss": total / len(loader), "val_acc": val})
        print(f"seed {seed}", history[-1], flush=True)
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "schedule": schedule.state_dict(),
                    "history": history, "epoch": epoch, "torch_rng": torch.get_rng_state(),
                    "numpy_rng": np.random.get_state()}, checkpoint + ".tmp")
        os.replace(checkpoint + ".tmp", checkpoint)        # write then rename, so a crash never leaves half a file
    pd.DataFrame(history).to_csv(os.path.join(out, "history.csv"), index=False)
    for s in SPLITS:
        logits = crop_logits(model, X[s], mean, std, device, piece=piece)
        np.save(os.path.join(out, f"{s}_crop_logits.npy"), logits.astype(np.float32))
        np.save(os.path.join(out, f"{s}_track_id.npy"), a.track_id[s])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mels", required=True, help="folder written by src/make_melspecs.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--batch", type=int, default=64); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--whole", action="store_true", help="train and predict on the whole 30 s clip instead of 3 s crops")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # mmap_mode="r" reads spectrograms from disk as they are needed instead of loading 2 GB into memory.
    X = {s: np.load(os.path.join(a.mels, f"{s}_X.npy"), mmap_mode="r") for s in SPLITS}
    labels = {s: pd.read_csv(os.path.join(a.mels, f"{s}_y.csv")) for s in SPLITS}
    genres = sorted(labels["training"].genre.unique())     # alphabetical, the same order as fma.GENRES
    y = {s: labels[s].genre.map({g: i for i, g in enumerate(genres)}).to_numpy() for s in SPLITS}
    a.track_id = {s: labels[s].track_id.to_numpy() for s in SPLITS}
    print("device:", device, "| clips:", {s: len(y[s]) for s in SPLITS}, flush=True)
    for seed in a.seeds:
        train_one_seed(X, y, a, seed, device)


if __name__ == "__main__":
    main()
