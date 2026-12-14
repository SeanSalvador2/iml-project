"""Compact, CPU-capable CNN for complete tracks in the lightweight log-mel cache."""
import argparse
from copy import deepcopy
from hashlib import sha256
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from dataset import SPLITS, small_tracks

CROP = 100
BATCH = 64


class ClipNet(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        layers = []
        for i, (cin, cout) in enumerate([(1, 16), (16, 32), (32, 64), (64, 96)]):
            layers.extend([
                nn.Conv2d(cin, cout, 5 if i == 0 else 3, stride=2 if i == 0 else 1,
                          padding=2 if i == 0 else 1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ])
        self.encoder = nn.Sequential(*layers)
        self.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(192, n_classes))

    def forward(self, x):
        h = self.encoder(x)
        embedding = torch.cat([h.mean((2, 3)), h.amax((2, 3))], dim=1)
        return self.classifier(embedding), embedding


def read_cache(mels, tracks):
    # Check the cache against original metadata, including every exclusion.
    skipped = pd.read_csv(mels / "skipped.csv", index_col="track_id")
    if not skipped.index.is_unique or not skipped.split.equals(tracks.loc[skipped.index, "split"]):
        raise ValueError("Invalid skipped IDs or split")
    kept = tracks.drop(skipped.index)
    data = {}
    for split in SPLITS:
        index = pd.read_csv(mels / f"{split}_y.csv", index_col="track_id")
        x = np.load(mels / f"{split}_X.npy", mmap_mode="r")
        expected = kept.loc[kept.split == split, "genre"]
        if not index.genre.equals(expected) or x.shape != (len(index), 64, 3 * CROP):
            raise ValueError(f"Wrong labels, order or shape for {split}")
        if not len(index) or not np.isfinite(x).all():
            raise ValueError(f"Empty or nonfinite spectrograms for {split}")
        data[split] = (torch.from_numpy(x.astype(np.float32)), index)
    return data


def duplicate_report(data):
    """Check exact equality of cached arrays, without treating close recordings as duplicates."""
    rows = []
    for split, (x, index) in data.items():
        for clip, (tid, genre) in zip(x, index.genre.items(), strict=True):
            key = sha256(clip.numpy().astype("<f2").tobytes()).hexdigest()
            rows.append((tid, genre, split, key))
    table = pd.DataFrame(rows, columns=["track_id", "genre", "split", "sha256"])
    matches = table[table.sha256.duplicated(keep=False)].sort_values(["sha256", "track_id"])
    if (matches.groupby("sha256").split.nunique() > 1).any():
        raise ValueError("Identical spectrograms occur across splits")
    return matches


def augment(x):
    # One random 10-second window per training track. Mask in standardized units.
    b, bands, frames = x.shape
    start = torch.randint(frames - CROP + 1, (b, 1))
    times = start + torch.arange(CROP)
    crop = x.gather(2, times[:, None].expand(b, bands, CROP))
    for length, limit, axis in [(bands, 7, 1), (CROP, 10, 2)]:
        width = torch.randint(limit + 1, (b, 1))
        offset = (torch.rand(b, 1) * (length + 1 - width)).long()
        mask = (torch.arange(length) >= offset) & (torch.arange(length) < offset + width)
        crop.masked_fill_(mask.unsqueeze(3 - axis), 0)
    return crop[:, None]


@torch.inference_mode()
def infer(model, x, mean, std):
    """Average predictions and representations over three nonoverlapping windows."""
    model.eval()
    probs, embeddings = [], []
    for batch in x.split(BATCH):
        windows = batch.unfold(2, CROP, CROP).transpose(1, 2)
        crops = ((windows - mean) / std).reshape(-1, 1, x.size(1), CROP)
        logits, h = model(crops.contiguous(memory_format=torch.channels_last))
        probs.append(logits.softmax(1).reshape(len(batch), 3, -1).mean(1))
        embeddings.append(h.reshape(len(batch), 3, -1).mean(1))
    return torch.cat(probs).numpy(), torch.cat(embeddings).numpy()


def train(x, y, classes, epochs, horizon, seed, validation=None):
    """Use the same learning-rate schedule prefix for selection and refit."""
    torch.manual_seed(seed)
    model = ClipNet(len(classes)).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=horizon)
    mean, std = x.mean().item(), x.std().item()
    if std == 0:
        raise ValueError("Constant training data")
    history, best = [], -1
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0
        for idx in torch.randperm(len(x)).split(BATCH):
            crop = augment((x[idx] - mean) / std)
            logits, _ = model(crop.contiguous(memory_format=torch.channels_last))
            loss = F.cross_entropy(logits, y[idx], label_smoothing=0.05)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(idx)
        row = dict(epoch=epoch, train_loss=loss_sum / len(x))
        if validation is not None:
            val, labels = validation
            p, _ = infer(model, val, mean, std)
            row["val_acc"] = np.mean(classes[p.argmax(1)] == labels.genre.to_numpy())
            if row["val_acc"] > best:
                best = row["val_acc"]
                state = deepcopy(model.state_dict())
        print(row, flush=True)
        history.append(row)
        scheduler.step()
    if validation is not None:
        model.load_state_dict(state)
    return model, mean, std, pd.DataFrame(history)


def occlusion(model, x, labels, classes, mean, std):
    """Validation sensitivity when eight consecutive mel bands are set to the training mean."""
    def correct(batch):
        p, _ = infer(model, batch, mean, std)
        return classes[p.argmax(1)] == labels

    base = correct(x)
    rows = []
    for start in range(0, x.size(1), 8):
        masked = x.clone()
        masked[:, start:start + 8] = mean
        delta = base.astype(float) - correct(masked)
        rows.append(dict(first_bin=start, accuracy_drop=delta.mean(),
                         **{g: delta[labels == g].mean() for g in classes}))
    return pd.DataFrame(rows)


def run(data, out, epochs=24, seed=3650):
    out.mkdir(parents=True, exist_ok=True)
    duplicate_report(data).to_csv(out / "duplicates.csv", index=False)
    (x, labels), (v, val), (t, test) = (data[s] for s in SPLITS)
    classes = np.unique(labels.genre)
    def encode(s):
        return torch.from_numpy(np.searchsorted(classes, s.to_numpy()))

    model, mean, std, hist = train(x, encode(labels.genre), classes, epochs, epochs, seed, (v, val))
    best = int(hist.loc[hist.val_acc.idxmax(), "epoch"])
    hist["selected"] = hist.epoch == best
    hist.to_csv(out / "history.csv", index=False)
    occlusion(model, v, val.genre.to_numpy(), classes, mean, std).to_csv(
        out / "occlusion.csv", index=False)
    dev = pd.concat([labels, val])
    model, mean, std, refit = train(torch.cat((x, v)), encode(dev.genre), classes, best, epochs, seed)
    refit.to_csv(out / "refit.csv", index=False)
    torch.save(dict(weights=model.state_dict(), classes=classes.tolist(), mean=mean, std=std,
                    seed=seed, epochs=best, horizon=epochs), out / "clipnet.pt")
    p, embeddings = infer(model, t, mean, std)
    pd.DataFrame(p, index=test.index, columns=classes).to_csv(out / "probabilities.csv")
    pd.DataFrame({"cnn": classes[p.argmax(1)]}, index=test.index).to_csv(out / "predictions.csv")
    # These are fitted features, not out-of-fold predictions. Never re-split them.
    np.savez(out / "embeddings.npz", track_id=dev.index.append(test.index).to_numpy(),
             embedding=np.vstack([infer(model, batch, mean, std)[1]
                                  for batch in (x, v)] + [embeddings]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--meta-dir", type=Path, default=Path("data/fma_metadata"))
    p.add_argument("--mels", type=Path, default=Path("data/light_mels"))
    p.add_argument("--out", type=Path, default=Path("results/hunter/cnn"))
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--seed", type=int, default=3650)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.mels / "skipped.csv", args.out / "skipped.csv")
    run(read_cache(args.mels, small_tracks(args.meta_dir)), args.out, args.epochs, args.seed)
