"""Short-chunk CNN on log-mel spectrograms (after Won et al. 2020), FMA small, official split.

Train on random ~3 s crops (128 frames) with SpecAugment-style masking; evaluate each clip by
averaging softmax over all non-overlapping crops. Model chosen by validation accuracy.
Interpretability: Grad-CAM on the last conv block, averaged over time and over test clips of each
true genre -> which mel-frequency bands drive each genre's prediction (compare with the L1 model's
MFCC / spectral-contrast / chroma findings).

Usage: python src/cnn.py --mels data/mels --out results/cnn --epochs 40
"""
import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

CROP = 128


class Clips(torch.utils.data.Dataset):
    def __init__(self, X, y, train, mean, std):
        self.X, self.y, self.train, self.mean, self.std = X, y, train, mean, std

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = (self.X[i].astype(np.float32) - self.mean) / self.std
        if self.train:
            s = np.random.randint(0, x.shape[1] - CROP + 1)
            x = x[:, s:s + CROP].copy()
            for _ in range(2):                                   # SpecAugment: freq + time masks
                f = np.random.randint(0, 16); f0 = np.random.randint(0, x.shape[0] - f + 1); x[f0:f0 + f] = 0
                w = np.random.randint(0, 20); t0 = np.random.randint(0, CROP - w + 1); x[:, t0:t0 + w] = 0
        return torch.from_numpy(x)[None], self.y[i]


def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(), nn.MaxPool2d(2))


class ShortChunkCNN(nn.Module):
    def __init__(self, n_classes, width=64):
        super().__init__()
        chans = [1, width, width, 2 * width, 2 * width, 4 * width]
        self.features = nn.Sequential(*[block(a, b) for a, b in zip(chans[:-1], chans[1:])])
        self.head = nn.Sequential(nn.Dropout(0.5), nn.Linear(4 * width, n_classes))

    def forward(self, x):
        h = self.features(x)                                  # (B, C, F', T')
        return self.head(h.mean((2, 3)) + h.amax((2, 3)))


@torch.no_grad()
def predict_clips(model, X, mean, std, device, bs=64):
    """Average softmax over non-overlapping crops of each 30 s clip."""
    model.eval(); probs = []
    n_crops = X.shape[2] // CROP
    for i in range(0, len(X), bs):
        x = (torch.from_numpy(X[i:i + bs].astype(np.float32)) - mean) / std
        x = x[:, :, :n_crops * CROP].reshape(len(x), x.shape[1], n_crops, CROP).permute(0, 2, 1, 3)
        p = F.softmax(model(x.reshape(-1, 1, x.shape[2], CROP).to(device)), -1)
        probs.append(p.reshape(len(x), n_crops, -1).mean(1).cpu().numpy())
    return np.concatenate(probs)


def gradcam_freq_profile(model, X, y, n_classes, mean, std, device, per_class=50):
    """Mean Grad-CAM over time for each true class; returns (n_classes, n_mels)."""
    model.eval(); acts = {}
    layer = model.features[-1][0]
    h1 = layer.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    profiles = np.zeros((n_classes, X.shape[1]))
    for c in range(n_classes):
        idx = np.where(y == c)[0][:per_class]
        for i in idx:
            x = ((torch.from_numpy(X[i:i + 1, :, :CROP * 4].astype(np.float32)) - mean) / std)[:, None].to(device)
            x.requires_grad_(True)
            out = model(x); a = acts["a"]
            g = torch.autograd.grad(out[0, c], a)[0]
            cam = F.relu((g.mean((2, 3), keepdim=True) * a).sum(1))     # (1, F', T')
            cam = F.interpolate(cam[None], size=x.shape[2:], mode="bilinear")[0, 0]
            profiles[c] += cam.mean(-1).detach().cpu().numpy()
        profiles[c] /= max(len(idx), 1)
    h1.remove()
    return profiles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mels", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    D = {s: (np.load(os.path.join(a.mels, f"{s}_X.npy"), mmap_mode="r"),
             pd.read_csv(os.path.join(a.mels, f"{s}_y.csv"))) for s in ["training", "validation", "test"]}
    classes = sorted(D["training"][1].genre.unique()); cidx = {c: i for i, c in enumerate(classes)}
    Y = {s: D[s][1].genre.map(cidx).values for s in D}
    Xtr = np.asarray(D["training"][0])
    mean = float(Xtr.astype(np.float32).mean()); std = float(Xtr.astype(np.float32).std())

    dl = torch.utils.data.DataLoader(Clips(Xtr, Y["training"], True, mean, std), batch_size=a.bs,
                                     shuffle=True, num_workers=a.workers, drop_last=True)
    model = ShortChunkCNN(len(classes), a.width).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * len(dl))
    best, hist = -1, []
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); tot = 0
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            loss = F.cross_entropy(model(x), y, label_smoothing=0.1)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item()
        pva = predict_clips(model, D["validation"][0], mean, std, device)
        va = accuracy_score(Y["validation"], pva.argmax(1))
        hist.append({"epoch": ep, "train_loss": tot / len(dl), "val_acc": va, "sec": time.time() - t0})
        print(hist[-1], flush=True)
        if va > best:
            best = va; torch.save(model.state_dict(), os.path.join(a.out, "best.pt"))
    pd.DataFrame(hist).to_csv(os.path.join(a.out, "history.csv"), index=False)

    model.load_state_dict(torch.load(os.path.join(a.out, "best.pt"), map_location=device))
    pte = predict_clips(model, D["test"][0], mean, std, device)
    np.save(os.path.join(a.out, "test_probs.npy"), pte)
    pred = pte.argmax(1)
    cm = confusion_matrix(Y["test"], pred)
    pd.DataFrame(cm, index=classes, columns=classes).to_csv(os.path.join(a.out, "cm_cnn.csv"))
    rep = classification_report(Y["test"], pred, target_names=classes, output_dict=True, zero_division=0)
    res = {"best_val_acc": best, "test_accuracy": accuracy_score(Y["test"], pred),
           "test_macro_f1": f1_score(Y["test"], pred, average="macro"),
           "per_class": {c: rep[c] for c in classes}, "args": vars(a)}
    json.dump(res, open(os.path.join(a.out, "results.json"), "w"), indent=2, default=float)
    print(json.dumps({k: res[k] for k in ("best_val_acc", "test_accuracy", "test_macro_f1")}))

    prof = gradcam_freq_profile(model, np.asarray(D["test"][0]), Y["test"], len(classes), mean, std, device)
    np.save(os.path.join(a.out, "gradcam_freq_profiles.npy"), prof)
    fig, ax = plt.subplots(figsize=(7, 4))
    im = ax.imshow(prof / prof.max(1, keepdims=True), aspect="auto", origin="lower", cmap="magma")
    ax.set_yticks(range(len(classes)), classes); ax.set_xlabel("mel band (low -> high)")
    ax.set_title("Grad-CAM importance by mel band, averaged over test clips"); fig.colorbar(im)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "gradcam_freq_profiles.png"), dpi=150)


if __name__ == "__main__":
    main()
