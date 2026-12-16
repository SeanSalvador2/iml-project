"""Short-chunk CNN on log-mel spectrograms (after Won et al. 2020), FMA small, official split.

Train on random ~3 s crops (128 frames) with SpecAugment-style masking; score each 30 s clip by averaging the softmax
over its ten non-overlapping crops.

Choices made on purpose (each one fixes something that would otherwise bias a number):
  * Fixed number of epochs, last epoch kept. The validation curve of a small CNN jumps by 10+ points between epochs,
    so "keep the best validation epoch" picks noise and then reports that same lucky number.
  * Several seeds (--seeds 0 1 2): the spread between seeds is part of the result.
  * Validation is reported by default. The test split is scored only with --score-test, once, at the very end.
  * Per-crop logits and embeddings are saved for every clip of every split, so later analyses (calibration, how many
    seconds are needed, probes, stacking) need no GPU and no retraining.
  * Grad-CAM clips are sampled at random with at most two clips per artist. Taking "the first 50 clips of a genre"
    in track-id order gives 48 clips by a single band for test Folk.
  * Spectrograms are read from disk as they are needed (np.load with mmap), never loaded whole; the normalisation
    mean and sd come from a random sample of 500 training clips.

Usage
  python src/cnn.py --mels data/mels --out results/cnn --epochs 30 --seeds 0 1 2            # validation only
  python src/cnn.py --mels data/mels --out results/cnn --epochs 30 --seeds 0 1 2 --score-test   # final run
Out-of-fold scores for all 7,994 clips (5 artist-grouped folds, same folds as notebook 03b), one fold per call:
  for k in 0 1 2 3 4; do python src/cnn.py --mels data/mels --out results/cnn --epochs 30 --oof-fold $k; done
  python src/cnn.py --mels data/mels --out results/cnn --oof-merge
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

CROP = 128
SPLITS = ["training", "validation", "test"]


# ---------------------------------------------------------------- data ----------
class MelStore:
    """All splits behind one index, read from disk on demand, so nothing large sits in memory.
    `frame` has one row per clip: track_id, genre, split, and artist_id when it is known."""

    def __init__(self, mels_dir, meta_dir=None):
        self.X = [np.load(os.path.join(mels_dir, f"{s}_X.npy"), mmap_mode="r") for s in SPLITS]
        frames = [pd.read_csv(os.path.join(mels_dir, f"{s}_y.csv")).assign(split=s) for s in SPLITS]
        self.frame = pd.concat(frames, ignore_index=True)
        self.offsets = np.cumsum([0] + [len(x) for x in self.X])
        if "artist_id" not in self.frame and meta_dir:          # older mel folders have no artist column
            t = pd.read_csv(os.path.join(meta_dir, "tracks.csv"), index_col=0, header=[0, 1], low_memory=False)
            self.frame["artist_id"] = t[("artist", "id")].reindex(self.frame.track_id).values
        self.classes = sorted(self.frame.genre.unique())
        self.y = self.frame.genre.map({c: i for i, c in enumerate(self.classes)}).to_numpy()

    def rows(self, split):
        return np.where(self.frame.split.to_numpy() == split)[0]

    @property
    def artist(self):
        return self.frame.artist_id.to_numpy() if "artist_id" in self.frame else None

    def __getitem__(self, i):
        k = int(np.searchsorted(self.offsets, i, side="right") - 1)
        return self.X[k][i - self.offsets[k]]

    def batch(self, idx):
        return np.stack([np.asarray(self[i], dtype=np.float32) for i in idx])


def sample_mean_std(store, rows, n=500, seed=0):
    """Global mean and sd of the log-mel values, from a random sample of clips (the full array is 2 GB)."""
    pick = np.random.default_rng(seed).choice(rows, min(n, len(rows)), replace=False)
    x = store.batch(np.sort(pick))
    return float(x.mean()), float(x.std())


class Clips(torch.utils.data.Dataset):
    """Training clips. X is anything indexable by row (array, memmap, or a (MelStore, rows) pair via RowView)."""

    def __init__(self, X, y, train, mean, std):
        self.X, self.y, self.train, self.mean, self.std = X, y, train, mean, std

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = (np.asarray(self.X[i], dtype=np.float32) - self.mean) / self.std
        if self.train:
            s = np.random.randint(0, x.shape[1] - CROP + 1)
            x = x[:, s:s + CROP].copy()
            for _ in range(2):                                   # SpecAugment: freq + time masks
                f = np.random.randint(0, 16); f0 = np.random.randint(0, x.shape[0] - f + 1); x[f0:f0 + f] = 0
                w = np.random.randint(0, 20); t0 = np.random.randint(0, CROP - w + 1); x[:, t0:t0 + w] = 0
        return torch.from_numpy(x)[None], self.y[i]


class RowView:
    """A subset of a MelStore that can be indexed like an array: view[i] and view[i:j]."""

    def __init__(self, store, rows):
        self.store, self.rows = store, np.asarray(rows)
        self.shape = (len(self.rows),) + store.X[0].shape[1:]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return self.store.batch(self.rows[i])
        return self.store[self.rows[i]]


# ---------------------------------------------------------------- model ---------
def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(), nn.MaxPool2d(2))


class ShortChunkCNN(nn.Module):
    def __init__(self, n_classes, width=64):
        super().__init__()
        chans = [1, width, width, 2 * width, 2 * width, 4 * width]
        self.features = nn.Sequential(*[block(a, b) for a, b in zip(chans[:-1], chans[1:])])
        self.head = nn.Sequential(nn.Dropout(0.5), nn.Linear(4 * width, n_classes))

    def embed(self, x):
        h = self.features(x)                                  # (B, C, F', T')
        return h.mean((2, 3)) + h.amax((2, 3))                # mean + max pooling over frequency and time

    def forward(self, x):
        return self.head(self.embed(x))


@torch.no_grad()
def crop_outputs(model, X, mean, std, device, bs=64):
    """For every clip: logits (n, n_crops, classes) and embeddings (n, n_crops, 4 * width), one per 3 s crop.
    Everything later (clip probabilities, 'how many seconds are needed', probes, stacking) comes from these."""
    model.eval(); L, E = [], []
    n_crops = X.shape[2] // CROP
    for i in range(0, len(X), bs):
        x = (torch.from_numpy(np.asarray(X[i:i + bs], dtype=np.float32)) - mean) / std
        x = x[:, :, :n_crops * CROP].reshape(len(x), x.shape[1], n_crops, CROP).permute(0, 2, 1, 3)
        e = model.embed(x.reshape(-1, 1, x.shape[2], CROP).to(device))
        L.append(model.head(e).reshape(len(x), n_crops, -1).cpu().numpy())
        E.append(e.reshape(len(x), n_crops, -1).cpu().numpy())
    return np.concatenate(L), np.concatenate(E)


def clip_probs(crop_logits, n_crops=None):
    """Clip-level probabilities: softmax of each crop, averaged over the first n_crops crops (all by default)."""
    L = crop_logits[:, :n_crops]
    Z = L - L.max(-1, keepdims=True)
    P = np.exp(Z); P /= P.sum(-1, keepdims=True)
    return P.mean(1)


@torch.no_grad()
def predict_clips(model, X, mean, std, device, bs=64):
    """Average softmax over the non-overlapping crops of each 30 s clip."""
    return clip_probs(crop_outputs(model, X, mean, std, device, bs)[0])


def train_cnn(X, y, n_classes, mean, std, device, epochs=30, bs=64, lr=1e-3, width=64, workers=4, seed=0,
              eval_fn=None, log=print):
    """Train for a FIXED number of epochs and return the last-epoch model plus the per-epoch history.
    eval_fn(model) -> float is only logged (to draw the curve); it never decides which weights are kept."""
    torch.manual_seed(seed); np.random.seed(seed)
    gen = torch.Generator().manual_seed(seed)
    dl = torch.utils.data.DataLoader(Clips(X, y, True, mean, std), batch_size=bs, shuffle=True, num_workers=workers,
                                     drop_last=len(y) >= bs, generator=gen)
    model = ShortChunkCNN(n_classes, width).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(dl))
    hist = []
    for ep in range(epochs):
        model.train(); t0 = time.time(); tot = 0
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            loss = F.cross_entropy(model(xb), yb, label_smoothing=0.1)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item()
        row = {"epoch": ep + 1, "train_loss": tot / len(dl), "sec": time.time() - t0}
        if eval_fn is not None:
            row["val_acc"] = float(eval_fn(model))
        hist.append(row); log(row)
    return model, pd.DataFrame(hist)


# ---------------------------------------------------------------- Grad-CAM ------
def spread_sample(idx, groups=None, n=50, max_per_group=2, seed=0):
    """Pick up to n of the indices in idx at random, with at most max_per_group per group (artist).
    Without groups it is a plain random sample. This replaces 'the first n in track-id order', which for the
    official test split means 48 of the 50 Folk clips come from one band."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(np.asarray(idx))
    if groups is None:
        return np.sort(idx[:n])
    seen, keep = {}, []
    for i in idx:
        g = groups[i]
        if seen.get(g, 0) < max_per_group:
            keep.append(i); seen[g] = seen.get(g, 0) + 1
        if len(keep) == n:
            break
    return np.sort(np.array(keep, dtype=int))


def gradcam_freq_profile(model, X, y, n_classes, mean, std, device, per_class=50, groups=None, max_per_group=2,
                         seed=0):
    """Mean Grad-CAM over time for each true class; returns (profiles (n_classes, n_mels), clips used per class).
    Clips are sampled at random across artists (see spread_sample). The map is only 8 cells tall before it is
    stretched to 128 mel bands, so read it as low / mid / high, and trust band occlusion more."""
    model.eval(); acts = {}
    layer = model.features[-1][0]
    h1 = layer.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    profiles, used = np.zeros((n_classes, X.shape[1])), []
    for c in range(n_classes):
        idx = spread_sample(np.where(y == c)[0], groups, per_class, max_per_group, seed + c)
        for i in idx:
            x = np.asarray(X[int(i)], dtype=np.float32)[None, :, :CROP * 4]
            x = ((torch.from_numpy(x) - mean) / std)[:, None].to(device)
            x.requires_grad_(True)
            out = model(x); a = acts["a"]
            g = torch.autograd.grad(out[0, c], a)[0]
            cam = F.relu((g.mean((2, 3), keepdim=True) * a).sum(1))     # (1, F', T')
            cam = F.interpolate(cam[None], size=x.shape[2:], mode="bilinear")[0, 0]
            profiles[c] += cam.mean(-1).detach().cpu().numpy()
        profiles[c] /= max(len(idx), 1); used.append(len(idx))
    h1.remove()
    return profiles, used


# ---------------------------------------------------------------- runs ----------
def save_outputs(folder, store, rows, L, E, tag):
    np.save(os.path.join(folder, f"{tag}_crop_logits.npy"), L.astype(np.float32))
    np.save(os.path.join(folder, f"{tag}_crop_emb.npy"), E.astype(np.float16))
    np.save(os.path.join(folder, f"{tag}_track_id.npy"), store.frame.track_id.to_numpy()[rows])


def run_seed(a, store, seed, device):
    """One seed on the official split: train on training, fixed epochs, write per-crop outputs for all splits."""
    out = os.path.join(a.out, f"seed{seed}"); os.makedirs(out, exist_ok=True)
    tr, va = store.rows("training"), store.rows("validation")
    mean, std = sample_mean_std(store, tr, seed=0)
    Xva = RowView(store, va)
    eval_fn = None if a.no_curve else (lambda m: (predict_clips(m, Xva, mean, std, device).argmax(1) == store.y[va]).mean())
    model, hist = train_cnn(RowView(store, tr), store.y[tr], len(store.classes), mean, std, device, a.epochs, a.bs,
                            a.lr, a.width, a.workers, seed, eval_fn, log=lambda r: print(f"seed {seed}", r, flush=True))
    hist.to_csv(os.path.join(out, "history.csv"), index=False)
    torch.save({"state": model.state_dict(), "mean": mean, "std": std, "classes": store.classes, "width": a.width,
                "epochs": a.epochs, "seed": seed}, os.path.join(out, "last.pt"))
    probs = {}
    for s in SPLITS:
        rows = store.rows(s)
        L, E = crop_outputs(model, RowView(store, rows), mean, std, device)
        save_outputs(out, store, rows, L, E, s); probs[s] = clip_probs(L)
    return model, mean, std, probs


def official_split(a, store, device):
    from artist_stats import artist_bootstrap
    va, te = store.rows("validation"), store.rows("test")
    runs = {s: run_seed(a, store, s, device) for s in a.seeds}
    rows = [{"seed": s, "val_acc": float((runs[s][3]["validation"].argmax(1) == store.y[va]).mean())} for s in a.seeds]
    ens = {sp: np.mean([runs[s][3][sp] for s in a.seeds], 0) for sp in SPLITS}      # average the seeds' probabilities
    res = {"epochs": a.epochs, "seeds": list(a.seeds), "val_acc_mean": float(np.mean([r["val_acc"] for r in rows])),
           "val_acc_sd": float(np.std([r["val_acc"] for r in rows])),
           "val_acc_seed_ensemble": float((ens["validation"].argmax(1) == store.y[va]).mean())}
    if a.score_test:                                                                # the one look at test
        for r, s in zip(rows, a.seeds):
            r["test_acc"] = float((runs[s][3]["test"].argmax(1) == store.y[te]).mean())
        correct = ens["test"].argmax(1) == store.y[te]
        res.update(test_acc_mean=float(np.mean([r["test_acc"] for r in rows])),
                   test_acc_sd=float(np.std([r["test_acc"] for r in rows])), test_acc_seed_ensemble=float(correct.mean()))
        if store.artist is not None:
            _, lo, hi, _ = artist_bootstrap(correct, store.artist[te])
            res["test_acc_seed_ensemble_artist_ci"] = [float(lo), float(hi)]
        pd.DataFrame(pd.crosstab(np.array(store.classes)[store.y[te]], np.array(store.classes)[ens["test"].argmax(1)])
                     ).to_csv(os.path.join(a.out, "cm_cnn_test.csv"))
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "seeds.csv"), index=False)
    json.dump(res, open(os.path.join(a.out, "results.json"), "w"), indent=2)
    print(json.dumps(res, indent=2))

    # Grad-CAM on validation clips (interpretation does not need the test split), first seed's model.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    model, mean, std, _ = runs[a.seeds[0]]
    rows_g = store.rows(a.gradcam_split)
    art = store.artist[rows_g] if store.artist is not None else None
    if art is None:
        print("no artist ids found (old mel folder and no --meta-dir): Grad-CAM clips are sampled at random")
    prof, used = gradcam_freq_profile(model, RowView(store, rows_g), store.y[rows_g], len(store.classes), mean, std,
                                      device, per_class=a.gradcam_per_class, groups=art)
    np.save(os.path.join(a.out, "gradcam_freq_profiles.npy"), prof)
    fig, ax = plt.subplots(figsize=(7, 4))
    im = ax.imshow(prof / (prof.max(1, keepdims=True) + 1e-9), aspect="auto", origin="lower", cmap="magma")
    ax.set_yticks(range(len(store.classes)), [f"{c} (n={u})" for c, u in zip(store.classes, used)])
    ax.set_xlabel("mel band (low -> high)")
    ax.set_title(f"Grad-CAM by mel band, {a.gradcam_split} clips, at most 2 per artist"); fig.colorbar(im)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "gradcam_freq_profiles.png"), dpi=150)


def oof_fold(a, store, device):
    """Train on every clip whose artist is NOT in fold k (all three official splits pooled), predict fold k.
    Five calls (k = 0..4) give every clip a prediction from a model that never heard its artist. The folds are the
    same as notebook 03b's first repeat as long as both use every clip, in track-id order, with the same seed."""
    from artist_stats import artist_folds
    if store.artist is None:
        raise SystemExit("--oof-fold needs artist ids: rebuild the mels with the current make_melspecs.py or pass --meta-dir")
    order = np.argsort(store.frame.track_id.to_numpy(), kind="stable")           # same order as tracks.csv
    fold = np.empty(len(order), int)
    fold[order] = artist_folds(store.frame.genre.to_numpy(dtype=object)[order], store.artist[order], a.oof_folds, a.oof_seed)
    tr, te = np.where(fold != a.oof_fold)[0], np.where(fold == a.oof_fold)[0]
    assert not set(store.artist[tr]) & set(store.artist[te])
    out = os.path.join(a.out, "oof"); os.makedirs(out, exist_ok=True)
    mean, std = sample_mean_std(store, tr, seed=0)
    model, hist = train_cnn(RowView(store, tr), store.y[tr], len(store.classes), mean, std, device, a.epochs, a.bs,
                            a.lr, a.width, a.workers, a.oof_seed, None,
                            log=lambda r: print(f"fold {a.oof_fold}", r, flush=True))
    L, E = crop_outputs(model, RowView(store, te), mean, std, device)
    save_outputs(out, store, te, L, E, f"fold{a.oof_fold}")
    acc = (clip_probs(L).argmax(1) == store.y[te]).mean()
    print(f"fold {a.oof_fold}: trained on {len(tr)} clips, held-out {len(te)} clips, out-of-fold accuracy {acc:.3f}")


def oof_merge(a, store):
    """Put the five folds together: one row per clip, in track-id order, ready to sit next to notebook 03b's scores."""
    out = os.path.join(a.out, "oof")
    parts = [(np.load(os.path.join(out, f"fold{k}_track_id.npy")), np.load(os.path.join(out, f"fold{k}_crop_logits.npy")),
              np.load(os.path.join(out, f"fold{k}_crop_emb.npy"))) for k in range(a.oof_folds)]
    ids = np.concatenate([p[0] for p in parts]); o = np.argsort(ids)
    if len(ids) != len(store.frame) or len(np.unique(ids)) != len(ids):
        raise SystemExit(f"folds cover {len(np.unique(ids))} of {len(store.frame)} clips: run every --oof-fold first")
    L = np.concatenate([p[1] for p in parts])[o]; E = np.concatenate([p[2] for p in parts])[o]
    fold = np.concatenate([np.full(len(p[0]), k) for k, p in enumerate(parts)])[o]
    np.savez_compressed(os.path.join(a.out, "cnn_oof.npz"), track_id=ids[o], fold=fold, crop_logits=L, crop_emb=E,
                        probs=clip_probs(L), classes=np.array(store.classes))
    y = store.frame.set_index("track_id").genre.reindex(ids[o]).map({c: i for i, c in enumerate(store.classes)}).to_numpy()
    print(f"wrote cnn_oof.npz: {len(ids)} clips, out-of-fold accuracy {(clip_probs(L).argmax(1) == y).mean():.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mels", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--meta-dir", default=None, help="only needed if <split>_y.csv has no artist_id column")
    ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--score-test", action="store_true", help="also report test accuracy (do this once, at the end)")
    ap.add_argument("--no-curve", action="store_true", help="skip the per-epoch validation pass (faster)")
    ap.add_argument("--gradcam-split", default="validation", choices=SPLITS)
    ap.add_argument("--gradcam-per-class", type=int, default=50)
    ap.add_argument("--oof-fold", type=int, default=None, help="train without artist-fold k and predict it")
    ap.add_argument("--oof-folds", type=int, default=5); ap.add_argument("--oof-seed", type=int, default=0)
    ap.add_argument("--oof-merge", action="store_true", help="merge the folds written by --oof-fold")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    store = MelStore(a.mels, a.meta_dir)
    print("device:", device, "| clips per split:", store.frame.split.value_counts().to_dict(), flush=True)
    if a.oof_merge:
        oof_merge(a, store)
    elif a.oof_fold is not None:
        oof_fold(a, store, device)
    else:
        official_split(a, store, device)


if __name__ == "__main__":
    main()
