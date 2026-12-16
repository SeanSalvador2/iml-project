"""Embeddings from a frozen network that was pretrained on AudioSet (2 million YouTube clips, 527 sound labels).

Model: EfficientAT MobileNetV3 (Schmid, Koutini, Widmer, ICASSP 2023), https://github.com/fschmid56/EfficientAT
The network below is the same MobileNetV3 as in that repository, written out here so this file stands
alone; only the published weights are downloaded (a plain table of tensors, from the GitHub release).
We never train it. Each 30 s clip is cut into three 10 s windows (the length the network was trained on).
For each window we keep the 960 pooled activations before the classifier (the "embedding") and the
527 AudioSet logits; then we average the three windows.

Needs the decoded audio from src/make_audio_cache.py.
Why this one next to src/pretrained_embeddings.py: it is small enough for a laptop CPU (about 0.35 s per clip on one
core, 45 minutes for fma_small) and its weights sit on GitHub, so it also works where Hugging Face, Zenodo and
essentia.upf.edu are blocked. The output has the same layout, so notebook 10 picks it up as one more embedding.

Output: OUT/audioset_<model>/{split}_X.npy (n, 960), {split}_tags.npy (n, 527), {split}_y.csv, info.json
        OUT/audioset_<model>_tags/ (the 527 label scores again, laid out as an embedding)

Usage: python src/make_embeddings.py --cache data/audio22k --model mn10_as --out data/embeddings
"""
import argparse
import json
import os
import shutil
import time
import urllib.request

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchaudio

SR_IN, SR_NET, WIN = 22050, 32000, 10
RELEASE = "https://github.com/fschmid56/EfficientAT/releases/download/v0.0.1/"
WEIGHTS = {"mn04_as": (0.4, "mn04_as_mAP_432.pt"), "mn10_as": (1.0, "mn10_as_mAP_471.pt"),
           "mn20_as": (2.0, "mn20_as_mAP_478.pt"), "mn40_as": (4.0, "mn40_as_mAP_484.pt")}


# ------------------------------------------------------------------ the network -----
def divisible(v, d=8):
    new = max(d, int(v + d / 2) // d * d)
    return new + d if new < 0.9 * v else new


def conv_bn(cin, cout, k=1, stride=1, groups=1, act=None):
    layers = [nn.Conv2d(cin, cout, k, stride, (k - 1) // 2, groups=groups, bias=False),
              nn.BatchNorm2d(cout, eps=0.001, momentum=0.01)]
    return nn.Sequential(*layers, act()) if act else nn.Sequential(*layers)


class SE(nn.Module):
    """Squeeze-and-excitation over channels: rescale each channel by a gate computed from its mean."""
    def __init__(self, c):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(c, divisible(c // 4)), nn.Linear(divisible(c // 4), c)

    def forward(self, x):
        g = torch.sigmoid(self.fc2(torch.relu(self.fc1(x.mean((2, 3))))))
        return x * g[:, :, None, None]


class SEBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conc_se_layers = nn.ModuleList([SE(c)])

    def forward(self, x):
        return self.conc_se_layers[0](x)


class InvertedResidual(nn.Module):
    def __init__(self, cin, k, cexp, cout, se, hs, stride):
        super().__init__()
        act = nn.Hardswish if hs else nn.ReLU
        layers = [conv_bn(cin, cexp, 1, act=act)] if cexp != cin else []
        layers.append(conv_bn(cexp, cexp, k, stride, groups=cexp, act=act))
        if se:
            layers.append(SEBlock(cexp))
        layers.append(conv_bn(cexp, cout, 1))
        self.block = nn.Sequential(*layers)
        self.res = stride == 1 and cin == cout

    def forward(self, x):
        return x + self.block(x) if self.res else self.block(x)


class MobileNetV3(nn.Module):
    #        in  k  expand out  SE     hardswish stride
    CONF = [(16, 3, 16, 16, False, False, 1), (16, 3, 64, 24, False, False, 2), (24, 3, 72, 24, False, False, 1),
            (24, 5, 72, 40, True, False, 2), (40, 5, 120, 40, True, False, 1), (40, 5, 120, 40, True, False, 1),
            (40, 3, 240, 80, False, True, 2), (80, 3, 200, 80, False, True, 1), (80, 3, 184, 80, False, True, 1),
            (80, 3, 184, 80, False, True, 1), (80, 3, 480, 112, True, True, 1), (112, 3, 672, 112, True, True, 1),
            (112, 5, 672, 160, True, True, 2), (160, 5, 960, 160, True, True, 1), (160, 5, 960, 160, True, True, 1)]

    def __init__(self, width=1.0, n_classes=527):
        super().__init__()
        w = lambda c: divisible(c * width)
        layers = [conv_bn(1, w(16), 3, 2, act=nn.Hardswish)]
        layers += [InvertedResidual(w(a), k, w(e), w(o), se, hs, s) for a, k, e, o, se, hs, s in self.CONF]
        layers.append(conv_bn(w(160), 6 * w(160), 1, act=nn.Hardswish))
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(1), nn.Linear(6 * w(160), w(1280)),
                                        nn.Hardswish(), nn.Dropout(0.2), nn.Linear(w(1280), n_classes))

    def forward(self, x):
        h = self.features(x)
        return self.classifier(h), h.mean((2, 3))             # AudioSet logits, embedding


# ------------------------------------------------------------------ its input -------
class LogMel(nn.Module):
    """The log-mel front end the network was trained with (32 kHz, 128 mel bands, 10 ms hop)."""
    def __init__(self, n_mels=128, n_fft=1024, win=800, hop=320):
        super().__init__()
        self.n_fft, self.win, self.hop = n_fft, win, hop
        self.register_buffer("window", torch.hann_window(win, periodic=False))
        self.register_buffer("pre", torch.tensor([[[-.97, 1.0]]]))
        basis, _ = torchaudio.compliance.kaldi.get_mel_banks(n_mels, n_fft, SR_NET, 0.0, SR_NET // 2 - 1000,
                                                              vtln_low=100.0, vtln_high=-500.0, vtln_warp_factor=1.0)
        self.register_buffer("basis", nn.functional.pad(basis, (0, 1)))

    def forward(self, x):                                     # x: (B, samples)
        x = nn.functional.conv1d(x.unsqueeze(1), self.pre).squeeze(1)
        s = torch.stft(x, self.n_fft, hop_length=self.hop, win_length=self.win, window=self.window,
                       center=True, return_complex=True).abs() ** 2
        return ((self.basis @ s + 1e-5).log() + 4.5) / 5.0   # (B, 128, frames)


def load_network(name, weights_dir):
    width, fname = WEIGHTS[name]
    path = os.path.join(weights_dir, fname)
    if not os.path.exists(path):
        os.makedirs(weights_dir, exist_ok=True)
        urllib.request.urlretrieve(RELEASE + fname, path)
    net = MobileNetV3(width)
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))   # strict: every tensor must match
    return net.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="mn10_as"); ap.add_argument("--weights-dir", default="data/pretrained")
    ap.add_argument("--batch", type=int, default=8); ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None, help="only the first N clips of each split (for a quick check)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    a.out = os.path.join(a.out, "audioset_" + a.model.split("_")[0])
    os.makedirs(a.out, exist_ok=True)
    net, mel = load_network(a.model, a.weights_dir), LogMel().eval()
    resample = torchaudio.transforms.Resample(SR_IN, SR_NET)
    for split in ["test", "validation", "training"]:
        A = np.load(os.path.join(a.cache, f"{split}_audio.npy"), mmap_mode="r")
        n = len(A) if a.limit is None else min(a.limit, len(A))
        embs, tags, t0 = [], [], time.time()
        for s in range(0, n, a.batch):
            x = torch.from_numpy(A[s:min(s + a.batch, n)].astype(np.float32) / 32768)
            x = resample(x)[:, :SR_NET * WIN * 3].reshape(len(x) * 3, SR_NET * WIN)        # three 10 s windows
            with torch.no_grad():
                logits, feat = net(mel(x).unsqueeze(1))
            embs.append(feat.reshape(-1, 3, feat.shape[-1]).mean(1).numpy())
            tags.append(logits.reshape(-1, 3, logits.shape[-1]).mean(1).numpy())
            if (s // a.batch) % 50 == 0:
                print(split, s, n, f"{time.time() - t0:.0f}s", flush=True)
        np.save(os.path.join(a.out, f"{split}_X.npy"), np.concatenate(embs))
        np.save(os.path.join(a.out, f"{split}_tags.npy"), np.concatenate(tags))
        pd.read_csv(os.path.join(a.cache, f"{split}_y.csv")).iloc[:n][["track_id", "genre", "artist_id"]].to_csv(
            os.path.join(a.out, f"{split}_y.csv"), index=False)
        print(split, "done", np.concatenate(embs).shape, flush=True)
    info = {"model": "audioset_" + a.model, "weights": "EfficientAT " + WEIGHTS[a.model][1] + " (AudioSet), GitHub release",
            "sample_rate": SR_NET, "standin": False, "limit": a.limit}
    json.dump(info, open(os.path.join(a.out, "info.json"), "w"), indent=1)
    # The 527 AudioSet label scores as a second "embedding" folder, so notebook 10 also scores them. Unlike the 960
    # activations these columns have names ("Guitar", "Rapping", ...), which makes the linear model readable.
    tags_dir = a.out + "_tags"
    os.makedirs(tags_dir, exist_ok=True)
    for split in ["test", "validation", "training"]:
        shutil.copy(os.path.join(a.out, f"{split}_tags.npy"), os.path.join(tags_dir, f"{split}_X.npy"))
        shutil.copy(os.path.join(a.out, f"{split}_y.csv"), os.path.join(tags_dir, f"{split}_y.csv"))
    json.dump(dict(info, model=info["model"] + "_tags"), open(os.path.join(tags_dir, "info.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
