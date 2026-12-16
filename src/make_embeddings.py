"""Optional EfficientAT embeddings for notebook 05.

Use the frozen MobileNetV3 from Schmid, Koutini and Widmer (ICASSP 2023).
Source and published weights at https://github.com/fschmid56/EfficientAT.
For mn10_as, average the 960 final convolutional activations across space
and three 10-second windows. The 527 AudioSet logits are unused.

Run src/make_audio_cache.py first. The full run writes each split's X.npy
and matching y.csv under OUT/audioset_mn10/, then a completion file info.json.
Use --limit N for a quick check in a separate preview directory.

python src/make_embeddings.py --cache data/audio22k --model mn10_as --out data/embeddings
"""
import argparse
import json
from pathlib import Path
import time
import urllib.request

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchaudio

from fma import SPLITS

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
    """Save a downloaded checkpoint only after it loads with every key and shape matching."""
    width, fname = WEIGHTS[name]
    path = Path(weights_dir) / fname
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".pt.part")
    net = MobileNetV3(width)
    try:
        source = path if path.is_file() else partial
        if source == partial:
            urllib.request.urlretrieve(RELEASE + fname, partial)
        net.load_state_dict(torch.load(source, map_location="cpu", weights_only=True))
        if source == partial:
            partial.replace(path)
    except Exception as exc:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"Cannot load {path}. Verify or manually download {RELEASE + fname}") from exc
    return net.eval()


def read_cache(folder, split):
    """Reject missing, reordered or skipped rows before passing audio to the network."""
    labels = pd.read_csv(folder / f"{split}_y.csv")
    audio = np.load(folder / f"{split}_audio.npy", mmap_mode="r")
    if (labels.empty or labels[["track_id", "genre", "artist_id"]].isna().any().any()
            or not labels.track_id.is_unique or not np.array_equal(labels.row, np.arange(len(labels)))
            or audio.shape != (len(labels), SR_IN * WIN * 3) or audio.dtype != np.int16):
        raise ValueError(f"Invalid {split} audio cache. Rerun make_audio_cache.py.")
    return audio, labels.drop(columns="row")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--model", default="mn10_as", choices=WEIGHTS)
    ap.add_argument("--weights-dir", default="data/pretrained")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--limit", type=int, help="only the first N clips of each split (preview only)")
    a = ap.parse_args()
    if a.batch < 1 or a.threads < 1 or (a.limit is not None and a.limit < 1):
        ap.error("batch, threads and limit must be positive")
    torch.set_num_threads(a.threads)
    folder = "audioset_" + a.model.split("_")[0]
    out = a.out / (folder if a.limit is None else folder + "_preview")
    out.mkdir(parents=True, exist_ok=True)
    cache = {s: read_cache(a.cache, s) for s in SPLITS}
    net, mel = load_network(a.model, a.weights_dir), LogMel().eval()
    resample = torchaudio.transforms.Resample(SR_IN, SR_NET)
    # A previous completion record cannot describe a partially overwritten run.
    info_path = out / "info.json"
    info_path.unlink(missing_ok=True)
    for split, (audio, labels) in cache.items():
        n = len(audio) if a.limit is None else min(a.limit, len(audio))
        embs, t0 = [], time.time()
        for s in range(0, n, a.batch):
            x = torch.from_numpy(audio[s:min(s + a.batch, n)].astype(np.float32) / 32768)
            # The outer clip axis becomes three consecutive windows. Restore it before averaging.
            x = resample(x).reshape(len(x) * 3, SR_NET * WIN)
            with torch.no_grad():
                _, feat = net(mel(x).unsqueeze(1))
            embs.append(feat.reshape(-1, 3, feat.shape[-1]).mean(1).numpy())
            if (s // a.batch) % 50 == 0:
                print(split, s, n, f"{time.time() - t0:.0f}s", flush=True)
        matrix = np.concatenate(embs)
        if matrix.shape != (n, 6 * divisible(160 * WEIGHTS[a.model][0])) or not np.isfinite(matrix).all():
            raise ValueError(f"Invalid embeddings for {split}")
        np.save(out / f"{split}_X.npy", matrix)
        labels.iloc[:n].to_csv(out / f"{split}_y.csv", index=False)
        print(split, "done", matrix.shape, flush=True)
    info = {"model": "audioset_" + a.model, "weights": "EfficientAT " + WEIGHTS[a.model][1] + " (AudioSet), GitHub release",
            "sample_rate": SR_NET, "standin": False, "limit": a.limit}
    info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
