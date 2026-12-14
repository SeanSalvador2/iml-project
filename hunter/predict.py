"""Classify one clip with the CNN-feature SVM from a completed local fit."""
import argparse
from pathlib import Path

import joblib
from sklearn.metrics.pairwise import rbf_kernel
import torch

from audio import decode, logmel
from spectrogram import ClipNet, infer


def predict(raw, root):
    checkpoint = torch.load(root / "cnn/clipnet.pt", map_location="cpu", weights_only=True)
    cnn = ClipNet(len(checkpoint["classes"]))
    cnn.load_state_dict(checkpoint["weights"])
    mel = torch.from_numpy(logmel(*decode(raw))).float().unsqueeze(0)
    _, h = infer(cnn, mel, checkpoint["mean"], checkpoint["std"])
    # Only load artifacts produced by your own local fit.
    model, scaler, basis, width = joblib.load(root / "kernels/audio_svm.joblib")
    row = rbf_kernel(scaler.transform(h).astype(float), basis, gamma=width)
    return model.predict(row)[0]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("audio", type=Path)
    args = p.parse_args()
    print(predict(args.audio.read_bytes(), Path(__file__).resolve().parents[1] / "results/course"))
