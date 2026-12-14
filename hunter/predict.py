"""Classify one audio clip with the locally refitted CNN."""
import argparse
from pathlib import Path

import pandas as pd
import torch

from audio import decode, logmel
from spectrogram import ClipNet, infer


def predict(raw, checkpoint):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = ClipNet(len(saved["classes"]))
    model.load_state_dict(saved["weights"])
    x = torch.from_numpy(logmel(*decode(raw))).float().unsqueeze(0)
    probabilities, _ = infer(model, x, saved["mean"], saved["std"])
    return pd.Series(probabilities[0], index=saved["classes"]).sort_values(ascending=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("audio", type=Path)
    p.add_argument("--checkpoint", type=Path, default=Path("results/hunter/cnn/clipnet.pt"))
    args = p.parse_args()
    print(predict(args.audio.read_bytes(), args.checkpoint).to_string(float_format="{:.2%}".format))
