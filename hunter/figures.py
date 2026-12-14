"""Redraw diagnostic plots from the CSV files, without fitting models."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

INK, TEAL, ORANGE = "#162F49", "#007A78", "#B24722"
GRID = "#DFE7EC"
HEAT = LinearSegmentedColormap.from_list("sea", ["#F4F8FA", "#ABDCD4", "#108681", "#143854"])
NAMES = {"rbf": "RBF SVM", "balanced": "Equal-family SVM", "rff": "Fourier SVM",
         "poly": "Quadratic SVM", "l1": "L1 logistic", "cnn": "Spectrogram CNN",
         "hybrid": "Hybrid SVM", "matched": "Matched RBF SVM",
         "notebook_cnn": "Notebook 04 CNN"}
plt.rcParams.update({"text.color": INK, "axes.labelcolor": INK, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "axes.titlepad": 12, "axes.titlesize": 12,
                     "axes.edgecolor": GRID, "xtick.color": INK, "ytick.color": INK,
                     "xtick.major.size": 0, "ytick.major.size": 0, "font.size": 10,
                     "axes.spines.right": False, "axes.spines.top": False,
                     "axes.spines.left": False, "legend.frameon": False, "pdf.fonttype": 42})


def save(fig, out, name):
    out.mkdir(exist_ok=True, parents=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=160, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)


def heatmap(ax, frame, lo, hi, fmt):
    image = ax.imshow(frame, cmap=HEAT, vmin=lo, vmax=hi, aspect="auto")
    for (i, j), x in np.ndenumerate(frame.to_numpy()):
        ax.text(j, i, fmt.format(x), ha="center", va="center",
                color="white" if image.norm(x) > 0.55 else INK, fontsize=9)
    ax.set_xticks(np.arange(len(frame.columns)), frame.columns)
    ax.set_yticks(np.arange(len(frame)), frame.index)
    ax.set_xticks(np.arange(len(frame.columns)) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(frame)) - 0.5, minor=True)
    ax.tick_params(which="minor", length=0)
    ax.grid(which="minor", color="white", linewidth=1.5)


def errors(test, out, model="rbf"):
    cm = pd.read_csv(test / f"confusion_normalized_{model}.csv", index_col=0)
    artists = pd.read_csv(test / "concentration.csv", index_col="genre").loc[cm.index]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 5.2), gridspec_kw={"width_ratios": [2.3, 1]},
                               layout="constrained")
    heatmap(a, cm, 0, 0.8, "{:.0%}")
    a.set_xticks(a.get_xticks(), cm.columns, rotation=35, ha="right")
    a.set(xlabel="Predicted genre", ylabel="True genre")
    a.set_title(f"{NAMES[model]}  /  Test predictions by true genre")
    y = np.arange(len(artists))
    b.barh(y, artists.top_share, height=0.47, color=ORANGE)
    for i, row in enumerate(artists.itertuples()):
        b.text(row.top_share + 0.035, i, f"{row.top_share:.0%}", va="center", fontsize=9)
    b.set_yticks(y, [f"{n} artists" for n in artists.artists])
    b.set(ylim=(len(y) - 0.5, -0.5), xlim=(0, 1.16), xlabel="Share of genre's test tracks")
    b.set_xticks([0, 0.5, 1], ["0%", "50%", "100%"])
    b.set_title("Largest artist per genre")
    save(fig, out, "confusion" if model == "rbf" else f"confusion_{model}")


def validation(root, out):
    grid = pd.read_csv(root / "kernels/grid.csv")
    rbf = grid[grid.model == "rbf"].pivot(index="C", columns="scale", values="val_acc")
    rff = pd.read_csv(root / "kernels/fourier.csv").groupby("D").val_acc.agg(["min", "mean", "max"])
    ab = pd.read_csv(root / "kernels/ablation.csv")
    ab = ab[ab["mode"] == "without"].sort_values("full_minus_subset")
    path = pd.read_csv(root / "l1/path.csv")
    fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(11, 7.3), layout="constrained")
    fig.get_layout_engine().set(wspace=0.07, hspace=0.11)
    heatmap(a, rbf, rbf.min().min(), rbf.max().max(), "{:.1%}")
    a.set(xlabel="Bandwidth multiplier  γ × p", ylabel="Penalty  C")
    a.set_title("RBF SVM  /  Validation accuracy")
    b.set_title("Fourier SVM  /  Three random draws")
    b.set_xscale("log", base=2)
    b.axhline(rbf.max().max(), color=ORANGE, ls="--", label="Exact RBF")
    b.fill_between(rff.index, rff["min"], rff["max"], color=TEAL, alpha=0.16)
    b.plot(rff.index, rff["mean"], "o-", color=TEAL, label="Mean and range")
    b.set_xticks(rff.index, rff.index)
    b.set(xlabel="Fourier dimensions", ylabel="Validation accuracy", ylim=(0.30, 0.60))
    b.yaxis.set_major_formatter(PercentFormatter(1, 0))
    b.legend(loc="lower right")
    c.set_title("RBF SVM  /  Omit one feature family")
    drops = 100 * ab.full_minus_subset
    c.barh(ab.group, drops, color=[TEAL if x >= 0 else ORANGE for x in drops], height=0.54)
    c.axvline(0, lw=1, color=INK)
    for i, x in enumerate(drops):
        c.text(max(x, 0) + 0.1, i, f"{x:+.2f}", va="center", fontsize=9)
    c.set_xlim(min(-0.5, drops.min() - 0.1), drops.max() + 1.1)
    c.set_xlabel("Validation accuracy lost (percentage points)")
    d.set_title("L1 logistic  /  Regularization path")
    d.plot(path.n_features_used, path.val_acc, "o-", color=TEAL, ms=4)
    chosen = path[path.selected].iloc[0]
    d.scatter(chosen.n_features_used, chosen.val_acc, s=60, color=ORANGE, zorder=3,
              label=f"Selected C = {chosen.C:.3g}")
    d.set(xlabel="Descriptors used by at least one class", ylabel="Validation accuracy")
    d.yaxis.set_major_formatter(PercentFormatter(1, 0))
    d.legend(loc="lower right")
    for ax in (b, d):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID)
    save(fig, out, "validation")


def scores(test, out):
    metrics = pd.read_csv(test / "metrics.csv", index_col="model")
    paired = pd.read_csv(test / "paired.csv", index_col="alternative")
    paired = paired.loc[paired.reference == "rbf"]
    names = [key for key in NAMES if key in metrics.index]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 1.7 + 0.46 * len(names)), layout="constrained")
    fig.get_layout_engine().set(wspace=0.07)
    for ax, table, color in [(a, metrics, TEAL), (b, paired, ORANGE)]:
        for i, key in enumerate(names):
            if key not in table.index:
                continue
            row = table.loc[key]
            ax.hlines(i, row.accuracy_lo, row.accuracy_hi, color=color, linewidth=2)
            ax.scatter(row.accuracy, i, s=48, color=color, zorder=3, edgecolors="white")
            value = f"{row.accuracy:.1%}" if ax is a else f"{100 * row.accuracy:+.1f}"
            ax.text(1.02, i, value, va="center", transform=ax.get_yaxis_transform())
        ax.set_ylim(len(names) - 0.5, -0.5)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID)
        ax.margins(x=0.05)
    a.set_yticks(range(len(names)), [NAMES[name] for name in names])
    a.set_title("Test accuracy  /  95% artist bootstrap")
    a.xaxis.set_major_formatter(PercentFormatter(1, 0))
    a.set_xlabel("Fraction of test tracks classified correctly")
    b.set_yticks([])
    b.axvline(0, ls="--", color=INK, lw=1)
    b.set_title("Paired difference  /  RBF minus each model")
    b.xaxis.set_major_formatter(lambda x, _: f"{100 * x:g}")
    b.set_xlabel("Percentage points   ·   positive favors RBF")
    save(fig, out, "scores")


def audio(root, out):
    history = pd.read_csv(root / "cnn/history.csv")
    selected = history[history.selected].iloc[0]
    mask = pd.read_csv(root / "cnn/occlusion.csv", index_col="first_bin")
    mask = mask.rename(columns={"accuracy_drop": "All"}).T * 100
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained",
                               gridspec_kw={"width_ratios": [1, 1.4]})
    fig.get_layout_engine().set(wspace=0.055)
    a.plot(history.epoch, history.val_acc, "o-", ms=3, color=TEAL)
    a.scatter(selected.epoch, selected.val_acc, s=60, color=ORANGE, zorder=3,
              label=f"Epoch {selected.epoch:.0f}   ·   {selected.val_acc:.2%}")
    a.set_title("CNN  /  Validation accuracy")
    a.set(xlabel="Training epoch", ylabel="Fraction correct")
    a.yaxis.set_major_formatter(PercentFormatter(1, 0))
    a.set_axisbelow(True)
    a.grid(axis="y", color=GRID)
    a.legend(loc="lower right")
    colors = LinearSegmentedColormap.from_list("drop", [ORANGE, "#F7F8F9", TEAL])
    vmax = max(1, np.abs(mask.values).max())
    b.imshow(mask, aspect="auto", cmap=colors, vmin=-vmax, vmax=vmax)
    for (i, j), x in np.ndenumerate(mask.values):
        value = f"{x:+.1f}" if i == 0 else (f"{x:+.0f}" if abs(x) > 0.01 else "0")
        b.text(j, i, value, ha="center", va="center", fontsize=9,
               color="white" if abs(x) > 0.65 * vmax else INK)
    b.axhline(0.5, color="white", lw=3)
    b.set_xticks(range(mask.shape[1]), [f"{i}–{i + 7}" for i in mask.columns], fontsize=8)
    b.set_yticks(range(len(mask)), mask.index)
    b.set_title("Accuracy lost after masking  /  Percentage points")
    b.set_xlabel("Mel bins masked together, from low to high frequency")
    save(fig, out, "audio")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/hunter"))
    p.add_argument("--test", type=Path, default=Path("results/hunter/test"))
    p.add_argument("--out", type=Path, default=Path("results/hunter/figures"))
    args = p.parse_args()
    validation(args.root, args.out)
    errors(args.test, args.out)
    scores(args.test, args.out)
    if (args.root / "cnn/occlusion.csv").is_file():
        audio(args.root, args.out)
    if "hybrid" in pd.read_csv(args.test / "metrics.csv").model.values:
        errors(args.test, args.out, "hybrid")
