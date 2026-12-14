"""Compare frozen test predictions with the original hybrid model."""
import pandas as pd
from matplotlib.ticker import MaxNLocator, PercentFormatter

from figures import GRID, INK, ORANGE, TEAL, plt, save


def draw(root, out):
    metrics = pd.read_csv(root / "metrics.csv", index_col="model")
    paired = pd.read_csv(root / "paired.csv", index_col=["reference", "alternative"])
    errors = pd.read_csv(root / "per_genre.csv")
    recall = errors.pivot(index="genre", columns="model", values="recall")
    # The pipeline only writes a blend if it was selected on validation.
    selected = "blend" if "blend" in metrics.index else "transfer"
    names = {"hybrid": "Original hybrid", "small": "FMA-small descriptors",
             "expanded": "Expanded descriptors", "transfer": "Frozen encoder",
             "blend": "Encoder + expanded FMA"}
    keys = [k for k in names if k in metrics.index]
    delta = paired.loc[(selected, "hybrid")]
    change = (100 * (recall[selected] - recall["hybrid"])).sort_values(ascending=False)

    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    fig.get_layout_engine().set(wspace=0.07)
    for ax in (a, b):
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True, steps=[1, 2, 5, 10]))

    for i, key in enumerate(keys):
        row = metrics.loc[key]
        color = TEAL if key == selected else INK
        a.hlines(i, 100 * row.accuracy_lo, 100 * row.accuracy_hi, lw=2, color=color)
        a.scatter(100 * row.accuracy, i, s=70, color=color, edgecolors="white", zorder=3)
        a.text(1.02, i, f"{row.accuracy:.1%}", va="center", color=color,
               transform=a.get_yaxis_transform(), weight="bold" if key == selected else "normal")
    a.set_yticks(range(len(keys)), [names[k] for k in keys])
    a.set_ylim(len(keys) - 0.5, -0.5)
    a.set_title("Test accuracy  /  95% artist bootstrap")
    a.xaxis.set_major_formatter(PercentFormatter(100, 0))
    a.set_xlabel("Share of tracks classified correctly")

    colors = [TEAL if x >= 0 else ORANGE for x in change]
    b.barh(change.index, change, height=0.56, color=colors)
    b.axvline(0, color=INK, lw=1)
    b.invert_yaxis()
    low, high = min(0, change.min()), max(0, change.max())
    pad = max(1, 0.15 * (high - low))
    b.set_xlim(low - pad, high + pad)
    for i, x in enumerate(change):
        b.annotate(f"{x:+.0f}" if abs(x) >= 0.5 else "0", (x, i), va="center",
                   ha="left" if x >= 0 else "right", xytext=(5 if x >= 0 else -5, 0),
                   textcoords="offset points", fontsize=9)
    b.set_title("Recall change by genre  /  Percentage points")
    b.set_xlabel(f"{names[selected]} minus original hybrid")
    fig.supxlabel(f"Paired test accuracy change   {delta.accuracy * 100:+.1f} points"
                  f"       95% artist bootstrap interval   [{delta.accuracy_lo * 100:+.1f}, "
                  f"{delta.accuracy_hi * 100:+.1f}]", fontsize=11, weight="bold")
    save(fig, out, "improvement")
