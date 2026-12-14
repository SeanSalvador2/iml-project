"""One diagnostic figure from the saved regularization path and test predictions."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd


def draw(root, out):
    path = pd.read_csv(root / "path.csv").sort_values("C")
    chosen = path.loc[path.selected].iloc[0]
    test = pd.read_csv(root / "predictions.csv")
    labels = sorted(test.genre.unique())
    rates = pd.crosstab(test.genre, test.combined, normalize="index").reindex(
        index=labels, columns=labels, fill_value=0)

    ink, teal, accent = "#14304B", "#007873", "#BC481C"
    style = {"font.size": 11, "text.color": ink, "axes.labelcolor": ink,
             "axes.titleweight": "bold", "axes.titlesize": 13, "axes.titlepad": 12,
             "xtick.color": ink, "ytick.color": ink, "pdf.fonttype": 42}
    with plt.rc_context(style):
        fig, (a, b) = plt.subplots(1, 2, figsize=(11.4, 4.9), width_ratios=(1, 1.25),
                                   layout="constrained")
        fig.get_layout_engine().set(wspace=0.06)
        for ax in (a, b):
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, pad=5)

        a.set_title("L1 logistic regression", loc="left")
        a.set(xlabel="Audio descriptors retained", ylabel="Validation accuracy")
        a.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        a.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        a.grid(axis="y", color="#DCE5EA")
        a.margins(y=0.09)
        a.plot(path.n_features_used, path.val_acc, "o-", color=teal, markersize=5)
        label = (f"Selected C = {chosen.C:.3g}\n"
                 f"{chosen.n_features_used:.0f} descriptors, {chosen.val_acc:.1%}")
        a.scatter(chosen.n_features_used, chosen.val_acc, color=accent, s=100, zorder=3,
                  edgecolors="white", label=label)
        a.legend(loc="lower right", frameon=False, handletextpad=0.2)

        b.set_title("Combined kernel SVM on test tracks", loc="left")
        b.set(xlabel="Predicted genre", ylabel="True genre")
        cmap = LinearSegmentedColormap.from_list("teals", ["#F6F9FA", "#9DD9D2", teal, ink])
        ticks = np.arange(len(labels))
        b.pcolormesh(ticks, ticks, rates, shading="nearest", cmap=cmap, vmin=0, vmax=1)
        b.invert_yaxis()
        b.set_xticks(ticks, labels, rotation=38, ha="right", rotation_mode="anchor", fontsize=10)
        b.set_yticks(ticks, labels, fontsize=10)
        for (i, j), value in np.ndenumerate(rates.to_numpy()):
            b.text(j, i, f"{value:.0%}", ha="center", va="center", fontsize=10,
                   color="white" if value > 0.54 else ink, weight="bold" if i == j else "normal")

        out.mkdir(parents=True, exist_ok=True)
        for suffix in ("png", "pdf"):
            fig.savefig(out / f"overview.{suffix}", dpi=180, bbox_inches="tight", pad_inches=0.12)
        plt.close(fig)
