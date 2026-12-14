"""Baselines on FMA precomputed librosa features (official artist-filtered split).

Models (ties to S&DS 665):
  * L1-regularized multinomial logistic regression (lasso, L2-L3): full regularization
    path over C = 1/lambda, standardized features, lambda chosen on the validation split.
  * Kernel SVM with Mercer kernels (L5-L6, MK notes): Gaussian/RBF (bandwidth gamma and C tuned
    on validation) and polynomial.
  * Random Fourier features + linear classifier (L9 random features): approximates the RBF
    kernel; sweep the number of features D.
Outputs: metrics JSON, confusion matrices, lasso path by feature group, group permutation importance.

Usage:
  python src/baselines.py --meta-dir data/fma_metadata --out results/small_all
  python src/baselines.py --meta-dir data/fma_metadata --feature-set mfcc --out results/small_mfcc --quick
"""
import argparse
import json
import os
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from fma_data import FEATURE_SETS, column_groups, get_split

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


def l1_logreg(C, max_iter, seed):
    """L1 (lasso) multinomial logistic regression, compatible with old and new scikit-learn
    (penalty= was replaced by l1_ratio= in recent releases)."""
    try:
        return LogisticRegression(l1_ratio=1.0, C=C, solver="saga", max_iter=max_iter, tol=1e-3, random_state=seed)
    except TypeError:
        return LogisticRegression(penalty="l1", C=C, solver="saga", max_iter=max_iter, tol=1e-3, random_state=seed)


def evaluate(name, model, X, y, classes, out):
    pred = model.predict(X)
    cm = confusion_matrix(y, pred, labels=classes)
    pd.DataFrame(cm, index=classes, columns=classes).to_csv(os.path.join(out, f"cm_{name}.csv"))
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    cmn = cm / cm.sum(1, keepdims=True)
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if cmn[i, j] > 0.5 else "black")
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"{name}: row-normalized confusion")
    fig.tight_layout(); fig.savefig(os.path.join(out, f"cm_{name}.png"), dpi=150); plt.close(fig)
    rep = classification_report(y, pred, labels=classes, output_dict=True, zero_division=0)
    return {"accuracy": accuracy_score(y, pred), "macro_f1": f1_score(y, pred, average="macro"),
            "per_class": {c: {k: rep[c][k] for k in ("precision", "recall", "f1-score")} for c in classes}}


def group_permutation_importance(model, X, y, groups, n_repeats, rng):
    """Drop in test accuracy when all columns of a feature group are permuted jointly
    (joint permutation keeps within-group correlation, unlike per-column importance)."""
    base = accuracy_score(y, model.predict(X))
    res = {}
    for g in sorted(set(groups)):
        cols = np.where(groups == g)[0]
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            perm = rng.permutation(len(Xp))
            Xp[:, cols] = Xp[perm][:, cols]
            drops.append(base - accuracy_score(y, model.predict(Xp)))
        res[g] = {"mean_drop": float(np.mean(drops)), "sd": float(np.std(drops))}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta-dir", required=True)
    ap.add_argument("--subset", default="small", choices=["small", "medium"])
    ap.add_argument("--feature-set", default="all", choices=list(FEATURE_SETS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--quick", action="store_true", help="small grids for a smoke test")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    t0 = time.time()

    data = get_split(args.meta_dir, args.subset, args.feature_set)
    (Xtr_df, ytr), (Xva_df, yva), (Xte_df, yte) = data["training"], data["validation"], data["test"]
    classes = sorted(ytr.unique())
    groups, featnames = column_groups(Xtr_df)
    groups = groups.values
    print(f"train {len(ytr)} val {len(yva)} test {len(yte)} dims {Xtr_df.shape[1]} classes {classes}")

    # Standardize with training statistics only (L2 s36: lasso needs standardized features).
    sc = StandardScaler().fit(Xtr_df.values)
    Xtr, Xva, Xte = (sc.transform(d.values) for d in (Xtr_df, Xva_df, Xte_df))
    Xtrva, ytrva = np.vstack([Xtr, Xva]), pd.concat([ytr, yva])
    results = {"config": vars(args), "n": {"train": len(ytr), "val": len(yva), "test": len(yte)},
               "dims": int(Xtr.shape[1]), "classes": classes}

    # ---------- 1. L1 logistic regression: regularization path ----------
    Cs = np.logspace(-3, 0.5, 6 if args.quick else 14)
    path = []
    for C in Cs:
        m = l1_logreg(C, 300 if args.quick else 2000, args.seed).fit(Xtr, ytr)
        nz = np.abs(m.coef_).max(0) > 1e-8           # feature used by any class
        row = {"C": C, "val_acc": accuracy_score(yva, m.predict(Xva)),
               "val_macro_f1": f1_score(yva, m.predict(Xva), average="macro"),
               "n_features_used": int(nz.sum()), "n_nonzero_coefs": int((np.abs(m.coef_) > 1e-8).sum())}
        for g in sorted(set(groups)):
            row[f"used::{g}"] = int(nz[groups == g].sum())
        path.append(row)
        print(f"L1-LR C={C:.4g} val_acc={row['val_acc']:.3f} features_used={row['n_features_used']}")
    path = pd.DataFrame(path); path.to_csv(os.path.join(args.out, "lasso_path.csv"), index=False)
    bestC = float(path.loc[path.val_acc.idxmax(), "C"])
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].semilogx(path.C, path.val_acc, "o-"); ax[0].set_xlabel("C = 1/lambda"); ax[0].set_ylabel("validation accuracy")
    ax[0].axvline(bestC, ls="--", c="gray")
    for g in sorted(set(groups)):
        ax[1].semilogx(path.C, path[f"used::{g}"] / (groups == g).sum(), "o-", label=g)
    ax[1].set_xlabel("C = 1/lambda"); ax[1].set_ylabel("fraction of group's features selected"); ax[1].legend(fontsize=7)
    fig.suptitle("L1 logistic regression path"); fig.tight_layout()
    fig.savefig(os.path.join(args.out, "lasso_path.png"), dpi=150); plt.close(fig)

    l1 = l1_logreg(bestC, 300 if args.quick else 3000, args.seed).fit(Xtrva, ytrva)
    results["l1_logreg"] = {"best_C": bestC, **evaluate("l1_logreg", l1, Xte, yte, classes, args.out)}
    coef = pd.DataFrame(l1.coef_.T, index=[f"{a}|{b}|{c}" for a, b, c in Xtr_df.columns], columns=l1.classes_)
    coef.to_csv(os.path.join(args.out, "l1_coefficients.csv"))
    used = np.abs(l1.coef_) > 1e-8
    results["l1_logreg"]["features_used"] = int(used.any(0).sum())
    results["l1_logreg"]["features_used_by_feature"] = (
        pd.Series(used.any(0), index=featnames.values).groupby(level=0).sum().astype(int).to_dict())
    results["l1_logreg"]["group_perm_importance"] = group_permutation_importance(
        l1, Xte, yte, groups, 3 if args.quick else 10, rng)

    # ---------- 2. Kernel SVMs (Mercer kernels) ----------
    p = Xtr.shape[1]
    grid = [("rbf", C, g / p) for C in ([1, 10] if args.quick else [0.3, 1, 3, 10, 30])
            for g in ([0.5, 1] if args.quick else [0.125, 0.25, 0.5, 1, 2])]
    grid += [("poly", C, None) for C in ([1] if args.quick else [0.1, 1, 10])]
    svm_rows = []
    for kern, C, gamma in grid:
        kw = {"gamma": gamma} if kern == "rbf" else {"degree": 2, "gamma": "scale", "coef0": 1}
        m = SVC(kernel=kern, C=C, **kw).fit(Xtr, ytr)
        svm_rows.append({"kernel": kern, "C": C, "gamma": gamma, "val_acc": accuracy_score(yva, m.predict(Xva))})
        print(f"SVM {kern} C={C} gamma={gamma} val_acc={svm_rows[-1]['val_acc']:.3f}")
    svm_rows = pd.DataFrame(svm_rows); svm_rows.to_csv(os.path.join(args.out, "svm_grid.csv"), index=False)
    for kern in ["rbf", "poly"]:
        b = svm_rows[svm_rows.kernel == kern].sort_values("val_acc").iloc[-1]
        kw = {"gamma": b.gamma} if kern == "rbf" else {"degree": 2, "gamma": "scale", "coef0": 1}
        m = SVC(kernel=kern, C=b.C, **kw).fit(Xtrva, ytrva)
        results[f"svm_{kern}"] = {"best_C": float(b.C), "best_gamma": None if kern == "poly" else float(b.gamma),
                                  **evaluate(f"svm_{kern}", m, Xte, yte, classes, args.out)}
        if kern == "rbf":
            results["svm_rbf"]["group_perm_importance"] = group_permutation_importance(
                m, Xte, yte, groups, 3 if args.quick else 10, rng)
            best_gamma = float(b.gamma)

    # ---------- 3. Random Fourier features approximating the RBF kernel ----------
    rff = []
    for D in ([64, 512] if args.quick else [32, 128, 512, 2048, 8192]):
        phi = RBFSampler(gamma=best_gamma, n_components=D, random_state=args.seed).fit(Xtr)
        m = LogisticRegression(C=1.0, max_iter=2000).fit(phi.transform(Xtr), ytr)
        rff.append({"D": D, "val_acc": accuracy_score(yva, m.predict(phi.transform(Xva))),
                    "test_acc": accuracy_score(yte, m.predict(phi.transform(Xte)))})
        print(f"RFF D={D} val_acc={rff[-1]['val_acc']:.3f}")
    results["random_features"] = rff

    results["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, indent=2, default=float)
    print(json.dumps({k: {m: v[m] for m in ("accuracy", "macro_f1")}
                      for k, v in results.items() if isinstance(v, dict) and "accuracy" in v}, indent=1))


if __name__ == "__main__":
    main()
