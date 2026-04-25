"""Publication figures F1-F4 for the GRSL paper. 300 DPI, IEEE single-column."""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from yieldcast.data_io import PROCESSED, skill_scores_path
from yieldcast.horizons import HORIZONS, STATE_NAMES

REPO = Path(__file__).resolve().parents[1]
FIG_DIR = REPO / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 9,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})

H_LABELS = {181: "Jun 30", 212: "Jul 31", 227: "Aug 15"}
H_ORDER = [181, 212, 227]
MODEL_COLORS = {"ridge": "#888", "rf": "#4477AA", "catboost": "#EE6677"}
MODEL_LABEL = {"ridge": "Ridge", "rf": "Random Forest", "catboost": "CatBoost"}


def _save(fig, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"{name}.{ext}")
    plt.close(fig)
    print(f"wrote {name}.pdf + .png")


def fig1_skill_curve(scores: pd.DataFrame) -> None:
    """LOYO + LOSO mean R² ± std vs horizon, one panel per CV, all 3 models."""
    sub = scores[(scores.ablation == "full") & (scores.model.isin(["ridge", "rf", "catboost"]))]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    for ax, cv, title in zip(axes, ["loyo", "loso"], ["LOYO (14 folds)", "LOSO (6 folds)"]):
        for model in ["ridge", "rf", "catboost"]:
            d = (sub[(sub.cv == cv) & (sub.model == model)]
                 .set_index("horizon_doy").reindex(H_ORDER))
            ax.errorbar(
                range(len(H_ORDER)),
                d["r2_mean"], yerr=d["r2_std"],
                marker="o", capsize=3, lw=1.4,
                color=MODEL_COLORS[model], label=MODEL_LABEL[model],
            )
        ax.set_xticks(range(len(H_ORDER)))
        ax.set_xticklabels([H_LABELS[h] for h in H_ORDER])
        ax.set_xlabel("Forecast horizon")
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.set_ylim(-0.1, 1.0)
    axes[0].set_ylabel("R² (mean ± 1 std across folds)")
    axes[1].legend(loc="lower right", frameon=False)
    fig.tight_layout()
    _save(fig, "F1_skill_curve")


def fig2_loso_per_state(diag: pd.DataFrame) -> None:
    """Per-state LOSO R² heatmap (CatBoost), 6 states × 3 horizons."""
    sub = diag[(diag.model == "catboost") & (diag.cv == "loso") & (diag.ablation == "full")]
    pv = sub.pivot(index="fold", columns="horizon_doy", values="r2").reindex(columns=H_ORDER)
    pv.index = [STATE_NAMES.get(s, s) for s in pv.index]
    order = ["IL", "IN", "IA", "MN", "MO", "NE"]
    pv = pv.reindex(order)

    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    im = ax.imshow(pv.values, cmap="RdYlGn", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(H_ORDER)))
    ax.set_xticklabels([H_LABELS[h] for h in H_ORDER])
    ax.set_yticks(range(len(pv.index)))
    ax.set_yticklabels(pv.index)
    ax.set_xlabel("Forecast horizon")
    ax.set_ylabel("Held-out state")
    for i in range(pv.shape[0]):
        for j in range(pv.shape[1]):
            v = pv.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    color="black" if 0.3 < v < 0.85 else "white", fontsize=8)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.04)
    cb.set_label("R²")
    fig.tight_layout()
    _save(fig, "F2_loso_per_state")


def fig3_loyo_per_year(diag: pd.DataFrame) -> None:
    """Per-year LOYO R² (CatBoost full, 3 horizons stacked bars)."""
    sub = diag[(diag.model == "catboost") & (diag.cv == "loyo") & (diag.ablation == "full")]
    pv = sub.pivot(index="fold", columns="horizon_doy", values="r2").reindex(columns=H_ORDER)
    pv.index = pv.index.astype(int)
    pv = pv.sort_index()

    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    width = 0.27
    x = np.arange(len(pv.index))
    for i, h in enumerate(H_ORDER):
        ax.bar(x + (i - 1) * width, pv[h], width=width, label=H_LABELS[h],
               color=plt.cm.viridis(i / 3.0))
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([str(y) for y in pv.index], rotation=0)
    ax.set_xlabel("Held-out year (LOYO)")
    ax.set_ylabel("R²")
    drought_yrs = {2012, 2020, 2022}
    for xi, yr in zip(x, pv.index):
        if int(yr) in drought_yrs:
            ax.axvspan(xi - 0.45, xi + 0.45, color="orange", alpha=0.12, zorder=-1)
    ax.set_ylim(-0.4, 1.0)
    ax.legend(loc="lower right", frameon=False, ncol=3)
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    _save(fig, "F3_loyo_per_year")


def fig4_conformal(conf: pd.DataFrame) -> None:
    """Conformal coverage: target=0.9 line vs achieved, by horizon × cv (CatBoost)."""
    sub = conf[conf.model == "catboost"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    for ax, cv, title in zip(axes, ["loyo", "loso"], ["LOYO", "LOSO"]):
        d = sub[sub.cv == cv]
        for i, h in enumerate(H_ORDER):
            dh = d[d.horizon_doy == h]
            x = np.full(len(dh), i) + np.random.uniform(-0.12, 0.12, size=len(dh))
            ax.scatter(x, dh.coverage, alpha=0.65, s=28, color="#4477AA",
                       edgecolor="white", lw=0.5)
            ax.scatter(i, dh.coverage.mean(), marker="_", s=420, color="#222", lw=2)
        ax.axhline(0.9, color="#EE6677", ls="--", lw=1, label="Target = 0.90")
        ax.set_xticks(range(len(H_ORDER)))
        ax.set_xticklabels([H_LABELS[h] for h in H_ORDER])
        ax.set_title(title)
        ax.set_xlabel("Forecast horizon")
        ax.set_ylim(0.2, 1.05)
        ax.grid(alpha=0.25, axis="y")
    axes[0].set_ylabel("Empirical coverage of 90% interval")
    axes[1].legend(loc="lower right", frameon=False)
    fig.tight_layout()
    _save(fig, "F4_conformal_coverage")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--all", action="store_true", default=True)
    args = p.parse_args()

    scores = pd.read_csv(skill_scores_path())
    diag = pd.read_parquet(PROCESSED / "diagnostics.parquet")
    conf = pd.read_csv(PROCESSED / "conformal.csv")

    fig1_skill_curve(scores)
    fig2_loso_per_state(diag)
    fig3_loyo_per_year(diag)
    fig4_conformal(conf)
    return 0


if __name__ == "__main__":
    sys.exit(main())
