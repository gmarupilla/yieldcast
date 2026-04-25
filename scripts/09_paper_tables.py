"""LaTeX tables T1 (main skill table) + T2 (per-state per-horizon LOSO)."""
import sys
from pathlib import Path

import pandas as pd

from yieldcast.data_io import PROCESSED, skill_scores_path
from yieldcast.horizons import HORIZONS, STATE_NAMES

REPO = Path(__file__).resolve().parents[1]
TABLE_DIR = REPO / "paper"
TABLE_DIR.mkdir(parents=True, exist_ok=True)

H_LABELS = {181: "Jun 30", 212: "Jul 31", 227: "Aug 15"}
H_ORDER = [181, 212, 227]
MODEL_LABEL = {"ridge": "Ridge", "rf": "Random Forest", "catboost": "CatBoost", "lstm": "LSTM"}


def t1_main_skill(scores: pd.DataFrame, pooled: pd.DataFrame) -> str:
    """Model × CV × Horizon: fold-mean R², fold-pooled R², RMSE, NRMSE."""
    sub = scores[(scores.ablation == "full") & (scores.model.isin(["ridge", "rf", "catboost"]))]
    psub = pooled[(pooled.ablation == "full") & (pooled.model.isin(["ridge", "rf", "catboost"]))]
    rows = []
    for model in ["ridge", "rf", "catboost"]:
        for cv in ["loyo", "loso"]:
            r = {"model": MODEL_LABEL[model], "cv": cv.upper()}
            for h in H_ORDER:
                dq = sub[(sub.model == model) & (sub.cv == cv) & (sub.horizon_doy == h)]
                pq = psub[(psub.model == model) & (psub.cv == cv) & (psub.horizon_doy == h)]
                if len(dq) == 0 or len(pq) == 0:
                    r[f"fmr2_{h}"] = "--"
                    r[f"pr2_{h}"] = "--"
                    r[f"rmse_{h}"] = "--"
                    r[f"nrmse_{h}"] = "--"
                    continue
                d = dq.iloc[0]; p = pq.iloc[0]
                r[f"fmr2_{h}"]   = f"{d.r2_mean:.2f}$\\pm${d.r2_std:.2f}"
                r[f"pr2_{h}"]    = f"{p.r2_pooled:.2f}"
                r[f"rmse_{h}"]   = f"{p.rmse_pooled:.1f}"
                r[f"nrmse_{h}"]  = f"{p.nrmse_pooled*100:.1f}\\%"
            rows.append(r)
    df = pd.DataFrame(rows)

    lines = [
        r"\begin{table*}[t]",
        r"\caption{Cross-validated skill at three in-season horizons under both protocols. "
        r"\textbf{R\textsuperscript{2}\textsubscript{fmean}} averages per-fold R\textsuperscript{2} "
        r"(reported in most prior work); \textbf{R\textsuperscript{2}\textsubscript{pool}} concatenates "
        r"all fold test predictions into a single pooled regression score (constant denominator across "
        r"protocols, so the LOYO-vs-LOSO comparison is on equal footing). \textbf{RMSE} (bu/ac) and "
        r"\textbf{NRMSE} (RMSE / mean yield) are also pool-computed. LOYO = leave-one-year-out "
        r"(14 folds, 2010--2023); LOSO = leave-one-state-out (6 folds, IL/IN/IA/MN/MO/NE). "
        r"Full-feature models with within-fold linear-year detrending.}",
        r"\label{tab:main}",
        r"\centering",
        r"\setlength{\tabcolsep}{3pt}",
        r"\small",
        r"\begin{tabular}{llcccccccccccc}",
        r"\toprule",
        r" & & \multicolumn{3}{c}{\textbf{R$^2$\textsubscript{fmean}}} "
        r"& \multicolumn{3}{c}{\textbf{R$^2$\textsubscript{pool}}} "
        r"& \multicolumn{3}{c}{\textbf{RMSE} (bu/ac)} "
        r"& \multicolumn{3}{c}{\textbf{NRMSE}} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}\cmidrule(lr){12-14}",
        r"Model & CV & Jun30 & Jul31 & Aug15 & Jun30 & Jul31 & Aug15 "
        r"& Jun30 & Jul31 & Aug15 & Jun30 & Jul31 & Aug15 \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"{r['model']} & {r['cv']} "
            f"& {r['fmr2_181']} & {r['fmr2_212']} & {r['fmr2_227']} "
            f"& {r['pr2_181']} & {r['pr2_212']} & {r['pr2_227']} "
            f"& {r['rmse_181']} & {r['rmse_212']} & {r['rmse_227']} "
            f"& {r['nrmse_181']} & {r['nrmse_212']} & {r['nrmse_227']} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines)


def t2_loso_per_state(diag: pd.DataFrame) -> str:
    """Per-state LOSO R² by horizon (CatBoost full)."""
    sub = diag[(diag.model == "catboost") & (diag.cv == "loso") & (diag.ablation == "full")]
    pv = sub.pivot(index="fold", columns="horizon_doy", values="r2").reindex(columns=H_ORDER)
    pv.index = [STATE_NAMES.get(s, s) for s in pv.index]
    order = ["IL", "IN", "IA", "MN", "MO", "NE"]
    pv = pv.reindex(order)

    counts = sub.pivot(index="fold", columns="horizon_doy", values="n").reindex(columns=H_ORDER)
    counts.index = [STATE_NAMES.get(s, s) for s in counts.index]
    counts = counts.reindex(order)

    lines = [
        r"\begin{table}[t]",
        r"\caption{Per-state LOSO R$^2$ for the CatBoost model at each forecast horizon. "
        r"$n$ = held-out county-years (2010--2023). Heartland states (IL/IN/IA/MN) "
        r"generalize substantially better than marginal/irrigated states (MO/NE).}",
        r"\label{tab:per_state}",
        r"\centering",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"State & Jun 30 & Jul 31 & Aug 15 & $n$ \\",
        r"\midrule",
    ]
    for s in order:
        n = int(counts.loc[s, H_ORDER[-1]])
        lines.append(
            f"{s} & {pv.loc[s, 181]:.3f} & {pv.loc[s, 212]:.3f} & {pv.loc[s, 227]:.3f} & {n} \\\\"
        )
    mean = pv.mean()
    lines.append(
        rf"\midrule Mean & {mean[181]:.3f} & {mean[212]:.3f} & {mean[227]:.3f} & --- \\"
    )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def t3_loyo_per_year(diag: pd.DataFrame) -> str:
    """Per-year LOYO R² (CatBoost full, Aug 15 only for space)."""
    sub = diag[(diag.model == "catboost") & (diag.cv == "loyo") & (diag.ablation == "full")
               & (diag.horizon_doy == 227)].sort_values("fold")
    sub["fold"] = sub["fold"].astype(int)
    sub = sub.sort_values("fold")
    drought = {2012, 2020, 2022}

    lines = [
        r"\begin{table}[t]",
        r"\caption{Per-year LOYO performance at the Aug 15 horizon (CatBoost). "
        r"Drought years marked $\dagger$. The worst-performing folds (2014, 2023) "
        r"are high-yielding non-drought years; under quadratic detrending both "
        r"recover substantially (see \S\ref{sec:results}-C).}",
        r"\label{tab:per_year}",
        r"\centering",
        r"\begin{tabular}{lcc}",
        r"\toprule",
        r"Year & R$^2$ & RMSE (bu/ac) \\",
        r"\midrule",
    ]
    for _, r in sub.iterrows():
        yr = int(r["fold"])
        mark = r"$\dagger$" if yr in drought else ""
        lines.append(f"{yr}{mark} & {r.r2:+.3f} & {r.rmse:.1f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def t4_detrender_sensitivity() -> str:
    """Compact LOYO mean R² across detrenders + 2014/2023 fold R² (Aug 15 only)."""
    sens = pd.read_parquet(PROCESSED / "detrender_sensitivity.parquet")
    sens = sens[sens.horizon_doy == 227]

    rows = []
    for tag in ["linear", "quad", "cubic"]:
        d = sens[sens.detrender == tag]
        if len(d) == 0:
            continue
        d2014 = d[d.year == 2014]
        d2023 = d[d.year == 2023]
        rows.append({
            "tag": tag,
            "mean": float(d.r2.mean()),
            "y2014": float(d2014.r2.iloc[0]) if len(d2014) else float("nan"),
            "y2023": float(d2023.r2.iloc[0]) if len(d2023) else float("nan"),
        })

    lines = [
        r"\begin{table}[t]",
        r"\caption{Detrender sensitivity at Aug~15 (CatBoost LOYO). Quadratic recovers "
        r"the worst two folds (2014 and 2023) but degrades the all-fold mean; cubic destabilises. "
        r"The LOYO-vs-LOSO ranking is preserved under all three detrenders (LOSO mean $\geq 0.55$ pooled). "
        r"Linear is reported in Table~\ref{tab:main}.}",
        r"\label{tab:detrender}",
        r"\centering",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Detrender & 2014 R$^2$ & 2023 R$^2$ & 14-fold mean R$^2$ \\",
        r"\midrule",
    ]
    for r in rows:
        lines.append(f"{r['tag'].capitalize()} & {r['y2014']:+.3f} & {r['y2023']:+.3f} & {r['mean']:+.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def main() -> int:
    scores = pd.read_csv(skill_scores_path())
    pooled = pd.read_csv(PROCESSED / "skill_scores_pooled.csv")
    diag = pd.read_parquet(PROCESSED / "diagnostics.parquet")

    t1 = t1_main_skill(scores, pooled)
    t2 = t2_loso_per_state(diag)
    t4 = t4_detrender_sensitivity()
    # T3 (per-year LOYO) dropped to preserve GRSL 5-page limit;
    # Fig.~3 carries the same information visually.

    out_path = TABLE_DIR / "tables.tex"
    out_path.write_text("\n\n".join([t1, t2, t4]) + "\n")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
