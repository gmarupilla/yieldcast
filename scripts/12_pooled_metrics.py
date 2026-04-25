"""Item 1: fold-pooled R² and NRMSE for honest cross-protocol comparison.

Reviewer concern: fold-MEAN R² uses each fold's own Var(y) as denominator,
so LOYO (6 states × 1 year) and LOSO (1 state × 14 years) end up with
different denominators that artificially inflate the R² gap. Fold-POOLED R²
concatenates all fold test predictions and computes ONE R² on the union --
single global Var(y) for both protocols. NRMSE = RMSE / mean(y_true) gives
a scale-free magnitude comparison.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from yieldcast.data_io import PROCESSED


def main() -> int:
    rows = []
    for f in sorted(PROCESSED.glob("fold_predictions_*.parquet")):
        stem = f.stem.replace("fold_predictions_", "")
        parts = stem.split("_")
        model = parts[0]
        cv = parts[1]
        try:
            horizon = int(parts[2])
        except ValueError:
            continue
        ablation = "_".join(parts[3:]) if len(parts) > 3 else "full"
        df = pd.read_parquet(f)
        if len(df) == 0:
            continue
        y_true = df["y_true"].to_numpy()
        y_pred = df["y_pred"].to_numpy()
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        rows.append({
            "model": model,
            "cv": cv,
            "horizon_doy": horizon,
            "ablation": ablation,
            "n_pooled": len(df),
            "r2_pooled": float(r2_score(y_true, y_pred)),
            "rmse_pooled": rmse,
            "mae_pooled": float(mean_absolute_error(y_true, y_pred)),
            "nrmse_pooled": float(rmse / y_true.mean()),
            "y_true_mean": float(y_true.mean()),
            "y_true_std": float(y_true.std()),
        })

    out = pd.DataFrame(rows)
    out_path = PROCESSED / "skill_scores_pooled.csv"
    out.to_csv(out_path, index=False)
    print(f"wrote {out_path}, rows={len(out)}\n")

    print("=== Pooled R², RMSE, NRMSE for full-feature CatBoost (and ridge / RF) ===")
    sub = out[(out.ablation == "full") & out.model.isin(["ridge", "rf", "catboost"])]
    sub = sub.sort_values(["model", "cv", "horizon_doy"])
    print(sub[["model", "cv", "horizon_doy", "n_pooled", "r2_pooled",
               "rmse_pooled", "nrmse_pooled"]].to_string(index=False))

    # Headline framing: gap on pooled vs gap on fold-mean
    fold_mean = pd.read_csv(PROCESSED / "skill_scores.csv")
    fm = fold_mean[(fold_mean.ablation == "full") & (fold_mean.model == "catboost")
                   & (fold_mean.cv.isin(["loyo", "loso"]))]
    fm = fm.sort_values(["cv", "horizon_doy"])

    print("\n=== HEADLINE: CatBoost gap on different metrics, all 3 horizons ===")
    print(f"{'horizon':<10}{'fold-mean R² gap':>20}{'pooled R² gap':>20}"
          f"{'RMSE gap (bu/ac)':>20}{'NRMSE gap':>15}")
    for h in (181, 212, 227):
        loyo_pool = sub[(sub.model=="catboost") & (sub.cv=="loyo") & (sub.horizon_doy==h)].iloc[0]
        loso_pool = sub[(sub.model=="catboost") & (sub.cv=="loso") & (sub.horizon_doy==h)].iloc[0]
        loyo_fm = fm[(fm.cv=="loyo") & (fm.horizon_doy==h)].iloc[0]
        loso_fm = fm[(fm.cv=="loso") & (fm.horizon_doy==h)].iloc[0]
        print(f"DOY {h:<6}{loso_fm.r2_mean - loyo_fm.r2_mean:>+20.3f}"
              f"{loso_pool.r2_pooled - loyo_pool.r2_pooled:>+20.3f}"
              f"{loyo_pool.rmse_pooled - loso_pool.rmse_pooled:>+20.2f}"
              f"{loyo_pool.nrmse_pooled - loso_pool.nrmse_pooled:>+15.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
