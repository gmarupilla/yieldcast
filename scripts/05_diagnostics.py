"""Per-year LOYO + per-state LOSO diagnostic table.

Reads fold_predictions_*.parquet for each (model, cv, horizon, ablation),
computes per-fold R²/RMSE/MAE, writes data/processed/diagnostics.parquet.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from yieldcast.data_io import PROCESSED


def per_fold_table(model: str, cv: str, horizon: int, ablation: str) -> pd.DataFrame:
    f = PROCESSED / f"fold_predictions_{model}_{cv}_{horizon}_{ablation}.parquet"
    if not f.exists():
        return pd.DataFrame()
    df = pd.read_parquet(f)
    rows = []
    for fold, g in df.groupby("fold"):
        rows.append({
            "model": model,
            "cv": cv,
            "horizon_doy": horizon,
            "ablation": ablation,
            "fold": fold,
            "n": len(g),
            "r2": r2_score(g.y_true, g.y_pred),
            "rmse": float(np.sqrt(mean_squared_error(g.y_true, g.y_pred))),
            "mae": mean_absolute_error(g.y_true, g.y_pred),
            "y_true_mean": g.y_true.mean(),
            "y_pred_mean": g.y_pred.mean(),
        })
    return pd.DataFrame(rows)


def main() -> int:
    rows = []
    for f in sorted(PROCESSED.glob("fold_predictions_*.parquet")):
        stem = f.stem.replace("fold_predictions_", "")
        parts = stem.split("_")
        model = parts[0]
        cv = parts[1]
        horizon = int(parts[2])
        ablation = "_".join(parts[3:])
        sub = per_fold_table(model, cv, horizon, ablation)
        if len(sub):
            rows.append(sub)

    out = pd.concat(rows, ignore_index=True)
    out["fold"] = out["fold"].astype(str)
    out_path = PROCESSED / "diagnostics.parquet"
    out.to_parquet(out_path, index=False)
    print(f"wrote {out_path} rows={len(out)}")

    print("\n=== Per-year LOYO R² (CatBoost full, all 3 horizons) ===")
    sub = out[(out.model == "catboost") & (out.cv == "loyo") & (out.ablation == "full")]
    pivot = sub.pivot(index="fold", columns="horizon_doy", values="r2").round(3)
    print(pivot)

    print("\n=== Per-state LOSO R² (CatBoost full, all 3 horizons) ===")
    sub = out[(out.model == "catboost") & (out.cv == "loso") & (out.ablation == "full")]
    pivot = sub.pivot(index="fold", columns="horizon_doy", values="r2").round(3)
    print(pivot)

    print("\n=== Headline LOYO vs LOSO mean R² (CatBoost full) ===")
    sub = out[(out.model == "catboost") & (out.ablation == "full")]
    pivot = sub.groupby(["cv", "horizon_doy"]).r2.agg(["mean", "std"]).round(3)
    print(pivot)
    return 0


if __name__ == "__main__":
    sys.exit(main())
