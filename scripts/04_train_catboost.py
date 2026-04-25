"""CatBoost headline model. Native categorical handling for STATEFP + native NaN handling."""
import argparse
import sys

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from yieldcast.data_io import fold_predictions_path, horizon_table_path, skill_scores_path
from yieldcast.featureset import ABLATIONS, CATEGORICAL_FEATS
from yieldcast.horizons import HORIZONS
from yieldcast.training import append_skill_row, run_cv


def fit_predict_catboost(X_tr, y_tr, X_te, cat_idx, **params):
    p = dict(
        iterations=2000,
        depth=6,
        learning_rate=0.05,
        loss_function="RMSE",
        verbose=False,
        random_seed=0,
        early_stopping_rounds=100,
    )
    p.update(params)
    if cat_idx:
        p["cat_features"] = cat_idx
    m = CatBoostRegressor(**p).fit(X_tr, y_tr)
    return m.predict(X_te)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--horizons", nargs="+", type=int, default=list(HORIZONS.values()))
    p.add_argument("--cvs", nargs="+", default=["loyo", "loso"])
    p.add_argument("--ablations", nargs="+", default=list(ABLATIONS.keys()))
    p.add_argument("--with_state", action="store_true",
                   help="include STATEFP as categorical feature (CatBoost-only)")
    args = p.parse_args()

    out_path = skill_scores_path()

    for doy in args.horizons:
        df = pd.read_parquet(horizon_table_path(doy))
        for cv in args.cvs:
            for ab in args.ablations:
                feats = list(ABLATIONS[ab])
                cat_features = []
                if args.with_state:
                    feats = feats + ["STATEFP"]
                    cat_features = ["STATEFP"]
                agg, preds = run_cv(
                    df, feats,
                    fit_predict=fit_predict_catboost,
                    cv=cv,
                    cat_features=cat_features,
                )
                tag = ab if not args.with_state else f"{ab}+state"
                row = {
                    "model": "catboost",
                    "horizon_doy": doy,
                    "cv": cv,
                    "ablation": tag,
                    **agg,
                }
                append_skill_row(out_path, row)
                preds.to_parquet(fold_predictions_path("catboost", cv, doy, tag), index=False)
                print(f"[cb    | doy={doy} | cv={cv:4s} | ab={tag:15s}] "
                      f"R²={agg['r2_mean']:.3f}±{agg['r2_std']:.3f} "
                      f"RMSE={agg['rmse_mean']:.2f}±{agg['rmse_std']:.2f} "
                      f"MAE={agg['mae_mean']:.2f}±{agg['mae_std']:.2f} "
                      f"n_folds={agg['n_folds']} n={agg['n_total']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
