"""Random Forest baseline (Schwalbert-style) across 3 horizons x 2 CV protocols x 4 ablations."""
import argparse
import sys

import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from yieldcast.data_io import fold_predictions_path, horizon_table_path, skill_scores_path
from yieldcast.featureset import ABLATIONS
from yieldcast.horizons import HORIZONS
from yieldcast.training import append_skill_row, run_cv


def fit_predict_rf(X_tr, y_tr, X_te, cat_idx, n_estimators: int = 500, seed: int = 0):
    m = RandomForestRegressor(
        n_estimators=n_estimators,
        max_features="sqrt",
        n_jobs=-1,
        random_state=seed,
    ).fit(X_tr, y_tr)
    return m.predict(X_te)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--n_estimators", type=int, default=500)
    p.add_argument("--horizons", nargs="+", type=int, default=list(HORIZONS.values()))
    p.add_argument("--cvs", nargs="+", default=["loyo", "loso"])
    p.add_argument("--ablations", nargs="+", default=list(ABLATIONS.keys()))
    args = p.parse_args()

    out_path = skill_scores_path()

    for doy in args.horizons:
        df = pd.read_parquet(horizon_table_path(doy))
        for cv in args.cvs:
            for ab in args.ablations:
                feats = ABLATIONS[ab]
                agg, preds = run_cv(
                    df, feats,
                    fit_predict=lambda Xtr, ytr, Xte, ci: fit_predict_rf(Xtr, ytr, Xte, ci, args.n_estimators),
                    cv=cv,
                )
                row = {
                    "model": "rf",
                    "horizon_doy": doy,
                    "cv": cv,
                    "ablation": ab,
                    **agg,
                }
                append_skill_row(out_path, row)
                preds.to_parquet(fold_predictions_path("rf", cv, doy, ab), index=False)
                print(f"[rf    | doy={doy} | cv={cv:4s} | ab={ab:11s}] "
                      f"R²={agg['r2_mean']:.3f}±{agg['r2_std']:.3f} "
                      f"RMSE={agg['rmse_mean']:.2f}±{agg['rmse_std']:.2f} "
                      f"MAE={agg['mae_mean']:.2f}±{agg['mae_std']:.2f} "
                      f"n_folds={agg['n_folds']} n={agg['n_total']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
