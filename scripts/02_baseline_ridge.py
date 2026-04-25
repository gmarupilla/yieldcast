"""Detrended ridge baseline across 3 horizons x 2 CV protocols x 4 ablations."""
import argparse
import sys

import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from yieldcast.data_io import fold_predictions_path, horizon_table_path, skill_scores_path
from yieldcast.featureset import ABLATIONS
from yieldcast.horizons import HORIZONS
from yieldcast.training import append_skill_row, run_cv


def fit_predict_ridge(X_tr, y_tr, X_te, cat_idx, alpha: float = 1.0):
    sc = StandardScaler().fit(X_tr)
    model = Ridge(alpha=alpha).fit(sc.transform(X_tr), y_tr)
    return model.predict(sc.transform(X_te))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--alpha", type=float, default=1.0)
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
                    fit_predict=lambda Xtr, ytr, Xte, ci: fit_predict_ridge(Xtr, ytr, Xte, ci, args.alpha),
                    cv=cv,
                )
                row = {
                    "model": "ridge",
                    "horizon_doy": doy,
                    "cv": cv,
                    "ablation": ab,
                    **agg,
                }
                append_skill_row(out_path, row)
                preds.to_parquet(fold_predictions_path("ridge", cv, doy, ab), index=False)
                print(f"[ridge | doy={doy} | cv={cv:4s} | ab={ab:11s}] "
                      f"R²={agg['r2_mean']:.3f}±{agg['r2_std']:.3f} "
                      f"RMSE={agg['rmse_mean']:.2f}±{agg['rmse_std']:.2f} "
                      f"MAE={agg['mae_mean']:.2f}±{agg['mae_std']:.2f} "
                      f"n_folds={agg['n_folds']} n={agg['n_total']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
