"""Split-conformal prediction intervals for CatBoost + Ridge.

Within each train fold: hold 20% as calibration, fit on 80%, compute |residual|
quantile at finite-sample-corrected level (1 - alpha). Apply ± q to test predictions.
Report empirical coverage + mean interval width per (model, horizon, cv).
"""
import argparse
import sys

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from yieldcast.conformal import coverage, mean_width, split_conformal_quantile
from yieldcast.cv import loso_folds, loyo_folds
from yieldcast.data_io import PROCESSED, horizon_table_path
from yieldcast.detrend import YearDetrender
from yieldcast.featureset import ABLATIONS
from yieldcast.horizons import HORIZONS

CONFORMAL_OUT = PROCESSED / "conformal.csv"
CALIB_FRAC = 0.20
ALPHA = 0.10
SEED = 0
SPLITTERS = {"loyo": loyo_folds, "loso": loso_folds}


def _fit_predict(model_name: str, X_tr, y_tr, X_te):
    if model_name == "ridge":
        sc = StandardScaler().fit(X_tr)
        m = Ridge(alpha=1.0).fit(sc.transform(X_tr), y_tr)
        return m.predict(sc.transform(X_te))
    if model_name == "catboost":
        m = CatBoostRegressor(
            iterations=2000, depth=6, learning_rate=0.05,
            loss_function="RMSE", verbose=False, random_seed=SEED,
            early_stopping_rounds=100,
        ).fit(X_tr, y_tr)
        return m.predict(X_te)
    raise ValueError(model_name)


def run_conformal_one(df: pd.DataFrame, feats, model_name: str, cv: str):
    cols = list(feats) + ["year", "yield_buac", "GEOID", "STATEFP"]
    work = df[cols].dropna(subset=list(feats) + ["year", "yield_buac"]).reset_index(drop=True)
    finite = np.isfinite(work[list(feats)].to_numpy()).all(axis=1)
    work = work[finite].reset_index(drop=True)

    rng = np.random.default_rng(SEED)
    rows = []
    for train_mask, test_mask, fold_id in SPLITTERS[cv](work):
        tr = work[train_mask].reset_index(drop=True)
        te = work[test_mask].reset_index(drop=True)
        if len(tr) < 50 or len(te) == 0:
            continue

        n_tr = len(tr)
        idx = rng.permutation(n_tr)
        n_calib = int(round(n_tr * CALIB_FRAC))
        calib_idx = idx[:n_calib]
        proper_idx = idx[n_calib:]
        proper = tr.iloc[proper_idx].reset_index(drop=True)
        calib = tr.iloc[calib_idx].reset_index(drop=True)

        dt = YearDetrender().fit(proper["year"].to_numpy(), proper["yield_buac"].to_numpy())
        y_proper_resid = dt.transform(proper["year"].to_numpy(), proper["yield_buac"].to_numpy())

        X_proper = proper[feats].to_numpy()
        X_calib = calib[feats].to_numpy()
        X_te = te[feats].to_numpy()

        y_calib_pred_resid = _fit_predict(model_name, X_proper, y_proper_resid, X_calib)
        y_calib_pred = dt.inverse_transform(calib["year"].to_numpy(), y_calib_pred_resid)
        y_calib_true = calib["yield_buac"].to_numpy()

        q = split_conformal_quantile(y_calib_true, y_calib_pred, alpha=ALPHA)

        y_te_pred_resid = _fit_predict(model_name, X_proper, y_proper_resid, X_te)
        y_te_pred = dt.inverse_transform(te["year"].to_numpy(), y_te_pred_resid)
        y_te_true = te["yield_buac"].to_numpy()

        lo = y_te_pred - q
        hi = y_te_pred + q
        rows.append({
            "model": model_name,
            "cv": cv,
            "fold": str(fold_id),
            "n_test": len(te),
            "q": float(q),
            "coverage": coverage(y_te_true, lo, hi),
            "width": mean_width(lo, hi),
        })
    return pd.DataFrame(rows)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--horizons", nargs="+", type=int, default=list(HORIZONS.values()))
    p.add_argument("--models", nargs="+", default=["ridge", "catboost"])
    args = p.parse_args()

    feats = ABLATIONS["full"]
    all_rows = []
    for doy in args.horizons:
        df = pd.read_parquet(horizon_table_path(doy))
        for model in args.models:
            for cv in ("loyo", "loso"):
                sub = run_conformal_one(df, feats, model, cv)
                sub.insert(0, "horizon_doy", doy)
                all_rows.append(sub)
                print(f"[{model:8s} | doy={doy} | cv={cv:4s}] "
                      f"mean_cov={sub['coverage'].mean():.3f} "
                      f"min_cov={sub['coverage'].min():.3f} "
                      f"mean_width={sub['width'].mean():.2f} bu/ac")

    out = pd.concat(all_rows, ignore_index=True)
    out.to_csv(CONFORMAL_OUT, index=False)
    print(f"\nwrote {CONFORMAL_OUT} rows={len(out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
