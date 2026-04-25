"""M3: Detrender sensitivity check on LOYO 2014 + 2023 outliers.

Runs CatBoost LOYO at all 3 horizons with three detrenders:
  - linear  (current default)
  - quadratic (PolyYearDetrender deg=2)
  - cubic    (PolyYearDetrender deg=3)

Reports per-fold R² for each, focusing on whether 2014 and 2023 failures
shrink under a more flexible trend model.
"""
import sys
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import r2_score, mean_squared_error

from yieldcast.cv import loyo_folds
from yieldcast.data_io import PROCESSED, horizon_table_path
from yieldcast.detrend import PolyYearDetrender, YearDetrender
from yieldcast.featureset import ABLATIONS
from yieldcast.horizons import HORIZONS

DETRENDERS = {
    "linear": lambda: YearDetrender(),
    "quad":   lambda: PolyYearDetrender(degree=2),
    "cubic":  lambda: PolyYearDetrender(degree=3),
}


def fit_predict_catboost(X_tr, y_tr, X_te):
    m = CatBoostRegressor(
        iterations=2000, depth=6, learning_rate=0.05,
        loss_function="RMSE", verbose=False, random_seed=0,
        early_stopping_rounds=100,
    ).fit(X_tr, y_tr)
    return m.predict(X_te)


def run(df, feats, detrender_factory):
    cols = list(feats) + ["year", "yield_buac", "GEOID", "STATEFP"]
    work = df[cols].dropna(subset=list(feats) + ["year", "yield_buac"]).reset_index(drop=True)
    finite = np.isfinite(work[list(feats)].to_numpy()).all(axis=1)
    work = work[finite].reset_index(drop=True)

    rows = []
    for train_mask, test_mask, k in loyo_folds(work):
        tr = work[train_mask].reset_index(drop=True)
        te = work[test_mask].reset_index(drop=True)
        if len(tr) == 0 or len(te) == 0:
            continue
        dt = detrender_factory()
        dt.fit(tr["year"].to_numpy(), tr["yield_buac"].to_numpy())
        y_tr_resid = dt.transform(tr["year"].to_numpy(), tr["yield_buac"].to_numpy())
        pred_resid = fit_predict_catboost(tr[feats].to_numpy(), y_tr_resid, te[feats].to_numpy())
        pred = dt.inverse_transform(te["year"].to_numpy(), pred_resid)
        true = te["yield_buac"].to_numpy()
        rows.append({
            "year": int(k),
            "n": len(te),
            "r2": float(r2_score(true, pred)),
            "rmse": float(np.sqrt(mean_squared_error(true, pred))),
        })
    return pd.DataFrame(rows)


def main() -> int:
    feats = ABLATIONS["full"]
    all_results = []

    for doy in HORIZONS.values():
        df = pd.read_parquet(horizon_table_path(doy))
        for tag, factory in DETRENDERS.items():
            print(f"\n=== DOY {doy} | detrender={tag} ===")
            res = run(df, feats, factory)
            res["detrender"] = tag
            res["horizon_doy"] = doy
            all_results.append(res)
            print(res[["year", "r2", "rmse"]].to_string(index=False))
            print(f"mean R² = {res['r2'].mean():.3f} ± {res['r2'].std():.3f}")

    out = pd.concat(all_results, ignore_index=True)
    out.to_parquet(PROCESSED / "detrender_sensitivity.parquet", index=False)
    print(f"\nwrote detrender_sensitivity.parquet")

    # summary table: 2014 + 2023 R² per detrender
    print("\n=== HEADLINE: LOYO R² for 2014 and 2023 by detrender (Aug 15) ===")
    sub = out[(out.horizon_doy == 227) & (out.year.isin([2014, 2023]))]
    pv = sub.pivot(index="year", columns="detrender", values="r2").round(3)
    print(pv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
