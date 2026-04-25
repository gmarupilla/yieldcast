"""Buffered LOSO sensitivity check (100 km buffer along held-out state border).

Drops train counties within 100 km of any held-out state county centroid before
fitting. Tests whether spatial autocorrelation across the state border inflates
LOSO skill. Compare to plain LOSO results from skill_scores.csv.
"""
import argparse
import sys

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from yieldcast.data_io import PROCESSED, horizon_table_path, skill_scores_path
from yieldcast.detrend import YearDetrender
from yieldcast.featureset import ABLATIONS
from yieldcast.horizons import HORIZONS
from yieldcast.metrics import aggregate, per_fold_scores
from yieldcast.training import append_skill_row

CENTROIDS = PROCESSED / "county_centroids_6state.parquet"
EARTH_R_KM = 6371.0


def haversine_km(lat1, lon1, lat2, lon2):
    p1 = np.radians(lat1); p2 = np.radians(lat2)
    dphi = p2 - p1
    dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlam / 2) ** 2
    return 2 * EARTH_R_KM * np.arcsin(np.sqrt(a))


def buffered_loso_folds(work, centroids, buffer_km=100.0):
    """Yield (train_mask_buffered, test_mask, held_out_STATEFP).

    Train counties dropped if their centroid is within buffer_km of ANY test county.
    """
    work = work.merge(centroids[["GEOID", "INTPTLAT", "INTPTLONG"]], on="GEOID", how="left")
    for s in sorted(work["STATEFP"].unique()):
        test_mask = (work["STATEFP"] == s).to_numpy()
        test_geo = work.loc[test_mask, ["INTPTLAT", "INTPTLONG"]].drop_duplicates().to_numpy()
        train_pool = work.loc[~test_mask, ["GEOID", "INTPTLAT", "INTPTLONG"]].drop_duplicates()

        keep = []
        for _, row in train_pool.iterrows():
            d = haversine_km(test_geo[:, 0], test_geo[:, 1], row["INTPTLAT"], row["INTPTLONG"])
            if d.min() > buffer_km:
                keep.append(row["GEOID"])
        train_mask = (~test_mask) & work["GEOID"].isin(keep).to_numpy()
        yield train_mask, test_mask, str(s)


def fit_predict_catboost(X_tr, y_tr, X_te):
    m = CatBoostRegressor(
        iterations=2000, depth=6, learning_rate=0.05,
        loss_function="RMSE", verbose=False, random_seed=0,
        early_stopping_rounds=100,
    ).fit(X_tr, y_tr)
    return m.predict(X_te)


def run_buffered(df, centroids, feats, buffer_km):
    cols = list(feats) + ["year", "yield_buac", "GEOID", "STATEFP"]
    work = df[cols].dropna(subset=list(feats) + ["year", "yield_buac"]).reset_index(drop=True)
    finite = np.isfinite(work[list(feats)].to_numpy()).all(axis=1)
    work = work[finite].reset_index(drop=True)

    fold_scores = []
    for train_mask, test_mask, fold_id in buffered_loso_folds(work, centroids, buffer_km):
        tr = work[train_mask].reset_index(drop=True)
        te = work[test_mask].reset_index(drop=True)
        if len(tr) == 0 or len(te) == 0:
            continue
        dt = YearDetrender().fit(tr["year"].to_numpy(), tr["yield_buac"].to_numpy())
        y_tr_resid = dt.transform(tr["year"].to_numpy(), tr["yield_buac"].to_numpy())

        pred_resid = fit_predict_catboost(tr[feats].to_numpy(), y_tr_resid, te[feats].to_numpy())
        pred = dt.inverse_transform(te["year"].to_numpy(), pred_resid)
        sc = per_fold_scores(te["yield_buac"].to_numpy(), pred)
        sc["fold"] = fold_id
        sc["n_train"] = int(train_mask.sum())
        sc["n_dropped"] = int((~test_mask).sum() - train_mask.sum())
        fold_scores.append(sc)
        print(f"  state={fold_id} n_train={sc['n_train']} dropped={sc['n_dropped']} "
              f"R²={sc['r2']:.3f} RMSE={sc['rmse']:.2f}")
    return aggregate(fold_scores), pd.DataFrame(fold_scores)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--horizons", nargs="+", type=int, default=list(HORIZONS.values()))
    p.add_argument("--buffer_km", type=float, default=100.0)
    args = p.parse_args()

    centroids = pd.read_parquet(CENTROIDS)
    centroids["GEOID"] = centroids["GEOID"].astype(str).str.zfill(5)

    feats = ABLATIONS["full"]
    out_path = skill_scores_path()
    all_rows = []

    for doy in args.horizons:
        df = pd.read_parquet(horizon_table_path(doy))
        print(f"\n=== Horizon DOY {doy} ({args.buffer_km} km buffer) ===")
        agg, fold_df = run_buffered(df, centroids, feats, args.buffer_km)
        row = {
            "model": "catboost",
            "horizon_doy": doy,
            "cv": f"loso_buf{int(args.buffer_km)}",
            "ablation": "full",
            **agg,
        }
        append_skill_row(out_path, row)
        fold_df["horizon_doy"] = doy
        all_rows.append(fold_df)
        print(f"AGG R²={agg['r2_mean']:.3f}±{agg['r2_std']:.3f} "
              f"RMSE={agg['rmse_mean']:.2f}±{agg['rmse_std']:.2f}")

    out = pd.concat(all_rows, ignore_index=True)
    out.to_parquet(PROCESSED / "buffered_loso_folds.parquet", index=False)
    print(f"\nwrote buffered_loso_folds.parquet")
    return 0


if __name__ == "__main__":
    sys.exit(main())
