"""M4: Adjacency-based buffered LOSO.

For each held-out state, drops every TRAIN county whose polygon shares an edge
with at least one county in the held-out state (1-hop adjacency from the
US Census 2020 county adjacency file). Stricter than the 100 km centroid buffer:
only counties that physically touch the border are dropped, but this captures
the strongest possible "border-strip leakage" channel exactly.
"""
import sys
from pathlib import Path
import re

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from yieldcast.data_io import PROCESSED, horizon_table_path, skill_scores_path
from yieldcast.detrend import YearDetrender
from yieldcast.featureset import ABLATIONS
from yieldcast.horizons import HORIZONS
from yieldcast.metrics import aggregate, per_fold_scores
from yieldcast.training import append_skill_row

ADJ_FILE = PROCESSED / "county_adjacency.txt"


def load_adjacency() -> dict:
    """Return GEOID(str, 5-digit) -> set of neighbor GEOIDs (excluding self)."""
    adj = {}
    current = None
    fips_re = re.compile(r'"[^"]+"\s+(\d{5})')
    with open(ADJ_FILE, "r", encoding="latin-1") as f:
        for line in f:
            matches = fips_re.findall(line)
            if not matches:
                continue
            if not line.startswith("\t"):
                # New county block: format is "County, ST"\tFIPS\t"Neighbor, ST"\tNFIPS
                current = matches[0]
                adj.setdefault(current, set())
                if len(matches) >= 2 and matches[1] != current:
                    adj[current].add(matches[1])
            else:
                # Continuation line: "Neighbor, ST"\tNFIPS
                if current is not None:
                    nb = matches[-1]
                    if nb != current:
                        adj[current].add(nb)
    return adj


def fit_predict_catboost(X_tr, y_tr, X_te):
    m = CatBoostRegressor(
        iterations=2000, depth=6, learning_rate=0.05,
        loss_function="RMSE", verbose=False, random_seed=0,
        early_stopping_rounds=100,
    ).fit(X_tr, y_tr)
    return m.predict(X_te)


def adjacency_buffered_loso(work, adj):
    """Yield (train_mask_buffered, test_mask, held_out_STATEFP)."""
    geoids = work["GEOID"].to_numpy()
    statefps = work["STATEFP"].to_numpy()
    for s in sorted(work["STATEFP"].unique()):
        test_mask = statefps == s
        test_geoids = set(geoids[test_mask].tolist())
        # train county dropped iff any of its neighbors is in held-out state
        keep = np.array([
            not (adj.get(g, set()) & test_geoids) for g in geoids
        ])
        train_mask = (~test_mask) & keep
        yield train_mask, test_mask, str(s)


def run(df, feats, adj):
    cols = list(feats) + ["year", "yield_buac", "GEOID", "STATEFP"]
    work = df[cols].dropna(subset=list(feats) + ["year", "yield_buac"]).reset_index(drop=True)
    finite = np.isfinite(work[list(feats)].to_numpy()).all(axis=1)
    work = work[finite].reset_index(drop=True)

    rows = []
    for train_mask, test_mask, fold_id in adjacency_buffered_loso(work, adj):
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
        rows.append(sc)
        print(f"  state={fold_id} n_train={sc['n_train']} dropped={sc['n_dropped']} "
              f"R²={sc['r2']:.3f}")
    return aggregate(rows), pd.DataFrame(rows)


def main() -> int:
    adj = load_adjacency()
    print(f"loaded adjacency: {len(adj):,} counties, "
          f"avg {np.mean([len(v) for v in adj.values()]):.1f} neighbors")

    feats = ABLATIONS["full"]
    out_path = skill_scores_path()
    all_rows = []

    for doy in HORIZONS.values():
        print(f"\n=== Adjacency-buffered LOSO @ DOY {doy} ===")
        df = pd.read_parquet(horizon_table_path(doy))
        agg, fold_df = run(df, feats, adj)
        row = {
            "model": "catboost",
            "horizon_doy": doy,
            "cv": "loso_adj",
            "ablation": "full",
            **agg,
        }
        append_skill_row(out_path, row)
        fold_df["horizon_doy"] = doy
        all_rows.append(fold_df)
        print(f"AGG R²={agg['r2_mean']:.3f}±{agg['r2_std']:.3f}")

    out = pd.concat(all_rows, ignore_index=True)
    out.to_parquet(PROCESSED / "adjacency_buffered_loso.parquet", index=False)
    print("\nwrote adjacency_buffered_loso.parquet")
    return 0


if __name__ == "__main__":
    sys.exit(main())
