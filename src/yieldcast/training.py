"""Generic CV runner with within-fold detrending."""
from typing import Callable, Sequence
import numpy as np
import pandas as pd

from .cv import loso_folds, loyo_folds
from .detrend import YearDetrender
from .metrics import aggregate, per_fold_scores

_SPLITTERS = {"loyo": loyo_folds, "loso": loso_folds}


def run_cv(
    df: pd.DataFrame,
    feats: Sequence[str],
    fit_predict: Callable,
    cv: str = "loyo",
    cat_features: Sequence[str] = (),
) -> tuple[dict, pd.DataFrame]:
    """Run CV with within-fold linear-year detrending.

    fit_predict signature: (X_train, y_train_resid, X_test, cat_idx) -> y_test_pred_resid

    Drops rows where required feats / target / year are NaN. Returns
    aggregated scores dict + per-fold predictions DataFrame.
    """
    cols = list(feats) + list(cat_features) + ["year", "yield_buac", "GEOID", "STATEFP"]
    work = df[cols].dropna(subset=list(feats) + ["year", "yield_buac"]).reset_index(drop=True)
    finite = np.isfinite(work[list(feats)].to_numpy()).all(axis=1) & np.isfinite(work["yield_buac"].to_numpy())
    work = work[finite].reset_index(drop=True)

    if cv not in _SPLITTERS:
        raise ValueError(f"unknown cv {cv!r}; choose loyo or loso")
    splitter = _SPLITTERS[cv]

    cat_idx = [list(feats).index(c) for c in cat_features if c in feats]

    fold_scores = []
    pred_rows = []

    for train_mask, test_mask, fold_id in splitter(work):
        tr, te = work[train_mask], work[test_mask]
        if len(tr) == 0 or len(te) == 0:
            continue

        dt = YearDetrender().fit(tr["year"].to_numpy(), tr["yield_buac"].to_numpy())
        y_tr_resid = dt.transform(tr["year"].to_numpy(), tr["yield_buac"].to_numpy())

        X_tr = tr[list(feats)].to_numpy()
        X_te = te[list(feats)].to_numpy()

        y_te_pred_resid = fit_predict(X_tr, y_tr_resid, X_te, cat_idx)
        y_te_pred = dt.inverse_transform(te["year"].to_numpy(), y_te_pred_resid)
        y_te_true = te["yield_buac"].to_numpy()

        fold_scores.append({"fold": fold_id, **per_fold_scores(y_te_true, y_te_pred)})
        for i in range(len(te)):
            pred_rows.append({
                "fold": fold_id,
                "GEOID": te["GEOID"].iloc[i],
                "STATEFP": te["STATEFP"].iloc[i],
                "year": int(te["year"].iloc[i]),
                "y_true": float(y_te_true[i]),
                "y_pred": float(y_te_pred[i]),
            })

    agg = aggregate(fold_scores)
    return agg, pd.DataFrame(pred_rows)


def append_skill_row(path, row: dict) -> None:
    import os
    df = pd.DataFrame([row])
    if os.path.exists(path):
        df.to_csv(path, mode="a", header=False, index=False)
    else:
        df.to_csv(path, mode="w", header=True, index=False)
