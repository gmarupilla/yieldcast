"""Fold-level + aggregated regression metrics."""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def per_fold_scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "n": int(len(y_true)),
    }


def aggregate(scores: list[dict]) -> dict:
    df = pd.DataFrame(scores)
    out = {}
    for metric in ["r2", "rmse", "mae"]:
        out[f"{metric}_mean"] = float(df[metric].mean())
        out[f"{metric}_std"] = float(df[metric].std(ddof=1)) if len(df) > 1 else 0.0
    out["n_folds"] = len(df)
    out["n_total"] = int(df["n"].sum())
    return out
