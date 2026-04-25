"""Split-conformal prediction intervals (regression)."""
import numpy as np


def split_conformal_quantile(
    y_calib: np.ndarray, y_calib_pred: np.ndarray, alpha: float = 0.1
) -> float:
    """Return finite-sample-corrected (1 - alpha) quantile of |residual|."""
    resid = np.abs(np.asarray(y_calib) - np.asarray(y_calib_pred))
    n = len(resid)
    q_level = np.ceil((n + 1) * (1 - alpha)) / n
    q_level = min(q_level, 1.0)
    return float(np.quantile(resid, q_level))


def coverage(y_true: np.ndarray, y_lo: np.ndarray, y_hi: np.ndarray) -> float:
    y_true = np.asarray(y_true)
    return float(((y_true >= y_lo) & (y_true <= y_hi)).mean())


def mean_width(y_lo: np.ndarray, y_hi: np.ndarray) -> float:
    return float(np.mean(np.asarray(y_hi) - np.asarray(y_lo)))
