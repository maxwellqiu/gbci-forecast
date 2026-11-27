"""Forecast accuracy metrics on the rate scale."""
import numpy as np


def mae(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def smape(y_true, y_pred, epsilon: float = 1e-8) -> float:
    """Symmetric MAPE in percent."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = (np.abs(y_true) + np.abs(y_pred) + epsilon) / 2.0
    return float(np.mean(np.abs(y_true - y_pred) / denom) * 100.0)


def mase_scale(y_train_rate: np.ndarray) -> float:
    """Mean absolute first difference of the training series (naive-1 scale).

    NaN if fewer than 2 points or the scale is 0.
    """
    y = np.asarray(y_train_rate, dtype=float)
    if y.size < 2:
        return float("nan")
    s = float(np.mean(np.abs(np.diff(y))))
    return s if s > 0 else float("nan")


def coverage(y, lo, hi) -> float:
    """Share of observations with lo <= y <= hi (inclusive).

    Points whose bounds are NaN (models without intervals) are ignored;
    if no point has valid bounds the result is NaN, not 0.
    """
    y = np.asarray(y, dtype=float)
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    valid = ~(np.isnan(lo) | np.isnan(hi) | np.isnan(y))
    if not valid.any():
        return float("nan")
    return float(np.mean((y[valid] >= lo[valid]) & (y[valid] <= hi[valid])))
