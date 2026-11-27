"""Pooled split-conformal quantiles across series for a global point forecaster."""
import math
from typing import Callable

import numpy as np
import pandas as pd

from gbci.config import CONFORMAL_MIN_SERIES, LEVELS


def extend_quantiles(q_cal: np.ndarray, h: int) -> np.ndarray:
    """Step k <= len(q_cal) uses q_cal[k-1]; beyond that scale the last by sqrt(k/len)."""
    q_cal = np.asarray(q_cal, dtype=float)
    m = len(q_cal)
    out = np.empty(h)
    for k in range(1, h + 1):
        out[k - 1] = q_cal[k - 1] if k <= m else q_cal[-1] * math.sqrt(k / m)
    return out


def global_conformal(train: pd.DataFrame, h: int,
                     point_fn: Callable[[pd.DataFrame, int], pd.DataFrame],
                     levels=LEVELS, h_cal: int = 10, min_fit: int = 15) -> dict[int, np.ndarray]:
    """Per-step absolute-error quantiles from one calibration fit.

    The last k = min(h, h_cal) points of EVERY series are removed for the calibration fit
    (so no series contributes a calendar year that is held out for another); series left
    with fewer than ``min_fit`` points are dropped from that fit. Errors are scored only on
    the qualifying series (>= min_fit + h_cal points).
    """
    k = min(h, h_cal)
    sizes = train.groupby("unique_id").size()
    qual = set(sizes[sizes >= min_fit + h_cal].index)
    if len(qual) < CONFORMAL_MIN_SERIES:
        raise ValueError(
            f"global_conformal needs >= {CONFORMAL_MIN_SERIES} series with >= {min_fit + h_cal} "
            f"points; got {len(qual)}")
    train = train.sort_values(["unique_id", "ds"])
    rank_from_end = train.groupby("unique_id").cumcount(ascending=False)
    head = train[rank_from_end >= k]
    fit = head[head["unique_id"].map(head.groupby("unique_id").size()) >= min_fit]
    held = train[train["unique_id"].isin(qual) & (rank_from_end < k)]
    fc = point_fn(fit.reset_index(drop=True), k)
    m = held.merge(fc[["unique_id", "ds", "y_hat"]], on=["unique_id", "ds"], how="inner")
    if len(m) != len(held):
        raise ValueError("point_fn did not forecast every held-out point")
    m["err"] = (m["y"] - m["y_hat"]).abs()
    m["step"] = m.groupby("unique_id").cumcount() + 1
    out = {}
    for lv in levels:
        q = np.empty(k)
        for s in range(1, k + 1):
            e = np.sort(m.loc[m["step"] == s, "err"].to_numpy())
            n = len(e)
            p = min(1.0, math.ceil((n + 1) * lv / 100) / n)
            q[s - 1] = np.quantile(e, p, method="higher")
        out[lv] = extend_quantiles(q, h)
    return out
