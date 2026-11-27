"""GBCI target (-2.5%/year from a 2020 baseline): baseline, thresholds and on-track probability."""
import math
import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm

from gbci.config import ANNUAL_REDUCTION, BASELINE_YEAR, CHECKPOINTS, PROFILES, DatasetProfile
from gbci.models.registry import get_forecaster
from gbci.project import project

_Z95 = 1.959964


def target_ratio(years: int, annual: float = ANNUAL_REDUCTION) -> float:
    return (1.0 - annual) ** years


def prob_below(mean_log, lo95_log, hi95_log, threshold_log) -> float:
    """P(rate < threshold), treating the forecast as Gaussian on the log scale (approximation)."""
    if any(pd.isna(v) for v in (mean_log, lo95_log, hi95_log)):
        return float("nan")
    sigma = (hi95_log - lo95_log) / (2 * _Z95)
    if sigma <= 0:
        return 1.0 if mean_log < threshold_log else 0.0
    return float(norm.cdf((threshold_log - mean_log) / sigma))


def baseline_2020(long_df: pd.DataFrame, forecaster) -> pd.Series:
    """Model prediction for 2020 from pre-2020 data (log scale), one forecaster call."""
    train = long_df[long_df.ds <= BASELINE_YEAR - 1]
    all_ids = set(long_df.unique_id)
    kept = set(train.unique_id)
    if all_ids - kept:
        warnings.warn(f"dropping countries with no pre-2020 data: {sorted(all_ids - kept)}")
    if train.empty:
        return pd.Series(dtype=float, name="baseline_log")
    h = int(BASELINE_YEAR - train.groupby("unique_id").ds.max().min())
    fc = forecaster(train, h)
    row = fc[fc.ds == BASELINE_YEAR].set_index("unique_id").y_hat
    row.name = "baseline_log"
    return row


COLS = ["unique_id", "model", "year", "baseline_rate", "target_rate", "y_hat_rate",
        "lo95_rate", "hi95_rate", "p_on_track"]


def assess(long_df: pd.DataFrame, model_name: str, end_year: int = 2040,
           checkpoints=CHECKPOINTS, forecaster=None,
           profile: DatasetProfile = PROFILES["who"]) -> pd.DataFrame:
    fcst = forecaster if forecaster is not None else get_forecaster(model_name, profile)
    base = baseline_2020(long_df, fcst)
    proj = project(long_df, fcst, end_year)
    proj = proj[proj.unique_id.isin(base.index)]
    step = math.log(1 - ANNUAL_REDUCTION)
    rows = []
    for r in proj[proj.ds.isin(list(checkpoints))].itertuples():
        b = float(base[r.unique_id])
        thr = b + (r.ds - BASELINE_YEAR) * step
        rows.append(dict(
            unique_id=r.unique_id, model=model_name, year=int(r.ds),
            baseline_rate=math.exp(b), target_rate=math.exp(thr),
            y_hat_rate=math.exp(r.y_hat), lo95_rate=np.exp(r.lo95), hi95_rate=np.exp(r.hi95),
            p_on_track=prob_below(r.y_hat, r.lo95, r.hi95, thr)))
    return pd.DataFrame(rows, columns=COLS).sort_values(["unique_id", "year"]).reset_index(drop=True)
