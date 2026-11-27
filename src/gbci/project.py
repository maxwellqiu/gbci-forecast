"""Projection to the end year and the three pre-registered assessments."""
import math
import warnings

import numpy as np
import pandas as pd

from gbci.config import (
    ANNUAL_REDUCTION, BASELINE_YEAR, CHECKPOINTS, PROFILES, DatasetProfile,
)
from gbci.evaluate import read_selection
from gbci.models.registry import get_forecaster
from gbci.target import prob_below


def project(long_df: pd.DataFrame, forecaster, end_year: int = 2040) -> pd.DataFrame:
    """One forecaster call; each country is forecast from its own last observed year."""
    last = long_df.groupby("unique_id").ds.max()
    h = int(end_year - last.min())
    if h < 1:
        raise ValueError("end_year must exceed the earliest last observed year")
    fc = forecaster(long_df, h)
    return fc[fc.ds <= end_year].reset_index(drop=True)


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
    if end_year < max(checkpoints):
        raise ValueError("end_year must be >= the last checkpoint")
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
    out = pd.DataFrame(rows, columns=COLS).sort_values(["unique_id", "year"]).reset_index(drop=True)
    have = set(zip(out.unique_id, out.year))
    missing = sorted((u, y) for u in base.index for y in checkpoints if (u, y) not in have)
    if missing:
        warnings.warn(f"no forecast row for (country, year): {missing}")
    return out


def run_assessments(long_df: pd.DataFrame, selection_path,
                    profile: DatasetProfile = PROFILES["who"]) -> dict[str, pd.DataFrame]:
    best, second = read_selection(selection_path)
    return {
        "main": assess(long_df, best, profile=profile),
        "second_best": assess(long_df, second, profile=profile),
        "covid": assess(long_df[long_df.ds <= BASELINE_YEAR - 1], best, profile=profile),
    }
