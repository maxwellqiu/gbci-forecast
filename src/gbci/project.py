"""Projection to the end year and the three pre-registered assessments."""
import pandas as pd

from gbci.config import PROFILES, DatasetProfile
from gbci.evaluate import read_selection


def project(long_df: pd.DataFrame, forecaster, end_year: int = 2040) -> pd.DataFrame:
    """One forecaster call; each country is forecast from its own last observed year."""
    last = long_df.groupby("unique_id").ds.max()
    h = int(end_year - last.min())
    if h < 1:
        raise ValueError("end_year must exceed the earliest last observed year")
    fc = forecaster(long_df, h)
    return fc[fc.ds <= end_year].reset_index(drop=True)


def run_assessments(long_df: pd.DataFrame, selection_path,
                    profile: DatasetProfile = PROFILES["who"]) -> dict[str, pd.DataFrame]:
    from gbci.target import assess  # local import: target imports project

    best, second = read_selection(selection_path)
    return {
        "main": assess(long_df, best, profile=profile),
        "second_best": assess(long_df, second, profile=profile),
        "covid": assess(long_df[long_df.ds <= 2019], best, profile=profile),
    }
