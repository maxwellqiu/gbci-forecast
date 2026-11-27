"""One LightGBM trained across all countries, with pooled split-conformal intervals."""
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from mlforecast import MLForecast
from mlforecast.target_transforms import Differences

from gbci.backtest import FORECAST_COLS
from gbci.config import LEVELS, SEED
from gbci.models.conformal import global_conformal


def _lgbm_point(train: pd.DataFrame, h: int, use_id: bool,
                lags=(1, 2, 3, 4, 5)) -> pd.DataFrame:
    """Point forecast only: columns unique_id, ds, y_hat."""
    df = train[["unique_id", "ds", "y"]].copy()
    df["unique_id"] = df["unique_id"].astype(str)
    df["ds"] = df["ds"].astype(int)
    if use_id:
        df["cid"] = df["unique_id"].astype("category")
    model = LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=15,
                          min_child_samples=10, random_state=SEED, verbose=-1,
                          n_jobs=1, deterministic=True, force_row_wise=True)
    mlf = MLForecast(models={"lgbm": model}, freq=1, lags=list(lags),
                     target_transforms=[Differences([1])])
    mlf.fit(df, static_features=["cid"] if use_id else [])
    raw = mlf.predict(h)
    return pd.DataFrame({"unique_id": raw["unique_id"].astype(str), "ds": raw["ds"].astype(int),
                         "y_hat": raw["lgbm"].astype(float)})


def forecast_lgbm(train: pd.DataFrame, h: int, use_id: bool, levels=LEVELS,
                  h_cal: int = 10, min_fit: int = 15, lags=(1, 2, 3, 4, 5)) -> pd.DataFrame:
    qs = global_conformal(train, h, lambda t, k: _lgbm_point(t, k, use_id, lags),
                          levels=levels, h_cal=h_cal, min_fit=min_fit)
    f = _lgbm_point(train, h, use_id, lags)
    f["model"] = "lgbm_id" if use_id else "lgbm_noid"
    f = f.sort_values(["unique_id", "ds"]).reset_index(drop=True)
    step = f.groupby("unique_id").cumcount().to_numpy()
    for lv in levels:
        q = qs[lv][step]
        f[f"lo{lv}"] = f["y_hat"] - q
        f[f"hi{lv}"] = f["y_hat"] + q
    return f[FORECAST_COLS]


def forecast_lgbm_id(train: pd.DataFrame, h: int, levels=LEVELS) -> pd.DataFrame:
    return forecast_lgbm(train, h, True, levels)


def forecast_lgbm_noid(train: pd.DataFrame, h: int, levels=LEVELS) -> pd.DataFrame:
    return forecast_lgbm(train, h, False, levels)
