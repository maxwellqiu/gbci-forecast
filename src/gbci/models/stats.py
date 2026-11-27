"""Classical statistical baselines (statsforecast) and a linear-trend model."""
import numpy as np
import pandas as pd
from scipy import stats as sps
from statsforecast import StatsForecast
from statsforecast.models import AutoARIMA, AutoETS, Naive, RandomWalkWithDrift

from gbci.backtest import FORECAST_COLS
from gbci.config import LEVELS

_ALIASES = {
    "naive": (Naive, "Naive"),
    "drift": (RandomWalkWithDrift, "RWD"),
    "ets": (AutoETS, "AutoETS"),
    "arima": (AutoARIMA, "AutoARIMA"),
}


def _run(train: pd.DataFrame, h: int, names: list[str], levels) -> pd.DataFrame:
    models = [_ALIASES[n][0](alias=_ALIASES[n][1]) for n in names]
    sf = StatsForecast(models=models, freq=1, n_jobs=1)
    raw = sf.forecast(df=train[["unique_id", "ds", "y"]], h=h, level=list(levels)).reset_index()
    frames = []
    for n in names:
        a = _ALIASES[n][1]
        f = pd.DataFrame({"unique_id": raw["unique_id"].astype(str),
                          "ds": raw["ds"].astype(int), "model": n, "y_hat": raw[a].astype(float)})
        for lv in levels:
            f[f"lo{lv}"] = raw[f"{a}-lo-{lv}"].astype(float)
            f[f"hi{lv}"] = raw[f"{a}-hi-{lv}"].astype(float)
        frames.append(f)
    return pd.concat(frames, ignore_index=True)[FORECAST_COLS]


def forecast_stats(train: pd.DataFrame, h: int, levels=LEVELS) -> pd.DataFrame:
    return _run(train, h, list(_ALIASES), levels)


def forecast_naive(train: pd.DataFrame, h: int, levels=LEVELS) -> pd.DataFrame:
    return _run(train, h, ["naive"], levels)


def forecast_drift(train: pd.DataFrame, h: int, levels=LEVELS) -> pd.DataFrame:
    return _run(train, h, ["drift"], levels)


def forecast_ets(train: pd.DataFrame, h: int, levels=LEVELS) -> pd.DataFrame:
    return _run(train, h, ["ets"], levels)


def forecast_arima(train: pd.DataFrame, h: int, levels=LEVELS) -> pd.DataFrame:
    return _run(train, h, ["arima"], levels)


def forecast_linear(train: pd.DataFrame, h: int, levels=LEVELS) -> pd.DataFrame:
    """Per-series OLS of y on ds with Student-t (n-2 df) prediction intervals."""
    frames = []
    for uid, g in train.groupby("unique_id", sort=True):
        x = g["ds"].to_numpy(float)
        y = g["y"].to_numpy(float)
        n = len(x)
        xbar = x.mean()
        sxx = ((x - xbar) ** 2).sum()
        slope = ((x - xbar) * (y - y.mean())).sum() / sxx
        icpt = y.mean() - slope * xbar
        resid = y - (icpt + slope * x)
        s = np.sqrt((resid ** 2).sum() / (n - 2))
        ds = np.arange(int(g["ds"].max()) + 1, int(g["ds"].max()) + h + 1)
        yhat = icpt + slope * ds
        se = s * np.sqrt(1 + 1 / n + (ds - xbar) ** 2 / sxx)
        f = pd.DataFrame({"unique_id": str(uid), "ds": ds.astype(int), "model": "linear", "y_hat": yhat})
        for lv in levels:
            q = sps.t.ppf(1 - (1 - lv / 100) / 2, n - 2)
            f[f"lo{lv}"] = yhat - q * se
            f[f"hi{lv}"] = yhat + q * se
        frames.append(f)
    return pd.concat(frames, ignore_index=True)[FORECAST_COLS]
