"""SARIMA(AutoARIMA)+LSTM hybrid: ARIMA mean plus recursive LSTM forecast of its residuals.

The training ``y`` is already on the log scale (pipeline modelling scale).
"""
import numpy as np
import pandas as pd
import torch
from statsforecast import StatsForecast
from statsforecast.models import AutoARIMA

from gbci.backtest import FORECAST_COLS
from gbci.models.lstm_parts import make_residual_windows, train_residual_lstm


def _recursive_residuals(model, window: np.ndarray, h: int) -> np.ndarray:
    w = window.reshape(-1, 1).astype("float32").copy()
    out = []
    with torch.no_grad():
        for _ in range(h):
            r = float(model(torch.tensor(w[None, ...])).item())
            out.append(r)
            w = np.vstack([w[1:], np.array([[r]], dtype="float32")])
    return np.array(out)


def forecast_hybrid(train: pd.DataFrame, h: int, lookback: int = 5, hidden: int = 32,
                    epochs: int = 50, patience: int = 8, seed: int = 42) -> pd.DataFrame:
    for uid, g in train.groupby("unique_id", sort=True):
        if len(g) < lookback + 10:
            raise ValueError(
                f"series {uid!r} has {len(g)} points; need at least lookback+10 = {lookback + 10}")

    df = train[["unique_id", "ds", "y"]].sort_values(["unique_id", "ds"]).reset_index(drop=True)
    sf = StatsForecast(models=[AutoARIMA(alias="AutoARIMA")], freq=1, n_jobs=1)
    raw = sf.forecast(df=df, h=h, fitted=True).reset_index()
    fitted = sf.forecast_fitted_values().reset_index()

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    frames = []
    try:
        for uid, g in df.groupby("unique_id", sort=True):
            f = fitted[fitted["unique_id"] == uid].sort_values("ds")
            resid = (f["y"] - f["AutoARIMA"]).to_numpy(float)
            resid = resid[np.isfinite(resid)]
            if len(resid) < lookback + 2:
                raise ValueError(f"series {uid!r}: too few finite residuals ({len(resid)})")
            X, Y = make_residual_windows(resid, lookback)
            model = train_residual_lstm(X, Y, hidden=hidden, epochs=epochs,
                                        patience=patience, seed=seed)
            model.eval()
            rfc = _recursive_residuals(model, resid[-lookback:], h)
            r = raw[raw["unique_id"] == uid].sort_values("ds")
            frames.append(pd.DataFrame({
                "unique_id": str(uid), "ds": r["ds"].astype(int).to_numpy(), "model": "hybrid",
                "y_hat": r["AutoARIMA"].to_numpy(float) + rfc,
                "lo80": np.nan, "hi80": np.nan, "lo95": np.nan, "hi95": np.nan}))
    finally:
        torch.set_num_threads(prev_threads)
    return pd.concat(frames, ignore_index=True)[FORECAST_COLS]
