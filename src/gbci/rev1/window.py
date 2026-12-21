"""Plan §3 (reviewer 1, comment 1): comparators fitted on each country's last W years.

ETS, ARIMA and drift are refitted on the last W years at every origin. Ensemble-W is the
equal-weight mean of drift-W, ETS-W, ARIMA-W and lgbm_id on the full history (archived
backtest rows), because lgbm_id's conformal intervals need >= 25 years (plan amendment).
"""
import pandas as pd

from gbci.models.ensemble import add_ensemble


def truncate(train: pd.DataFrame, w: int | None) -> pd.DataFrame:
    """Each country's last ``w`` calendar years (all rows when ``w`` is None)."""
    if w is None:
        return train
    last = train.groupby("unique_id").ds.transform("max")
    return train[train.ds > last - w].reset_index(drop=True)


def windowed(fc, w: int | None, name: str):
    """Forecaster that sees only the last ``w`` years; rows labelled ``<name>_w<w>``."""
    label = name if w is None else f"{name}_w{w}"

    def run(train, h):
        out = fc(truncate(train, w), h)
        return out.assign(model=label)

    return run


def ensemble_w(bt: pd.DataFrame, w: int) -> pd.DataFrame:
    """Append ``ensemble_w<w>`` rows to a backtest frame holding the four members."""
    members = [f"drift_w{w}", f"ets_w{w}", f"arima_w{w}", "lgbm_id"]
    e = add_ensemble(bt[bt.model.isin(members)], members)
    e = e[e.model == "ensemble"].assign(model=f"ensemble_w{w}")
    return pd.concat([bt, e], ignore_index=True)
