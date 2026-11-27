"""Name -> forecaster registry, per dataset profile."""
from functools import partial

import pandas as pd

from gbci.backtest import Forecaster
from gbci.config import ENSEMBLE_MEMBERS, PROFILES, DatasetProfile
from gbci.models import stats
from gbci.models.ensemble import add_ensemble
from gbci.models.global_lgbm import forecast_lgbm
from gbci.models.global_mlp import forecast_mlp
from gbci.models.hybrid import forecast_hybrid


def _plain(f):
    return lambda profile: f


def _lgbm(use_id):
    return lambda p: partial(forecast_lgbm, use_id=use_id, h_cal=p.conformal_h_cal,
                             min_fit=p.conformal_min_fit, lags=p.lgbm_lags)


def _mlp(p):
    return partial(forecast_mlp, h_cal=p.conformal_h_cal, min_fit=p.conformal_min_fit)


def _ensemble(profile: DatasetProfile) -> Forecaster:
    members = [get_forecaster(m, profile) for m in ENSEMBLE_MEMBERS]

    def run(train, h):
        fc = pd.concat([f(train, h) for f in members], ignore_index=True)
        out = add_ensemble(fc, ENSEMBLE_MEMBERS)
        return out[out.model == "ensemble"].reset_index(drop=True)

    return run


_FACTORIES = {
    "linear": _plain(stats.forecast_linear),
    "naive": _plain(stats.forecast_naive),
    "drift": _plain(stats.forecast_drift),
    "ets": _plain(stats.forecast_ets),
    "arima": _plain(stats.forecast_arima),
    "lgbm_id": _lgbm(True),
    "lgbm_noid": _lgbm(False),
    "mlp": _mlp,
    "hybrid": _plain(forecast_hybrid),
    "ensemble": _ensemble,
}


def get_forecaster(name: str, profile: DatasetProfile = PROFILES["who"]) -> Forecaster:
    if name in profile.exclude_models:
        raise KeyError(f"{name!r} is excluded for dataset {profile.name!r}")
    if name not in _FACTORIES:
        raise KeyError(f"unknown forecaster {name!r}; known: {sorted(_FACTORIES)}")
    return _FACTORIES[name](profile)
