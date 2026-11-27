import numpy as np
import pandas as pd
import pytest

from gbci.config import PROFILES
from gbci.models import registry
from gbci.models.ensemble import add_ensemble
from gbci.models.registry import get_forecaster

BOUNDS = ["lo80", "hi80", "lo95", "hi95"]


def _fc(model, ds, y_hat, bound_off=1.0, uid="A"):
    row = {"unique_id": uid, "ds": ds, "model": model, "y_hat": y_hat}
    for b in BOUNDS:
        row[b] = y_hat + bound_off
    return row


def test_ensemble_mean():
    fc = pd.DataFrame([_fc("m1", 2020, 1.0, 1.0), _fc("m2", 2020, 3.0, 3.0)])
    out = add_ensemble(fc, members=("m1", "m2"))
    e = out[out.model == "ensemble"]
    assert len(e) == 1
    assert e.y_hat.iloc[0] == 2.0
    assert e.lo80.iloc[0] == pytest.approx(4.0)
    assert list(out.columns) == list(fc.columns)
    assert len(out) == 3


def test_ensemble_skips_incomplete_keys():
    fc = pd.DataFrame([_fc("m1", 2020, 1.0), _fc("m2", 2020, 3.0), _fc("m1", 2021, 1.0)])
    out = add_ensemble(fc, members=("m1", "m2"))
    e = out[out.model == "ensemble"]
    assert list(e.ds) == [2020]


def test_ensemble_nan_bound_propagates_and_y_carried():
    fc = pd.DataFrame([_fc("m1", 2020, 1.0), _fc("m2", 2020, 3.0)])
    fc["y"] = 5.0
    fc["origin"] = 2019
    fc.loc[0, "lo95"] = np.nan
    e = add_ensemble(fc, members=("m1", "m2")).query("model == 'ensemble'")
    assert np.isnan(e.lo95.iloc[0])
    assert e.hi95.iloc[0] == pytest.approx(3.0)
    assert e.y.iloc[0] == 5.0 and e.origin.iloc[0] == 2019


def test_registry_unknown():
    with pytest.raises(KeyError):
        get_forecaster("foo")
    with pytest.raises(KeyError):
        get_forecaster("nonexistent")


def test_registry_excluded_for_profile():
    with pytest.raises(KeyError, match="excluded"):
        get_forecaster("hybrid", PROFILES["eurostat"])


def test_registry_known_names():
    for n in ["linear", "naive", "drift", "ets", "arima", "lgbm_id", "lgbm_noid", "hybrid", "ensemble"]:
        assert callable(get_forecaster(n))


def test_ensemble_forecaster_returns_only_ensemble_rows(monkeypatch):
    def make(name, val):
        def f(train, h):
            return pd.DataFrame([_fc(name, 2020 + i, val) for i in range(h)])
        return f

    stubs = {"drift": make("drift", 1.0), "ets": make("ets", 3.0),
             "arima": make("arima", 5.0), "lgbm_id": make("lgbm_id", 7.0)}
    monkeypatch.setattr(registry, "_FACTORIES", {**registry._FACTORIES,
                        **{k: (lambda p, f=f: f) for k, f in stubs.items()}})
    out = get_forecaster("ensemble")(pd.DataFrame(), 2)
    assert set(out.model) == {"ensemble"}
    assert len(out) == 2
    assert out.y_hat.tolist() == [4.0, 4.0]
