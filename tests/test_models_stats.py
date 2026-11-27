import numpy as np
import pandas as pd

from gbci.backtest import FORECAST_COLS
from gbci.models.stats import forecast_linear, forecast_stats


def _train(df):
    return df[df.ds <= 2012].reset_index(drop=True)


def _ordered(fc):
    assert (fc.lo95 <= fc.lo80).all() and (fc.lo80 <= fc.y_hat).all()
    assert (fc.y_hat <= fc.hi80).all() and (fc.hi80 <= fc.hi95).all()


def test_stats_shape(synthetic_long):
    fc = forecast_stats(_train(synthetic_long), 10)
    assert list(fc.columns) == FORECAST_COLS
    assert len(fc) == 4 * 4 * 10
    assert set(fc.model) == {"naive", "drift", "ets", "arima"}
    assert pd.api.types.is_integer_dtype(fc.ds)
    assert not fc.duplicated(["unique_id", "ds", "model"]).any()


def test_intervals_ordered(synthetic_long):
    fc = forecast_stats(_train(synthetic_long), 10)
    _ordered(fc)
    _ordered(forecast_linear(_train(synthetic_long), 10))


def test_linear_exact_on_line():
    ds = np.arange(1960, 2013)
    y = 5 - 0.015 * (ds - 1960)
    train = pd.DataFrame({"unique_id": "AAA", "ds": ds, "y": y})
    fc = forecast_linear(train, 10)
    assert list(fc.columns) == FORECAST_COLS
    assert (fc.model == "linear").all()
    assert list(fc.ds) == list(range(2013, 2023))
    np.testing.assert_allclose(fc.y_hat, 5 - 0.015 * (fc.ds - 1960), atol=1e-9)
    _ordered(fc)


def test_drift_tracks_trend(synthetic_long):
    fc = forecast_stats(_train(synthetic_long), 10)
    row = fc[(fc.unique_id == "AAA") & (fc.model == "drift") & (fc.ds == 2013)]
    assert abs(row.y_hat.iloc[0] - (5 - 0.015 * (2013 - 1960))) < 0.05


def test_single_wrappers_one_model_each(synthetic_long):
    from gbci.models.stats import forecast_arima, forecast_drift, forecast_ets, forecast_naive
    for fn, name in [(forecast_naive, "naive"), (forecast_drift, "drift"),
                     (forecast_ets, "ets"), (forecast_arima, "arima")]:
        fc = fn(_train(synthetic_long), 10)
        assert set(fc.model) == {name} and len(fc) == 40
