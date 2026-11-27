import numpy as np
import pandas as pd
import pytest

from gbci.backtest import FORECAST_COLS
from gbci.models.hybrid import forecast_hybrid
from gbci.models.stats import forecast_arima

EPOCHS = 15


def _train(df):
    return df[df.ds <= 2012].reset_index(drop=True)


def test_hybrid_shape(synthetic_long):
    fc = forecast_hybrid(_train(synthetic_long), 10, epochs=EPOCHS)
    assert list(fc.columns) == FORECAST_COLS
    assert len(fc) == 4 * 10
    assert set(fc.model) == {"hybrid"}
    assert pd.api.types.is_integer_dtype(fc.ds)
    assert not fc.duplicated(["unique_id", "ds", "model"]).any()
    assert fc[["lo80", "hi80", "lo95", "hi95"]].isna().all().all()
    assert fc.y_hat.notna().all()


def test_hybrid_deterministic(synthetic_long):
    a = forecast_hybrid(_train(synthetic_long), 10, epochs=EPOCHS)
    b = forecast_hybrid(_train(synthetic_long), 10, epochs=EPOCHS)
    pd.testing.assert_frame_equal(a, b)


def test_hybrid_close_to_arima_on_clean_trend(synthetic_long):
    tr = _train(synthetic_long)
    hy = forecast_hybrid(tr, 10, epochs=EPOCHS)
    ar = forecast_arima(tr, 10)
    m = hy.merge(ar, on=["unique_id", "ds"], suffixes=("_h", "_a"))
    assert len(m) == 40
    assert (m.y_hat_h - m.y_hat_a).abs().mean() < 0.05


def test_hybrid_too_short_raises(synthetic_long):
    short = synthetic_long[(synthetic_long.unique_id == "AAA") & (synthetic_long.ds < 1970)]
    with pytest.raises(ValueError, match="AAA"):
        forecast_hybrid(short, 5, lookback=5)
