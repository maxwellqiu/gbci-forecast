import pandas as pd
import pytest

from gbci.backtest import FORECAST_COLS
from gbci.config import CANDIDATES, PROFILES
from gbci.models.global_mlp import forecast_mlp
from gbci.models.registry import get_forecaster

EP = 20


def _train(df):
    return df[df.ds <= 2012].reset_index(drop=True)


def test_mlp_shape_and_order(synthetic_long):
    fc = forecast_mlp(_train(synthetic_long), 10, epochs=EP)
    assert list(fc.columns) == FORECAST_COLS
    assert len(fc) == 4 * 10
    assert set(fc.model) == {"mlp"}
    assert pd.api.types.is_integer_dtype(fc.ds)
    assert not fc.isna().any().any()
    assert (fc.lo95 <= fc.lo80).all() and (fc.lo80 <= fc.y_hat).all()
    assert (fc.y_hat <= fc.hi80).all() and (fc.hi80 <= fc.hi95).all()


def test_mlp_deterministic(synthetic_long):
    a = forecast_mlp(_train(synthetic_long), 10, epochs=EP)
    b = forecast_mlp(_train(synthetic_long), 10, epochs=EP)
    pd.testing.assert_frame_equal(a, b)


def test_mlp_h_gt_10(synthetic_long):
    fc = forecast_mlp(_train(synthetic_long), 22, epochs=EP)
    assert (fc.groupby("unique_id").size() == 22).all()
    assert not fc.isna().any().any()


def test_mlp_registry():
    assert "mlp" in CANDIDATES
    assert callable(get_forecaster("mlp", PROFILES["who"]))
    with pytest.raises(KeyError):
        get_forecaster("mlp", PROFILES["eurostat"])
