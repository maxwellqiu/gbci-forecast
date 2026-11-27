import numpy as np
import pandas as pd
import pytest

from gbci.backtest import FORECAST_COLS
from gbci.models.conformal import extend_quantiles, global_conformal
from gbci.models.global_lgbm import forecast_lgbm_id, forecast_lgbm_noid, _lgbm_point


def _train(df):
    return df[df.ds <= 2012].reset_index(drop=True)


def test_extend_quantiles():
    out = extend_quantiles(np.array([1.0, 2.0]), 8)
    exp = [1, 2] + [2 * np.sqrt(k / 2) for k in range(3, 9)]
    np.testing.assert_allclose(out, exp)


@pytest.mark.parametrize("fn,name", [(forecast_lgbm_id, "lgbm_id"), (forecast_lgbm_noid, "lgbm_noid")])
def test_lgbm_shape_and_order(synthetic_long, fn, name):
    fc = fn(_train(synthetic_long), 10)
    assert list(fc.columns) == FORECAST_COLS
    assert len(fc) == 4 * 10
    assert set(fc.model) == {name}
    assert pd.api.types.is_integer_dtype(fc.ds)
    assert not fc.isna().any().any()
    assert (fc.lo95 <= fc.lo80).all() and (fc.lo80 <= fc.y_hat).all()
    assert (fc.y_hat <= fc.hi80).all() and (fc.hi80 <= fc.hi95).all()


def test_lgbm_deterministic(synthetic_long):
    a = forecast_lgbm_id(_train(synthetic_long), 10)
    b = forecast_lgbm_id(_train(synthetic_long), 10)
    pd.testing.assert_frame_equal(a, b)


def test_conformal_too_few_series(synthetic_long):
    df = _train(synthetic_long)
    df = df[df.unique_id.isin(["AAA", "BBB", "CCC"])]  # CCC has only 23 points: 2 qualify
    with pytest.raises(ValueError):
        global_conformal(df, 10, lambda t, h: _lgbm_point(t, h, False))


def test_profile_lgbm_lags():
    from gbci.config import PROFILES
    assert PROFILES["who"].lgbm_lags == (1, 2, 3, 4, 5)
    assert PROFILES["gbd"].lgbm_lags == (1, 2, 3, 4, 5)
    assert PROFILES["eurostat"].lgbm_lags == (1, 2)


def test_lgbm_eurostat_profile_short_series():
    from gbci.config import PROFILES
    from gbci.models.registry import get_forecaster
    rng = np.random.default_rng(0)
    parts = [pd.DataFrame({"unique_id": u, "ds": np.arange(2011, 2019),
                           "y": 3 - 0.01 * np.arange(8) + rng.normal(0, 0.02, 8)})
             for u in ("AAA", "BBB", "CCC", "DDD")]
    train = pd.concat(parts, ignore_index=True)
    out = get_forecaster("lgbm_id", PROFILES["eurostat"])(train, 3)
    assert len(out) == 12 and set(out.ds) == {2019, 2020, 2021}
    assert out[["y_hat", "lo95", "hi95"]].notna().all().all()
