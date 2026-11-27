import numpy as np
import pytest

from gbci.metrics import coverage, mae, mase_scale, rmse, smape


def test_mase_scale():
    assert mase_scale(np.array([10, 12, 11, 13])) == pytest.approx(5 / 3)


def test_mase_constant_train_is_nan():
    assert np.isnan(mase_scale(np.array([5, 5, 5])))


def test_mase_scale_too_short_is_nan():
    assert np.isnan(mase_scale(np.array([5])))


def test_coverage():
    assert coverage([1, 2, 3], [0, 1, 2], [0, 3, 4]) == pytest.approx(2 / 3)


def test_coverage_nan_bounds():
    assert np.isnan(coverage([1, 2], [np.nan, np.nan], [np.nan, np.nan]))


def test_smape_known():
    assert smape([100], [110]) == pytest.approx(200 * 10 / 210)


def test_mae_rmse():
    assert mae([1, 2], [2, 4]) == pytest.approx(1.5)
    assert rmse([0, 0], [3, 4]) == pytest.approx(np.sqrt(12.5))
