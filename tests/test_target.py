import numpy as np
import pytest

from gbci.target import prob_below, prob_below_draws, target_ratio


def test_target_ratio():
    assert target_ratio(20) == pytest.approx(0.60269, abs=1e-5)
    assert target_ratio(10) == pytest.approx(0.77633, abs=1e-5)


def test_prob_below_half():
    assert prob_below(1.0, 0.5, 1.5, 1.0) == pytest.approx(0.5)


def test_prob_below_zero_sigma():
    assert prob_below(1.0, 1.0, 1.0, 2.0) == 1.0
    assert prob_below(1.0, 1.0, 1.0, 0.5) == 0.0


def test_prob_below_nan_bounds():
    assert np.isnan(prob_below(1.0, np.nan, np.nan, 1.0))


def test_prob_below_draws():
    d = np.array([0.0, 1, 2, 3])
    assert prob_below_draws(d, 1.5) == 0.5
    assert prob_below_draws(d, np.array([1.0, 0, 3, 3])) == 0.75  # brief said [1,1,3,3], which gives 1.0 by its own formula
    assert np.isnan(prob_below_draws(np.full(4, np.nan), 1.0))
    assert prob_below_draws(np.array([0.0, np.nan, 2]), 1.0) == 0.5
