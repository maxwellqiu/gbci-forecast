import numpy as np
import pandas as pd
import pytest

from gbci.target import baseline_2020, prob_below, target_ratio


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


def make_stub(slope=0.0, width=0.001, calls=None, nan_bounds=False):
    def f(train, h):
        if calls is not None:
            calls.append((train.groupby("unique_id").ds.max().to_dict(), h))
        rows = []
        for uid, g in train.groupby("unique_id"):
            last = g.sort_values("ds")
            ld, ly = int(last.ds.iloc[-1]), float(last.y.iloc[-1])
            for k in range(1, h + 1):
                m = ly + slope * k
                rows.append(dict(unique_id=uid, ds=ld + k, model="stub", y_hat=m,
                                 lo80=np.nan if nan_bounds else m - width,
                                 hi80=np.nan if nan_bounds else m + width,
                                 lo95=np.nan if nan_bounds else m - width,
                                 hi95=np.nan if nan_bounds else m + width))
        return pd.DataFrame(rows)
    return f


def test_baseline_uses_pre_2020_data(synthetic_long):
    calls = []
    b = baseline_2020(synthetic_long, make_stub(calls=calls))
    assert len(calls) == 1
    maxds, h = calls[0]
    assert maxds["AAA"] == 2019 and maxds["BBB"] == 2018
    assert h == 2
    assert set(b.index) == {"AAA", "BBB", "CCC", "DDD"}


def test_baseline_drops_empty_history(synthetic_long):
    late = pd.DataFrame({"unique_id": "ZZZ", "ds": [2021, 2022], "y": [1.0, 1.0]})
    with pytest.warns(UserWarning):
        b = baseline_2020(pd.concat([synthetic_long, late]), make_stub())
    assert "ZZZ" not in b.index


def test_baseline_for_country_ending_2018(synthetic_long):
    from gbci.target import assess
    out = assess(synthetic_long, "drift")
    bbb = out[out.unique_id == "BBB"]
    assert sorted(bbb.year) == [2030, 2040]


def test_assess_on_track_extremes(synthetic_long):
    from gbci.target import assess
    down = assess(synthetic_long, "stub", forecaster=make_stub(slope=-0.04))
    assert (down[down.year == 2040].p_on_track > 0.99).all()
    flat = assess(synthetic_long, "stub", forecaster=make_stub(slope=0.0))
    assert (flat.p_on_track < 0.01).all()
    assert set(down.columns) == {"unique_id", "model", "year", "baseline_rate", "target_rate",
                                 "y_hat_rate", "lo95_rate", "hi95_rate", "p_on_track"}
    r = down.iloc[0]
    assert r.target_rate == pytest.approx(r.baseline_rate * target_ratio(r.year - 2020))


def test_assess_nan_bounds_gives_nan_p(synthetic_long):
    from gbci.target import assess
    out = assess(synthetic_long, "stub", forecaster=make_stub(nan_bounds=True))
    assert out.p_on_track.isna().all()
    assert out.y_hat_rate.notna().all()
