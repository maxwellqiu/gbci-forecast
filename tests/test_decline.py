import numpy as np
import pandas as pd
import pytest

from gbci.decline import required_decline


def _long(uid, years, rates):
    return pd.DataFrame({"unique_id": uid, "ds": years, "y": np.log(rates)})


def _assess(uid, t2030, t2040):
    return pd.DataFrame({
        "unique_id": uid, "model": "m", "year": [2030, 2040],
        "baseline_rate": 20.0, "target_rate": [t2030, t2040],
        "y_hat_rate": 1.0, "lo95_rate": 1.0, "hi95_rate": 1.0, "p_on_track": 0.5})


def test_required_decline_math():
    df = _long("A", list(range(2008, 2021)), [20.0] * 13)
    out = required_decline(df, None, _assess("A", 15.0, 10.0)).set_index("unique_id")
    assert out.loc["A", "req_2040_pct"] == pytest.approx(100 * (0.5 ** (1 / 20) - 1))
    assert out.loc["A", "req_2030_pct"] == pytest.approx(100 * (0.75 ** (1 / 10) - 1))
    assert out.loc["A", "last_year"] == 2020
    assert out.loc["A", "current_rate"] == pytest.approx(20.0)
    assert not out.loc["A", "below_2040"]
    assert out.loc["A", "gap_2040_pct"] == pytest.approx(out.loc["A", "req_2040_pct"] - out.loc["A", "recent_pct"])


def test_required_decline_below_target():
    df = _long("A", list(range(2008, 2021)), [5.0] * 13)
    out = required_decline(df, None, _assess("A", 15.0, 10.0)).iloc[0]
    assert out.below_2040 and out.below_2030
    assert out.req_2040_pct > 0


def test_recent_pct_exact_trend():
    years = list(range(2005, 2021))
    rates = 30 * 0.98 ** np.arange(len(years))
    out = required_decline(_long("A", years, rates), None, _assess("A", 15.0, 10.0)).iloc[0]
    assert out.recent_pct == pytest.approx(-2.0)
    assert out.recent_hi - out.recent_lo < 1e-6


def test_required_decline_skips_imputed():
    years = list(range(2008, 2023))
    rates = np.full(len(years), 20.0)
    rates[-1] = 1000.0  # imputed junk
    imp = pd.DataFrame({"unique_id": ["A"], "ds": [2022], "bridge_end": [2022]})
    out = required_decline(_long("A", years, rates), imp, _assess("A", 15.0, 10.0)).iloc[0]
    assert out.last_year == 2021
    assert out.current_rate == pytest.approx(20.0)
    assert out.recent_pct == pytest.approx(0.0, abs=1e-9)
    assert out.req_2040_pct == pytest.approx(100 * (0.5 ** (1 / 19) - 1))


def test_missing_assessment_gives_nan():
    df = pd.concat([_long("A", range(2008, 2021), [20.0] * 13), _long("B", range(2008, 2021), [20.0] * 13)])
    out = required_decline(df, None, _assess("A", 15.0, 10.0)).set_index("unique_id")
    assert np.isnan(out.loc["B", "req_2040_pct"]) and not np.isnan(out.loc["A", "req_2040_pct"])
    assert out.loc["B", "last_year"] == 2020
