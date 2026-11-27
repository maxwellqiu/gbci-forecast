import numpy as np
import pandas as pd
import pytest

from gbci.data import attach_groups, clean, imputations, to_long


def _frame(code, years, rate=10.0, entity=None):
    return pd.DataFrame(
        {"entity": entity or code, "code": code, "year": list(years), "rate": rate}
    )


def test_drops_owid_aggregates():
    df = pd.concat(
        [_frame("CAN", range(1980, 2021)), _frame("OWID_WRL", range(1980, 2021)),
         _frame(None, range(1980, 2021), entity="Africa")],
        ignore_index=True,
    )
    kept, excl = clean(df)
    assert set(kept["code"]) == {"CAN"}
    assert excl.empty


def test_longest_contiguous_run():
    df = _frame("USA", list(range(1950, 1961)) + list(range(1965, 2021)))
    kept, _ = clean(df)
    assert sorted(kept["year"]) == list(range(1965, 2021))


def test_too_short_and_stale():
    df = pd.concat(
        [_frame("AAA", range(1992, 2021)), _frame("BBB", range(1978, 2018))],
        ignore_index=True,
    )
    kept, excl = clean(df)
    assert kept.empty
    reasons = dict(zip(excl["code"], excl["reason"]))
    assert reasons == {"AAA": "too_short", "BBB": "stale"}
    assert list(excl.columns) == ["code", "entity", "reason"]


def test_nonpositive_rate_excluded():
    df = _frame("CCC", range(1980, 2021))
    df.loc[10, "rate"] = 0.0
    kept, excl = clean(df)
    assert kept.empty
    assert excl["reason"].tolist() == ["nonpositive_rate"]


def test_to_long_log():
    kept, _ = clean(_frame("CAN", range(1980, 2021), rate=20.0))
    long = to_long(kept)
    assert list(long.columns) == ["unique_id", "ds", "y"]
    assert pd.api.types.is_integer_dtype(long["ds"])
    assert np.allclose(long["y"], np.log(20.0))


def test_attach_groups_unclassified():
    df = pd.DataFrame({"code": ["CAN", "ZZZ"], "year": [2020, 2020]})
    groups = pd.DataFrame(
        {"code": ["CAN"], "region": ["North America"], "income": ["High income"]}
    )
    out = attach_groups(df, groups)
    row = out[out["code"] == "ZZZ"].iloc[0]
    assert row["region"] == row["income"] == "Unclassified"
    assert out[out["code"] == "CAN"].iloc[0]["region"] == "North America"


def test_fills_short_gap():
    df = _frame("AUS", list(range(1960, 1991)) + list(range(1993, 2021)))
    df.loc[df["year"] <= 1990, "rate"] = 10.0
    df.loc[df["year"] >= 1993, "rate"] = 40.0
    kept, excl = clean(df)
    assert excl.empty
    assert sorted(kept["year"]) == list(range(1960, 2021))
    k = kept.set_index("year")
    assert k.loc[1991, "rate"] == pytest.approx(np.exp(np.log(10) + (np.log(40) - np.log(10)) / 3))
    assert k.loc[1992, "rate"] == pytest.approx(np.exp(np.log(10) + 2 * (np.log(40) - np.log(10)) / 3))
    assert set(k.index[k["imputed"]]) == {1991, 1992}
    assert kept["imputed"].dtype == bool


def test_long_gap_not_filled():
    df = _frame("DDD", list(range(1960, 1991)) + list(range(1994, 2021)))
    kept, excl = clean(df)
    assert kept.empty
    assert excl["reason"].tolist() == ["too_short"]


def test_nonpositive_outside_run_not_excluded():
    df = _frame("EEE", list(range(1950, 1951)) + list(range(1960, 2021)))
    df.loc[df["year"] == 1950, "rate"] = 0.0
    kept, excl = clean(df)
    assert excl.empty
    assert set(kept["code"]) == {"EEE"}
    assert kept["year"].min() == 1960


def test_imputed_rows_record_bridge_end():
    df = _frame("AUS", list(range(1960, 1991)) + list(range(1993, 2021)))
    kept, _ = clean(df)
    k = kept.set_index("year")
    assert k.loc[1991, "bridge_end"] == 1993 and k.loc[1992, "bridge_end"] == 1993
    assert k.loc[~k["imputed"], "bridge_end"].isna().all()
    imp = imputations(kept)
    assert list(imp.columns) == ["unique_id", "ds", "bridge_end"]
    assert imp.values.tolist() == [["AUS", 1991, 1993], ["AUS", 1992, 1993]]
    assert pd.api.types.is_integer_dtype(imp["ds"]) and pd.api.types.is_integer_dtype(imp["bridge_end"])


def test_imputations_empty_without_gaps():
    kept, _ = clean(_frame("CAN", range(1980, 2021)))
    imp = imputations(kept)
    assert imp.empty and list(imp.columns) == ["unique_id", "ds", "bridge_end"]


def test_max_gap_fill_zero_disables_filling():
    df = _frame("AUS", list(range(1960, 1991)) + list(range(1993, 2021)))
    kept, excl = clean(df, max_gap_fill=0)
    assert kept.empty and excl["reason"].tolist() == ["too_short"]  # 1993-2020 is 28 years
    df = _frame("NZL", list(range(1950, 1961)) + list(range(1963, 2021)))
    kept, _ = clean(df, max_gap_fill=0)
    assert kept["year"].min() == 1963 and not kept["imputed"].any()
    assert clean(df)[0]["year"].min() == 1950  # default fills the 2-year gap
