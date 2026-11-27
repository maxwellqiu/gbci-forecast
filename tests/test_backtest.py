import numpy as np
import pandas as pd
import pytest

from gbci.backtest import FC_COLS, FORECAST_COLS, make_folds, run_backtest

ORIGINS = (2004, 2006, 2008, 2010, 2012)


def last_value(train: pd.DataFrame, h: int) -> pd.DataFrame:
    rows = []
    for uid, g in train.groupby("unique_id"):
        last = g.sort_values("ds").iloc[-1]
        for k in range(1, h + 1):
            rows.append((uid, int(last.ds) + k, "last_value", last.y, np.nan, np.nan, np.nan, np.nan))
    return pd.DataFrame(rows, columns=FORECAST_COLS)


def test_all_train_series_end_at_origin(synthetic_long):
    for f in make_folds(synthetic_long):
        assert (f.train.groupby("unique_id").ds.max() == f.origin).all()


def test_test_window(synthetic_long):
    for f in make_folds(synthetic_long):
        assert f.test.ds.between(f.origin + 1, f.origin + 10).all()
        assert (f.test.groupby("unique_id").size() == 10).all()


def test_participation(synthetic_long):
    ids = {f.origin: set(f.train.unique_id) for f in make_folds(synthetic_long)}
    assert [o for o, s in ids.items() if "BBB" in s] == [2004, 2006, 2008]
    for o in (2004, 2006, 2008):
        assert "CCC" not in ids[o]
    for o in (2010, 2012):
        assert "CCC" in ids[o]


def test_run_backtest_shape(synthetic_long):
    folds = make_folds(synthetic_long)
    out = run_backtest(synthetic_long, {"last_value": last_value})
    assert list(out.columns) == FC_COLS
    assert out.h.between(1, 10).all()
    assert out.y.notna().all()
    assert len(out) == sum(f.test.unique_id.nunique() * 10 for f in folds)


def test_extra_rows_dropped_and_model_kept(synthetic_long):
    def fc(train, h):
        return last_value(train, h + 3).assign(model="m2")

    out = run_backtest(synthetic_long, {"key": fc})
    assert set(out.model) == {"m2"}
    assert out.h.between(1, 10).all()


def test_missing_rows_raise(synthetic_long):
    def fc(train, h):
        return last_value(train, h - 1)

    with pytest.raises(ValueError, match=r"bad.*2004"):
        run_backtest(synthetic_long, {"bad": fc})


def test_empty_fold_skipped(synthetic_long):
    out = run_backtest(synthetic_long, {"last_value": last_value}, origins=(1970, 2004))
    assert set(out.origin) == {2004}
    assert make_folds(synthetic_long, origins=(1970,)) == []
