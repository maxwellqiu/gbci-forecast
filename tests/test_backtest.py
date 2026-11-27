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


def test_empty_forecast_raises(synthetic_long):
    def fc(train, h):
        return last_value(train, h).iloc[0:0]

    with pytest.raises(ValueError, match=r"empty.*2004|2004.*empty"):
        run_backtest(synthetic_long, {"bad": fc})


def test_out_of_window_only_raises(synthetic_long):
    def fc(train, h):
        return last_value(train, h).assign(ds=lambda d: d.ds + 100)

    with pytest.raises(ValueError, match="bad"):
        run_backtest(synthetic_long, {"bad": fc})


def test_nan_model_raises(synthetic_long):
    def fc(train, h):
        return last_value(train, h).assign(model=np.nan)

    with pytest.raises(ValueError, match="bad"):
        run_backtest(synthetic_long, {"bad": fc})


def test_duplicate_rows_raise(synthetic_long):
    def fc(train, h):
        d = last_value(train, h)
        return pd.concat([d, d.iloc[:1]], ignore_index=True)

    with pytest.raises(ValueError, match=r"bad.*2004.*duplicate"):
        run_backtest(synthetic_long, {"bad": fc})


def test_exact_boundary_participation():
    def mk(uid, start):
        ds = np.arange(start, 2015)
        return pd.DataFrame({"unique_id": uid, "ds": ds, "y": 1.0})

    # origin 2004: 20 training years = 1985..2004; 19 = 1986..2004
    df = pd.concat([mk("TWN", 1985), mk("NIN", 1986)], ignore_index=True)
    (fold,) = make_folds(df, origins=(2004,), horizon=10, min_train=20)
    assert set(fold.train.unique_id) == {"TWN"}
