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


def _imp(rows):
    return pd.DataFrame(rows, columns=["unique_id", "ds", "bridge_end"])


def test_bridge_crossing_origin_excludes_country(synthetic_long):
    # AAA 2004-05 interpolated from 2006: at origin 2004 the training window uses 2006.
    imp = _imp([("AAA", 2004, 2006), ("AAA", 2005, 2006)])
    ids = {f.origin: set(f.train.unique_id) for f in make_folds(synthetic_long, imputations=imp)}
    assert "AAA" not in ids[2004]
    assert all("AAA" in ids[o] for o in (2006, 2008, 2010, 2012))  # bridge_end <= origin: no leak
    base = {f.origin: set(f.train.unique_id) for f in make_folds(synthetic_long)}
    assert ids[2004] == base[2004] - {"AAA"}


def test_imputed_row_after_origin_does_not_exclude(synthetic_long):
    imp = _imp([("AAA", 2005, 2006)])  # imputed point is a test year, not a training year
    ids = {f.origin: set(f.train.unique_id) for f in make_folds(synthetic_long, imputations=imp)}
    assert "AAA" in ids[2004]


def test_imputed_test_rows_not_scored(synthetic_long):
    imp = _imp([("AAA", 2009, 2010), ("DDD", 2015, 2017), ("DDD", 2016, 2017)])
    out = run_backtest(synthetic_long, {"last_value": last_value}, imputations=imp)
    keys = set(zip(out.unique_id, out.ds))
    assert not keys & {("AAA", 2009), ("DDD", 2015), ("DDD", 2016)}
    # the rest of those country-origins is still scored
    a = out[(out.unique_id == "AAA") & (out.origin == 2004)]
    assert sorted(a.h) == [1, 2, 3, 4, 6, 7, 8, 9, 10]
    # DDD's imputed years are after origin 2012 (not training data): DDD stays in the fold
    # and only its imputed test years are dropped.
    d = out[(out.unique_id == "DDD") & (out.origin == 2012)]
    assert sorted(d.ds) == [2013, 2014, 2017, 2018, 2019, 2020, 2021, 2022]


# ---- Bayesian runner

@pytest.fixture(scope="module")
def bayes_out():
    import warnings
    from gbci.backtest import run_backtest_bayes
    rng = np.random.default_rng(42)
    spans = {"AAA": (1960, 2023), "BBB": (1960, 2018), "CCC": (1990, 2023), "DDD": (1985, 2022)}
    parts = []
    for uid, (a, b) in spans.items():
        ds = np.arange(a, b + 1)
        parts.append(pd.DataFrame({"unique_id": uid, "ds": ds,
                                   "y": 5 - 0.015 * (ds - 1960) + rng.normal(0, 0.02, len(ds))}))
    df = pd.concat(parts, ignore_index=True)
    imp = _imp([("AAA", 2009, 2010)])
    groups = pd.Series({"AAA": "r1", "BBB": "r1", "CCC": "r2", "DDD": "r2"})
    kw = dict(num_warmup=150, num_samples=150, num_chains=1, window=None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = run_backtest_bayes(df, groups, (2008, 2010), 10, 20, imp, kw)
    return df, imp, out


def test_run_backtest_bayes_matches_folds(bayes_out):
    df, imp, (rows, probs, diag) = bayes_out
    ref = run_backtest(df, {"lv": last_value}, origins=(2008, 2010), min_train=20, imputations=imp)
    assert list(rows.columns) == FC_COLS
    assert (rows.model == "bayes").all()
    assert set(zip(rows.unique_id, rows.origin)) == set(zip(ref.unique_id, ref.origin))
    # imputed test year never scored; every other cell identical to the reference
    assert set(zip(rows.unique_id, rows.origin, rows.h)) == set(zip(ref.unique_id, ref.origin, ref.h))
    assert not ((rows.unique_id == "AAA") & (rows.ds == 2009)).any()
    assert (rows.lo95 <= rows.hi95).all()


def test_run_backtest_bayes_probs_and_diagnostics(bayes_out):
    from gbci.retro import retro_samples
    df, imp, (rows, probs, diag) = bayes_out
    assert list(probs.columns) == ["unique_id", "origin", "model", "p"]
    assert (probs.model == "bayes").all() and probs.p.between(0, 1).all()
    samples = retro_samples(df, imp, rows, 10)
    assert set(zip(probs.unique_id, probs.origin)) == set(zip(samples.unique_id, samples.origin))
    assert "origin" in diag.columns and set(diag.origin) == {2008, 2010}
    assert {"param", "rhat", "ess", "n_divergent"} <= set(diag.columns)


def test_run_backtest_bayes_short_horizon_has_no_probs():
    from gbci.backtest import run_backtest_bayes
    import warnings
    rng = np.random.default_rng(1)
    ds = np.arange(1980, 2020)
    df = pd.concat([pd.DataFrame({"unique_id": u, "ds": ds, "y": 5 - 0.01 * (ds - 1980) + rng.normal(0, .02, len(ds))})
                    for u in ("AAA", "BBB")], ignore_index=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rows, probs, diag = run_backtest_bayes(
            df, pd.Series({"AAA": "r", "BBB": "r"}), (2010,), 3, 20, None,
            dict(num_warmup=100, num_samples=100, num_chains=1, window=None))
    assert len(rows) == 6 and probs.empty
    assert list(probs.columns) == ["unique_id", "origin", "model", "p"]


def test_run_backtest_bayes_warns_with_origin(monkeypatch):
    import gbci.backtest as B
    import gbci.models.bayes as M
    real = M.fit_bayes

    def flagged(*a, **k):
        fit = real(*a, **k)
        fit.diagnostics.loc[0, "rhat"] = 1.5
        fit.diagnostics["n_divergent"] = 3
        return fit
    monkeypatch.setattr(M, "fit_bayes", flagged)
    rng = np.random.default_rng(1)
    ds = np.arange(1980, 2020)
    df = pd.concat([pd.DataFrame({"unique_id": u, "ds": ds, "y": 5 - 0.01 * (ds - 1980) + rng.normal(0, .02, len(ds))})
                    for u in ("AAA", "BBB")], ignore_index=True)
    with pytest.warns(UserWarning, match=r"2010.*1\.5.*3"):
        B.run_backtest_bayes(df, pd.Series({"AAA": "r", "BBB": "r"}), (2010,), 3, 20, None,
                             dict(num_warmup=100, num_samples=100, num_chains=1, window=None))
