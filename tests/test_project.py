import numpy as np
import pandas as pd
import pytest

import gbci.project as P
from gbci.evaluate import write_selection
from gbci.target import target_ratio


def test_baseline_uses_pre_2020_data(synthetic_long, make_stub):
    calls = []
    s = -0.01
    b = P.baseline_2020(synthetic_long, make_stub(slope=s, calls=calls))
    assert len(calls) == 1
    maxds, h = calls[0]
    assert maxds["AAA"] == 2019 and maxds["BBB"] == 2018 and h == 2
    y = synthetic_long.set_index(["unique_id", "ds"]).y
    assert b["AAA"] == pytest.approx(y[("AAA", 2019)] + s)
    assert b["BBB"] == pytest.approx(y[("BBB", 2018)] + 2 * s)
    assert set(b.index) == {"AAA", "BBB", "CCC", "DDD"}


def test_baseline_drops_empty_history(synthetic_long, make_stub):
    late = pd.DataFrame({"unique_id": "ZZZ", "ds": [2021, 2022], "y": [1.0, 1.0]})
    with pytest.warns(UserWarning):
        b = P.baseline_2020(pd.concat([synthetic_long, late]), make_stub())
    assert "ZZZ" not in b.index


def test_assess_country_ending_2018(synthetic_long):
    out = P.assess(synthetic_long, "drift")
    assert sorted(out[out.unique_id == "BBB"].year) == [2030, 2040]


def test_assess_on_track_extremes(synthetic_long, make_stub):
    down = P.assess(synthetic_long, "stub", forecaster=make_stub(slope=-0.04))
    assert (down[down.year == 2040].p_on_track > 0.99).all()
    flat = P.assess(synthetic_long, "stub", forecaster=make_stub(slope=0.0))
    assert (flat.p_on_track < 0.01).all()
    assert list(down.columns) == P.COLS
    r = down.iloc[0]
    assert r.target_rate == pytest.approx(r.baseline_rate * target_ratio(r.year - 2020))


def test_assess_nan_bounds_gives_nan_p(synthetic_long, make_stub):
    out = P.assess(synthetic_long, "stub", forecaster=make_stub(nan_bounds=True))
    assert out.p_on_track.isna().all()
    assert out.y_hat_rate.notna().all()


def test_assess_end_year_before_checkpoint(synthetic_long, make_stub):
    with pytest.raises(ValueError):
        P.assess(synthetic_long, "stub", end_year=2035, forecaster=make_stub())


def test_assess_warns_on_missing_rows(synthetic_long, make_stub):
    f = make_stub()
    def dropping(train, h):
        d = f(train, h)
        return d[~((d.unique_id == "AAA") & (d.ds == 2030))]
    with pytest.warns(UserWarning, match="AAA"):
        out = P.assess(synthetic_long, "stub", forecaster=dropping)
    assert not ((out.unique_id == "AAA") & (out.year == 2030)).any()


def test_project_single_call_and_filter(synthetic_long, make_stub):
    calls = []
    out = P.project(synthetic_long, make_stub(calls=calls), end_year=2040)
    assert len(calls) == 1 and calls[0][1] == 2040 - 2018
    assert out.ds.max() == 2040
    assert out[out.unique_id == "AAA"].ds.min() == 2024
    assert out[out.unique_id == "BBB"].ds.min() == 2019


def test_pre2020_projection_has_no_post_2019_data(synthetic_long, make_stub, tmp_path, monkeypatch):
    seen = []

    def spy(train, h):
        seen.append(train.ds.max())
        return make_stub()(train, h)

    monkeypatch.setattr(P, "get_forecaster", lambda name, profile=None: spy)
    sel = tmp_path / "sel.json"
    write_selection(sel, "drift", "naive", pd.DataFrame([{"model": "drift"}]))
    res = P.run_assessments(synthetic_long, sel)
    assert set(res) == {"main", "second_best", "pre2020", "covid_interp"}
    # call order: main (baseline, projection), second_best (2), pre2020 (2), covid_interp (2)
    assert seen[4] <= 2019 and seen[5] <= 2019
    assert max(seen[:2]) >= 2023
    assert res["main"].model.unique().tolist() == ["drift"]
    assert res["second_best"].model.unique().tolist() == ["naive"]
    assert res["covid_interp"].model.unique().tolist() == ["drift"]
    assert (res["pre2020"].baseline_rate.to_numpy() == res["main"].baseline_rate.to_numpy()).all()
    base_full = P.baseline_2020(synthetic_long, make_stub())
    base_cov = P.baseline_2020(synthetic_long[synthetic_long.ds <= 2019], make_stub())
    assert np.allclose(base_full.sort_index(), base_cov.sort_index())


def test_covid_interp_replaces_2020_2021():
    def mk(uid, start, end):
        ds = np.arange(start, end + 1)
        return pd.DataFrame({"unique_id": uid, "ds": ds, "y": 3.0 - 0.01 * (ds - start) + (ds == 2020) * 0.5})

    df = pd.concat([mk("AAA", 1980, 2023), mk("BBB", 1980, 2018), mk("EEE", 1980, 2021),
                    mk("FFF", 1980, 2022)], ignore_index=True)
    out = P.covid_interp(df)
    assert list(out.columns) == ["unique_id", "ds", "y"]
    y = df.set_index(["unique_id", "ds"]).y
    o = out.set_index(["unique_id", "ds"]).y
    for uid in ("AAA", "FFF"):
        y19, y22 = y[(uid, 2019)], y[(uid, 2022)]
        assert o[(uid, 2020)] == pytest.approx(y19 + (y22 - y19) / 3)
        assert o[(uid, 2021)] == pytest.approx(y19 + 2 * (y22 - y19) / 3)
        other = [d for d in df[df.unique_id == uid].ds if d not in (2020, 2021)]
        assert np.allclose(o.loc[uid].loc[other], y.loc[uid].loc[other])
    assert out[out.unique_id == "AAA"].ds.max() == 2023
    assert out[out.unique_id == "EEE"].ds.max() == 2019  # no 2022: pre-2020 data only
    pd.testing.assert_frame_equal(out[out.unique_id == "BBB"].reset_index(drop=True),
                                  df[df.unique_id == "BBB"].reset_index(drop=True))


def test_covid_interp_imputed_2022_is_not_observed():
    ds = np.arange(1980, 2024)
    df = pd.DataFrame({"unique_id": "GGG", "ds": ds, "y": 3.0 - 0.01 * (ds - 1980)})
    imp = pd.DataFrame({"unique_id": ["GGG"], "ds": [2022], "bridge_end": [2023]})
    out = P.covid_interp(df, imputations=imp)
    assert out.ds.max() == 2019


def test_run_assessments_nofill(synthetic_long, make_stub, tmp_path, monkeypatch):
    seen = []

    def spy(train, h):
        seen.append(set(train.unique_id))
        return make_stub()(train, h)

    monkeypatch.setattr(P, "get_forecaster", lambda name, profile=None: spy)
    sel = tmp_path / "sel.json"
    write_selection(sel, "drift", "naive", pd.DataFrame([{"model": "drift"}]))
    nofill = synthetic_long[synthetic_long.unique_id != "CCC"]
    res = P.run_assessments(synthetic_long, sel, nofill_df=nofill)
    assert set(res) == {"main", "second_best", "pre2020", "covid_interp", "nofill"}
    assert res["nofill"].model.unique().tolist() == ["drift"]  # same best model, no re-selection
    assert set(res["nofill"].unique_id) == {"AAA", "BBB", "DDD"}
    assert seen[-1] == {"AAA", "BBB", "DDD"}


def _t3(p30, p40):
    rows = [dict(unique_id=u, year=y, p_on_track=p) for y, ps in ((2030, p30), (2040, p40))
            for u, p in zip("ABCD", ps)]
    return pd.DataFrame(rows)


def test_sensitivity_agreement():
    main = _t3([0.9, 0.8, 0.1, 0.1], [0.9, 0.1, 0.1, 0.1])
    res = {"main": main, "same": main.copy(), "allflip": _t3([0.1] * 4, [0.1] * 4)}
    t = P.sensitivity_agreement(res).set_index(["analysis", "year"])
    assert list(t.reset_index().analysis.unique()) == ["same", "allflip"]
    r = t.loc[("same", 2030)]
    assert r.kappa == 1.0 and r.frac_same_class == 1.0 and r.on_track_main == 2
    assert r.n_countries == 4 and r.on_track_alt == 2 and r.on_track_main_kept == 2
    f = t.loc[("allflip", 2030)]
    assert f.kappa == 0.0 and f.frac_same_class == 0.5 and f.on_track_alt == 0
    assert f.on_track_main_kept == 0 and f.calls_changed == "A;B"
    assert t.loc[("allflip", 2040)].calls_changed == "A"


@pytest.fixture(scope="module")
def bayes_kwargs():
    return dict(num_warmup=150, num_samples=150, num_chains=1, window=None)


@pytest.fixture
def groups4():
    return pd.Series({"AAA": "r1", "BBB": "r1", "CCC": "r2", "DDD": "r2"})


def test_assess_bayes_columns_and_years(synthetic_long, groups4, bayes_kwargs):
    out = P.assess_bayes(synthetic_long, groups4, bayes_kwargs=bayes_kwargs)
    assert list(out.columns) == P.BAYES_COLS
    assert set(out.unique_id) == set("AAA BBB CCC DDD".split())
    for u in out.unique_id.unique():
        assert sorted(out[out.unique_id == u].year) == [2030, 2040]
    assert out.p_on_track.between(0, 1).all()
    r = out[out.year == 2030]
    assert (r.target_rate / r.baseline_rate).to_numpy() == pytest.approx(0.975 ** 10)
    assert (out.lo95_rate <= out.hi95_rate).all()


def test_assess_bayes_last_year_before_2020(synthetic_long, groups4, bayes_kwargs):
    out = P.assess_bayes(synthetic_long, groups4, bayes_kwargs=bayes_kwargs)
    b = out[out.unique_id == "BBB"]
    assert sorted(b.year) == [2030, 2040]
    assert np.isfinite(b.p_on_track).all()


def test_assess_model_dispatch(synthetic_long, make_stub, monkeypatch):
    monkeypatch.setattr(P, "get_forecaster", lambda name, profile=None: make_stub())
    out = P.assess_model(synthetic_long, "drift", P.PROFILES["who"])
    assert out.model.unique().tolist() == ["drift"]


def test_run_assessments_main_model_override(synthetic_long, make_stub, tmp_path, monkeypatch):
    monkeypatch.setattr(P, "get_forecaster", lambda name, profile=None: make_stub())
    sel = tmp_path / "sel.json"
    write_selection(sel, "naive", "drift", pd.DataFrame([{"model": "naive"}]))
    res = P.run_assessments(synthetic_long, sel, main_model="drift")
    assert res["main"].model.unique().tolist() == ["drift"]
    assert res["pre2020"].model.unique().tolist() == ["drift"]
    assert res["covid_interp"].model.unique().tolist() == ["drift"]
    assert res["preregistered"].model.unique().tolist() == ["naive"]
    assert res["second_best"].model.unique().tolist() == ["drift"]
    res2 = P.run_assessments(synthetic_long, sel)
    assert "preregistered" not in res2


def test_preregistered_sensitivity_matches_pre_takeover_run(synthetic_long, make_stub, tmp_path,
                                                            monkeypatch):
    """After a takeover, the pre-registered model's pre2020/covid_interp/nofill assessments
    and their agreement table are computed exactly as the run without a takeover did."""
    monkeypatch.setattr(P, "get_forecaster", lambda name, profile=None: make_stub())
    sel = tmp_path / "sel.json"
    write_selection(sel, "naive", "drift", pd.DataFrame([{"model": "naive"}]))
    nofill = synthetic_long[synthetic_long.unique_id != "CCC"]
    plain = P.run_assessments(synthetic_long, sel, nofill_df=nofill)
    res = P.run_assessments(synthetic_long, sel, nofill_df=nofill, main_model="drift")
    tables, agree = P.preregistered_sensitivity(synthetic_long, res, "naive",
                                                nofill_df=nofill)
    assert list(tables) == ["pre2020", "covid_interp", "nofill"]
    for k, df in tables.items():
        assert df.model.unique().tolist() == ["naive"], k
        pd.testing.assert_frame_equal(df, plain[k], check_exact=True)
    pd.testing.assert_frame_equal(res["preregistered"], plain["main"], check_exact=True)
    pd.testing.assert_frame_equal(agree, P.sensitivity_agreement(plain), check_exact=True)
    assert list(agree.analysis.unique()) == ["second_best", "pre2020", "covid_interp", "nofill"]
    tables2, _ = P.preregistered_sensitivity(synthetic_long, res, "naive")
    assert list(tables2) == ["pre2020", "covid_interp"]  # no nofill data, no nofill table


# ---------------------------------------------------------------- convergence flag, seeds

def _diag(rows):
    return pd.DataFrame(rows, columns=["param", "rhat", "ess", "n_divergent"])


def test_country_convergence_uses_country_indexed_params_only():
    d = _diag([("tau_beta", 1.5, 10, 0), ("m[AAA]", 1.5, 10, 0),  # global / region: ignored
               ("beta[AAA]", 1.002, 900, 0), ("sigma_slope[AAA]", 1.009, 900, 0),
               ("beta[BBB]", 1.004, 900, 0), ("mu_last[BBB]", 1.02, 900, 0),
               ("beta[CCC]", np.nan, 900, 0)])
    c = P.country_convergence(d, ["AAA", "BBB", "CCC"], rhat_max=1.01, num_chains=4)
    c = c.set_index("unique_id")
    assert c.loc["AAA", "max_rhat"] == pytest.approx(1.009) and bool(c.loc["AAA", "bayes_converged"])
    assert c.loc["BBB", "max_rhat"] == pytest.approx(1.02) and not c.loc["BBB", "bayes_converged"]
    assert not c.loc["CCC", "bayes_converged"]  # NaN R-hat with several chains: not converged
    # with one chain (GBCI_BAYES_FAST=1) R-hat is undefined: the flag is unknown (NaN), never
    # True, whatever the stored R-hat values
    one = P.country_convergence(d, ["AAA", "CCC"], rhat_max=1.01, num_chains=1)
    assert one.bayes_converged.isna().all() and len(one) == 2


def test_assess_bayes_adds_convergence_columns(synthetic_long, groups4, bayes_kwargs):
    diags = []
    out = P.assess_bayes(synthetic_long, groups4, bayes_kwargs=bayes_kwargs, diagnostics=diags)
    assert {"max_rhat", "bayes_converged"} <= set(out.columns)
    expect = P.country_convergence(diags[0], sorted(groups4.index), 1.01, 1).set_index("unique_id")
    got = out.drop_duplicates("unique_id").set_index("unique_id")
    pd.testing.assert_series_equal(got.bayes_converged,
                                   expect.bayes_converged.reindex(got.index))
    assert got.bayes_converged.isna().all()  # one chain (the test fixture): flag unknown


def test_bayes_seed_sensitivity(synthetic_long, groups4, bayes_kwargs):
    diags = []
    main = P.assess_bayes(synthetic_long, groups4, bayes_kwargs=bayes_kwargs)
    per, counts = P.bayes_seed_sensitivity(synthetic_long, groups4, None, main,
                                           bayes_kwargs=bayes_kwargs, seeds=(1, 2),
                                           diagnostics=diags)
    assert set(per.seed) == {42, 1, 2} and set(per.year) == {2030, 2040}
    assert {"unique_id", "year", "seed", "p_on_track", "on_track", "bayes_converged",
            "max_rhat"} <= set(per.columns)
    m42 = per[per.seed == 42].set_index(["unique_id", "year"]).p_on_track
    assert (m42 == main.set_index(["unique_id", "year"]).p_on_track).all()  # seed 42 = main, no refit
    assert {d.analysis.iloc[0] for d in diags} == {"seed1", "seed2"}
    assert list(counts.columns) == P.SEED_COUNT_COLS
    assert len(counts) == 6
    r = counts.set_index(["seed", "year"]).loc[(1, 2030)]
    s1 = per[(per.seed == 1) & (per.year == 2030)]
    assert r.on_track == int((s1.p_on_track >= 0.5).sum()) and r.n_countries == 4
    assert r.on_track_converged == int(((s1.p_on_track >= 0.5) & s1.bayes_converged).sum())


# ---------------------------------------------------------------- derived R-hat, long chains

def test_derived_convergence_reads_chain_major_draws():
    rng = np.random.default_rng(0)
    chains, n = 4, 500
    good = rng.normal(size=(chains * n, 1))
    # chain k is shifted by k: only a chain-major reshape exposes the disagreement
    bad = (rng.normal(size=(chains, n)) + np.arange(chains)[:, None]).reshape(-1, 1)
    d = P.derived_convergence({"q": np.hstack([good, bad])}, ["GOOD", "BAD"], num_chains=chains)
    d = d.set_index("unique_id")
    assert list(d.columns) == ["quantity", "rhat", "ess"]
    assert d.loc["GOOD", "rhat"] < 1.01 and d.loc["BAD", "rhat"] > 1.5
    assert d.loc["GOOD", "ess"] > d.loc["BAD", "ess"]
    with pytest.raises(ValueError, match="chains"):
        P.derived_convergence({"q": good[:-1]}, ["GOOD"], num_chains=chains)


def test_assess_bayes_derived_quantities(synthetic_long, groups4, bayes_kwargs):
    derived = []
    out = P.assess_bayes(synthetic_long, groups4, bayes_kwargs=bayes_kwargs, derived=derived,
                         analysis="main")
    d = derived[0]
    assert set(d.analysis) == {"main"} and set(d.unique_id) == set(out.unique_id)
    assert set(d.quantity) == set(P.DERIVED_QUANTITIES)
    assert d.ess.gt(0).all()


def test_longchain_comparison():
    def t3(ps, conv, rh):
        rows = [dict(unique_id=u, model="bayes", year=y, p_on_track=p, max_rhat=r,
                     bayes_converged=c)
                for (u, c, r), pp in zip(zip("ABC", conv, rh), ps) for y, p in zip((2030, 2040), pp)]
        return pd.DataFrame(rows)
    main = t3([(0.6, 0.55), (0.4, 0.3), (0.7, 0.2)], [False, True, False], [1.05, 1.0, 1.2])
    alt = t3([(0.6, 0.45), (0.52, 0.3), (0.7, 0.2)], [True, True, False], [1.0, 1.0, 1.02])
    per, counts = P.longchain_comparison(main, alt)
    assert {"p_main", "p_longchain", "max_rhat_main", "max_rhat_longchain", "converged_main",
            "converged_longchain", "call_changed"} <= set(per.columns)
    c = counts.set_index("year")
    assert list(counts.columns) == P.LONGCHAIN_COUNT_COLS
    assert c.loc[2030, "on_track_main"] == 2 and c.loc[2030, "on_track_longchain"] == 3
    assert c.loc[2030, "n_calls_changed"] == 1 and c.loc[2030, "calls_changed"] == "B"
    assert c.loc[2040, "calls_changed"] == "A"
    assert c.loc[2030, "n_converged_main"] == 1 and c.loc[2030, "n_converged_longchain"] == 2
    assert c.loc[2030, "on_track_main_converged"] == 0
    assert c.loc[2030, "on_track_longchain_converged"] == 2  # A and B
    assert c.loc[2030, "n_converged_both"] == 1 and c.loc[2030, "on_track_longchain_converged_both"] == 1
