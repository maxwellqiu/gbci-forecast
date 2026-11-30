import numpy as np
import pandas as pd
import pytest

from gbci.evaluate import (
    country_dm, mase_scales, read_main_model, read_selection, score, select_model, takeover,
    write_selection,
)


def _scores(rows, h=10):
    return pd.DataFrame([
        dict(model=m, h=h, mae=0, rmse=0, smape=0, mase=ms, cov80=np.nan, cov95=c, n=1)
        for m, ms, c in rows
    ])


def test_select_within_tol_prefers_calibration():
    s = _scores([("A", 1.00, 0.80), ("B", 1.04, 0.94), ("C", 1.20, 0.95)])
    assert select_model(s, candidates=("A", "B", "C")) == ("B", "A")


def test_select_outside_tol():
    s = _scores([("A", 1.00, 0.80), ("B", 1.06, 0.94), ("C", 1.20, 0.95)])
    assert select_model(s, candidates=("A", "B", "C"))[0] == "A"


def test_select_ignores_hybrid():
    s = _scores([("A", 1.0, 0.9), ("B", 1.1, 0.9), ("hybrid", 0.5, 0.95)])
    best, second = select_model(s, candidates=("A", "B", "hybrid"))
    assert "hybrid" not in (best, second)


def test_select_uses_only_h10_rows():
    s = pd.concat([_scores([("A", 1.0, 0.9), ("B", 2.0, 0.9)]),
                   _scores([("A", 5.0, 0.9), ("B", 0.1, 0.9)], h=5)])
    assert select_model(s, candidates=("A", "B")) == ("A", "B")


def test_select_tie_on_cov_lower_mase_then_alpha():
    s = _scores([("A", 1.02, 0.93), ("B", 1.00, 0.97), ("C", 1.01, 0.93)])
    assert select_model(s, candidates=("A", "B", "C"))[0] == "C"
    s = _scores([("B", 1.0, 0.93), ("A", 1.0, 0.93)])
    assert select_model(s, candidates=("A", "B")) == ("A", "B")


def test_select_nan_cov95_sorts_last():
    s = _scores([("A", 1.00, np.nan), ("B", 1.03, 0.80)])
    assert select_model(s, candidates=("A", "B")) == ("B", "A")


def test_select_fewer_than_two_raises():
    s = _scores([("A", 1.0, 0.9), ("hybrid", 0.5, 0.9)])
    with pytest.raises(ValueError):
        select_model(s, candidates=("A", "hybrid"))
    with pytest.raises(ValueError):
        select_model(s, candidates=("A", "B"))


def _bt(models, countries=("c1", "c2"), origins=(2000,), hmax=2, err=None, drop=None):
    rows = []
    for m in models:
        for u in countries:
            for o in origins:
                for h in range(1, hmax + 1):
                    if drop == (m, u, o, h):
                        continue
                    e = (err or {}).get(m, 0.1) * (1 + 0.1 * countries.index(u) + 0.01 * h)
                    rows.append(dict(unique_id=u, origin=o, ds=o + h, h=h, model=m,
                                     y_hat=np.log(10) + e, lo80=np.nan, hi80=np.nan,
                                     lo95=np.log(10) - 1, hi95=np.log(10) + 1, y=np.log(10)))
    return pd.DataFrame(rows)


def _scales(countries=("c1", "c2"), origins=(2000,)):
    return pd.DataFrame([dict(unique_id=u, origin=o, scale=1.0) for u in countries for o in origins])


def test_score_common_keys():
    full = _bt(["a", "b"])
    s_full = score(full, _scales(), ["a", "b"])
    assert (s_full.n == 2).all()
    part = _bt(["a", "b"], drop=("b", "c2", 2000, 2))
    s = score(part, _scales(), ["a", "b"])
    assert s.set_index(["model", "h"]).loc[("a", 1), "n"] == 1
    assert s.set_index(["model", "h"]).loc[("b", 2), "n"] == 1
    assert set(s.columns) == {"model", "h", "mae", "rmse", "smape", "mase", "cov80", "cov95", "n"}
    assert s.cov95.eq(1.0).all() and s.cov80.isna().all()


def test_mase_scales():
    long = pd.DataFrame({"unique_id": ["x"] * 5, "ds": range(1996, 2001),
                         "y": np.log([1.0, 2.0, 4.0, 4.0, 7.0])})
    sc = mase_scales(long, (1998, 2000))
    d = sc.set_index(["unique_id", "origin"]).scale
    assert d[("x", 1998)] == pytest.approx(1.5)
    assert d[("x", 2000)] == pytest.approx(1.5)


def test_country_dm_detects_better():
    cs = tuple(f"c{i}" for i in range(8))
    bt = _bt(["a", "b"], countries=cs, err={"a": 0.05, "b": 0.1})
    r = country_dm(bt, "a", "b", h=2)
    assert r["mean_d"] < 0 and r["p_t"] < 0.05 and r["n_countries"] == 8
    assert country_dm(bt, "a", "b", h=2, loss="absolute")["mean_d"] < 0


def test_country_dm_identical():
    bt = _bt(["a", "b"], countries=tuple(f"c{i}" for i in range(4)), err={"a": 0.1, "b": 0.1})
    r = country_dm(bt, "a", "b", h=2)
    assert r["p_t"] == 1.0 and r["p_wilcoxon"] == 1.0 and r["t"] == 0.0


def test_country_dm_single_country_nan():
    r = country_dm(_bt(["a", "b"], countries=("c1",), err={"a": 0.05}), "a", "b", h=1)
    assert r["n_countries"] == 1 and np.isnan(r["p_t"]) and np.isnan(r["p_wilcoxon"])


def test_selection_roundtrip(tmp_path):
    p = tmp_path / "sub" / "sel.json"
    write_selection(p, "B", "A", _scores([("A", 1.0, 0.8), ("B", 1.04, 0.94)]))
    assert read_selection(p) == ("B", "A")


def test_selection_writes_given_h(tmp_path):
    import json
    p = tmp_path / "sel.json"
    write_selection(p, "B", "A", _scores([("A", 1.0, 0.8), ("B", 1.04, 0.94)]), h=3)
    assert json.loads(p.read_text())["h"] == 3
    write_selection(p, "B", "A", _scores([("A", 1.0, 0.8), ("B", 1.04, 0.94)]))
    assert json.loads(p.read_text())["h"] == 10


def test_score_keeps_keys_with_common_gap():
    # an imputed test year removed for every model leaves a gap at h=2; the key is kept
    bt = _bt(["a", "b"], hmax=3)
    bt = bt[~((bt.unique_id == "c1") & (bt.h == 2))]
    s = score(bt, _scales(), ["a", "b"]).set_index(["model", "h"])
    assert s.loc[("a", 1), "n"] == 2 and s.loc[("a", 3), "n"] == 2
    assert s.loc[("a", 2), "n"] == 1 and s.loc[("b", 2), "n"] == 1


def test_holm_adjust():
    from gbci.evaluate import holm
    out = holm(pd.Series([0.01, 0.04, 0.03, np.nan, 0.5]))
    np.testing.assert_allclose(out.to_numpy(), [0.04, 0.09, 0.09, np.nan, 0.5])
    assert holm(pd.Series([0.6, 0.7])).tolist() == [1.0, 1.0]


def test_country_dm_averages_origins_per_country():
    from scipy import stats
    rows = []
    # per country two origins with different loss differences; the test must use the
    # per-country mean, not the 2n pooled (country, origin) differences.
    diffs = {"c0": (1.0, 5.0), "c1": (0.5, 0.1), "c2": (2.0, -1.0), "c3": (0.2, 0.4)}
    for u, (d1, d2) in diffs.items():
        for o, d in ((2000, d1), (2002, d2)):
            for m, e in (("a", np.sqrt(d + 10.0)), ("b", np.sqrt(10.0))):
                rows.append(dict(unique_id=u, origin=o, ds=o + 1, h=1, model=m,
                                 y_hat=np.log(10 + e), y=np.log(10.0)))
    bt = pd.DataFrame(rows)
    r = country_dm(bt, "a", "b", h=1)
    per_country = np.array([np.mean(v) for v in diffs.values()])
    t = stats.ttest_1samp(per_country, 0)
    assert r["n_countries"] == 4
    assert r["mean_d"] == pytest.approx(per_country.mean())
    assert r["t"] == pytest.approx(t.statistic) and r["p_t"] == pytest.approx(t.pvalue)
    pooled = stats.ttest_1samp(np.ravel(list(diffs.values())), 0)
    assert r["t"] != pytest.approx(pooled.statistic)


# ---- takeover rule

def _bt_takeover(prop_factor=1.04, dev_bad=False, h=10):
    rows = []
    for o in (2004, 2006, 2008, 2010, 2012):
        for u in ("A", "B"):
            for model in ("ref", "bayes"):
                err = 0.1 * (prop_factor if model == "bayes" else 1.0)
                if model == "bayes" and dev_bad and o in (2004, 2006):
                    err = 5.0
                lo, hi = (0.5, 1.5) if model == "bayes" else (1.05, 1.2)  # bayes covers y, ref does not
                rows.append((u, o, o + h, h, model, 1.0 + err, lo, hi, lo, hi, 1.0))
    return pd.DataFrame(rows, columns=["unique_id", "origin", "ds", "h", "model", "y_hat",
                                       "lo80", "hi80", "lo95", "hi95", "y"])


def _tscales(bt):
    return bt[["unique_id", "origin"]].drop_duplicates().assign(scale=0.1)


def _probs(bt, p_ref=0.5, p_prop=0.3):
    k = bt[["unique_id", "origin"]].drop_duplicates()
    k = k[k.origin.isin((2008, 2010, 2012))]
    samp = k.assign(B=0.0, A=0.0, target=0.0, label=False)
    pr = pd.concat([k.assign(model="ref", p=p_ref), k.assign(model="bayes", p=p_prop)])
    return samp, pr


def test_takeover_all_three_pass():
    bt = _bt_takeover(1.04)
    samples, probs = _probs(bt)
    r = takeover(bt, _tscales(bt), samples, probs, "ref")
    assert r["pass_mase"] and r["pass_cov"] and r["pass_brier"] and r["takeover"] is True
    assert r["mase_prop"] / r["mase_ref"] == pytest.approx(1.04, rel=1e-2)
    assert r["origins"] == [2008, 2010, 2012] and r["n_cells"] == 6 and r["n_samples"] == 6
    import json
    json.dumps(r)


def test_takeover_one_fails():
    bt = _bt_takeover(1.06)
    samples, probs = _probs(bt)
    r = takeover(bt, _tscales(bt), samples, probs, "ref")
    assert r["pass_mase"] is False and r["takeover"] is False
    assert r["pass_cov"] and r["pass_brier"]


def test_takeover_brier_fails_blocks():
    bt = _bt_takeover(1.0)
    samples, probs = _probs(bt, p_ref=0.1, p_prop=0.6)
    r = takeover(bt, _tscales(bt), samples, probs, "ref")
    assert r["pass_brier"] is False and r["takeover"] is False


def test_takeover_uses_only_test_origins():
    a = _bt_takeover(1.04)
    b = _bt_takeover(1.04, dev_bad=True)
    sa, pa = _probs(a)
    ra = takeover(a, _tscales(a), sa, pa, "ref")
    rb = takeover(b, _tscales(b), sa, pa, "ref")
    assert ra == rb


def test_takeover_nan_is_false():
    bt = _bt_takeover(1.0)
    samples, probs = _probs(bt)
    probs["p"] = np.nan
    r = takeover(bt, _tscales(bt), samples, probs, "ref")
    assert r["takeover"] is False and r["pass_brier"] is False


def test_write_selection_without_takeover_unchanged(tmp_path):
    p = tmp_path / "s.json"
    write_selection(p, "A", "B", _scores([("A", 1.0, 0.9)]))
    import json
    assert set(json.loads(p.read_text())) == {"best", "second", "h", "scores"}
    assert read_main_model(p) == "A"


def test_write_selection_with_takeover_and_read_main_model(tmp_path):
    p = tmp_path / "s.json"
    write_selection(p, "A", "B", _scores([("A", 1.0, 0.9)]), takeover=dict(takeover=True))
    import json
    d = json.loads(p.read_text())
    assert d["proposed"] == "bayes" and d["main_model"] == "bayes" and d["takeover"] == {"takeover": True}
    assert read_main_model(p) == "bayes"
    write_selection(p, "A", "B", _scores([("A", 1.0, 0.9)]), takeover=dict(takeover=False))
    assert read_main_model(p) == "A"


def test_read_main_model_falls_back_to_best(tmp_path):
    p = tmp_path / "s.json"
    p.write_text('{"best": "X", "second": "Y"}')
    assert read_main_model(p) == "X"
    p.write_text('{"best": "X", "second": "Y", "main_model": "Z"}')
    assert read_main_model(p) == "Z"


# ---- takeover by origin subset and test-only scores (Task 8 fix round 1)

def test_takeover_by_origin_subset_rows_and_decision_row():
    from gbci.evaluate import takeover_by_origin_subset
    bt = _bt_takeover(1.04)
    samples, probs = _probs(bt)
    t = takeover_by_origin_subset(bt, _tscales(bt), samples, probs, "ref")
    # the full test set, each test origin left out, and each test origin alone
    assert list(t.subset) == ["test", "without 2008", "without 2010", "without 2012",
                              "only 2008", "only 2010", "only 2012"]
    assert list(t.role) == ["decision"] + ["post hoc"] * 6
    full = t.iloc[0]
    r = takeover(bt, _tscales(bt), samples, probs, "ref")
    assert full.origins == "2008;2010;2012" and bool(full.takeover) is r["takeover"]
    assert full.mase_prop == pytest.approx(r["mase_prop"]) and full.n_cells == r["n_cells"]
    assert t.set_index("subset").loc["only 2012", "n_cells"] == 2
    assert t.set_index("subset").loc["without 2012", "origins"] == "2008;2010"


def test_scores_on_takeover_cells_uses_shared_test_cells():
    from gbci.evaluate import scores_on_takeover_cells
    bt = _bt_takeover(1.04)
    other = bt[bt.model == "ref"].assign(model="other", y_hat=1.3)
    # "other" also has a cell that ref/bayes lack: it must not be scored
    extra = other[other.origin == 2008].iloc[[0]].assign(unique_id="Z")
    bt2 = pd.concat([bt, other, extra], ignore_index=True)
    s = scores_on_takeover_cells(bt2, _tscales(bt2), ["ref", "other", "bayes"], "ref")
    s = s.set_index("model")
    assert set(s.index) == {"ref", "other", "bayes"} and (s.n == 6).all()
    r = takeover(bt, _tscales(bt), *_probs(bt), "ref")
    assert s.loc["bayes", "mase"] == pytest.approx(r["mase_prop"])
    assert s.loc["ref", "cov95"] == pytest.approx(r["cov95_ref"])
