import json

import numpy as np
import pandas as pd
import pytest

from gbci.crossval import (
    assessment_agreement, rank_agreement, rank_table, same_model_comparison,
)
from gbci.pipeline import main

CANDS = ("naive", "drift", "ets")


def _scores(mases, h=10, models=CANDS):
    return pd.DataFrame({"model": list(models), "h": h, "mase": mases})


def test_rank_table_ties():
    rt = rank_table({"who": _scores([1.0, 1.0, 2.0])}, CANDS)
    assert list(rt.columns) == ["dataset", "model", "h", "mase", "rank"]
    assert list(rt["rank"]) == [1.5, 1.5, 3.0]


def test_rank_table_uses_selection_h_and_candidates():
    s = pd.concat([_scores([1.0, 2.0, 3.0], h=1), _scores([3.0, 2.0, 1.0], h=10),
                   _scores([9.0], h=10, models=["hybrid"])])
    rt = rank_table({"who": s}, CANDS, hs={"who": 10})
    assert set(rt.model) == set(CANDS) and (rt.h == 10).all()
    assert rt.set_index("model")["rank"].to_dict() == {"naive": 3.0, "drift": 2.0, "ets": 1.0}


def test_rank_agreement_identical():
    rt = rank_table({"a": _scores([1.0, 2.0, 3.0]), "b": _scores([0.5, 0.6, 0.9])}, CANDS)
    ag = rank_agreement(rt)
    assert len(ag) == 1 and ag.spearman_rho.iloc[0] == pytest.approx(1.0)
    assert ag.n_models.iloc[0] == 3


def test_rank_agreement_too_few_shared():
    rt = rank_table({"a": _scores([1.0, 2.0], models=["naive", "drift"]),
                     "b": _scores([1.0, 2.0], models=["drift", "ets"])}, CANDS)
    ag = rank_agreement(rt)
    assert ag.n_models.iloc[0] == 1 and np.isnan(ag.spearman_rho.iloc[0])


def _t3(ps, ids=None, year=2040):
    ids = ids or [f"C{i}" for i in range(len(ps))]
    return pd.DataFrame({"unique_id": ids, "model": "m", "year": year, "p_on_track": ps})


def test_assessment_agreement_perfect():
    a = _t3([0.1, 0.9, 0.4, 0.7])
    r = assessment_agreement(a, a.copy())
    assert r["n_countries"] == 4 and r["kappa"] == 1.0 and r["frac_same_class"] == 1.0
    assert r["pearson_r"] == pytest.approx(1.0)


def test_assessment_agreement_constant_identical():
    a = _t3([0.9, 0.8, 0.7])
    assert assessment_agreement(a, a.copy())["kappa"] == 1.0


def test_assessment_agreement_disjoint():
    r = assessment_agreement(_t3([0.1, 0.9], ids=["A", "B"]), _t3([0.1, 0.9], ids=["C", "D"]))
    assert r["n_countries"] == 0
    assert np.isnan(r["pearson_r"]) and np.isnan(r["kappa"]) and np.isnan(r["frac_same_class"])


def test_assessment_agreement_drops_nan_and_other_years():
    a = pd.concat([_t3([0.1, np.nan, 0.8]), _t3([0.5, 0.5, 0.5], year=2030)])
    b = _t3([0.2, 0.9, 0.3])
    r = assessment_agreement(a, b)
    assert r["n_countries"] == 2 and r["frac_same_class"] == 0.5


def _make_ds(root, ds, mases, with_t3):
    d = root / ds
    (d / "tables").mkdir(parents=True)
    rows = [dict(model=m, h=h, mase=v) for h in (1, 3) for m, v in zip(CANDS, mases)]
    pd.DataFrame(rows).to_csv(d / "tables" / "T1_scores.csv", index=False)
    (d / "selection.json").write_text(json.dumps({"best": "naive", "second": "drift", "h": 3}))
    if with_t3:
        _t3([0.2, 0.8]).to_csv(d / "tables" / "T3_assessment_main.csv", index=False)


def test_crossdataset_stage_without_gbd(tmp_path, capsys):
    _make_ds(tmp_path, "who", [1.0, 2.0, 3.0], True)
    _make_ds(tmp_path, "eurostat", [1.1, 2.1, 2.9], False)
    main(["crossdataset", "--out", str(tmp_path)])
    c = tmp_path / "cross"
    assert (c / "T6_ranks.csv").exists() and (c / "T6b_rank_agreement.csv").exists()
    assert not (c / "T7_who_vs_gbd.json").exists() and not (c / "F7_who_vs_gbd_p.png").exists()
    assert "GBD outputs are missing" in capsys.readouterr().out
    assert pd.read_csv(c / "T6b_rank_agreement.csv").spearman_rho.iloc[0] == pytest.approx(1.0)
    man = json.loads((c / "manifest.json").read_text())
    assert "crossdataset" in man["stages"] and set(man["snapshots"]) == {"owid", "wb", "eurostat"}


def test_crossdataset_stage_with_gbd(tmp_path):
    for ds in ("who", "gbd", "eurostat"):
        _make_ds(tmp_path, ds, [1.0, 2.0, 3.0], ds != "eurostat")
    main(["crossdataset", "--out", str(tmp_path)])
    r = json.loads((tmp_path / "cross" / "T7_who_vs_gbd.json").read_text())
    assert r["n_countries"] == 2 and r["kappa"] == 1.0
    assert (tmp_path / "cross" / "F7_who_vs_gbd_p.png").exists()


def test_crossdataset_needs_two_datasets(tmp_path, capsys):
    _make_ds(tmp_path, "who", [1.0, 2.0, 3.0], True)
    with pytest.raises(SystemExit) as e:
        main(["crossdataset", "--out", str(tmp_path)])
    assert e.value.code != 0
    assert "at least 2" in capsys.readouterr().err


# ---------------------------------------------------------------- post-hoc same-model T7b

def test_same_model_identical_data(synthetic_long):
    table, assessed = same_model_comparison(
        {"who": synthetic_long, "gbd": synthetic_long.copy()}, ["drift"])
    assert len(table) == 1
    r = table.iloc[0]
    assert r.model == "drift" and r.n_countries == synthetic_long.unique_id.nunique()
    assert r.frac_same_class == 1.0 and r.on_track_who == r.on_track_gbd
    assert np.isnan(r.pearson_r) or r.pearson_r == pytest.approx(1.0)
    assert r.median_ratio_who == pytest.approx(r.median_ratio_gbd)
    assert set(assessed) == {("drift", "who"), ("drift", "gbd")}


def test_same_model_restricts_to_shared_countries(synthetic_long):
    who = synthetic_long[synthetic_long.unique_id.isin(["AAA", "BBB", "CCC"])]
    gbd = synthetic_long[synthetic_long.unique_id.isin(["BBB", "CCC", "DDD"])]
    table, assessed = same_model_comparison({"who": who, "gbd": gbd}, ["drift"])
    assert table.n_countries.iloc[0] == 2
    for df in assessed.values():
        assert set(df.unique_id) == {"BBB", "CCC"}


def test_same_model_dedupes_models(synthetic_long):
    table, _ = same_model_comparison(
        {"who": synthetic_long, "gbd": synthetic_long}, ["drift", "drift", "naive"])
    assert list(table.model) == ["drift", "naive"]


def test_same_model_no_shared_countries(synthetic_long):
    who = synthetic_long[synthetic_long.unique_id == "AAA"]
    gbd = synthetic_long[synthetic_long.unique_id == "BBB"]
    table, assessed = same_model_comparison({"who": who, "gbd": gbd}, ["drift"])
    assert table.n_countries.iloc[0] == 0 and assessed == {}


def test_crossdataset_stage_writes_same_model_table(tmp_path, synthetic_long):
    for ds in ("who", "gbd"):
        _make_ds(tmp_path, ds, [1.0, 2.0, 3.0], True)
        synthetic_long.to_csv(tmp_path / ds / "clean_long.csv", index=False)
    main(["crossdataset", "--out", str(tmp_path)])
    t = pd.read_csv(tmp_path / "cross" / "T7b_same_model.csv")
    assert list(t.model) == ["naive"]  # both selections name naive as best
    assert (tmp_path / "cross" / "T7b_assess_naive_gbd.csv").exists()


def test_crossdataset_stage_same_model_skipped_without_long(tmp_path, capsys):
    for ds in ("who", "gbd"):
        _make_ds(tmp_path, ds, [1.0, 2.0, 3.0], True)
    main(["crossdataset", "--out", str(tmp_path)])
    assert not (tmp_path / "cross" / "T7b_same_model.csv").exists()
    assert "T7b skipped" in capsys.readouterr().out


def test_same_model_bayes_needs_groups(synthetic_long):
    with pytest.raises(ValueError, match="groups"):
        same_model_comparison({"who": synthetic_long, "gbd": synthetic_long}, ["bayes"])


def test_crossdataset_t7b_adds_bayes(tmp_path, synthetic_long, monkeypatch):
    """With bayes in both backtests, T7b = dedupe([who best, gbd best, who main, gbd main,
    "bayes"])."""
    monkeypatch.setenv("GBCI_BAYES_FAST", "1")
    monkeypatch.setenv("GBCI_ALLOW_UNFROZEN", "1")
    groups = pd.DataFrame({"code": ["AAA", "BBB", "CCC", "DDD"], "region": ["R1", "R1", "R2", "R2"],
                           "income": ["High income"] * 4})
    for ds in ("who", "gbd"):
        _make_ds(tmp_path, ds, [1.0, 2.0, 3.0], True)
        d = tmp_path / ds
        synthetic_long.to_csv(d / "clean_long.csv", index=False)
        groups.to_csv(d / "groups.csv", index=False)
        pd.DataFrame({"model": ["naive", "bayes"]}).to_csv(d / "backtest_h10.csv", index=False)
    main(["crossdataset", "--out", str(tmp_path)])
    c = tmp_path / "cross"
    t = pd.read_csv(c / "T7b_same_model.csv")
    assert list(t.model) == ["naive", "bayes"]
    b = pd.read_csv(c / "T7b_assess_bayes_who.csv")
    assert set(b.model) == {"bayes"} and set(b.year) == {2030, 2040}
    assert set(pd.read_csv(c / "bayes_diagnostics_cross.csv").analysis) == {"T7b who", "T7b gbd"}


def test_crossdataset_t7_keeps_preregistered_after_takeover(tmp_path, synthetic_long):
    """T7 compares WHO's pre-registered best with GBD's main assessment even when WHO's main
    model changed (takeover); T7b keeps the pre-registered models and adds the new main.
    Stale T7b_assess files from earlier runs are removed."""
    ids = sorted(synthetic_long.unique_id.unique())
    for ds in ("who", "gbd"):
        _make_ds(tmp_path, ds, [1.0, 2.0, 3.0], False)
        synthetic_long.to_csv(tmp_path / ds / "clean_long.csv", index=False)
    t = tmp_path / "who" / "tables"
    pre = pd.DataFrame({"unique_id": ids, "model": "naive", "year": 2040,
                        "p_on_track": [0.9, 0.1, 0.9, 0.1]})
    pre.to_csv(t / "T3_assessment_preregistered.csv", index=False)
    pre.assign(model="drift", p_on_track=[0.1, 0.9, 0.1, 0.9]).to_csv(
        t / "T3_assessment_main.csv", index=False)
    sel = json.loads((tmp_path / "who" / "selection.json").read_text())
    sel["main_model"] = "drift"
    (tmp_path / "who" / "selection.json").write_text(json.dumps(sel))
    pre.to_csv(tmp_path / "gbd" / "tables" / "T3_assessment_main.csv", index=False)
    (tmp_path / "cross").mkdir()
    (tmp_path / "cross" / "T7b_assess_stale_who.csv").write_text("x\n")
    main(["crossdataset", "--out", str(tmp_path)])
    c = tmp_path / "cross"
    r = json.loads((c / "T7_who_vs_gbd.json").read_text())
    assert r["kappa"] == 1.0 and r["frac_same_class"] == 1.0  # preregistered, not main
    assert r["model_who"] == "naive" and r["model_gbd"] == "naive"
    assert list(pd.read_csv(c / "T7b_same_model.csv").model) == ["naive", "drift"]
    assert not (c / "T7b_assess_stale_who.csv").exists()
    assert (c / "T7b_assess_drift_gbd.csv").exists() and (c / "T7b_assess_naive_who.csv").exists()


def test_crossdataset_t7_needs_preregistered_assessment(tmp_path, capsys):
    for ds in ("who", "gbd"):
        _make_ds(tmp_path, ds, [1.0, 2.0, 3.0], True)
    sel = json.loads((tmp_path / "who" / "selection.json").read_text())
    sel["main_model"] = "drift"  # takeover, but no T3_assessment_preregistered.csv
    (tmp_path / "who" / "selection.json").write_text(json.dumps(sel))
    main(["crossdataset", "--out", str(tmp_path)])
    assert not (tmp_path / "cross" / "T7_who_vs_gbd.json").exists()
    assert "T7/F7 skipped" in capsys.readouterr().out
