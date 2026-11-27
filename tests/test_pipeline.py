import json
from pathlib import Path

import pandas as pd
import pytest

from gbci.pipeline import main

TABLES = ["T1_scores.csv", "T2_dm.csv"]
FIGURES = ["F1_trajectories.png", "F2_mase_by_h.png", "F3_coverage.png",
           "F4_prob_by_group.png", "F5_fan_charts.png", "F6_sensitivity.png"]
STAGES = ["backtest", "evaluate", "project", "report"]


def _run(tmp_path, dataset, long_df):
    d = tmp_path / dataset
    d.mkdir()
    long_df.to_csv(d / "clean_long.csv", index=False)
    for stage in STAGES:
        main([stage, "--dataset", dataset, "--out", str(tmp_path), "--models", "naive,drift"])
    return d


def test_pipeline_smoke(tmp_path, synthetic_long):
    d = _run(tmp_path, "who", synthetic_long)
    assert (d / "backtest_h10.csv").exists()
    for t in TABLES + ["T3_assessment_main.csv", "T3_assessment_second_best.csv",
                       "T3_assessment_pre2020.csv", "T3_assessment_covid_interp.csv",
                       "T3b_sensitivity_agreement.csv"]:
        assert (d / "tables" / t).exists(), t
    assert not (d / "tables" / "T3_assessment_covid.csv").exists()
    assert not (d / "tables" / "T3_assessment_nofill.csv").exists()  # no clean_long_nofill.csv
    for f in FIGURES:
        assert (d / "figures" / f).exists(), f
    sel = json.loads((d / "selection.json").read_text())
    assert {sel["best"], sel["second"]} == {"naive", "drift"} and sel["h"] == 10
    t1 = pd.read_csv(d / "tables" / "T1_scores.csv")
    assert sorted(t1.h.unique()) == [1, 5, 10]
    assert set(t1.model) == {"naive", "drift"}
    t2 = pd.read_csv(d / "tables" / "T2_dm.csv")
    assert (t2.model != t2.reference).all() and sorted(t2.h.unique()) == [1, 5, 10]
    assert "mean_loss_diff_model_minus_ref" in t2.columns and "mean_d" not in t2.columns
    assert "p_t_holm" in t2.columns
    ok = t2.dropna(subset=["p_t"])
    assert ((ok.p_t_holm >= ok.p_t - 1e-12) & (ok.p_t_holm <= 1)).all()
    pairs = set(zip(t2.model, t2.reference))
    assert not any((b, a) in pairs for a, b in pairs)  # no mirrored duplicates
    bt = pd.read_csv(d / "backtest_h10.csv")
    assert "ensemble" not in set(bt.model)  # members not all in the model set


def test_pipeline_eurostat_profile(tmp_path, synthetic_long, capsys):
    d = _run(tmp_path, "eurostat", synthetic_long)
    assert (d / "backtest_h3.csv").exists()
    assert json.loads((d / "selection.json").read_text())["h"] == 3
    assert sorted(pd.read_csv(d / "tables" / "T1_scores.csv").h.unique()) == [1, 2, 3]
    assert not (d / "tables" / "T3_assessment_main.csv").exists()
    assert not (d / "backtest_h15.csv").exists()
    assert (d / "figures" / "F2_mase_by_h.png").exists()
    assert not (d / "figures" / "F5_fan_charts.png").exists()
    assert "skip" in capsys.readouterr().out.lower()


def test_project_requires_selection(tmp_path, synthetic_long, capsys):
    d = tmp_path / "who"
    d.mkdir()
    synthetic_long.to_csv(d / "clean_long.csv", index=False)
    with pytest.raises(SystemExit) as e:
        main(["project", "--out", str(tmp_path), "--models", "naive,drift"])
    assert e.value.code != 0
    assert "selection.json" in capsys.readouterr().err


def test_data_gbd_missing_file(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as e:
        main(["data", "--dataset", "gbd", "--out", str(tmp_path)])
    assert e.value.code != 0
    err = capsys.readouterr().err
    assert "gbd2023_breast_female_asr.csv" in err and "Traceback" not in err


def test_unknown_model_rejected(tmp_path, capsys):
    with pytest.raises(SystemExit) as e:
        main(["backtest", "--out", str(tmp_path), "--models", "naive,bogus"])
    assert e.value.code != 0
    assert "bogus" in capsys.readouterr().err


def test_subset_without_out_warns(tmp_path, monkeypatch, synthetic_long, capsys):
    monkeypatch.chdir(tmp_path)
    d = tmp_path / "outputs" / "who"
    d.mkdir(parents=True)
    synthetic_long.to_csv(d / "clean_long.csv", index=False)
    main(["backtest", "--models", "naive,drift"])
    out = capsys.readouterr().out
    assert "warning" in out.lower() and "overwrit" in out.lower()


REPO = Path(__file__).resolve().parents[1]


def test_data_stage_writes_outputs(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(REPO)  # the committed snapshots live under data/raw/
    main(["data", "--dataset", "who", "--out", str(tmp_path)])
    d = tmp_path / "who"
    for f in ("clean_long.csv", "clean_long_nofill.csv", "exclusions.csv", "groups.csv",
              "imputations.csv"):
        assert (d / f).exists(), f
    long_df = pd.read_csv(d / "clean_long.csv")
    imp = pd.read_csv(d / "imputations.csv")
    assert long_df.unique_id.nunique() == 62
    assert list(imp.columns) == ["unique_id", "ds", "bridge_end"] and len(imp) == 66
    groups = pd.read_csv(d / "groups.csv")
    assert set(groups.code) == set(long_df.unique_id)
    out = capsys.readouterr().out
    assert "66 imputed country-years in 22 countries" in out


def test_stages_write_manifest(tmp_path, monkeypatch):
    import hashlib

    from gbci.config import SNAPSHOTS
    monkeypatch.chdir(REPO)
    main(["data", "--dataset", "who", "--out", str(tmp_path)])
    main(["backtest", "--dataset", "who", "--out", str(tmp_path), "--models", "naive,drift"])
    man = json.loads((tmp_path / "who" / "manifest.json").read_text())
    assert set(man["stages"]) == {"data", "backtest"}
    assert man["git_sha"] and isinstance(man["git_sha"], str)
    assert man["python"].startswith("3.")
    assert set(man["packages"]) >= {"pandas", "numpy", "statsforecast", "mlforecast",
                                     "lightgbm", "torch"}
    snaps = man["snapshots"]
    assert set(snaps) == {"owid", "wb"}
    for key in ("owid", "wb"):
        p = REPO / snaps[key]["path"]
        assert p.name == SNAPSHOTS[key]
        assert snaps[key]["sha256"] == hashlib.sha256(p.read_bytes()).hexdigest()


def _fake_downloads(monkeypatch):
    payload = json.dumps([{"pages": 1, "total": 0}, []]).encode()
    fake = lambda url: payload if "worldbank" in url else b"new"  # noqa: E731
    monkeypatch.setattr("gbci.data._download", fake)
    monkeypatch.setattr("gbci.sources._download", fake)


def test_refresh_writes_new_dated_file_and_keeps_pinned(tmp_path, monkeypatch, capsys):
    import shutil

    from gbci.config import SNAPSHOTS
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    for name in SNAPSHOTS.values():
        shutil.copy(REPO / "data" / "raw" / name, raw / name)
    monkeypatch.chdir(tmp_path)
    _fake_downloads(monkeypatch)
    monkeypatch.setattr("gbci.pipeline._today", lambda: "2099-01-01")
    main(["data", "--dataset", "who", "--refresh", "--out", str(tmp_path / "out")])
    assert (raw / "owid_breast_2099-01-01.csv").read_bytes() == b"new"
    assert (raw / "wb_countries_2099-01-01.json").exists()
    out = capsys.readouterr().out
    assert "config.SNAPSHOTS" in out
    assert pd.read_csv(tmp_path / "out" / "who" / "clean_long.csv").unique_id.nunique() == 62


def test_refresh_refuses_to_overwrite(tmp_path, monkeypatch, capsys):
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    (raw / "owid_breast_2099-01-01.csv").write_bytes(b"old")
    monkeypatch.chdir(tmp_path)
    _fake_downloads(monkeypatch)
    monkeypatch.setattr("gbci.pipeline._today", lambda: "2099-01-01")
    with pytest.raises(SystemExit) as e:
        main(["data", "--dataset", "who", "--refresh", "--out", str(tmp_path / "out")])
    assert e.value.code != 0
    assert "exists" in capsys.readouterr().err
    assert (raw / "owid_breast_2099-01-01.csv").read_bytes() == b"old"
    assert not (raw / "wb_countries_2099-01-01.json").exists()


def test_project_nofill_assessment(tmp_path, synthetic_long):
    d = tmp_path / "who"
    d.mkdir()
    synthetic_long.to_csv(d / "clean_long.csv", index=False)
    synthetic_long[synthetic_long.unique_id != "CCC"].to_csv(d / "clean_long_nofill.csv", index=False)
    for stage in STAGES:
        main([stage, "--dataset", "who", "--out", str(tmp_path), "--models", "naive,drift"])
    sel = json.loads((d / "selection.json").read_text())
    nf = pd.read_csv(d / "tables" / "T3_assessment_nofill.csv")
    assert set(nf.unique_id) == {"AAA", "BBB", "DDD"} and set(nf.model) == {sel["best"]}
    agree = pd.read_csv(d / "tables" / "T3b_sensitivity_agreement.csv")
    assert set(agree.analysis) == {"second_best", "pre2020", "covid_interp", "nofill"}
    assert set(agree.year) == {2030, 2040}


def test_t2_includes_hybrid_when_backtested(tmp_path, synthetic_long):
    d = tmp_path / "who"
    d.mkdir()
    synthetic_long.to_csv(d / "clean_long.csv", index=False)
    main(["backtest", "--dataset", "who", "--out", str(tmp_path), "--models", "naive,drift"])
    bt = pd.read_csv(d / "backtest_h10.csv")
    hyb = bt[bt.model == "naive"].assign(model="hybrid", y_hat=lambda x: x.y_hat + 0.01,
                                         lo80=float("nan"), hi80=float("nan"),
                                         lo95=float("nan"), hi95=float("nan"))
    pd.concat([bt, hyb]).to_csv(d / "backtest_h10.csv", index=False)
    main(["evaluate", "--dataset", "who", "--out", str(tmp_path), "--models", "naive,drift,hybrid"])
    sel = json.loads((d / "selection.json").read_text())
    assert "hybrid" not in (sel["best"], sel["second"])
    t2 = pd.read_csv(d / "tables" / "T2_dm.csv")
    assert "hybrid" in set(t2.model) and "hybrid" not in set(t2.reference)
