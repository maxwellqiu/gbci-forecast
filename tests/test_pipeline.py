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
                       "T3_assessment_covid.csv"]:
        assert (d / "tables" / t).exists(), t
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
    for f in ("clean_long.csv", "exclusions.csv", "groups.csv", "imputations.csv"):
        assert (d / f).exists(), f
    long_df = pd.read_csv(d / "clean_long.csv")
    imp = pd.read_csv(d / "imputations.csv")
    assert long_df.unique_id.nunique() == 62
    assert list(imp.columns) == ["unique_id", "ds", "bridge_end"] and len(imp) == 66
    groups = pd.read_csv(d / "groups.csv")
    assert set(groups.code) == set(long_df.unique_id)
    out = capsys.readouterr().out
    assert "66 imputed country-years in 22 countries" in out
