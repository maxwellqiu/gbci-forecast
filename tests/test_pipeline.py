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


# ---------------------------------------------------------------- bayes integration (Task 6)

import shutil
import subprocess
import sys

from gbci.config import DEV_ORIGINS, PROFILES

GROUPS = pd.DataFrame({"code": ["AAA", "BBB", "CCC", "DDD"], "region": ["R1", "R1", "R2", "R2"],
                       "income": ["High income"] * 4})


def _seed_dir(root, dataset, long_df, nofill=False):
    d = root / dataset
    d.mkdir(parents=True)
    long_df.to_csv(d / "clean_long.csv", index=False)
    GROUPS.to_csv(d / "groups.csv", index=False)
    if nofill:
        long_df[long_df.unique_id != "CCC"].to_csv(d / "clean_long_nofill.csv", index=False)
    return d


def _stages(root, dataset, models, stages=STAGES):
    for stage in stages:
        main([stage, "--dataset", dataset, "--out", str(root), "--models", models])


def _set_main_model(d, model):
    p = d / "selection.json"
    sel = json.loads(p.read_text())
    sel["main_model"] = model
    p.write_text(json.dumps(sel, indent=2))


@pytest.fixture(scope="module")
def bayes_runs(tmp_path_factory, synthetic_long_module):
    """who run with bayes (``a``), the same run without bayes (``b``), and ``c`` = ``a`` with
    the takeover forced (selection main_model = bayes) before the project stage."""
    long_df = synthetic_long_module
    root = tmp_path_factory.mktemp("bayes_runs")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("GBCI_BAYES_FAST", "1")
        mp.setenv("GBCI_ALLOW_UNFROZEN", "1")
        ra, rb, rc = root / "a", root / "b", root / "c"
        a = _seed_dir(ra, "who", long_df, nofill=True)
        b = _seed_dir(rb, "who", long_df, nofill=True)
        _stages(ra, "who", "naive,drift,bayes", ["backtest", "evaluate"])
        shutil.copytree(ra, rc)
        c = rc / "who"
        _set_main_model(a, json.loads((a / "selection.json").read_text())["best"])
        _set_main_model(c, "bayes")
        _stages(ra, "who", "naive,drift,bayes", ["project", "report"])
        _stages(rc, "who", "naive,drift,bayes", ["project", "report"])
        _stages(rb, "who", "naive,drift")
    return dict(a=a, b=b, c=c, root=root)


def test_pipeline_smoke_with_bayes(bayes_runs):
    d = bayes_runs["a"]
    bt = pd.read_csv(d / "backtest_h10.csv")
    assert "bayes" in set(bt.model) and set(bt[bt.model == "bayes"].origin) == set(PROFILES["who"].origins)
    if (d / "backtest_h15.csv").exists():
        assert "bayes" not in set(pd.read_csv(d / "backtest_h15.csv").model)
    probs = pd.read_csv(d / "retro_probs.csv")
    assert {"naive", "drift", "bayes"} <= set(probs.model) and probs.p.between(0, 1).all()
    diag = pd.read_csv(d / "bayes_diagnostics.csv")
    assert {"param", "rhat", "ess", "n_divergent", "origin"} <= set(diag.columns)
    assert set(diag.origin) == set(PROFILES["who"].origins)
    t = d / "tables"
    t1b = pd.read_csv(t / "T1b_scores_with_bayes.csv")
    assert set(t1b.model) == {"naive", "drift", "bayes"} and sorted(t1b.h.unique()) == [1, 5, 10]
    t2b = pd.read_csv(t / "T2b_dm_bayes.csv")
    assert (t2b.model == "bayes").all() and sorted(t2b.h.unique()) == [1, 5, 10]
    assert set(t2b.loss) == {"squared", "absolute"} and "p_t_holm" in t2b.columns
    assert "bayes" not in set(pd.read_csv(t / "T2_dm.csv").model)
    t9 = pd.read_csv(t / "T9_retro_scores.csv")
    assert set(t9.split) == {"dev", "test", "all"} and {"naive", "drift", "bayes"} <= set(t9.model)
    t9b = pd.read_csv(t / "T9b_retro_calibration.csv")
    assert {"model", "bin", "n", "mean_p", "frac_pos"} <= set(t9b.columns)
    sel = json.loads((d / "selection.json").read_text())
    tk = sel["takeover"]
    assert sel["proposed"] == "bayes" and tk["reference"] == sel["best"]
    assert tk["origins"] == [2008, 2010, 2012]
    assert {"pass_mase", "pass_cov", "pass_brier", "takeover"} <= set(tk)
    t3b = pd.read_csv(t / "T3_assessment_bayes.csv")
    assert set(t3b.model) == {"bayes"} and set(t3b.year) == {2030, 2040}
    assert {"max_rhat", "bayes_converged"} <= set(t3b.columns)
    assert not (t / "T3_bayes_seed_sensitivity.csv").exists()  # only when bayes is the main model
    t1t = pd.read_csv(t / "T1b_scores_test.csv")
    assert set(t1t.model) == {"naive", "drift", "bayes"} and (t1t.h == 10).all()
    r = t1t.set_index("model")
    assert r.loc["bayes", "mase"] == pytest.approx(tk["mase_prop"])
    assert r.loc[sel["best"], "cov95"] == pytest.approx(tk["cov95_ref"], nan_ok=True)
    assert (r.n == tk["n_cells"]).all()
    sub = pd.read_csv(t / "T1b_takeover_by_origin_subset.csv")
    assert sub.subset.iloc[0] == "test" and sub.role.iloc[0] == "decision"
    assert bool(sub.takeover.iloc[0]) is tk["takeover"] and (sub.role.iloc[1:] == "post hoc").all()
    agree = pd.read_csv(t / "T3b_sensitivity_agreement.csv")
    assert "bayes" in set(agree.analysis)
    t8 = pd.read_csv(t / "T8_required_decline.csv", dtype={"unique_id": str})
    assert set(t8.unique_id) == {"AAA", "BBB", "CCC", "DDD"}
    pd_diag = pd.read_csv(d / "bayes_diagnostics_project.csv")
    assert set(pd_diag.analysis) == {"bayes"}
    proj = pd.read_csv(d / "projection_main.csv")
    assert set(proj.model) == {sel["best"]}
    for f in ("F8_required_vs_recent.png", "F9_retro_calibration.png"):
        assert (d / "figures" / f).exists(), f


def test_t1_unchanged_when_bayes_present(bayes_runs):
    a, b = bayes_runs["a"], bayes_runs["b"]
    for f in ("tables/T1_scores.csv", "tables/T2_dm.csv", "tables/scores_by_h.csv",
              "tables/T3_assessment_main.csv", "projection_main.csv"):
        pd.testing.assert_frame_equal(pd.read_csv(a / f), pd.read_csv(b / f), check_exact=True)
    bta = pd.read_csv(a / "backtest_h10.csv")
    pd.testing.assert_frame_equal(bta[bta.model != "bayes"].reset_index(drop=True),
                                  pd.read_csv(b / "backtest_h10.csv"), check_exact=True)
    sa, sb = (json.loads((x / "selection.json").read_text()) for x in (a, b))
    assert (sa["best"], sa["second"], sa["scores"]) == (sb["best"], sb["second"], sb["scores"])
    assert not {"takeover", "proposed", "main_model"} & set(sb)  # no bayes -> no takeover keys
    ag_a = pd.read_csv(a / "tables" / "T3b_sensitivity_agreement.csv")
    ag_b = pd.read_csv(b / "tables" / "T3b_sensitivity_agreement.csv")
    pd.testing.assert_frame_equal(ag_a[ag_a.analysis != "bayes"].reset_index(drop=True), ag_b)
    assert not (b / "bayes_diagnostics.csv").exists()
    assert not (b / "tables" / "T3_assessment_bayes.csv").exists()
    # the reproduction check agrees: b plays the old archive, a the new run
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "check_reproduction.py"),
                        str(bayes_runs["root"] / "b"), str(bayes_runs["root"] / "a")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_project_with_bayes_as_main_model(bayes_runs):
    c, a = bayes_runs["c"], bayes_runs["a"]
    t = c / "tables"
    sel = json.loads((c / "selection.json").read_text())
    for name in ("main", "pre2020", "covid_interp", "nofill"):
        assert set(pd.read_csv(t / f"T3_assessment_{name}.csv").model) == {"bayes"}, name
    assert set(pd.read_csv(t / "T3_assessment_preregistered.csv").model) == {sel["best"]}
    assert set(pd.read_csv(t / "T3_assessment_second_best.csv").model) == {sel["second"]}
    assert not (t / "T3_assessment_bayes.csv").exists()
    agree = pd.read_csv(t / "T3b_sensitivity_agreement.csv")
    assert "preregistered" in set(agree.analysis) and "bayes" not in set(agree.analysis)
    assert set(pd.read_csv(c / "projection_main.csv").model) == {"bayes"}
    t8c = pd.read_csv(t / "T8_required_decline.csv")
    t8a = pd.read_csv(a / "tables" / "T8_required_decline.csv")
    assert list(t8c.columns) == list(t8a.columns) and len(t8c) == len(t8a)
    diag = pd.read_csv(c / "bayes_diagnostics_project.csv")
    assert set(diag.analysis) == {"main", "pre2020", "covid_interp", "nofill", "seed1", "seed2"}
    m = pd.read_csv(t / "T3_assessment_main.csv")
    assert {"max_rhat", "bayes_converged"} <= set(m.columns)
    seeds = pd.read_csv(t / "T3_bayes_seed_sensitivity.csv")
    assert set(seeds.seed) == {42, 1, 2}
    s42 = seeds[seeds.seed == 42].set_index(["unique_id", "year"]).p_on_track.sort_index()
    pd.testing.assert_series_equal(s42, m.set_index(["unique_id", "year"]).p_on_track.sort_index(),
                                   check_names=False)
    counts = pd.read_csv(t / "T3_bayes_seed_sensitivity_counts.csv")
    assert set(counts.seed) == {42, 1, 2} and set(counts.year) == {2030, 2040}


def test_unfrozen_guard(tmp_path, synthetic_long, monkeypatch, capsys):
    import gbci.pipeline as P
    monkeypatch.delenv("GBCI_ALLOW_UNFROZEN", raising=False)
    monkeypatch.setattr(P, "_git_freeze_available", lambda tag=P.FREEZE_TAG: True)
    monkeypatch.setattr(P, "_is_frozen", lambda tag=P.FREEZE_TAG: False)
    d = _seed_dir(tmp_path, "who", synthetic_long)
    with pytest.raises(SystemExit) as e:
        main(["backtest", "--out", str(tmp_path), "--models", "naive,bayes"])
    assert e.value.code != 0
    assert "bayes-frozen" in capsys.readouterr().err
    assert not (d / "backtest_h10.csv").exists()  # refused before any model ran


def test_is_frozen_checks_git_ancestry():
    from gbci.pipeline import _is_frozen
    assert not _is_frozen("no-such-tag-for-gbci-tests")
    assert _is_frozen("HEAD")


def _git(repo, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
                   cwd=repo, check=True, capture_output=True)


def test_frozen_files_clean_in_temp_repo(tmp_path, monkeypatch):
    """The frozen files must equal their content at the tag and have no uncommitted change."""
    import gbci.pipeline as P
    repo = tmp_path / "repo"
    (repo / "src" / "gbci" / "models").mkdir(parents=True)
    files = {f: repo / f for f in P.FROZEN_FILES}
    for f, p in files.items():
        p.write_text(f"# {f} v1\n")
    (repo / "other.py").write_text("x = 1\n")
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "v1")
    monkeypatch.setattr(P, "REPO", repo)
    assert not P._frozen_files_clean()  # no tag yet
    _git(repo, "tag", P.FREEZE_TAG)
    assert P._frozen_files_clean() and P._is_frozen()
    (repo / "other.py").write_text("x = 2\n")  # other files may change
    assert P._frozen_files_clean()
    cfg = files["src/gbci/config.py"]
    cfg.write_text("# changed\n")  # uncommitted change to a frozen file
    assert not P._frozen_files_clean()
    _git(repo, "commit", "-qam", "change config")  # committed, but differs from the tag
    assert P._is_frozen() and not P._frozen_files_clean()
    cfg.write_text("# src/gbci/config.py v1\n")
    _git(repo, "commit", "-qam", "revert config")  # back to the tag's content
    assert P._frozen_files_clean()
    _git(repo, "add", "other.py")  # staged change elsewhere is fine
    files["src/gbci/models/bayes.py"].write_text("# edited\n")
    _git(repo, "add", "src/gbci/models/bayes.py")  # staged change to a frozen file is not
    assert not P._frozen_files_clean()


def test_guard_requires_frozen_files(tmp_path, synthetic_long, monkeypatch, capsys):
    import gbci.pipeline as P
    monkeypatch.delenv("GBCI_ALLOW_UNFROZEN", raising=False)
    monkeypatch.setattr(P, "_git_freeze_available", lambda tag=P.FREEZE_TAG: True)
    monkeypatch.setattr(P, "_is_frozen", lambda tag=P.FREEZE_TAG: True)
    monkeypatch.setattr(P, "_frozen_files_clean", lambda tag=P.FREEZE_TAG: False)
    d = _seed_dir(tmp_path, "who", synthetic_long)
    with pytest.raises(SystemExit) as e:
        main(["backtest", "--out", str(tmp_path), "--models", "naive,bayes"])
    assert e.value.code != 0
    err = capsys.readouterr().err
    assert "bayes-frozen" in err and "models/bayes.py" in err
    assert not (d / "backtest_h10.csv").exists()  # refused before any model ran


def test_require_frozen_returns_freeze_state(monkeypatch):
    import gbci.pipeline as P
    monkeypatch.setattr(P, "_git_freeze_available", lambda tag=P.FREEZE_TAG: True)
    monkeypatch.setattr(P, "_is_frozen", lambda tag=P.FREEZE_TAG: True)
    monkeypatch.setattr(P, "_frozen_files_clean", lambda tag=P.FREEZE_TAG: True)
    monkeypatch.delenv("GBCI_ALLOW_UNFROZEN", raising=False)
    from gbci.config import BAYES
    monkeypatch.delenv("GBCI_BAYES_FAST", raising=False)
    assert P.require_frozen("x") == {"method": "git", "tag_ancestor": True, "override": False,
                                     "frozen_files_clean": True, "fast": False,
                                     "bayes_settings": BAYES}
    monkeypatch.setattr(P, "_git_freeze_available", lambda tag=P.FREEZE_TAG: True)
    monkeypatch.setattr(P, "_is_frozen", lambda tag=P.FREEZE_TAG: False)
    monkeypatch.setattr(P, "_frozen_files_clean", lambda tag=P.FREEZE_TAG: False)
    with pytest.raises(P.PipelineError):
        P.require_frozen("x")
    monkeypatch.setenv("GBCI_ALLOW_UNFROZEN", "1")
    st = P.require_frozen("x")
    assert (st["tag_ancestor"], st["override"], st["frozen_files_clean"]) == (False, True, False)


def test_manifest_records_bayes_freeze(bayes_runs):
    """Every stage that fits bayes records the freeze state; other stages and runs do not."""
    man = json.loads((bayes_runs["a"] / "manifest.json").read_text())["stages"]
    for stage in ("backtest", "project"):
        fz = man[stage]["bayes_freeze"]
        assert set(fz) == {"method", "tag_ancestor", "override", "frozen_files_clean", "fast",
                           "bayes_settings"}, stage
        assert fz["override"] is True and fz["fast"] is True  # the fixture's test settings
        assert fz["bayes_settings"]["num_chains"] == 1
    for stage in ("evaluate", "report"):
        assert "bayes_freeze" not in man[stage], stage
    man_b = json.loads((bayes_runs["b"] / "manifest.json").read_text())["stages"]
    assert set(man_b) == set(STAGES) and not any("bayes_freeze" in s for s in man_b.values())


def _copy_run(src, dst):
    shutil.copytree(src, dst)
    shutil.rmtree(dst / "tables")
    for f in ("projection_main.csv", "bayes_diagnostics_project.csv"):
        (dst / f).unlink(missing_ok=True)
    return dst


def test_evaluate_and_project_without_bayes_in_models(bayes_runs, tmp_path, monkeypatch):
    """A backtest with bayes rows, evaluated and projected with --models excluding bayes,
    gives the no-bayes results (and keeps the stored bayes probabilities)."""
    import gbci.pipeline as P
    monkeypatch.delenv("GBCI_ALLOW_UNFROZEN", raising=False)
    monkeypatch.setattr(P, "_git_freeze_available", lambda tag=P.FREEZE_TAG: True)
    monkeypatch.setattr(P, "_is_frozen", lambda tag=P.FREEZE_TAG: False)  # must not be needed
    b = bayes_runs["b"]
    d = _copy_run(bayes_runs["a"], tmp_path / "who")
    (d / "selection.json").unlink()
    stored = pd.read_csv(d / "retro_probs.csv")
    _stages(tmp_path, "who", "naive,drift", ["evaluate", "project"])
    sa, sb = (json.loads((x / "selection.json").read_text()) for x in (d, b))
    assert sa == sb and not {"takeover", "proposed", "main_model"} & set(sa)
    for f in ("T1_scores.csv", "T2_dm.csv", "scores_by_h.csv", "T9_retro_scores.csv",
              "T3_assessment_main.csv", "T3b_sensitivity_agreement.csv"):
        pd.testing.assert_frame_equal(pd.read_csv(d / "tables" / f),
                                      pd.read_csv(b / "tables" / f), check_exact=True)
    for f in ("T1b_scores_with_bayes.csv", "T2b_dm_bayes.csv", "T3_assessment_bayes.csv"):
        assert not (d / "tables" / f).exists(), f
    assert not (d / "bayes_diagnostics_project.csv").exists()
    probs = pd.read_csv(d / "retro_probs.csv")
    pd.testing.assert_frame_equal(probs[probs.model == "bayes"].reset_index(drop=True),
                                  stored[stored.model == "bayes"].reset_index(drop=True))
    man = json.loads((d / "manifest.json").read_text())["stages"]
    assert "bayes_freeze" not in man["project"]


def test_project_without_bayes_ignores_bayes_main_model(bayes_runs, tmp_path, monkeypatch,
                                                        capsys):
    import gbci.pipeline as P
    monkeypatch.delenv("GBCI_ALLOW_UNFROZEN", raising=False)
    monkeypatch.setattr(P, "_git_freeze_available", lambda tag=P.FREEZE_TAG: True)
    monkeypatch.setattr(P, "_is_frozen", lambda tag=P.FREEZE_TAG: False)  # must not be needed
    b = bayes_runs["b"]
    d = _copy_run(bayes_runs["c"], tmp_path / "who")
    assert json.loads((d / "selection.json").read_text())["main_model"] == "bayes"
    _stages(tmp_path, "who", "naive,drift", ["project"])
    for f in ("T3_assessment_main.csv", "T3b_sensitivity_agreement.csv"):
        pd.testing.assert_frame_equal(pd.read_csv(d / "tables" / f),
                                      pd.read_csv(b / "tables" / f), check_exact=True)
    pd.testing.assert_frame_equal(pd.read_csv(d / "projection_main.csv"),
                                  pd.read_csv(b / "projection_main.csv"), check_exact=True)
    assert not (d / "tables" / "T3_assessment_preregistered.csv").exists()
    assert not (d / "bayes_diagnostics_project.csv").exists()
    assert "bayes" in capsys.readouterr().out


def test_bayes_dev_origins(tmp_path, synthetic_long, monkeypatch):
    import gbci.pipeline as P
    monkeypatch.setenv("GBCI_BAYES_FAST", "1")
    monkeypatch.delenv("GBCI_ALLOW_UNFROZEN", raising=False)
    monkeypatch.setattr(P, "_git_freeze_available", lambda tag=P.FREEZE_TAG: True)
    monkeypatch.setattr(P, "_is_frozen", lambda tag=P.FREEZE_TAG: False)  # dev needs no tag
    d = _seed_dir(tmp_path, "who", synthetic_long)
    main(["backtest", "--out", str(tmp_path), "--bayes-origins", "dev"])  # all models requested
    dev = d / "bayes_dev"
    bt = pd.read_csv(dev / "backtest_h10.csv")
    assert set(bt.model) == {"bayes"} and set(bt.origin) == set(DEV_ORIGINS)
    assert set(pd.read_csv(dev / "retro_probs.csv").origin) <= set(DEV_ORIGINS)
    assert set(pd.read_csv(dev / "bayes_diagnostics.csv").origin) == set(DEV_ORIGINS)
    assert not (d / "backtest_h10.csv").exists() and not (d / "backtest_h15.csv").exists()
    fz = json.loads((d / "manifest.json").read_text())["stages"]["backtest"]["bayes_freeze"]
    assert fz["tag_ancestor"] is False and fz["override"] is False


def test_bayes_dev_origins_only_for_backtest(tmp_path, synthetic_long, capsys):
    _seed_dir(tmp_path, "who", synthetic_long)
    with pytest.raises(SystemExit) as e:
        main(["evaluate", "--out", str(tmp_path), "--bayes-origins", "dev"])
    assert e.value.code != 0 and "--bayes-origins dev" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["backtest", "--out", str(tmp_path), "--bayes-origins", "dev", "--models", "naive"])
    with pytest.raises(SystemExit):
        main(["backtest", "--dataset", "gbd", "--out", str(tmp_path), "--bayes-origins", "dev"])
    assert "WHO origins" in capsys.readouterr().err


def test_eurostat_with_bayes_skips_retro(tmp_path, synthetic_long, monkeypatch, capsys):
    monkeypatch.setenv("GBCI_BAYES_FAST", "1")
    monkeypatch.setenv("GBCI_ALLOW_UNFROZEN", "1")
    d = _seed_dir(tmp_path, "eurostat", synthetic_long)
    _stages(tmp_path, "eurostat", "naive,drift,bayes", ["backtest", "evaluate"])
    assert "bayes" in set(pd.read_csv(d / "backtest_h3.csv").model)
    assert (d / "bayes_diagnostics.csv").exists()
    assert not (d / "retro_probs.csv").exists()
    assert not (d / "tables" / "T9_retro_scores.csv").exists()
    assert "bayes" in set(pd.read_csv(d / "tables" / "T1b_scores_with_bayes.csv").model)
    sel = json.loads((d / "selection.json").read_text())
    assert not {"takeover", "proposed", "main_model"} & set(sel)  # takeover is who-only
    assert "retro" in capsys.readouterr().out.lower()


def test_model_set_includes_bayes():
    from gbci.pipeline import model_set
    assert "bayes" in model_set(PROFILES["who"])
    eu = model_set(PROFILES["eurostat"])
    assert "bayes" in eu and not {"hybrid", "mlp"} & set(eu)
    assert model_set(PROFILES["who"], ["naive", "drift"]) == ("naive", "drift")


def test_retro_splits():
    from gbci.pipeline import retro_splits
    assert retro_splits(PROFILES["who"]) == {"dev": (2004, 2006), "test": (2008, 2010, 2012),
                                             "all": PROFILES["who"].origins}
    assert retro_splits(PROFILES["gbd"]) == {"all": PROFILES["gbd"].origins}
    assert retro_splits(PROFILES["eurostat"]) is None


# ---------------------------------------------------------------- reproduction check

def _repro_dir(root):
    d = root / "who"
    (d / "tables").mkdir(parents=True)
    rows = []
    for m in ("naive", "mlp", "bayes"):
        for h in (1, 2):
            rows.append(dict(unique_id="AAA", origin=2004, ds=2004 + h, h=h, model=m,
                             y_hat=1.0 + h, lo80=0.5, hi80=2.5, lo95=0.0, hi95=3.0, y=1.5))
    pd.DataFrame(rows).to_csv(d / "backtest_h10.csv", index=False)
    pd.DataFrame([dict(model="naive", h=1, mae=0.1, rmse=0.2, smape=1.0, mase=0.9, cov80=0.8,
                       cov95=0.9, n=3)]).to_csv(d / "tables" / "T1_scores.csv", index=False)
    pd.DataFrame([dict(h=1, model="mlp", reference="naive", loss="squared",
                       mean_loss_diff_model_minus_ref=0.1, t=1.0, p_t=0.3, p_t_holm=0.6,
                       p_wilcoxon=0.4, n_countries=3)]).to_csv(d / "tables" / "T2_dm.csv",
                                                               index=False)
    (d / "selection.json").write_text(json.dumps({"best": "naive", "second": "mlp", "h": 10}))
    return d


def _repro(old, new):
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "check_reproduction.py"),
                        str(old), str(new)], capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def _edit_csv(path, mask_fn, col, delta):
    df = pd.read_csv(path)
    df.loc[mask_fn(df), col] += delta
    df.to_csv(path, index=False)


def test_check_reproduction_detects_change(tmp_path):
    _repro_dir(tmp_path / "old")
    new = _repro_dir(tmp_path / "new")
    assert _repro(tmp_path / "old", tmp_path / "new")[0] == 0
    _edit_csv(new / "backtest_h10.csv", lambda d: (d.model == "naive") & (d.h == 2), "y_hat", 1e-6)
    code, out = _repro(tmp_path / "old", tmp_path / "new")
    assert code == 1 and "naive" in out and "y_hat" in out


def test_check_reproduction_tolerances_and_bayes_rows(tmp_path):
    _repro_dir(tmp_path / "old")
    new = _repro_dir(tmp_path / "new")
    _edit_csv(new / "backtest_h10.csv", lambda d: d.model == "mlp", "y_hat", 5e-7)  # within 1e-6
    _edit_csv(new / "backtest_h10.csv", lambda d: d.model == "bayes", "y_hat", 1.0)  # ignored
    _edit_csv(new / "tables" / "T2_dm.csv", lambda d: d.model == "mlp", "p_t", 5e-7)
    assert _repro(tmp_path / "old", tmp_path / "new")[0] == 0
    _edit_csv(new / "tables" / "T1_scores.csv", lambda d: d.model == "naive", "mase", 1e-8)
    assert _repro(tmp_path / "old", tmp_path / "new")[0] == 1


def _t3_tables(d, prefix_main="T3_assessment_main", prefix="T3_assessment_",
               agree="T3b_sensitivity_agreement.csv", model="naive"):
    t = d / "tables"
    rows = [dict(unique_id=u, model=model, year=y, baseline_rate=10.0, target_rate=7.0,
                 y_hat_rate=9.0, lo95_rate=8.0, hi95_rate=11.0, p_on_track=0.2)
            for u in ("AAA", "BBB") for y in (2030, 2040)]
    pd.DataFrame(rows).to_csv(t / f"{prefix_main}.csv", index=False)
    for name in ("pre2020", "covid_interp", "nofill"):
        pd.DataFrame(rows).to_csv(t / f"{prefix}{name}.csv", index=False)
    sb = [dict(r, model="mlp") for r in rows]
    pd.DataFrame(sb).to_csv(t / "T3_assessment_second_best.csv", index=False)
    ag = [dict(analysis=a, year=y, n_countries=2, on_track_main=0, on_track_alt=0,
               on_track_main_kept=0, frac_same_class=1.0, kappa=float("nan"), pearson_r=1.0,
               calls_changed=float("nan"), main_on_track_missing=float("nan"))
          for a in ("second_best", "pre2020", "covid_interp", "nofill") for y in (2030, 2040)]
    pd.DataFrame(ag).to_csv(t / agree, index=False)


def test_check_reproduction_t3_without_takeover(tmp_path):
    old = _repro_dir(tmp_path / "old")
    new = _repro_dir(tmp_path / "new")
    _t3_tables(old)
    _t3_tables(new)
    p = new / "tables" / "T3b_sensitivity_agreement.csv"  # a bayes row in new is ignored
    ag = pd.read_csv(p)
    pd.concat([ag, ag.iloc[[0]].assign(analysis="bayes", kappa=0.3)]).to_csv(p, index=False)
    code, out = _repro(tmp_path / "old", tmp_path / "new")
    assert code == 0, out
    _edit_csv(new / "tables" / "T3_assessment_pre2020.csv", lambda d: d.unique_id == "AAA",
              "p_on_track", 1e-6)
    code, out = _repro(tmp_path / "old", tmp_path / "new")
    assert code == 1 and "T3_assessment_pre2020" in out


def test_check_reproduction_t3_after_takeover(tmp_path):
    old = _repro_dir(tmp_path / "old")
    new = _repro_dir(tmp_path / "new")
    _t3_tables(old)
    # takeover: the main tables hold bayes; the pre-registered model's are renamed
    (new / "selection.json").write_text(json.dumps(
        {"best": "naive", "second": "mlp", "h": 10, "main_model": "bayes"}))
    _t3_tables(new, prefix_main="T3_assessment_preregistered", prefix="T3_preregistered_",
               agree="T3b_preregistered_agreement.csv")
    _t3_tables(new, model="bayes", agree="T3b_sensitivity_agreement.csv")  # bayes main tables
    code, out = _repro(tmp_path / "old", tmp_path / "new")
    assert code == 0, out
    _edit_csv(new / "tables" / "T3b_preregistered_agreement.csv",
              lambda d: d.analysis == "pre2020", "pearson_r", -0.5)
    code, out = _repro(tmp_path / "old", tmp_path / "new")
    assert code == 1 and "T3b_preregistered_agreement" in out
    (new / "tables" / "T3_preregistered_nofill.csv").unlink()
    code, out = _repro(tmp_path / "old", tmp_path / "new")
    assert code == 1 and "T3_preregistered_nofill.csv: missing" in out


def test_check_reproduction_selection_and_missing_files(tmp_path):
    _repro_dir(tmp_path / "old")
    new = _repro_dir(tmp_path / "new")
    (new / "selection.json").write_text(json.dumps({"best": "mlp", "second": "naive", "h": 10}))
    code, out = _repro(tmp_path / "old", tmp_path / "new")
    assert code == 1 and "best" in out
    _repro_dir(tmp_path / "new2")
    (tmp_path / "new2" / "who" / "tables" / "T2_dm.csv").unlink()
    assert _repro(tmp_path / "old", tmp_path / "new2")[0] == 1
    # a dropped non-bayes row counts as a difference
    _repro_dir(tmp_path / "new3")
    p = tmp_path / "new3" / "who" / "backtest_h10.csv"
    df = pd.read_csv(p)
    df[~((df.model == "naive") & (df.h == 1))].to_csv(p, index=False)
    assert _repro(tmp_path / "old", tmp_path / "new3")[0] == 1


def test_project_diagnostics_keep_longchain_rows(tmp_path):
    """The project stage rewrites bayes_diagnostics_project.csv with its own fits but must
    keep the rows of the post-freeze long-chain refit (written by the longchain stage)."""
    from gbci.pipeline import write_project_diagnostics
    path = tmp_path / "bayes_diagnostics_project.csv"
    cols = ["param", "rhat", "ess", "n_divergent", "analysis"]
    old = pd.DataFrame([["phi", 1.02, 100.0, 0, "main"], ["phi", 1.03, 90.0, 2, "longchain"],
                        ["tau_beta", 1.04, 80.0, 2, "longchain"]], columns=cols)
    old.to_csv(path, index=False)
    new = [pd.DataFrame([["phi", 1.001, 900.0, 0, "main"]], columns=cols),
           pd.DataFrame([["phi", 1.002, 800.0, 0, "pre2020"]], columns=cols)]
    write_project_diagnostics(path, new)
    got = pd.read_csv(path)
    assert got.analysis.tolist() == ["main", "pre2020", "longchain", "longchain"]
    pd.testing.assert_frame_equal(got[got.analysis == "longchain"].reset_index(drop=True),
                                  old[old.analysis == "longchain"].reset_index(drop=True))
    assert got[got.analysis == "main"].rhat.tolist() == [1.001]  # the stale main row replaced
    # no earlier file, or one without longchain rows: only the new rows
    path2 = tmp_path / "fresh.csv"
    write_project_diagnostics(path2, new)
    assert pd.read_csv(path2).analysis.tolist() == ["main", "pre2020"]
    # nothing new: only the long-chain rows are carried over (stale project rows dropped)
    write_project_diagnostics(path, [])
    assert pd.read_csv(path).analysis.tolist() == ["longchain", "longchain"]


def test_takeover_keeps_preregistered_sensitivity(bayes_runs):
    """After a takeover the pre-registered model's sensitivity analyses are still written,
    identical to the run without a takeover (``a``: same backtest, main model = best)."""
    c, a = bayes_runs["c"], bayes_runs["a"]
    tc, ta = c / "tables", a / "tables"
    read = dict(dtype={"unique_id": str})
    for name in ("pre2020", "covid_interp", "nofill"):
        pd.testing.assert_frame_equal(pd.read_csv(tc / f"T3_preregistered_{name}.csv", **read),
                                      pd.read_csv(ta / f"T3_assessment_{name}.csv", **read),
                                      check_exact=True)
        assert not (ta / f"T3_preregistered_{name}.csv").exists()
    pd.testing.assert_frame_equal(pd.read_csv(tc / "T3_assessment_preregistered.csv", **read),
                                  pd.read_csv(ta / "T3_assessment_main.csv", **read),
                                  check_exact=True)
    ag_c = pd.read_csv(tc / "T3b_preregistered_agreement.csv")
    ag_a = pd.read_csv(ta / "T3b_sensitivity_agreement.csv")
    pd.testing.assert_frame_equal(ag_c, ag_a[ag_a.analysis != "bayes"].reset_index(drop=True))
    assert not (ta / "T3b_preregistered_agreement.csv").exists()
    # the reproduction check compares them: a plays the pre-bayes archive, c the takeover run
    code, out = _repro(bayes_runs["root"] / "a", bayes_runs["root"] / "c")
    assert code == 0, out
    assert "T3_preregistered_pre2020" in out and "T3_assessment_preregistered" in out


def test_f1_labels_main_model_after_takeover(bayes_runs, monkeypatch):
    """F1 plots projection_main.csv, which holds the main model: after a takeover it must be
    labelled bayes, not the pre-registered best (F2/F3 keep best)."""
    import gbci.report as R
    seen = {}
    real_f1, real_f2 = R.fig_trajectories, R.fig_mase_by_h

    def f1(out, long_df, proj, model):
        seen["f1"], seen["proj"] = model, set(proj.model)
        return real_f1(out, long_df, proj, model)

    def f2(out, scores, best):
        seen["f2"] = best
        return real_f2(out, scores, best)

    monkeypatch.setattr(R, "fig_trajectories", f1)
    monkeypatch.setattr(R, "fig_mase_by_h", f2)
    c = bayes_runs["c"]
    sel = json.loads((c / "selection.json").read_text())
    R.make_report(c, PROFILES["who"])
    assert seen["f1"] == "bayes" == sel["main_model"] and seen["proj"] == {"bayes"}
    assert seen["f2"] == sel["best"] != "bayes"
    R.make_report(bayes_runs["a"], PROFILES["who"])  # no takeover: main model is best
    a_sel = json.loads((bayes_runs["a"] / "selection.json").read_text())
    assert seen["f1"] == a_sel["best"] and seen["proj"] == {a_sel["best"]}


# ---------------------------------------------------------------- long-chain refit (Task 8b)

def test_longchain_settings_only_change_run_length(monkeypatch):
    import gbci.pipeline as P
    from gbci.config import bayes_settings
    monkeypatch.delenv("GBCI_BAYES_FAST", raising=False)
    s, base = P.longchain_settings(), bayes_settings()
    assert (s["num_warmup"], s["num_samples"], s["num_chains"]) == (4000, 8000, 4)
    assert {k: v for k, v in s.items() if k not in ("num_warmup", "num_samples")} == \
        {k: v for k, v in base.items() if k not in ("num_warmup", "num_samples")}
    assert "seed" not in s  # seed 42, as the main fit


def test_longchain_stage(bayes_runs, tmp_path, monkeypatch):
    monkeypatch.setenv("GBCI_BAYES_FAST", "1")
    monkeypatch.setenv("GBCI_ALLOW_UNFROZEN", "1")
    root = tmp_path / "c"
    shutil.copytree(bayes_runs["c"].parent, root)
    d = root / "who"
    main(["longchain", "--dataset", "who", "--out", str(root), "--models", "naive,drift,bayes"])
    t = d / "tables"
    per = pd.read_csv(t / "T3_bayes_longchain.csv")
    assert set(per.year) == {2030, 2040} and per.unique_id.nunique() == 4
    m = pd.read_csv(t / "T3_assessment_main.csv")
    pd.testing.assert_series_equal(
        per.set_index(["unique_id", "year"]).p_main.sort_index(),
        m.set_index(["unique_id", "year"]).p_on_track.sort_index(), check_names=False)
    counts = pd.read_csv(t / "T3_bayes_longchain_counts.csv")
    assert set(counts.year) == {2030, 2040} and "n_calls_changed" in counts
    der = pd.read_csv(t / "T3_bayes_derived_rhat.csv")
    assert set(der.fit) == {"main", "longchain"} and {"rhat", "ess", "quantity"} <= set(der.columns)
    diag = pd.read_csv(d / "bayes_diagnostics_project.csv")
    assert "longchain" in set(diag.analysis) and "main" in set(diag.analysis)
    man = json.loads((d / "manifest.json").read_text())
    lc = man["stages"]["longchain"]
    assert "bayes_freeze" in lc and lc["settings"]["num_samples"] > 0
    assert lc["main_refit_identical"] is True and lc["bayes_freeze"]["fast"] is True


def test_longchain_records_missing_main_table(bayes_runs, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("GBCI_BAYES_FAST", "1")
    monkeypatch.setenv("GBCI_ALLOW_UNFROZEN", "1")
    root = tmp_path / "c"
    shutil.copytree(bayes_runs["c"].parent, root)
    (root / "who" / "tables" / "T3_assessment_main.csv").unlink()
    main(["longchain", "--dataset", "who", "--out", str(root), "--models", "naive,drift,bayes"])
    lc = json.loads((root / "who" / "manifest.json").read_text())["stages"]["longchain"]
    assert lc["main_refit_identical"] is None
    assert "T3_assessment_main.csv not found" in capsys.readouterr().out


def test_longchain_needs_bayes_main_model(bayes_runs, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("GBCI_BAYES_FAST", "1")
    monkeypatch.setenv("GBCI_ALLOW_UNFROZEN", "1")
    root = tmp_path / "a"
    shutil.copytree(bayes_runs["a"].parent, root)  # main_model = pre-registered best
    with pytest.raises(SystemExit):
        main(["longchain", "--dataset", "who", "--out", str(root), "--models", "naive,drift,bayes"])
    assert "main model" in capsys.readouterr().err


# ---------------------------------------------------------------- freeze guard without git (fix wave)

def test_frozen_hashes_file_matches_tag_and_tree():
    """src/gbci/frozen_hashes.json holds the SHA-256 of the frozen files at the tag."""
    import hashlib

    import gbci.pipeline as P
    rec = json.loads((REPO / P.FROZEN_HASHES).read_text())
    assert rec["tag"] == P.FREEZE_TAG and set(rec["sha256"]) == set(P.FROZEN_FILES)
    for f in P.FROZEN_FILES:
        assert hashlib.sha256((REPO / f).read_bytes()).hexdigest() == rec["sha256"][f], f
        blob = subprocess.run(["git", "show", f"{P.FREEZE_TAG}:{f}"], cwd=REPO,
                              capture_output=True)
        if blob.returncode != 0:
            pytest.skip(f"git tag {P.FREEZE_TAG} not available")
        assert hashlib.sha256(blob.stdout).hexdigest() == rec["sha256"][f], f


def _archive_copy(dst):
    """The frozen files and their hashes, as in a release archive (no .git)."""
    import gbci.pipeline as P
    for f in (*P.FROZEN_FILES, P.FROZEN_HASHES):
        (dst / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO / f, dst / f)


def test_freeze_guard_falls_back_to_hashes_without_git(tmp_path, monkeypatch, capsys):
    import gbci.pipeline as P
    monkeypatch.delenv("GBCI_ALLOW_UNFROZEN", raising=False)
    monkeypatch.delenv("GBCI_BAYES_FAST", raising=False)
    _archive_copy(tmp_path)
    monkeypatch.setattr(P, "REPO", tmp_path)  # not a git repository
    st = P.require_frozen("x")
    assert st["method"] == "sha256" and st["frozen_files_clean"] is True
    assert st["tag_ancestor"] is None and st["override"] is False
    cfg = tmp_path / "src" / "gbci" / "config.py"
    cfg.write_text(cfg.read_text() + "\n# edited\n")
    assert P.freeze_state()["frozen_files_clean"] is False
    with pytest.raises(P.PipelineError) as e:
        P.require_frozen("x")
    msg = str(e.value)
    assert "frozen_hashes.json" in msg and "git fetch --tags" in msg
    (tmp_path / P.FROZEN_HASHES).unlink()  # no hashes either: refuse
    cfg.write_bytes((REPO / "src" / "gbci" / "config.py").read_bytes())
    assert P.freeze_state()["frozen_files_clean"] is False


def test_freeze_guard_uses_hashes_when_tag_missing(tmp_path, monkeypatch):
    """A git clone without the tag (e.g. shallow, or tags not fetched) uses the hashes."""
    import gbci.pipeline as P
    monkeypatch.delenv("GBCI_ALLOW_UNFROZEN", raising=False)
    _archive_copy(tmp_path)
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-qm", "v1")
    monkeypatch.setattr(P, "REPO", tmp_path)
    st = P.require_frozen("x")
    assert st["method"] == "sha256" and st["frozen_files_clean"] is True
    _git(tmp_path, "tag", P.FREEZE_TAG)  # with the tag: the git checks
    st = P.require_frozen("x")
    assert st["method"] == "git" and st["tag_ancestor"] is True


def test_freeze_state_records_fast_settings(monkeypatch, capsys):
    import gbci.pipeline as P
    from gbci.config import BAYES
    monkeypatch.delenv("GBCI_BAYES_FAST", raising=False)
    st = P.freeze_state()
    assert st["fast"] is False and st["bayes_settings"] == BAYES
    assert "GBCI_BAYES_FAST" not in capsys.readouterr().err
    monkeypatch.setenv("GBCI_BAYES_FAST", "1")
    st = P.freeze_state()
    assert st["fast"] is True and st["bayes_settings"]["num_chains"] == 1
    assert "GBCI_BAYES_FAST=1" in capsys.readouterr().err  # loud warning


# ---------------------------------------------------------------- stage-owned files (fix wave)

def _files(d):
    return {str(p.relative_to(d)) for p in d.rglob("*") if p.is_file() and p.name != "manifest.json"}


def _fake_longchain(d):
    """Long-chain outputs and diagnostics rows, as ``make longchain`` leaves them."""
    t = d / "tables"
    for f in ("T3_bayes_longchain.csv", "T3_bayes_longchain_counts.csv",
              "T3_bayes_derived_rhat.csv"):
        pd.DataFrame({"x": [1]}).to_csv(t / f, index=False)
    p = d / "bayes_diagnostics_project.csv"
    diag = pd.read_csv(p)
    pd.concat([diag, diag.head(2).assign(analysis="longchain")]).to_csv(p, index=False)


def test_rerun_without_bayes_leaves_no_bayes_artefacts(bayes_runs, tmp_path, monkeypatch):
    """A directory produced with bayes (takeover, long chains), re-run without bayes, holds
    exactly the files of a run that never had bayes: every stage deletes the files it owns."""
    import gbci.pipeline as P
    monkeypatch.delenv("GBCI_ALLOW_UNFROZEN", raising=False)
    monkeypatch.setattr(P, "_git_freeze_available", lambda tag=P.FREEZE_TAG: True)
    monkeypatch.setattr(P, "_is_frozen", lambda tag=P.FREEZE_TAG: False)  # must not be needed
    root = tmp_path / "c"
    shutil.copytree(bayes_runs["c"].parent, root)
    d = root / "who"
    _fake_longchain(d)
    before = _files(d)
    assert {"bayes_diagnostics.csv", "tables/T1b_scores_test.csv", "tables/T2b_dm_bayes.csv",
            "tables/T3_assessment_preregistered.csv", "tables/T3_bayes_seed_sensitivity.csv",
            "tables/T3_bayes_longchain.csv"} <= before
    _stages(root, "who", "naive,drift")
    b = bayes_runs["b"]
    assert _files(d) == _files(b)
    assert not any("bayes" in f or "preregistered" in f or "T1b" in f or "T2b" in f
                   for f in _files(d))
    assert "bayes" not in set(pd.read_csv(d / "retro_probs.csv").model)
    for f in ("tables/T1_scores.csv", "tables/T3_assessment_main.csv", "projection_main.csv"):
        pd.testing.assert_frame_equal(pd.read_csv(d / f), pd.read_csv(b / f), check_exact=True)


def test_clear_stage_outputs_keeps_longchain_only_when_asked(tmp_path):
    import gbci.pipeline as P
    t = tmp_path / "tables"
    t.mkdir()
    names = ["T3_assessment_main.csv", "T3_assessment_preregistered.csv",
             "T3_preregistered_nofill.csv", "T3b_sensitivity_agreement.csv",
             "T3_bayes_seed_sensitivity.csv", "T3_bayes_longchain.csv",
             "T3_bayes_longchain_counts.csv", "T3_bayes_derived_rhat.csv", "T1_scores.csv"]
    for n in names:
        (t / n).write_text("x\n")
    (tmp_path / "projection_main.csv").write_text("x\n")
    (tmp_path / "bayes_diagnostics_project.csv").write_text("x\n")
    P.clear_stage_outputs(tmp_path, "project", keep=P.LONGCHAIN_OUTPUTS)
    assert sorted(p.name for p in t.iterdir()) == [
        "T1_scores.csv", "T3_bayes_derived_rhat.csv", "T3_bayes_longchain.csv",
        "T3_bayes_longchain_counts.csv"]
    assert not (tmp_path / "projection_main.csv").exists()
    P.clear_stage_outputs(tmp_path, "project")
    assert sorted(p.name for p in t.iterdir()) == ["T1_scores.csv"]
    assert set(P.STAGE_OUTPUTS) >= {"backtest", "evaluate", "project", "report", "longchain",
                                    "crossdataset"}


def test_project_diagnostics_dropped_without_bayes_fit(tmp_path):
    """No bayes fit and no long-chain carry-over: the old diagnostics file is removed."""
    from gbci.pipeline import write_project_diagnostics
    path = tmp_path / "bayes_diagnostics_project.csv"
    cols = ["param", "rhat", "ess", "n_divergent", "analysis"]
    old = pd.DataFrame([["phi", 1.02, 100.0, 0, "main"], ["phi", 1.03, 90.0, 2, "longchain"]],
                       columns=cols)
    old.to_csv(path, index=False)
    write_project_diagnostics(path, [], keep_longchain=True)  # main still bayes: carry over
    assert pd.read_csv(path).analysis.tolist() == ["longchain"]
    write_project_diagnostics(path, [], keep_longchain=False)
    assert not path.exists()


def _cross_root(bayes_runs, tmp_path, src="b"):
    """who and a fake gbd (a copy of who) with outputs, under tmp_path."""
    root = tmp_path / "out"
    shutil.copytree(bayes_runs[src], root / "who")
    shutil.copytree(bayes_runs[src], root / "gbd")
    return root


def test_crossdataset_clears_stale_t7_and_runs_t7b_without_t7_inputs(bayes_runs, tmp_path):
    root = _cross_root(bayes_runs, tmp_path)
    cross = root / "cross"
    cross.mkdir()
    for f in ("T7_who_vs_gbd.json", "F7_who_vs_gbd_p.png", "T7b_same_model.csv",
              "T7b_assess_bayes_who.csv", "bayes_diagnostics_cross.csv"):
        (cross / f).write_text("stale\n")
    (root / "gbd" / "tables" / "T3_assessment_main.csv").unlink()  # T7 cannot run
    main(["crossdataset", "--out", str(root)])
    got = {p.name for p in cross.iterdir()}
    assert not {"T7_who_vs_gbd.json", "F7_who_vs_gbd_p.png", "T7b_assess_bayes_who.csv",
                "bayes_diagnostics_cross.csv"} & got
    t7b = pd.read_csv(cross / "T7b_same_model.csv")  # T7b does not need T7's inputs
    assert "bayes" not in set(t7b.model) and len(t7b)
    man = json.loads((cross / "manifest.json").read_text())["stages"]["crossdataset"]
    assert "bayes_freeze" not in man and man["wall_s"] >= 0


def test_crossdataset_refuses_bayes_before_writing(bayes_runs, tmp_path, monkeypatch, capsys):
    import gbci.pipeline as P
    monkeypatch.delenv("GBCI_ALLOW_UNFROZEN", raising=False)
    monkeypatch.setattr(P, "_git_freeze_available", lambda tag=P.FREEZE_TAG: True)
    monkeypatch.setattr(P, "_is_frozen", lambda tag=P.FREEZE_TAG: False)
    root = _cross_root(bayes_runs, tmp_path, src="a")  # bayes rows in both backtests
    (root / "cross").mkdir()
    (root / "cross" / "T6_ranks.csv").write_text("old\n")
    with pytest.raises(SystemExit):
        main(["crossdataset", "--out", str(root)])
    assert "bayes-frozen" in capsys.readouterr().err
    assert {p.name for p in (root / "cross").iterdir()} == {"T6_ranks.csv"}
    assert (root / "cross" / "T6_ranks.csv").read_text() == "old\n"  # nothing written


def test_manifest_records_stage_wall_time(bayes_runs):
    man = json.loads((bayes_runs["b"] / "manifest.json").read_text())["stages"]
    for stage in STAGES:
        assert isinstance(man[stage]["wall_s"], float) and man[stage]["wall_s"] >= 0, stage


def test_f1_label_follows_projection_in_fallback(bayes_runs, tmp_path, monkeypatch):
    """selection.json names bayes (takeover), but the project stage ran without bayes and fell
    back to the pre-registered best: F1 must be labelled with the model in projection_main."""
    import gbci.pipeline as P
    import gbci.report as R
    monkeypatch.delenv("GBCI_ALLOW_UNFROZEN", raising=False)
    monkeypatch.setattr(P, "_git_freeze_available", lambda tag=P.FREEZE_TAG: True)
    monkeypatch.setattr(P, "_is_frozen", lambda tag=P.FREEZE_TAG: False)  # must not be needed
    d = _copy_run(bayes_runs["c"], tmp_path / "who")
    sel = json.loads((d / "selection.json").read_text())
    assert sel["main_model"] == "bayes"
    _stages(tmp_path, "who", "naive,drift", ["project"])
    seen = {}
    real = R.fig_trajectories

    def f1(out, long_df, proj, model):
        seen["f1"], seen["proj"] = model, set(proj.model)
        return real(out, long_df, proj, model)

    monkeypatch.setattr(R, "fig_trajectories", f1)
    R.make_report(d, PROFILES["who"])
    assert seen["proj"] == {sel["best"]} and seen["f1"] == sel["best"]


def _repro_cross(root, extra_t7b_bayes=False):
    """cross/ files and the extra per-dataset tables, as the real runs write them."""
    d = root / "who"
    score = pd.read_csv(d / "tables" / "T1_scores.csv")
    for f in ("scores_by_h.csv", "T4_hybrid.csv", "T5_long_h.csv"):
        score.to_csv(d / "tables" / f, index=False)
    c = root / "cross"
    c.mkdir()
    pd.DataFrame([dict(dataset="who", model="naive", h=10, mase=2.0, rank=1.0),
                  dict(dataset="gbd", model="naive", h=10, mase=8.0, rank=2.0)]
                 ).to_csv(c / "T6_ranks.csv", index=False)
    pd.DataFrame([dict(ds_a="who", ds_b="gbd", spearman_rho=0.25, n_models=9)]
                 ).to_csv(c / "T6b_rank_agreement.csv", index=False)
    t7 = {"n_countries": 62, "pearson_r": 0.19, "kappa": 0.0, "frac_same_class": 0.97}
    (c / "T7_who_vs_gbd.json").write_text(json.dumps(t7))
    rows = [dict(model="ensemble", year=2040, n_countries=62, pearson_r=0.44, kappa=-0.02)]
    if extra_t7b_bayes:
        rows.append(dict(model="bayes", year=2040, n_countries=62, pearson_r=0.69, kappa=0.0))
    pd.DataFrame(rows).to_csv(c / "T7b_same_model.csv", index=False)
    return c


def test_check_reproduction_covers_cross_and_extra_tables(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    _repro_dir(old)
    _repro_dir(new)
    _repro_cross(old)
    c = _repro_cross(new, extra_t7b_bayes=True)  # a new bayes T7b row is not compared
    t7 = json.loads((c / "T7_who_vs_gbd.json").read_text())
    (c / "T7_who_vs_gbd.json").write_text(json.dumps(dict(t7, model_who="ensemble")))
    code, out = _repro(old, new)
    assert code == 0, out
    assert "cross: OK" in out
    for rel, col, label in (("cross/T6_ranks.csv", "mase", "T6_ranks"),
                            ("cross/T6b_rank_agreement.csv", "spearman_rho", "T6b_rank"),
                            ("cross/T7b_same_model.csv", "pearson_r", "T7b_same_model"),
                            ("who/tables/scores_by_h.csv", "mase", "scores_by_h"),
                            ("who/tables/T4_hybrid.csv", "mase", "T4_hybrid"),
                            ("who/tables/T5_long_h.csv", "mase", "T5_long_h")):
        p = new / rel
        keep = p.read_bytes()
        _edit_csv(p, lambda d: d.index == 0, col, 1e-6)
        code, out = _repro(old, new)
        assert code == 1 and label in out, (rel, out)
        p.write_bytes(keep)
    (c / "T7_who_vs_gbd.json").write_text(json.dumps(dict(t7, pearson_r=0.2)))
    code, out = _repro(old, new)
    assert code == 1 and "T7_who_vs_gbd" in out and "pearson_r" in out
    (c / "T7_who_vs_gbd.json").unlink()
    code, out = _repro(old, new)
    assert code == 1 and "T7_who_vs_gbd.json: missing" in out


def test_no_absolute_home_paths_in_tracked_files():
    """The repository is public: no tracked file may name a local home directory."""
    r = subprocess.run(["git", "grep", "-I", "-l", "-E", "/" + "Users/|/" + "home/[a-z]", "--",
                        "."], cwd=REPO, capture_output=True, text=True)
    if r.returncode not in (0, 1):
        pytest.skip("not a git checkout")
    assert r.stdout.strip() == "", r.stdout
