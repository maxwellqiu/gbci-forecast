"""Command-line pipeline.

    python -m gbci.pipeline {data,backtest,evaluate,project,report,all,crossdataset,longchain}
        [--dataset who|gbd|eurostat] [--refresh] [--out DIR] [--models a,b,...]
        [--bayes-origins dev|all]

Every stage reads its settings from ``PROFILES[dataset]`` and writes under
``<out>/<dataset>/`` (default ``outputs/<dataset>/``). ``crossdataset`` compares whatever
datasets already have outputs under ``<out>/`` and writes ``<out>/cross/``.

The Bayesian model (``bayes``) is never a selection candidate: T1/T2/``best``/``second`` are
computed on CANDIDATES exactly as without it, and its results go to separate tables (T1b,
T2b, T3_assessment_bayes, T9) and to the takeover rule (WHO only). It is used only when
``bayes`` is in the model set (``--models``): otherwise bayes rows in a backtest are ignored
and a takeover recorded in ``selection.json`` falls back to the pre-registered best.
Fitting it on anything but the development origins (``--bayes-origins dev``, backtest only)
requires a commit at or after the git tag ``bayes-frozen`` whose FROZEN_FILES
(``models/bayes.py``, ``config.py``) are identical to the tag and have no uncommitted
changes (spec 5.3). Without git or the tag (a release archive, a shallow clone) the files are
checked against the SHA-256 hashes in FROZEN_HASHES instead. ``GBCI_ALLOW_UNFROZEN=1``
bypasses that check in tests. Every stage that fits bayes records the freeze state, the
check's method, whether ``GBCI_BAYES_FAST=1`` (tests and CI only: short single-chain fits) is
on and the bayes settings in force in ``manifest.json`` (``stages.<stage>.bayes_freeze``);
every stage records its wall time (``wall_s``). Each stage deletes the files it owns
(STAGE_OUTPUTS) before writing. ``longchain`` (not part of ``all``) is a post-freeze
sensitivity analysis: the main bayes projection refitted with longer chains, every other
setting frozen (``stage_longchain``).
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

from gbci.backtest import PROB_COLS, run_backtest, run_backtest_bayes
from gbci.config import (
    CANDIDATES, CHECKPOINTS, DATA_RAW, DEV_ORIGINS, ENSEMBLE_MEMBERS, OUTPUTS, PROFILES,
    TEST_ORIGINS, DatasetProfile, bayes_settings,
)
from gbci.data import attach_groups, fetch_owid_snapshot, fetch_wb_groups, read_groups
from gbci.decline import required_decline
from gbci.evaluate import (
    country_dm, holm, mase_scales, read_main_model, read_selection, score,
    scores_on_takeover_cells, select_model, takeover, takeover_by_origin_subset, write_selection,
)
from gbci.models.ensemble import add_ensemble
from gbci.models.registry import get_forecaster
from gbci.project import (
    assess_bayes, bayes_seed_sensitivity, longchain_comparison, preregistered_sensitivity,
    project, run_assessments, sensitivity_agreement,
)
from gbci.manifest import REPO, sha256, update_manifest
from gbci.retro import retro_calibration, retro_probs_gaussian, retro_samples, retro_scores
from gbci.sources import eurostat_status_counts, fetch_eurostat, load_long, snapshot_path

STAGES = ("data", "backtest", "evaluate", "project", "report")
ALL_MODELS = (*CANDIDATES, "hybrid", "bayes")
LONG_REPORT_H = (1, 5, 10)
END_YEAR = max(CHECKPOINTS)
FREEZE_TAG = "bayes-frozen"
FROZEN_FILES = ("src/gbci/models/bayes.py", "src/gbci/config.py")  # relative to REPO
FROZEN_HASHES = "src/gbci/frozen_hashes.json"  # their SHA-256 at the tag (relative to REPO)
NO_IMPUTATIONS = pd.DataFrame(columns=["unique_id", "ds", "bridge_end"])
BAYES_SENSITIVITY_SEEDS = (1, 2)  # refits of the main bayes assessment (seed 42 is the main)
# Post-freeze sensitivity (the author's decision after seeing the Task 8 convergence results):
# the main bayes projection refitted with longer chains, every other setting frozen.
LONGCHAIN = dict(num_warmup=4000, num_samples=8000)
LONGCHAIN_FAST = dict(num_warmup=100, num_samples=200)  # with GBCI_BAYES_FAST=1 (tests only)


def longchain_settings() -> dict:
    """``config.bayes_settings()`` with only the run length replaced (seed unchanged, 42)."""
    s = bayes_settings()
    s.update(LONGCHAIN_FAST if os.environ.get("GBCI_BAYES_FAST") == "1" else LONGCHAIN)
    return s


# Files each stage writes, as globs relative to the dataset directory (``<out>/cross`` for
# crossdataset; ``bayes_dev`` is the backtest stage with ``--bayes-origins dev``). Every stage
# deletes the files it owns before writing (``clear_stage_outputs``), so a re-run with other
# models or inputs leaves no stale file behind. The data stage always writes the same fixed
# set of files. One documented carry-over: the long-chain outputs (LONGCHAIN_OUTPUTS, and the
# "longchain" rows of bayes_diagnostics_project.csv) belong to the longchain stage, and the
# project stage keeps them only while the main model is still bayes (the long-chain stage
# refits that main fit; it checks that its frozen-settings refit reproduces
# T3_assessment_main.csv and records the result in the manifest).
LONGCHAIN_OUTPUTS = ("tables/T3_bayes_longchain.csv", "tables/T3_bayes_longchain_counts.csv",
                     "tables/T3_bayes_derived_rhat.csv")
STAGE_OUTPUTS = {
    "backtest": ("backtest_h*.csv", "retro_probs.csv", "bayes_diagnostics.csv"),
    "bayes_dev": ("bayes_dev/backtest_h*.csv", "bayes_dev/retro_probs.csv",
                  "bayes_dev/bayes_diagnostics.csv"),
    "evaluate": ("selection.json", "tables/scores_by_h.csv", "tables/T1_scores.csv",
                 "tables/T1b_*.csv", "tables/T2_dm.csv", "tables/T2b_*.csv",
                 "tables/T4_hybrid.csv", "tables/T5_long_h.csv", "tables/T9_retro_scores.csv",
                 "tables/T9b_retro_calibration.csv"),
    "project": ("projection_main.csv", "bayes_diagnostics_project.csv", "tables/T3_*.csv",
                "tables/T3b_*.csv", "tables/T8_required_decline.csv"),
    "report": ("figures/F*.png",),
    "longchain": LONGCHAIN_OUTPUTS,
    "crossdataset": ("T6_ranks.csv", "T6b_rank_agreement.csv", "T7_who_vs_gbd.json",
                     "F7_who_vs_gbd_p.png", "T7b_*.csv", "bayes_diagnostics_cross.csv"),
}


def clear_stage_outputs(d: Path, stage: str, keep=()) -> list[Path]:
    """Delete the files ``stage`` owns (STAGE_OUTPUTS) under ``d``, except those in ``keep``
    (paths relative to ``d``). Returns the deleted paths."""
    keep = {Path(k) for k in keep}
    gone = []
    for pattern in STAGE_OUTPUTS[stage]:
        for f in sorted(Path(d).glob(pattern)):
            if f.is_file() and f.relative_to(d) not in keep:
                f.unlink()
                gone.append(f)
    return gone


class PipelineError(Exception):
    """A stage cannot run (missing input, bad option); printed without a traceback."""


@dataclass(frozen=True)
class Run:
    dataset: str
    profile: DatasetProfile
    out: Path
    models: tuple[str, ...]
    refresh: bool = False
    bayes_origins: str = "all"  # "dev": backtest bayes on DEV_ORIGINS only, into bayes_dev/

    @property
    def tables(self) -> Path:
        return self.out / "tables"

    def backtest_path(self, h: int) -> Path:
        return self.out / f"backtest_h{h}.csv"


def model_set(profile: DatasetProfile, requested: list[str] | None = None) -> tuple[str, ...]:
    """CANDIDATES + hybrid + bayes, minus the profile's exclusions, intersected with
    ``requested``."""
    if requested is not None:
        unknown = sorted(set(requested) - set(ALL_MODELS))
        if unknown:
            raise PipelineError(f"unknown model(s) {unknown}; known: {list(ALL_MODELS)}")
    keep = [m for m in ALL_MODELS if m not in profile.exclude_models]
    if requested is not None:
        keep = [m for m in keep if m in requested]
    if not keep:
        raise PipelineError(f"no models left for dataset {profile.name!r}")
    return tuple(keep)


def report_horizons(horizon: int) -> list[int]:
    return sorted({1, math.ceil(horizon / 2), horizon})


def _read_long(run: Run, name: str = "clean_long.csv") -> pd.DataFrame:
    path = run.out / name
    if not path.exists():
        raise PipelineError(f"{path} not found; run the data stage first")
    return pd.read_csv(path, dtype={"unique_id": str})


def _read_imputations(run: Run) -> pd.DataFrame | None:
    path = run.out / "imputations.csv"
    if not path.exists():
        print(f"  note: {path} not found; assuming no imputed values (run the data stage)")
        return None
    return pd.read_csv(path, dtype={"unique_id": str})


def _write(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _groups_series(path: Path) -> pd.Series:
    """unique_id -> World Bank region, from a ``groups.csv`` (code, region, income)."""
    if not path.exists():
        raise PipelineError(f"{path} not found; the bayes model needs regions (run the data stage)")
    g = pd.read_csv(path, dtype={"code": str})
    return pd.Series(g.region.to_numpy(), index=g.code.to_numpy(), name="region")


def _read_groups(run: Run) -> pd.Series:
    return _groups_series(run.out / "groups.csv")


def _has_bayes_rows(ds_dir: Path, horizon: int) -> bool:
    path = ds_dir / f"backtest_h{horizon}.csv"
    return path.exists() and "bayes" in set(pd.read_csv(path, usecols=["model"]).model)


# ---------------------------------------------------------------- bayes freeze guard

def _git_ok(*args: str) -> bool:
    """True if ``git *args`` exits 0 in this code's repository (False if git fails to run)."""
    try:
        r = subprocess.run(["git", *args], cwd=REPO, capture_output=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return False
    return r.returncode == 0


def _git_out(*args: str) -> str | None:
    """stdout of ``git *args`` in this code's repository, or None if it fails."""
    try:
        r = subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def _is_frozen(tag: str = FREEZE_TAG) -> bool:
    """True if ``tag`` names HEAD or an ancestor of HEAD in this code's repository."""
    return _git_ok("merge-base", "--is-ancestor", tag, "HEAD")


def _frozen_files_clean(tag: str = FREEZE_TAG) -> bool:
    """True if FROZEN_FILES are identical to their content at ``tag`` and have no
    uncommitted change (working tree or index) against HEAD. False if ``tag`` is missing."""
    files = ("--", *FROZEN_FILES)
    return (_git_ok("diff", "--quiet", tag, *files)
            and _git_ok("diff", "--quiet", "HEAD", *files)
            and _git_ok("diff", "--quiet", "--cached", "HEAD", *files))


def _git_freeze_available(tag: str = FREEZE_TAG) -> bool:
    """True if this code runs from a full (not shallow) git clone that has ``tag``: the
    freeze is then checked with git. Otherwise (no git, a release archive, a shallow clone or
    a clone without tags) it is checked with the hashes in FROZEN_HASHES."""
    return (_git_out("rev-parse", "-q", "--verify", f"refs/tags/{tag}^{{commit}}") is not None
            and _git_out("rev-parse", "--is-shallow-repository") == "false")


def _frozen_hashes_match() -> bool:
    """True if every FROZEN_FILES file has the SHA-256 recorded in FROZEN_HASHES (written from
    the tag's blobs: ``git show bayes-frozen:<path> | shasum -a 256``). False if the record
    or a file is missing."""
    rec_path = REPO / FROZEN_HASHES
    if not rec_path.exists():
        return False
    rec = json.loads(rec_path.read_text()).get("sha256", {})
    return (set(rec) == set(FROZEN_FILES)
            and all((REPO / f).exists() and sha256(REPO / f) == rec[f] for f in FROZEN_FILES))


def bayes_fast() -> bool:
    """True if env ``GBCI_BAYES_FAST=1`` shortens the bayes fits (tests and CI only)."""
    return os.environ.get("GBCI_BAYES_FAST") == "1"


def freeze_state() -> dict:
    """The ``bayes_freeze`` manifest record: how the freeze was checked (``method``: "git", or
    "sha256" without git or the tag), whether HEAD descends from the tag (None with
    "sha256"), whether the env override ``GBCI_ALLOW_UNFROZEN=1`` is set, whether the frozen
    files match the tag (and, with git, are committed), whether ``GBCI_BAYES_FAST=1`` is set
    (``fast``) and the bayes settings in force (``bayes_settings``). A loud warning goes to
    stderr when ``fast`` is on: such fits are not the frozen model's."""
    fast = bayes_fast()
    if fast:
        print(f"WARNING: GBCI_BAYES_FAST=1: bayes runs with shortened settings "
              f"{bayes_settings()}, not the frozen ones (tests and CI only; never for official "
              "results). The manifest records fast: true", file=sys.stderr)
    if _git_freeze_available():
        method, ancestor, clean = "git", _is_frozen(), _frozen_files_clean()
    else:
        method, ancestor, clean = "sha256", None, _frozen_hashes_match()
    return {"method": method, "tag_ancestor": ancestor,
            "override": os.environ.get("GBCI_ALLOW_UNFROZEN") == "1",
            "frozen_files_clean": clean, "fast": fast, "bayes_settings": bayes_settings()}


SUPPORTED_FREEZE = (
    "Supported: (1) a full git clone with tags (`git clone <url>`, then `git fetch --tags`), "
    f"at or after the tag {FREEZE_TAG!r}; (2) without git or the tag (a release archive, a "
    f"shallow clone), {', '.join(FROZEN_FILES)} must match the SHA-256 hashes in "
    f"{FROZEN_HASHES}.")


def require_frozen(what: str) -> dict:
    """Spec 5.3: no bayes results beyond the development origins before the model is frozen,
    and no change to the frozen model files after it. Returns ``freeze_state()``."""
    state = freeze_state()
    if state["override"]:
        print(f"  warning: GBCI_ALLOW_UNFROZEN=1, {what} runs without the {FREEZE_TAG!r} "
              "freeze check (tests only)")
        return state
    if state["method"] == "git" and not state["tag_ancestor"]:
        raise PipelineError(
            f"{what} needs a commit at or after the git tag {FREEZE_TAG!r} (spec 5.3: no "
            f"bayes results beyond the development origins {list(DEV_ORIGINS)} before the "
            "model is frozen). Use --bayes-origins dev for development, or --models without "
            f"bayes; GBCI_ALLOW_UNFROZEN=1 is for tests only. {SUPPORTED_FREEZE}")
    if not state["frozen_files_clean"]:
        how = ("identical to their content at the git tag "
               f"{FREEZE_TAG!r}, with no uncommitted changes" if state["method"] == "git" else
               f"identical to the frozen model (SHA-256 recorded in {FROZEN_HASHES}; no git "
               f"repository with the tag {FREEZE_TAG!r} was found)")
        raise PipelineError(
            f"{what} needs {', '.join(FROZEN_FILES)} to be {how} (spec 5.3: the model is not "
            "changed after the freeze). Restore them, or use --models without bayes; "
            f"GBCI_ALLOW_UNFROZEN=1 is for tests only. {SUPPORTED_FREEZE}")
    return state


def retro_splits(profile: DatasetProfile) -> dict[str, tuple[int, ...]] | None:
    """Origin splits of the retrospective GBCI check (spec 5.5); None when horizon < 10.

    The takeover dataset (WHO) reports dev and test origins separately, plus all."""
    if profile.horizon < 10:
        return None
    if profile.takeover:
        return {"dev": DEV_ORIGINS, "test": TEST_ORIGINS, "all": profile.origins}
    return {"all": profile.origins}


# ---------------------------------------------------------------- data

def _today() -> str:
    return date.today().isoformat()


def _refresh(dataset: str) -> None:
    """Download new dated snapshots next to the pinned ones; never overwrite a file."""
    today = _today()
    targets = {"wb": DATA_RAW / f"wb_countries_{today}.json"}
    if dataset == "who":
        targets["owid"] = DATA_RAW / f"owid_breast_{today}.csv"
    elif dataset == "eurostat":
        targets["eurostat"] = DATA_RAW / f"eurostat_breast_{today}.json"
    else:
        print("  gbd: no automatic download (IHME terms); see README for manual steps")
    existing = [str(p) for p in targets.values() if p.exists()]
    if existing:
        raise PipelineError(f"{', '.join(existing)} already exists; refusing to overwrite a "
                            "snapshot (delete it by hand if you really mean to re-download)")
    for key, path in targets.items():
        if key == "owid":
            fetch_owid_snapshot(DATA_RAW, today)
        elif key == "eurostat":
            fetch_eurostat(path)
        else:
            fetch_wb_groups(path)
        print(f"  downloaded {path}")
    print("  note: the pipeline reads only the pinned snapshots; to use the new files set "
          + ", ".join(f"config.SNAPSHOTS[{k!r}] = {p.name!r}" for k, p in targets.items())
          + " in src/gbci/config.py")


def stage_data(run: Run) -> None:
    if run.refresh:
        _refresh(run.dataset)
    long_df, excl, imp = load_long(run.dataset)
    groups = read_groups(snapshot_path("wb"))
    codes = pd.DataFrame({"code": sorted(long_df.unique_id.unique())})
    _write(long_df, run.out / "clean_long.csv")
    _write(excl, run.out / "exclusions.csv")
    _write(imp, run.out / "imputations.csv")
    nofill, nofill_excl, _ = load_long(run.dataset, max_gap_fill=0)
    _write(nofill, run.out / "clean_long_nofill.csv")
    _write(attach_groups(codes, groups), run.out / "groups.csv")
    print(f"[data] {run.dataset}: {len(codes)} countries, {long_df.ds.min()}-{long_df.ds.max()}, "
          f"{len(excl)} excluded; {len(imp)} imputed country-years in "
          f"{imp.unique_id.nunique()} countries -> {run.out}")
    print(f"  without gap filling (nofill sensitivity): {nofill.unique_id.nunique()} countries, "
          f"{len(nofill_excl)} excluded")
    if run.dataset == "eurostat":
        c = eurostat_status_counts(snapshot_path("eurostat"), snapshot_path("wb"))
        print(f"  Eurostat status flags (used as final values): all cells {c['all']}, "
              f"country-level cells {c['countries']} (p = provisional, "
              "d = definition differs)")


# ---------------------------------------------------------------- backtest

def _backtest(long_df: pd.DataFrame, models, profile: DatasetProfile, origins, horizon: int,
              min_train: int, label: str, imputations: pd.DataFrame | None = None) -> pd.DataFrame:
    frames = []
    for m in models:
        if m in ("ensemble", "bayes"):  # ensemble is built below; bayes has its own runner
            continue
        t0 = time.perf_counter()
        bt = run_backtest(long_df, {m: get_forecaster(m, profile)}, origins, horizon, min_train,
                          imputations)
        print(f"  [{label}] {m}: {len(bt)} rows, {time.perf_counter() - t0:.1f}s")
        frames.append(bt)
    bt = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if "ensemble" in models:
        if all(m in models for m in ENSEMBLE_MEMBERS) and len(bt):
            bt = add_ensemble(bt, ENSEMBLE_MEMBERS)
        else:
            print(f"  [{label}] ensemble: skipped (needs all of {list(ENSEMBLE_MEMBERS)})")
    return bt


def _run_bayes(run: Run, long_df: pd.DataFrame, imp: pd.DataFrame | None, origins,
               label: str):
    """Bayesian backtest on ``origins`` (rows, retro probabilities, diagnostics)."""
    p = run.profile
    kw = bayes_settings()
    print(f"  [{label}] bayes settings: {kw}")
    t0 = time.perf_counter()
    rows, probs, diag = run_backtest_bayes(long_df, _read_groups(run), origins, p.horizon,
                                           p.min_train, imp, kw, label=run.dataset)
    from gbci.models.bayes import convergence_issues

    n_bad = n_div = 0
    for _, d in diag.groupby("origin"):
        bad, nd = convergence_issues(d, kw["rhat_max"], kw["num_chains"])
        n_bad, n_div = n_bad + len(bad), n_div + nd
    print(f"  [{label}] bayes: {len(rows)} rows, {diag.origin.nunique()} fits, "
          f"{time.perf_counter() - t0:.1f}s; {n_bad} flagged R-hat, {n_div} divergent "
          "transitions (bayes_diagnostics.csv)")
    return rows, probs, diag


def _retro_sample_set(long_df: pd.DataFrame, imp: pd.DataFrame | None,
                      bt: pd.DataFrame) -> pd.DataFrame:
    keys = bt[["unique_id", "origin"]].drop_duplicates()
    return retro_samples(long_df, imp if imp is not None else NO_IMPUTATIONS, keys, horizon=10)


def _retro_probs(bt: pd.DataFrame, samples: pd.DataFrame,
                 bayes_probs: pd.DataFrame | None) -> pd.DataFrame:
    """Gaussian probabilities for every non-bayes model plus the draw-based bayes ones."""
    parts = [retro_probs_gaussian(bt[bt.model != "bayes"], samples)]
    if bayes_probs is not None and len(bayes_probs):
        parts.append(bayes_probs[PROB_COLS])
    return pd.concat(parts, ignore_index=True)


def _backtest_bayes_dev(run: Run) -> dict:
    """Development runs (spec 5.3): bayes only, on DEV_ORIGINS, into ``bayes_dev/``."""
    if "bayes" not in run.models:
        raise PipelineError("--bayes-origins dev runs only the bayes model, which is not in the "
                            "model set")
    if not run.profile.takeover:
        raise PipelineError(f"--bayes-origins dev: the development origins {list(DEV_ORIGINS)} "
                            f"are WHO origins (spec 5.3), not {run.dataset}")
    p = run.profile
    long_df = _read_long(run)
    imp = _read_imputations(run)
    clear_stage_outputs(run.out, "bayes_dev")
    rows, probs, diag = _run_bayes(run, long_df, imp, DEV_ORIGINS, f"dev h{p.horizon}")
    if rows.empty:
        raise PipelineError(f"no eligible bayes folds at the dev origins {list(DEV_ORIGINS)} "
                            f"for {run.dataset}")
    dev = run.out / "bayes_dev"
    _write(rows, dev / f"backtest_h{p.horizon}.csv")
    _write(probs, dev / "retro_probs.csv")
    _write(diag, dev / "bayes_diagnostics.csv")
    print(f"[backtest] {run.dataset}: bayes on dev origins {sorted(rows.origin.unique())}, "
          f"{rows.unique_id.nunique()} countries; other models and the long horizon skipped "
          f"-> {dev}")
    return {"bayes_freeze": freeze_state()}  # dev runs need no freeze; recorded all the same


def stage_backtest(run: Run) -> dict | None:
    """Returns the manifest record (``bayes_freeze``) when bayes is fitted, else None."""
    if run.bayes_origins == "dev":
        return _backtest_bayes_dev(run)
    p = run.profile
    with_bayes = "bayes" in run.models
    freeze = None
    if with_bayes:  # refuse before any model runs
        freeze = require_frozen(f"the bayes backtest on {run.dataset} origins {list(p.origins)}")
    long_df = _read_long(run)
    imp = _read_imputations(run)
    clear_stage_outputs(run.out, "backtest")
    bt = _backtest(long_df, run.models, p, p.origins, p.horizon, p.min_train, f"h{p.horizon}", imp)
    bayes_probs = None
    if with_bayes:
        rows, bayes_probs, diag = _run_bayes(run, long_df, imp, p.origins, f"h{p.horizon}")
        bt = pd.concat([bt, rows], ignore_index=True) if len(bt) else rows
        _write(diag, run.out / "bayes_diagnostics.csv")
    if bt.empty:
        raise PipelineError(f"backtest produced no rows for {run.dataset} (no eligible folds)")
    _write(bt, run.backtest_path(p.horizon))
    msg = (f"[backtest] {run.dataset}: {bt.model.nunique()} models, {bt.unique_id.nunique()} "
           f"countries, {bt.origin.nunique()} origins, h<= {p.horizon}")
    if retro_splits(p) is not None:
        samples = _retro_sample_set(long_df, imp, bt)
        _write(_retro_probs(bt, samples, bayes_probs), run.out / "retro_probs.csv")
    else:
        print(f"  retro_probs: skipped (horizon {p.horizon} < 10)")

    if p.long_horizon:
        n = long_df.groupby("unique_id").size()
        long_ids = n[n >= p.long_min_years].index
        cands = tuple(m for m in run.models if m in CANDIDATES)  # never bayes
        lbt = _backtest(long_df[long_df.unique_id.isin(long_ids)], cands, p, p.long_origins,
                        p.long_horizon, p.min_train, f"h{p.long_horizon}", imp
                        ) if len(long_ids) else None
        if lbt is None or lbt.empty:
            print(f"  [h{p.long_horizon}] skipped: no country with >= {p.long_min_years} years "
                  "and a full long-horizon fold")
        else:
            _write(lbt, run.backtest_path(p.long_horizon))
            msg += f"; h{p.long_horizon}: {lbt.unique_id.nunique()} countries"
    print(msg + f" -> {run.out}")
    return {"bayes_freeze": freeze} if freeze is not None else None


# ---------------------------------------------------------------- evaluate

def _read_backtest(run: Run, h: int) -> pd.DataFrame:
    path = run.backtest_path(h)
    if not path.exists():
        raise PipelineError(f"{path} not found; run the backtest stage first")
    return pd.read_csv(path, dtype={"unique_id": str})


def _dm_table(bt: pd.DataFrame, cands, best: str, horizons) -> pd.DataFrame:
    """Each candidate vs the selected model and vs drift, per horizon and loss.

    mean_loss_diff_model_minus_ref = mean over countries of loss(model) - loss(reference);
    negative (and negative t) means ``model`` is more accurate than ``reference``.
    p_t_holm is p_t Holm-adjusted over all comparisons at the same horizon and loss.
    """
    rows = []
    refs = [best] + (["drift"] if "drift" in cands and best != "drift" else [])
    for h in horizons:
        for ref in refs:
            for m in cands:
                if m == ref or (ref == "drift" and m == best):
                    continue  # self-comparison, or the mirror of (drift vs best)
                for loss in ("squared", "absolute"):
                    r = country_dm(bt, m, ref, h=h, loss=loss)
                    rows.append(dict(h=h, model=m, reference=ref, loss=loss,
                                     mean_loss_diff_model_minus_ref=r.pop("mean_d"), **r))
    t2 = pd.DataFrame(rows)
    if len(t2):
        t2.insert(t2.columns.get_loc("p_t") + 1, "p_t_holm",
                  t2.groupby(["h", "loss"], group_keys=False).p_t.apply(holm))
    return t2


def _dm_bayes_table(bt: pd.DataFrame, best: str, horizons) -> pd.DataFrame:
    """T2b: bayes vs the selected model and vs drift, per horizon and loss, in T2's columns.

    A separate family from T2 (whose comparisons and Holm adjustment are unchanged):
    p_t_holm is p_t Holm-adjusted over the T2b comparisons at the same horizon and loss."""
    present = set(bt.model)
    refs = [r for r in dict.fromkeys([best, "drift"]) if r in present]
    rows = []
    for h in horizons:
        for ref in refs:
            for loss in ("squared", "absolute"):
                r = country_dm(bt, "bayes", ref, h=h, loss=loss)
                rows.append(dict(h=h, model="bayes", reference=ref, loss=loss,
                                 mean_loss_diff_model_minus_ref=r.pop("mean_d"), **r))
    t2 = pd.DataFrame(rows)
    if len(t2):
        t2.insert(t2.columns.get_loc("p_t") + 1, "p_t_holm",
                  t2.groupby(["h", "loss"], group_keys=False).p_t.apply(holm))
    return t2


def _stored_bayes_probs(run: Run, warn: bool = True) -> pd.DataFrame | None:
    path = run.out / "retro_probs.csv"
    probs = pd.read_csv(path, dtype={"unique_id": str}) if path.exists() else None
    if probs is None or not (probs.model == "bayes").any():
        if warn:
            print(f"  warning: no bayes probabilities in {path}; rerun the backtest stage with "
                  "bayes")
        return None
    return probs[probs.model == "bayes"]


def _retro_tables(run: Run, samples: pd.DataFrame, probs: pd.DataFrame, splits) -> None:
    """T9 (confusion matrix, Brier with country-bootstrap interval) and T9b (calibration),
    each per origin split."""
    t9 = retro_scores(samples, probs, splits)
    _write(t9, run.tables / "T9_retro_scores.csv")
    cal = []
    for name, origins in splits.items():
        sub = samples[samples.origin.isin(origins)]
        c = retro_calibration(sub, probs[probs.origin.isin(origins)])
        c.insert(1, "split", name)
        cal.append(c)
    _write(pd.concat(cal, ignore_index=True), run.tables / "T9b_retro_calibration.csv")
    for name, origins in splits.items():
        n = samples.origin.isin(origins)
        print(f"  retro check ({name}): {int(n.sum())} samples, {int(samples.label[n].sum())} "
              "on track; Brier " + ", ".join(
                  f"{r.model} {r.brier:.3f}" for r in t9[t9.split == name].itertuples()))


def stage_evaluate(run: Run) -> None:
    p = run.profile
    long_df = _read_long(run)
    bt = _read_backtest(run, p.horizon)
    clear_stage_outputs(run.out, "evaluate")
    kept_bayes_probs = None  # stored bayes probabilities, kept in retro_probs.csv but unused
    if "bayes" not in run.models and (bt.model == "bayes").any():
        print("  note: bayes is not in the model set; its backtest rows are ignored")
        bt = bt[bt.model != "bayes"].reset_index(drop=True)
        kept_bayes_probs = _stored_bayes_probs(run, warn=False)
    present = set(bt.model)
    cands = [m for m in CANDIDATES if m in present]
    scales = mase_scales(long_df, p.origins)
    scores = score(bt, scales, cands)
    hs = report_horizons(p.horizon)
    _write(scores, run.tables / "scores_by_h.csv")
    _write(scores[scores.h.isin(hs)].reset_index(drop=True), run.tables / "T1_scores.csv")

    best, second = select_model(scores, cands, h=p.horizon)
    with_bayes = "bayes" in run.models and "bayes" in present
    splits = retro_splits(p)
    samples = probs = None
    if splits is not None:
        samples = _retro_sample_set(long_df, _read_imputations(run), bt)
        probs = _retro_probs(bt, samples, _stored_bayes_probs(run) if with_bayes else None)
        _write(probs if kept_bayes_probs is None else
               pd.concat([probs, kept_bayes_probs], ignore_index=True), run.out / "retro_probs.csv")
        _retro_tables(run, samples, probs, splits)
    else:
        print(f"  retro check (T9, T9b): skipped (horizon {p.horizon} < 10)")
    tk = None
    if p.takeover and with_bayes and samples is not None:
        test_scales = mase_scales(long_df, TEST_ORIGINS)
        tk = takeover(bt, test_scales, samples, probs, reference=best)
        # test origins only, on the cells the takeover compares (T1b pools dev + test)
        t1t = scores_on_takeover_cells(bt, test_scales, [*cands, "bayes"], best)
        _write(t1t[t1t.h == p.horizon].reset_index(drop=True), run.tables / "T1b_scores_test.csv")
        # the decision row ("test") plus post hoc leave-one-origin-out / single-origin rows
        _write(takeover_by_origin_subset(bt, test_scales, samples, probs, best),
               run.tables / "T1b_takeover_by_origin_subset.csv")
        print(f"  takeover (test origins {tk['origins']}, h={p.horizon}): bayes vs {best}: "
              f"MASE {tk['mase_prop']:.3f} vs {tk['mase_ref']:.3f} ({tk['pass_mase']}), "
              f"cov95 {tk['cov95_prop']:.3f} vs {tk['cov95_ref']:.3f} ({tk['pass_cov']}), "
              f"Brier {tk['brier_prop']:.3f} vs {tk['brier_ref']:.3f} ({tk['pass_brier']}) "
              f"-> takeover {tk['takeover']}")
    write_selection(run.out / "selection.json", best, second, scores[scores.h == p.horizon],
                    h=p.horizon, takeover=tk)
    dm_models = cands + (["hybrid"] if "hybrid" in present else [])  # compared, never selected
    _write(_dm_table(bt, dm_models, best, hs), run.tables / "T2_dm.csv")
    if with_bayes:  # bayes is reported, never selected: separate tables
        t1b = score(bt, scales, [*cands, "bayes"])
        _write(t1b[t1b.h.isin(hs)].reset_index(drop=True), run.tables / "T1b_scores_with_bayes.csv")
        _write(_dm_bayes_table(bt, best, hs), run.tables / "T2b_dm_bayes.csv")

    if "hybrid" in present:
        t4 = score(bt, scales, ["hybrid", *cands])
        _write(t4[t4.h.isin(hs)].reset_index(drop=True), run.tables / "T4_hybrid.csv")
    else:
        print("  T4_hybrid: skipped (hybrid not in the backtest)")

    lpath = run.backtest_path(p.long_horizon) if p.long_horizon else None
    if lpath is not None and lpath.exists():
        lbt = _read_backtest(run, p.long_horizon)
        lc = [m for m in CANDIDATES if m in set(lbt.model)]
        t5 = score(lbt, mase_scales(long_df, p.long_origins), lc)
        keep = sorted({*(h for h in LONG_REPORT_H if h <= p.long_horizon), p.long_horizon})
        _write(t5[t5.h.isin(keep)].reset_index(drop=True), run.tables / "T5_long_h.csv")
    else:
        print("  T5_long_h: skipped (no long-horizon backtest for this dataset)")

    s = scores[scores.h == p.horizon].set_index("model")
    print(f"[evaluate] {run.dataset}: best={best} (MASE {s.mase[best]:.3f}), "
          f"second={second} (MASE {s.mase[second]:.3f}) at h={p.horizon} -> {run.out}")


# ---------------------------------------------------------------- project

def stage_project(run: Run) -> dict | None:
    """Assessments with the main model (selection ``main_model``: the takeover winner, else
    the pre-registered best). When bayes was backtested but is not the main model, its own
    assessment (T3_assessment_bayes) joins the agreement table as analysis "bayes". Without
    bayes in the model set, bayes is never fitted: a bayes takeover falls back to the
    pre-registered best. Returns the manifest record (``bayes_freeze``) when bayes is fitted."""
    if not run.profile.project:
        clear_stage_outputs(run.out, "project")
        print(f"[project] {run.dataset}: skipped (no GBCI assessment for this dataset)")
        return
    sel = run.out / "selection.json"
    if not sel.exists():
        raise PipelineError(f"{sel} not found; run the evaluate stage first")
    best, _ = read_selection(sel)
    main_model = read_main_model(sel)
    with_bayes = "bayes" in run.models
    if main_model == "bayes" and not with_bayes:
        print(f"  note: {sel} names bayes (takeover) as the main model, but bayes is not in "
              f"the model set; using the pre-registered best {best}")
        main_model = best
    bayes_extra = (main_model != "bayes" and with_bayes
                   and _has_bayes_rows(run.out, run.profile.horizon))
    groups = freeze = None
    if main_model == "bayes" or bayes_extra:
        freeze = require_frozen(f"the bayes projection on {run.dataset}")
        groups = _read_groups(run)
    long_df = _read_long(run)
    nofill_path = run.out / "clean_long_nofill.csv"
    nofill = _read_long(run, nofill_path.name) if nofill_path.exists() else None
    if nofill is None:
        print(f"  nofill: skipped ({nofill_path} not found; run the data stage)")
    imp = _read_imputations(run)
    # the long-chain outputs refit the main bayes fit: kept only while bayes is the main model
    carry = main_model == "bayes"
    diag_path = run.out / "bayes_diagnostics_project.csv"
    clear_stage_outputs(run.out, "project",
                        keep=(*(LONGCHAIN_OUTPUTS if carry else ()), diag_path.name))
    kw, diags = bayes_settings(), []
    res = run_assessments(long_df, sel, run.profile, nofill_df=nofill, imputations=imp,
                          main_model=main_model if main_model != best else None, groups=groups,
                          bayes_kwargs=kw, diagnostics=diags)
    if bayes_extra:
        res["bayes"] = assess_bayes(long_df, groups, imp, end_year=END_YEAR, profile=run.profile,
                                    bayes_kwargs=kw, diagnostics=diags, analysis="bayes")
    for name, df in res.items():
        _write(df, run.tables / f"T3_assessment_{name}.csv")
    pre_agree = None
    if "preregistered" in res:  # takeover: keep the pre-registered model's sensitivity analyses
        pre_tabs, pre_agree = preregistered_sensitivity(long_df, res, best, run.profile,
                                                        nofill_df=nofill, imputations=imp)
        for name, df in pre_tabs.items():
            _write(df, run.tables / f"T3_preregistered_{name}.csv")
        _write(pre_agree, run.tables / "T3b_preregistered_agreement.csv")
    seed_counts = None
    if main_model == "bayes":  # Monte Carlo sensitivity of the main bayes assessment
        per, seed_counts = bayes_seed_sensitivity(long_df, groups, imp, res["main"], run.profile,
                                                  bayes_kwargs=kw, seeds=BAYES_SENSITIVITY_SEEDS,
                                                  diagnostics=diags)
        _write(per, run.tables / "T3_bayes_seed_sensitivity.csv")
        _write(seed_counts, run.tables / "T3_bayes_seed_sensitivity_counts.csv")
    agree = sensitivity_agreement(res)
    _write(agree, run.tables / "T3b_sensitivity_agreement.csv")
    fc = get_forecaster(main_model, run.profile, groups=groups, missing=imp)
    path = project(long_df, fc, END_YEAR)
    _write(path, run.out / "projection_main.csv")
    t8 = required_decline(long_df, imp, res["main"], checkpoints=CHECKPOINTS)
    _write(t8, run.tables / "T8_required_decline.csv")
    write_project_diagnostics(diag_path, diags, keep_longchain=carry)
    main_ = res["main"]
    on = {y: int((main_[main_.year == y].p_on_track >= 0.5).sum()) for y in CHECKPOINTS}
    n = main_.unique_id.nunique()
    who = main_model + (f" (takeover; pre-registered {best})" if main_model != best else "")
    print(f"[project] {run.dataset}: {who}, {n} countries; p_on_track >= 0.5: "
          + ", ".join(f"{k} in {y}" for y, k in on.items()) + f" -> {run.out}")
    for r in agree.itertuples():
        print(f"  {r.analysis} {r.year}: {r.on_track_alt} on track (main {r.on_track_main}), "
              f"same call {r.frac_same_class:.0%}, kappa {r.kappa:.2f}, n={r.n_countries}")
    if pre_agree is not None:
        for r in pre_agree.itertuples():
            print(f"  pre-registered {best}, {r.analysis} {r.year}: {r.on_track_alt} on track "
                  f"({best} {r.on_track_main}), same call {r.frac_same_class:.0%}, "
                  f"kappa {r.kappa:.2f}, n={r.n_countries}")
    if seed_counts is not None:
        for r in seed_counts.itertuples():
            print(f"  bayes seed {r.seed} {r.year}: {r.on_track} on track; converged countries "
                  f"{r.n_converged}/{r.n_countries}, of them {r.on_track_converged} on track; "
                  f"converged in every seed {r.n_converged_all_seeds}, of them "
                  f"{r.on_track_converged_all_seeds} on track")
    gap = t8.gap_2040_pct.dropna()
    print(f"  T8 required decline: {len(t8)} countries, median gap to the 2040 requirement "
          f"{gap.median():+.2f} points/yr" if len(gap) else f"  T8 required decline: {len(t8)} "
          "countries")
    return {"bayes_freeze": freeze} if freeze is not None else None


def write_project_diagnostics(path: Path, diags: list[pd.DataFrame],
                              keep_longchain: bool = True) -> None:
    """Write the project stage's bayes diagnostics to ``path``. With ``keep_longchain`` (the
    main model is still bayes) any rows of the post-freeze long-chain refit (``analysis ==
    "longchain"``, written by ``stage_longchain``) already in ``path`` are kept after them.
    Rows of earlier project runs are dropped, and with nothing to write the file is removed."""
    keep = pd.DataFrame()
    if keep_longchain and path.exists():
        old = pd.read_csv(path)
        if "analysis" in old:
            keep = old[old.analysis == "longchain"]
    parts = [*diags, keep] if len(keep) else list(diags)
    if not parts:
        path.unlink(missing_ok=True)
        return
    _write(pd.concat(parts, ignore_index=True), path)


# ---------------------------------------------------------------- report

def stage_report(run: Run) -> None:
    from gbci.report import make_report  # matplotlib only when needed

    clear_stage_outputs(run.out, "report")
    written, skipped = make_report(run.out, run.profile)
    print(f"[report] {run.dataset}: {len(written)} figures -> {run.out / 'figures'}"
          + (f"; skipped {', '.join(skipped)}" if skipped else ""))


# ---------------------------------------------------------------- longchain (post freeze)

def stage_longchain(run: Run) -> dict:
    """Post-freeze sensitivity analysis, not part of ``all``: the main bayes projection
    (selection ``main_model`` must be bayes) refitted with 4 chains x (4000 warmup + 8000
    samples), seed 42, every other setting as frozen (``longchain_settings``), next to a
    refit of the main fit with the frozen settings (identical to T3_assessment_main).

    Writes T3_bayes_longchain.csv (per country and year), T3_bayes_longchain_counts.csv and
    T3_bayes_derived_rhat.csv (split R-hat / ESS of the derived quantities over all draws,
    both fits), and adds the long fit's diagnostics to bayes_diagnostics_project.csv as
    analysis "longchain". Returns the manifest record."""
    if "bayes" not in run.models:
        raise PipelineError("longchain refits the bayes model, which is not in the model set")
    sel = run.out / "selection.json"
    if not sel.exists():
        raise PipelineError(f"{sel} not found; run the evaluate stage first")
    if read_main_model(sel) != "bayes":
        raise PipelineError(f"longchain refits the main bayes projection, but the main model "
                            f"in {sel} is {read_main_model(sel)!r}")
    freeze = require_frozen(f"the long-chain bayes refit on {run.dataset}")
    long_df, imp, groups = _read_long(run), _read_imputations(run), _read_groups(run)
    clear_stage_outputs(run.out, "longchain")
    base_kw, long_kw = bayes_settings(), longchain_settings()
    print(f"  [longchain] main settings: {base_kw}")
    print(f"  [longchain] long settings: {long_kw}")
    derived, diags, wall = [], [], {}
    t0 = time.perf_counter()
    main_t3 = assess_bayes(long_df, groups, imp, end_year=END_YEAR, profile=run.profile,
                           bayes_kwargs=base_kw, derived=derived, analysis="main")
    wall["main_refit_s"] = round(time.perf_counter() - t0, 1)
    t0 = time.perf_counter()
    long_t3 = assess_bayes(long_df, groups, imp, end_year=END_YEAR, profile=run.profile,
                           bayes_kwargs=long_kw, diagnostics=diags, derived=derived,
                           analysis="longchain")
    wall["longchain_s"] = round(time.perf_counter() - t0, 1)
    stored = run.tables / "T3_assessment_main.csv"
    same = None
    if stored.exists():
        old = pd.read_csv(stored, dtype={"unique_id": str}).set_index(["unique_id", "year"])
        new = main_t3.set_index(["unique_id", "year"])
        same = bool(old.p_on_track.reindex(new.index).equals(new.p_on_track))
        print(f"  [longchain] main refit identical to {stored.name}: {same}")
    else:
        print(f"  warning: {stored} not found; the main refit cannot be checked against the "
              "main assessment (main_refit_identical: null in the manifest)")
    per, counts = longchain_comparison(main_t3, long_t3)
    _write(per, run.tables / "T3_bayes_longchain.csv")
    _write(counts, run.tables / "T3_bayes_longchain_counts.csv")
    der = pd.concat(derived, ignore_index=True).rename(columns={"analysis": "fit"})
    _write(der[["fit", "unique_id", "quantity", "rhat", "ess"]],
           run.tables / "T3_bayes_derived_rhat.csv")
    dpath = run.out / "bayes_diagnostics_project.csv"
    old_diag = pd.read_csv(dpath) if dpath.exists() else pd.DataFrame()
    if len(old_diag) and "analysis" in old_diag:
        old_diag = old_diag[old_diag.analysis != "longchain"]
    _write(pd.concat([old_diag, *diags], ignore_index=True), dpath)
    for r in counts.itertuples():
        print(f"  [longchain] {r.year}: on track main {r.on_track_main}, long "
              f"{r.on_track_longchain}; converged main {r.n_converged_main}, long "
              f"{r.n_converged_longchain} of {r.n_countries}; {r.n_calls_changed} calls changed "
              f"({r.calls_changed or '-'})")
    for f, g in der.groupby("fit", sort=False):
        bad = g[g.rhat > long_kw["rhat_max"]]
        print(f"  [longchain] derived quantities, {f} fit: max R-hat {g.rhat.max():.4f}, "
              f"{bad.unique_id.nunique()} countries with any R-hat > {long_kw['rhat_max']}, "
              f"min ESS {g.ess.min():.0f}")
    print(f"  [longchain] wall time: {wall}")
    return {"bayes_freeze": freeze, "settings": long_kw, "wall_time": wall,
            "main_refit_identical": same}


STAGE_FUNCS = {"data": stage_data, "backtest": stage_backtest, "evaluate": stage_evaluate,
               "project": stage_project, "report": stage_report, "longchain": stage_longchain}


# ---------------------------------------------------------------- crossdataset

def stage_crossdataset(out: Path) -> dict | None:
    """T6/T6b (rank agreement), the pre-registered T7/F7 and the post hoc T7b, under
    ``<out>/cross``. T7 and T7b have separate inputs, so either can run without the other.
    When T7b fits bayes, the freeze is checked before anything is written. Every earlier
    cross file is deleted first. Returns the manifest record (``bayes_freeze``) when T7b fits
    bayes, else None."""
    from gbci.crossval import rank_agreement, rank_table

    scores, hs = {}, {}
    for ds in PROFILES:
        t1, sel = out / ds / "tables" / "T1_scores.csv", out / ds / "selection.json"
        if t1.exists() and sel.exists():
            scores[ds] = pd.read_csv(t1)
            hs[ds] = int(json.loads(sel.read_text())["h"])
    if len(scores) < 2:
        raise PipelineError(f"crossdataset needs outputs for at least 2 datasets under {out}/ "
                            f"(found: {sorted(scores) or 'none'}); run `all` per dataset first")
    t7b_models = _t7b_models(out)
    freeze = None
    if t7b_models is not None and "bayes" in t7b_models:  # refuse before writing anything
        freeze = require_frozen("the bayes WHO-vs-GBD comparison (T7b)")
    cross = out / "cross"
    clear_stage_outputs(cross, "crossdataset")
    ranks = rank_table(scores, CANDIDATES, hs)
    agree = rank_agreement(ranks)
    _write(ranks, cross / "T6_ranks.csv")
    _write(agree, cross / "T6b_rank_agreement.csv")
    print(f"[crossdataset] datasets: {', '.join(scores)} -> {cross}")
    for r in agree.itertuples():
        print(f"  Spearman {r.ds_a} vs {r.ds_b}: rho={r.spearman_rho:.3f} (n_models={r.n_models})")
    _preregistered_t7(out, cross)
    if t7b_models is None:
        print("  T7b skipped: who and gbd clean_long.csv and selection.json are needed")
    else:
        _same_model_t7b(out, cross, t7b_models)
    return {"bayes_freeze": freeze} if freeze is not None else None


def _preregistered_t7(out: Path, cross: Path) -> None:
    """T7/F7: WHO vs GBD with each dataset's pre-registered best model (spec 5.6)."""
    from gbci.crossval import assessment_agreement

    t3 = {ds: out / ds / "tables" / "T3_assessment_main.csv" for ds in ("who", "gbd")}
    if not all(p.exists() for p in t3.values()):
        print("  T7/F7 skipped: GBD outputs are missing (need who and gbd "
              "tables/T3_assessment_main.csv); run the gbd pipeline once the IHME file is in place")
        return
    pre = {ds: _preregistered_assessment(out / ds) for ds in ("who", "gbd")}
    if any(v is None for v in pre.values()):
        print("  T7/F7 skipped: the pre-registered assessment is missing for "
              f"{', '.join(ds for ds, v in pre.items() if v is None)} (a takeover moved the main "
              "assessment; tables/T3_assessment_preregistered.csv is needed)")
        return
    (a, ma), (b, mb) = pre["who"], pre["gbd"]
    res = assessment_agreement(a, b, year=END_YEAR)
    res = dict(res, model_who=ma, model_gbd=mb)
    (cross / "T7_who_vs_gbd.json").write_text(json.dumps(res, indent=2))
    from gbci.report import plot_who_vs_gbd

    plot_who_vs_gbd(a, b, END_YEAR, cross / "F7_who_vs_gbd_p.png")
    print(f"  WHO ({ma}, pre-registered) vs GBD ({mb}) p_on_track {END_YEAR}: {res}")


def _preregistered_assessment(d: Path) -> tuple[pd.DataFrame, str] | None:
    """The assessment of the dataset's pre-registered best model (spec 5.6: T7 stays the
    pre-registered comparison whatever the takeover), with that model's name.

    Without a takeover that is ``T3_assessment_main.csv``; after one it is
    ``T3_assessment_preregistered.csv``, or the main table if the project stage fell back to
    the pre-registered best (bayes not in the model set). None if neither holds."""
    best, _ = read_selection(d / "selection.json")
    tables = d / "tables"
    main_t3 = pd.read_csv(tables / "T3_assessment_main.csv", dtype={"unique_id": str})
    if read_main_model(d / "selection.json") == best:
        return main_t3, best
    pre = tables / "T3_assessment_preregistered.csv"
    if pre.exists():
        t = pd.read_csv(pre, dtype={"unique_id": str})
        if set(t.model) == {best}:
            return t, best
    if "model" in main_t3 and set(main_t3.model) == {best}:
        return main_t3, best
    return None


def _t7b_models(out: Path) -> list[str] | None:
    """The models T7b applies to both datasets: the pre-registered choices always, then any
    main model a takeover added, then bayes when both backtests include it. None when the
    inputs (who and gbd clean_long.csv and selection.json) are missing."""
    dss = ("who", "gbd")
    if not all((out / ds / f).exists() for ds in dss for f in ("clean_long.csv",
                                                               "selection.json")):
        return None
    bests = [read_selection(out / ds / "selection.json")[0] for ds in dss]
    mains = [read_main_model(out / ds / "selection.json") for ds in dss]
    with_bayes = all(_has_bayes_rows(out / ds, PROFILES[ds].horizon) for ds in dss)
    return list(dict.fromkeys(bests + mains + (["bayes"] if with_bayes else [])))


def _same_model_t7b(out: Path, cross: Path, models: list[str]) -> None:
    """Post-hoc T7b: WHO vs GBD with each of ``models`` (``_t7b_models``) applied to both.
    The caller has checked the freeze when bayes is among them."""
    from gbci.crossval import same_model_comparison

    dss = ("who", "gbd")
    longs = {ds: out / ds / "clean_long.csv" for ds in dss}
    groups_by_ds = missing_by_ds = None
    if "bayes" in models:
        groups_by_ds = {ds: _groups_series(out / ds / "groups.csv") for ds in dss}
        imps = {ds: out / ds / "imputations.csv" for ds in dss}
        missing_by_ds = {ds: pd.read_csv(p, dtype={"unique_id": str}) if p.exists() else None
                         for ds, p in imps.items()}
    diags = []
    table, assessed = same_model_comparison(
        {ds: pd.read_csv(p, dtype={"unique_id": str}) for ds, p in longs.items()},
        models, year=END_YEAR, groups_by_ds=groups_by_ds, missing_by_ds=missing_by_ds,
        diagnostics=diags)
    _write(table, cross / "T7b_same_model.csv")
    if diags:
        _write(pd.concat(diags, ignore_index=True), cross / "bayes_diagnostics_cross.csv")
    for (m, ds), df in assessed.items():
        _write(df, cross / f"T7b_assess_{m}_{ds}.csv")
    for r in table.itertuples():
        print(f"  T7b (post hoc) {r.model} on both: n={r.n_countries}, r={r.pearson_r:.3f}, "
              f"kappa={r.kappa:.2f}, on track who/gbd {r.on_track_who}/{r.on_track_gbd}")


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="python -m gbci.pipeline", description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=[*STAGES, "all", "crossdataset", "longchain"])
    ap.add_argument("--dataset", choices=sorted(PROFILES), default="who")
    ap.add_argument("--refresh", action="store_true", help="re-download raw snapshots (data stage)")
    ap.add_argument("--out", type=Path, default=None, help=f"output root (default: {OUTPUTS})")
    ap.add_argument("--models", help="comma-separated subset of models")
    ap.add_argument("--bayes-origins", choices=("dev", "all"), default="all",
                    help="dev: backtest stage only; run only bayes, on the development origins "
                         f"{list(DEV_ORIGINS)}, into <out>/<dataset>/bayes_dev/")
    return ap.parse_args(argv)


def _with_wall(extra: dict | None, seconds: float) -> dict:
    """The stage's manifest record plus its wall time in seconds (``wall_s``)."""
    return {**(extra or {}), "wall_s": round(float(seconds), 1)}


def main(argv=None) -> None:
    args = parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)  # progress lines appear in logs as they happen
    try:
        if args.bayes_origins == "dev" and args.stage != "backtest":
            raise PipelineError("--bayes-origins dev applies only to the backtest stage")
        if args.stage == "crossdataset":
            out = Path(args.out or OUTPUTS)
            t0 = time.perf_counter()
            extra = stage_crossdataset(out)
            update_manifest(out / "cross", "crossdataset", None,
                            extra=_with_wall(extra, time.perf_counter() - t0))
            return
        requested = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else None
        profile = PROFILES[args.dataset]
        run = Run(args.dataset, profile, Path(args.out or OUTPUTS) / args.dataset,
                  model_set(profile, requested), args.refresh, args.bayes_origins)
        if requested is not None and args.out is None:
            print(f"warning: --models without --out is overwriting the official outputs in "
                  f"{run.out}/ with a model subset; pass --out DIR to keep them")
        stages = STAGES if args.stage == "all" else (args.stage,)
        for stage in stages:
            t0 = time.perf_counter()
            extra = STAGE_FUNCS[stage](run)  # the bayes_freeze record, when bayes was fitted
            wall = time.perf_counter() - t0
            update_manifest(run.out, stage, run.dataset, extra=_with_wall(extra, wall))
            print(f"  ({stage}: {wall:.1f}s)")
    except (PipelineError, FileNotFoundError, FileExistsError) as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
