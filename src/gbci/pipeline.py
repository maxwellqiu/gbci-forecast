"""Command-line pipeline.

    python -m gbci.pipeline {data,backtest,evaluate,project,report,all,crossdataset}
        [--dataset who|gbd|eurostat] [--refresh] [--out DIR] [--models a,b,...]

Every stage reads its settings from ``PROFILES[dataset]`` and writes under
``<out>/<dataset>/`` (default ``outputs/<dataset>/``). ``crossdataset`` compares whatever
datasets already have outputs under ``<out>/`` and writes ``<out>/cross/``.
"""
import argparse
import math
import sys
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

from gbci.backtest import run_backtest
from gbci.config import (
    CANDIDATES, CHECKPOINTS, DATA_RAW, ENSEMBLE_MEMBERS, OUTPUTS, PROFILES,
    DatasetProfile,
)
from gbci.data import attach_groups, fetch_owid_snapshot, fetch_wb_groups, read_groups
from gbci.evaluate import (
    country_dm, holm, mase_scales, read_selection, score, select_model, write_selection,
)
from gbci.models.ensemble import add_ensemble
from gbci.models.registry import get_forecaster
from gbci.project import project, run_assessments, sensitivity_agreement
from gbci.manifest import update_manifest
from gbci.sources import eurostat_status_counts, fetch_eurostat, load_long, snapshot_path

STAGES = ("data", "backtest", "evaluate", "project", "report")
ALL_MODELS = (*CANDIDATES, "hybrid")
LONG_REPORT_H = (1, 5, 10)
END_YEAR = max(CHECKPOINTS)


class PipelineError(Exception):
    """A stage cannot run (missing input, bad option); printed without a traceback."""


@dataclass(frozen=True)
class Run:
    dataset: str
    profile: DatasetProfile
    out: Path
    models: tuple[str, ...]
    refresh: bool = False

    @property
    def tables(self) -> Path:
        return self.out / "tables"

    def backtest_path(self, h: int) -> Path:
        return self.out / f"backtest_h{h}.csv"


def model_set(profile: DatasetProfile, requested: list[str] | None = None) -> tuple[str, ...]:
    """CANDIDATES + hybrid, minus the profile's exclusions, intersected with ``requested``."""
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
        if m == "ensemble":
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


def stage_backtest(run: Run) -> None:
    p = run.profile
    long_df = _read_long(run)
    imp = _read_imputations(run)
    bt = _backtest(long_df, run.models, p, p.origins, p.horizon, p.min_train, f"h{p.horizon}", imp)
    if bt.empty:
        raise PipelineError(f"backtest produced no rows for {run.dataset} (no eligible folds)")
    _write(bt, run.backtest_path(p.horizon))
    msg = (f"[backtest] {run.dataset}: {bt.model.nunique()} models, {bt.unique_id.nunique()} "
           f"countries, {bt.origin.nunique()} origins, h<= {p.horizon}")

    if p.long_horizon:
        n = long_df.groupby("unique_id").size()
        long_ids = n[n >= p.long_min_years].index
        cands = tuple(m for m in run.models if m in CANDIDATES)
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


def stage_evaluate(run: Run) -> None:
    p = run.profile
    long_df = _read_long(run)
    bt = _read_backtest(run, p.horizon)
    present = set(bt.model)
    cands = [m for m in CANDIDATES if m in present]
    scales = mase_scales(long_df, p.origins)
    scores = score(bt, scales, cands)
    hs = report_horizons(p.horizon)
    _write(scores, run.tables / "scores_by_h.csv")
    _write(scores[scores.h.isin(hs)].reset_index(drop=True), run.tables / "T1_scores.csv")

    best, second = select_model(scores, cands, h=p.horizon)
    write_selection(run.out / "selection.json", best, second, scores[scores.h == p.horizon],
                    h=p.horizon)
    dm_models = cands + (["hybrid"] if "hybrid" in present else [])  # compared, never selected
    _write(_dm_table(bt, dm_models, best, hs), run.tables / "T2_dm.csv")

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

def stage_project(run: Run) -> None:
    if not run.profile.project:
        print(f"[project] {run.dataset}: skipped (no GBCI assessment for this dataset)")
        return
    sel = run.out / "selection.json"
    if not sel.exists():
        raise PipelineError(f"{sel} not found; run the evaluate stage first")
    long_df = _read_long(run)
    nofill_path = run.out / "clean_long_nofill.csv"
    nofill = _read_long(run, nofill_path.name) if nofill_path.exists() else None
    if nofill is None:
        print(f"  nofill: skipped ({nofill_path} not found; run the data stage)")
    res = run_assessments(long_df, sel, run.profile, nofill_df=nofill,
                          imputations=_read_imputations(run))
    for name, df in res.items():
        _write(df, run.tables / f"T3_assessment_{name}.csv")
    agree = sensitivity_agreement(res)
    _write(agree, run.tables / "T3b_sensitivity_agreement.csv")
    best, _ = read_selection(sel)
    path = project(long_df, get_forecaster(best, run.profile), END_YEAR)
    _write(path, run.out / "projection_main.csv")
    main_ = res["main"]
    on = {y: int((main_[main_.year == y].p_on_track >= 0.5).sum()) for y in CHECKPOINTS}
    n = main_.unique_id.nunique()
    print(f"[project] {run.dataset}: {best}, {n} countries; p_on_track >= 0.5: "
          + ", ".join(f"{k} in {y}" for y, k in on.items()) + f" -> {run.out}")
    for r in agree.itertuples():
        print(f"  {r.analysis} {r.year}: {r.on_track_alt} on track (main {r.on_track_main}), "
              f"same call {r.frac_same_class:.0%}, kappa {r.kappa:.2f}, n={r.n_countries}")


# ---------------------------------------------------------------- report

def stage_report(run: Run) -> None:
    from gbci.report import make_report  # matplotlib only when needed

    written, skipped = make_report(run.out, run.profile)
    print(f"[report] {run.dataset}: {len(written)} figures -> {run.out / 'figures'}"
          + (f"; skipped {', '.join(skipped)}" if skipped else ""))


STAGE_FUNCS = {"data": stage_data, "backtest": stage_backtest, "evaluate": stage_evaluate,
               "project": stage_project, "report": stage_report}


# ---------------------------------------------------------------- crossdataset

def stage_crossdataset(out: Path) -> None:
    import json

    from gbci.crossval import assessment_agreement, rank_agreement, rank_table

    scores, hs = {}, {}
    for ds in PROFILES:
        t1, sel = out / ds / "tables" / "T1_scores.csv", out / ds / "selection.json"
        if t1.exists() and sel.exists():
            scores[ds] = pd.read_csv(t1)
            hs[ds] = int(json.loads(sel.read_text())["h"])
    if len(scores) < 2:
        raise PipelineError(f"crossdataset needs outputs for at least 2 datasets under {out}/ "
                            f"(found: {sorted(scores) or 'none'}); run `all` per dataset first")
    ranks = rank_table(scores, CANDIDATES, hs)
    agree = rank_agreement(ranks)
    cross = out / "cross"
    _write(ranks, cross / "T6_ranks.csv")
    _write(agree, cross / "T6b_rank_agreement.csv")
    print(f"[crossdataset] datasets: {', '.join(scores)} -> {cross}")
    for r in agree.itertuples():
        print(f"  Spearman {r.ds_a} vs {r.ds_b}: rho={r.spearman_rho:.3f} (n_models={r.n_models})")

    t3 = {ds: out / ds / "tables" / "T3_assessment_main.csv" for ds in ("who", "gbd")}
    if not all(p.exists() for p in t3.values()):
        print("  T7/F7 skipped: GBD outputs are missing (need who and gbd "
              "tables/T3_assessment_main.csv); run the gbd pipeline once the IHME file is in place")
        return
    a, b = (pd.read_csv(t3[d], dtype={"unique_id": str}) for d in ("who", "gbd"))
    res = assessment_agreement(a, b, year=END_YEAR)
    (cross / "T7_who_vs_gbd.json").write_text(json.dumps(res, indent=2))
    from gbci.report import plot_who_vs_gbd

    plot_who_vs_gbd(a, b, END_YEAR, cross / "F7_who_vs_gbd_p.png")
    print(f"  WHO vs GBD p_on_track {END_YEAR}: {res}")
    _same_model_t7b(out, cross)


def _same_model_t7b(out: Path, cross: Path) -> None:
    """Post-hoc T7b: WHO vs GBD with each dataset's selected model applied to both."""
    from gbci.crossval import same_model_comparison

    longs = {ds: out / ds / "clean_long.csv" for ds in ("who", "gbd")}
    if not all(p.exists() for p in longs.values()):
        print("  T7b skipped: who and gbd clean_long.csv are needed")
        return
    models = [read_selection(out / ds / "selection.json")[0] for ds in ("who", "gbd")]
    table, assessed = same_model_comparison(
        {ds: pd.read_csv(p, dtype={"unique_id": str}) for ds, p in longs.items()},
        models, year=END_YEAR)
    _write(table, cross / "T7b_same_model.csv")
    for (m, ds), df in assessed.items():
        _write(df, cross / f"T7b_assess_{m}_{ds}.csv")
    for r in table.itertuples():
        print(f"  T7b (post hoc) {r.model} on both: n={r.n_countries}, r={r.pearson_r:.3f}, "
              f"kappa={r.kappa:.2f}, on track who/gbd {r.on_track_who}/{r.on_track_gbd}")


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="python -m gbci.pipeline", description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=[*STAGES, "all", "crossdataset"])
    ap.add_argument("--dataset", choices=sorted(PROFILES), default="who")
    ap.add_argument("--refresh", action="store_true", help="re-download raw snapshots (data stage)")
    ap.add_argument("--out", type=Path, default=None, help=f"output root (default: {OUTPUTS})")
    ap.add_argument("--models", help="comma-separated subset of models")
    return ap.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)  # progress lines appear in logs as they happen
    try:
        if args.stage == "crossdataset":
            out = Path(args.out or OUTPUTS)
            stage_crossdataset(out)
            update_manifest(out / "cross", "crossdataset", None)
            return
        requested = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else None
        profile = PROFILES[args.dataset]
        run = Run(args.dataset, profile, Path(args.out or OUTPUTS) / args.dataset,
                  model_set(profile, requested), args.refresh)
        if requested is not None and args.out is None:
            print(f"warning: --models without --out is overwriting the official outputs in "
                  f"{run.out}/ with a model subset; pass --out DIR to keep them")
        stages = STAGES if args.stage == "all" else (args.stage,)
        for stage in stages:
            t0 = time.perf_counter()
            STAGE_FUNCS[stage](run)
            update_manifest(run.out, stage, run.dataset)
            print(f"  ({stage}: {time.perf_counter() - t0:.1f}s)")
    except (PipelineError, FileNotFoundError, FileExistsError) as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
