"""Revision-1 runs (plan §2, §6): ladder fits of the frozen bayes model.

    python -m gbci.rev1.run backtest --window 20 --origin 2012
    python -m gbci.rev1.run project --window 20

Inputs are the archived WHO data-stage files in ``outputs/who`` (read only). Outputs go to
``outputs/rev1/who/W<window>/``; one process per origin so fits can run side by side.
"""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from gbci.backtest import run_backtest_bayes
from gbci.config import MIN_TRAIN, PROFILES, bayes_settings
from gbci.pipeline import END_YEAR, _groups_series
from gbci.rev1 import ladder
from gbci.rev1.diagnostics import country_flags

SRC = Path("outputs/who")
OUT = Path(os.environ.get("GBCI_REV1_OUT", "outputs/rev1/who"))


def _inputs():
    long_df = pd.read_csv(SRC / "clean_long.csv", dtype={"unique_id": str})
    imp = pd.read_csv(SRC / "imputations.csv", dtype={"unique_id": str})
    return long_df, imp, _groups_series(SRC / "groups.csv")


def _commit() -> str:
    r = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    dirty = subprocess.run(["git", "status", "--porcelain", "src"], capture_output=True,
                           text=True).stdout.strip()
    return r.stdout.strip() + ("+dirty" if dirty else "")


def _save(d: Path, name: str, meta: dict, **frames):
    d.mkdir(parents=True, exist_ok=True)
    for k, df in frames.items():
        df.to_csv(d / f"{k}_{name}.csv", index=False)
    (d / f"meta_{name}.json").write_text(json.dumps(meta, indent=2, default=str))


def backtest(window: int, origin: int) -> None:
    long_df, imp, groups = _inputs()
    rec, fits = [], []
    t0 = time.perf_counter()
    with ladder.patched(records=rec, sink=fits, label=f"W{window} o{origin}"):
        rows, probs, _ = run_backtest_bayes(
            long_df, groups, (origin,), PROFILES["who"].horizon, MIN_TRAIN, imp,
            dict(bayes_settings(), window=window), label=f"who W{window}")
    (fit,) = fits
    r = fit.rev1
    meta = dict(window=window, origin=origin, commit=_commit(), level=r["level"],
                converged=r["converged"], centred=r["centred"],
                wall_s=round(time.perf_counter() - t0, 1), levels=ladder.LEVELS)
    _save(OUT / f"W{window}", f"o{origin}", meta, backtest=rows, retro_probs=probs,
          diag_rank=r["diag"].assign(origin=origin), ladder=pd.DataFrame(rec).assign(origin=origin),
          country_conv=country_flags(r["diag"], fit.ids).assign(origin=origin))
    print(f"[rev1 backtest W{window} o{origin}] level {r['level']} converged {r['converged']}",
          flush=True)


def project(window: int) -> None:
    from gbci.project import assess_bayes
    long_df, imp, groups = _inputs()
    rec, fits, derived = [], [], []
    t0 = time.perf_counter()
    with ladder.patched(records=rec, sink=fits, label=f"W{window} project"):
        t3 = assess_bayes(long_df, groups, imp, end_year=END_YEAR, profile=PROFILES["who"],
                          bayes_kwargs=dict(bayes_settings(), window=window,
                                               num_chains=ladder.LEVELS[1]["num_chains"]),
                          derived=derived, analysis=f"ladder_W{window}")
    (fit,) = fits
    r = fit.rev1
    t3 = t3.merge(country_flags(r["diag"], fit.ids), on="unique_id", how="left")
    # projection paths of the same fit (same seed as assess_bayes), for Figs 2 and 7
    from gbci.models.bayes import frame_from_draws, predict_draws
    last = long_df.groupby("unique_id").ds.max()
    y, _ = predict_draws(fit, int(END_YEAR - last.min()), bayes_settings().get("seed", 42))
    proj = frame_from_draws(fit, y)
    proj = proj[proj.ds <= END_YEAR].reset_index(drop=True)
    meta = dict(window=window, commit=_commit(), level=r["level"], converged=r["converged"],
                centred=r["centred"], wall_s=round(time.perf_counter() - t0, 1),
                levels=ladder.LEVELS)
    _save(OUT / f"W{window}", "project", meta, T3_assessment=t3, diag_rank=r["diag"],
          projection=proj,
          ladder=pd.DataFrame(rec), derived=pd.concat(derived, ignore_index=True))
    on = {y: int((t3[t3.year == y].p_on_track >= 0.5).sum()) for y in (2030, 2040)}
    print(f"[rev1 project W{window}] level {r['level']} converged {r['converged']}; "
          f"on track {on}", flush=True)


def window(w: int) -> None:
    """Plan §3: drift/ETS/ARIMA on the last ``w`` years, ensemble-W, retro probabilities.
    Also refits ETS on the full history as a check against the archived backtest."""
    import numpy as np

    from gbci.backtest import run_backtest
    from gbci.config import ORIGINS
    from gbci.models import stats
    from gbci.retro import retro_probs_gaussian, retro_samples
    from gbci.rev1.window import ensemble_w, windowed

    long_df, imp, _ = _inputs()
    t0 = time.perf_counter()
    fcs = {f"{n}_w{w}": windowed(getattr(stats, f"forecast_{n}"), w, n)
           for n in ("drift", "ets", "arima")}
    fcs["ets_check"] = windowed(stats.forecast_ets, None, "ets_check")
    bt = run_backtest(long_df, fcs, ORIGINS, PROFILES["who"].horizon, MIN_TRAIN, imp)
    arch = pd.read_csv(SRC / "backtest_h10.csv", dtype={"unique_id": str})
    key = ["unique_id", "origin", "ds"]
    chk = bt[bt.model == "ets_check"].merge(arch[arch.model == "ets"], on=key, suffixes=("", "_a"))
    same = bool(len(chk) == (arch.model == "ets").sum() and
                np.allclose(chk.y_hat, chk.y_hat_a) and np.allclose(chk.lo95, chk.lo95_a))
    print(f"[rev1 window W{w}] ETS full-history refit matches archive: {same}", flush=True)
    if not same:
        raise SystemExit("ETS refit does not reproduce the archived backtest")
    bt = pd.concat([bt[bt.model != "ets_check"], arch[arch.model == "lgbm_id"]],
                   ignore_index=True)
    bt = ensemble_w(bt, w)
    bt = bt[bt.model != "lgbm_id"].reset_index(drop=True)
    samples = retro_samples(long_df, imp, bt[["unique_id", "origin"]].drop_duplicates(),
                            horizon=10)
    probs = retro_probs_gaussian(bt, samples)
    meta = dict(window=w, commit=_commit(), wall_s=round(time.perf_counter() - t0, 1),
                ets_check_matches_archive=same, models=sorted(bt.model.unique()))
    _save(OUT / f"W{w}", "window", meta, backtest=bt, retro_probs=probs)
    print(f"[rev1 window W{w}] {len(bt)} rows, models {sorted(bt.model.unique())}", flush=True)


def evaluate(w: int) -> None:
    """Plan §2 (takeover re-judged), §3 (C1 reading), §4, §5 on the W-window outputs."""
    import glob

    from gbci.config import DEV_ORIGINS, ORIGINS, TEST_ORIGINS
    from gbci.evaluate import mase_scales, scores_on_takeover_cells, takeover_by_origin_subset
    from gbci.retro import retro_samples
    from gbci.rev1.skill import dm_family, skill_table

    d = OUT / f"W{w}"
    long_df, imp, _ = _inputs()
    arch = pd.read_csv(SRC / "backtest_h10.csv", dtype={"unique_id": str})
    arch_p = pd.read_csv(SRC / "retro_probs.csv", dtype={"unique_id": str})
    lad = pd.concat([pd.read_csv(f, dtype={"unique_id": str})
                     for f in sorted(glob.glob(str(d / "backtest_o*.csv")))])
    lad_p = pd.concat([pd.read_csv(f, dtype={"unique_id": str})
                       for f in sorted(glob.glob(str(d / "retro_probs_o*.csv")))])
    origins_done = sorted(int(o) for o in lad.origin.unique())
    lad, lad_p = lad.assign(model="bayes_ladder"), lad_p.assign(model="bayes_ladder")
    win = pd.read_csv(d / "backtest_window.csv", dtype={"unique_id": str})
    win_p = pd.read_csv(d / "retro_probs_window.csv", dtype={"unique_id": str})
    bt = pd.concat([arch, lad, win], ignore_index=True)
    probs = pd.concat([arch_p, lad_p, win_p], ignore_index=True)
    scales = mase_scales(long_df, ORIGINS)
    samples = retro_samples(long_df, imp, bt[["unique_id", "origin"]].drop_duplicates(), 10)
    models = ["bayes_ladder", "bayes", "ensemble", "ets", "arima", "drift", "lgbm_id",
              f"ensemble_w{w}", f"ets_w{w}", f"arima_w{w}", f"drift_w{w}"]
    out = {}
    for ref in ("ensemble",):
        for prop in ("bayes_ladder", "bayes"):
            out[f"takeover_{prop}"] = takeover_by_origin_subset(bt, scales, samples, probs,
                                                                ref, prop)
    sc = scores_on_takeover_cells(bt, scales, models, "ensemble", "bayes_ladder")
    sc = sc[sc.h == 10]
    br = skill_table(samples, probs,  # every model with retro probabilities
                     {"dev": DEV_ORIGINS, "test": TEST_ORIGINS})
    out["scores_test_h10"] = sc.merge(br[br.split == "test"][["model", "brier"]], on="model",
                                      how="left")
    out["skill"] = br
    pairs = [("bayes_ladder", r) for r in ("ets", "ensemble", f"ets_w{w}", f"ensemble_w{w}")]
    pairs += [("bayes", r) for r in ("ets", "ensemble")]
    out["dm_test"] = dm_family(bt, pairs, 10, TEST_ORIGINS)
    s = sc.set_index("model").mase
    c1 = bool(min(s[f"ets_w{w}"], s[f"ensemble_w{w}"]) <= s["bayes_ladder"])
    meta = dict(window=w, commit=_commit(), ladder_origins=origins_done,
                c1_window_closes_gap=c1, mase_test=s.round(4).to_dict())
    _save(d, "evaluate", meta, **out)
    print(json.dumps(meta, indent=1))
    print(out["takeover_bayes_ladder"].to_string())


def accuracy(w: int) -> None:
    """Plan §11 Q31: all-horizon accuracy with country-cluster bootstrap 95% intervals.

    ``all``: every origin, pre-specified candidates plus the frozen bayes (T1/T1b scope).
    ``test``: test origins, the same models plus the W-window ladder refit and comparators."""
    import glob

    from gbci.config import CANDIDATES, ORIGINS, TEST_ORIGINS
    from gbci.evaluate import mase_scales, score
    from gbci.rev1.accuracy import boot_scores

    d = OUT / f"W{w}"
    long_df, _, _ = _inputs()
    arch = pd.read_csv(SRC / "backtest_h10.csv", dtype={"unique_id": str})
    lad = pd.concat([pd.read_csv(f, dtype={"unique_id": str})
                     for f in sorted(glob.glob(str(d / "backtest_o*.csv")))]).assign(
        model="bayes_ladder")
    win = pd.read_csv(d / "backtest_window.csv", dtype={"unique_id": str})
    cands = [m for m in CANDIDATES if m in set(arch.model)]
    scales = mase_scales(long_df, ORIGINS)
    out, check = {}, {}
    for name, models in (("all_cands", cands), ("all", [*cands, "bayes"])):
        b = boot_scores(arch, scales, models)
        f = score(arch, scales, models).set_index(["model", "h"]).loc[
            b.set_index(["model", "h"]).index]
        check[name] = bool(np.allclose(b.mase.to_numpy(), f.mase.to_numpy()))
        out[f"accuracy_{name}"] = b
    bt = pd.concat([arch, lad, win], ignore_index=True)
    bt = bt[bt.origin.isin(TEST_ORIGINS)]
    tm = [*cands, "bayes", "bayes_ladder", f"ets_w{w}", f"arima_w{w}", f"drift_w{w}",
          f"ensemble_w{w}"]
    out["accuracy_test"] = boot_scores(bt, scales, tm)
    meta = dict(window=w, commit=_commit(), n_boot=2000, seed=42,
                point_estimates_match_frozen_score=check)
    _save(d, "accuracy", meta, **out)
    print(json.dumps(meta, indent=1))


def decline(w: int) -> None:
    """Plan §12: required annual decline (T8) from the W-window ladder projection's targets."""
    from gbci.config import CHECKPOINTS
    from gbci.decline import required_decline

    d = OUT / f"W{w}"
    long_df, imp, _ = _inputs()
    t3 = pd.read_csv(d / "T3_assessment_project.csv", dtype={"unique_id": str})
    t8 = required_decline(long_df, imp, t3, checkpoints=CHECKPOINTS)
    meets = t8[t8.recent_pct <= t8.req_2040_pct]
    meta = dict(window=w, commit=_commit(),
                median_req_2030=round(float(t8.req_2030_pct.median()), 3),
                median_req_2040=round(float(t8.req_2040_pct.median()), 3),
                median_recent=round(float(t8.recent_pct.median()), 3),
                n_rising=int((t8.recent_pct > 0).sum()),
                median_gap_2040=round(float(t8.gap_2040_pct.median()), 3),
                meets_2040=sorted(meets.unique_id),
                meets_2040_whole_ci=sorted(t8[t8.recent_hi <= t8.req_2040_pct].unique_id),
                below_2030=sorted(t8[t8.below_2030].unique_id))
    _save(d, "decline", meta, T8_required_decline=t8)
    print(json.dumps(meta, indent=1))


def agreement(w: int) -> None:
    """Plan §12: Table 7 recomputed against the new main projection (ladder level 1, W=20).

    Run with GBCI_REV1_OUT pointing at the level-1 outputs; ``w`` is the main window (20).
    Alternatives: the frozen fit, the archived sensitivity analyses, and W=30 level 1."""
    from gbci.project import sensitivity_agreement

    rd = lambda f: pd.read_csv(f, dtype={"unique_id": str})
    tab = SRC / "tables"
    res = {"main": rd(OUT / f"W{w}" / "T3_assessment_project.csv"),
           "frozen_fit": rd(tab / "T3_assessment_main.csv"),
           "ensemble": rd(tab / "T3_assessment_preregistered.csv"),
           "second_best": rd(tab / "T3_assessment_second_best.csv"),
           "pre2020": rd(tab / "T3_assessment_pre2020.csv"),
           "covid_interp": rd(tab / "T3_assessment_covid_interp.csv"),
           "nofill": rd(tab / "T3_assessment_nofill.csv")}
    w30 = OUT / "W30" / "T3_assessment_project.csv"
    if w30.exists():
        res["window_30"] = rd(w30)
    ag = sensitivity_agreement(res)
    _save(OUT / f"W{w}", "agreement", dict(window=w, commit=_commit(), analyses=list(res)),
          T3b_agreement=ag)
    print(ag.to_string())


def data_quality(w: int) -> None:
    """Plan §7: WHO GHE 2023 quality indicators next to each country's on-track probability
    (frozen main fit and, when present, the W-window ladder fit) and its gap filling."""
    dq = pd.read_csv("data/rev1/who_ghe2023_table4_1.csv").rename(columns={"iso3": "unique_id"})
    long_df, imp, _ = _inputs()
    nofill = set(pd.read_csv(SRC / "clean_long_nofill.csv", dtype={"unique_id": str}).unique_id)
    last = long_df.groupby("unique_id").ds.max()
    imp = imp.assign(last=imp.unique_id.map(last))
    rows = []
    for u in sorted(long_df.unique_id.unique()):
        g = imp[imp.unique_id == u]
        rows.append(dict(unique_id=u, n_imputed=len(g),
                         n_imputed_in_window=int((g.ds > g["last"] - w).sum()),
                         imputed_years=";".join(map(str, g.ds)), in_nofill_sample=u in nofill))
    out = dq.merge(pd.DataFrame(rows), on="unique_id", how="right")

    def wide(t3, tag):
        t = t3.pivot(index="unique_id", columns="year", values="p_on_track")
        return t.rename(columns=lambda y: f"p{y}_{tag}").reset_index()

    out = out.merge(wide(pd.read_csv(SRC / "tables/T3_assessment_main.csv",
                                     dtype={"unique_id": str}), "frozen"), on="unique_id")
    lad = OUT / f"W{w}" / "T3_assessment_project.csv"
    if lad.exists():
        t3 = pd.read_csv(lad, dtype={"unique_id": str})
        out = out.merge(wide(t3, "ladder"), on="unique_id").merge(
            t3.drop_duplicates("unique_id")[["unique_id", "converged_rank"]], on="unique_id")
    out.to_csv(OUT / f"W{w}" / "data_quality.csv", index=False)
    cols = [c for c in out.columns if c.startswith("p20")]
    top = out.sort_values(cols[0], ascending=False).head(10)
    print(top[["unique_id", "quality", "usab_min", "usab_max", "used_in_GHE", "n_imputed",
               "in_nofill_sample", *cols]].to_string(index=False))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["backtest", "project", "window", "evaluate", "dq", "accuracy", "decline", "agreement"])
    ap.add_argument("--window", type=int, required=True)
    ap.add_argument("--origin", type=int)
    a = ap.parse_args(argv)
    if a.stage == "backtest":
        if a.origin is None:
            ap.error("backtest needs --origin")
        backtest(a.window, a.origin)
    elif a.stage == "agreement":
        agreement(a.window)
    elif a.stage == "decline":
        decline(a.window)
    elif a.stage == "accuracy":
        accuracy(a.window)
    elif a.stage == "dq":
        data_quality(a.window)
    elif a.stage == "evaluate":
        evaluate(a.window)
    elif a.stage == "window":
        window(a.window)
    else:
        project(a.window)


if __name__ == "__main__":
    main()
