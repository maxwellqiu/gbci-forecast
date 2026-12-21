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
    meta = dict(window=window, commit=_commit(), level=r["level"], converged=r["converged"],
                centred=r["centred"], wall_s=round(time.perf_counter() - t0, 1),
                levels=ladder.LEVELS)
    _save(OUT / f"W{window}", "project", meta, T3_assessment=t3, diag_rank=r["diag"],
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


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["backtest", "project", "window"])
    ap.add_argument("--window", type=int, required=True)
    ap.add_argument("--origin", type=int)
    a = ap.parse_args(argv)
    if a.stage == "backtest":
        if a.origin is None:
            ap.error("backtest needs --origin")
        backtest(a.window, a.origin)
    elif a.stage == "window":
        window(a.window)
    else:
        project(a.window)


if __name__ == "__main__":
    main()
