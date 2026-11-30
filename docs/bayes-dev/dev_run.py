"""Throwaway Task 7 dev runs: bayes on the WHO dev origins (2004, 2006) ONLY."""
import argparse, json, sys, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]  # the repository root
OUT = Path(__file__).resolve().parent / "dev"
DEV = (2004, 2006)

ap = argparse.ArgumentParser()
ap.add_argument("--window", default="30")
ap.add_argument("--tag", required=True)
ap.add_argument("--kw", default="{}", help="extra bayes_kwargs as JSON")
ap.add_argument("--patch", default="{}", help="gbci.models.bayes prior constants as JSON")
ap.add_argument("--origins", default="2004,2006")
a = ap.parse_args()
DEV_RUN = tuple(int(x) for x in a.origins.split(","))
assert set(DEV_RUN) <= {2004, 2006}, "dev origins only"
W = None if a.window.lower() == "none" else int(a.window)
extra = json.loads(a.kw)

import gbci.models.bayes as B
patch = json.loads(a.patch)
for k, v in patch.items():
    assert hasattr(B, k), k
    setattr(B, k, tuple(v) if isinstance(v, list) else v)
from gbci.backtest import run_backtest_bayes
from gbci.config import DEV_ORIGINS, bayes_settings
from gbci.evaluate import mase_scales, score
from gbci.retro import retro_probs_gaussian, retro_samples, retro_scores

assert tuple(DEV_ORIGINS) == DEV
long_df = pd.read_csv(REPO / "outputs/who/clean_long.csv", dtype={"unique_id": str})
g = pd.read_csv(REPO / "outputs/who/groups.csv", dtype={"code": str})
groups = pd.Series(g.region.to_numpy(), index=g.code.to_numpy(), name="region")
imp = pd.read_csv(REPO / "outputs/who/imputations.csv", dtype={"unique_id": str})
kw = {"window": W, **extra}
print("settings:", {**bayes_settings(), **kw}, flush=True)

t0 = time.perf_counter()
times = {}
rows_l, probs_l, diag_l = [], [], []
for o in DEV_RUN:  # one origin at a time, to time each fit
    t1 = time.perf_counter()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r, p, d = run_backtest_bayes(long_df, groups, origins=(o,), horizon=10, min_train=20,
                                     imputations=imp, bayes_kwargs=kw, label="who-dev")
    times[o] = time.perf_counter() - t1
    for x in w:
        if "bayes" in str(x.message):
            print("  warn:", x.message, flush=True)
    rows_l.append(r); probs_l.append(p); diag_l.append(d)
rows = pd.concat(rows_l, ignore_index=True)
probs = pd.concat(probs_l, ignore_index=True)
diag = pd.concat(diag_l, ignore_index=True)
assert set(rows.origin) <= set(DEV) and set(diag.origin) <= set(DEV)

ens = pd.read_csv(REPO / "outputs_pre_bayes/who/backtest_h10.csv", dtype={"unique_id": str})
ens = ens[(ens.model == "ensemble") & ens.origin.isin(DEV_RUN)]
both = pd.concat([ens, rows[ens.columns]], ignore_index=True)
sc = score(both, mase_scales(long_df, DEV_RUN), ["ensemble", "bayes"])
h10 = sc[sc.h == 10].set_index("model")

samples = retro_samples(long_df, imp, rows[["unique_id", "origin"]].drop_duplicates(), horizon=10)
gp = retro_probs_gaussian(ens, samples)
rs = retro_scores(samples, pd.concat([gp, probs], ignore_index=True), {"dev": DEV_RUN})

per = {}
for o, d in diag.groupby("origin"):
    i = d.rhat.idxmax()
    per[int(o)] = dict(max_rhat=float(d.rhat.max()), worst=d.param[i], min_ess=float(d.ess.min()),
                       worst_ess=d.param[d.ess.idxmin()], divergences=int(d.n_divergent.max()),
                       n_rhat_gt_101=int((d.rhat > 1.01).sum()), seconds=round(times[o], 1))
res = dict(tag=a.tag, window=W, kw=kw, patch=patch, origins=list(DEV_RUN), settings={**bayes_settings(), **kw},
           mase_h10={m: float(h10.mase[m]) for m in h10.index},
           cov95_h10={m: float(h10.cov95[m]) for m in h10.index},
           cov80_h10={m: float(h10.cov80[m]) for m in h10.index},
           n_h10=int(h10.n["bayes"]),
           brier_dev={r.model: float(r.brier) for r in rs.itertuples()},
           n_retro={r.model: int(r.n) for r in rs.itertuples()},
           per_origin=per, wall_s=round(time.perf_counter() - t0, 1))
OUT.mkdir(exist_ok=True)
rows.to_csv(OUT / f"{a.tag}_rows.csv", index=False)
probs.to_csv(OUT / f"{a.tag}_probs.csv", index=False)
diag.to_csv(OUT / f"{a.tag}_diag.csv", index=False)
(OUT / f"{a.tag}.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2), flush=True)
