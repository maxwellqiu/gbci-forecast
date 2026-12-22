"""Revision 1, plan §11 Q31: accuracy by horizon with country-cluster bootstrap intervals.

Point estimates are exactly those of ``gbci.evaluate.score`` (same common cells, same
formulas). Intervals resample countries with replacement; every cell of a drawn country
enters with that country's draw count as its weight.
"""
import numpy as np
import pandas as pd

from gbci.evaluate import _common_keys

METRICS = ("mae", "rmse", "mase", "cov80", "cov95")


def _cells(bt: pd.DataFrame, scales: pd.DataFrame, models) -> pd.DataFrame:
    d = _common_keys(bt, list(models)).merge(scales, on=["unique_id", "origin"], how="left")
    y, yh = np.exp(d.y.to_numpy()), np.exp(d.y_hat.to_numpy())
    err = y - yh
    out = d[["unique_id", "origin", "model", "h"]].copy()
    out["ae"], out["se"] = np.abs(err), err ** 2
    out["sae"] = np.abs(err) / d.scale.to_numpy()  # NaN where the scale is NaN
    for k in ("80", "95"):
        lo, hi = d[f"lo{k}"].to_numpy(float), d[f"hi{k}"].to_numpy(float)
        ok = ~(np.isnan(lo) | np.isnan(hi) | np.isnan(d.y.to_numpy(float)))
        out[f"in{k}"] = np.where(ok, ((d.y >= lo) & (d.y <= hi)).astype(float), np.nan)
    return out


def boot_scores(bt: pd.DataFrame, scales: pd.DataFrame, models, n_boot: int = 2000,
                seed: int = 42, level: float = 0.95) -> pd.DataFrame:
    """One row per (model, h): point estimate and percentile interval of each metric."""
    c = _cells(bt, scales, models).reset_index(drop=True)
    ids = np.array(sorted(c.unique_id.unique()))
    cidx = pd.Index(ids).get_indexer(c.unique_id)
    rng = np.random.default_rng(seed)
    w = np.stack([np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids))
                  for _ in range(n_boot)]).astype(float)  # (n_boot, n_countries)
    a = (1 - level) / 2
    rows = []
    for (m, h), g in c.groupby(["model", "h"]):
        gi = cidx[g.index.to_numpy()]
        row = dict(model=m, h=int(h), n=len(g))
        for col, name in (("ae", "mae"), ("se", "rmse"), ("sae", "mase"),
                          ("in80", "cov80"), ("in95", "cov95")):
            v = g[col].to_numpy(float)
            ok = ~np.isnan(v)
            s = np.bincount(gi[ok], weights=v[ok], minlength=len(ids))
            n = np.bincount(gi[ok], minlength=len(ids)).astype(float)
            pt = s.sum() / n.sum() if n.sum() else np.nan
            bs = (w @ s) / np.where(w @ n > 0, w @ n, np.nan)
            if name == "rmse":
                pt, bs = np.sqrt(pt), np.sqrt(bs)
            row[name] = pt
            row[f"{name}_lo"], row[f"{name}_hi"] = np.nanquantile(bs, [a, 1 - a])
        rows.append(row)
    return pd.DataFrame(rows)
