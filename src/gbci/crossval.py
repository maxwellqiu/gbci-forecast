"""Cross-dataset validation: do model rankings and on-track probabilities agree?"""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from gbci.config import PROFILES

CLASS_THRESHOLD = 0.5


def rank_table(scores_by_ds: dict[str, pd.DataFrame], candidates, hs: dict[str, int] | None = None
               ) -> pd.DataFrame:
    """MASE rank of each candidate per dataset at that dataset's selection horizon.

    Rank 1 is the lowest MASE; ties share the average rank. ``hs`` maps dataset to horizon;
    missing entries fall back to the profile horizon, then to the largest h present.
    """
    hs = hs or {}
    frames = []
    for ds, s in scores_by_ds.items():
        h = hs.get(ds, PROFILES[ds].horizon if ds in PROFILES else int(s.h.max()))
        sub = s[(s.h == h) & s.model.isin(candidates)][["model", "h", "mase"]].copy()
        sub["rank"] = sub.mase.rank(method="average")
        sub.insert(0, "dataset", ds)
        frames.append(sub)
    cols = ["dataset", "model", "h", "mase", "rank"]
    return pd.concat(frames, ignore_index=True)[cols] if frames else pd.DataFrame(columns=cols)


def rank_agreement(ranks: pd.DataFrame) -> pd.DataFrame:
    """Spearman correlation of model ranks for every pair of datasets (shared models only)."""
    rows = []
    for a, b in combinations(list(dict.fromkeys(ranks.dataset)), 2):
        ra = ranks[ranks.dataset == a].set_index("model")["rank"]
        rb = ranks[ranks.dataset == b].set_index("model")["rank"]
        shared = ra.index.intersection(rb.index)
        rho = np.nan
        if len(shared) >= 3:
            rho = float(spearmanr(ra[shared], rb[shared])[0])
        rows.append(dict(ds_a=a, ds_b=b, spearman_rho=rho, n_models=len(shared)))
    return pd.DataFrame(rows, columns=["ds_a", "ds_b", "spearman_rho", "n_models"])


def _kappa(x: np.ndarray, y: np.ndarray) -> float:
    po = float(np.mean(x == y))
    pe = sum(float(np.mean(x == c)) * float(np.mean(y == c)) for c in (True, False))
    if pe >= 1.0:  # both raters constant and identical class (or degenerate)
        return 1.0 if po == 1.0 else float("nan")
    return (po - pe) / (1.0 - pe)


def assessment_agreement(a: pd.DataFrame, b: pd.DataFrame, year: int = 2040) -> dict:
    """Agreement of p_on_track at ``year`` between two T3 tables on shared unique_id."""
    def pick(t):
        t = t[t.year == year][["unique_id", "p_on_track"]].dropna()
        return t.drop_duplicates("unique_id").set_index("unique_id")["p_on_track"]

    m = pd.concat([pick(a), pick(b)], axis=1, join="inner", keys=["a", "b"])
    n = len(m)
    if n == 0:
        return dict(n_countries=0, pearson_r=np.nan, kappa=np.nan, frac_same_class=np.nan)
    ca, cb = (m.a >= CLASS_THRESHOLD).to_numpy(), (m.b >= CLASS_THRESHOLD).to_numpy()
    r = np.nan
    if n >= 2 and m.a.std() > 0 and m.b.std() > 0:
        r = float(np.corrcoef(m.a, m.b)[0, 1])
    return dict(n_countries=n, pearson_r=r, kappa=float(_kappa(ca, cb)),
                frac_same_class=float(np.mean(ca == cb)))


SAME_MODEL_COLS = ["model", "year", "n_countries", "pearson_r", "kappa", "frac_same_class",
                   "on_track_who", "on_track_gbd", "median_ratio_who", "median_ratio_gbd"]


def same_model_comparison(long_by_ds: dict[str, pd.DataFrame], models, year: int = 2040,
                          groups_by_ds: dict[str, pd.Series] | None = None,
                          missing_by_ds: dict[str, pd.DataFrame | None] | None = None,
                          diagnostics: list | None = None,
                          ) -> tuple[pd.DataFrame, dict[tuple[str, str], pd.DataFrame]]:
    """Post-hoc (not pre-registered): WHO vs GBD on-track agreement with the model held fixed.

    Each model in ``models`` is assessed on both ``long_by_ds["who"]`` and
    ``long_by_ds["gbd"]``, each restricted to the countries the two share, so within a row
    only the data source differs (global models are also trained on the same country pool).
    ``median_ratio_*`` is the median of projected rate / 2020 baseline at ``year``.
    Returns the table and the assessments keyed by ``(model, dataset)``.

    ``groups_by_ds`` (unique_id -> region) and ``missing_by_ds`` (imputed unique_id, ds rows)
    are passed per dataset to ``assess_model``; only ``bayes`` uses them (and needs groups).
    Bayesian fit diagnostics go to ``diagnostics`` with analysis "T7b <dataset>".
    """
    from gbci.project import assess_model  # project imports this module

    groups_by_ds, missing_by_ds = groups_by_ds or {}, missing_by_ds or {}

    who, gbd = long_by_ds["who"], long_by_ds["gbd"]
    shared = sorted(set(who.unique_id) & set(gbd.unique_id))
    rows, assessed = [], {}
    for m in dict.fromkeys(models):
        if not shared:
            rows.append(dict(model=m, year=year, n_countries=0))
            continue
        res = {}
        for ds, long_df in (("who", who), ("gbd", gbd)):
            sub = long_df[long_df.unique_id.isin(shared)].reset_index(drop=True)
            res[ds] = assessed[(m, ds)] = assess_model(
                sub, m, PROFILES[ds], groups=groups_by_ds.get(ds), missing=missing_by_ds.get(ds),
                diagnostics=diagnostics, analysis=f"T7b {ds}")
        row = dict(model=m, year=year, **assessment_agreement(res["who"], res["gbd"], year))
        for ds, t in res.items():
            t = t[t.year == year]
            row[f"on_track_{ds}"] = int((t.p_on_track >= CLASS_THRESHOLD).sum())
            row[f"median_ratio_{ds}"] = float((t.y_hat_rate / t.baseline_rate).median())
        rows.append(row)
    return pd.DataFrame(rows).reindex(columns=SAME_MODEL_COLS), assessed
