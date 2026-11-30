"""Scoring, country-clustered DM-type test and the model selection rule fixed in advance."""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from gbci.config import CANDIDATES, SELECTION_H, SELECTION_TOL, TAKEOVER_TOL, TEST_ORIGINS
from gbci.metrics import coverage, mae, mase_scale, rmse, smape

SCORE_COLS = ["model", "h", "mae", "rmse", "smape", "mase", "cov80", "cov95", "n"]


def mase_scales(long_df: pd.DataFrame, origins) -> pd.DataFrame:
    """MASE scale of exp(y) over ds <= origin, per (unique_id, origin)."""
    rows = []
    for origin in origins:
        for uid, g in long_df[long_df.ds <= origin].groupby("unique_id"):
            rows.append((uid, origin, mase_scale(np.exp(g.sort_values("ds").y.to_numpy()))))
    return pd.DataFrame(rows, columns=["unique_id", "origin", "scale"])


def _common_keys(bt: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """Keep (unique_id, origin) keys where every model has the same set of horizons, once
    each. Horizons may have gaps (imputed test years are not scored), but a cell missing
    for only some models drops the whole key, so every model is scored on the same cells."""
    d = bt[bt.model.isin(models)]
    key = ["unique_id", "origin"]
    hsets = d.groupby(key + ["model"]).h.agg(
        lambda s: tuple(sorted(s)) if s.is_unique else None)
    ok = hsets.groupby(level=key).agg(
        lambda x: x.notna().all() and x.nunique() == 1 and len(x) == len(models))
    keys = ok[ok].index
    return d[d.set_index(key).index.isin(keys)]


def score(bt: pd.DataFrame, scales: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    d = _common_keys(bt, models)
    d = d.merge(scales, on=["unique_id", "origin"], how="left")
    out = []
    for (m, h), g in d.groupby(["model", "h"]):
        y, yh = np.exp(g.y.to_numpy()), np.exp(g.y_hat.to_numpy())
        ok = g.scale.notna().to_numpy()
        mase = float(np.mean(np.abs(y[ok] - yh[ok]) / g.scale.to_numpy()[ok])) if ok.any() else np.nan
        out.append(dict(
            model=m, h=int(h), mae=mae(y, yh), rmse=rmse(y, yh), smape=smape(y, yh), mase=mase,
            cov80=coverage(g.y, g.lo80, g.hi80), cov95=coverage(g.y, g.lo95, g.hi95), n=len(g)))
    return pd.DataFrame(out, columns=SCORE_COLS)


def country_dm(bt: pd.DataFrame, model_a: str, model_b: str, h: int, loss: str = "squared") -> dict:
    """Country-level DM-type test of model_a against model_b at horizon h.

    Per country, the loss difference loss(model_a) - loss(model_b) on the rate scale is
    averaged over origins; ``mean_d`` is the mean of those country differences and ``t``
    its one-sample t statistic. Negative mean_d / t means model_a is more accurate.
    p_t is the primary (DM-type) p value; p_wilcoxon, the signed-rank test on the same
    country differences, is a secondary robustness check. Countries share calendar
    shocks, so treating them as independent may make both tests anti-conservative.
    """
    if loss not in ("squared", "absolute"):
        raise ValueError(f"unknown loss {loss!r}")
    d = bt[bt.h == h]
    a = d[d.model == model_a].set_index(["unique_id", "origin"])
    b = d[d.model == model_b].set_index(["unique_id", "origin"])
    idx = a.index.intersection(b.index)
    a, b = a.loc[idx], b.loc[idx]

    def err(x):
        e = np.exp(x.y_hat) - np.exp(x.y)
        return e ** 2 if loss == "squared" else e.abs()

    diff = (err(a) - err(b)).groupby(level="unique_id").mean()
    n = len(diff)
    res = dict(mean_d=float(diff.mean()) if n else np.nan, t=np.nan, p_t=np.nan,
               p_wilcoxon=np.nan, n_countries=n)
    if n < 2:
        return res
    if (diff == 0).all():
        res.update(t=0.0, p_t=1.0, p_wilcoxon=1.0)
        return res
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*(small|Sample size|exact).*", category=UserWarning)
        t = stats.ttest_1samp(diff, 0)
        try:
            pw = float(stats.wilcoxon(diff).pvalue)
        except ValueError:
            pw = np.nan
    res.update(t=float(t.statistic), p_t=float(t.pvalue), p_wilcoxon=pw)
    return res


def holm(p: pd.Series) -> pd.Series:
    """Holm step-down adjusted p values; NaN stays NaN and is not counted in the family."""
    p = pd.Series(p, dtype=float)
    ok = p.dropna().sort_values(kind="mergesort")
    m = len(ok)
    adj = (ok * np.arange(m, 0, -1)).cummax().clip(upper=1.0)
    out = pd.Series(np.nan, index=p.index)
    out[adj.index] = adj
    return out


def _pick(df: pd.DataFrame, tol: float) -> str:
    best = df.mase.min()
    w = df[df.mase <= best * (1 + tol)].copy()
    w["dev"] = (w.cov95 - 0.95).abs().fillna(np.inf)
    return w.sort_values(["dev", "mase", "model"]).iloc[0].model


def select_model(scores: pd.DataFrame, candidates=CANDIDATES, h: int = SELECTION_H,
                 tol: float = SELECTION_TOL) -> tuple[str, str]:
    s = scores[(scores.h == h) & scores.model.isin(candidates) & (scores.model != "hybrid")]
    s = s.dropna(subset=["mase"])
    if s.model.nunique() < 2:
        raise ValueError(f"need at least 2 candidates with scores at h={h}, got {s.model.nunique()}")
    best = _pick(s, tol)
    second = _pick(s[s.model != best], tol)
    return best, second


def takeover(bt: pd.DataFrame, scales: pd.DataFrame, samples: pd.DataFrame, probs: pd.DataFrame,
             reference: str, proposed: str = "bayes", origins=TEST_ORIGINS, h: int = SELECTION_H,
             tol: float = TAKEOVER_TOL) -> dict:
    """Takeover rule on test ``origins`` only, both models on exactly the same data.

    MASE and 95% coverage come from ``score`` on the cells both models share; the Brier score
    from the (unique_id, origin) retro samples where both have a probability. The proposed
    model takes over only if MASE <= (1 + tol) * reference, |cov95 - 0.95| is no worse, and
    Brier is no worse. Any NaN criterion fails."""
    origins = [int(o) for o in origins]
    models = [reference, proposed]
    b = bt[bt.origin.isin(origins) & bt.model.isin(models)]
    s = score(b, scales, models)
    s = s[s.h == h].set_index("model")
    nan = float("nan")

    def get(m, col):
        return float(s.loc[m, col]) if m in s.index else nan

    n_cells = int(s.loc[reference, "n"]) if reference in s.index else 0

    pr = probs[probs.origin.isin(origins) & probs.model.isin(models) & probs.p.notna()]
    p = pr.pivot_table(index=["unique_id", "origin"], columns="model", values="p", aggfunc="first")
    brier = {reference: nan, proposed: nan}
    n_samples = 0
    if set(models) <= set(p.columns):
        d = p.dropna(subset=models).reset_index().merge(
            samples[["unique_id", "origin", "label"]], on=["unique_id", "origin"])
        n_samples = len(d)
        if n_samples:
            lab = d.label.to_numpy(float)
            for m in models:
                brier[m] = float(np.mean((d[m].to_numpy(float) - lab) ** 2))

    mase_ref, mase_prop = get(reference, "mase"), get(proposed, "mase")
    cov_ref, cov_prop = get(reference, "cov95"), get(proposed, "cov95")
    brier_ref, brier_prop = brier[reference], brier[proposed]
    pass_mase = bool(mase_prop <= (1 + tol) * mase_ref)
    pass_cov = bool(abs(cov_prop - 0.95) <= abs(cov_ref - 0.95))
    pass_brier = bool(brier_prop <= brier_ref)
    return dict(
        proposed=proposed, reference=reference, origins=origins, n_cells=n_cells,
        n_samples=int(n_samples), mase_ref=mase_ref, mase_prop=mase_prop,
        cov95_ref=cov_ref, cov95_prop=cov_prop, brier_ref=brier_ref, brier_prop=brier_prop,
        pass_mase=pass_mase, pass_cov=pass_cov, pass_brier=pass_brier,
        takeover=bool(pass_mase and pass_cov and pass_brier))


def scores_on_takeover_cells(bt: pd.DataFrame, scales: pd.DataFrame, models, reference: str,
                             proposed: str = "bayes", origins=TEST_ORIGINS) -> pd.DataFrame:
    """``score`` of ``models`` on the test ``origins``, restricted to the (unique_id, origin)
    keys the takeover rule compares (those ``reference`` and ``proposed`` share)."""
    b = bt[bt.origin.isin([int(o) for o in origins])]
    keys = _common_keys(b, [reference, proposed])[["unique_id", "origin"]].drop_duplicates()
    return score(b.merge(keys, on=["unique_id", "origin"]), scales, list(models))


def takeover_by_origin_subset(bt: pd.DataFrame, scales: pd.DataFrame, samples: pd.DataFrame,
                              probs: pd.DataFrame, reference: str, proposed: str = "bayes",
                              origins=TEST_ORIGINS, h: int = SELECTION_H,
                              tol: float = TAKEOVER_TOL) -> pd.DataFrame:
    """The takeover criteria on the full test ``origins`` (role "decision", the only row the
    rule uses) and, post hoc for information, with each test origin left out and on each
    test origin alone."""
    origins = [int(o) for o in origins]
    subsets = [("test", origins, "decision")]
    if len(origins) > 1:
        subsets += [(f"without {o}", [x for x in origins if x != o], "post hoc") for o in origins]
        subsets += [(f"only {o}", [o], "post hoc") for o in origins]
    rows = []
    for name, subset, role in subsets:
        r = takeover(bt, scales, samples, probs, reference, proposed, subset, h, tol)
        r = {k: v for k, v in r.items() if k != "origins"}
        rows.append(dict(subset=name, role=role, origins=";".join(map(str, subset)), **r))
    return pd.DataFrame(rows)


def write_selection(path: Path, best: str, second: str, scores_h10: pd.DataFrame,
                    h: int = SELECTION_H, takeover: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    recs = json.loads(scores_h10.to_json(orient="records"))
    out = {"best": best, "second": second, "h": int(h), "scores": recs}
    if takeover is not None:
        out["proposed"] = takeover.get("proposed", "bayes")
        out["takeover"] = takeover
        out["main_model"] = out["proposed"] if takeover.get("takeover") else best
    path.write_text(json.dumps(out, indent=2))


def read_selection(path: Path) -> tuple[str, str]:
    d = json.loads(Path(path).read_text())
    return d["best"], d["second"]


def read_main_model(path: Path) -> str:
    d = json.loads(Path(path).read_text())
    return d.get("main_model", d["best"])
