"""Retrospective GBCI check: did past on-track probabilities match what happened?

For a backtest origin o, B = mean observed log rate at o-2..o and A = mean at o+h-2..o+h
(h = 10). The sample is on track (label) when A <= B + h*log(1 - 2.5%).
"""
import numpy as np
import pandas as pd

from gbci.config import ANNUAL_REDUCTION
from gbci.target import prob_below

SAMPLE_COLS = ["unique_id", "origin", "B", "A", "target", "label"]
CALIB_BINS = (0, 0.1, 0.2, 0.3, 0.5, 1.0)


def retro_samples(long_df: pd.DataFrame, imputations: pd.DataFrame, bt_keys: pd.DataFrame,
                  horizon: int = 10) -> pd.DataFrame:
    """One row per (unique_id, origin) whose six window years are all observed, not imputed."""
    imputed = set(zip(imputations.unique_id, imputations.ds))
    y = {(u, t): v for u, t, v in zip(long_df.unique_id, long_df.ds, long_df.y)
         if not pd.isna(v) and (u, t) not in imputed}
    rows = []
    keys = bt_keys[["unique_id", "origin"]].drop_duplicates()
    for uid, o in zip(keys.unique_id, keys.origin):
        o = int(o)
        before = [y.get((uid, t)) for t in (o - 2, o - 1, o)]
        after = [y.get((uid, t)) for t in range(o + horizon - 2, o + horizon + 1)]
        if any(v is None for v in before + after):
            continue
        b, a = float(np.mean(before)), float(np.mean(after))
        target = b + horizon * np.log(1.0 - ANNUAL_REDUCTION)
        rows.append((uid, o, b, a, target, bool(a <= target)))
    return pd.DataFrame(rows, columns=SAMPLE_COLS)


def retro_probs_gaussian(bt: pd.DataFrame, samples: pd.DataFrame) -> pd.DataFrame:
    """Gaussian on-track probability per (unique_id, origin, model); models without bounds skipped.

    Mean = mean of y_hat at h=8,9,10; sigma from the h=10 95% interval (shifted to that mean)."""
    d = bt[bt.h.isin([8, 9, 10])]
    h10 = d[d.h == 10].set_index(["unique_id", "origin", "model"])
    mean = d.groupby(["unique_id", "origin", "model"]).y_hat.mean()
    tgt = samples.set_index(["unique_id", "origin"]).target
    rows = []
    for key, r in h10.iterrows():
        if key not in mean.index or key[:2] not in tgt.index:
            continue
        if pd.isna(r.lo95) or pd.isna(r.hi95):
            continue
        shift = mean[key] - r.y_hat
        p = prob_below(mean[key], r.lo95 + shift, r.hi95 + shift, tgt[key[:2]])
        rows.append((*key, p))
    return pd.DataFrame(rows, columns=["unique_id", "origin", "model", "p"])


def _merge(samples: pd.DataFrame, probs: pd.DataFrame) -> pd.DataFrame:
    d = probs.merge(samples[["unique_id", "origin", "label"]], on=["unique_id", "origin"])
    return d[d.p.notna()]


def _ratio(num, den) -> float:
    return float(num / den) if den > 0 else np.nan


def retro_scores(samples: pd.DataFrame, probs: pd.DataFrame, splits: dict[str, tuple[int, ...]],
                 n_boot: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Confusion matrix (call = p >= 0.5), Brier score and country-bootstrap Brier interval."""
    cols = ["model", "split", "n", "n_pos", "tp", "fp", "tn", "fn", "sensitivity",
            "specificity", "balanced_acc", "brier", "brier_lo", "brier_hi"]
    d = _merge(samples, probs)
    rng = np.random.default_rng(seed)
    rows = []
    for model, gm in d.groupby("model", sort=True):
        for name, origins in splits.items():
            g = gm[gm.origin.isin(origins)]
            if g.empty:
                continue
            lab = g.label.to_numpy(bool)
            call = g.p.to_numpy() >= 0.5
            tp, fp = int((call & lab).sum()), int((call & ~lab).sum())
            tn, fn = int((~call & ~lab).sum()), int((~call & lab).sum())
            se, sp = _ratio(tp, tp + fn), _ratio(tn, tn + fp)
            sq = (g.p.to_numpy() - lab) ** 2
            per = pd.DataFrame({"u": g.unique_id.to_numpy(), "sq": sq}).groupby("u").sq.agg(["sum", "count"])
            s, c = per["sum"].to_numpy(), per["count"].to_numpy()
            idx = rng.integers(0, len(per), size=(n_boot, len(per)))
            boot = s[idx].sum(axis=1) / c[idx].sum(axis=1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            rows.append((model, name, len(g), int(lab.sum()), tp, fp, tn, fn, se, sp,
                         (se + sp) / 2 if not (np.isnan(se) or np.isnan(sp)) else np.nan,
                         float(sq.mean()), float(lo), float(hi)))
    return pd.DataFrame(rows, columns=cols)


def retro_calibration(samples: pd.DataFrame, probs: pd.DataFrame,
                      bins=CALIB_BINS) -> pd.DataFrame:
    """Per model and probability bin (lower-exclusive, first bin inclusive): n, mean p, share on track."""
    d = _merge(samples, probs)
    d = d.assign(code=pd.cut(d.p, list(bins), include_lowest=True, labels=False))
    labels = [str(i) for i in pd.IntervalIndex.from_breaks(list(bins), closed="right")]
    labels[0] = str(pd.Interval(bins[0], bins[1], closed="both"))
    rows = []
    for model, gm in d.groupby("model", sort=True):
        for i, b in enumerate(labels):
            g = gm[gm.code == i]
            rows.append((model, b, len(g), g.p.mean() if len(g) else np.nan,
                         g.label.astype(float).mean() if len(g) else np.nan))
    return pd.DataFrame(rows, columns=["model", "bin", "n", "mean_p", "frac_pos"])
