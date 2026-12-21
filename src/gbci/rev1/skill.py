"""Plan §4 (reviewer 1, comment 9) and §5 (comments 5, 11B).

``dm_family``: the paper's country-level DM-type test restricted to the given origins, Holm
adjusted within each loss over the listed comparisons.
``skill_table``: per model and origin split, Brier (and the constant "not on track" Brier),
AUC with a country-cluster bootstrap interval, Murphy decomposition with 5 equal-width
bins, and positive predictive value at p >= 0.5 with a one-sided Fisher test.
"""
import numpy as np
import pandas as pd
from scipy import stats

from gbci.evaluate import country_dm, holm

BINS = np.linspace(0, 1, 6)


def auc(p, y) -> float:
    """Mann–Whitney AUC; ties count one half; NaN without both classes."""
    p, y = np.asarray(p, float), np.asarray(y).astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = stats.rankdata(p)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auc_cluster_ci(d: pd.DataFrame, n_boot: int = 2000, seed: int = 42):
    """(AUC, 2.5%, 97.5%, replicates without both classes) resampling countries with all
    their rows. Replicates lacking a class are dropped."""
    est = auc(d.p, d.label)
    groups = [g for _, g in d.groupby("unique_id")]
    p = [g.p.to_numpy(float) for g in groups]
    y = [g.label.to_numpy(bool) for g in groups]
    rng = np.random.default_rng(seed)
    vals, bad = [], 0
    for _ in range(n_boot):
        idx = rng.integers(0, len(groups), len(groups))
        a = auc(np.concatenate([p[i] for i in idx]), np.concatenate([y[i] for i in idx]))
        if np.isnan(a):
            bad += 1
        else:
            vals.append(a)
    if not vals:
        return est, float("nan"), float("nan"), bad
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return est, float(lo), float(hi), bad


def murphy(p, y, bins=BINS) -> dict:
    """Brier = reliability - resolution + uncertainty + within_bin (the binning remainder,
    Stephenson et al. 2008). Bins: first closed, the rest right-closed."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    n, ybar = len(p), y.mean()
    code = np.clip(np.searchsorted(bins, p, side="left") - 1, 0, len(bins) - 2)
    rel = res = 0.0
    bin_n, bin_p, bin_o = [], [], []
    for k in range(len(bins) - 1):
        m = code == k
        nk = int(m.sum())
        bin_n.append(nk)
        if nk:
            pk, ok = p[m].mean(), y[m].mean()
            rel += nk * (pk - ok) ** 2
            res += nk * (ok - ybar) ** 2
            bin_p.append(float(pk))
            bin_o.append(float(ok))
        else:
            bin_p.append(float("nan"))
            bin_o.append(float("nan"))
    bs = float(np.mean((p - y) ** 2))
    rel, res, unc = rel / n, res / n, ybar * (1 - ybar)
    return dict(brier=bs, reliability=rel, resolution=res, uncertainty=unc,
                within_bin=bs - (rel - res + unc), bin_n=bin_n, bin_mean_p=bin_p,
                bin_frac_pos=bin_o)


def skill_table(samples: pd.DataFrame, probs: pd.DataFrame, splits: dict,
                n_boot: int = 2000, seed: int = 42) -> pd.DataFrame:
    d = probs.merge(samples[["unique_id", "origin", "label"]], on=["unique_id", "origin"])
    d = d[d.p.notna()]
    rows = []
    for model, gm in d.groupby("model", sort=True):
        for name, origins in splits.items():
            g = gm[gm.origin.isin(origins)]
            if g.empty:
                continue
            lab = g.label.to_numpy(bool)
            call = g.p.to_numpy(float) >= 0.5
            tp, fp = int((call & lab).sum()), int((call & ~lab).sum())
            fn, tn = int((~call & lab).sum()), int((~call & ~lab).sum())
            fisher = stats.fisher_exact([[tp, fp], [fn, tn]], alternative="greater").pvalue
            a, lo, hi, bad = auc_cluster_ci(g, n_boot, seed)
            m = murphy(g.p, lab)
            rows.append(dict(
                model=model, split=name, n=len(g), n_pos=int(lab.sum()),
                base_rate=float(lab.mean()), brier=m["brier"], brier_const0=float(lab.mean()),
                reliability=m["reliability"], resolution=m["resolution"],
                uncertainty=m["uncertainty"], within_bin=m["within_bin"],
                bin_n=";".join(map(str, m["bin_n"])),
                bin_mean_p=";".join(f"{v:.3f}" for v in m["bin_mean_p"]),
                bin_frac_pos=";".join(f"{v:.3f}" for v in m["bin_frac_pos"]),
                auc=a, auc_lo=lo, auc_hi=hi, auc_boot_dropped=bad,
                n_called=tp + fp, ppv=tp / (tp + fp) if tp + fp else float("nan"),
                fisher_p=float(fisher)))
    return pd.DataFrame(rows)


def dm_family(bt: pd.DataFrame, pairs, h: int, origins) -> pd.DataFrame:
    b = bt[bt.origin.isin([int(o) for o in origins])]
    rows = []
    for model, ref in pairs:
        for loss in ("squared", "absolute"):
            r = country_dm(b, model, ref, h=h, loss=loss)
            rows.append(dict(h=h, model=model, reference=ref, loss=loss,
                             origins=";".join(map(str, origins)),
                             mean_loss_diff_model_minus_ref=r.pop("mean_d"), **r))
    t = pd.DataFrame(rows)
    t.insert(t.columns.get_loc("p_t") + 1, "p_t_holm",
             t.groupby("loss", group_keys=False).p_t.apply(holm))
    return t
