import numpy as np
import pandas as pd

from gbci.retro import retro_calibration, retro_probs_gaussian, retro_samples, retro_scores

LOG975 = np.log(0.975)
NO_IMP = pd.DataFrame(columns=["unique_id", "ds", "bridge_end"])


def _long(slope_by_uid, years=range(1990, 2021)):
    rows = [(u, t, 3.0 + s * (t - 1990)) for u, s in slope_by_uid.items() for t in years]
    return pd.DataFrame(rows, columns=["unique_id", "ds", "y"])


def _keys(uids, origin=2005):
    return pd.DataFrame({"unique_id": list(uids), "origin": origin})


def test_retro_label():
    s = retro_samples(_long({"fall": -0.03, "flat": 0.0}), NO_IMP, _keys(["fall", "flat"]))
    s = s.set_index("unique_id")
    assert list(s.columns) == ["origin", "B", "A", "target", "label"]
    assert np.isclose(s.loc["fall", "B"], 3.0 - 0.03 * 14.0)
    assert np.isclose(s.loc["fall", "A"], 3.0 - 0.03 * 24.0)
    assert np.allclose(s.target, s.B + 10 * LOG975)
    assert bool(s.loc["fall", "label"]) and not bool(s.loc["flat", "label"])


def test_retro_drops_imputed_or_missing_years():
    long_df = _long({"a": -0.03, "b": -0.03, "c": -0.03})
    long_df = long_df[~((long_df.unique_id == "b") & (long_df.ds == 2003))]
    imp = pd.DataFrame({"unique_id": ["a"], "ds": [2014], "bridge_end": [2016]})
    s = retro_samples(long_df, imp, _keys(["a", "b", "c"]))
    assert list(s.unique_id) == ["c"]
    # imputation outside the six years does not matter
    imp2 = pd.DataFrame({"unique_id": ["a"], "ds": [2010], "bridge_end": [2012]})
    assert len(retro_samples(long_df, imp2, _keys(["a", "b", "c"]))) == 2


def _bt(model, yhat_by_h, half=0.1, bounds=True):
    rows = []
    for h in range(1, 11):
        yh = yhat_by_h(h)
        rows.append(dict(unique_id="a", origin=2005, ds=2005 + h, h=h, model=model, y_hat=yh,
                         lo80=np.nan, hi80=np.nan,
                         lo95=yh - half if bounds else np.nan,
                         hi95=yh + half if bounds else np.nan, y=yh))
    return pd.DataFrame(rows)


def test_retro_probs_gaussian():
    samples = retro_samples(_long({"a": -0.03}), NO_IMP, _keys(["a"]))
    t = samples.target.iloc[0]
    bt = pd.concat([_bt("low", lambda h: t - 1.0), _bt("high", lambda h: t + 1.0),
                    _bt("nobounds", lambda h: t, bounds=False)])
    p = retro_probs_gaussian(bt, samples)
    assert list(p.columns) == ["unique_id", "origin", "model", "p"]
    assert sorted(p.model) == ["high", "low"]
    assert len(p) == 2
    pp = p.set_index("model").p
    assert pp["low"] > 0.99 and pp["high"] < 0.01


def _samples_probs(labels, ps, uids=None, origin=2005, model="m"):
    n = len(labels)
    uids = uids or [f"c{i}" for i in range(n)]
    s = pd.DataFrame(dict(unique_id=uids, origin=origin, B=0.0, A=0.0, target=0.0, label=labels))
    p = pd.DataFrame(dict(unique_id=uids, origin=origin, model=model, p=ps))
    return s, p


def test_retro_scores_confusion():
    s, p = _samples_probs([True, False, False, True], [0.9, 0.2, 0.7, 0.1])
    r = retro_scores(s, p, {"all": (2005,)}, n_boot=50).iloc[0]
    assert (r.tp, r.fp, r.tn, r.fn) == (1, 1, 1, 1)
    assert r.n == 4 and r.n_pos == 2
    assert np.isclose(r.brier, np.mean([0.1**2, 0.2**2, 0.7**2, 0.9**2]))
    assert r.sensitivity == 0.5 and r.specificity == 0.5 and r.balanced_acc == 0.5
    assert r.split == "all" and r.model == "m"


def test_retro_scores_no_positives():
    s, p = _samples_probs([False, False, False], [0.1, 0.6, 0.2])
    r = retro_scores(s, p, {"all": (2005,)}, n_boot=20).iloc[0]
    assert np.isnan(r.sensitivity) and np.isnan(r.balanced_acc)
    assert r.specificity == 2 / 3


def test_retro_scores_splits():
    s1, p1 = _samples_probs([True, False], [0.9, 0.1], origin=2000)
    s2, p2 = _samples_probs([True, False], [0.2, 0.8], origin=2005)
    r = retro_scores(pd.concat([s1, s2]), pd.concat([p1, p2]),
                     {"early": (2000,), "late": (2005,)}, n_boot=20).set_index("split")
    assert r.loc["early", "brier"] < r.loc["late", "brier"]


def test_retro_calibration():
    s, p = _samples_probs([True, False, False, True], [0.05, 0.15, 0.7, 0.9])
    c = retro_calibration(s, p)
    assert list(c.columns) == ["model", "bin", "n", "mean_p", "frac_pos"]
    assert c.n.sum() == 4
    top = c[c.n > 0].iloc[-1]
    assert top.n == 2 and top.frac_pos == 0.5
