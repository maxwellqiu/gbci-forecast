"""Revision 1, plan §4–§5: test-origin DM family, AUC, Brier decomposition."""
import numpy as np
import pandas as pd
import pytest

from gbci.rev1.skill import auc, auc_cluster_ci, dm_family, murphy, skill_table


def test_auc_known_values():
    assert auc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) == pytest.approx(0.75)
    assert auc([0.5, 0.5], [0, 1]) == pytest.approx(0.5)  # ties count half
    assert np.isnan(auc([0.1, 0.2], [0, 0]))


def test_auc_cluster_ci_separable_is_one():
    d = pd.DataFrame({"unique_id": list("aabbccdd"), "p": [.9, .8, .1, .2, .95, .7, .05, .3],
                      "label": [1, 1, 0, 0, 1, 1, 0, 0]})
    est, lo, hi, n_bad = auc_cluster_ci(d, n_boot=200, seed=1)
    assert est == lo == hi == 1.0


def test_auc_cluster_ci_is_seeded():
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"unique_id": np.repeat(np.arange(30), 3), "p": rng.uniform(size=90),
                      "label": rng.uniform(size=90) < 0.3})
    assert auc_cluster_ci(d, 300, 5) == auc_cluster_ci(d, 300, 5)


def test_murphy_components_add_up_to_brier():
    rng = np.random.default_rng(3)
    p = rng.uniform(size=200)
    y = (rng.uniform(size=200) < p).astype(float)
    m = murphy(p, y)
    bs = np.mean((p - y) ** 2)
    assert m["brier"] == pytest.approx(bs)
    assert m["reliability"] - m["resolution"] + m["uncertainty"] + m["within_bin"] == \
        pytest.approx(bs)
    assert m["uncertainty"] == pytest.approx(y.mean() * (1 - y.mean()))
    assert sum(m["bin_n"]) == 200 and len(m["bin_n"]) == 5


def test_murphy_constant_forecast_has_no_resolution():
    y = np.array([0, 0, 0, 1.0])
    m = murphy(np.zeros(4), y)
    assert m["resolution"] == pytest.approx(0) and m["brier"] == pytest.approx(0.25)


def test_skill_table_columns_and_baseline():
    samples = pd.DataFrame({"unique_id": list("abcd"), "origin": [2008] * 4,
                            "label": [True, False, False, False]})
    probs = pd.DataFrame({"unique_id": list("abcd"), "origin": [2008] * 4, "model": "m",
                          "p": [0.9, 0.6, 0.1, 0.2]})
    t = skill_table(samples, probs, {"test": (2008,)}, n_boot=50).iloc[0]
    assert t.n == 4 and t.n_pos == 1
    assert t.brier_const0 == pytest.approx(0.25)  # always "not on track"
    assert t.n_called == 2 and t.ppv == pytest.approx(0.5)
    assert 0 <= t.fisher_p <= 1 and t.auc == pytest.approx(1.0)


def _bt(model, origin, errs):
    return pd.DataFrame({"unique_id": [f"c{i}" for i in range(len(errs))], "origin": origin,
                         "h": 10, "model": model, "y": 0.0,
                         "y_hat": np.log1p(np.asarray(errs, float))})


def test_dm_family_uses_only_given_origins_and_holm_per_loss():
    bt = pd.concat([_bt("bayes", 2008, [0.1] * 5), _bt("ets", 2008, [0.2, .3, .25, .2, .3]),
                    _bt("ens", 2008, [0.2, .3, .25, .2, .3]),
                    _bt("bayes", 2004, [9] * 5), _bt("ets", 2004, [0] * 5),
                    _bt("ens", 2004, [0] * 5)])
    t = dm_family(bt, [("bayes", "ets"), ("bayes", "ens")], h=10, origins=(2008,))
    assert set(t.loss) == {"squared", "absolute"} and len(t) == 4
    assert (t.mean_loss_diff_model_minus_ref < 0).all()  # 2004 rows would flip the sign
    for _, g in t.groupby("loss"):
        assert (g.p_t_holm >= g.p_t).all()
