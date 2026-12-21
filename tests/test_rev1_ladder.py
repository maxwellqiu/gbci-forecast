"""Revision 1: rank-normalised diagnostics and the convergence ladder (plan §2)."""
import numpy as np
import pandas as pd
import pytest

from gbci.models import bayes
from gbci.rev1 import ladder
from gbci.rev1.diagnostics import converged, country_flags, rank_diagnostics

from test_models_bayes import _make_long

TINY = dict(num_warmup=60, num_samples=60, num_chains=2)


@pytest.fixture(scope="module")
def tiny_fit():
    df, groups = _make_long()
    return bayes.fit_bayes(df, groups, window=20, **TINY)


def test_rank_diagnostics_names_match_frozen_diagnostics(tiny_fit):
    d = rank_diagnostics(tiny_fit, num_chains=2)
    assert list(d.columns) == ["param", "rhat", "ess_bulk", "ess_tail", "n_divergent"]
    assert set(d.param) == set(tiny_fit.diagnostics.param)
    assert d.n_divergent.nunique() == 1
    assert d.rhat.notna().all() and (d.ess_bulk > 0).all() and (d.ess_tail > 0).all()


def test_rank_diagnostics_mu_last_is_level_at_each_country_last_year(tiny_fit):
    import arviz as az
    d = rank_diagnostics(tiny_fit, num_chains=2).set_index("param")
    c = tiny_fit.ids.index("A1")
    t = int(tiny_fit.last_year[c] - tiny_fit.years[0])
    x = tiny_fit.mu[:, c, t].reshape(2, -1)
    assert d.loc["mu_last[A1]", "rhat"] == pytest.approx(float(az.rhat(x)))


def _diag(rhat=1.0, bulk=1000.0, tail=1000.0, div=0, params=("phi", "beta[A1]")):
    n = len(params)
    return pd.DataFrame({"param": list(params), "rhat": [rhat] * n, "ess_bulk": [bulk] * n,
                         "ess_tail": [tail] * n, "n_divergent": [div] * n})


@pytest.mark.parametrize("kw,ok", [
    (dict(), True),
    (dict(rhat=1.0101), False),
    (dict(bulk=399.0), False),
    (dict(tail=399.0), False),
    (dict(div=1), False),
    (dict(rhat=1.01, bulk=400.0, tail=400.0), True),
])
def test_converged_thresholds(kw, ok):
    assert converged(_diag(**kw)) is ok


def test_converged_nan_rhat_fails():
    d = _diag()
    d.loc[0, "rhat"] = np.nan
    assert converged(d) is False


def test_country_flags():
    d = pd.DataFrame({"param": ["phi", "beta[A1]", "sigma_slope[A1]", "beta[B1]", "mu_last[B1]"],
                      "rhat": [1.5, 1.0, 1.02, 1.0, 1.0],
                      "ess_bulk": [10, 900, 900, 900, 300], "ess_tail": [10, 900, 900, 900, 900],
                      "n_divergent": [0] * 5})
    f = country_flags(d, ["A1", "B1"]).set_index("unique_id")
    assert not f.loc["A1", "converged_rank"]  # R-hat 1.02 on sigma_slope
    assert not f.loc["B1", "converged_rank"]  # bulk-ESS 300 on mu_last
    assert f.loc["A1", "max_rhat_rank"] == pytest.approx(1.02)


def test_centred_sigma_restores_frozen_value():
    before = bayes._CENTRED_SIGMA
    with pytest.raises(RuntimeError):
        with ladder.centred_sigma(("slope",)):
            assert bayes._CENTRED_SIGMA == ("slope",)
            raise RuntimeError
    assert bayes._CENTRED_SIGMA == before == ()


def test_centred_fit_samples_log_sigma_site():
    df, groups = _make_long()
    with ladder.centred_sigma(("level",)):
        fit = bayes.fit_bayes(df, groups, window=20, num_warmup=20, num_samples=20, num_chains=1)
    assert fit.params["sigma_level"].shape == (20, df.unique_id.nunique())


class _Scripted:
    """Stands in for fit_bayes; returns objects whose diagnostics are scripted per call."""

    def __init__(self, diags):
        self.diags, self.calls = list(diags), []

    def __call__(self, train, groups, missing=None, **kw):
        self.calls.append(dict(kw, centred=bayes._CENTRED_SIGMA))
        return type("F", (), {"d": self.diags.pop(0)})()


def _diag_fn(fit, num_chains):
    return fit.d


LEVEL_KEYS = ("num_warmup", "num_samples", "num_chains", "target_accept_prob",
              "max_tree_depth", "dense_mass")


def test_ladder_stops_at_first_converged_level():
    fn = _Scripted([_diag()])
    rec = []
    f = ladder.ladder_fit(None, None, None, fit_fn=fn, diag_fn=_diag_fn, records=rec,
                          window=20, seed=42)
    assert len(fn.calls) == 1 and f.rev1["level"] == 1 and f.rev1["converged"]
    assert {k: fn.calls[0][k] for k in LEVEL_KEYS} == ladder.LEVELS[1]
    assert fn.calls[0]["window"] == 20 and fn.calls[0]["seed"] == 42


def test_ladder_centres_only_flagged_sigmas_then_escalates():
    bad = _diag(rhat=1.2, params=("sigma_slope[A1]", "beta[A1]"))
    fn = _Scripted([bad, bad, _diag()])
    rec = []
    f = ladder.ladder_fit(None, None, None, fit_fn=fn, diag_fn=_diag_fn, records=rec,
                          window=20, seed=42)
    assert [c["centred"] for c in fn.calls] == [(), ("slope",), ("slope",)]
    assert fn.calls[2]["dense_mass"] is True and fn.calls[2]["target_accept_prob"] == 0.99
    assert f.rev1["level"] == 3 and f.rev1["converged"]
    assert [r["level"] for r in rec] == [1, 2, 3]
    assert bayes._CENTRED_SIGMA == ()


def test_ladder_skips_level_two_when_no_sigma_flagged():
    bad = _diag(rhat=1.2, params=("phi", "beta[A1]"))
    fn = _Scripted([bad, bad])
    rec = []
    f = ladder.ladder_fit(None, None, None, fit_fn=fn, diag_fn=_diag_fn, records=rec,
                          window=20, seed=42)
    assert len(fn.calls) == 2 and fn.calls[1]["centred"] == ()
    assert [r["level"] for r in rec] == [1, 2, 3] and rec[1]["skipped"]
    assert f.rev1["level"] == 3 and not f.rev1["converged"]


def test_patched_backtest_uses_ladder(monkeypatch):
    """run_backtest_bayes (unchanged) picks up the ladder through the patch."""
    from gbci.backtest import run_backtest_bayes
    monkeypatch.setattr(ladder, "LEVELS", {1: dict(TINY, target_accept_prob=0.8,
                                                   max_tree_depth=6, dense_mass=False),
                                           2: None, 3: None})
    df, groups = _make_long()
    rec = []
    with ladder.patched(records=rec, stop_after=1):
        rows, probs, diag = run_backtest_bayes(df, groups, origins=(2010,), horizon=10,
                                               min_train=20, bayes_kwargs=dict(window=20))
    assert bayes.fit_bayes is ladder._ORIGINAL_FIT
    assert len(rec) == 1 and rec[0]["level"] == 1 and rows.origin.unique().tolist() == [2010]
    assert len(probs) == df.unique_id.nunique()
