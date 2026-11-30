import numpy as np
import pandas as pd
import pytest

from gbci.backtest import FORECAST_COLS

FAST = dict(num_warmup=150, num_samples=150, num_chains=1)
H = 10
END = 2023
YEARS = np.arange(END - 39, END + 1)  # 40 years


def _series(rng, uid, years, slope, level):
    y = level + slope * (years - years[0]) + rng.normal(0, 0.02, len(years))
    return pd.DataFrame({"unique_id": uid, "ds": years.astype(int), "y": y})


def _make_long():
    rng = np.random.default_rng(42)
    parts = []
    for i, uid in enumerate(["A1", "A2", "A3", "A4"]):
        parts.append(_series(rng, uid, YEARS, -0.02, 2.6 + 0.2 * i))
    for i, uid in enumerate(["B1", "B2"]):
        parts.append(_series(rng, uid, YEARS, 0.005, 2.4 + 0.3 * i))
    df = pd.concat(parts, ignore_index=True)
    groups = pd.Series({u: ("A" if u.startswith("A") else "B") for u in df.unique_id.unique()})
    return df, groups


@pytest.fixture
def bayes_long():
    return _make_long()


@pytest.fixture(scope="module")
def base_fc():
    from gbci.models.bayes import forecast_bayes
    df, groups = _make_long()
    return df, forecast_bayes(df, H, groups, window=None, **FAST)


@pytest.fixture(scope="module")
def rich():
    """Base data plus: 3 interior missing years (y=99) in A1; a singleton region C country
    with 15 years ending 3 years before the others; a region-A country with only 12 years."""
    from gbci.models.bayes import fit_bayes, forecast_bayes
    df, groups = _make_long()
    rng = np.random.default_rng(7)
    miss_years = [2000, 2001, 2002]
    df.loc[(df.unique_id == "A1") & df.ds.isin(miss_years), "y"] = 99.0
    missing = pd.DataFrame({"unique_id": "A1", "ds": miss_years})
    c1 = _series(rng, "C1", np.arange(2006, 2021), -0.01, 3.0)
    a5 = _series(rng, "A5", np.arange(END - 11, END + 1), -0.02, 2.9)
    df = pd.concat([df, c1, a5], ignore_index=True)
    groups = pd.concat([groups, pd.Series({"C1": "C", "A5": "A"})])
    fit = fit_bayes(df, groups, missing=missing, window=None, **FAST)
    fc = forecast_bayes(df, H, groups, missing=missing, window=None, **FAST)
    return df, groups, missing, fit, fc


def _change(df, fc, uid, h=H):
    last = df[(df.unique_id == uid)].sort_values("ds").iloc[-1]
    f = fc[fc.unique_id == uid].sort_values("ds")
    assert int(f.ds.iloc[0]) == int(last.ds) + 1
    return float(f.y_hat.iloc[h - 1]) - float(last.y)


def test_forecast_bayes_shape_and_order(base_fc):
    _, fc = base_fc
    assert list(fc.columns) == FORECAST_COLS
    assert len(fc) == 60
    assert (fc.model == "bayes").all()
    assert pd.api.types.is_integer_dtype(fc.ds)
    assert not fc.duplicated(["unique_id", "ds"]).any()
    assert (fc.lo95 <= fc.lo80).all() and (fc.lo80 <= fc.y_hat).all()
    assert (fc.y_hat <= fc.hi80).all() and (fc.hi80 <= fc.hi95).all()
    assert set(fc.ds) == set(range(END + 1, END + H + 1))


def test_bayes_recovers_declining_trend(base_fc):
    df, fc = base_fc
    changes = [_change(df, fc, u) for u in ["A1", "A2", "A3", "A4"]]
    assert -0.30 <= np.mean(changes) <= -0.10


def test_bayes_deterministic(base_fc, bayes_long):
    from gbci.models.bayes import forecast_bayes
    df, groups = bayes_long
    _, fc1 = base_fc
    fc2 = forecast_bayes(df, H, groups, window=None, **FAST)
    np.testing.assert_array_equal(fc1.y_hat.to_numpy(), fc2.y_hat.to_numpy())
    np.testing.assert_array_equal(fc1.hi95.to_numpy(), fc2.hi95.to_numpy())


def test_bayes_masks_missing_years(rich):
    df, _, _, _, fc = rich
    num = fc[["y_hat", "lo80", "hi80", "lo95", "hi95"]].to_numpy()
    assert np.isfinite(num).all()
    last = df[df.unique_id == "A1"].sort_values("ds").iloc[-1]
    y1 = fc[fc.unique_id == "A1"].sort_values("ds").y_hat.iloc[0]
    assert abs(y1 - last.y) < 0.2


def test_bayes_singleton_region(rich):
    _, _, _, fit, fc = rich
    f = fc[fc.unique_id == "C1"]
    assert len(f) == 10
    assert list(f.ds) == list(range(2021, 2031))
    assert np.isfinite(f[["y_hat", "lo80", "hi80", "lo95", "hi95"]].to_numpy()).all()
    assert "C1" in fit.ids


def test_bayes_pools_short_series(rich):
    df, _, _, _, fc = rich
    assert -0.35 <= _change(df, fc, "A5") <= -0.05


def test_bayes_window(bayes_long):
    from gbci.models.bayes import fit_bayes
    df, groups = bayes_long
    fit = fit_bayes(df, groups, window=20, **FAST)
    assert fit.years.max() - fit.years.min() + 1 <= 20
    assert fit.years.max() == END
    S = FAST["num_samples"]
    assert fit.mu.shape == (S, 6, len(fit.years)) and fit.delta.shape == fit.mu.shape


def test_get_forecaster_bayes_needs_groups():
    from gbci.models.registry import get_forecaster
    with pytest.raises(ValueError):
        get_forecaster("bayes")
    _, groups = _make_long()
    assert callable(get_forecaster("bayes", groups=groups))
    assert callable(get_forecaster("drift"))


def test_level_draws_matches_predict_draws(rich):
    from gbci.models.bayes import level_draws, predict_draws
    _, _, _, fit, _ = rich
    last = {u: (2020 if u == "C1" else END) for u in fit.ids}
    _, mu10 = predict_draws(fit, 10, seed=3)
    _, mu15 = predict_draws(fit, 15, seed=3)
    np.testing.assert_array_equal(mu10, mu15[:, :, :10])  # horizon prefix is stable
    for year in (2022, 2027, 2030):
        lv = level_draws(fit, year, seed=3)
        assert lv.shape == (fit.mu.shape[0], len(fit.ids))
        for c, u in enumerate(fit.ids):
            if last[u] < year:
                np.testing.assert_array_equal(lv[:, c], mu10[:, c, year - last[u] - 1])
    # in-sample: the smoothed latent state
    t = int(np.where(fit.years == 2015)[0][0])
    np.testing.assert_array_equal(level_draws(fit, 2015, seed=3), fit.mu[:, :, t])


def test_predict_draws_shape_and_seed(rich):
    from gbci.models.bayes import predict_draws
    _, _, _, fit, _ = rich
    y_a, mu_a = predict_draws(fit, 5, seed=1)
    y_b, mu_b = predict_draws(fit, 5, seed=1)
    y_c, _ = predict_draws(fit, 5, seed=2)
    S = fit.mu.shape[0]
    assert y_a.shape == mu_a.shape == (S, len(fit.ids), 5)
    np.testing.assert_array_equal(y_a, y_b)
    np.testing.assert_array_equal(mu_a, mu_b)
    assert not np.array_equal(y_a, y_c)
    assert np.isfinite(y_a).all() and np.isfinite(mu_a).all()
    assert (y_a.std(axis=0) > mu_a.std(axis=0)).all()  # observation noise is included


def test_bayes_diagnostics(rich):
    _, _, _, fit, _ = rich
    d = fit.diagnostics
    assert list(d.columns) == ["param", "rhat", "ess", "n_divergent"]
    assert len(d) > 0
    assert d.rhat.isna().all()  # one chain: R-hat undefined
    assert (d.ess > 0).all()
    assert {"phi", "m_global"} <= set(d.param)
    for k in ("beta", "phi", "sigma_obs", "sigma_level", "sigma_slope", "m"):
        assert k in fit.params
    assert fit.params["beta"].shape == (fit.mu.shape[0], len(fit.ids))


def test_kalman_loglik_matches_dense():
    """Kalman marginal log-likelihood == brute-force MVN density of the observed y.

    1 country, 7 slots: slot 0 is left padding, slots 1..6 are 6 years with slot 3 masked;
    the initial-state prior sits at the first observed slot (1)."""
    from scipy.stats import multivariate_normal
    from gbci.models.bayes import kalman_loglik
    y = np.array([0.0, 3.00, 2.97, 0.0, 2.93, 2.92, 2.88])
    mask = np.array([False, True, True, False, True, True, True])
    start, L = 1, len(y)
    m0 = np.array([3.01, -0.015])
    P0 = np.diag([0.1 ** 2, 0.03 ** 2])
    beta, phi, so, sl, ss = -0.02, 0.7, 0.03, 0.01, 0.004
    F = np.array([[1.0, 1.0], [0.0, phi]])
    c = np.array([0.0, beta * (1 - phi)])
    # x_t = mean_t + A_t @ u, u = (u0[2], w_{start+1..L-1}[2 each]) standard normal
    n_u = 2 + 2 * (L - 1 - start)
    mean, A = m0.copy(), np.zeros((2, n_u))
    A[:, :2] = np.linalg.cholesky(P0)
    means, As = {start: mean}, {start: A}
    for t in range(start + 1, L):
        mean = F @ mean + c
        A = F @ A
        k = 2 + 2 * (t - start - 1)
        A[:, k:k + 2] += np.diag([sl, ss])
        means[t], As[t] = mean, A
    obs = [t for t in range(L) if mask[t]]
    mu_y = np.array([means[t][0] for t in obs])
    B = np.array([As[t][0] for t in obs])
    cov = B @ B.T + so ** 2 * np.eye(len(obs))
    dense = multivariate_normal(mu_y, cov).logpdf(y[obs])
    ll = kalman_loglik(y[None], mask[None], np.array([start]), m0[None], P0, np.array([beta]),
                       phi, np.array([so]), np.array([sl]), np.array([ss]))
    assert ll.shape == (1,)
    np.testing.assert_allclose(ll[0], dense, rtol=1e-10, atol=1e-10)


def test_convergence_flags_nan_rhat_with_several_chains():
    from gbci.models.bayes import convergence_issues, convergence_message
    d = pd.DataFrame({"param": ["a", "b", "c"], "rhat": [1.0, np.nan, 1.2], "ess": 50.0,
                      "n_divergent": 0})
    bad, n_div = convergence_issues(d, 1.01, num_chains=4)
    assert list(bad.param) == ["b", "c"] and n_div == 0
    bad1, _ = convergence_issues(d, 1.01, num_chains=1)  # one chain: R-hat is undefined
    assert list(bad1.param) == ["c"]
    msg = convergence_message(d, 1.01, 4, label="who main")
    assert "who main" in msg and "1.200" in msg and "2 parameters" in msg
    only_nan = d.assign(rhat=[1.0, np.nan, 1.0])
    assert "NaN" in convergence_message(only_nan, 1.01, 4)
    assert convergence_message(d.assign(rhat=1.0), 1.01, 4) is None
    assert "5 divergent" in convergence_message(d.assign(rhat=1.0, n_divergent=5), 1.01, 4)


def test_sampler_settings_reach_nuts(bayes_long, monkeypatch):
    import gbci.models.bayes as B
    seen = {}
    real = B.NUTS

    def nuts(model, **kw):
        seen.update(kw)
        return real(model, **kw)

    monkeypatch.setattr(B, "NUTS", nuts)
    df, groups = bayes_long
    fc = B.forecast_bayes(df, 2, groups, window=10, num_warmup=20, num_samples=20, num_chains=1,
                          target_accept_prob=0.95, max_tree_depth=8, dense_mass=True)
    assert seen == {"target_accept_prob": 0.95, "max_tree_depth": 8, "dense_mass": True}
    assert len(fc) == 2 * df.unique_id.nunique()
