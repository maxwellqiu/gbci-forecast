"""Hierarchical Bayesian damped local linear trend model (NumPyro), registered as ``bayes``.

All countries are fitted jointly on the log rate y (design spec §5.1–5.2). For country c
and year t:

    y[c,t]     ~ Normal(mu[c,t], sigma_obs[c])                  (masked where unobserved)
    mu[c,t]     = mu[c,t-1] + delta[c,t-1] + sigma_level[c] * z1[c,t]
    delta[c,t]  = beta[c] + phi * (delta[c,t-1] - beta[c]) + sigma_slope[c] * z2[c,t]
    beta[c]     ~ Normal(m[region(c)], tau_beta),  m[r] ~ Normal(m_global, tau_region)
    log sigma_k[c] ~ Normal(loc_k, scale_k)  for k in {obs, level, slope}

The trend is damped towards the country's own long-run slope beta[c] (not towards 0),
and beta is partially pooled within region, regions towards the global mean.

Data handling
  * Each country uses its own last ``window`` years, counted back from that country's own
    last year in ``train`` (``window=None``: all years). The countries share one calendar
    grid spanning the union of their windowed years; y is masked where it is absent,
    non-finite or listed in ``missing`` (imputed years are unobserved, not data).
  * A country's latent state starts at its first observed year in the window; grid years
    before that are not part of its model (stored as NaN in ``BayesFit.mu``/``delta``).
    After its last year the state keeps evolving unobserved up to the grid's end.
  * A country's "last year" is its largest ``ds`` in ``train`` (as for every other
    forecaster); forecasts are for the h years after it.

Parameterisation: fully non-centred (every state innovation, country effect and log-scale
is a standard-normal deviate times a scale); the recursion runs in ``jax.lax.scan``.
Default float32 on CPU (x64 is not enabled; it was not needed at this scale).

Priors (weakly informative on the log-rate scale: levels 2–3.5, annual changes
-0.03..+0.01, noise sd 0.02–0.1). Initial values, not tuned; per spec §5.3 they may be
tuned only on the development origins.
  * m_global ~ Normal(-0.01, 0.02);  tau_region ~ HalfNormal(0.01);  tau_beta ~ HalfNormal(0.01)
  * phi ~ Beta(8, 2)
  * loc_obs ~ Normal(log 0.04, 0.7),  loc_level ~ Normal(log 0.01, 0.7),
    loc_slope ~ Normal(log 0.002, 0.7);  each scale_k ~ HalfNormal(0.5)
  * initial state: mu0[c] ~ Normal(first observed y, 0.1);
    delta0[c] ~ Normal(OLS slope of the first 5 observed points (0 if < 2 points), 0.03)

Forecasting (``predict_draws``/``level_draws``): for target years inside the grid the
posterior latent states are used; beyond the grid each posterior draw is simulated forward
from its last grid state with numpy (seeded; the path for step k does not depend on how far
the simulation runs, so different horizons share the same path). Predictive y adds
Normal(0, sigma_obs) noise.
"""
import os
import warnings
from dataclasses import dataclass

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import numpyro  # noqa: E402
import numpyro.distributions as dist  # noqa: E402
import pandas as pd  # noqa: E402
from numpyro.diagnostics import summary  # noqa: E402
from numpyro.infer import MCMC, NUTS  # noqa: E402

from gbci.backtest import FORECAST_COLS  # noqa: E402
from gbci.config import LEVELS, SEED  # noqa: E402

jax.config.update("jax_platform_name", "cpu")

UNCLASSIFIED = "Unclassified"
_SIGMA_LOC = {"obs": np.log(0.04), "level": np.log(0.01), "slope": np.log(0.002)}
_SIGMA_LOC_SD = 0.7
_SIGMA_SCALE = 0.5
_MU0_SD = 0.1
_DELTA0_SD = 0.03
_INIT_POINTS = 5
_COUNTRY_PARAMS = ("beta", "sigma_obs", "sigma_level", "sigma_slope")


@dataclass
class BayesFit:
    ids: list[str]
    years: np.ndarray  # calendar grid (int)
    mu: np.ndarray  # (S, C, T) latent level; NaN before a country's first observed year
    delta: np.ndarray  # (S, C, T) latent slope
    params: dict[str, np.ndarray]
    diagnostics: pd.DataFrame  # param, rhat, ess, n_divergent
    last_year: np.ndarray | None = None  # (C,) each country's last year; None -> grid end
    regions: list[str] | None = None  # region of each country


def _last_years(fit: BayesFit) -> np.ndarray:
    if fit.last_year is None:
        return np.full(len(fit.ids), int(fit.years[-1]))
    return np.asarray(fit.last_year, dtype=int)


def _prepare(train, groups, missing, window):
    df = train[["unique_id", "ds", "y"]].copy()
    df["unique_id"] = df["unique_id"].astype(str)
    df["ds"] = df["ds"].astype(int)
    last = df.groupby("unique_id")["ds"].max()
    if window is not None:
        df = df[df["ds"] > df["unique_id"].map(last) - int(window)]
    ids = sorted(last.index)
    years = np.arange(int(df["ds"].min()), int(df["ds"].max()) + 1)
    C, T = len(ids), len(years)
    y = np.full((C, T), np.nan)
    ci = df["unique_id"].map({u: i for i, u in enumerate(ids)}).to_numpy()
    y[ci, df["ds"].to_numpy() - years[0]] = df["y"].to_numpy(float)
    mask = np.isfinite(y)
    if missing is not None and len(missing):
        idx = {u: i for i, u in enumerate(ids)}
        for u, d in zip(missing["unique_id"].astype(str), missing["ds"].astype(int)):
            if u in idx and years[0] <= d <= years[-1]:
                mask[idx[u], d - years[0]] = False
    if not mask.any(axis=1).all():
        empty = [u for u, m in zip(ids, mask.any(axis=1)) if not m]
        raise ValueError(f"no observed years in the window for {empty}")
    start = mask.argmax(axis=1)
    y0 = np.empty(C)
    d0 = np.zeros(C)
    for c in range(C):
        t_obs = np.flatnonzero(mask[c])[:_INIT_POINTS]
        y0[c] = y[c, t_obs[0]]
        if len(t_obs) >= 2:
            d0[c] = np.polyfit(t_obs.astype(float), y[c, t_obs], 1)[0]
    reg = groups.copy()
    reg.index = reg.index.astype(str)
    region_of = [str(reg[u]) if u in reg.index and pd.notna(reg[u]) else UNCLASSIFIED for u in ids]
    regions = sorted(set(region_of))
    region_idx = np.array([regions.index(r) for r in region_of])
    data = dict(y=np.where(mask, y, 0.0), mask=mask, start=start, y0=y0, d0=d0,
                region_idx=region_idx, n_regions=len(regions))
    last_year = np.array([int(last[u]) for u in ids])
    return ids, years, region_of, last_year, data


def _model(y, mask, start, y0, d0, region_idx, n_regions):
    C, T = y.shape
    m_global = numpyro.sample("m_global", dist.Normal(-0.01, 0.02))
    tau_region = numpyro.sample("tau_region", dist.HalfNormal(0.01))
    z_m = numpyro.sample("z_m", dist.Normal(0, 1).expand([n_regions]).to_event(1))
    m = numpyro.deterministic("m", m_global + tau_region * z_m)
    tau_beta = numpyro.sample("tau_beta", dist.HalfNormal(0.01))
    z_beta = numpyro.sample("z_beta", dist.Normal(0, 1).expand([C]).to_event(1))
    beta = numpyro.deterministic("beta", m[region_idx] + tau_beta * z_beta)
    phi = numpyro.sample("phi", dist.Beta(8.0, 2.0))
    sig = {}
    for k, loc in _SIGMA_LOC.items():
        lk = numpyro.sample(f"loc_{k}", dist.Normal(loc, _SIGMA_LOC_SD))
        sk = numpyro.sample(f"scale_{k}", dist.HalfNormal(_SIGMA_SCALE))
        zk = numpyro.sample(f"z_{k}", dist.Normal(0, 1).expand([C]).to_event(1))
        sig[k] = numpyro.deterministic(f"sigma_{k}", jnp.exp(lk + sk * zk))
    z0 = numpyro.sample("z0", dist.Normal(0, 1).expand([2, C]).to_event(2))
    mu0 = y0 + _MU0_SD * z0[0]
    dl0 = d0 + _DELTA0_SD * z0[1]
    z = numpyro.sample("z", dist.Normal(0, 1).expand([T, 2, C]).to_event(3))

    def step(carry, inp):
        mu_prev, d_prev = carry
        t, zt = inp
        mu_t = mu_prev + d_prev + sig["level"] * zt[0]
        d_t = beta + phi * (d_prev - beta) + sig["slope"] * zt[1]
        before = t <= start
        mu_t = jnp.where(before, mu0, mu_t)
        d_t = jnp.where(before, dl0, d_t)
        return (mu_t, d_t), (mu_t, d_t)

    _, (mus, dls) = jax.lax.scan(step, (mu0, dl0), (jnp.arange(T), z))
    mu = numpyro.deterministic("mu", mus.T)
    numpyro.deterministic("delta", dls.T)
    numpyro.sample("y", dist.Normal(mu, sig["obs"][:, None]).mask(mask), obs=y)


def _diagnostics(grouped, n_div, num_chains, ids, regions, last_idx):
    sites = {"m_global": None, "tau_region": None, "tau_beta": None, "phi": None}
    for k in _SIGMA_LOC:
        sites[f"loc_{k}"] = None
        sites[f"scale_{k}"] = None
    sites["m"] = regions
    for k in _COUNTRY_PARAMS:
        sites[k] = ids
    draws = {k: np.asarray(grouped[k]) for k in sites}
    mu = np.asarray(grouped["mu"])
    draws["mu_last"] = mu[:, :, np.arange(len(ids)), last_idx]
    sites["mu_last"] = ids
    stats = summary(draws, group_by_chain=True)
    rows = []
    for k, labels in sites.items():
        rh = np.atleast_1d(stats[k]["r_hat"])
        ne = np.atleast_1d(stats[k]["n_eff"])
        names = [k] if labels is None else [f"{k}[{lab}]" for lab in labels]
        for name, r, e in zip(names, rh, ne):
            rows.append((name, np.nan if num_chains < 2 else float(r), float(e), int(n_div)))
    return pd.DataFrame(rows, columns=["param", "rhat", "ess", "n_divergent"])


def fit_bayes(train: pd.DataFrame, groups: pd.Series, missing: pd.DataFrame | None = None,
              window: int | None = 30, num_warmup=500, num_samples=500, num_chains=4,
              seed=SEED, rhat_max=1.01) -> BayesFit:
    ids, years, region_of, last_year, data = _prepare(train, groups, missing, window)
    mcmc = MCMC(NUTS(_model), num_warmup=num_warmup, num_samples=num_samples,
                num_chains=num_chains, chain_method="sequential", progress_bar=False)
    mcmc.run(jax.random.PRNGKey(seed), **{k: (jnp.asarray(v) if isinstance(v, np.ndarray) else v)
                                          for k, v in data.items()}, extra_fields=("diverging",))
    grouped = mcmc.get_samples(group_by_chain=True)
    n_div = int(np.asarray(mcmc.get_extra_fields()["diverging"]).sum())
    regions = sorted(set(region_of))
    last_idx = np.minimum(last_year, years[-1]) - years[0]
    diag = _diagnostics(grouped, n_div, num_chains, ids, regions, last_idx)
    bad = diag[diag.rhat > rhat_max]
    if len(bad) or n_div:
        warnings.warn(f"bayes: {n_div} divergent transitions; {len(bad)} parameters with "
                      f"R-hat > {rhat_max}" + (f" (max {bad.rhat.max():.3f} at "
                                                f"{bad.loc[bad.rhat.idxmax(), 'param']})"
                                                if len(bad) else ""), stacklevel=2)
    flat = {k: np.asarray(v, dtype=float).reshape((-1,) + v.shape[2:]) for k, v in grouped.items()}
    mu, delta = flat.pop("mu"), flat.pop("delta")
    before = np.arange(len(years))[None, :] < data["start"][:, None]
    mu[:, before] = np.nan
    delta[:, before] = np.nan
    keep = ("m_global", "tau_region", "tau_beta", "phi", "m", *_COUNTRY_PARAMS,
            *(f"{p}_{k}" for k in _SIGMA_LOC for p in ("loc", "scale")))
    params = {k: flat[k] for k in keep}
    params["region_idx"] = data["region_idx"]
    return BayesFit(ids=ids, years=years, mu=mu, delta=delta, params=params, diagnostics=diag,
                    last_year=last_year, regions=region_of)


def _simulate(fit: BayesFit, steps: int, seed: int) -> np.ndarray:
    """Latent level for the ``steps`` years after the grid's end: (steps, S, C)."""
    rng = np.random.default_rng([seed, 0])
    mu, d = fit.mu[:, :, -1].copy(), fit.delta[:, :, -1].copy()
    beta, phi = fit.params["beta"], fit.params["phi"][:, None]
    sl, ss = fit.params["sigma_level"], fit.params["sigma_slope"]
    out = np.empty((steps,) + mu.shape)
    for k in range(steps):
        z = rng.standard_normal((2,) + mu.shape)
        mu, d = mu + d + sl * z[0], beta + phi * (d - beta) + ss * z[1]
        out[k] = mu
    return out


def _level_at(fit: BayesFit, year_idx: np.ndarray, sim: np.ndarray) -> np.ndarray:
    """mu draws (S, C) at grid index year_idx[c] (>= len(years) reads the simulation)."""
    T = len(fit.years)
    S, C = fit.mu.shape[:2]
    out = np.empty((S, C))
    for c in range(C):
        t = int(year_idx[c])
        out[:, c] = fit.mu[:, c, t] if t < T else sim[t - T][:, c]
    return out


def predict_draws(fit: BayesFit, h: int, seed=SEED) -> tuple[np.ndarray, np.ndarray]:
    """(y_draws, mu_draws), each (S, C, h), for the h years after each country's last year."""
    last = _last_years(fit)
    y_first = int(fit.years[0])
    steps = max(0, int((last + h).max()) - int(fit.years[-1]))
    sim = _simulate(fit, steps, seed)
    mu = np.stack([_level_at(fit, last + k - y_first, sim) for k in range(1, h + 1)], axis=-1)
    rng = np.random.default_rng([seed, 1])
    eps = np.stack([rng.standard_normal(mu.shape[:2]) for _ in range(h)], axis=-1)
    y = mu + fit.params["sigma_obs"][:, :, None] * eps
    return y, mu


def level_draws(fit: BayesFit, year: int, seed=SEED) -> np.ndarray:
    """Latent level mu[c, year] draws, (S, C): smoothed state inside the grid, simulated
    (the same path as ``predict_draws`` under the same seed) beyond it."""
    y_first, y_last = int(fit.years[0]), int(fit.years[-1])
    if year < y_first:
        raise ValueError(f"year {year} is before the fitted grid ({y_first}-{y_last})")
    sim = _simulate(fit, max(0, year - y_last), seed)
    return _level_at(fit, np.full(len(fit.ids), year - y_first), sim)


def _frame(fit: BayesFit, h: int, seed: int, levels=LEVELS) -> pd.DataFrame:
    y, _ = predict_draws(fit, h, seed)
    last = _last_years(fit)
    C = len(fit.ids)
    out = pd.DataFrame({
        "unique_id": np.repeat(fit.ids, h),
        "ds": (last[:, None] + np.arange(1, h + 1)[None, :]).ravel().astype(int),
        "model": "bayes",
        "y_hat": np.median(y, axis=0).reshape(C * h),
    })
    for lv in levels:
        a = (1 - lv / 100) / 2
        out[f"lo{lv}"] = np.quantile(y, a, axis=0).reshape(C * h)
        out[f"hi{lv}"] = np.quantile(y, 1 - a, axis=0).reshape(C * h)
    return out[FORECAST_COLS]


def forecast_bayes(train: pd.DataFrame, h: int, groups: pd.Series,
                   missing: pd.DataFrame | None = None, window: int | None = 30,
                   num_warmup=500, num_samples=500, num_chains=4, rhat_max=1.01,
                   seed=SEED) -> pd.DataFrame:
    fit = fit_bayes(train, groups, missing, window=window, num_warmup=num_warmup,
                    num_samples=num_samples, num_chains=num_chains, seed=seed,
                    rhat_max=rhat_max)
    return _frame(fit, h, seed)
