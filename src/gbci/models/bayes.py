"""Hierarchical Bayesian damped local linear trend model (NumPyro), registered as ``bayes``.

All countries are fitted jointly on the log rate y (design spec §5.1–5.2). For country c
and year t, with state x = (mu, delta):

    y[c,t]      ~ Normal(mu[c,t], sigma_obs[c])                 (skipped where unobserved)
    mu[c,t]      = mu[c,t-1] + delta[c,t-1] + Normal(0, sigma_level[c])
    delta[c,t]   = beta[c] + phi * (delta[c,t-1] - beta[c]) + Normal(0, sigma_slope[c])
    beta[c]      ~ Normal(m[region(c)], tau_beta),  m[r] ~ Normal(m_global, tau_region)
    log sigma_k[c] ~ Normal(loc_k, scale_k)  for k in {obs, level, slope}

The trend is damped towards the country's own long-run slope beta[c] (not towards 0),
and beta is partially pooled within region, regions towards the global mean.

Inference
  * The latent states are marginalised out with a Kalman filter, vectorised over countries
    and scanned over time (``jax.lax.scan``). The filter is exact for this linear-Gaussian
    model given the static parameters. Its log marginal likelihood enters through
    ``numpyro.factor``, so NUTS samples only the static parameters (m_global, tau_region,
    m, tau_beta, beta, phi, loc_k, scale_k, per-country log sigma_k). The country and
    region effects and the log-scales are non-centred (``_CENTRED_SIGMA`` would switch a
    log-scale to centred; it is empty in the frozen model). Sampler settings
    (``target_accept_prob``, ``max_tree_depth``, ``dense_mass``) come from ``config.BAYES``.
  * In-sample latent paths (mu, delta) are drawn per posterior draw with a simulation
    smoother (forward filtering, backward sampling), seeded by ``seed``. All posterior
    draws are kept (no thinning).
  * float64 is enabled (``jax_enable_x64``) for the filter's numerical stability; CPU only.

Data handling
  * Each country uses its own last ``window`` years, counted back from its own last year
    in ``train`` (``window=None``: all years). Internally, each country's series sits on a
    relative time axis aligned to its own last year and left-padded with missing values.
    y is masked where it is absent, non-finite or listed in ``missing`` (imputed years are
    unobserved, not data). Masked years skip the update step.
  * The initial-state prior sits at each country's first observed index. Before that
    index the state does not propagate; those years are NaN in ``BayesFit.mu``/``delta``.
  * ``BayesFit.years`` is the calendar grid spanning the union of the windowed years.
    For a country whose series ends before the grid's end, the grid years after its last
    year hold forward simulations from its smoothed last state (seeded at fit time).
  * A country's "last year" is its largest ``ds`` in ``train`` (as for every other
    forecaster); forecasts are for the h years after it.

Priors (weakly informative on the log-rate scale: levels 2–3.5, annual changes
-0.03..+0.01, noise sd 0.02–0.1). Frozen at the git tag ``bayes-frozen`` after development
on the dev origins 2004 and 2006 only (spec §5.3; docs/bayes-dev-log.md): the one change from
the initial values is scale_slope's HalfNormal sd, 0.5 -> 0.25.
  * m_global ~ Normal(-0.01, 0.02);  tau_region ~ HalfNormal(0.01);  tau_beta ~ HalfNormal(0.01)
  * phi ~ Beta(8, 2)
  * loc_obs ~ Normal(log 0.04, 0.7),  loc_level ~ Normal(log 0.01, 0.7),
    loc_slope ~ Normal(log 0.002, 0.7);  scale_obs, scale_level ~ HalfNormal(0.5),
    scale_slope ~ HalfNormal(0.25)
  * initial state at the first observed index: mu ~ Normal(first observed y, 0.1),
    delta ~ Normal(OLS slope of the first 5 observed points (0 if < 2 points), 0.03),
    independent.

Forecasting (``predict_draws``/``level_draws``): for target years inside the grid the
smoothed (or fit-time simulated) latent states are used. Beyond the grid, each posterior
draw is simulated forward from its last grid state with numpy. The simulation is seeded,
and the path for step k does not depend on how far the simulation runs, so different
horizons share the same path. Predictive y adds Normal(0, sigma_obs) noise.
"""
import os
import warnings
from dataclasses import dataclass

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402

jax.config.update("jax_platform_name", "cpu")
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import numpyro  # noqa: E402
import numpyro.distributions as dist  # noqa: E402
import pandas as pd  # noqa: E402
from numpyro.diagnostics import summary  # noqa: E402
from numpyro.infer import MCMC, NUTS  # noqa: E402

from gbci.backtest import FORECAST_COLS  # noqa: E402
from gbci.config import LEVELS, SEED  # noqa: E402

UNCLASSIFIED = "Unclassified"
_SIGMA_LOC = {"obs": np.log(0.04), "level": np.log(0.01), "slope": np.log(0.002)}
_SIGMA_LOC_SD = 0.7
_SIGMA_SCALE = {"obs": 0.5, "level": 0.5, "slope": 0.25}  # HalfNormal sd of each scale_k
_CENTRED_SIGMA = ()  # keys k whose per-country log sigma_k are sampled centred
_M_GLOBAL = (-0.01, 0.02)  # Normal(mean, sd)
_TAU_REGION_SD = 0.01
_TAU_BETA_SD = 0.01
_PHI_AB = (8.0, 2.0)  # Beta(a, b)
_MU0_SD = 0.1
_DELTA0_SD = 0.03
_P0 = np.diag([_MU0_SD ** 2, _DELTA0_SD ** 2])
_INIT_POINTS = 5
_SMOOTH_BATCH = 250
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


# --------------------------------------------------------------------------- data

def _prepare(train, groups, missing, window):
    """Relative-time arrays: slot L-1 is each country's last year, left-padded."""
    df = train[["unique_id", "ds", "y"]].copy()
    df["unique_id"] = df["unique_id"].astype(str)
    df["ds"] = df["ds"].astype(int)
    last = df.groupby("unique_id")["ds"].max()
    if window is not None:
        df = df[df["ds"] > df["unique_id"].map(last) - int(window)]
    first = df.groupby("unique_id")["ds"].min()
    ids = sorted(last.index)
    last_year = np.array([int(last[u]) for u in ids])
    L = int(max(last[u] - first[u] for u in ids)) + 1
    offset = last_year - (L - 1)  # calendar year of slot 0, per country
    years = np.arange(int(first.min()), int(last.max()) + 1)
    C = len(ids)
    idx = {u: i for i, u in enumerate(ids)}
    y = np.full((C, L), np.nan)
    ci = df["unique_id"].map(idx).to_numpy()
    y[ci, df["ds"].to_numpy() - offset[ci]] = df["y"].to_numpy(float)
    mask = np.isfinite(y)
    if missing is not None and len(missing):
        for u, d in zip(missing["unique_id"].astype(str), missing["ds"].astype(int)):
            if u in idx and 0 <= d - offset[idx[u]] < L:
                mask[idx[u], d - offset[idx[u]]] = False
    if not mask.any(axis=1).all():
        empty = [u for u, m in zip(ids, mask.any(axis=1)) if not m]
        raise ValueError(f"no observed years in the window for {empty}")
    start = mask.argmax(axis=1)
    m0 = np.zeros((C, 2))
    for c in range(C):
        t_obs = np.flatnonzero(mask[c])[:_INIT_POINTS]
        m0[c, 0] = y[c, t_obs[0]]
        if len(t_obs) >= 2:
            m0[c, 1] = np.polyfit(t_obs.astype(float), y[c, t_obs], 1)[0]
    reg = groups.copy()
    reg.index = reg.index.astype(str)
    region_of = [str(reg[u]) if u in reg.index and pd.notna(reg[u]) else UNCLASSIFIED for u in ids]
    regions = sorted(set(region_of))
    region_idx = np.array([regions.index(r) for r in region_of])
    data = dict(y=np.where(mask, y, 0.0), mask=mask, start=start, m0=m0,
                region_idx=region_idx, n_regions=len(regions))
    return ids, years, region_of, last_year, offset, data


# --------------------------------------------------------------------------- filter

def _system(beta, phi, s_level, s_slope):
    C = beta.shape[0]
    F = jnp.zeros((C, 2, 2)).at[:, 0, 0].set(1.0).at[:, 0, 1].set(1.0).at[:, 1, 1].set(phi)
    cvec = jnp.stack([jnp.zeros(C), beta * (1 - phi)], axis=-1)
    Q = jnp.zeros((C, 2, 2)).at[:, 0, 0].set(s_level ** 2).at[:, 1, 1].set(s_slope ** 2)
    return F, cvec, Q


def _filter(y, mask, start, m0, P0, beta, phi, s_obs, s_level, s_slope, keep=False):
    """Kalman filter over relative time. Inputs (C, L) / (C,); P0 (2, 2) or (C, 2, 2).

    Returns per-country log marginal likelihood (C,) and, if ``keep``, time-major
    predicted/filtered moments (m_p, P_p, m_f, P_f)."""
    C, L = y.shape
    F, cvec, Q = _system(beta, phi, s_level, s_slope)
    P0 = jnp.broadcast_to(P0, (C, 2, 2))
    var_obs = s_obs ** 2

    def step(carry, inp):
        m_f, P_f, ll = carry
        j, yj, mj = inp
        m_p = jnp.einsum("cij,cj->ci", F, m_f) + cvec
        P_p = F @ P_f @ jnp.swapaxes(F, 1, 2) + Q
        reset = j <= start  # initial-state prior at the first observed slot; no propagation before
        m_p = jnp.where(reset[:, None], m0, m_p)
        P_p = jnp.where(reset[:, None, None], P0, P_p)
        S = P_p[:, 0, 0] + var_obs
        v = yj - m_p[:, 0]
        K = P_p[:, :, 0] / S[:, None]
        m_u = m_p + K * v[:, None]
        P_u = P_p - K[:, :, None] * K[:, None, :] * S[:, None, None]
        P_u = 0.5 * (P_u + jnp.swapaxes(P_u, 1, 2))
        ll = ll + jnp.where(mj, -0.5 * (jnp.log(2 * jnp.pi * S) + v ** 2 / S), 0.0)
        m_f = jnp.where(mj[:, None], m_u, m_p)
        P_f = jnp.where(mj[:, None, None], P_u, P_p)
        return (m_f, P_f, ll), ((m_p, P_p, m_f, P_f) if keep else None)

    init = (jnp.asarray(m0, dtype=float), P0, jnp.zeros(C))
    (_, _, ll), moments = jax.lax.scan(step, init, (jnp.arange(L), y.T, mask.T))
    return ll, moments


def kalman_loglik(y, mask, start, m0, P0, beta, phi, sigma_obs, sigma_level, sigma_slope):
    """Per-country Kalman log marginal likelihood (numpy in, numpy out)."""
    a = [jnp.asarray(v) for v in (y, mask, start, m0, P0, beta, phi, sigma_obs, sigma_level,
                                  sigma_slope)]
    return np.asarray(_filter(*a)[0])


def _mvn2(P, z):
    """Draw from N(0, P) for (..., 2, 2) P via a clamped 2x2 Cholesky factor."""
    a = jnp.sqrt(jnp.clip(P[..., 0, 0], 0.0))
    l10 = jnp.where(a > 0, P[..., 1, 0] / jnp.where(a > 0, a, 1.0), 0.0)
    b = jnp.sqrt(jnp.clip(P[..., 1, 1] - l10 ** 2, 0.0))
    return jnp.stack([a * z[..., 0], l10 * z[..., 0] + b * z[..., 1]], axis=-1)


def _inv2(P):
    det = P[..., 0, 0] * P[..., 1, 1] - P[..., 0, 1] * P[..., 1, 0]
    inv = jnp.stack([jnp.stack([P[..., 1, 1], -P[..., 0, 1]], -1),
                     jnp.stack([-P[..., 1, 0], P[..., 0, 0]], -1)], -2)
    return inv / det[..., None, None]


def _ffbs_one(key, y, mask, start, m0, beta, phi, s_obs, s_level, s_slope):
    """One joint draw of the in-sample states given static parameters: (C, L, 2)."""
    _, (m_p, P_p, m_f, P_f) = _filter(y, mask, start, m0, jnp.asarray(_P0), beta, phi,
                                      s_obs, s_level, s_slope, keep=True)
    L, C = m_f.shape[:2]
    F = _system(beta, phi, s_level, s_slope)[0]
    z = jax.random.normal(key, (L, C, 2))
    x_last = m_f[-1] + _mvn2(P_f[-1], z[-1])

    def back(x_next, inp):
        mfj, Pfj, mpn, Ppn, zj = inp
        FP = F @ Pfj  # F P_f
        J = jnp.swapaxes(FP, 1, 2) @ _inv2(Ppn)  # P_f F' P_pred^{-1}
        mean = mfj + jnp.einsum("cij,cj->ci", J, x_next - mpn)
        cov = Pfj - J @ FP
        cov = 0.5 * (cov + jnp.swapaxes(cov, 1, 2))
        x = mean + _mvn2(cov, zj)
        return x, x

    _, xs = jax.lax.scan(back, x_last, (m_f[:-1], P_f[:-1], m_p[1:], P_p[1:], z[:-1]),
                         reverse=True)
    xs = jnp.concatenate([xs, x_last[None]], axis=0)
    valid = jnp.arange(L)[:, None] >= start[None, :]
    xs = jnp.where(valid[..., None], xs, jnp.nan)
    return jnp.swapaxes(xs, 0, 1)


_ffbs = jax.jit(jax.vmap(_ffbs_one, in_axes=(0, None, None, None, None, 0, 0, 0, 0, 0)))


# --------------------------------------------------------------------------- model

def _model(y, mask, start, m0, region_idx, n_regions):
    C = y.shape[0]
    m_global = numpyro.sample("m_global", dist.Normal(*_M_GLOBAL))
    tau_region = numpyro.sample("tau_region", dist.HalfNormal(_TAU_REGION_SD))
    z_m = numpyro.sample("z_m", dist.Normal(0, 1).expand([n_regions]).to_event(1))
    m = numpyro.deterministic("m", m_global + tau_region * z_m)
    tau_beta = numpyro.sample("tau_beta", dist.HalfNormal(_TAU_BETA_SD))
    z_beta = numpyro.sample("z_beta", dist.Normal(0, 1).expand([C]).to_event(1))
    beta = numpyro.deterministic("beta", m[region_idx] + tau_beta * z_beta)
    phi = numpyro.sample("phi", dist.Beta(*_PHI_AB))
    sig = {}
    for k, loc in _SIGMA_LOC.items():
        lk = numpyro.sample(f"loc_{k}", dist.Normal(loc, _SIGMA_LOC_SD))
        sk = numpyro.sample(f"scale_{k}", dist.HalfNormal(_SIGMA_SCALE[k]))
        if k in _CENTRED_SIGMA:
            log_s = numpyro.sample(f"log_sigma_{k}", dist.Normal(lk, sk).expand([C]).to_event(1))
        else:
            zk = numpyro.sample(f"z_{k}", dist.Normal(0, 1).expand([C]).to_event(1))
            log_s = lk + sk * zk
        sig[k] = numpyro.deterministic(f"sigma_{k}", jnp.exp(log_s))
    ll, _ = _filter(y, mask, start, m0, jnp.asarray(_P0), beta, phi,
                    sig["obs"], sig["level"], sig["slope"])
    numpyro.factor("kalman", ll.sum())


# --------------------------------------------------------------------------- fit

def _step(mu, d, beta, phi, sl, ss, z):
    return mu + d + sl * z[0], beta + phi * (d - beta) + ss * z[1]


def _smooth(params, data, seed):
    """Simulation-smoother draws on the relative grid: (S, C, L, 2)."""
    S = params["phi"].shape[0]
    keys = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(seed), 1), S)
    static = [jnp.asarray(data[k]) for k in ("y", "mask", "start", "m0")]
    out = []
    for i in range(0, S, _SMOOTH_BATCH):
        sl = slice(i, i + _SMOOTH_BATCH)
        out.append(np.asarray(_ffbs(keys[sl], *static, *(jnp.asarray(params[k][sl]) for k in
                                    ("beta", "phi", "sigma_obs", "sigma_level", "sigma_slope")))))
    return np.concatenate(out, axis=0)


def _to_calendar(states, params, years, offset, last_year, seed):
    """Map relative-grid states to the calendar grid; simulate grid years after each
    country's last year from its smoothed last state."""
    S, C, L, _ = states.shape
    T = len(years)
    mu = np.full((S, C, T), np.nan)
    delta = np.full((S, C, T), np.nan)
    for c in range(C):
        yrs = offset[c] + np.arange(L)
        sel = yrs >= years[0]
        t = yrs[sel] - years[0]
        mu[:, c, t] = states[:, c, sel, 0]
        delta[:, c, t] = states[:, c, sel, 1]
    gap = int(years[-1]) - last_year  # grid years after each country's last year
    if gap.max() > 0:
        rng = np.random.default_rng([seed, 2])
        m, d = states[:, :, -1, 0].copy(), states[:, :, -1, 1].copy()
        beta, phi = params["beta"], params["phi"][:, None]
        for k in range(1, int(gap.max()) + 1):
            m, d = _step(m, d, beta, phi, params["sigma_level"], params["sigma_slope"],
                         rng.standard_normal((2, S, C)))
            for c in np.flatnonzero(gap >= k):
                t = last_year[c] + k - years[0]
                mu[:, c, t], delta[:, c, t] = m[:, c], d[:, c]
    return mu, delta


def _diagnostics(grouped, mu_last, n_div, num_chains, ids, regions):
    sites = {"m_global": None, "tau_region": None, "tau_beta": None, "phi": None}
    for k in _SIGMA_LOC:
        sites[f"loc_{k}"] = None
        sites[f"scale_{k}"] = None
    sites["m"] = regions
    for k in _COUNTRY_PARAMS:
        sites[k] = ids
    draws = {k: np.asarray(grouped[k]) for k in sites}
    draws["mu_last"] = mu_last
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


def convergence_issues(diag: pd.DataFrame, rhat_max: float, num_chains: int
                       ) -> tuple[pd.DataFrame, int]:
    """(flagged parameter rows, divergent transitions). A parameter is flagged when its R-hat
    exceeds ``rhat_max`` or, with more than one chain (where R-hat is defined), is NaN."""
    flag = diag.rhat > rhat_max
    if num_chains > 1:
        flag |= diag.rhat.isna()
    n_div = int(diag.n_divergent.max()) if len(diag) else 0
    return diag[flag], n_div


def convergence_message(diag: pd.DataFrame, rhat_max: float, num_chains: int,
                        label: str | None = None) -> str | None:
    """Warning text for flagged R-hat or divergences (None when the fit looks converged);
    ``label`` names the fit (dataset, origin or analysis)."""
    bad, n_div = convergence_issues(diag, rhat_max, num_chains)
    if not len(bad) and not n_div:
        return None
    if bad.rhat.notna().any():
        worst = f"{bad.rhat.max():.3f} at {bad.loc[bad.rhat.idxmax(), 'param']}"
    else:
        worst = "NaN" if len(bad) else "n/a"
    crit = f"R-hat > {rhat_max}" + (" or NaN" if num_chains > 1 else "")
    return (f"bayes{' ' + label if label else ''}: max R-hat {worst} ({len(bad)} parameters "
            f"flagged: {crit}), {n_div} divergent transitions")


def fit_bayes(train: pd.DataFrame, groups: pd.Series, missing: pd.DataFrame | None = None,
              window: int | None = 30, num_warmup=500, num_samples=500, num_chains=4,
              seed=SEED, rhat_max=1.01, label: str | None = None,
              target_accept_prob: float = 0.8, max_tree_depth: int = 10,
              dense_mass: bool = False) -> BayesFit:
    """Joint NUTS fit. ``label`` (e.g. "who origin 2008") only names the fit in the
    convergence warning. ``target_accept_prob``, ``max_tree_depth`` and ``dense_mass`` are
    passed to NumPyro's NUTS (defaults: NumPyro's)."""
    ids, years, region_of, last_year, offset, data = _prepare(train, groups, missing, window)
    kernel = NUTS(_model, target_accept_prob=target_accept_prob, max_tree_depth=max_tree_depth,
                  dense_mass=dense_mass)
    mcmc = MCMC(kernel, num_warmup=num_warmup, num_samples=num_samples,
                num_chains=num_chains, chain_method="sequential", progress_bar=False)
    mcmc.run(jax.random.PRNGKey(seed), **{k: (jnp.asarray(v) if isinstance(v, np.ndarray) else v)
                                          for k, v in data.items()}, extra_fields=("diverging",))
    grouped = mcmc.get_samples(group_by_chain=True)
    n_div = int(np.asarray(mcmc.get_extra_fields()["diverging"]).sum())
    flat = {k: np.asarray(v, dtype=float).reshape((-1,) + v.shape[2:]) for k, v in grouped.items()}
    keep = ("m_global", "tau_region", "tau_beta", "phi", "m", *_COUNTRY_PARAMS,
            *(f"{p}_{k}" for k in _SIGMA_LOC for p in ("loc", "scale")))
    params = {k: flat[k] for k in keep}
    states = _smooth(params, data, seed)
    mu, delta = _to_calendar(states, params, years, offset, last_year, seed)
    mu_last = states[:, :, -1, 0].reshape(num_chains, num_samples, len(ids))
    regions = sorted(set(region_of))
    diag = _diagnostics(grouped, mu_last, n_div, num_chains, ids, regions)
    msg = convergence_message(diag, rhat_max, num_chains, label)
    if msg:
        warnings.warn(msg, stacklevel=2)
    params["region_idx"] = data["region_idx"]
    return BayesFit(ids=ids, years=years, mu=mu, delta=delta, params=params, diagnostics=diag,
                    last_year=last_year, regions=region_of)


# --------------------------------------------------------------------------- predict

def _simulate(fit: BayesFit, steps: int, seed: int) -> np.ndarray:
    """Latent level for the ``steps`` years after the grid's end: (steps, S, C)."""
    rng = np.random.default_rng([seed, 0])
    mu, d = fit.mu[:, :, -1].copy(), fit.delta[:, :, -1].copy()
    beta, phi = fit.params["beta"], fit.params["phi"][:, None]
    sl, ss = fit.params["sigma_level"], fit.params["sigma_slope"]
    out = np.empty((steps,) + mu.shape)
    for k in range(steps):
        mu, d = _step(mu, d, beta, phi, sl, ss, rng.standard_normal((2,) + mu.shape))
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
    return frame_from_draws(fit, y, levels)


def frame_from_draws(fit: BayesFit, y: np.ndarray, levels=LEVELS) -> pd.DataFrame:
    """FORECAST_COLS frame (median, predictive quantiles) from y draws (S, C, h)."""
    h = y.shape[-1]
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
                   seed=SEED, label: str | None = None, **nuts) -> pd.DataFrame:
    """``nuts``: sampler settings for ``fit_bayes`` (target_accept_prob, max_tree_depth,
    dense_mass)."""
    fit = fit_bayes(train, groups, missing, window=window, num_warmup=num_warmup,
                    num_samples=num_samples, num_chains=num_chains, seed=seed,
                    rhat_max=rhat_max, label=label, **nuts)
    return _frame(fit, h, seed)
