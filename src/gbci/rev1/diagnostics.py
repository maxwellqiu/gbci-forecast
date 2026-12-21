"""Rank-normalised convergence diagnostics (Vehtari et al. 2021, via ArviZ), plan §2.

The frozen model reports NumPyro's split R-hat and ESS (``BayesFit.diagnostics``). The
revision criterion is stricter: rank-normalised split R-hat <= 1.01, bulk-ESS >= 400 and
tail-ESS >= 400 for every reported parameter, and no divergent transitions.
"""
import numpy as np
import pandas as pd

RHAT_MAX = 1.01
ESS_MIN = 400.0
DIAG_COLS = ["param", "rhat", "ess_bulk", "ess_tail", "n_divergent"]
_GLOBAL = ("m_global", "tau_region", "tau_beta", "phi",
           "loc_obs", "scale_obs", "loc_level", "scale_level", "loc_slope", "scale_slope")
_COUNTRY = ("beta", "sigma_obs", "sigma_level", "sigma_slope")


def _mu_last(fit) -> np.ndarray:
    """(S, C) latent level at each country's own last year."""
    t = np.asarray(fit.last_year, dtype=int) - int(fit.years[0])
    return fit.mu[:, np.arange(len(fit.ids)), t]


def rank_diagnostics(fit, num_chains: int) -> pd.DataFrame:
    """One row per reported parameter (same names as ``fit.diagnostics``)."""
    import arviz as az

    region_names = sorted(set(fit.regions))
    sites = {k: (fit.params[k], None) for k in _GLOBAL}
    sites["m"] = (fit.params["m"], region_names)
    for k in _COUNTRY:
        sites[k] = (fit.params[k], fit.ids)
    sites["mu_last"] = (_mu_last(fit), fit.ids)
    n_div = int(fit.diagnostics.n_divergent.max())
    rows = []
    for k, (x, labels) in sites.items():
        x = np.asarray(x, dtype=float)
        g = x.reshape((num_chains, x.shape[0] // num_chains) + x.shape[1:])
        idata = az.convert_to_dataset({k: g})
        rh = np.atleast_1d(az.rhat(idata)[k].values)
        eb = np.atleast_1d(az.ess(idata, method="bulk")[k].values)
        et = np.atleast_1d(az.ess(idata, method="tail")[k].values)
        names = [k] if labels is None else [f"{k}[{lab}]" for lab in labels]
        rows += [(n, float(r), float(b), float(t), n_div) for n, r, b, t in zip(names, rh, eb, et)]
    return pd.DataFrame(rows, columns=DIAG_COLS)


def _bad(d: pd.DataFrame) -> pd.Series:
    return ~((d.rhat <= RHAT_MAX) & (d.ess_bulk >= ESS_MIN) & (d.ess_tail >= ESS_MIN))


def converged(d: pd.DataFrame) -> bool:
    """The plan's per-fit criterion. NaN R-hat or ESS counts as a failure."""
    return bool(not _bad(d).any() and int(d.n_divergent.max()) == 0)


def flagged_sigmas(d: pd.DataFrame) -> tuple[str, ...]:
    """Noise-scale keys ("level", "slope") with any failing per-country parameter."""
    bad = d[_bad(d)].param
    return tuple(k for k in ("level", "slope") if bad.str.startswith(f"sigma_{k}[").any())


def country_flags(d: pd.DataFrame, ids) -> pd.DataFrame:
    """Per country: worst rank R-hat, smallest bulk/tail ESS over its country-indexed
    parameters, and ``converged_rank`` (all of them meet the criterion; divergences and
    global parameters are not counted, as in ``project.country_convergence``)."""
    parts = d.param.str.extract(r"^([^\[]+)\[(.+)\]$")
    keep = parts[0].isin([*_COUNTRY, "mu_last"]) & parts[1].isin(list(ids))
    x = d.assign(unique_id=parts[1], bad=_bad(d))[keep]
    g = x.groupby("unique_id")
    out = pd.DataFrame({"max_rhat_rank": g.rhat.max(), "min_ess_bulk": g.ess_bulk.min(),
                        "min_ess_tail": g.ess_tail.min(), "converged_rank": ~g.bad.any()})
    out = out.reindex(list(ids))
    out.index.name = "unique_id"
    return out.reset_index()
