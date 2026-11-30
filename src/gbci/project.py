"""Projection to the end year, the main GBCI assessment and its sensitivity analyses."""
import math
import warnings

import numpy as np
import pandas as pd

from gbci.config import (
    ANNUAL_REDUCTION, BASELINE_YEAR, CHECKPOINTS, PROFILES, SEED, DatasetProfile,
    bayes_settings,
)
from gbci.crossval import CLASS_THRESHOLD, assessment_agreement
from gbci.evaluate import read_selection
from gbci.models.registry import get_forecaster
from gbci.target import prob_below, prob_below_draws


def project(long_df: pd.DataFrame, forecaster, end_year: int = 2040) -> pd.DataFrame:
    """One forecaster call; each country is forecast from its own last observed year."""
    last = long_df.groupby("unique_id").ds.max()
    h = int(end_year - last.min())
    if h < 1:
        raise ValueError("end_year must exceed the earliest last observed year")
    fc = forecaster(long_df, h)
    return fc[fc.ds <= end_year].reset_index(drop=True)


def baseline_2020(long_df: pd.DataFrame, forecaster) -> pd.Series:
    """Model prediction for 2020 from pre-2020 data (log scale), one forecaster call."""
    train = long_df[long_df.ds <= BASELINE_YEAR - 1]
    all_ids = set(long_df.unique_id)
    kept = set(train.unique_id)
    if all_ids - kept:
        warnings.warn(f"dropping countries with no pre-2020 data: {sorted(all_ids - kept)}")
    if train.empty:
        return pd.Series(dtype=float, name="baseline_log")
    h = int(BASELINE_YEAR - train.groupby("unique_id").ds.max().min())
    fc = forecaster(train, h)
    row = fc[fc.ds == BASELINE_YEAR].set_index("unique_id").y_hat
    row.name = "baseline_log"
    return row


COLS = ["unique_id", "model", "year", "baseline_rate", "target_rate", "y_hat_rate",
        "lo95_rate", "hi95_rate", "p_on_track"]
# bayes assessments also flag each country's convergence in the fit that produced the row
BAYES_COLS = [*COLS, "max_rhat", "bayes_converged"]


def country_convergence(diag: pd.DataFrame, ids, rhat_max: float, num_chains: int
                        ) -> pd.DataFrame:
    """Per country: ``max_rhat`` over its country-indexed parameters (``name[unique_id]``,
    e.g. ``beta``, ``sigma_slope``, ``mu_last``) and ``bayes_converged``: none of them has
    R-hat > ``rhat_max`` (or NaN, with more than one chain, as in
    ``models.bayes.convergence_issues``). Global and region parameters are not counted.

    With fewer than two chains (``GBCI_BAYES_FAST=1``) R-hat is undefined, so
    ``bayes_converged`` is NaN (unknown), never True."""
    from gbci.models.bayes import _COUNTRY_PARAMS  # the country-indexed sites (read only)

    ids = list(ids)
    parts = diag.param.str.extract(r"^([^\[]+)\[(.+)\]$")
    keep = parts[0].isin([*_COUNTRY_PARAMS, "mu_last"]) & parts[1].isin(ids)
    d = diag.assign(unique_id=parts[1])[keep]
    bad = d.rhat > rhat_max
    if num_chains > 1:
        bad |= d.rhat.isna()
    g = d.assign(bad=bad).groupby("unique_id")
    flag = ~g.bad.any()
    if num_chains < 2:
        flag = pd.Series(np.nan, index=flag.index, dtype=object)
        warnings.warn(f"bayes fit with {num_chains} chain(s): R-hat is undefined, the "
                      "per-country convergence flag is set to NaN (GBCI_BAYES_FAST=1 is for "
                      "tests only)")
    out = pd.DataFrame({"max_rhat": g.rhat.max(), "bayes_converged": flag}).reindex(ids)
    out.index.name = "unique_id"
    return out.reset_index()


def assess(long_df: pd.DataFrame, model_name: str, end_year: int = 2040,
           checkpoints=CHECKPOINTS, forecaster=None,
           profile: DatasetProfile = PROFILES["who"]) -> pd.DataFrame:
    fcst = forecaster if forecaster is not None else get_forecaster(model_name, profile)
    if end_year < max(checkpoints):
        raise ValueError("end_year must be >= the last checkpoint")
    base = baseline_2020(long_df, fcst)
    proj = project(long_df, fcst, end_year)
    proj = proj[proj.unique_id.isin(base.index)]
    step = math.log(1 - ANNUAL_REDUCTION)
    rows = []
    for r in proj[proj.ds.isin(list(checkpoints))].itertuples():
        b = float(base[r.unique_id])
        thr = b + (r.ds - BASELINE_YEAR) * step
        rows.append(dict(
            unique_id=r.unique_id, model=model_name, year=int(r.ds),
            baseline_rate=math.exp(b), target_rate=math.exp(thr),
            y_hat_rate=math.exp(r.y_hat), lo95_rate=np.exp(r.lo95), hi95_rate=np.exp(r.hi95),
            p_on_track=prob_below(r.y_hat, r.lo95, r.hi95, thr)))
    out = pd.DataFrame(rows, columns=COLS).sort_values(["unique_id", "year"]).reset_index(drop=True)
    have = set(zip(out.unique_id, out.year))
    missing = sorted((u, y) for u in base.index for y in checkpoints if (u, y) not in have)
    if missing:
        warnings.warn(f"no forecast row for (country, year): {missing}")
    return out


# derived per-country quantities whose split R-hat / ESS ``derived_convergence`` reports:
# the 2020 baseline level, the predicted log rate at each checkpoint, and the log ratio of
# that prediction to the baseline (the quantity p_on_track thresholds)
DERIVED_QUANTITIES = ("mu_2020", *(f"y_{y}" for y in CHECKPOINTS),
                      *(f"log_ratio_{y}" for y in CHECKPOINTS))


def derived_convergence(draws: dict[str, np.ndarray], ids, num_chains: int) -> pd.DataFrame:
    """Split R-hat and effective sample size (NumPyro's ``split_gelman_rubin`` and
    ``effective_sample_size``) of derived per-country quantities.

    ``draws[name]`` is (S, C) with the S draws in chain-major order, as ``fit_bayes`` stores
    them (it flattens NumPyro's (chain, sample) arrays): chain 0's samples, then chain 1's,
    and so on. They are reshaped to (num_chains, S / num_chains, C)."""
    from numpyro.diagnostics import effective_sample_size, split_gelman_rubin

    rows = []
    for name, x in draws.items():
        x = np.asarray(x, dtype=float)
        S, C = x.shape
        if S % num_chains:
            raise ValueError(f"{S} draws do not split into {num_chains} chains")
        g = x.reshape(num_chains, S // num_chains, C)
        rh, ess = np.atleast_1d(split_gelman_rubin(g)), np.atleast_1d(effective_sample_size(g))
        rows += [(uid, name, float(rh[c]), float(ess[c])) for c, uid in enumerate(ids)]
    return pd.DataFrame(rows, columns=["unique_id", "quantity", "rhat", "ess"])


def assess_bayes(long_df: pd.DataFrame, groups: pd.Series, missing: pd.DataFrame | None = None,
                 end_year: int = 2040, checkpoints=CHECKPOINTS,
                 profile: DatasetProfile = PROFILES["who"],
                 bayes_kwargs: dict | None = None, diagnostics: list | None = None,
                 analysis: str | None = None, derived: list | None = None) -> pd.DataFrame:
    """Draw-based assessment from one Bayesian fit: per posterior draw the 2020 latent level
    sets the threshold, and p_on_track is the share of draws of y at the checkpoint below it.

    ``bayes_kwargs`` defaults to ``config.bayes_settings()``. Given a ``diagnostics`` list, the
    fit's diagnostics are appended to it with an ``analysis`` column (``analysis`` or
    "bayes"); the dataset and ``analysis`` also name the fit in convergence warnings. Given a
    ``derived`` list, the split R-hat / ESS of the derived quantities (DERIVED_QUANTITIES,
    over all draws) are appended to it, labelled the same way."""
    from gbci.models.bayes import fit_bayes, level_draws, predict_draws
    if end_year < max(checkpoints):
        raise ValueError("end_year must be >= the last checkpoint")
    kw = dict(bayes_settings() if bayes_kwargs is None else bayes_kwargs)
    seed = kw.get("seed", 42)
    name = analysis or "bayes"
    fit = fit_bayes(long_df, groups, missing, label=f"{profile.name} {name}", **kw)
    if diagnostics is not None:
        diagnostics.append(fit.diagnostics.assign(analysis=name))
    last = long_df.groupby("unique_id").ds.max().reindex(fit.ids).to_numpy()
    h = int(end_year - last.min())
    if h < 1:
        raise ValueError("end_year must exceed the earliest last observed year")
    y_draws, _ = predict_draws(fit, h, seed)
    base = level_draws(fit, BASELINE_YEAR, seed)
    step = math.log(1 - ANNUAL_REDUCTION)
    rows = []
    dq = {"mu_2020": base}
    for year in checkpoints:
        dq[f"y_{year}"] = np.full(base.shape, np.nan)
    for c, uid in enumerate(fit.ids):
        for year in checkpoints:
            k = int(year - last[c]) - 1
            if k < 0 or k >= h:
                warnings.warn(f"no forecast row for (country, year): {[(uid, year)]}")
                continue
            y = y_draws[:, c, k]
            dq[f"y_{year}"][:, c] = y
            thr = base[:, c] + (year - BASELINE_YEAR) * step
            rows.append(dict(
                unique_id=uid, model="bayes", year=int(year),
                baseline_rate=math.exp(np.median(base[:, c])),
                target_rate=math.exp(np.median(thr)),
                y_hat_rate=math.exp(np.median(y)),
                lo95_rate=math.exp(np.quantile(y, 0.025)),
                hi95_rate=math.exp(np.quantile(y, 0.975)),
                p_on_track=prob_below_draws(y, thr)))
    if derived is not None:
        for year in checkpoints:
            dq[f"log_ratio_{year}"] = dq[f"y_{year}"] - base
        derived.append(derived_convergence(dq, fit.ids, kw.get("num_chains", 4)).assign(
            analysis=name))
    out = pd.DataFrame(rows, columns=COLS)
    conv = country_convergence(fit.diagnostics, fit.ids, kw.get("rhat_max", 1.01),
                               kw.get("num_chains", 4))
    out = out.merge(conv, on="unique_id", how="left")[BAYES_COLS]
    return out.sort_values(["unique_id", "year"]).reset_index(drop=True)


SEED_COUNT_COLS = ["seed", "year", "n_countries", "on_track", "n_converged",
                   "on_track_converged", "n_converged_all_seeds", "on_track_converged_all_seeds"]


def bayes_seed_sensitivity(long_df: pd.DataFrame, groups: pd.Series,
                           missing: pd.DataFrame | None, main: pd.DataFrame,
                           profile: DatasetProfile = PROFILES["who"],
                           bayes_kwargs: dict | None = None, seeds=(1, 2),
                           diagnostics: list | None = None,
                           ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sensitivity analysis (Monte Carlo): the main bayes assessment ``main`` refitted with
    other ``seeds``, every other setting unchanged (the seed only goes into the bayes kwargs).

    Returns per-country rows (unique_id, year, seed, p_on_track, on_track, bayes_converged,
    max_rhat; the main seed's rows are ``main`` itself, not a refit) and on-track counts per
    seed and year: all countries, countries converged in that seed's fit, and countries
    converged in every seed's fit. Fit diagnostics go to ``diagnostics`` as "seed<k>"."""
    kw = dict(bayes_settings() if bayes_kwargs is None else bayes_kwargs)
    base = int(kw.get("seed", SEED))
    parts = [main.assign(seed=base)]
    for s in seeds:
        a = assess_bayes(long_df, groups, missing, profile=profile,
                         bayes_kwargs={**kw, "seed": int(s)}, diagnostics=diagnostics,
                         analysis=f"seed{s}")
        parts.append(a.assign(seed=int(s)))
    per = pd.concat(parts, ignore_index=True)
    per["on_track"] = per.p_on_track >= CLASS_THRESHOLD
    per = per[["unique_id", "year", "seed", "p_on_track", "on_track", "bayes_converged",
               "max_rhat"]].reset_index(drop=True)
    conv = per.bayes_converged.fillna(False).astype(bool)
    all_conv = conv.groupby(per.unique_id).transform("all")
    rows = []
    for (seed, year), g in per.groupby(["seed", "year"], sort=False):
        c, ca = conv[g.index], all_conv[g.index]
        rows.append(dict(seed=int(seed), year=int(year), n_countries=len(g),
                         on_track=int(g.on_track.sum()), n_converged=int(c.sum()),
                         on_track_converged=int((g.on_track & c).sum()),
                         n_converged_all_seeds=int(ca.sum()),
                         on_track_converged_all_seeds=int((g.on_track & ca).sum())))
    return per, pd.DataFrame(rows, columns=SEED_COUNT_COLS)


def assess_model(long_df: pd.DataFrame, model_name: str, profile: DatasetProfile = PROFILES["who"],
                 groups: pd.Series | None = None, missing: pd.DataFrame | None = None,
                 end_year: int = 2040, bayes_kwargs: dict | None = None,
                 diagnostics: list | None = None, analysis: str | None = None) -> pd.DataFrame:
    """``assess_bayes`` for "bayes" (``diagnostics``/``analysis`` as there), else ``assess``."""
    if model_name == "bayes":
        if groups is None:
            raise ValueError("the bayes model needs groups")
        return assess_bayes(long_df, groups, missing, end_year=end_year, profile=profile,
                            bayes_kwargs=bayes_kwargs, diagnostics=diagnostics,
                            analysis=analysis)
    return assess(long_df, model_name, end_year=end_year, profile=profile)


def covid_interp(long_df: pd.DataFrame, imputations: pd.DataFrame | None = None) -> pd.DataFrame:
    """Replace 2020 and 2021 by log-linear interpolation between observed 2019 and 2022.

    Countries without an observed 2019 and 2022 (a year listed in ``imputations`` does not
    count as observed) keep only their data up to 2019; countries ending before 2020 are
    unchanged.
    """
    df = long_df[["unique_id", "ds", "y"]].copy()
    imp = set() if imputations is None else set(zip(imputations.unique_id, imputations.ds))
    parts = []
    for uid, g in df.groupby("unique_id", sort=False):
        y = g.set_index("ds").y
        if all(yr in y.index and (uid, yr) not in imp for yr in (2019, 2022)):
            g = g.copy()
            for k, yr in ((1, 2020), (2, 2021)):
                g.loc[g.ds == yr, "y"] = y[2019] + (y[2022] - y[2019]) * k / 3
        else:
            g = g[g.ds <= BASELINE_YEAR - 1]
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def run_assessments(long_df: pd.DataFrame, selection_path,
                    profile: DatasetProfile = PROFILES["who"],
                    nofill_df: pd.DataFrame | None = None,
                    imputations: pd.DataFrame | None = None,
                    main_model: str | None = None, groups: pd.Series | None = None,
                    bayes_kwargs: dict | None = None,
                    diagnostics: list | None = None) -> dict[str, pd.DataFrame]:
    """Main assessment (selected model) and sensitivity analyses, all without re-selection:
    second_best (the runner-up model), pre2020 (fit on data up to 2019 only), covid_interp
    (2020-21 replaced by interpolation between 2019 and 2022) and, given ``nofill_df``
    (the dataset reloaded without gap filling), nofill.

    ``main_model`` overrides the model used for main, pre2020, covid_interp and nofill; the
    pre-registered best model's main assessment is then kept as ``preregistered``. Bayesian
    fits append their diagnostics to ``diagnostics`` (if given), labelled by analysis."""
    best, second = read_selection(selection_path)
    if main_model is None or main_model == best:
        return _run_plain(long_df, best, second, profile, nofill_df, imputations)

    def run(df, missing, analysis, model=main_model):
        return assess_model(df, model, profile, groups, missing, bayes_kwargs=bayes_kwargs,
                            diagnostics=diagnostics, analysis=analysis)

    res = {
        "main": run(long_df, imputations, "main"),
        "second_best": run(long_df, imputations, "second_best", second),
        "pre2020": run(long_df[long_df.ds <= BASELINE_YEAR - 1], imputations, "pre2020"),
        "covid_interp": run(covid_interp(long_df, imputations), imputations, "covid_interp"),
        "preregistered": run(long_df, imputations, "preregistered", best),
    }
    if nofill_df is not None:
        res["nofill"] = run(nofill_df, None, "nofill")
    return res


def _run_plain(long_df, best, second, profile, nofill_df, imputations):
    res = {
        "main": assess(long_df, best, profile=profile),
        "second_best": assess(long_df, second, profile=profile),
    }
    res.update(_plain_sensitivity(long_df, best, profile, nofill_df, imputations))
    return res


def _plain_sensitivity(long_df, model, profile, nofill_df, imputations) -> dict[str, pd.DataFrame]:
    """pre2020, covid_interp and (given ``nofill_df``) nofill with a non-Bayesian model."""
    res = {
        "pre2020": assess(long_df[long_df.ds <= BASELINE_YEAR - 1], model, profile=profile),
        "covid_interp": assess(covid_interp(long_df, imputations), model, profile=profile),
    }
    if nofill_df is not None:
        res["nofill"] = assess(nofill_df, model, profile=profile)
    return res


def preregistered_sensitivity(long_df: pd.DataFrame, res: dict[str, pd.DataFrame], best: str,
                              profile: DatasetProfile = PROFILES["who"],
                              nofill_df: pd.DataFrame | None = None,
                              imputations: pd.DataFrame | None = None
                              ) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """After a takeover, the pre-registered model's own sensitivity analyses, computed as the
    run without a takeover computes them (``_run_plain``): pre2020, covid_interp and nofill
    with ``best``, and their agreement with ``res['preregistered']`` (the pre-registered main
    assessment), together with ``res['second_best']``, in the layout of that run's
    T3b_sensitivity_agreement. Returns (tables, agreement)."""
    tables = _plain_sensitivity(long_df, best, profile, nofill_df, imputations)
    agree = sensitivity_agreement({"main": res["preregistered"],
                                   "second_best": res["second_best"], **tables})
    return tables, agree


AGREEMENT_COLS = ["analysis", "year", "n_countries", "on_track_main", "on_track_alt",
                  "on_track_main_kept", "frac_same_class", "kappa", "pearson_r",
                  "calls_changed", "main_on_track_missing"]


def sensitivity_agreement(res: dict[str, pd.DataFrame], checkpoints=CHECKPOINTS) -> pd.DataFrame:
    """On/off-track agreement (p >= 0.5) of every sensitivity analysis with ``res['main']``.

    ``calls_changed`` lists countries (shared by both) whose call differs;
    ``main_on_track_missing`` lists main on-track countries absent from the analysis.
    """
    main = res["main"]
    rows = []
    for name, alt in res.items():
        if name == "main":
            continue
        for year in checkpoints:
            a = main[main.year == year].set_index("unique_id").p_on_track.dropna()
            b = alt[alt.year == year].set_index("unique_id").p_on_track.dropna()
            shared = a.index.intersection(b.index)
            ca, cb = a[shared] >= CLASS_THRESHOLD, b[shared] >= CLASS_THRESHOLD
            on_main = set(a.index[a >= CLASS_THRESHOLD])
            agree = assessment_agreement(main, alt, year=year)
            rows.append(dict(
                analysis=name, year=int(year), n_countries=agree["n_countries"],
                on_track_main=len(on_main), on_track_alt=int((b >= CLASS_THRESHOLD).sum()),
                on_track_main_kept=int(cb[ca].sum()),
                frac_same_class=agree["frac_same_class"], kappa=agree["kappa"],
                pearson_r=agree["pearson_r"],
                calls_changed=";".join(sorted(shared[ca.to_numpy() != cb.to_numpy()])),
                main_on_track_missing=";".join(sorted(on_main - set(b.index)))))
    return pd.DataFrame(rows, columns=AGREEMENT_COLS)


LONGCHAIN_COUNT_COLS = [
    "year", "n_countries", "on_track_main", "on_track_longchain", "n_converged_main",
    "n_converged_longchain", "n_converged_both", "on_track_main_converged",
    "on_track_longchain_converged", "on_track_main_converged_both",
    "on_track_longchain_converged_both", "n_calls_changed", "calls_changed"]


def longchain_comparison(main: pd.DataFrame, alt: pd.DataFrame, name: str = "longchain"
                         ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per country and year, the main bayes assessment next to a refit ``alt`` (p_on_track,
    max_rhat, bayes_converged, the on-track call), and per year the on-track counts under
    each fit: all countries, countries converged in that fit, and countries converged in
    both. ``calls_changed`` lists the countries whose call differs."""
    cols = ["unique_id", "year", "p_on_track", "max_rhat", "bayes_converged"]
    m = main[cols].merge(alt[cols], on=["unique_id", "year"], suffixes=("_main", f"_{name}"))
    m = m.rename(columns={"p_on_track_main": "p_main", f"p_on_track_{name}": f"p_{name}",
                          "bayes_converged_main": "converged_main",
                          f"bayes_converged_{name}": f"converged_{name}"})
    for f in ("main", name):
        m[f"converged_{f}"] = m[f"converged_{f}"].fillna(False).astype(bool)
        m[f"on_track_{f}"] = m[f"p_{f}"] >= CLASS_THRESHOLD
    m["call_changed"] = m.on_track_main != m[f"on_track_{name}"]
    per = m.sort_values(["unique_id", "year"]).reset_index(drop=True)
    rows = []
    for year, g in per.groupby("year"):
        cm, ca = g.converged_main, g[f"converged_{name}"]
        om, oa = g.on_track_main, g[f"on_track_{name}"]
        both = cm & ca
        rows.append({
            "year": int(year), "n_countries": len(g), "on_track_main": int(om.sum()),
            f"on_track_{name}": int(oa.sum()), "n_converged_main": int(cm.sum()),
            f"n_converged_{name}": int(ca.sum()), "n_converged_both": int(both.sum()),
            "on_track_main_converged": int((om & cm).sum()),
            f"on_track_{name}_converged": int((oa & ca).sum()),
            "on_track_main_converged_both": int((om & both).sum()),
            f"on_track_{name}_converged_both": int((oa & both).sum()),
            "n_calls_changed": int(g.call_changed.sum()),
            "calls_changed": ";".join(sorted(g.unique_id[g.call_changed]))})
    return per, pd.DataFrame(rows).reindex(columns=[c.replace("longchain", name)
                                                    for c in LONGCHAIN_COUNT_COLS])
