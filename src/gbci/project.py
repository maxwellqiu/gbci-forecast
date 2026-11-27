"""Projection to the end year, the main GBCI assessment and its sensitivity analyses."""
import math
import warnings

import numpy as np
import pandas as pd

from gbci.config import (
    ANNUAL_REDUCTION, BASELINE_YEAR, CHECKPOINTS, PROFILES, DatasetProfile,
)
from gbci.crossval import CLASS_THRESHOLD, assessment_agreement
from gbci.evaluate import read_selection
from gbci.models.registry import get_forecaster
from gbci.target import prob_below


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
                    imputations: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """Main assessment (selected model) and sensitivity analyses, all without re-selection:
    second_best (the runner-up model), pre2020 (fit on data up to 2019 only), covid_interp
    (2020-21 replaced by interpolation between 2019 and 2022) and, given ``nofill_df``
    (the dataset reloaded without gap filling), nofill."""
    best, second = read_selection(selection_path)
    res = {
        "main": assess(long_df, best, profile=profile),
        "second_best": assess(long_df, second, profile=profile),
        "pre2020": assess(long_df[long_df.ds <= BASELINE_YEAR - 1], best, profile=profile),
        "covid_interp": assess(covid_interp(long_df, imputations), best, profile=profile),
    }
    if nofill_df is not None:
        res["nofill"] = assess(nofill_df, best, profile=profile)
    return res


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
