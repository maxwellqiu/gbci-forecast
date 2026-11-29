"""Calendar-aligned rolling-origin folds and the backtest runner."""
import warnings
from typing import Callable, NamedTuple

import numpy as np
import pandas as pd

from gbci.config import HORIZON, MIN_TRAIN, ORIGINS

FORECAST_COLS = ["unique_id", "ds", "model", "y_hat", "lo80", "hi80", "lo95", "hi95"]
FC_COLS = ["unique_id", "origin", "ds", "h", "model", "y_hat", "lo80", "hi80", "lo95", "hi95", "y"]

Forecaster = Callable[[pd.DataFrame, int], pd.DataFrame]


class Fold(NamedTuple):
    origin: int
    train: pd.DataFrame
    test: pd.DataFrame


def _bridged_ids(imputations: pd.DataFrame | None, origin: int) -> set:
    """Countries whose training window at ``origin`` holds a value interpolated from a
    year after the origin (imputed ds <= origin < bridge_end)."""
    if imputations is None or imputations.empty:
        return set()
    i = imputations
    return set(i.loc[(i.ds <= origin) & (i.bridge_end > origin), "unique_id"])


def _drop_imputed(df: pd.DataFrame, imputations: pd.DataFrame | None) -> pd.DataFrame:
    if imputations is None or imputations.empty:
        return df
    key = pd.MultiIndex.from_frame(df[["unique_id", "ds"]])
    imp = pd.MultiIndex.from_frame(imputations[["unique_id", "ds"]])
    return df[~key.isin(imp)]


def make_folds(long_df: pd.DataFrame, origins=ORIGINS, horizon: int = HORIZON,
               min_train: int = MIN_TRAIN, imputations: pd.DataFrame | None = None) -> list[Fold]:
    """One fold per origin. A series participates only if it has >= min_train
    training years ending exactly at the origin and all horizon test years, and (given
    ``imputations``: unique_id, ds, bridge_end) no training value interpolated from a
    year after the origin. Test rows still include imputed years; ``run_backtest``
    drops them before scoring."""
    folds = []
    for origin in origins:
        train = long_df[long_df.ds <= origin]
        test = long_df[(long_df.ds > origin) & (long_df.ds <= origin + horizon)]
        g = train.groupby("unique_id").ds
        ok_train = (g.size() >= min_train) & (g.max() == origin)
        ok_test = test.groupby("unique_id").size() == horizon
        ids = ok_train[ok_train].index.intersection(ok_test[ok_test].index)
        ids = ids.difference(pd.Index(sorted(_bridged_ids(imputations, origin))))
        folds.append(Fold(
            origin,
            train[train.unique_id.isin(ids)].reset_index(drop=True),
            test[test.unique_id.isin(ids)].reset_index(drop=True),
        ))
    return [f for f in folds if len(f.train)]


def run_backtest(long_df: pd.DataFrame, forecasters: dict[str, Forecaster], origins=ORIGINS,
                 horizon: int = HORIZON, min_train: int = MIN_TRAIN,
                 imputations: pd.DataFrame | None = None) -> pd.DataFrame:
    """Backtest frame over all folds. Imputed (unique_id, ds) test years are never scored."""
    frames = []
    for fold in make_folds(long_df, origins, horizon, min_train, imputations):
        scored = _drop_imputed(fold.test, imputations)
        expected = scored[["unique_id", "ds"]]
        actual = scored[["unique_id", "ds", "y"]]
        for name, fc in forecasters.items():
            out = fc(fold.train.copy(), horizon)
            out = out[(out.ds > fold.origin) & (out.ds <= fold.origin + horizon)]
            if out.empty or out["model"].isna().any():
                raise ValueError(
                    f"forecaster {name!r} returned empty or model-less usable rows "
                    f"(empty forecast) at origin {fold.origin}"
                )
            key = ["unique_id", "ds", "model"]
            dup = out[out.duplicated(key, keep=False)]
            if len(dup):
                raise ValueError(
                    f"forecaster {name!r} at origin {fold.origin}: duplicate rows, "
                    f"e.g. {tuple(dup.iloc[0][key])}"
                )
            for model, m in out.groupby("model"):
                missing = expected.merge(m[["unique_id", "ds"]], how="left", indicator=True)
                if (missing._merge != "both").any():
                    raise ValueError(
                        f"forecaster {name!r} (model {model!r}) omitted "
                        f"(unique_id, ds) rows at origin {fold.origin}"
                    )
            out = out.merge(expected, on=["unique_id", "ds"], how="inner")
            out = out.merge(actual, on=["unique_id", "ds"], how="left")
            out["origin"] = fold.origin
            out["h"] = out.ds - fold.origin
            frames.append(out[FC_COLS])
    if not frames:
        return pd.DataFrame(columns=FC_COLS)
    return pd.concat(frames, ignore_index=True)


PROB_COLS = ["unique_id", "origin", "model", "p"]


def run_backtest_bayes(long_df: pd.DataFrame, groups: pd.Series, origins=ORIGINS,
                       horizon: int = HORIZON, min_train: int = MIN_TRAIN,
                       imputations: pd.DataFrame | None = None, bayes_kwargs: dict | None = None,
                       label: str | None = None):
    """Backtest the hierarchical Bayesian model on the folds ``run_backtest`` uses.

    One fit per fold; imputed training years are masked (``missing``). Returns
    (rows in FC_COLS, retro on-track probabilities ``unique_id, origin, model, p``, per-fold
    diagnostics with an ``origin`` column). p = share of predictive draws whose mean over
    h=8..10 is <= the sample's target (empty when horizon < 10). Imputed test years are
    never scored. Settings: ``config.bayes_settings()`` updated by ``bayes_kwargs``;
    ``label`` (e.g. the dataset) prefixes the per-origin convergence warnings."""
    # local imports: models.bayes imports FORECAST_COLS from this module
    from gbci.config import SEED, bayes_settings
    from gbci.models.bayes import convergence_message, fit_bayes, frame_from_draws, predict_draws
    from gbci.retro import retro_samples

    kw = {**bayes_settings(), **(bayes_kwargs or {})}
    kw.setdefault("seed", SEED)
    seed, rhat_max = kw["seed"], kw["rhat_max"]
    imp = imputations if imputations is not None else pd.DataFrame(
        columns=["unique_id", "ds", "bridge_end"])
    frames, prob_frames, diags = [], [], []
    for fold in make_folds(long_df, origins, horizon, min_train, imputations):
        train_keys = pd.MultiIndex.from_frame(fold.train[["unique_id", "ds"]])
        imp_keys = pd.MultiIndex.from_frame(imp[["unique_id", "ds"]])
        missing = imp[imp_keys.isin(train_keys)] if len(imp) else None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # re-reported below with the origin
            fit = fit_bayes(fold.train, groups, missing, **kw)
        diag = fit.diagnostics
        where = f"{label + ' ' if label else ''}origin {fold.origin}"
        msg = convergence_message(diag, rhat_max, kw["num_chains"], where)
        if msg:
            warnings.warn(msg, stacklevel=2)
        diags.append(diag.assign(origin=fold.origin))
        y_draws, _ = predict_draws(fit, horizon, seed)
        out = frame_from_draws(fit, y_draws)
        scored = _drop_imputed(fold.test, imputations)
        out = out.merge(scored[["unique_id", "ds", "y"]], on=["unique_id", "ds"], how="inner")
        out["origin"] = fold.origin
        out["h"] = out.ds - fold.origin
        frames.append(out[FC_COLS])
        if horizon >= 10:
            keys = pd.DataFrame({"unique_id": fit.ids, "origin": fold.origin})
            samples = retro_samples(long_df, imp, keys, horizon=10)
            col = {u: i for i, u in enumerate(fit.ids)}
            rows = []
            for uid, target in zip(samples.unique_id, samples.target):
                m = y_draws[:, col[uid], 7:10].mean(axis=-1)
                rows.append((uid, fold.origin, "bayes", float(np.mean(m <= target))))
            prob_frames.append(pd.DataFrame(rows, columns=PROB_COLS))
    rows_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=FC_COLS)
    probs = pd.concat(prob_frames, ignore_index=True) if prob_frames else pd.DataFrame(columns=PROB_COLS)
    diag_df = pd.concat(diags, ignore_index=True) if diags else pd.DataFrame(
        columns=["param", "rhat", "ess", "n_divergent", "origin"])
    return rows_df, probs, diag_df
