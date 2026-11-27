"""Calendar-aligned rolling-origin folds and the backtest runner."""
from typing import Callable, NamedTuple

import pandas as pd

from gbci.config import HORIZON, MIN_TRAIN, ORIGINS

FORECAST_COLS = ["unique_id", "ds", "model", "y_hat", "lo80", "hi80", "lo95", "hi95"]
FC_COLS = ["unique_id", "origin", "ds", "h", "model", "y_hat", "lo80", "hi80", "lo95", "hi95", "y"]

Forecaster = Callable[[pd.DataFrame, int], pd.DataFrame]


class Fold(NamedTuple):
    origin: int
    train: pd.DataFrame
    test: pd.DataFrame


def make_folds(long_df: pd.DataFrame, origins=ORIGINS, horizon: int = HORIZON,
               min_train: int = MIN_TRAIN) -> list[Fold]:
    """One fold per origin. A series participates only if it has >= min_train
    training years ending exactly at the origin and all horizon test years."""
    folds = []
    for origin in origins:
        train = long_df[long_df.ds <= origin]
        test = long_df[(long_df.ds > origin) & (long_df.ds <= origin + horizon)]
        g = train.groupby("unique_id").ds
        ok_train = (g.size() >= min_train) & (g.max() == origin)
        ok_test = test.groupby("unique_id").size() == horizon
        ids = ok_train[ok_train].index.intersection(ok_test[ok_test].index)
        folds.append(Fold(
            origin,
            train[train.unique_id.isin(ids)].reset_index(drop=True),
            test[test.unique_id.isin(ids)].reset_index(drop=True),
        ))
    return [f for f in folds if len(f.train)]


def run_backtest(long_df: pd.DataFrame, forecasters: dict[str, Forecaster], origins=ORIGINS,
                 horizon: int = HORIZON, min_train: int = MIN_TRAIN) -> pd.DataFrame:
    frames = []
    for fold in make_folds(long_df, origins, horizon, min_train):
        expected = fold.test[["unique_id", "ds"]]
        actual = fold.test[["unique_id", "ds", "y"]]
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
