"""Equal-weight ensemble over forecast or backtest frames."""
import pandas as pd

from gbci.config import ENSEMBLE_MEMBERS

BOUNDS = ["lo80", "hi80", "lo95", "hi95"]


def add_ensemble(fc: pd.DataFrame, members=ENSEMBLE_MEMBERS) -> pd.DataFrame:
    """Append `ensemble` rows: equal-weight mean of y_hat and bounds across members.

    Groups on every column except model, y_hat, the bounds and y (carried through).
    Only keys where all members are present get a row; a NaN bound in any member
    gives a NaN ensemble bound.
    """
    members = list(members)
    sub = fc[fc.model.isin(members)]
    value_cols = ["y_hat", *BOUNDS]
    keys = [c for c in fc.columns if c not in ("model", "y", *value_cols)]
    g = sub.groupby(keys, dropna=False, sort=False)
    out = g[value_cols].agg(lambda s: s.sum(skipna=False)) / len(members)
    out["_n"] = g.model.nunique()
    if "y" in fc.columns:
        out["y"] = g["y"].first()
    out = out[out._n == len(members)].drop(columns="_n").reset_index()
    out["model"] = "ensemble"
    return pd.concat([fc, out[list(fc.columns)]], ignore_index=True)
