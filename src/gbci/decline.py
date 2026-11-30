"""Required annual decline from each country's latest observed year (design 5.9)."""
import numpy as np
import pandas as pd
from scipy import stats

COLS = ["unique_id", "last_year", "current_rate", "req_2030_pct", "req_2040_pct",
        "below_2030", "below_2040", "recent_pct", "recent_lo", "recent_hi", "gap_2040_pct"]


def _recent_trend(d: pd.DataFrame, n: int) -> tuple[float, float, float]:
    d = d.tail(n)
    if len(d) < 3:
        return np.nan, np.nan, np.nan
    res = stats.linregress(d.ds.to_numpy(float), d.y.to_numpy(float))
    half = stats.t.ppf(0.975, len(d) - 2) * res.stderr
    f = lambda b: 100 * (np.exp(b) - 1)  # noqa: E731
    return f(res.slope), f(res.slope - half), f(res.slope + half)


def required_decline(long_df: pd.DataFrame, imputations: pd.DataFrame | None,
                     assessment_main: pd.DataFrame, checkpoints=(2030, 2040),
                     recent_years: int = 10) -> pd.DataFrame:
    """Per country: decline per year needed from the last observed year to reach each
    checkpoint target, against the OLS trend of the last ``recent_years`` observations."""
    df = long_df[["unique_id", "ds", "y"]].dropna(subset=["y"])
    if imputations is not None and len(imputations):
        imp = pd.MultiIndex.from_frame(imputations[["unique_id", "ds"]])
        df = df[~pd.MultiIndex.from_frame(df[["unique_id", "ds"]]).isin(imp)]
    df = df.sort_values(["unique_id", "ds"])
    targets = assessment_main.set_index(["unique_id", "year"])["target_rate"]
    targets = targets[~targets.index.duplicated()]
    rows = []
    for uid, d in df.groupby("unique_id", sort=True):
        last = int(d.ds.max())
        win = d[d.ds >= last - 2]
        cur = float(np.exp(win.y.mean()))
        r = dict(unique_id=uid, last_year=last, current_rate=cur)
        for y in checkpoints:
            tgt = targets.get((uid, y), np.nan)
            r[f"req_{y}_pct"] = 100 * ((tgt / cur) ** (1 / (y - last)) - 1)
            r[f"below_{y}"] = bool(cur <= tgt) if not np.isnan(tgt) else False
        r["recent_pct"], r["recent_lo"], r["recent_hi"] = _recent_trend(d, recent_years)
        r["gap_2040_pct"] = r.get("req_2040_pct", np.nan) - r["recent_pct"]
        rows.append(r)
    out = pd.DataFrame(rows)
    return out.reindex(columns=COLS) if len(out) else pd.DataFrame(columns=COLS)
