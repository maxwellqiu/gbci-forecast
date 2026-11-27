"""Load, clean and group the OWID breast-cancer mortality data."""
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from gbci.config import MAX_GAP_FILL, MIN_LAST_YEAR, MIN_YEARS, OWID_URL, USER_AGENT

WB_URL = "https://api.worldbank.org/v2/country?format=json&per_page=400"
CODE_RE = r"^[A-Z]{3}$"


def _download(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def write_new(path: Path, data: bytes) -> Path:
    """Write ``data`` to a file that must not exist yet (snapshots are never overwritten)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(path, "xb") as f:
            f.write(data)
    except FileExistsError:
        raise FileExistsError(f"{path} already exists; refusing to overwrite a snapshot") from None
    return path


def fetch_owid_snapshot(out_dir: Path, today: str) -> Path:
    path = Path(out_dir) / f"owid_breast_{today}.csv"
    if path.exists():
        raise FileExistsError(f"{path} already exists; refusing to overwrite a snapshot")
    return write_new(path, _download(OWID_URL))


def read_owid(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.lower() for c in df.columns]
    breast = [c for c in df.columns if "breast" in c]
    if len(breast) != 1:
        raise ValueError(f"expected exactly one breast column, found {breast}")
    df = df.rename(columns={breast[0]: "rate"})
    return df[["entity", "code", "year", "rate"]]


def _trim_to_last_run(g: pd.DataFrame) -> pd.DataFrame:
    """Longest contiguous run of years ending at the country's last year."""
    g = g.sort_values("year")
    years = g["year"].to_numpy()
    start = len(years) - 1
    while start > 0 and years[start - 1] == years[start] - 1:
        start -= 1
    return g.iloc[start:]


def _fill_short_gaps(g: pd.DataFrame, max_gap: int) -> pd.DataFrame:
    """Linearly interpolate log(rate) across internal gaps of <= max_gap years.

    Imputed rows get ``imputed=True`` and ``bridge_end`` = the next observed year used for
    the interpolation (later information than the imputed year itself).
    """
    g = g.sort_values("year").assign(imputed=False, bridge_end=pd.NA)
    rows = []
    for a, b in zip(g.itertuples(), g.iloc[1:].itertuples()):
        gap = b.year - a.year - 1
        if 1 <= gap <= max_gap and a.rate > 0 and b.rate > 0:
            la, lb = np.log(a.rate), np.log(b.rate)
            for i in range(1, gap + 1):
                rows.append(
                    {"entity": a.entity, "code": a.code, "year": a.year + i,
                     "rate": float(np.exp(la + (lb - la) * i / (gap + 1))),
                     "imputed": True, "bridge_end": int(b.year)}
                )
    if rows:
        g = pd.concat([g, pd.DataFrame(rows)], ignore_index=True).sort_values("year")
    g["bridge_end"] = g["bridge_end"].astype("Int64")
    return g


KEPT_COLS = ["entity", "code", "year", "rate", "imputed", "bridge_end"]
IMPUTATION_COLS = ["unique_id", "ds", "bridge_end"]


def clean(df, min_years=MIN_YEARS, min_last_year=MIN_LAST_YEAR, max_gap_fill=MAX_GAP_FILL):
    df = df[df["code"].astype("string").str.match(CODE_RE).fillna(False).astype(bool)]
    kept, excluded = [], []
    for code, g in df.groupby("code", sort=True):
        run = _trim_to_last_run(_fill_short_gaps(g, max_gap_fill))
        entity = run["entity"].iloc[0]
        if len(run) < min_years:
            reason = "too_short"
        elif run["year"].iloc[-1] < min_last_year:
            reason = "stale"
        elif (run["rate"] <= 0).any():
            reason = "nonpositive_rate"
        else:
            kept.append(run[KEPT_COLS])
            continue
        excluded.append({"code": code, "entity": entity, "reason": reason})
    kept_df = (
        pd.concat(kept, ignore_index=True)
        if kept
        else pd.DataFrame(columns=KEPT_COLS)
    )
    kept_df["imputed"] = kept_df["imputed"].astype(bool)
    kept_df["bridge_end"] = kept_df["bridge_end"].astype("Int64")
    return kept_df, pd.DataFrame(excluded, columns=["code", "entity", "reason"])


def imputations(kept: pd.DataFrame) -> pd.DataFrame:
    """Imputed (unique_id, ds) rows of a ``clean`` result and the observed year bridged to."""
    imp = kept[kept["imputed"]]
    return pd.DataFrame({
        "unique_id": imp["code"].astype(str).to_numpy(),
        "ds": imp["year"].astype(int).to_numpy(),
        "bridge_end": imp["bridge_end"].astype(int).to_numpy(),
    }, columns=IMPUTATION_COLS)


def to_long(df) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "unique_id": df["code"].to_numpy(),
            "ds": df["year"].astype(int).to_numpy(),
            "y": np.log(df["rate"].astype(float).to_numpy()),
        }
    )


def fetch_wb_groups(out_path: Path) -> Path:
    out_path = Path(out_path)
    if out_path.exists():
        raise FileExistsError(f"{out_path} already exists; refusing to overwrite a snapshot")
    payload = json.loads(_download(WB_URL))
    meta, records = payload[0], payload[1]
    if meta.get("pages", 1) != 1 or len(records) != meta.get("total"):
        raise RuntimeError(f"World Bank response incomplete: {meta}")
    return write_new(out_path, json.dumps(payload, ensure_ascii=False).encode())


def read_groups(path: Path) -> pd.DataFrame:
    records = json.loads(Path(path).read_text())[1]
    return pd.DataFrame(
        {
            "code": [r["id"] for r in records],
            "region": [r["region"]["value"].strip() for r in records],
            "income": [r["incomeLevel"]["value"].strip() for r in records],
        }
    )


def attach_groups(df, groups) -> pd.DataFrame:
    out = df.merge(groups[["code", "region", "income"]], on="code", how="left")
    out[["region", "income"]] = out[["region", "income"]].fillna("Unclassified")
    return out
