"""Load, clean and group the OWID breast-cancer mortality data."""
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from gbci.config import MIN_LAST_YEAR, MIN_YEARS, OWID_URL, USER_AGENT

WB_URL = "https://api.worldbank.org/v2/country?format=json&per_page=400"
CODE_RE = r"^[A-Z]{3}$"


def _download(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def fetch_owid_snapshot(out_dir: Path, today: str) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"owid_breast_{today}.csv"
    path.write_bytes(_download(OWID_URL))
    return path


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


def clean(df, min_years=MIN_YEARS, min_last_year=MIN_LAST_YEAR):
    df = df[df["code"].astype("string").str.match(CODE_RE).fillna(False).astype(bool)]
    kept, excluded = [], []
    for code, g in df.groupby("code", sort=True):
        run = _trim_to_last_run(g)
        entity = run["entity"].iloc[0]
        if len(run) < min_years:
            reason = "too_short"
        elif run["year"].iloc[-1] < min_last_year:
            reason = "stale"
        elif (run["rate"] <= 0).any():
            reason = "nonpositive_rate"
        else:
            kept.append(run[["entity", "code", "year", "rate"]])
            continue
        excluded.append({"code": code, "entity": entity, "reason": reason})
    kept_df = (
        pd.concat(kept, ignore_index=True)
        if kept
        else pd.DataFrame(columns=["entity", "code", "year", "rate"])
    )
    return kept_df, pd.DataFrame(excluded, columns=["code", "entity", "reason"])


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
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.loads(_download(WB_URL))
    meta, records = payload[0], payload[1]
    if meta.get("pages", 1) != 1 or len(records) != meta.get("total"):
        raise RuntimeError(f"World Bank response incomplete: {meta}")
    out_path.write_text(json.dumps(payload, ensure_ascii=False))
    return out_path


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
