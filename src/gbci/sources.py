"""Validation datasets (GBD, Eurostat) and the unified dataset loader."""
import json
import logging
from pathlib import Path

import pandas as pd

from gbci.config import DATA_RAW, MAX_GAP_FILL, PROFILES, SNAPSHOTS
from gbci.data import _download, clean, imputations, read_owid, to_long, write_new

log = logging.getLogger(__name__)

EUROSTAT_URL = (
    "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/"
    "hlth_cd_asdr2?format=JSON&icd10=C50&sex=F&unit=RT&age=TOTAL&lang=en"
)
GBD_FILE = "gbd2023_breast_female_asr.csv"

# GBD location spellings that differ from the World Bank names.
GBD_NAME_OVERRIDES = {
    "United States of America": "USA",
    "Iran (Islamic Republic of)": "IRN",
    "Republic of Korea": "KOR",
    "Türkiye": "TUR",
    "Bolivia (Plurinational State of)": "BOL",
    "Venezuela (Bolivarian Republic of)": "VEN",
    "United Republic of Tanzania": "TZA",
    "Democratic People's Republic of Korea": "PRK",
    "Lao People's Democratic Republic": "LAO",
    "Republic of Moldova": "MDA",
    "Egypt": "EGY",
    "Yemen": "YEM",
    "Gambia": "GMB",
    "The Gambia": "GMB",
    "The Bahamas": "BHS",
    "Bahamas": "BHS",
    "Congo": "COG",
    "Democratic Republic of the Congo": "COD",
    "Côte d'Ivoire": "CIV",
    "Slovakia": "SVK",
    "Kyrgyzstan": "KGZ",
    "Micronesia (Federated States of)": "FSM",
    "Saint Lucia": "LCA",
    "Saint Kitts and Nevis": "KNA",
    "Saint Vincent and the Grenadines": "VCT",
    "Taiwan (Province of China)": "TWN",
    # GBD 2023 spellings (the World Bank list uses "Somalia, Fed. Rep." etc.)
    "Taiwan": "TWN",
    "Somalia": "SOM",
    "Puerto Rico": "PRI",
    "Nauru": "NRU",
    "United States Virgin Islands": "VIR",
    "Palestine": "PSE",
    "Hong Kong Special Administrative Region of China": "HKG",
    "Macao Special Administrative Region of China": "MAC",
    "Turkey": "TUR",
}


def _wb_records(wb_groups_json: Path) -> list[dict]:
    return json.loads(Path(wb_groups_json).read_text())[1]


def gbd_iso_map(wb_groups_json: Path) -> dict[str, str]:
    m = {r["name"].strip(): r["id"] for r in _wb_records(wb_groups_json)}
    m.update(GBD_NAME_OVERRIDES)
    return m


def read_gbd(path: Path, iso_map: dict[str, str]) -> pd.DataFrame:
    df = pd.read_csv(path)
    for col, val in [
        ("measure_name", "Deaths"),
        ("sex_name", "Female"),
        ("age_name", "Age-standardized"),
        ("cause_name", "Breast cancer"),
        ("metric_name", "Rate"),
    ]:
        df = df[df[col] == val]
        if df.empty:
            raise ValueError(f"GBD file has no rows with {col} == {val!r}")
    code = df["location_name"].map(iso_map)
    dropped = sorted(df.loc[code.isna(), "location_name"].unique())
    if dropped:
        log.warning(
            "GBD: dropped %d unmapped locations: %s", len(dropped), "; ".join(dropped)
        )
    df = df.assign(code=code)[code.notna()]
    return pd.DataFrame(
        {
            "entity": df["location_name"].to_numpy(),
            "code": df["code"].to_numpy(),
            "year": df["year"].astype(int).to_numpy(),
            "rate": df["val"].astype(float).to_numpy(),
        }
    )


def fetch_eurostat(out_path: Path) -> Path:
    out_path = Path(out_path)
    if out_path.exists():
        raise FileExistsError(f"{out_path} already exists; refusing to overwrite a snapshot")
    return write_new(out_path, _download(EUROSTAT_URL))


def snapshot_path(key: str, raw_dir: Path = DATA_RAW) -> Path:
    """The pinned snapshot ``config.SNAPSHOTS[key]`` under ``raw_dir``; it must exist."""
    path = Path(raw_dir) / SNAPSHOTS[key]
    if not path.exists():
        raise FileNotFoundError(
            f"pinned snapshot {path} not found (config.SNAPSHOTS[{key!r}] = {SNAPSHOTS[key]!r})")
    return path


def _eurostat_iso3(wb_groups_json: Path) -> tuple[dict[str, str], dict[str, str]]:
    records = _wb_records(wb_groups_json)
    iso3 = {r["iso2Code"]: r["id"] for r in records}
    iso3.update({"EL": "GRC", "UK": "GBR"})
    return iso3, {r["id"]: r["name"].strip() for r in records}


def _eurostat_cells(d: dict):
    """Yield (flat key, geo, time) for every cell of a JSON-stat dataset."""
    ids, sizes = d["id"], d["size"]
    cats = {k: list(d["dimension"][k]["category"]["index"]) for k in ids}
    gi, ti = ids.index("geo"), ids.index("time")
    for flat in d["value"]:
        rem, idx = int(flat), []
        for s in reversed(sizes):
            idx.append(rem % s)
            rem //= s
        idx.reverse()
        yield flat, cats["geo"][idx[gi]], cats["time"][idx[ti]]


def read_eurostat(path: Path, wb_groups_json: Path | None = None) -> pd.DataFrame:
    if wb_groups_json is None:
        wb_groups_json = snapshot_path("wb")
    iso3, names = _eurostat_iso3(wb_groups_json)
    d = json.loads(Path(path).read_text())
    rows = []
    for flat, geo, time in _eurostat_cells(d):
        if len(geo) != 2 or geo not in iso3:
            continue
        code = iso3[geo]
        rows.append((names.get(code, geo), code, int(time), float(d["value"][flat])))
    return pd.DataFrame(rows, columns=["entity", "code", "year", "rate"])


def eurostat_status_counts(path: Path, wb_groups_json: Path | None = None) -> dict:
    """Counts of Eurostat status flags (e.g. ``p`` = provisional) over all values and over
    the country-level values that ``read_eurostat`` keeps. The pipeline uses flagged values
    as if they were final."""
    if wb_groups_json is None:
        wb_groups_json = snapshot_path("wb")
    iso3, _ = _eurostat_iso3(wb_groups_json)
    d = json.loads(Path(path).read_text())
    status = d.get("status", {})
    allc, ctry = {}, {}
    for flat, geo, _ in _eurostat_cells(d):
        s = status.get(flat)
        if s is None:
            continue
        allc[s] = allc.get(s, 0) + 1
        if len(geo) == 2 and geo in iso3:
            ctry[s] = ctry.get(s, 0) + 1
    return {"all": allc, "countries": ctry}


def load_long(dataset: str, raw_dir: Path = DATA_RAW, max_gap_fill: int = MAX_GAP_FILL
              ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(long frame ``unique_id, ds, y``, exclusions, imputations ``unique_id, ds, bridge_end``).

    ``max_gap_fill=0`` reloads the dataset without gap filling (the nofill sensitivity)."""
    raw_dir = Path(raw_dir)
    profile = PROFILES[dataset]
    if dataset == "who":
        df = read_owid(snapshot_path("owid", raw_dir))
    elif dataset == "gbd":
        path = raw_dir / GBD_FILE
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Download it from "
                "https://vizhub.healthdata.org/gbd-results/ (free IHME login): "
                "GBD Estimate = Cause of death or injury; Measure = Deaths; "
                "Metric = Rate; Cause = Breast cancer; Location = All countries "
                "and territories; Age = Age-standardized; Sex = Female; "
                "Year = 1980-2023. Download the CSV, rename it to "
                f"{GBD_FILE} and place it in {raw_dir}/."
            )
        df = read_gbd(path, gbd_iso_map(snapshot_path("wb", raw_dir)))
    elif dataset == "eurostat":
        df = read_eurostat(
            snapshot_path("eurostat", raw_dir),
            snapshot_path("wb", raw_dir),
        )
    else:
        raise ValueError(f"unknown dataset {dataset!r}")
    kept, excl = clean(df, profile.min_years, profile.min_last_year, max_gap_fill)
    return to_long(kept), excl, imputations(kept)
