import json

import pandas as pd
import pytest

from gbci.config import PROFILES
import logging
from pathlib import Path

from gbci.sources import gbd_iso_map, load_long, read_eurostat, read_gbd


def test_profiles_values():
    assert PROFILES["eurostat"].horizon == 3
    assert PROFILES["gbd"].origins == (2009, 2010, 2011, 2012, 2013)
    last = {"eurostat": 2023, "gbd": 2023, "who": 2024}
    for name, p in PROFILES.items():
        assert max(p.origins) + p.horizon <= last[name]


def _gbd_csv(tmp_path, rows):
    cols = ["measure_name", "location_name", "sex_name", "age_name",
            "cause_name", "metric_name", "year", "val"]
    path = tmp_path / "gbd.csv"
    pd.DataFrame(rows, columns=cols).to_csv(path, index=False)
    return path


def _row(loc="Canada", sex="Female", age="Age-standardized", year=2000, val=20.0):
    return ["Deaths", loc, sex, age, "Breast cancer", "Rate", year, val]


def test_read_gbd_filters(tmp_path):
    path = _gbd_csv(tmp_path, [
        _row(val=20.0), _row(sex="Male", val=1.0), _row(age="All ages", val=9.0),
    ])
    out = read_gbd(path, {"Canada": "CAN"})
    assert list(out.columns) == ["entity", "code", "year", "rate"]
    assert out["rate"].tolist() == [20.0]
    assert out["code"].tolist() == ["CAN"]


def test_read_gbd_unmapped_dropped(tmp_path):
    path = _gbd_csv(tmp_path, [_row(), _row(loc="Ontario")])
    out = read_gbd(path, {"Canada": "CAN"})
    assert set(out["code"]) == {"CAN"}


def test_read_gbd_empty_filter_raises(tmp_path):
    path = _gbd_csv(tmp_path, [_row(sex="Male")])
    with pytest.raises(ValueError):
        read_gbd(path, {"Canada": "CAN"})


def test_read_eurostat_country_only(tmp_path):
    geos = ["DE", "DE1", "EL", "EU27_2020"]
    years = ["2000", "2001"]
    payload = {
        "id": ["geo", "time"],
        "size": [4, 2],
        "dimension": {
            "geo": {"category": {"index": {g: i for i, g in enumerate(geos)}}},
            "time": {"category": {"index": {y: i for i, y in enumerate(years)}}},
        },
        "value": {str(i): 10.0 + i for i in range(8)},
    }
    path = tmp_path / "eu.json"
    path.write_text(json.dumps(payload))
    wb = tmp_path / "wb.json"
    wb.write_text(json.dumps([{}, [{"id": "DEU", "iso2Code": "DE", "name": "Germany"}]]))
    out = read_eurostat(path, wb)
    assert set(out["code"]) == {"DEU", "GRC"}
    assert len(out) == 4
    assert out.loc[(out.code == "GRC") & (out.year == 2001), "rate"].item() == 15.0


def test_load_long_gbd_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="gbd2023_breast_female_asr.csv") as e:
        load_long("gbd", raw_dir=tmp_path)
    assert "vizhub.healthdata.org" in str(e.value)


def test_read_gbd_unmapped_warns(tmp_path, caplog):
    path = _gbd_csv(tmp_path, [_row(), _row(loc="Ontario")])
    with caplog.at_level(logging.WARNING):
        read_gbd(path, {"Canada": "CAN"})
    assert any("Ontario" in r.message and r.levelno == logging.WARNING for r in caplog.records)


REAL_WB = Path(__file__).resolve().parents[1] / "data/raw/wb_countries_2026-11-27.json"


def test_gbd_iso_map_real_wb():
    m = gbd_iso_map(REAL_WB)
    expected = {
        "United States of America": "USA", "Russian Federation": "RUS",
        "Iran (Islamic Republic of)": "IRN", "Republic of Korea": "KOR",
        "Türkiye": "TUR", "Viet Nam": "VNM", "Côte d'Ivoire": "CIV",
        "Georgia": "GEO", "Bolivia (Plurinational State of)": "BOL",
        "United Republic of Tanzania": "TZA",
        "Democratic People's Republic of Korea": "PRK",
        "Lao People's Democratic Republic": "LAO",
        "Taiwan (Province of China)": "TWN", "Republic of Moldova": "MDA",
        "Venezuela (Bolivarian Republic of)": "VEN",
        "Micronesia (Federated States of)": "FSM", "Congo": "COG",
        "Democratic Republic of the Congo": "COD", "Gambia": "GMB",
        "Bahamas": "BHS",
        # GBD 2023 spellings that differ from the World Bank list
        "Somalia": "SOM", "Puerto Rico": "PRI", "Nauru": "NRU",
        "United States Virgin Islands": "VIR", "Taiwan": "TWN",
    }
    for name, code in expected.items():
        assert m.get(name) == code, name


# Not World Bank economies; dropped on purpose.
GBD_UNMAPPED_OK = {"Cook Islands", "Niue", "Tokelau"}


def test_gbd_real_file_all_locations_mapped():
    raw = REAL_WB.parent / "gbd2023_breast_female_asr.csv"
    if not raw.exists():
        pytest.skip("GBD raw file not present (manual download)")
    m = gbd_iso_map(REAL_WB)
    names = set(pd.read_csv(raw, usecols=["location_name"]).location_name)
    assert sorted(names - set(m) - GBD_UNMAPPED_OK) == []


REAL_RAW = REAL_WB.parent


def test_load_long_who_snapshot_regression():
    long_df, excl, imp = load_long("who", raw_dir=REAL_RAW)
    assert list(long_df.columns) == ["unique_id", "ds", "y"]
    assert long_df.unique_id.nunique() == 62
    assert len(excl) == 55
    assert list(imp.columns) == ["unique_id", "ds", "bridge_end"]
    assert len(imp) == 66 and imp.unique_id.nunique() == 22
    keys = set(zip(long_df.unique_id, long_df.ds))
    assert set(zip(imp.unique_id, imp.ds)) <= keys
    assert (imp.bridge_end > imp.ds).all()


def _copy_pinned(dst):
    import shutil

    from gbci.config import SNAPSHOTS
    dst.mkdir(parents=True, exist_ok=True)
    for name in SNAPSHOTS.values():
        shutil.copy(REAL_RAW / name, dst / name)
    return dst


def test_load_long_reads_pinned_snapshot_not_latest(tmp_path):
    raw = _copy_pinned(tmp_path / "raw")
    (raw / "owid_breast_2099-01-01.csv").write_text("not,a,snapshot\n")
    (raw / "wb_countries_2099-01-01.json").write_text("[]")
    long_df, excl, _ = load_long("who", raw_dir=raw)
    assert long_df.unique_id.nunique() == 62 and len(excl) == 55
    (raw / "eurostat_breast_2099-01-01.json").write_text("{}")
    assert load_long("eurostat", raw_dir=raw)[0].unique_id.nunique() > 0


def test_load_long_missing_pinned_snapshot(tmp_path):
    with pytest.raises(FileNotFoundError, match="owid_breast_2026-11-27.csv"):
        load_long("who", raw_dir=tmp_path)


def test_fetch_refuses_to_overwrite(tmp_path, monkeypatch):
    import gbci.data as D
    from gbci.sources import fetch_eurostat
    monkeypatch.setattr(D, "_download", lambda url: b"new")
    monkeypatch.setattr("gbci.sources._download", lambda url: b"new")
    p = D.fetch_owid_snapshot(tmp_path, "2030-01-01")
    assert p.read_bytes() == b"new"
    p.write_bytes(b"old")
    with pytest.raises(FileExistsError):
        D.fetch_owid_snapshot(tmp_path, "2030-01-01")
    assert p.read_bytes() == b"old"
    e = tmp_path / "eu.json"
    e.write_bytes(b"old")
    with pytest.raises(FileExistsError):
        fetch_eurostat(e)
    assert e.read_bytes() == b"old"


def test_load_long_who_nofill():
    long_df, excl, imp = load_long("who", raw_dir=REAL_RAW, max_gap_fill=0)
    assert imp.empty
    full = load_long("who", raw_dir=REAL_RAW)[0]
    assert long_df.unique_id.nunique() == 49 and len(excl) == 68
    # Belize's filled run contains a zero rate (excluded); without filling its last run is clean
    assert set(long_df.unique_id) - set(full.unique_id) == {"BLZ"}
    assert len(set(full.unique_id) - set(long_df.unique_id)) == 14


def test_eurostat_status_counts(tmp_path):
    from gbci.sources import eurostat_status_counts
    geos = ["DE", "DE1", "EL"]
    payload = {
        "id": ["geo", "time"], "size": [3, 2],
        "dimension": {
            "geo": {"category": {"index": {g: i for i, g in enumerate(geos)}}},
            "time": {"category": {"index": {"2000": 0, "2001": 1}}},
        },
        "value": {str(i): 1.0 for i in range(6)},
        "status": {"0": "p", "2": "p", "3": "d", "4": "p"},  # DE 2000, DE1 2000, DE1 2001, EL 2000
    }
    path = tmp_path / "eu.json"
    path.write_text(json.dumps(payload))
    wb = tmp_path / "wb.json"
    wb.write_text(json.dumps([{}, [{"id": "DEU", "iso2Code": "DE", "name": "Germany"}]]))
    c = eurostat_status_counts(path, wb)
    assert c == {"all": {"p": 3, "d": 1}, "countries": {"p": 2}}


def test_eurostat_snapshot_provisional_flags():
    from gbci.sources import eurostat_status_counts
    c = eurostat_status_counts(REAL_RAW / "eurostat_breast_2026-11-27.json", REAL_WB)
    assert c["all"].get("p") == 5 and c["countries"].get("p", 0) == 0
