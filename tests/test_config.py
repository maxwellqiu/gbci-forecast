from gbci import config as c


def test_constants():
    assert c.ORIGINS[-1] + c.HORIZON <= 2023
    assert c.LONG_ORIGINS[-1] + c.LONG_HORIZON <= 2019
    assert set(c.ENSEMBLE_MEMBERS) <= set(c.CANDIDATES)
    assert "hybrid" not in c.CANDIDATES


def test_snapshots_pinned():
    from gbci.config import DATA_RAW, SNAPSHOTS
    assert SNAPSHOTS == {"owid": "owid_breast_2026-11-27.csv",
                         "wb": "wb_countries_2026-11-27.json",
                         "eurostat": "eurostat_breast_2026-11-27.json"}
    for name in SNAPSHOTS.values():
        assert (DATA_RAW / name).exists(), name
