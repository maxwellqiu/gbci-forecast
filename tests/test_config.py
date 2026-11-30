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


def test_bayes_settings_fast(monkeypatch):
    monkeypatch.delenv("GBCI_BAYES_FAST", raising=False)
    assert c.bayes_settings() == c.BAYES and c.bayes_settings() is not c.BAYES
    monkeypatch.setenv("GBCI_BAYES_FAST", "1")
    s = c.bayes_settings()
    assert (s["num_warmup"], s["num_samples"], s["num_chains"]) == (100, 100, 1)
    assert s["window"] == c.BAYES["window"] and c.BAYES["num_chains"] == 4  # BAYES untouched


def test_registry_bayes_uses_settings(monkeypatch):
    from gbci.models.registry import get_forecaster
    monkeypatch.setenv("GBCI_BAYES_FAST", "1")
    import pandas as pd
    f = get_forecaster("bayes", groups=pd.Series({"A": "r"}))
    assert f.keywords["num_warmup"] == 100 and f.keywords["num_chains"] == 1
