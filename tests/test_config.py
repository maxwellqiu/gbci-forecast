from gbci import config as c


def test_constants():
    assert c.ORIGINS[-1] + c.HORIZON <= 2023
    assert c.LONG_ORIGINS[-1] + c.LONG_HORIZON <= 2019
    assert set(c.ENSEMBLE_MEMBERS) <= set(c.CANDIDATES)
    assert "hybrid" not in c.CANDIDATES
