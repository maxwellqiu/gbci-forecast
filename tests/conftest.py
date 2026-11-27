import numpy as np
import pandas as pd
import pytest

_SPANS = {"AAA": (1960, 2023), "BBB": (1960, 2018), "CCC": (1990, 2023), "DDD": (1985, 2022)}


@pytest.fixture
def synthetic_long() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    parts = []
    for uid, (start, end) in _SPANS.items():
        ds = np.arange(start, end + 1)
        y = 5 - 0.015 * (ds - 1960) + rng.normal(0, 0.02, len(ds))
        parts.append(pd.DataFrame({"unique_id": uid, "ds": ds, "y": y}))
    return pd.concat(parts, ignore_index=True).sort_values(["unique_id", "ds"]).reset_index(drop=True)
