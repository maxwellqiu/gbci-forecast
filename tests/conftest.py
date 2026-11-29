import numpy as np
import pandas as pd
import pytest

_SPANS = {"AAA": (1960, 2023), "BBB": (1960, 2018), "CCC": (1990, 2023), "DDD": (1985, 2022)}


def make_synthetic_long() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    parts = []
    for uid, (start, end) in _SPANS.items():
        ds = np.arange(start, end + 1)
        y = 5 - 0.015 * (ds - 1960) + rng.normal(0, 0.02, len(ds))
        parts.append(pd.DataFrame({"unique_id": uid, "ds": ds, "y": y}))
    return pd.concat(parts, ignore_index=True).sort_values(["unique_id", "ds"]).reset_index(drop=True)


@pytest.fixture
def synthetic_long() -> pd.DataFrame:
    return make_synthetic_long()


@pytest.fixture(scope="module")
def synthetic_long_module() -> pd.DataFrame:
    return make_synthetic_long()


@pytest.fixture
def make_stub():
    """Factory for stub forecasters: linear drift in log with fixed-width bounds."""
    def factory(slope=0.0, width=0.001, calls=None, nan_bounds=False):
        def f(train, h):
            if calls is not None:
                calls.append((train.groupby("unique_id").ds.max().to_dict(), h))
            rows = []
            for uid, g in train.groupby("unique_id"):
                last = g.sort_values("ds")
                ld, ly = int(last.ds.iloc[-1]), float(last.y.iloc[-1])
                for k in range(1, h + 1):
                    m = ly + slope * k
                    rows.append(dict(
                        unique_id=uid, ds=ld + k, model="stub", y_hat=m,
                        lo80=np.nan if nan_bounds else m - width,
                        hi80=np.nan if nan_bounds else m + width,
                        lo95=np.nan if nan_bounds else m - width,
                        hi95=np.nan if nan_bounds else m + width))
            return pd.DataFrame(rows)
        return f
    return factory
