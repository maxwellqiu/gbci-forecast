"""Pipeline constants.

The selection rule and its constants were fixed in advance in the repository (commit
89179f8) before any projection was run; do not tune them after seeing results.
"""
import os
from dataclasses import dataclass
from pathlib import Path

OWID_URL = (
    "https://ourworldindata.org/grapher/breast-cancer-death-rate-in-women.csv"
    "?v=1&csvType=full&useColumnShortNames=false"
)
USER_AGENT = "Research data fetch/1.0"

# Country eligibility
MIN_YEARS = 30
MIN_LAST_YEAR = 2018
MAX_GAP_FILL = 2  # internal gaps of at most this many years are interpolated

# Rolling-origin backtest
MIN_TRAIN = 20
HORIZON = 10
ORIGINS = (2004, 2006, 2008, 2010, 2012)
LONG_HORIZON = 15
LONG_ORIGINS = (1998, 2001, 2004)
LONG_MIN_YEARS = 50
LEVELS = (80, 95)

# WHO GBCI target
BASELINE_YEAR = 2020
CHECKPOINTS = (2030, 2040)
ANNUAL_REDUCTION = 0.025

# Model selection
SELECTION_H = 10
SELECTION_TOL = 0.05
ENSEMBLE_MEMBERS = ("drift", "ets", "arima", "lgbm_id")
CANDIDATES = (
    "linear", "naive", "drift", "ets", "arima", "lgbm_id", "lgbm_noid", "ensemble", "mlp",
)

SEED = 42

# Hierarchical Bayesian model (models/bayes.py). Frozen at git tag `bayes-frozen`: chosen on
# the dev origins only (docs/bayes-dev-log.md); the takeover rule is judged on test origins only.
DEV_ORIGINS = (2004, 2006)
TEST_ORIGINS = (2008, 2010, 2012)
TAKEOVER_TOL = 0.05
BAYES = dict(window=20, num_warmup=1000, num_samples=2000, num_chains=4, rhat_max=1.01,
             target_accept_prob=0.95, max_tree_depth=10, dense_mass=False)
# GBCI_BAYES_FAST=1 (tests and CI only): short single-chain fits.
BAYES_FAST = dict(num_warmup=100, num_samples=100, num_chains=1)


def bayes_settings() -> dict:
    """A copy of ``BAYES``, with ``BAYES_FAST`` applied when env ``GBCI_BAYES_FAST=1``."""
    s = dict(BAYES)
    if os.environ.get("GBCI_BAYES_FAST") == "1":
        s.update(BAYES_FAST)
    return s

DATA_RAW = Path("data/raw")
OUTPUTS = Path("outputs")

# Pinned raw snapshots under DATA_RAW. Loaders read exactly these files; `--refresh`
# writes new dated files next to them, which are used only after this mapping is edited.
SNAPSHOTS = {
    "owid": "owid_breast_2026-11-27.csv",
    "wb": "wb_countries_2026-11-27.json",
    "eurostat": "eurostat_breast_2026-11-27.json",
}


@dataclass(frozen=True)
class DatasetProfile:
    name: str
    min_years: int
    min_last_year: int
    origins: tuple[int, ...]
    horizon: int
    min_train: int
    long_horizon: int | None
    long_origins: tuple[int, ...] | None
    long_min_years: int | None
    conformal_h_cal: int
    conformal_min_fit: int
    project: bool
    exclude_models: tuple[str, ...]
    lgbm_lags: tuple[int, ...] = (1, 2, 3, 4, 5)
    takeover: bool = False


PROFILES = {
    "who": DatasetProfile(
        "who", MIN_YEARS, MIN_LAST_YEAR, ORIGINS, HORIZON, MIN_TRAIN,
        LONG_HORIZON, LONG_ORIGINS, LONG_MIN_YEARS, 10, 15, True, (), takeover=True,
    ),
    "gbd": DatasetProfile(
        "gbd", 30, 2018, (2009, 2010, 2011, 2012, 2013), 10, 20,
        None, None, None, 10, 10, True, (),
    ),
    "eurostat": DatasetProfile(
        "eurostat", 12, 2020, (2018, 2019, 2020), 3, 8,
        None, None, None, 3, 5, False, ("hybrid", "mlp"),
        lgbm_lags=(1, 2),  # 8-year series at origin 2018 leave 5 points after the conformal hold-out
    ),
}

# Global conformal intervals: minimum number of series with enough history
CONFORMAL_MIN_SERIES = 3
