"""Pipeline constants. Values are pre-registered; do not tune after seeing results."""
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
    "linear", "naive", "drift", "ets", "arima", "lgbm_id", "lgbm_noid", "ensemble",
)

SEED = 42
DATA_RAW = Path("data/raw")
OUTPUTS = Path("outputs")
