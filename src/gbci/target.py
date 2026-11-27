"""GBCI target (-2.5%/year): target ratio and on-track probability."""
import pandas as pd
from scipy.stats import norm

from gbci.config import ANNUAL_REDUCTION

_Z95 = 1.959964


def target_ratio(years: int, annual: float = ANNUAL_REDUCTION) -> float:
    return (1.0 - annual) ** years


def prob_below(mean_log, lo95_log, hi95_log, threshold_log) -> float:
    """P(rate < threshold), treating the forecast as Gaussian on the log scale (approximation)."""
    if any(pd.isna(v) for v in (mean_log, lo95_log, hi95_log)):
        return float("nan")
    sigma = (hi95_log - lo95_log) / (2 * _Z95)
    if sigma <= 0:
        return 1.0 if mean_log < threshold_log else 0.0
    return float(norm.cdf((threshold_log - mean_log) / sigma))
