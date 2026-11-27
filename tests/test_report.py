import numpy as np
import pandas as pd

from gbci.report import panel_title, sensitivity_panels


def test_panel_title_reports_kappa():
    t = panel_title("Pre-2020 data only", dict(n_countries=62, frac_same_class=0.968, kappa=0.0))
    assert "62 countries" in t and "97%" in t and "kappa = 0.00" in t
    assert "kappa n/a" in panel_title("x", dict(n_countries=0, frac_same_class=np.nan, kappa=np.nan))


def test_sensitivity_panels_order_and_skip():
    t = pd.DataFrame({"unique_id": ["A"], "year": [2040], "p_on_track": [0.5]})
    t3 = {"main": t, "second_best": t, "pre2020": t, "covid_interp": None, "nofill": t}
    panels = sensitivity_panels(t3, second="arima")
    assert [k for k, _ in panels] == ["Second-best model (arima)", "Fit on pre-2020 data only",
                                      "No gap filling"]


def test_income_colours_distinct():
    from matplotlib.colors import to_rgb

    from gbci.report import INCOME_COLORS, INCOME_ORDER
    rgb = [np.array(to_rgb(INCOME_COLORS[k])) for k in INCOME_ORDER]
    for i in range(len(rgb)):
        for j in range(i + 1, len(rgb)):
            assert np.abs(rgb[i] - rgb[j]).max() > 0.35, (INCOME_ORDER[i], INCOME_ORDER[j])
