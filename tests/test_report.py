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


def test_plot_required_vs_recent_writes_png(tmp_path):
    from gbci.report import plot_required_vs_recent
    t = pd.DataFrame({"unique_id": ["A", "B"], "recent_pct": [-2.0, -0.5], "recent_lo": [-3.0, -1.0],
                      "recent_hi": [-1.0, 0.0], "req_2040_pct": [-1.0, -4.0]})
    g = pd.DataFrame({"code": ["A", "B"], "region": ["X", "Y"], "income": ["High", "High"]})
    p = tmp_path / "f.png"
    plot_required_vs_recent(t, g, p)
    assert p.exists() and p.stat().st_size > 0


def test_plot_retro_calibration_writes_png(tmp_path):
    from gbci.report import plot_retro_calibration
    t = pd.DataFrame({"model": ["a", "a", "bayes", "bayes"], "split": "all",
                      "bin": ["[0.0, 0.1]", "(0.5, 1.0]"] * 2, "n": [10, 3, 8, 0],
                      "mean_p": [0.05, 0.7, 0.04, np.nan], "frac_pos": [0.1, 0.6, 0.0, np.nan]})
    p = tmp_path / "f9.png"
    plot_retro_calibration(t, p)
    assert p.exists() and p.stat().st_size > 0
