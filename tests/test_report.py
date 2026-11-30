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


def _within_plos_limits(path):
    from PIL import Image

    from gbci.report import DPI, MAX_HEIGHT_IN, MAX_WIDTH_IN
    w, h = Image.open(path).size
    return w <= MAX_WIDTH_IN * DPI and h <= MAX_HEIGHT_IN * DPI


def test_figures_fit_plos_page_with_full_who_sizes(tmp_path):
    """62 countries in F8 and three splits x ten models in F9 still fit 7.5 x 8.75 in."""
    from gbci.report import plot_required_vs_recent, plot_retro_calibration
    n = 62
    ids = [f"C{i:02d}" for i in range(n)]
    t8 = pd.DataFrame({"unique_id": ids, "recent_pct": -1.0, "recent_lo": -2.0, "recent_hi": 0.0,
                       "req_2040_pct": -2.7})
    g = pd.DataFrame({"code": ids, "region": ["Middle East, North Africa, Afghanistan & Pakistan"] * n,
                      "income": "High income"})
    f8 = tmp_path / "f8.png"
    plot_required_vs_recent(t8, g, f8)
    rows = [dict(model=m, split=s, bin=b, n=50, mean_p=p, frac_pos=p)
            for m in ["linear", "naive", "drift", "ets", "arima", "lgbm_id", "lgbm_noid",
                      "ensemble", "mlp", "bayes"]
            for s in ["dev", "test", "all"] for b, p in [("lo", 0.1), ("hi", 0.7)]]
    f9 = tmp_path / "f9.png"
    plot_retro_calibration(pd.DataFrame(rows), f9)
    assert _within_plos_limits(f8)
    assert _within_plos_limits(f9)
