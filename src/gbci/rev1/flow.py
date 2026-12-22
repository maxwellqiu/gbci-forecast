"""Revision 1 (R2): study flow chart, Fig 1.

    python -m gbci.rev1.flow   ->  outputs/rev1/figures/F0_flow.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

OUT = Path("outputs/rev1/figures")
INK, GREY = "#222222", "#666666"
FILL = {"data": "#eeeeee", "s1": "#dbe9f6", "s2": "#fde5cc", "out": "#e3f1dd", "rev": "#ece2f3"}


def _box(ax, x, y, w, h, text, kind, bold_first=True, size=7.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012",
                                fc=FILL[kind], ec=GREY, lw=0.7))
    lines = text.split("\n")
    k = 8.2 / ax.figure.get_figheight()  # offsets were tuned for an 8.2-inch-high figure
    ax.text(x + 0.012, y + h - 0.012 * k, lines[0], ha="left", va="top", fontsize=size,
            fontweight="bold" if bold_first else "normal", color=INK)
    if len(lines) > 1:
        ax.text(x + 0.012, y + h - 0.034 * k, "\n".join(lines[1:]), ha="left", va="top",
                fontsize=size - 0.6, color=INK, linespacing=1.35)


def _arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=GREY, lw=0.8, shrinkA=0, shrinkB=0))


def draw(path: Path = OUT / "F0_flow.png") -> Path:
    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"]})
    fig = plt.figure(figsize=(7.5, 5.6), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    L, R, W = 0.03, 0.515, 0.455  # left column, right column, column width

    _box(ax, L, 0.87, 0.94, 0.122,
         "Data\n"
         "Main: WHO Mortality Database (via Our World in Data), female age-standardised breast-cancer\n"
         "death rates, 1950–2024. 117 candidate national series → 62 countries (≥ 30 contiguous years,\n"
         "last year ≥ 2018, no zero rate; gaps ≤ 2 years filled). Validation: GBD 2023 (201), Eurostat (33).",
         "data")

    ax.text(L, 0.852, "Stage 1: pre-specified, blind (commit 89179f8)", fontsize=8,
            fontweight="bold", color=INK, va="top")
    ax.text(R, 0.852, "Stage 2: pre-committed, not blind (tag bayes-frozen)", fontsize=8,
            fontweight="bold", color=INK, va="top")

    _box(ax, L, 0.705, W, 0.12,
         "Nine candidate methods\nLinear trend, random walk, drift, ETS, ARIMA,\n"
         "LightGBM with / without country ID, MLP,\nequal-weight ensemble (hybrid: not a candidate)", "s1")
    _box(ax, L, 0.555, W, 0.12,
         "Rolling-origin backtest\nOrigins 2004, 2006, 2008, 2010, 2012;\n"
         "horizons 1–10 years; same cells for all models;\nMASE, interval coverage, DM-type tests", "s1")
    _box(ax, L, 0.43, W, 0.1,
         "Selection rule (fixed in advance)\nLowest MASE at h = 10; within 5%, 95% coverage\n"
         "closest to 0.95 → ensemble selected", "s1")

    _box(ax, R, 0.705, W, 0.12,
         "Proposed model (after stage 1 was seen)\nHierarchical Bayesian damped local linear trend,\n"
         "partial pooling of slopes within regions,\nlast W = 20 years per country", "s2")
    _box(ax, R, 0.555, W, 0.12,
         "Develop on origins 2004, 2006 only; then freeze\nWindow, priors and sampler tuned on the two\n"
         "development origins; code, settings and\ntakeover rule committed before any test fit", "s2")
    _box(ax, R, 0.43, W, 0.1,
         "Takeover rule on test origins 2008, 2010, 2012\nMASE ≤ 1.05 × ensemble, 95% coverage and\n"
         "retrospective Brier no worse → met: main model", "s2")
    for x in (L, R):
        _arrow(ax, x + W / 2, 0.705, x + W / 2, 0.675)
        _arrow(ax, x + W / 2, 0.555, x + W / 2, 0.53)
    _arrow(ax, L + W, 0.48, R, 0.48)

    _box(ax, L, 0.245, 0.94, 0.16,
         "Outputs (main model; ensemble and other models as sensitivity analyses)\n"
         "• Accuracy: 10-year MASE and 95% coverage on the test origins (primary outcome)\n"
         "• Probability of being on track for the GBCI path in 2030 and 2040, by country\n"
         "• Annual decline required from the latest data year against the recent decline\n"
         "• Retrospective check: past on-track probabilities against outcomes 10 years later",
         "out", size=7.4)
    _arrow(ax, L + W / 2, 0.43, L + W / 2, 0.405)
    _arrow(ax, R + W / 2, 0.43, R + W / 2, 0.405)

    _box(ax, L, 0.015, 0.94, 0.205,
         "Revision-stage analyses (requested by reviewers; frozen code and rules unchanged)\n"
         "• Refits of every backtest and projection fit under a stricter convergence criterion,\n"
         "   with a fixed three-level escalation of sampler settings\n"
         "• Comparators refitted on the same 20-year window; full assessment repeated with W = 30\n"
         "• Tests against ETS and the ensemble on the test origins only\n"
         "• AUC and Brier-score decomposition of the retrospective check; bootstrap intervals\n"
         "• WHO data-quality indicators for all 62 countries",
         "rev", size=7.4)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


if __name__ == "__main__":
    print(draw())
