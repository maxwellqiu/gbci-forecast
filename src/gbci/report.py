"""Figures F1-F9 from the stage outputs. Missing inputs skip a figure, never crash."""
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from gbci.config import (  # noqa: E402
    ANNUAL_REDUCTION, BASELINE_YEAR, CANDIDATES, CHECKPOINTS, DatasetProfile,
)
from gbci.crossval import assessment_agreement  # noqa: E402

DPI = 300
SAMPLE = ("USA", "GBR", "JPN", "KOR", "BRA", "MEX", "DEU", "FRA", "ITA", "ESP", "POL", "AUS")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"
# Fixed model -> colour mapping (colour follows the model in every figure).
MODEL_COLORS = {
    "linear": "#257de0", "naive": "#f47230", "drift": "#00b894", "ets": "#f2a600",
    "arima": "#ee7fac", "lgbm_id": "#008a17", "lgbm_noid": "#6a4ce2", "ensemble": "#ec4647",
    "mlp": "#555555", "bayes": "#8c4a1c",
}
INCOME_ORDER = ["Low income", "Lower middle income", "Upper middle income", "High income"]
# Ordered, clearly distinct hues (red -> orange -> teal -> navy) that stay apart in lightness.
INCOME_COLORS = dict(zip(INCOME_ORDER, ["#d7191c", "#fdae61", "#2ca5a0", "#1f2f78"]))
UNCLASSIFIED = "#9c9c9c"
RATE_LABEL = "Deaths per 100,000 women\n(age-standardised)"

# PLOS ONE figure rules: Arial (Liberation Sans is metric-compatible), text 8-12 pt,
# width at most 7.5 in and height at most 8.75 in at 300 dpi.
MAX_WIDTH_IN, MAX_HEIGHT_IN = 7.5, 8.75
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
})


def _read(path: Path, **kw) -> pd.DataFrame | None:
    return pd.read_csv(path, **kw) if path.exists() else None


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def _sample(codes, n: int) -> list[str]:
    codes = sorted(set(codes))
    pick = [c for c in SAMPLE if c in codes]
    pick += [c for c in codes if c not in pick]
    return pick[:n]


def _grid(n: int, ncol: int, w: float = 1.8, h: float = 1.7):
    nrow = math.ceil(n / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(w * ncol, h * nrow), squeeze=False)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    return fig, axes.flat


def _selection(out: Path) -> dict:
    p = out / "selection.json"
    return json.loads(p.read_text()) if p.exists() else {}


def _model_line(ax, m, x, y, best):
    ax.plot(x, y, color=MODEL_COLORS.get(m, UNCLASSIFIED), lw=2.4 if m == best else 1.2,
            zorder=3 if m == best else 2,
            ls="--" if m == "mlp" else "-", marker="o", ms=2.5, label=m + (" (selected)" if m == best else ""))


def fig_trajectories(out: Path, long_df: pd.DataFrame, proj: pd.DataFrame | None, model: str | None):
    """F1: observed history (and the selected model's median projection) for sample countries."""
    codes = _sample(long_df.unique_id, 8)
    fig, axes = _grid(len(codes), 4)
    for ax, c in zip(axes, codes):
        g = long_df[long_df.unique_id == c].sort_values("ds")
        ax.plot(g.ds, np.exp(g.y), color=INK, lw=1.2)
        if proj is not None and c in set(proj.unique_id):
            f = proj[proj.unique_id == c].sort_values("ds")
            last = g.iloc[[-1]]
            ax.plot(np.r_[last.ds, f.ds], np.exp(np.r_[last.y, f.y_hat]), color=BLUE, lw=1.4, ls="--")
        ax.set_title(c, loc="left")
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel(RATE_LABEL)
    handles = [Line2D([], [], color=INK, lw=1.2, label="observed")]
    if proj is not None:
        handles.append(Line2D([], [], color=BLUE, lw=1.4, ls="--", label=f"{model} median projection"))
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("Female breast-cancer mortality, sample countries", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return _save(fig, out / "figures" / "F1_trajectories.png")


def fig_mase_by_h(out: Path, scores: pd.DataFrame, best: str | None):
    """F2: mean MASE by forecast horizon, one line per candidate."""
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    for m in [m for m in CANDIDATES if m in set(scores.model)]:
        g = scores[scores.model == m].sort_values("h")
        _model_line(ax, m, g.h, g.mase, best)
    ax.set_xlabel("Forecast horizon h (years)")
    ax.set_ylabel("Mean MASE (rate scale)")
    ax.set_xticks(sorted(scores.h.unique()))
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    ax.set_title("Backtest accuracy by horizon (lower is better)", loc="left")
    fig.tight_layout()
    return _save(fig, out / "figures" / "F2_mase_by_h.png")


def fig_coverage(out: Path, scores: pd.DataFrame, best: str | None):
    """F3: empirical coverage of the 80% and 95% intervals by horizon."""
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 3.2), sharey=True)
    models = [m for m in CANDIDATES if m in set(scores.model)]
    for ax, lv in zip(axes, (80, 95)):
        for m in models:
            g = scores[scores.model == m].sort_values("h")
            _model_line(ax, m, g.h, g[f"cov{lv}"], best)
        ax.axhline(lv / 100, color=INK, lw=0.9, ls=":")
        ax.set_title(f"{lv}% interval", loc="left")
        ax.set_xlabel("Forecast horizon h (years)")
        ax.set_xticks(sorted(scores.h.unique()))
    axes[0].set_ylabel("Empirical coverage")
    axes[0].set_ylim(0, 1.02)
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    fig.suptitle("Backtest interval calibration (dotted line = nominal level)", x=0.01, ha="left")
    fig.tight_layout()
    return _save(fig, out / "figures" / "F3_coverage.png")


def fig_prob_by_group(out: Path, main: pd.DataFrame, groups: pd.DataFrame, year: int):
    """F4: per-country p_on_track at ``year``, by World Bank region, coloured by income group."""
    d = main[main.year == year].merge(groups, left_on="unique_id", right_on="code", how="left")
    d[["region", "income"]] = d[["region", "income"]].fillna("Unclassified")
    order = (d.groupby("region").p_on_track.median().sort_values().index.tolist())
    fig, ax = plt.subplots(figsize=(6.5, 0.55 * len(order) + 1.4))
    rng = np.random.default_rng(42)
    for i, reg in enumerate(order):
        g = d[d.region == reg]
        jitter = rng.uniform(-0.18, 0.18, len(g))
        cols = [INCOME_COLORS.get(v, UNCLASSIFIED) for v in g.income]
        ax.scatter(g.p_on_track, i + jitter, s=22, c=cols, edgecolors="white", linewidths=0.6, zorder=3)
        ax.plot([g.p_on_track.median()] * 2, [i - 0.3, i + 0.3], color=INK, lw=1.2, zorder=4)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([f"{r} (n={int((d.region == r).sum())})" for r in order])
    ax.axvline(0.5, color=INK2, lw=0.8, ls=":")
    ax.set_xlim(-0.03, 1.03)
    ax.set_xlabel(f"Probability of meeting the GBCI target by {year}")
    ax.grid(axis="y", visible=False)
    present = [k for k in [*INCOME_ORDER, "Unclassified"] if k in set(d.income)]
    handles = [Line2D([], [], marker="o", ls="", color=INCOME_COLORS.get(k, UNCLASSIFIED), ms=5, label=k)
               for k in present]
    handles.append(Line2D([], [], color=INK, lw=1.2, label="region median"))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    ax.set_title(f"On-track probability by region, {year} ({d.model.iloc[0]})", loc="left")
    fig.tight_layout()
    return _save(fig, out / "figures" / "F4_prob_by_group.png")


def fig_fan_charts(out: Path, long_df: pd.DataFrame, proj: pd.DataFrame, main: pd.DataFrame):
    """F5: fan charts (80/95% bands) for six countries with the GBCI target path."""
    codes = _sample(set(proj.unique_id) & set(main.unique_id), 6)
    fig, axes = _grid(len(codes), 3, w=2.4, h=2.1)
    step = math.log(1 - ANNUAL_REDUCTION)
    for ax, c in zip(axes, codes):
        g = long_df[(long_df.unique_id == c) & (long_df.ds >= 1990)].sort_values("ds")
        f = proj[proj.unique_id == c].sort_values("ds")
        a = main[main.unique_id == c]
        ax.fill_between(f.ds, np.exp(f.lo95), np.exp(f.hi95), color=BLUE, alpha=0.15, lw=0)
        ax.fill_between(f.ds, np.exp(f.lo80), np.exp(f.hi80), color=BLUE, alpha=0.30, lw=0)
        last = g.iloc[[-1]]
        ax.plot(np.r_[last.ds, f.ds], np.exp(np.r_[last.y, f.y_hat]), color=BLUE, lw=1.4)
        ax.plot(g.ds, np.exp(g.y), color=INK, lw=1.2)
        base = float(a.baseline_rate.iloc[0])
        yrs = np.arange(BASELINE_YEAR, max(CHECKPOINTS) + 1)
        ax.plot(yrs, base * np.exp((yrs - BASELINE_YEAR) * step), color=ORANGE, lw=1.1, ls="--")
        ax.plot(a.year, a.target_rate, "o", color=ORANGE, ms=4, mec="white", mew=0.6)
        p40 = a[a.year == max(CHECKPOINTS)].p_on_track
        ax.set_title(f"{c}   p({max(CHECKPOINTS)}) = {float(p40.iloc[0]):.2f}" if len(p40) else c, loc="left")
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel(RATE_LABEL)
    handles = [Line2D([], [], color=INK, lw=1.2, label="observed"),
               Line2D([], [], color=BLUE, lw=1.4, label=f"{main.model.iloc[0]} median"),
               plt.Rectangle((0, 0), 1, 1, color=BLUE, alpha=0.30, lw=0, label="80% interval"),
               plt.Rectangle((0, 0), 1, 1, color=BLUE, alpha=0.15, lw=0, label="95% interval"),
               Line2D([], [], color=ORANGE, lw=1.1, ls="--", marker="o", ms=4, label="GBCI target path")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return _save(fig, out / "figures" / "F5_fan_charts.png")


SENSITIVITY_LABELS = {
    "pre2020": "Fit on pre-2020 data only",
    "covid_interp": "2020-21 interpolated (2019-2022)",
    "nofill": "No gap filling",
}


def sensitivity_panels(t3: dict, second: str) -> list[tuple[str, pd.DataFrame]]:
    """(label, table) for every sensitivity analysis whose T3 table exists, in fixed order."""
    labels = {"second_best": f"Second-best model ({second})", **SENSITIVITY_LABELS}
    return [(labels[k], t3[k]) for k in ("second_best", "pre2020", "covid_interp", "nofill")
            if t3.get(k) is not None]


def panel_title(label: str, agree: dict) -> str:
    k = agree["kappa"]
    kappa = "kappa n/a" if k is None or not np.isfinite(k) else f"kappa = {k:.2f}"
    frac = agree["frac_same_class"]
    same = "n/a" if frac is None or not np.isfinite(frac) else f"{frac:.0%}"
    return f"{label}\n{agree['n_countries']} countries, same call {same}, {kappa}"


def fig_sensitivity(out: Path, main: pd.DataFrame, others: list[tuple[str, pd.DataFrame]],
                    year: int):
    """F6: p_on_track at ``year``, main assessment against each sensitivity analysis."""
    ncol = min(len(others), 2)
    fig, axes = _grid(len(others), ncol, w=3.3, h=3.4)
    m = main[main.year == year].set_index("unique_id").p_on_track
    for ax, (label, df) in zip(axes, others):
        o = df[df.year == year].set_index("unique_id").p_on_track
        j = pd.concat([m.rename("main"), o.rename("alt")], axis=1, join="inner").dropna()
        ax.plot([0, 1], [0, 1], color=INK2, lw=0.8, ls=":")
        ax.axhline(0.5, color=GRID, lw=0.8)
        ax.axvline(0.5, color=GRID, lw=0.8)
        ax.scatter(j.main, j.alt, s=18, color=BLUE, edgecolors="white", linewidths=0.6, zorder=3)
        far = j[(j.main - j.alt).abs() > 0.3].sort_values("alt")
        for k, (c, r) in enumerate(far.iterrows()):  # alternate sides so close neighbours don't overlap
            ax.annotate(c, (r.main, r.alt), xytext=(4 if k % 2 == 0 else -4, 2),
                        ha="left" if k % 2 == 0 else "right", textcoords="offset points",
                        fontsize=7, color=INK2)
        ax.set_title(panel_title(label, assessment_agreement(main, df, year=year)), loc="left")
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.03, 1.03)
        ax.set_aspect("equal")
        ax.set_xlabel(f"Main: p(on track, {year})")
        ax.set_ylabel(f"Alternative: p(on track, {year})")
    fig.suptitle(f"Sensitivity of the {year} on-track probability (call: p >= 0.5)",
                 x=0.01, ha="left")
    fig.tight_layout()
    return _save(fig, out / "figures" / "F6_sensitivity.png")


def make_report(out: Path, profile: DatasetProfile) -> tuple[list[Path], list[str]]:
    """Write every figure whose inputs exist; return (written paths, skipped notes)."""
    out = Path(out)
    tables = out / "tables"
    read = dict(dtype={"unique_id": str})
    long_df = _read(out / "clean_long.csv", **read)
    scores = _read(tables / "scores_by_h.csv")
    proj = _read(out / "projection_main.csv", **read)
    t3 = {k: _read(tables / f"T3_assessment_{k}.csv", **read)
          for k in ("main", "second_best", "pre2020", "covid_interp", "nofill")}
    groups = _read(out / "groups.csv")
    if groups is None:
        groups = pd.DataFrame(columns=["code", "region", "income"])
    sel = _selection(out)
    best = sel.get("best")
    year = max(CHECKPOINTS)
    written, skipped = [], []

    def attempt(name, needs, fn):
        if any(x is None for x in needs):
            skipped.append(name)
            print(f"  {name}: skipped (inputs missing for {profile.name})")
        else:
            written.append(fn())

    # F1 plots projection_main.csv and is labelled with the model in it: the main model (the
    # takeover winner, if any), or the pre-registered best when the project stage fell back to
    # it (bayes not in the model set). F2/F3 highlight the pre-registered selection (best).
    proj_models = set(proj.model.dropna()) if proj is not None and "model" in proj else set()
    main_model = (proj_models.pop() if len(proj_models) == 1
                  else sel.get("main_model", best))
    attempt("F1", [long_df], lambda: fig_trajectories(out, long_df, proj, main_model))
    attempt("F2", [scores], lambda: fig_mase_by_h(out, scores, best))
    attempt("F3", [scores], lambda: fig_coverage(out, scores, best))
    attempt("F4", [t3["main"]], lambda: fig_prob_by_group(out, t3["main"], groups, year))
    attempt("F5", [long_df, proj, t3["main"]], lambda: fig_fan_charts(out, long_df, proj, t3["main"]))
    panels = sensitivity_panels(t3, sel.get("second", "?"))
    attempt("F6", [t3["main"], panels or None],
            lambda: fig_sensitivity(out, t3["main"], panels, year))
    t8 = _read(tables / "T8_required_decline.csv", **read)
    t9b = _read(tables / "T9b_retro_calibration.csv")
    f8, f9 = out / "figures" / "F8_required_vs_recent.png", out / "figures" / "F9_retro_calibration.png"
    attempt("F8", [t8], lambda: (plot_required_vs_recent(t8, groups, f8), f8)[1])
    attempt("F9", [t9b], lambda: (plot_retro_calibration(t9b, f9), f9)[1])
    return written, skipped


def plot_who_vs_gbd(a: pd.DataFrame, b: pd.DataFrame, year: int, path: Path) -> None:
    """F7: p(on track in ``year``) per country, WHO (x) against GBD (y)."""
    def pick(t):
        t = t[t.year == year].drop_duplicates("unique_id")
        return t.set_index("unique_id")["p_on_track"]

    m = pd.concat([pick(a), pick(b)], axis=1, join="inner", keys=["who", "gbd"]).dropna()
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], color=GRID, lw=1.5, zorder=1)
    ax.axhline(0.5, color=GRID, lw=0.8)
    ax.axvline(0.5, color=GRID, lw=0.8)
    ax.scatter(m.who, m.gbd, s=14, color=BLUE, alpha=0.7, zorder=2)
    ax.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.02), xlabel=f"WHO: P(on track by {year})",
           ylabel=f"GBD: P(on track by {year})", title=f"WHO vs GBD ({len(m)} countries)")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_required_vs_recent(table: pd.DataFrame, groups: pd.DataFrame, path: Path) -> None:
    """F8: per country, recent annual change (point, 95% CI) against the change required
    from the latest year to reach the 2040 target (x), grouped by region."""
    g = groups.rename(columns={"code": "unique_id"})[["unique_id", "region"]]
    t = table.merge(g, on="unique_id", how="left")
    t["region"] = t["region"].fillna("Other")
    t = t.sort_values(["region", "unique_id"]).reset_index(drop=True)
    n = len(t)
    y = np.arange(n)[::-1]
    fig, ax = plt.subplots(figsize=(6, max(3.0, 0.125 * n + 1.0)))
    ax.axvline(0, color=GRID, lw=1)
    ax.axvline(-2.5, color=INK2, lw=0.8, ls="--")
    ax.errorbar(t.recent_pct, y, xerr=[t.recent_pct - t.recent_lo, t.recent_hi - t.recent_pct],
                fmt="o", ms=3.5, color=BLUE, elinewidth=0.8, capsize=0, zorder=2)
    ax.scatter(t.req_2040_pct, y, marker="x", s=22, color="black", zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{u} ({r})" for u, r in zip(t.unique_id, t.region)], fontsize=7)
    ax.set(xlabel="Annual change in mortality rate (%)",
           title="Recent change (dot, 95% CI) vs required for 2040 (x)")
    ax.legend(handles=[Line2D([], [], marker="o", color=BLUE, ls="", label="recent (last 10 obs.)"),
                       Line2D([], [], marker="x", color="black", ls="", label="required by 2040"),
                       Line2D([], [], color=INK2, lw=0.8, ls="--", label="-2.5% target")],
              fontsize=7, loc="best", frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    _save(fig, path)


SPLIT_ORDER = ("dev", "test", "all")


def plot_retro_calibration(table: pd.DataFrame, path: Path) -> None:
    """F9: retrospective GBCI check calibration (T9b), one panel per origin split: mean
    predicted probability against the observed share on track, per model and probability
    bin; point area grows with the number of samples in the bin."""
    t = table.dropna(subset=["mean_p", "frac_pos"])
    t = t[t.n > 0]
    present = list(dict.fromkeys(table["split"])) if "split" in table.columns else ["all"]
    splits = [x for x in SPLIT_ORDER if x in present] + [x for x in present if x not in SPLIT_ORDER]
    fig, axes = plt.subplots(1, len(splits), figsize=(2.1 * len(splits) + 0.4, 2.6),
                             squeeze=False)
    models = list(dict.fromkeys(table.model))
    for ax, sp in zip(axes.flat, splits):
        g = t[t["split"] == sp] if "split" in t.columns else t
        ax.plot([0, 1], [0, 1], color=INK2, lw=0.8, ls=":")
        for k, m in enumerate(models):
            gm = g[g.model == m].sort_values("mean_p")
            if gm.empty:
                continue
            col = MODEL_COLORS.get(m, plt.cm.tab10(k % 10))
            ax.plot(gm.mean_p, gm.frac_pos, color=col, lw=0.8, alpha=0.6, zorder=2)
            ax.scatter(gm.mean_p, gm.frac_pos, s=6 + 1.2 * gm.n, color=col, alpha=0.8,
                       edgecolors="white", linewidths=0.6, zorder=3,
                       label=m if sp == splits[0] else None)
        ax.set(xlim=(-0.03, 1.03), ylim=(-0.03, 1.03), xlabel="Mean predicted p(on track)",
               title=f"{sp} origins")
        ax.set_aspect("equal")
    axes.flat[0].set_ylabel("Observed share on track")
    shown = [m for m in models if not t[t.model == m].empty]
    handles = [Line2D([], [], marker="o", ls="", ms=5, color=MODEL_COLORS.get(m, plt.cm.tab10(k % 10)),
                      label=m) for k, m in enumerate(models) if m in shown]
    labels = [h.get_label() for h in handles]
    if handles:
        axes.flat[-1].legend(handles, labels, loc="upper left", bbox_to_anchor=(1.02, 1),
                             frameon=False, title="model (point area ~ n)")
    fig.suptitle("Retrospective GBCI check: calibration (dotted line = perfect)", x=0.01,
                 ha="left")
    fig.tight_layout()
    _save(fig, path)
