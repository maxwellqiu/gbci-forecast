"""Check that adding the Bayesian model left the old results unchanged (design spec 5.8).

    python scripts/check_reproduction.py OLD_DIR NEW_DIR

OLD_DIR is the pre-bayes archive (e.g. outputs_pre_bayes/), NEW_DIR the new run (e.g.
outputs/). For every dataset directory in OLD_DIR (one holding backtest_h*.csv or
selection.json), compares with NEW_DIR/<dataset>/:

  * every backtest_h*.csv: the non-bayes rows, matched on (unique_id, origin, ds, h, model);
  * tables/T1_scores.csv, and when OLD_DIR has them tables/scores_by_h.csv,
    tables/T4_hybrid.csv and tables/T5_long_h.csv, matched on (model, h);
  * tables/T2_dm.csv: rows where neither model nor reference is bayes, matched on
    (h, model, reference, loss);
  * selection.json: best and second;
  * the pre-registered GBCI assessments, when OLD_DIR has them: tables/T3_assessment_{main,
    second_best,pre2020,covid_interp,nofill}.csv, matched on (unique_id, year, model), and
    tables/T3b_sensitivity_agreement.csv, matched on (analysis, year), its "bayes" rows dropped.
    If NEW_DIR's selection.json names a main_model other than best (a takeover), the new
    run's main tables hold that model, so the old tables are compared with the pre-registered
    model's tables instead: main with T3_assessment_preregistered.csv, pre2020/covid_interp/
    nofill with T3_preregistered_<name>.csv and the agreement table with
    T3b_preregistered_agreement.csv. second_best keeps its name.

If OLD_DIR has a cross/ directory, it is compared with NEW_DIR/cross/: T6_ranks.csv matched
on (dataset, model, h), T6b_rank_agreement.csv on (ds_a, ds_b), the keys of the
pre-registered T7_who_vs_gbd.json that OLD_DIR has (keys only in NEW_DIR, such as the model
names, are not compared) and T7b_same_model.csv on (model, year), its bayes rows dropped.

Numbers must agree within an absolute tolerance of 1e-9, or 1e-6 for rows involving hybrid
or mlp (possible last-digit differences across platforms). In T2, p_t_holm also gets 1e-6
in every (h, loss) family that contains a hybrid or mlp row, since the Holm adjustment
mixes the family's p values. NaN equals NaN. A row or file present on one side only is a
difference. Prints every difference; exits 1 if there is any, 0 otherwise.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TOL = 1e-9
LOOSE_TOL = 1e-6
LOOSE_MODELS = {"hybrid", "mlp"}
EXCLUDED = "bayes"
MAX_SHOWN = 20  # differences printed per file and column
SCORE_TABLES = ("T1_scores.csv", "scores_by_h.csv", "T4_hybrid.csv", "T5_long_h.csv")
CROSS_TABLES = (("T6_ranks.csv", ["dataset", "model", "h"], ["model"]),
                ("T6b_rank_agreement.csv", ["ds_a", "ds_b"], []),
                ("T7b_same_model.csv", ["model", "year"], ["model"]))


def _tolerance(df: pd.DataFrame, model_cols) -> np.ndarray:
    loose = np.zeros(len(df), dtype=bool)
    for c in model_cols:
        loose |= df[c].isin(LOOSE_MODELS).to_numpy()
    return np.where(loose, LOOSE_TOL, TOL)


def compare_frames(old: pd.DataFrame, new: pd.DataFrame, keys: list[str], model_cols: list[str],
                   name: str, extra_loose=None) -> list[str]:
    """Differences between two tables matched on ``keys``; rows with a bayes model dropped.

    ``extra_loose(df) -> {column: bool mask}`` marks further cells that get LOOSE_TOL."""
    out = []
    old, new = (d[~d[model_cols].isin([EXCLUDED]).any(axis=1)] for d in (old, new))
    for label, d in (("old", old), ("new", new)):
        dup = d[d.duplicated(keys, keep=False)]
        if len(dup):
            out.append(f"{name}: {len(dup)} duplicate key rows in {label}, e.g. "
                       f"{tuple(dup.iloc[0][keys])}")
    if out:
        return out
    m = old.merge(new, on=keys, how="outer", suffixes=("_old", "_new"), indicator=True)
    for side, tag in (("left_only", "missing in new"), ("right_only", "not in old")):
        rows = m[m._merge == side]
        if len(rows):
            ex = ", ".join(str(tuple(r)) for r in rows[keys].head(5).itertuples(index=False))
            out.append(f"{name}: {len(rows)} rows {tag}, e.g. {ex}")
    both = m[m._merge == "both"].reset_index(drop=True)
    cols = [c for c in old.columns if c not in keys and c in new.columns]
    for c in sorted(set(old.columns) ^ set(new.columns)):
        out.append(f"{name}: column {c!r} only in {'old' if c in old.columns else 'new'}")
    tol = _tolerance(both, model_cols)
    loose = extra_loose(both) if extra_loose else {}
    for c in cols:
        a, b = both[f"{c}_old"], both[f"{c}_new"]
        if not (pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b)):
            bad = ~((a == b) | (a.isna() & b.isna()))
        else:
            a, b = a.to_numpy(float), b.to_numpy(float)
            t = np.where(loose[c], LOOSE_TOL, tol) if c in loose else tol
            with np.errstate(invalid="ignore"):
                bad = ~((np.abs(a - b) <= t) | (np.isnan(a) & np.isnan(b)))
            bad = pd.Series(bad)
        idx = np.flatnonzero(np.asarray(bad))
        if len(idx):
            out.append(f"{name}: {len(idx)} cells differ in {c!r}")
            for i in idx[:MAX_SHOWN]:
                key = tuple(both.loc[i, keys])
                out.append(f"    {key}: {c} old={both.loc[i, f'{c}_old']!r} "
                           f"new={both.loc[i, f'{c}_new']!r}")
    return out


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"unique_id": str})


def _t2_holm_loose(df: pd.DataFrame) -> dict:
    fam = df.model.isin(LOOSE_MODELS) | df.reference.isin(LOOSE_MODELS)
    loose_fams = set(zip(df.h[fam], df.loss[fam]))
    return {"p_t_holm": np.array([(h, l) in loose_fams for h, l in zip(df.h, df.loss)])}


def compare_dataset(old: Path, new: Path) -> list[str]:
    ds = old.name
    out = []

    def pair(rel: str):
        o, n = old / rel, new / rel
        if not n.exists():
            out.append(f"{ds}/{rel}: missing in {new}")
            return None
        return _read(o), _read(n)

    for o in sorted(old.glob("backtest_h*.csv")):
        p = pair(o.name)
        if p:
            out += compare_frames(*p, ["unique_id", "origin", "ds", "h", "model"], ["model"],
                                  f"{ds}/{o.name}")
    for name in SCORE_TABLES:
        if (old / "tables" / name).exists():
            p = pair(f"tables/{name}")
            if p:
                out += compare_frames(*p, ["model", "h"], ["model"], f"{ds}/tables/{name}")
    if (old / "tables" / "T2_dm.csv").exists():
        p = pair("tables/T2_dm.csv")
        if p:
            out += compare_frames(*p, ["h", "model", "reference", "loss"], ["model", "reference"],
                                  f"{ds}/tables/T2_dm.csv", extra_loose=_t2_holm_loose)
    if (old / "selection.json").exists():
        if not (new / "selection.json").exists():
            out.append(f"{ds}/selection.json: missing in {new}")
        else:
            so, sn = (json.loads((d / "selection.json").read_text()) for d in (old, new))
            for k in ("best", "second"):
                if so.get(k) != sn.get(k):
                    out.append(f"{ds}/selection.json: {k} old={so.get(k)!r} new={sn.get(k)!r}")
    for rel_old, rel_new, keys, model_cols in t3_pairs(new):
        if not (old / rel_old).exists():
            continue
        if not (new / rel_new).exists():
            out.append(f"{ds}/{rel_new}: missing in {new}")
            continue
        out += compare_frames(_read(old / rel_old), _read(new / rel_new), keys, model_cols,
                              f"{ds}/{rel_old} vs {rel_new}")
    return out


def compare_cross(old: Path, new: Path) -> list[str]:
    """Differences between two cross/ directories (T6, T6b, pre-registered T7 and T7b)."""
    out = []
    for rel, keys, model_cols in CROSS_TABLES:
        if not (old / rel).exists():
            continue
        if not (new / rel).exists():
            out.append(f"cross/{rel}: missing in {new}")
            continue
        out += compare_frames(_read(old / rel), _read(new / rel), keys, model_cols,
                              f"cross/{rel}")
    rel = "T7_who_vs_gbd.json"
    if (old / rel).exists():
        if not (new / rel).exists():
            out.append(f"cross/{rel}: missing in {new}")
        else:
            so, sn = (json.loads((d / rel).read_text()) for d in (old, new))
            for k, a in so.items():
                b = sn.get(k)
                same = (a == b if not all(isinstance(x, (int, float)) for x in (a, b)) else
                        (np.isnan(a) and np.isnan(b)) or abs(a - b) <= TOL)
                if not same:
                    out.append(f"cross/{rel}: {k} old={a!r} new={b!r}")
    return out


def takeover(new: Path) -> bool:
    """True if NEW's selection.json names a main_model other than the pre-registered best."""
    p = new / "selection.json"
    if not p.exists():
        return False
    sel = json.loads(p.read_text())
    return sel.get("main_model", sel.get("best")) != sel.get("best")


def t3_pairs(new: Path) -> list[tuple[str, str, list[str], list[str]]]:
    """(old file, new file, keys, model columns) for the pre-registered GBCI assessments."""
    t = "tables/"
    moved = takeover(new)
    pairs = [(t + "T3_assessment_main.csv",
              t + ("T3_assessment_preregistered.csv" if moved else "T3_assessment_main.csv")),
             (t + "T3_assessment_second_best.csv", t + "T3_assessment_second_best.csv")]
    for name in ("pre2020", "covid_interp", "nofill"):
        pairs.append((t + f"T3_assessment_{name}.csv",
                      t + (f"T3_preregistered_{name}.csv" if moved
                           else f"T3_assessment_{name}.csv")))
    rows = [(o, n, ["unique_id", "year", "model"], ["model"]) for o, n in pairs]
    rows.append((t + "T3b_sensitivity_agreement.csv",
                 t + ("T3b_preregistered_agreement.csv" if moved
                      else "T3b_sensitivity_agreement.csv"),
                 ["analysis", "year"], ["analysis"]))
    return rows


def dataset_dirs(root: Path) -> list[Path]:
    return sorted(d for d in root.iterdir() if d.is_dir() and (
        any(d.glob("backtest_h*.csv")) or (d / "selection.json").exists()))


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        print(__doc__.split("\n\n")[1].strip(), file=sys.stderr)
        return 2
    old_root, new_root = Path(argv[0]), Path(argv[1])
    if not old_root.is_dir() or not new_root.is_dir():
        print(f"error: {old_root} and {new_root} must both be directories", file=sys.stderr)
        return 2
    dirs = dataset_dirs(old_root)
    if not dirs:
        print(f"error: no dataset directories (backtest_h*.csv or selection.json) in {old_root}",
              file=sys.stderr)
        return 2
    diffs = []
    for d in dirs:
        found = compare_dataset(d, new_root / d.name)
        print(f"{d.name}: {'OK' if not found else f'{len(found)} difference line(s)'}")
        t3 = [f"{Path(o).name} vs {Path(n).name}" for o, n, _, _ in t3_pairs(new_root / d.name)
              if (d / o).exists()]
        if t3:
            print(f"  GBCI assessments compared: {'; '.join(t3)}")
        diffs += found
    names = [d.name for d in dirs]
    if (old_root / "cross").is_dir():
        found = compare_cross(old_root / "cross", new_root / "cross")
        print(f"cross: {'OK' if not found else f'{len(found)} difference line(s)'}")
        diffs += found
        names.append("cross")
    for line in diffs:
        print(line)
    print("reproduction check: " + ("FAILED" if diffs else "passed")
          + f" ({', '.join(names)}; tolerance {TOL:g}, {LOOSE_TOL:g} for "
          + f"{', '.join(sorted(LOOSE_MODELS))})")
    return 1 if diffs else 0


if __name__ == "__main__":
    sys.exit(main())
