"""Revision 1, plan §11 Q31: bootstrap accuracy table matches the frozen scorer."""
import numpy as np
import pandas as pd
import pytest

from gbci.evaluate import score
from gbci.rev1.accuracy import boot_scores


def _bt(seed=0, n=12):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        for o in (2004, 2008):
            for h in (1, 2, 3):
                y = rng.normal(3, .2)
                for m, b in (("a", .05), ("b", .15)):
                    yh = y + rng.normal(0, b)
                    rows.append((f"c{i}", o, o + h, h, m, yh, yh - .1, yh + .1, yh - .2, yh + .2, y))
    bt = pd.DataFrame(rows, columns="unique_id origin ds h model y_hat lo80 hi80 lo95 hi95 y".split())
    sc = pd.DataFrame([(f"c{i}", o, rng.uniform(.5, 2)) for i in range(n) for o in (2004, 2008)],
                      columns=["unique_id", "origin", "scale"])
    return bt, sc


def test_point_estimates_equal_frozen_score():
    bt, sc = _bt()
    b = boot_scores(bt, sc, ["a", "b"], n_boot=50).set_index(["model", "h"])
    f = score(bt, sc, ["a", "b"]).set_index(["model", "h"])
    for k in ("mae", "rmse", "mase", "cov80", "cov95"):
        assert np.allclose(b[k], f.loc[b.index, k]), k


def test_intervals_bracket_point_and_are_seeded():
    bt, sc = _bt(1)
    b1 = boot_scores(bt, sc, ["a", "b"], n_boot=300, seed=7)
    b2 = boot_scores(bt, sc, ["a", "b"], n_boot=300, seed=7)
    pd.testing.assert_frame_equal(b1, b2)
    for k in ("mae", "rmse", "mase"):
        assert (b1[f"{k}_lo"] <= b1[k]).all() and (b1[k] <= b1[f"{k}_hi"]).all()
        assert (b1[f"{k}_hi"] > b1[f"{k}_lo"]).all()
