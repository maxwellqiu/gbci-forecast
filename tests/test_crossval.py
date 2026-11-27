import json

import numpy as np
import pandas as pd
import pytest

from gbci.crossval import assessment_agreement, rank_agreement, rank_table
from gbci.pipeline import main

CANDS = ("naive", "drift", "ets")


def _scores(mases, h=10, models=CANDS):
    return pd.DataFrame({"model": list(models), "h": h, "mase": mases})


def test_rank_table_ties():
    rt = rank_table({"who": _scores([1.0, 1.0, 2.0])}, CANDS)
    assert list(rt.columns) == ["dataset", "model", "h", "mase", "rank"]
    assert list(rt["rank"]) == [1.5, 1.5, 3.0]


def test_rank_table_uses_selection_h_and_candidates():
    s = pd.concat([_scores([1.0, 2.0, 3.0], h=1), _scores([3.0, 2.0, 1.0], h=10),
                   _scores([9.0], h=10, models=["hybrid"])])
    rt = rank_table({"who": s}, CANDS, hs={"who": 10})
    assert set(rt.model) == set(CANDS) and (rt.h == 10).all()
    assert rt.set_index("model")["rank"].to_dict() == {"naive": 3.0, "drift": 2.0, "ets": 1.0}


def test_rank_agreement_identical():
    rt = rank_table({"a": _scores([1.0, 2.0, 3.0]), "b": _scores([0.5, 0.6, 0.9])}, CANDS)
    ag = rank_agreement(rt)
    assert len(ag) == 1 and ag.spearman_rho.iloc[0] == pytest.approx(1.0)
    assert ag.n_models.iloc[0] == 3


def test_rank_agreement_too_few_shared():
    rt = rank_table({"a": _scores([1.0, 2.0], models=["naive", "drift"]),
                     "b": _scores([1.0, 2.0], models=["drift", "ets"])}, CANDS)
    ag = rank_agreement(rt)
    assert ag.n_models.iloc[0] == 1 and np.isnan(ag.spearman_rho.iloc[0])


def _t3(ps, ids=None, year=2040):
    ids = ids or [f"C{i}" for i in range(len(ps))]
    return pd.DataFrame({"unique_id": ids, "model": "m", "year": year, "p_on_track": ps})


def test_assessment_agreement_perfect():
    a = _t3([0.1, 0.9, 0.4, 0.7])
    r = assessment_agreement(a, a.copy())
    assert r["n_countries"] == 4 and r["kappa"] == 1.0 and r["frac_same_class"] == 1.0
    assert r["pearson_r"] == pytest.approx(1.0)


def test_assessment_agreement_constant_identical():
    a = _t3([0.9, 0.8, 0.7])
    assert assessment_agreement(a, a.copy())["kappa"] == 1.0


def test_assessment_agreement_disjoint():
    r = assessment_agreement(_t3([0.1, 0.9], ids=["A", "B"]), _t3([0.1, 0.9], ids=["C", "D"]))
    assert r["n_countries"] == 0
    assert np.isnan(r["pearson_r"]) and np.isnan(r["kappa"]) and np.isnan(r["frac_same_class"])


def test_assessment_agreement_drops_nan_and_other_years():
    a = pd.concat([_t3([0.1, np.nan, 0.8]), _t3([0.5, 0.5, 0.5], year=2030)])
    b = _t3([0.2, 0.9, 0.3])
    r = assessment_agreement(a, b)
    assert r["n_countries"] == 2 and r["frac_same_class"] == 0.5


def _make_ds(root, ds, mases, with_t3):
    d = root / ds
    (d / "tables").mkdir(parents=True)
    rows = [dict(model=m, h=h, mase=v) for h in (1, 3) for m, v in zip(CANDS, mases)]
    pd.DataFrame(rows).to_csv(d / "tables" / "T1_scores.csv", index=False)
    (d / "selection.json").write_text(json.dumps({"best": "naive", "second": "drift", "h": 3}))
    if with_t3:
        _t3([0.2, 0.8]).to_csv(d / "tables" / "T3_assessment_main.csv", index=False)


def test_crossdataset_stage_without_gbd(tmp_path, capsys):
    _make_ds(tmp_path, "who", [1.0, 2.0, 3.0], True)
    _make_ds(tmp_path, "eurostat", [1.1, 2.1, 2.9], False)
    main(["crossdataset", "--out", str(tmp_path)])
    c = tmp_path / "cross"
    assert (c / "T6_ranks.csv").exists() and (c / "T6b_rank_agreement.csv").exists()
    assert not (c / "T7_who_vs_gbd.json").exists() and not (c / "F7_who_vs_gbd_p.png").exists()
    assert "GBD outputs are missing" in capsys.readouterr().out
    assert pd.read_csv(c / "T6b_rank_agreement.csv").spearman_rho.iloc[0] == pytest.approx(1.0)
    man = json.loads((c / "manifest.json").read_text())
    assert "crossdataset" in man["stages"] and set(man["snapshots"]) == {"owid", "wb", "eurostat"}


def test_crossdataset_stage_with_gbd(tmp_path):
    for ds in ("who", "gbd", "eurostat"):
        _make_ds(tmp_path, ds, [1.0, 2.0, 3.0], ds != "eurostat")
    main(["crossdataset", "--out", str(tmp_path)])
    r = json.loads((tmp_path / "cross" / "T7_who_vs_gbd.json").read_text())
    assert r["n_countries"] == 2 and r["kappa"] == 1.0
    assert (tmp_path / "cross" / "F7_who_vs_gbd_p.png").exists()


def test_crossdataset_needs_two_datasets(tmp_path, capsys):
    _make_ds(tmp_path, "who", [1.0, 2.0, 3.0], True)
    with pytest.raises(SystemExit) as e:
        main(["crossdataset", "--out", str(tmp_path)])
    assert e.value.code != 0
    assert "at least 2" in capsys.readouterr().err
