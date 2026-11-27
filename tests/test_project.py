import pandas as pd
import pytest

from gbci import project as P
from gbci.evaluate import write_selection
from test_target import make_stub


def test_project_single_call_and_filter(synthetic_long):
    calls = []
    out = P.project(synthetic_long, make_stub(calls=calls), end_year=2040)
    assert len(calls) == 1
    assert calls[0][1] == 2040 - 2018
    assert out.ds.max() == 2040
    a = out[out.unique_id == "AAA"]
    assert a.ds.min() == 2024  # starts from own last observed year
    assert out[out.unique_id == "BBB"].ds.min() == 2019


def test_covid_projection_has_no_post_2019_data(synthetic_long, tmp_path, monkeypatch):
    seen = []

    def spy(train, h):
        seen.append(train.ds.max())
        return make_stub()(train, h)

    import gbci.project as proj
    import gbci.target as tgt
    monkeypatch.setattr(tgt, "get_forecaster", lambda name, profile=None: spy)
    sel = tmp_path / "sel.json"
    write_selection(sel, "drift", "naive", pd.DataFrame([{"model": "drift"}]))
    res = proj.run_assessments(synthetic_long, sel)
    assert set(res) == {"main", "second_best", "covid"}
    # calls: main(baseline, project), second(2), covid(2); covid ones come last
    assert seen[-1] <= 2019 and seen[-2] <= 2019
    assert max(seen[:2]) >= 2023
    assert res["main"].model.unique().tolist() == ["drift"]
    assert res["second_best"].model.unique().tolist() == ["naive"]
