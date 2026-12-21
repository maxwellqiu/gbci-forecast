"""Revision 1, plan §3: comparators refitted on each country's last W years."""
import pandas as pd
import pytest

from gbci.rev1.window import ensemble_w, truncate, windowed


def test_truncate_keeps_last_w_years_per_country(synthetic_long):
    t = truncate(synthetic_long, 20)
    g = t.groupby("unique_id").ds
    assert (g.size() == 20).all()
    assert (g.max() == synthetic_long.groupby("unique_id").ds.max()).all()


def test_windowed_relabels_and_sees_only_window(synthetic_long, make_stub):
    calls = []
    seen = []

    def spy(train, h):
        seen.append(train.groupby("unique_id").ds.min().to_dict())
        return make_stub(calls=calls)(train, h)

    f = windowed(spy, 20, "stub")
    out = f(synthetic_long, 3)
    assert set(out.model) == {"stub_w20"}
    last = synthetic_long.groupby("unique_id").ds.max()
    assert seen[0] == (last - 19).to_dict()


def test_windowed_none_is_identity(synthetic_long, make_stub):
    a = windowed(make_stub(), None, "stub")(synthetic_long, 3)
    b = make_stub()(synthetic_long, 3)
    pd.testing.assert_frame_equal(a.drop(columns="model"), b.drop(columns="model"))


def test_ensemble_w_mixes_windowed_members_with_full_lgbm():
    key = dict(unique_id="A", origin=2008, ds=2009, h=1, y=1.0)
    rows = []
    for m, v in [("drift_w20", 1.0), ("ets_w20", 2.0), ("arima_w20", 3.0), ("lgbm_id", 6.0),
                 ("ets", 100.0), ("ensemble", 50.0)]:
        rows.append(dict(key, model=m, y_hat=v, lo80=v, hi80=v, lo95=v - 1, hi95=v + 1))
    bt = pd.DataFrame(rows)
    out = ensemble_w(bt, 20)
    e = out[out.model == "ensemble_w20"].iloc[0]
    assert e.y_hat == pytest.approx(3.0) and e.lo95 == pytest.approx(2.0)
    assert len(out[out.model == "ensemble_w20"]) == 1
    assert out[out.model == "ensemble"].y_hat.tolist() == [50.0]
