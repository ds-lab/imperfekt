"""Case-weighted comparison of imperfection between event and non-event rows."""

import matplotlib
import numpy as np
import polars as pl
import pytest

from imperfekt import Imperfekt, datasets
from imperfekt.analysis.utils import events as events_module


@pytest.fixture(autouse=True)
def _no_plot_windows(monkeypatch):
    monkeypatch.setattr(matplotlib.pyplot, "show", lambda *a, **k: None)


def _frames(ids, clocks, values, events):
    mask = pl.DataFrame({"id": ids, "clock": clocks, "X": values})
    event_mask = pl.DataFrame({"id": ids, "clock": clocks, "event_mask": events})
    return mask, event_mask


def test_hand_example_case_weighted_shares():
    # case a (2 rows): X = 1,0   events = T,F
    # case b (3 rows): X = 1,1,0 events = T,T,F
    # case c (4 rows): X = 0,0,1,1 events = F,T,F,F
    # case d (6 rows): X = 1,0,0,0,0,0 events = F,F,F,F,F,F
    ids = ["a"] * 2 + ["b"] * 3 + ["c"] * 4 + ["d"] * 6
    clocks = [0, 1] + [0, 1, 2] + [0, 1, 2, 3] + list(range(6))
    x = [1, 0] + [1, 1, 0] + [0, 0, 1, 1] + [1, 0, 0, 0, 0, 0]
    ev = [True, False] + [True, True, False] + [False, True, False, False] + [False] * 6
    mask, event_mask = _frames(ids, clocks, x, ev)

    res = events_module.compare_event_imperfection(mask, event_mask, cols=["X"]).row(0, named=True)

    # weights 1/rows per case: a 1/2, b 1/3, c 1/4, d 1/6
    # event rows: a(x=1, w=1/2), b(1, 1/3), b(1, 1/3), c(0, 1/4)
    event_pct = 100 * (1 / 2 + 2 / 3) / (1 / 2 + 2 / 3 + 1 / 4)
    # non-event rows: a(0,1/2), b(0,1/3), c(0,1/4), c(1,1/4)x2, d(1,1/6), d(0,1/6)x5
    num = 2 / 4 + 1 / 6
    den = 1 / 2 + 1 / 3 + 3 / 4 + 1
    non_event_pct = 100 * num / den
    assert res["variable"] == "X"
    assert res["event_pct"] == pytest.approx(event_pct, abs=1e-12)
    assert res["non_event_pct"] == pytest.approx(non_event_pct, abs=1e-12)
    assert res["difference_pct"] == pytest.approx(event_pct - non_event_pct, abs=1e-12)
    assert res["n_event_rows"] == 4
    assert res["n_non_event_rows"] == 11
    assert res["n_clusters"] == 4


def test_detects_event_driven_imperfection_and_not_control():
    rng = np.random.default_rng(6)
    n_cases, rows = 50, 12
    ids = np.repeat(np.arange(n_cases), rows)
    clocks = np.tile(np.arange(rows), n_cases)
    events = rng.random(ids.size) < 0.3
    x = (events & (rng.random(ids.size) < 0.6)).astype(int)
    y = (rng.random(ids.size) < 0.15).astype(int)
    mask = pl.DataFrame({"id": ids, "clock": clocks, "X": x, "Y": y})
    event_mask = pl.DataFrame({"id": ids, "clock": clocks, "event_mask": events})

    res = events_module.compare_event_imperfection(mask, event_mask, cols=["X", "Y"])
    by_var = {r["variable"]: r for r in res.iter_rows(named=True)}

    assert by_var["X"]["p_val_cluster"] < 0.001
    assert by_var["X"]["difference_pct"] > 0
    assert by_var["Y"]["p_val_cluster"] > 0.01


def test_run_event_based_analysis_stores_and_saves_comparison(tmp_path):
    df = datasets.mcar_df(n_cases=10, n_steps=(20, 30), p=0.2, variables=["A", "B"], seed=1)
    events = df.group_by("id").agg(pl.col("clock").median()).select("id", "clock")
    parent = Imperfekt(df, cols=["A", "B"], save_path=tmp_path, renderer=None)
    assert parent.event_comparison is None

    parent.run_event_based_analysis(events, window_size=600, save_results=True)

    assert isinstance(parent.event_comparison, pl.DataFrame)
    assert parent.event_comparison["variable"].sort().to_list() == ["A", "B"]
    assert (tmp_path / "events" / "event_comparison.csv").exists()
