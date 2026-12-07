"""Group and event subsets reuse the cohort plausibility mask instead of refitting it."""

from datetime import datetime, timedelta

import matplotlib
import numpy as np
import polars as pl
import pytest

from imperfekt import Imperfekt


@pytest.fixture(autouse=True)
def _no_plot_windows(monkeypatch):
    monkeypatch.setattr(matplotlib.pyplot, "show", lambda *a, **k: None)


T0 = datetime(2024, 1, 1)


FIVE_MINUTES = timedelta(minutes=5)


def _plausibility_frame(seed: int = 0) -> pl.DataFrame:
    """Tight values for some rows and widely spread ones for others, all centred at 50."""
    rng = np.random.default_rng(seed)
    n_cases, n_steps = 20, 40
    rows = [
        (f"c{i:02d}", T0 + timedelta(minutes=t), i, t)
        for i in range(n_cases)
        for t in range(n_steps)
    ]
    ids, clocks, case_idx, t_idx = zip(*rows)
    return pl.DataFrame({"id": ids, "clock": clocks, "case": case_idx, "t": t_idx}), rng


def _expected_child_mask(parent_mask: pl.DataFrame, keep: pl.Expr, cols) -> pl.DataFrame:
    return parent_mask.filter(keep).select(["id", "clock", *cols]).sort(["id", "clock"])


def _child_mask(child, cols) -> pl.DataFrame:
    return child.mask.select(["id", "clock", *cols]).sort(["id", "clock"])


def test_grouped_analysis_uses_cohort_mask():
    base, rng = _plausibility_frame()
    n = base.height
    wide = base["case"].to_numpy() >= 10  # group "B": wide spread, group "A": tight
    v = 50.0 + np.where(wide, rng.normal(0, 30, n), rng.normal(0, 1, n))
    # Outlier for the cohort fences (~102), but inside group B's own fences (~130).
    first_b = int(np.argmax(wide))
    v[first_b] = 120.0
    df = base.select("id", "clock").with_columns(
        pl.Series("v", v),
        # Full mode runs the MCAR and MAR/MNAR tests: two columns, one with a known vital name.
        pl.Series("heartrate", 50.0 + rng.normal(0, 5, n)),
        pl.Series("grp", np.where(wide, "B", "A")),
    )

    parent = Imperfekt(
        df,
        cols=["v", "heartrate"],
        imperfection="plausibility",
        renderer=None,
        save_path=None,
    )
    flagged_id, flagged_clock = df["id"][first_b], df["clock"][first_b]
    assert (
        parent.mask.filter((pl.col("id") == flagged_id) & (pl.col("clock") == flagged_clock))[
            "v"
        ].item()
        == 1
    )  # precondition: cohort flags it

    parent.run_grouped_analysis(
        annotation_col="grp", save_results=False, analysis_mode="full", cheap_mode=True
    )

    group_ids = {g: df.filter(pl.col("grp") == g)["id"].unique().to_list() for g in ("A", "B")}
    for g in ("A", "B"):
        expected = _expected_child_mask(parent.mask, pl.col("id").is_in(group_ids[g]), ["v"])
        actual = _child_mask(parent.group_results[g], ["v"])
        assert actual.equals(expected), f"group {g}: child mask differs from parent slice"

    child_b = parent.group_results["B"].mask
    assert (
        child_b.filter((pl.col("id") == flagged_id) & (pl.col("clock") == flagged_clock))[
            "v"
        ].item()
        == 1
    )


def test_event_analysis_uses_cohort_mask():
    base, rng = _plausibility_frame(seed=1)
    n = base.height
    minute = base["t"].to_numpy()
    in_event = (minute >= 15) & (minute <= 25)  # window around an event at minute 20
    v = 50.0 + np.where(in_event, rng.normal(0, 30, n), rng.normal(0, 1, n))
    first_event_row = int(np.argmax(in_event))
    # mcar_test needs a second column
    w = 50.0 + np.where(in_event, rng.normal(0, 30, n), rng.normal(0, 1, n))
    v[first_event_row] = 120.0  # cohort outlier, but inside the event subset's own fences
    df = base.select("id", "clock").with_columns(pl.Series("v", v), pl.Series("w", w))

    parent = Imperfekt(
        df,
        cols=["v", "w"],
        imperfection="plausibility",
        renderer=None,
        save_path=None,
    )
    flagged_id, flagged_clock = df["id"][first_event_row], df["clock"][first_event_row]
    assert (
        parent.mask.filter((pl.col("id") == flagged_id) & (pl.col("clock") == flagged_clock))[
            "v"
        ].item()
        == 1
    )  # precondition

    events = pl.DataFrame({"id": df["id"].unique().sort().to_list()}).with_columns(
        pl.lit(T0 + timedelta(minutes=20)).alias("clock")
    )
    parent.run_event_based_analysis(events, window_size=FIVE_MINUTES, save_results=False)

    window = pl.col("clock").is_between(T0 + timedelta(minutes=15), T0 + timedelta(minutes=25))
    for label, keep in (("event", window), ("non_event", ~window)):
        expected = _expected_child_mask(parent.mask, keep, ["v", "w"])
        actual = _child_mask(parent.event_results[label], ["v", "w"])
        assert actual.equals(expected), f"{label}: child mask differs from parent slice"

    ev = parent.event_results["event"].mask
    assert (
        ev.filter((pl.col("id") == flagged_id) & (pl.col("clock") == flagged_clock))["v"].item()
        == 1
    )
