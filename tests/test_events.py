"""Event window around event timestamps (create_event_mask)."""

from datetime import datetime, timedelta

import matplotlib
import numpy as np
import polars as pl
import pytest

from imperfekt.analysis.utils.events import create_event_mask


@pytest.fixture(autouse=True)
def _no_plot_windows(monkeypatch):
    monkeypatch.setattr(matplotlib.pyplot, "show", lambda *a, **k: None)


T0 = datetime(2024, 1, 1)


EVENT_MIN = 10


def _event_frames():
    df = pl.DataFrame(
        {
            "id": ["a"] * 21,
            "clock": [T0 + timedelta(minutes=m) for m in range(21)],
            "v": np.arange(21.0),
        }
    )
    events = pl.DataFrame({"id": ["a"], "clock": [T0 + timedelta(minutes=EVENT_MIN)]})
    return df, events


def _flagged_minutes(window_size, window_location="both") -> set[int]:
    df, events = _event_frames()
    _, mask = create_event_mask(
        df,
        events,
        id_col="id",
        clock_col="clock",
        window_size=window_size,
        window_location=window_location,
        remove_ids_without_events=True,
    )
    flagged = mask.filter(pl.col("event_mask"))["clock"].to_list()
    return {int((c - T0).total_seconds() // 60) for c in flagged}


def test_event_mask_timedelta_window_both():
    assert _flagged_minutes(timedelta(minutes=5)) == set(range(5, 16))


def test_event_mask_int_and_float_window_are_seconds():
    expected = _flagged_minutes(timedelta(minutes=5))
    assert expected == set(range(5, 16))
    assert _flagged_minutes(300) == expected
    assert _flagged_minutes(300.0) == expected


def test_event_mask_before_and_after_with_timedelta():
    # strict < / > against the event clock: the event row itself is not flagged
    assert _flagged_minutes(timedelta(minutes=5), "before") == set(range(5, 10))
    assert _flagged_minutes(timedelta(minutes=5), "after") == set(range(11, 16))
    assert _flagged_minutes(300, "before") == set(range(5, 10))
    assert _flagged_minutes(300, "after") == set(range(11, 16))
