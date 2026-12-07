"""summarize(): the cohort figures as a pure function of the long case-metrics table."""

from datetime import datetime, timedelta

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

import imperfekt
from imperfekt import case_metrics, datasets
from imperfekt.analysis.utils.group_comparison import _ASPECTS, _group_frames, describe_groups

KEY = ["aspect", "variable", "metric"]
COLUMNS = [
    "aspect", "variable", "metric", "n", "n_defined", "pct_defined", "mean", "std",
    "median", "q25", "q75", "min", "max", "whisker_low", "whisker_high",
]  # fmt: skip


@pytest.fixture(autouse=True)
def _no_plot_windows(monkeypatch):
    monkeypatch.setattr(matplotlib.pyplot, "show", lambda *a, **k: None)
    plt.close("all")


def _summarize(long: pl.DataFrame) -> pl.DataFrame:
    return imperfekt.summarize(long)


def _row(summary: pl.DataFrame, aspect: str, metric: str, variable=None) -> dict:
    rows = summary.filter(
        (pl.col("aspect") == aspect)
        & (pl.col("metric") == metric)
        & (pl.col("variable").is_null() if variable is None else pl.col("variable") == variable)
    )
    assert rows.height == 1
    return rows.row(0, named=True)


def test_summarize_is_exported():
    assert "summarize" in imperfekt.__all__
    assert callable(imperfekt.summarize)


def test_summarize_equals_describe_groups_of_the_whole_cohort():
    df = datasets.mcar_df(n_cases=30, n_steps=(2, 30), p=0.3, irregular=True, seed=0)
    long = case_metrics(df)
    everyone = df.select("id").unique().with_columns(pl.lit("all").alias("group"))

    expected = []
    for aspect, facet_col, _ in _ASPECTS:
        frames, metric_cols = _group_frames(long, everyone, aspect, facet_col, "id", 1)
        described = describe_groups(frames, metric_cols, facet_col=facet_col, aspect=aspect)
        expected.append(described.drop("group"))
    expected = pl.concat(expected, how="vertical_relaxed")

    got = _summarize(long)
    assert got.columns == COLUMNS
    assert_frame_equal(
        got.sort(KEY, nulls_last=True),
        expected.select(COLUMNS).sort(KEY, nulls_last=True),
        check_exact=False,
        rel_tol=1e-9,
    )
    assert set(got["aspect"]) == {"preliminary", "intravariable", "intervariable", "irregularity"}


def test_summarize_counts_null_and_nan_as_undefined():
    values = [1.0, 2.0, 3.0, 4.0, None, float("nan")]
    long = pl.DataFrame(
        {
            "id": [f"c{i}" for i in range(6)],
            "aspect": ["irregularity"] * 6,
            "variable": [None] * 6,
            "metric": ["m"] * 6,
            "value": pl.Series(values, dtype=pl.Float64),
        }
    )

    row = _row(_summarize(long), "irregularity", "m")

    assert row["n"] == 6
    assert row["n_defined"] == 4
    assert row["pct_defined"] == pytest.approx(100 * 4 / 6)
    assert row["median"] == pytest.approx(2.5)
    assert row["q25"] == pytest.approx(1.75)  # np.percentile, linear
    assert row["q75"] == pytest.approx(3.25)
    assert row["mean"] == pytest.approx(2.5)
    assert row["std"] == pytest.approx(np.std([1, 2, 3, 4], ddof=1))
    assert (row["min"], row["max"]) == (1.0, 4.0)


def _regular_case(id_: str, step_minutes: int, hours: int = 5) -> pl.DataFrame:
    n = hours * 60 // step_minutes + 1
    t0 = datetime(2024, 1, 1)
    return pl.DataFrame(
        {
            "id": [id_] * n,
            "clock": [t0 + timedelta(minutes=step_minutes * i) for i in range(n)],
            "clock_no": list(range(1, n + 1)),
            "a": [1.0] * n,
        }
    )


def test_overview_of_regular_cases_with_two_sampling_rates():
    df = pl.concat(
        [_regular_case(f"fast{i}", 5) for i in range(4)]
        + [_regular_case(f"slow{i}", 60) for i in range(4)]
    )

    summary = _summarize(case_metrics(df))

    for metric, expected in [("interval_adh_rate", 1.0), ("interval_entropy", 0.0)]:
        row = _row(summary, "irregularity", metric)
        assert (row["median"], row["q25"], row["q75"]) == (expected, expected, expected)
    row = _row(summary, "irregularity", "interval_median_seconds")
    assert row["q25"] == pytest.approx(300.0)
    assert row["q75"] == pytest.approx(3600.0)
    assert row["median"] == pytest.approx((300 + 3600) / 2)
    row = _row(summary, "irregularity", "interval_dominant_seconds")
    assert row["q25"] == pytest.approx(300.0)
    assert row["q75"] == pytest.approx(3600.0)


def test_summarize_is_pure(tmp_path, monkeypatch, capsys):
    long = case_metrics(datasets.mcar_df(n_cases=8, n_steps=(5, 15), p=0.3, seed=2))
    monkeypatch.chdir(tmp_path)
    plt.close("all")

    _summarize(long)

    assert list(tmp_path.iterdir()) == []
    assert plt.get_fignums() == []
    assert capsys.readouterr().out == ""
