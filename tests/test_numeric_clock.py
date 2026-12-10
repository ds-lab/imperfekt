"""Numeric (seconds) clocks: case_metrics works, Datetime-only methods fail clearly."""

import matplotlib
import polars as pl
import pytest
from polars.testing import assert_frame_equal

import imperfekt
from imperfekt import datasets
from imperfekt.analysis.intravariable.intravariable import Intravariable

matplotlib.use("Agg")


def _df():
    return datasets.mar_df(n_cases=8, n_steps=(15, 25), seed=3)


def _numeric(df, dtype):
    return df.with_columns(pl.col("clock").dt.epoch("s").cast(dtype))


@pytest.mark.parametrize("dtype", [pl.Int64, pl.Float64])
def test_case_metrics_numeric_clock_matches_datetime(dtype):
    df = _df()
    expected = imperfekt.case_metrics(df).sort("id")
    got = imperfekt.case_metrics(_numeric(df, dtype)).sort("id")
    assert_frame_equal(got, expected)


@pytest.mark.parametrize(
    "method", ["gap_statistics", "gap_returns", "windowed_significance", "date_time_statistics"]
)
def test_datetime_only_methods_reject_numeric_clock(method):
    iv = Intravariable(_numeric(_df(), pl.Int64), renderer=None)
    with pytest.raises(TypeError, match="Datetime") as exc:
        getattr(iv, method)(save_results=False)
    assert "clock" in str(exc.value)


@pytest.mark.parametrize("method", ["column_statistics", "markov_chain_summary"])
def test_clock_agnostic_methods_run_with_numeric_clock(method):
    iv = Intravariable(_numeric(_df(), pl.Int64), renderer=None)
    getattr(iv, method)(save_results=False)
