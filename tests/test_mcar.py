"""Little's MCAR test: plausibility masks with nulls, plain missingness snapshot, single pattern."""

import math

import numpy as np
import polars as pl
import pytest

from imperfekt import datasets
from imperfekt.analysis.intervariable import mcar
from imperfekt.analysis.intervariable.mcar import little_mcar
from imperfekt.analysis.utils.masking import build_mask

COLS = ["A", "B", "C"]


def _data_with_nulls_and_outliers() -> pl.DataFrame:
    """MCAR nulls in all columns plus a few large outliers in A (implausible, not missing)."""
    df = datasets.mcar_df(n_cases=40, p=0.1, variables=COLS, seed=3)
    return df.with_columns(
        pl.when(pl.int_range(pl.len()) % 25 == 0).then(pl.col("A") + 100).otherwise(pl.col("A"))
    )


def _plausibility_mask(df: pl.DataFrame) -> pl.DataFrame:
    return build_mask(df, "plausibility", cols=COLS, plausibility_missing_as="ignore")


def _has_null(df: pl.DataFrame) -> pl.Series:
    return df.select(pl.any_horizontal(pl.col(COLS).is_null())).to_series()


def test_plausibility_mask_with_nulls_gives_finite_statistic():
    df = _data_with_nulls_and_outliers()
    mask = _plausibility_mask(df)
    assert _has_null(df).any()
    assert mask.select(pl.sum_horizontal(COLS).sum()).item() > 0

    result = little_mcar(df, mask, cols=COLS)

    assert math.isfinite(result["test_statistic"])


def test_plausibility_mask_with_nulls_equals_result_without_null_rows():
    df = _data_with_nulls_and_outliers()
    mask = _plausibility_mask(df)
    has_null = _has_null(df)
    assert has_null.any()

    result = little_mcar(df, mask, cols=COLS)
    expected = little_mcar(df.filter(~has_null), mask.filter(~has_null), cols=COLS)

    assert result == pytest.approx(expected)


def test_plausibility_mask_with_nulls_warns_about_dropped_rows(monkeypatch):
    df = _data_with_nulls_and_outliers()
    mask = _plausibility_mask(df)
    n_dropped = int(_has_null(df).sum())
    messages = []
    monkeypatch.setattr(
        mcar.pretty_printing, "rich_warning", lambda message, *a, **k: messages.append(str(message))
    )

    try:
        little_mcar(df, mask, cols=COLS)
    except np.linalg.LinAlgError:
        pass  # the unfixed code crashes; only the warning is checked here

    assert any(str(n_dropped) in message for message in messages)


def test_plain_missingness_mask_result_is_unchanged():
    # Snapshot of the result taken before the fix for rows with null values and no flag.
    df = datasets.mcar_df(n_cases=40, p=0.1, variables=COLS, seed=3)
    mask = df.with_columns(pl.col(COLS).is_null().cast(pl.Int8))

    result = little_mcar(df, mask, cols=COLS)

    assert result["test_statistic"] == pytest.approx(9.058130467089011, rel=1e-9)
    assert result["degrees_of_freedom"] == 9
    assert result["p_value"] == pytest.approx(0.4319256410096052, rel=1e-9)
    assert result["complete_cases"] == 1365


def test_single_pattern_gives_nan_instead_of_division_by_zero():
    _, complete = datasets.mcar_df(
        n_cases=20, p=0.1, variables=COLS, seed=3, return_complete=True
    )
    mask = complete.with_columns(pl.lit(0, dtype=pl.Int8).alias(c) for c in COLS)

    result = little_mcar(complete, mask, cols=COLS)

    assert math.isnan(result["cramers_v"])
    assert math.isnan(result["p_value"])
