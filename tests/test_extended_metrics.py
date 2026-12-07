"""extended=True adds gap_cv and gap_qcod to the intravariable case metrics."""

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal
from test_case_metrics import _case, _sorted, _value

from imperfekt import Imperfekt, Intravariable, case_metrics, datasets, stratify, summarize

EXTENDED = {"gap_cv", "gap_qcod"}


def _cohort() -> pl.DataFrame:
    return datasets.mcar_df(n_cases=40, n_steps=(2, 40), p=0.3, irregular=True, seed=0)


def _hand_df() -> pl.DataFrame:
    return pl.concat(
        [
            # gaps of 60, 120 and 300 seconds between consecutive observations of "a"
            _case("gaps", [0, 0.5, 1, 2, 3, 4, 8], a=[1, None, 1, None, 1, None, 1], b=[1.0] * 7),
            # a single gap
            _case("one_gap", [0, 1, 2, 3, 4], a=[1, None, None, None, 5], b=[1.0] * 5),
        ]
    )


def test_gap_cv_and_qcod_hand_example():
    long = case_metrics(_hand_df(), extended=True)
    gaps = np.array([60.0, 120.0, 300.0])
    q25, q75 = np.percentile(gaps, [25, 75])  # linear

    assert _value(long, "gaps", "intravariable", "gap_cv", "a") == pytest.approx(
        gaps.std(ddof=1) / gaps.mean()
    )
    assert _value(long, "gaps", "intravariable", "gap_qcod", "a") == pytest.approx(
        (q75 - q25) / (q75 + q25)
    )


def test_gap_cv_is_null_for_a_single_gap_and_both_for_no_gap():
    long = case_metrics(_hand_df(), extended=True)

    assert _value(long, "one_gap", "intravariable", "gap_cv", "a") is None
    assert _value(long, "gaps", "intravariable", "gap_cv", "b") is None
    assert _value(long, "gaps", "intravariable", "gap_qcod", "b") is None


def test_without_the_flag_there_are_no_extended_rows_and_the_rest_is_identical():
    df = _cohort()
    plain = case_metrics(df)
    extended = case_metrics(df, extended=True)

    assert plain.filter(pl.col("metric").is_in(EXTENDED)).height == 0
    assert set(extended["metric"]) >= EXTENDED
    assert_frame_equal(
        _sorted(plain), _sorted(extended.filter(~pl.col("metric").is_in(EXTENDED)))
    )


def test_class_and_imperfekt_methods_accept_extended():
    df = _cohort()

    iv = Intravariable(df=df, save_path=None, renderer=None)
    iv.case_metrics(extended=True, save_results=False)
    assert EXTENDED <= set(iv.results.cm_case_metrics.columns)

    plain = Intravariable(df=df, save_path=None, renderer=None)
    plain.case_metrics(save_results=False)
    assert not EXTENDED & set(plain.results.cm_case_metrics.columns)

    long = Imperfekt(df, renderer=None, save_path=None).case_metrics(extended=True)
    assert set(long["metric"]) >= EXTENDED


def test_pure_function_accepts_extended():
    from imperfekt.analysis.intravariable.case import case_metrics as intravariable_case_metrics

    df = _hand_df()
    mask = df.with_columns(pl.col("a", "b").is_null().cast(pl.Int8))
    frame = intravariable_case_metrics(mask, ["a", "b"], extended=True)
    assert EXTENDED <= set(frame.columns)


def test_extended_metrics_constant():
    from imperfekt.analysis.case_metrics import EXTENDED_METRICS

    assert EXTENDED_METRICS == frozenset(EXTENDED)


def test_stratify_is_independent_of_the_flag():
    df = _cohort()
    plain, extended = case_metrics(df), case_metrics(df, extended=True)
    variables = sorted(plain.filter(pl.col("aspect") == "intravariable")["variable"].unique())
    calls = [("intervariable", None), ("irregularity", None), ("cross_variable", None)]
    calls += [("intravariable", v) for v in variables]

    for aspect, variable in calls:
        kw = {"variable": variable} if variable else {}
        labels_a, thresholds_a = stratify(plain, aspect, **kw)
        labels_b, thresholds_b = stratify(extended, aspect, **kw)
        assert_frame_equal(labels_a.sort("id"), labels_b.sort("id"))
        assert thresholds_a == thresholds_b, (aspect, variable)


def test_summarize_shows_extended_metrics():
    summary = summarize(case_metrics(_cohort(), extended=True))
    assert EXTENDED <= set(summary["metric"])


def test_compare_groups_tests_extended_metrics_when_present():
    from imperfekt import compare_groups

    df = _cohort()
    ids = sorted(df["id"].unique())
    groups = pl.DataFrame({"id": ids, "group": [f"g{i % 2}" for i in range(len(ids))]})

    _, results, _ = compare_groups(case_metrics(df, extended=True), groups, n_bootstrap=50)
    assert set(results["metric"]) >= EXTENDED
    _, plain_results, _ = compare_groups(case_metrics(df), groups, n_bootstrap=50)
    assert not EXTENDED & set(plain_results["metric"])
