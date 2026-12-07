"""
Row sets per aspect on resampled data.

Irregular measurements upsampled onto a 1-minute grid gain an all-null row for every
minute without a measurement. Intravariable must keep analysing every grid row;
irregularity and (by default) intervariable must analyse the observation occasions only,
which makes their results on the grid identical to those on the raw measurements.
"""

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from imperfekt import Imperfekt
from imperfekt.analysis.intervariable import row_statistics
from imperfekt.analysis.intervariable.intervariable import IntervariableImperfection
from imperfekt.analysis.intravariable.intravariable import IntravariableImperfection
from imperfekt.analysis.irregularity.irregularity import Irregularity
from imperfekt.analysis.preliminary.preliminary import Preliminary
from imperfekt.analysis.utils import masking

VITALS = ["hr", "sbp", "o2sat"]
N_CASES = 8
EMPTY_ID = "empty"
START = datetime(2024, 1, 1)


def make_raw(seed: int = 7) -> pl.DataFrame:
    """Irregular measurement times; every row has at least one observed vital."""
    rng = np.random.default_rng(seed)
    rows = []
    for case in range(N_CASES):
        n_obs = int(rng.integers(12, 20))
        # Whole-minute gaps of varying length, so each case has its own rhythm.
        minutes = np.cumsum(rng.integers(1, 3 + 2 * case, size=n_obs))
        for minute in minutes:
            observed = rng.random(len(VITALS)) < 0.6
            if not observed.any():
                observed[rng.integers(len(VITALS))] = True
            values = [float(rng.normal(80, 10)) if o else None for o in observed]
            rows.append((f"c{case}", START + timedelta(minutes=int(minute)), *values))
    return pl.DataFrame(rows, schema=["id", "clock", *VITALS], orient="row").sort(["id", "clock"])


def to_grid(raw: pl.DataFrame) -> pl.DataFrame:
    """Upsample to 1 minute; the new rows are all-null in every vital."""
    return (
        raw.upsample(time_column="clock", every="1m", group_by="id", maintain_order=True)
        .with_columns(pl.col("id").forward_fill())
        .select(raw.columns)
    )


def empty_case(n_minutes: int = 10) -> pl.DataFrame:
    """A case that consists of grid rows only, without a single measurement."""
    return pl.DataFrame(
        {
            "id": [EMPTY_ID] * n_minutes,
            "clock": [START + timedelta(minutes=m) for m in range(n_minutes)],
            **{c: pl.Series([None] * n_minutes, dtype=pl.Float64) for c in VITALS},
        }
    )


@pytest.fixture(scope="module")
def raw() -> pl.DataFrame:
    return make_raw()


@pytest.fixture(scope="module")
def gridded(raw) -> pl.DataFrame:
    return pl.concat([to_grid(raw), empty_case()]).sort(["id", "clock"])


def imperfekt(df: pl.DataFrame, **kwargs) -> Imperfekt:
    return Imperfekt(df=df, cols=list(VITALS), save_path=None, renderer=None, **kwargs)


def sorted_metrics(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.sort("id")


# --------------------------------------------------------------------------- #
# Fixture sanity
# --------------------------------------------------------------------------- #


def test_grid_adds_all_null_rows_only(raw, gridded):
    assert gridded.height > 2 * raw.height
    occasions = gridded.filter(masking.occasion_filter(VITALS))
    assert_frame_equal(occasions, raw)


# --------------------------------------------------------------------------- #
# Irregularity
# --------------------------------------------------------------------------- #


def test_irregularity_gridded_equals_raw(raw, gridded):
    on_raw = imperfekt(raw).irregularity
    on_grid = imperfekt(gridded).irregularity
    for irr in (on_raw, on_grid):
        irr.case_metrics(save_results=False)
        irr.dominant_frequency(save_results=False)
        irr.interval_statistics(save_results=False)

    # The case without occasions is part of the grid frame only; it has its own row (all null)
    # and is covered by test_case_without_occasions_appears_in_every_aspect_with_null_metrics.
    assert_frame_equal(
        sorted_metrics(on_grid.results.cm_case_metrics.filter(pl.col("id") != EMPTY_ID)),
        sorted_metrics(on_raw.results.cm_case_metrics),
    )
    assert_frame_equal(on_grid.results.ins_global_statistics, on_raw.results.ins_global_statistics)
    assert_frame_equal(
        on_grid.results.domf_frequency_summary, on_raw.results.domf_frequency_summary
    )
    # The grid's 60 s steps must not leak in: the rhythm has variance.
    assert on_grid.results.cm_case_metrics["interval_cv"].drop_nulls().max() > 0


def test_irregularity_on_raw_matches_unfiltered_intervals(raw):
    # On raw data there is nothing to drop, so the intervals are the plain diff over
    # every row — the pre-0.6.0 computation.
    irr = Irregularity(df=raw, id_col="id", clock_col="clock", save_path=None, renderer=None)
    expected = (
        raw.sort(["id", "clock"])
        .with_columns(
            pl.col("clock").diff().over("id").dt.total_seconds().alias("interval_seconds")
        )
        .filter(pl.col("interval_seconds").is_not_null() & (pl.col("interval_seconds") > 0))
    )
    assert_frame_equal(irr._compute_intervals(), expected)


def test_standalone_irregularity_defaults_to_all_value_columns(gridded):
    irr = Irregularity(df=gridded, save_path=None, renderer=None)
    assert irr.cols == VITALS
    assert EMPTY_ID not in irr._compute_intervals()["id"].to_list()


# --------------------------------------------------------------------------- #
# Intervariable
# --------------------------------------------------------------------------- #


def test_intervariable_occasions_gridded_equals_raw(raw, gridded):
    on_raw = imperfekt(raw).intervariable
    on_grid = imperfekt(gridded).intervariable
    assert on_grid.rows == "occasions"
    for iv in (on_raw, on_grid):
        iv.case_metrics(save_results=False)
        iv.row_statistics(save_results=False)

    # The case without occasions is part of the grid frame only (see the irregularity test).
    assert_frame_equal(
        sorted_metrics(on_grid.results.cm_case_metrics.filter(pl.col("id") != EMPTY_ID)),
        sorted_metrics(on_raw.results.cm_case_metrics),
    )
    assert_frame_equal(
        sorted_metrics(on_grid.results.rs_case_level_statistics),
        sorted_metrics(on_raw.results.rs_case_level_statistics),
    )


def test_intervariable_occasions_shares_one_row_set(gridded):
    iv = imperfekt(gridded).intervariable
    n_occasions = gridded.filter(masking.occasion_filter(VITALS)).height
    assert iv.df.height == n_occasions
    assert iv.mask.height == n_occasions
    # Same keys in df and mask, so the (id, clock_no) joins of the asymmetric analyses line up.
    assert_frame_equal(
        iv.df.select(["id", "clock_no"]).sort(["id", "clock_no"]),
        iv.mask.select(["id", "clock_no"]).sort(["id", "clock_no"]),
    )
    # The all-null row statistics are the exception: they describe the dropped rows.
    iv.row_statistics(save_results=False)
    n_empty, pct_empty = iv.results.rs_empty_statistics
    assert n_empty == gridded.height - n_occasions
    assert pct_empty == pytest.approx(100 * n_empty / gridded.height)
    per_case = iv.results.rs_empty_case_level_statistics
    assert per_case.filter(pl.col("id") == EMPTY_ID)["null_vitals_pct"][0] == 100.0


def test_intervariable_all_reproduces_previous_behaviour(gridded):
    iv = imperfekt(gridded, intervariable_rows="all").intervariable
    assert iv.rows == "all"
    assert iv.df.height == gridded.height
    iv.case_metrics(save_results=False)

    # The unchanged pipeline: case metrics straight off the full-grid mask.
    grid = gridded.with_columns(pl.cum_count("id").over("id").alias("clock_no"))
    previous = row_statistics.compute_case_intervariable_metrics(
        mask_df=masking.create_missingness_mask(grid, cols=VITALS), cols=VITALS
    ).rename(
        {
            "avg_indicated_vars_pct": "avg_indicated_pct",
            "co_missingness_concentration": "co_concentration",
            "missing_variable_breadth": "breadth",
            "max_pairwise_co_missingness": "max_pair_overlap",
        }
    )
    assert_frame_equal(
        sorted_metrics(iv.results.cm_case_metrics),
        sorted_metrics(previous.select(iv.results.cm_case_metrics.columns)),
    )

    occasions = imperfekt(gridded).intervariable.case_metrics(save_results=False)
    assert not iv.results.cm_case_metrics.filter(pl.col("id") != EMPTY_ID).equals(
        occasions.results.cm_case_metrics
    )


def test_invalid_intervariable_rows_raises(raw):
    with pytest.raises(ValueError, match="rows"):
        imperfekt(raw, intervariable_rows="grid")


# --------------------------------------------------------------------------- #
# Intravariable
# --------------------------------------------------------------------------- #


def test_intravariable_keeps_every_grid_row(raw, gridded):
    in_imperfekt = imperfekt(gridded).intravariable
    standalone = IntravariableImperfection(
        df=gridded, cols=list(VITALS), save_path=None, renderer=None
    )
    for iv in (in_imperfekt, standalone):
        iv.case_metrics(save_results=False)
    assert_frame_equal(
        sorted_metrics(in_imperfekt.results.cm_case_metrics).sort(["id", "variable"]),
        sorted_metrics(standalone.results.cm_case_metrics).sort(["id", "variable"]),
    )

    on_raw = imperfekt(raw).intravariable.case_metrics(save_results=False)
    grid_pct = in_imperfekt.results.cm_case_metrics.filter(pl.col("id") != EMPTY_ID)
    assert grid_pct["indicated_pct"].mean() > on_raw.results.cm_case_metrics["indicated_pct"].mean()


# --------------------------------------------------------------------------- #
# Edge cases
# --------------------------------------------------------------------------- #


def test_case_without_occasions_appears_in_every_aspect_with_null_metrics(gridded):
    imp = imperfekt(gridded)
    long = imp.case_metrics()

    empty = long.filter(pl.col("id") == EMPTY_ID)
    assert set(empty["aspect"]) == {"preliminary", "intravariable", "intervariable", "irregularity"}
    # Nothing is defined without an occasion, except the intravariable imperfection burden.
    for aspect in ("preliminary", "intervariable", "irregularity"):
        assert (
            empty.filter(pl.col("aspect") == aspect)["value"].null_count()
            == empty.filter(pl.col("aspect") == aspect).height
        ), aspect
    burden = empty.filter(pl.col("metric") == "indicated_pct")
    assert burden.height == len(VITALS) and (burden["value"] == 100.0).all()


def test_plausibility_occasions_come_from_raw_values(gridded):
    # A row whose only value is implausible is still a measurement, hence an occasion.
    implausible_at = gridded.filter(pl.col("id") == "c0")["clock"][1]
    df = gridded.with_columns(
        pl.when((pl.col("id") == "c0") & (pl.col("clock") == implausible_at))
        .then(pl.lit(None, dtype=pl.Float64))
        .otherwise(pl.col(c))
        .alias(c)
        for c in ["sbp", "o2sat"]
    ).with_columns(
        pl.when((pl.col("id") == "c0") & (pl.col("clock") == implausible_at))
        .then(1000.0)
        .otherwise(pl.col("hr"))
        .alias("hr")
    )
    imp = imperfekt(
        df,
        imperfection="plausibility",
        plausibility_method=None,
        plausibility_reference_ranges={"hr": (0, 300)},
    )
    iv = imp.intervariable
    n_occasions = df.filter(masking.occasion_filter(VITALS)).height
    assert iv.df.height == n_occasions
    assert iv.mask.height == n_occasions
    flagged = iv.mask.filter((pl.col("id") == "c0") & (pl.col("clock") == implausible_at))
    assert flagged.height == 1 and flagged["hr"][0] == 1


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #


def annotated(df: pl.DataFrame) -> pl.DataFrame:
    """Two groups of four measured cases each; the empty case joins group A."""
    group_a = {f"c{i}" for i in range(0, N_CASES, 2)} | {EMPTY_ID}
    return df.with_columns(
        pl.when(pl.col("id").is_in(group_a)).then(pl.lit("A")).otherwise(pl.lit("B")).alias("label")
    )


@pytest.mark.parametrize("rows", ["occasions", "all"])
def test_grouped_analysis_passes_rows_through(gridded, rows):
    full = imperfekt(annotated(gridded), intervariable_rows=rows)
    full.run_grouped_analysis(
        annotation_col="label", save_results=False, cheap_mode=True, analysis_mode="full"
    )
    assert full.group_results
    assert all(child.intervariable.rows == rows for child in full.group_results.values())

    imp = imperfekt(annotated(gridded), intervariable_rows=rows)
    imp.run_grouped_analysis(annotation_col="label", save_results=False, n_bootstrap=50)

    irregularity = imp.group_comparison_results.filter(pl.col("aspect") == "irregularity")
    assert irregularity.height == 4
    skipped = irregularity["skipped_reason"].drop_nulls().to_list()
    assert not any("zero variance" in reason for reason in skipped)
    # One imperfection family across intra-, intervariable and irregularity.
    families = imp.group_comparison_results.group_by("family").agg(pl.col("aspect").unique())
    imperfection = families.filter(pl.col("family") == "imperfection")["aspect"][0].to_list()
    assert set(imperfection) == {"intravariable", "intervariable", "irregularity"}


def test_event_analysis_passes_rows_through(gridded, monkeypatch):
    # Only the construction of the event-split instances is under test. The analyses the
    # event run chains afterwards are stubbed out (several need pandas/pyarrow).
    stubbed = {
        Preliminary: ("describe_df", "multivariate_normality", "shapiro_wilk", "correlation"),
        IntravariableImperfection: ("column_statistics", "date_time_statistics"),
        IntervariableImperfection: (
            "row_statistics",
            "symmetric_correlation",
            "mcar_test",
            "asymmetric_correlation",
        ),
    }
    for cls, names in stubbed.items():
        for name in names:
            monkeypatch.setattr(cls, name, lambda self, **kwargs: self)
    imp = imperfekt(gridded, intervariable_rows="all")
    events = gridded.filter(pl.col("id") == "c0").head(1).select(["id", "clock"])
    imp.run_event_based_analysis(events_df=events, window_size=5, save_results=False)
    assert all(child.intervariable.rows == "all" for child in imp.event_results.values())


def test_cross_aspect_correlation_joins_unequal_case_sets(gridded):
    imp = imperfekt(gridded)
    table = imp.cross_aspect_correlation(save_results=False)
    assert table.height > 0

    n_measured = N_CASES
    n_all = N_CASES + 1
    involves = pl.col("aspect_1").is_in(["intervariable", "irregularity"]) | pl.col(
        "aspect_2"
    ).is_in(["intervariable", "irregularity"])
    assert table.filter(involves)["n_complete_cases"].max() <= n_measured
    intra_only = table.filter(
        (pl.col("aspect_1") == "intravariable") & (pl.col("aspect_2") == "intravariable")
    )
    assert intra_only["n_complete_cases"].max() == n_all
