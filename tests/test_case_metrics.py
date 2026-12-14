"""Case-level metrics as a standalone product: one long table, every case in every aspect."""

import itertools
import math
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from imperfekt import (
    Imperfekt,
    Intervariable,
    Intravariable,
    Irregularity,
    Preliminary,
    case_metrics,
    datasets,
)

ASPECT_CLASSES = {
    "preliminary": Preliminary,
    "intravariable": Intravariable,
    "intervariable": Intervariable,
    "irregularity": Irregularity,
}
PER_VARIABLE_ASPECTS = {"preliminary", "intravariable"}
KEY = ["id", "aspect", "variable", "metric"]
T0 = datetime(2024, 1, 1)


@pytest.fixture(autouse=True)
def _no_plot_windows(monkeypatch):
    monkeypatch.setattr(matplotlib.pyplot, "show", lambda *a, **k: None)
    plt.close("all")


def _sorted(long: pl.DataFrame) -> pl.DataFrame:
    return long.sort(KEY, nulls_last=True)


def _value(long: pl.DataFrame, id_, aspect, metric, variable=None):
    rows = long.filter(
        (pl.col("id") == id_)
        & (pl.col("aspect") == aspect)
        & (pl.col("metric") == metric)
        & (pl.col("variable").is_null() if variable is None else pl.col("variable") == variable)
    )
    assert rows.height == 1, f"expected exactly one row for {(id_, aspect, variable, metric)}"
    return rows["value"][0]


def _case(id_: str, minutes: list[float], **columns: list) -> pl.DataFrame:
    """One case with rows at the given minute offsets; columns are value lists (None = missing)."""
    n = len(minutes)
    return pl.DataFrame(
        {
            "id": [id_] * n,
            "clock": [T0 + timedelta(minutes=m) for m in minutes],
            "clock_no": list(range(1, n + 1)),
            **{c: pl.Series(v, dtype=pl.Float64) for c, v in columns.items()},
        }
    )


def _missingness_df() -> pl.DataFrame:
    return datasets.mcar_df(n_cases=12, n_steps=(5, 30), p=0.4, irregular=True, seed=1)


# --------------------------------------------------------------------------- #
# 1. Independent of the cohort
# --------------------------------------------------------------------------- #


def test_case_metrics_do_not_depend_on_the_cohort():
    df = _missingness_df()
    subset = sorted(df["id"].unique().to_list())[:5]

    from_cohort = case_metrics(df).filter(pl.col("id").is_in(subset))
    from_subset = case_metrics(df.filter(pl.col("id").is_in(subset)))

    assert from_cohort.height > 0
    assert_frame_equal(_sorted(from_cohort), _sorted(from_subset))


# --------------------------------------------------------------------------- #
# 2. Same case set in every aspect
# --------------------------------------------------------------------------- #


def _edge_case_frame() -> pl.DataFrame:
    full = [0, 1, 2, 3, 4, 5]
    return pl.concat(
        [
            _case("full1", full, a=[1, None, 3, 4, None, 6], b=[1, 2, 3, None, 5, 6]),
            _case("full2", full, a=[1, 2, None, None, 5, 6], b=[None, 2, 3, 4, 5, None]),
            # a single occasion: no interval, no gap
            _case("one", full[:4], a=[None, 2, None, None], b=[None, 2, None, None]),
            # not a single occasion
            _case("none", full[:4], a=[None] * 4, b=[None] * 4),
        ]
    )


def test_every_case_appears_in_every_aspect_with_null_where_undefined():
    long = case_metrics(_edge_case_frame())
    ids = ["full1", "full2", "one", "none"]

    for aspect, cls in ASPECT_CLASSES.items():
        variables = ["a", "b"] if aspect in PER_VARIABLE_ASPECTS else [None]
        expected = set(itertools.product(ids, variables, cls.CASE_METRIC_COLS))
        part = long.filter(pl.col("aspect") == aspect)
        got = set(zip(part["id"], part["variable"], part["metric"], strict=True))
        assert got == expected, f"{aspect}: case x variable x metric set differs"
        assert part.height == len(expected), f"{aspect}: duplicate rows"

    for id_ in ("one", "none"):
        for metric in Irregularity.CASE_METRIC_COLS:
            assert _value(long, id_, "irregularity", metric) is None
        for var in ("a", "b"):
            for metric in ("gap_entropy", "gap_adh_rate"):
                assert _value(long, id_, "intravariable", metric, var) is None
    for metric in Intervariable.CASE_METRIC_COLS:
        assert _value(long, "none", "intervariable", metric) is None
    for var in ("a", "b"):
        for metric in Preliminary.CASE_METRIC_COLS:
            if metric == "value_n":  # a count: 0, not null (see test_value_n_counts_...)
                continue
            assert _value(long, "none", "preliminary", metric, var) is None


# --------------------------------------------------------------------------- #
# 3. Long format
# --------------------------------------------------------------------------- #


def test_long_format_columns_types_and_metrics():
    df = _missingness_df()
    long = case_metrics(df)

    assert long.columns == ["id", "aspect", "variable", "metric", "value"]
    assert long.schema["value"] == pl.Float64
    assert set(long["aspect"].unique()) == set(ASPECT_CLASSES)
    for aspect, cls in ASPECT_CLASSES.items():
        part = long.filter(pl.col("aspect") == aspect)
        assert set(part["metric"].unique()) == set(cls.CASE_METRIC_COLS), aspect
        has_variable = part["variable"].null_count() == 0
        assert has_variable == (aspect in PER_VARIABLE_ASPECTS), aspect
        if aspect not in PER_VARIABLE_ASPECTS:
            assert part["variable"].null_count() == part.height


def test_imperfekt_case_metrics_returns_and_stores_the_long_table():
    df = _missingness_df()
    imp = Imperfekt(df, renderer=None, save_path=None)
    long = imp.case_metrics()

    assert imp.case_metrics_table is long
    assert_frame_equal(_sorted(long), _sorted(case_metrics(df)))


# --------------------------------------------------------------------------- #
# 4. Pure: no figures, no files, no output
# --------------------------------------------------------------------------- #


def test_case_metrics_is_pure(tmp_path, monkeypatch, capsys):
    df = _missingness_df()
    monkeypatch.chdir(tmp_path)
    plt.close("all")
    assert plt.get_fignums() == []
    capsys.readouterr()

    case_metrics(df)

    assert plt.get_fignums() == []
    assert list(tmp_path.iterdir()) == []
    captured = capsys.readouterr()
    assert captured.out == ""


# --------------------------------------------------------------------------- #
# 5. Unified math
# --------------------------------------------------------------------------- #


def test_single_gap_gives_null_entropy_and_adherence():
    df = pl.concat(
        [
            # one gap of 4 minutes between two observations
            _case("one_gap", [0, 1, 2, 3, 4], a=[1, None, None, None, 5], b=[1, 2, 3, 4, 5]),
            # two gaps (2 and 3 minutes)
            _case("two_gaps", [0, 1, 2, 3, 4, 5], a=[1, None, 3, None, None, 6], b=[1] * 6),
        ]
    )
    long = case_metrics(df)

    for metric in ("gap_entropy", "gap_adh_rate"):
        assert _value(long, "one_gap", "intravariable", metric, "a") is None
        assert _value(long, "two_gaps", "intravariable", metric, "a") is not None


def test_interval_qcod_uses_linear_interpolation():
    durations = np.array([60, 120, 240, 480, 960, 1920], dtype=float)  # seconds
    minutes = [0, *np.cumsum(durations) / 60]
    n = len(minutes)
    df = _case("q", minutes, a=[1.0] * n, b=[1.0] * n)

    q25, q75 = np.percentile(durations, [25, 75])  # numpy default: linear
    expected = (q75 - q25) / (q75 + q25)
    n25, n75 = np.percentile(durations, [25, 75], method="nearest")
    assert expected != pytest.approx((n75 - n25) / (n75 + n25)), "data must tell the methods apart"

    got = _value(case_metrics(df), "q", "irregularity", "interval_qcod")
    assert got == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("clock_no_col", ["clock_no", "tick"])
def test_centroid_with_one_observed_value(clock_no_col):
    # Ticks 0..5 minutes; "a" is observed only at minute 2, so ticks 0, 1, 3, 4, 5 are missing.
    df = _case("c", list(range(6)), a=[None, None, 7.0, None, None, None], b=[1.0] * 6)
    df = df.rename({"clock_no": clock_no_col})

    long = case_metrics(df, clock_no_col=clock_no_col)

    positions = np.array([0, 1, 3, 4, 5]) / 5  # on the case's [0, 1] timeline
    assert _value(long, "c", "intravariable", "indicated_centroid", "a") == pytest.approx(
        positions.mean(), rel=1e-9
    )
    assert _value(long, "c", "intravariable", "indicated_centroid", "b") is None  # nothing missing


def _reference_entropy_adherence(durations, bin_seconds=60.0, tolerance=0.5):
    bins = np.round(np.asarray(durations) / bin_seconds).astype(int)
    values, counts = np.unique(bins, return_counts=True)
    p = counts / counts.sum()
    entropy = -(p * np.log2(p)).sum() / np.log2(len(values))
    dominant = values[counts == counts.max()].max() * bin_seconds
    adherence = np.mean(
        (np.asarray(durations) >= dominant * (1 - tolerance))
        & (np.asarray(durations) <= dominant * (1 + tolerance))
    )
    return entropy, adherence


def test_gaps_and_intervals_share_entropy_and_adherence():
    durations_min = [2, 3, 2, 3, 2, 5, 2]
    observed = [0, *(int(m) for m in np.cumsum(durations_min))]
    ticks = list(range(observed[-1] + 1))
    a_on_grid = [1.0 if t in observed else None for t in ticks]
    # Mask side: gaps between observations of "a" last 2, 3, 2, 3, 2, 5, 2 minutes.
    with_gaps = _case("x", ticks, a=a_on_grid, b=[1.0] * len(ticks))
    # Time-grid side: the same durations as intervals between occasions.
    with_intervals = _case("x", observed, a=[1.0] * len(observed), b=[1.0] * len(observed))

    gaps = case_metrics(with_gaps)
    intervals = case_metrics(with_intervals)
    gap_entropy = _value(gaps, "x", "intravariable", "gap_entropy", "a")
    gap_adh = _value(gaps, "x", "intravariable", "gap_adh_rate", "a")
    interval_entropy = _value(intervals, "x", "irregularity", "interval_entropy")
    interval_adh = _value(intervals, "x", "irregularity", "interval_adh_rate")

    entropy, adherence = _reference_entropy_adherence([60.0 * d for d in durations_min])
    assert gap_entropy == pytest.approx(entropy, rel=1e-9)
    assert gap_adh == pytest.approx(adherence, rel=1e-9)
    assert interval_entropy == pytest.approx(gap_entropy, rel=1e-12)
    assert interval_adh == pytest.approx(gap_adh, rel=1e-12)


# --------------------------------------------------------------------------- #
# 6. Snapshot of the v0.8.0 per-aspect case metrics
# --------------------------------------------------------------------------- #

SNAPSHOT = Path(__file__).parent / "data" / "case_metrics_v0.8.0.csv"
# Must equal the arguments in tests/data/make_case_metrics_snapshot.py.
SNAPSHOT_DF_ARGS = dict(n_cases=40, n_steps=(2, 40), p=0.3, irregular=True, seed=0)


def _as_dict(long: pl.DataFrame) -> dict:
    return {
        (r["id"], r["aspect"], r["variable"], r["metric"]): r["value"]
        for r in long.iter_rows(named=True)
    }


def _same(new, old) -> bool:
    if new is None or old is None:
        return new is None and old is None
    if math.isnan(new) or math.isnan(old):
        return math.isnan(new) and math.isnan(old)
    return math.isclose(new, old, rel_tol=1e-9, abs_tol=1e-12)


def _gap_counts(df: pl.DataFrame, cols: list[str]) -> dict:
    """Number of gaps per (id, variable): consecutive observations with a missing tick between."""
    long = (
        df.sort("id", "clock")
        .with_columns(pl.int_range(pl.len()).over("id").alias("_tick"))
        .unpivot(cols, index=["id", "clock", "_tick"], variable_name="variable")
        .filter(pl.col("value").is_not_null())
        .with_columns(
            pl.col("_tick").diff().over("id", "variable").alias("_dtick"),
            pl.col("clock").diff().over("id", "variable").dt.total_seconds().alias("_dt"),
        )
        .filter((pl.col("_dtick") > 1) & (pl.col("_dt") > 0))
        .group_by("id", "variable")
        .len()
    )
    return {(r["id"], r["variable"]): r["len"] for r in long.iter_rows(named=True)}


def _linear_interval_qcod(df: pl.DataFrame, cols: list[str]) -> dict:
    occasions = df.filter(pl.any_horizontal(pl.col(c).is_not_null() for c in cols))
    out = {}
    for id_, part in occasions.sort("id", "clock").group_by("id"):
        seconds = part["clock"].diff().dt.total_seconds().drop_nulls().to_numpy()
        seconds = seconds[seconds > 0]
        q25, q75 = np.percentile(seconds, [25, 75])  # linear
        out[id_[0]] = (q75 - q25) / (q75 + q25)
    return out


def test_case_metrics_match_v080_snapshot_except_intended_changes():
    df = datasets.mcar_df(**SNAPSHOT_DF_ARGS)
    cols = [c for c in df.columns if c not in {"id", "clock"}]
    old = _as_dict(pl.read_csv(SNAPSHOT, schema_overrides={"value": pl.Float64}))
    from imperfekt.analysis.case_metrics import LEVEL_METRICS

    # Level metrics and value_n are new after 0.8.0 and have no snapshot counterpart.
    added = LEVEL_METRICS | {"value_n"}
    new = {k: v for k, v in _as_dict(case_metrics(df)).items() if k[3] not in added}

    # Rule (d): rows that did not exist before. In this dataset every case has at least two
    # occasions, so the case sets were already complete and no row may appear or vanish.
    assert set(new) == set(old)

    gaps = _gap_counts(df, cols)
    qcod_linear = _linear_interval_qcod(df, cols)
    n_missing = {v: df[v].null_count() for v in cols}
    span = df.group_by("id").agg((pl.col("clock").max() - pl.col("clock").min()).dt.total_seconds())
    span = dict(zip(span["id"], span["clock"], strict=True))
    missing_per_case = {
        (r["id"], r["variable"]): r["len"]
        for r in df.unpivot(cols, index=["id"], variable_name="variable")
        .filter(pl.col("value").is_null())
        .group_by("id", "variable")
        .len()
        .iter_rows(named=True)
    }
    assert sum(n_missing.values()) > 0

    mismatches = []
    for key, old_value in old.items():
        id_, aspect, variable, metric = key
        new_value = new[key]

        # Rule (a): fewer than two gaps -> entropy and adherence are now null instead of the
        # degenerate 0 / 1 that a single gap used to give.
        if aspect == "intravariable" and metric in {"gap_entropy", "gap_adh_rate"}:
            if gaps.get((id_, variable), 0) == 1:
                assert new_value is None, key
                continue

        # Rule (b): interval_qcod is computed with linear interpolation now (was "nearest").
        # Where the two coincide the snapshot value must still match; where they differ the
        # new value is checked against an independent linear reference instead.
        if aspect == "irregularity" and metric == "interval_qcod":
            if not _same(qcod_linear[id_], old_value):
                assert _same(new_value, qcod_linear[id_]), key
                continue

        # Rule (c): indicated_centroid used to be null without two observed values; it is now
        # defined whenever a value is missing and the case has a non-zero time span.
        if aspect == "intravariable" and metric == "indicated_centroid" and old_value is None:
            defined = missing_per_case.get((id_, variable), 0) > 0 and span[id_] > 0
            assert (new_value is not None) == defined, key
            continue

        if not _same(new_value, old_value):
            mismatches.append((key, old_value, new_value))

    assert not mismatches, f"{len(mismatches)} rows differ from the snapshot, e.g. {mismatches[:5]}"


# --------------------------------------------------------------------------- #
# 7. Aspect classes need no plotting prerequisites
# --------------------------------------------------------------------------- #


def _small_df() -> pl.DataFrame:
    return datasets.mcar_df(n_cases=8, n_steps=(10, 20), p=0.3, seed=2)


def test_intervariable_case_metrics_without_row_statistics():
    iv = Intervariable(df=_small_df(), save_path=None, renderer=None)
    plt.close("all")

    iv.case_metrics(save_results=False)

    assert iv.results.cm_case_metrics is not None and iv.results.cm_case_metrics.height > 0
    assert plt.get_fignums() == []


def test_intravariable_case_metrics_without_column_and_gap_statistics():
    iv = Intravariable(df=_small_df(), save_path=None, renderer=None)
    plt.close("all")

    iv.case_metrics(save_results=False)

    assert iv.results.cm_case_metrics is not None and iv.results.cm_case_metrics.height > 0
    assert iv.results.gs_gaps_observation_runs is None  # gap_statistics() was not called
    assert plt.get_fignums() == []


# --------------------------------------------------------------------------- #
# 8. Level metrics: never a stratify axis, tested by compare_groups only with include_levels
# --------------------------------------------------------------------------- #


def test_gap_median_seconds_is_the_median_gap_length():
    df = pl.concat(
        [
            # gaps of 60, 120 and 300 seconds between consecutive observations of "a"
            _case("gaps", [0, 0.5, 1, 2, 3, 4, 8], a=[1, None, 1, None, 1, None, 1], b=[1.0] * 7),
            _case("no_gap", [0, 1, 2], a=[1.0] * 3, b=[1.0] * 3),
        ]
    )
    long = case_metrics(df)

    assert _value(long, "gaps", "intravariable", "gap_median_seconds", "a") == pytest.approx(120.0)
    assert _value(long, "gaps", "intravariable", "gap_median_seconds", "b") is None
    assert _value(long, "no_gap", "intravariable", "gap_median_seconds", "a") is None


def test_interval_median_seconds_is_the_median_interval_between_occasions():
    df = pl.concat(
        [
            _case("many", [0, 1, 3, 8], a=[1.0] * 4, b=[1.0] * 4),  # 60, 120, 300 seconds
            _case("single", [0, 1, 2], a=[None, 1, None], b=[None, None, None]),
        ]
    )
    long = case_metrics(df)

    assert _value(long, "many", "irregularity", "interval_median_seconds") == pytest.approx(120.0)
    assert _value(long, "single", "irregularity", "interval_median_seconds") is None


def test_level_metrics_constant_and_class_metric_lists():
    from imperfekt.analysis.case_metrics import LEVEL_METRICS

    gap_levels = {"gap_median_seconds", "gap_dominant_seconds"}
    interval_levels = {"interval_median_seconds", "interval_dominant_seconds"}
    assert LEVEL_METRICS == frozenset(gap_levels | interval_levels)
    assert gap_levels <= set(Intravariable.CASE_METRIC_COLS)
    assert interval_levels <= set(Irregularity.CASE_METRIC_COLS)


def test_stratify_never_uses_a_level_metric_as_axis():
    from imperfekt import stratify
    from imperfekt.analysis.case_metrics import LEVEL_METRICS

    long = case_metrics(
        datasets.mcar_df(n_cases=40, n_steps=(2, 40), p=0.3, irregular=True, seed=0)
    )
    variables = sorted(long.filter(pl.col("aspect") == "intravariable")["variable"].unique())
    calls = [("intervariable", None), ("irregularity", None), ("cross_variable", None)]
    calls += [("intravariable", v) for v in variables]

    for aspect, variable in calls:
        kw = {"variable": variable} if variable else {}
        _, thresholds = stratify(long, aspect, **kw)
        for axis in (thresholds["axis_x"], thresholds["axis_y"]):
            assert axis is not None, (aspect, variable)
            assert not any(axis == m or axis.endswith(f"_{m}") for m in LEVEL_METRICS), axis


def test_compare_groups_has_no_rows_for_level_metrics():
    from imperfekt import compare_groups
    from imperfekt.analysis.case_metrics import LEVEL_METRICS

    df = datasets.mcar_df(n_cases=30, n_steps=(5, 30), p=0.3, irregular=True, seed=0)
    ids = sorted(df["id"].unique())
    groups = pl.DataFrame({"id": ids, "group": [f"g{i % 3}" for i in range(len(ids))]})
    long = case_metrics(df)
    assert set(long["metric"]) & LEVEL_METRICS == LEVEL_METRICS  # the metrics exist

    descriptives, results, posthoc = compare_groups(long, groups, n_bootstrap=50)

    for frame in (descriptives, results, posthoc):
        assert frame.height > 0 or frame is posthoc
        assert frame.filter(pl.col("metric").is_in(LEVEL_METRICS)).height == 0


def test_dominant_seconds_is_the_dominant_bin_and_null_where_adherence_is_null():
    df = pl.concat(
        [
            # gaps of 60, 60 and 300 seconds: dominant 60, median 60
            _case("g", [0, 0.5, 1, 1.5, 2, 3, 8], a=[1, None, 1, None, 1, None, 1], b=[1.0] * 7),
            # a tie between 60 and 120 seconds: the longest bin wins
            _case("tie", [0, 0.5, 1, 2, 3], a=[1, None, 1, None, 1], b=[1.0] * 5),
            # a single gap: median defined, dominant and adherence null (min_intervals=2)
            _case("one", [0, 0.5, 1], a=[1, None, 1], b=[1.0] * 3),
            # intervals of 60, 60, 120 and 300 seconds: dominant 60, median 90
            _case("i", [0, 1, 2, 4, 9], a=[1.0] * 5, b=[1.0] * 5),
            # a single interval: median defined, dominant null
            _case("j", [0, 1], a=[1.0] * 2, b=[1.0] * 2),
        ]
    )
    long = case_metrics(df)
    gap = lambda id_, m: _value(long, id_, "intravariable", m, "a")  # noqa: E731
    interval = lambda id_, m: _value(long, id_, "irregularity", m)  # noqa: E731

    assert gap("g", "gap_dominant_seconds") == pytest.approx(60.0)
    assert gap("g", "gap_median_seconds") == pytest.approx(60.0)
    assert gap("tie", "gap_dominant_seconds") == pytest.approx(120.0)
    assert gap("one", "gap_median_seconds") == pytest.approx(60.0)
    assert gap("one", "gap_dominant_seconds") is None
    assert gap("one", "gap_adh_rate") is None

    assert interval("i", "interval_dominant_seconds") == pytest.approx(60.0)
    assert interval("i", "interval_median_seconds") == pytest.approx(90.0)
    assert interval("j", "interval_median_seconds") == pytest.approx(60.0)
    assert interval("j", "interval_dominant_seconds") is None
    assert interval("j", "interval_adh_rate") is None


# --------------------------------------------------------------------------- #
# 9. value_n: absolute number of measurements per case and variable
# --------------------------------------------------------------------------- #


def test_value_n_counts_the_observed_values_and_is_zero_without_any():
    long = case_metrics(_edge_case_frame())

    assert _value(long, "full1", "preliminary", "value_n", "a") == 4
    assert _value(long, "full2", "preliminary", "value_n", "b") == 4
    assert _value(long, "one", "preliminary", "value_n", "a") == 1
    assert _value(long, "none", "preliminary", "value_n", "a") == 0
    assert _value(long, "none", "preliminary", "value_n", "b") == 0


def test_value_n_matches_an_independent_count_on_a_cohort():
    df = _missingness_df()
    cols = [c for c in df.columns if c not in {"id", "clock"}]
    reference = (
        df.group_by("id")
        .agg(pl.col(cols).is_not_null().sum())
        .unpivot(cols, index="id", variable_name="variable", value_name="expected")
    )
    long = case_metrics(df).filter(
        (pl.col("aspect") == "preliminary") & (pl.col("metric") == "value_n")
    )

    joined = reference.join(long, on=["id", "variable"], how="full", coalesce=True)
    assert joined.height == reference.height == long.height
    assert (joined["expected"].cast(pl.Float64) == joined["value"]).all()


def test_preliminary_class_stores_value_n():
    df = _small_df()
    pre = Preliminary(df=df, save_path=None, renderer=None)

    pre.case_metrics(save_results=False)

    table = pre.results.cm_case_metrics
    assert "value_n" in table.columns
    first = sorted(df["id"].unique())[0]
    var = next(c for c in df.columns if c not in {"id", "clock"})
    n = df.filter(pl.col("id") == first)[var].drop_nulls().len()
    row = table.filter((pl.col("id") == first) & (pl.col("variable") == var))
    assert row["value_n"][0] == n
