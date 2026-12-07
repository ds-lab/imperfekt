"""compare_groups() on the long case-metrics table and the grouped-analysis modes."""

import importlib.util
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import polars as pl
import pytest
from polars.testing import assert_series_equal

from imperfekt import Imperfekt, case_metrics, compare_groups

DATA = Path(__file__).parent / "data"
N_BOOTSTRAP = 200
SORT_KEYS = {
    "descriptives": ["aspect", "variable", "metric", "group"],
    "results": ["aspect", "variable", "metric"],
    "posthoc": ["aspect", "variable", "metric", "group_1", "group_2"],
}


def _load_generator():
    path = DATA / "make_group_comparison_snapshot.py"
    spec = importlib.util.spec_from_file_location("make_group_comparison_snapshot", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


generator = _load_generator()
COLS = generator.COLS


@pytest.fixture(autouse=True)
def _no_plot_windows(monkeypatch):
    monkeypatch.setattr(matplotlib.pyplot, "show", lambda *a, **k: None)
    plt.close("all")


@pytest.fixture(scope="module")
def df() -> pl.DataFrame:
    return generator.grouped_dataset()


@pytest.fixture(scope="module")
def groups(df) -> pl.DataFrame:
    return df.select("id", "group").unique()


@pytest.fixture(scope="module")
def cohort(df) -> pl.DataFrame:
    return case_metrics(df, cols=COLS)


@pytest.fixture(scope="module")
def compared(cohort, groups):
    return compare_groups(cohort, groups, n_bootstrap=N_BOOTSTRAP)


def _assert_matches(actual: pl.DataFrame, expected: pl.DataFrame, keys: list[str]) -> None:
    """Row-order independent; floats at rtol 1e-9; nulls and NaN compare equal."""
    expected = expected.select(pl.col(c).cast(actual.schema[c]) for c in actual.columns)
    assert set(actual.columns) == set(expected.columns)
    a = actual.sort(keys, nulls_last=True)
    e = expected.sort(keys, nulls_last=True)
    assert a.height == e.height
    for col in a.columns:
        if a.schema[col].is_float():
            assert_series_equal(
                a[col], e[col], rel_tol=1e-9, abs_tol=0, check_names=False, check_exact=False
            )
        else:
            assert a[col].to_list() == e[col].to_list(), col


def _snapshot(name: str, like: pl.DataFrame) -> pl.DataFrame:
    return pl.read_csv(
        DATA / f"group_comparison_v0.8.0_{name}.csv",
        schema_overrides={"variable": pl.String},
        infer_schema_length=None,
    ).select(pl.col(c) for c in like.columns)


# --------------------------------------------------------------------------- #
# 10. compare_groups reproduces the v0.8.0 metrics mode
# --------------------------------------------------------------------------- #


def test_snapshot_has_posthoc_rows():
    posthoc = pl.read_csv(DATA / "group_comparison_v0.8.0_posthoc.csv")
    assert posthoc.height > 0


@pytest.mark.parametrize("position, name", [(0, "descriptives"), (1, "results"), (2, "posthoc")])
def test_compare_groups_matches_snapshot(compared, position, name):
    actual = compared[position]
    assert actual.height > 0
    _assert_matches(actual, _snapshot(name, actual), SORT_KEYS[name])


# --------------------------------------------------------------------------- #
# 11. metrics mode: case metrics once, no per-group objects
# --------------------------------------------------------------------------- #


def test_metrics_mode_computes_case_metrics_once(df, compared, monkeypatch):
    module = sys.modules["imperfekt.analysis.imperfekt"].case_metrics_module
    original = module.case_metrics
    calls = []

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(module, "case_metrics", counting)
    imp = Imperfekt(df, cols=COLS, renderer=None, save_path=None)
    imp.run_grouped_analysis(
        annotation_col="group",
        save_results=False,
        n_bootstrap=N_BOOTSTRAP,
        analysis_mode="metrics",
    )

    assert len(calls) == 1
    assert imp.group_results == {}
    _assert_matches(imp.group_comparison_results, compared[1], SORT_KEYS["results"])
    _assert_matches(imp.group_comparison_descriptives, compared[0], SORT_KEYS["descriptives"])
    _assert_matches(imp.group_comparison_posthoc, compared[2], SORT_KEYS["posthoc"])


# --------------------------------------------------------------------------- #
# 12. full mode: one Imperfekt per group on the cohort mask
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("imperfection", ["missingness", "plausibility"])
def test_full_mode_builds_group_objects_with_sliced_mask(df, imperfection):
    if imperfection == "plausibility":
        # Little's MCAR test (run in full mode) treats null values under a plausibility mask
        # as observed and fails on them; that bug is tracked separately. Fill the nulls so
        # this test checks only the mask slicing.
        df = df.with_columns(pl.col(c).fill_null(pl.col(c).mean()) for c in COLS)
    parent = Imperfekt(df, cols=COLS, imperfection=imperfection, renderer=None, save_path=None)
    cols_before = list(parent.cols)
    parent.run_grouped_analysis(
        annotation_col="group", save_results=False, cheap_mode=True, analysis_mode="full"
    )

    assert parent.cols == cols_before
    groups = sorted(df["group"].unique().to_list())
    assert sorted(parent.group_results) == groups
    for g in groups:
        ids = df.filter(pl.col("group") == g)["id"].unique()
        expected = (
            parent.mask.filter(pl.col("id").is_in(ids.implode()))
            .select("id", "clock", *COLS)
            .sort("id", "clock")
        )
        actual = parent.group_results[g].mask.select("id", "clock", *COLS).sort("id", "clock")
        assert actual.equals(expected), f"group {g}: child mask differs from parent slice"


# --------------------------------------------------------------------------- #
# Purity
# --------------------------------------------------------------------------- #


def test_compare_groups_creates_no_figure_and_no_file(cohort, groups, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    plt.close("all")
    compare_groups(cohort, groups, n_bootstrap=20)
    assert plt.get_fignums() == []
    assert list(tmp_path.iterdir()) == []
