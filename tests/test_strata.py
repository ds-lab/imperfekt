"""stratify(): strata as a pure function of the long case-metrics table."""

import copy
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import polars as pl
import pytest

from imperfekt import case_metrics, datasets, stratify

SNAPSHOT = Path(__file__).parent / "data" / "strata_v0.8.0.csv"
ASPECTS = ["intravariable", "intervariable", "irregularity", "cross_variable"]


@pytest.fixture(autouse=True)
def _no_plot_windows(monkeypatch):
    monkeypatch.setattr(matplotlib.pyplot, "show", lambda *a, **k: None)
    plt.close("all")


@pytest.fixture(scope="module")
def cohort() -> pl.DataFrame:
    df = datasets.mcar_df(n_cases=40, n_steps=(2, 40), p=0.3, irregular=True, seed=0)
    return case_metrics(df)


@pytest.fixture(scope="module")
def snapshot() -> pl.DataFrame:
    return pl.read_csv(SNAPSHOT, schema_overrides={"variable": pl.String})


def _variables(cohort: pl.DataFrame) -> list[str]:
    return sorted(cohort.filter(pl.col("aspect") == "intravariable")["variable"].unique())


def _calls(cohort: pl.DataFrame) -> list[tuple[str, str | None]]:
    """(aspect, variable) of every stratification: one per variable for intravariable."""
    others = [(a, None) for a in ASPECTS if a != "intravariable"]
    return others + [("intravariable", v) for v in _variables(cohort)]


def _stratify(cohort, aspect, variable, **kwargs):
    kw = {"variable": variable} if variable is not None else {}
    return stratify(cohort, aspect, **kw, **kwargs)


def _approx_equal(actual, expected) -> bool:
    if actual is None or expected is None:
        return actual is None and expected is None
    return actual == pytest.approx(expected, rel=1e-9)


def _keys(aspect: str) -> list[str]:
    return ["id", "variable"] if aspect == "intravariable" else ["id"]


# --------------------------------------------------------------------------- #
# 8. Fitted strata reproduce the v0.8.0 snapshot
# --------------------------------------------------------------------------- #


def test_snapshot_covers_every_stratification(cohort, snapshot):
    assert snapshot.select("aspect", "variable").unique().height == len(_calls(cohort))


@pytest.mark.parametrize("aspect", ASPECTS)
def test_fitted_strata_match_snapshot(cohort, snapshot, aspect):
    variables = _variables(cohort) if aspect == "intravariable" else [None]
    for variable in variables:
        labels, thresholds = _stratify(cohort, aspect, variable)
        expected = snapshot.filter(
            (pl.col("aspect") == aspect)
            & (pl.col("variable").is_null() if variable is None else pl.col("variable") == variable)
        )
        assert expected.height > 0
        assert set(thresholds) == {"axis_x", "axis_y", "x", "y"}
        for axis in ("axis_x", "axis_y"):
            assert thresholds[axis] == expected[axis][0]
        for value in ("x", "y"):
            assert _approx_equal(thresholds[value], expected[value][0]), (aspect, variable, value)

        assert labels["stratum"].dtype == pl.String
        assert set(labels.columns) == set(_keys(aspect)) | {"stratum"}
        assert labels.height == expected.height
        joined = labels.join(expected, on=_keys(aspect), how="inner", suffix="_snapshot")
        assert joined.height == expected.height
        mismatch = joined.filter(~pl.col("stratum").eq_missing(pl.col("stratum_snapshot")))
        assert mismatch.height == 0, (aspect, variable)


# --------------------------------------------------------------------------- #
# 9. Applying given thresholds
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("aspect", ASPECTS)
def test_applied_thresholds_give_the_cohort_labels_of_a_subset(cohort, aspect):
    ids = sorted(cohort["id"].unique())
    subset = ids[::2]
    variables = _variables(cohort) if aspect == "intravariable" else [None]
    for variable in variables:
        cohort_labels, thresholds = _stratify(cohort, aspect, variable)
        before = copy.deepcopy(thresholds)

        sub_labels, returned = _stratify(
            cohort.filter(pl.col("id").is_in(subset)), aspect, variable, thresholds=thresholds
        )

        assert returned is thresholds
        assert returned == before
        expected = cohort_labels.filter(pl.col("id").is_in(subset))
        assert sub_labels.height == expected.height == len(subset)
        keys = _keys(aspect)
        assert sub_labels.sort(keys).equals(expected.sort(keys))


# --------------------------------------------------------------------------- #
# 9b. Argument validation
# --------------------------------------------------------------------------- #


def test_intravariable_requires_a_variable(cohort):
    with pytest.raises(ValueError):
        stratify(cohort, "intravariable")


@pytest.mark.parametrize("aspect", ["intervariable", "irregularity", "cross_variable"])
def test_variable_is_rejected_for_other_aspects(cohort, aspect):
    with pytest.raises(ValueError):
        stratify(cohort, aspect, variable="heartrate")


def test_unknown_aspect_is_rejected(cohort):
    with pytest.raises(ValueError):
        stratify(cohort, "preliminary")
    with pytest.raises(ValueError):
        stratify(cohort, "nonsense")


# --------------------------------------------------------------------------- #
# Purity
# --------------------------------------------------------------------------- #


def test_stratify_creates_no_figure_and_no_file(cohort, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    plt.close("all")
    for aspect, variable in _calls(cohort):
        _stratify(cohort, aspect, variable)
    assert plt.get_fignums() == []
    assert list(tmp_path.iterdir()) == []
