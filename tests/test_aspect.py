"""Shared Aspect base class, renamed classes and build_mask."""

import inspect
from datetime import datetime
from pathlib import Path

import matplotlib
import polars as pl
import pytest

import imperfekt
from imperfekt import Imperfekt, Irregularity, Preliminary, datasets


@pytest.fixture(autouse=True)
def _no_plot_windows(monkeypatch):
    monkeypatch.setattr(matplotlib.pyplot, "show", lambda *a, **k: None)


def _classes() -> list:
    from imperfekt import Intervariable, Intravariable

    return [Intravariable, Intervariable, Irregularity, Preliminary]


def _df() -> pl.DataFrame:
    return datasets.mcar_df(n_cases=4, n_steps=(6, 8), p=0.3, seed=0)


def _shuffled() -> pl.DataFrame:
    return _df().sample(fraction=1.0, shuffle=True, seed=1)


def test_all_four_classes_are_aspects():
    from imperfekt.analysis.aspect import Aspect

    for cls in _classes():
        assert issubclass(cls, Aspect)


def test_renamed_classes_exported_and_old_names_gone():
    assert hasattr(imperfekt, "Intravariable")
    assert hasattr(imperfekt, "Intervariable")
    assert not hasattr(imperfekt, "IntravariableImperfection")
    assert not hasattr(imperfekt, "IntervariableImperfection")


@pytest.mark.parametrize("index", range(4))
def test_pandas_input_is_converted(index):
    cls = _classes()[index]
    obj = cls(df=_df().to_pandas(), renderer=None)
    assert isinstance(obj.df, pl.DataFrame)


@pytest.mark.parametrize("index", range(4))
def test_str_save_path_becomes_path(index, tmp_path):
    cls = _classes()[index]
    obj = cls(df=_df(), save_path=str(tmp_path / "out"), renderer=None)
    assert isinstance(obj.save_path, Path)
    assert obj.save_path == tmp_path / "out"


@pytest.mark.parametrize("index", range(4))
def test_unsorted_input_is_sorted_and_numbered(index):
    cls = _classes()[index]
    obj = cls(df=_shuffled(), renderer=None)
    assert "clock_no" in obj.df.columns
    assert obj.df.equals(obj.df.sort(["id", "clock"]))
    steps = obj.df.group_by("id").agg(pl.col("clock_no").diff().drop_nulls().min())
    assert (steps["clock_no"] == 1).all()


@pytest.mark.parametrize("index", range(4))
def test_default_cols_exclude_id_clock_and_clock_no(index):
    cls = _classes()[index]
    obj = cls(df=_df(), renderer=None)
    assert not {"id", "clock", "clock_no"} & set(obj.cols)


@pytest.mark.parametrize("index", range(4))
def test_run_returns_self_and_save_results_is_first(index):
    cls = _classes()[index]
    params = list(inspect.signature(cls.run).parameters)
    assert params[:2] == ["self", "save_results"]
    obj = cls(df=_df(), renderer=None)
    assert obj.run(save_results=False) is obj


def test_irregularity_html_report_warns_instead_of_crashing():
    irr = Irregularity(df=_df(), renderer=None)
    with pytest.warns(Warning):
        irr.generate_html_report()


def _hand_frame() -> pl.DataFrame:
    clock = [datetime(2024, 1, 1, 0, m) for m in range(3)]
    return pl.DataFrame(
        {
            "id": [1, 1, 1, 2],
            "clock": clock + [clock[0]],
            "clock_no": [1, 2, 3, 1],
            "a": [1.0, None, 50.0, 5.0],
            "b": [None, 2.0, 3.0, None],
        }
    )


def _build(imperfection: str, **kwargs) -> pl.DataFrame:
    from imperfekt.analysis.utils.masking import build_mask

    return build_mask(
        _hand_frame(),
        imperfection,
        id_col="id",
        clock_col="clock",
        clock_no_col="clock_no",
        cols=["a", "b"],
        **kwargs,
    )


def test_build_mask_missingness():
    mask = _build("missingness")
    assert mask.columns == ["id", "clock", "clock_no", "a", "b"]
    assert mask["a"].to_list() == [0, 1, 0, 0]
    assert mask["b"].to_list() == [1, 0, 0, 1]


def test_build_mask_plausibility_reference_ranges():
    mask = _build(
        "plausibility",
        plausibility_method=None,
        plausibility_reference_ranges={"a": (0, 10), "b": (0, 10)},
    )
    assert mask.columns == ["id", "clock", "clock_no", "a", "b"]
    assert mask["a"].to_list() == [0, 0, 1, 0]
    assert mask["b"].to_list() == [0, 0, 0, 0]


def test_build_mask_unknown_imperfection_raises():
    with pytest.raises(ValueError, match="imperfection"):
        _build("noise")


@pytest.mark.parametrize("index", [0, 1])
def test_custom_mask_parameter_is_used(index):
    from imperfekt.analysis.utils.masking import create_missingness_mask

    cls = _classes()[index]
    df = _df()
    custom = create_missingness_mask(
        df.with_columns(pl.int_range(pl.len()).over("id").alias("clock_no"))
    )
    obj = cls(df=df, mask_df=custom, renderer=None)
    assert obj.mask.equals(custom)


def test_imperfekt_mask_equals_build_mask():
    from imperfekt.analysis.utils.masking import build_mask

    df = _df()
    imp = Imperfekt(df=df, renderer=None)
    expected = build_mask(
        imp.df, "missingness", imp.id_col, imp.clock_col, imp.clock_no_col, imp.cols
    )
    assert imp.mask.equals(expected)
