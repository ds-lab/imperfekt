"""One case table per aspect (cm_case_metrics): the separate case tables are gone, the plots stay."""

import inspect

import matplotlib
import matplotlib.pyplot as plt
import pytest

from imperfekt import Irregularity, Intervariable, Intravariable, datasets


@pytest.fixture(autouse=True)
def _no_plot_windows(monkeypatch):
    monkeypatch.setattr(matplotlib.pyplot, "show", lambda *a, **k: None)
    plt.close("all")


def _df():
    return datasets.mcar_df(n_cases=12, n_steps=(5, 25), p=0.3, irregular=True, seed=4)


def test_removed_results_functions_and_methods_are_gone():
    from imperfekt.analysis.intervariable import row_statistics

    df = _df()
    intra = Intravariable(df=df, save_path=None, renderer=None).results
    inter = Intervariable(df=df, save_path=None, renderer=None).results
    irr = Irregularity(df, renderer=None)

    assert not hasattr(intra, "cs_case_level_statistics")
    assert not hasattr(inter, "rs_case_level_statistics")
    assert not hasattr(irr.results, "ins_case_statistics")
    assert not hasattr(irr.results, "ea_case_entropy_adherence")
    assert not hasattr(irr, "case_entropy_adherence")
    assert not hasattr(row_statistics, "analyze_row_imperfection_per_id")


def test_column_statistics_has_no_threshold_parameter():
    params = inspect.signature(Intravariable.column_statistics).parameters
    assert "threshold" not in params


def test_column_statistics_plots_from_case_metrics():
    iv = Intravariable(df=_df(), save_path=None, renderer=None)
    iv.column_statistics(save_results=False)

    assert iv.results.cm_case_metrics is not None
    assert set(iv.results.plots.cs_imperfection_histogram) == set(iv.cols)
    assert all(f is not None for f in iv.results.plots.cs_imperfection_histogram.values())
    assert set(iv.results.plots.cs_imperfection_boxplot) == set(iv.cols)
    assert all(f is not None for f in iv.results.plots.cs_imperfection_boxplot.values())


def test_row_statistics_plots_from_case_metrics():
    iv = Intervariable(df=_df(), save_path=None, renderer=None)
    iv.row_statistics(save_results=False)

    assert iv.results.cm_case_metrics is not None
    assert iv.results.plots.rs_case_level_histogram is not None
    assert iv.results.plots.rs_case_level_boxplot is not None


def test_interval_statistics_plot_from_case_metrics():
    irr = Irregularity(_df(), renderer=None)
    irr.interval_statistics(save_results=False)

    assert irr.results.cm_case_metrics is not None
    assert irr.results.plots.ins_cv_violin is not None
