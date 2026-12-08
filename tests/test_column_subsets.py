"""Intervariable analyses with columns outside `cols` and with non-vital-sign column names."""

import matplotlib
import pytest

from imperfekt import datasets
from imperfekt.analysis.intervariable.intervariable import Intervariable


@pytest.fixture(autouse=True)
def _no_plot_windows(monkeypatch):
    monkeypatch.setattr(matplotlib.pyplot, "show", lambda *a, **k: None)


def test_asymmetric_correlation_with_columns_outside_cols():
    # resprate and o2sat stay in the frame but are not analysed
    df = datasets.mar_df(n_cases=30, seed=0)
    iv = Intervariable(df=df, cols=["heartrate", "sbp"], save_path=None, renderer=None)

    iv.asymmetric_correlation(save_results=False)

    assert set(iv.results.ac_asymmetric_statistical_results) == {
        "heartrate_imperfect_vs_sbp_observed",
        "sbp_imperfect_vs_heartrate_observed",
    }


def test_asymmetric_correlation_prints_without_error_for_never_missing_variable(capsys):
    # heartrate is never missing in mar_df, so its lag-0 correlation is undefined (None)
    df = datasets.mar_df(n_cases=30, seed=0)
    iv = Intervariable(df=df, cols=["heartrate", "sbp"], save_path=None, renderer="browser")

    iv.asymmetric_correlation(save_results=False)

    out = capsys.readouterr().out
    assert "Error analyzing" not in out
    assert "Cluster-robust p-value" in out


def test_mar_mnar_test_with_non_vital_column_names():
    df = datasets.mar_df(n_cases=30, seed=0).rename(
        {"heartrate": "a", "resprate": "b", "o2sat": "c", "sbp": "d"}
    )
    iv = Intervariable(df=df, cols=["a", "b", "c", "d"], save_path=None, renderer=None)

    iv.mar_mnar_test(save_results=False)

    assert iv.results.mar_mnar_results is not None
    assert iv.results.mar_mnar_results.height > 0
