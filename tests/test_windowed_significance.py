"""windowed_significance must not change the clock dtype of the analysed DataFrame."""

import matplotlib
import polars as pl
import pytest

from imperfekt import datasets
from imperfekt.analysis.intravariable.intravariable import Intravariable


@pytest.fixture(autouse=True)
def _no_plot_windows(monkeypatch):
    monkeypatch.setattr(matplotlib.pyplot, "show", lambda *a, **k: None)


def _intravariable() -> Intravariable:
    df = datasets.mcar_df(n_cases=20, p=0.2, variables=["A", "B"], seed=1)
    assert df.schema["clock"] != pl.Datetime("ms", "UTC")
    return Intravariable(df=df, save_path=None, renderer=None)


def test_gap_returns_works_after_windowed_significance():
    iv = _intravariable()
    iv.windowed_significance(save_results=False)
    iv.gap_returns(save_results=False)


def test_windowed_significance_keeps_clock_dtype():
    iv = _intravariable()
    dtype_before = iv.df["clock"].dtype
    iv.windowed_significance(save_results=False)
    assert iv.df["clock"].dtype == dtype_before
