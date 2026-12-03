"""No polars/numpy deprecation warnings from the analysis code."""

import re
import warnings
from datetime import datetime, timedelta

import matplotlib
import numpy as np
import polars as pl
import pytest

from imperfekt import Imperfekt, datasets
from imperfekt.analysis.intravariable.intravariable import IntravariableImperfection
from imperfekt.analysis.preliminary.preliminary import Preliminary


@pytest.fixture(autouse=True)
def _no_plot_windows(monkeypatch):
    monkeypatch.setattr(matplotlib.pyplot, "show", lambda *a, **k: None)


T0 = datetime(2024, 1, 1)


WARNING_PATTERNS = re.compile(r"is_in|`cut` is deprecated|np\.bool")


def _relevant(caught) -> list[str]:
    return [
        f"{w.category.__name__}: {w.message}"
        for w in caught
        if WARNING_PATTERNS.search(str(w.message))
    ]


def test_no_deprecation_warnings_in_grouped_analysis():
    rng = np.random.default_rng(0)
    n_cases, n_steps = 12, 30
    ids = [f"c{i:02d}" for i in range(n_cases) for _ in range(n_steps)]
    clock = [T0 + timedelta(minutes=t) for _ in range(n_cases) for t in range(n_steps)]
    n = len(ids)
    grp = [("A" if int(i[1:]) < n_cases // 2 else "B") for i in ids]
    df = pl.DataFrame(
        {"id": ids, "clock": clock, "v": rng.normal(50, 5, n), "grp": grp},
    )
    imp = Imperfekt(df, cols=["v"], imperfection="plausibility", renderer=None, save_path=None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        imp.run_grouped_analysis(annotation_col="grp", save_results=False)
    assert _relevant(caught) == []


def test_no_deprecation_warnings_in_shapiro_wilk():
    df = datasets.mcar_df(n_cases=15, n_steps=(20, 30), p=0.2, seed=0)
    prelim = Preliminary(df, renderer=None, save_path=None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        prelim.shapiro_wilk(save_results=False)
    assert _relevant(caught) == []


def test_no_deprecation_warnings_in_windowed_significance():
    df = datasets.mcar_df(n_cases=15, n_steps=(20, 30), p=0.2, seed=0)
    iv = IntravariableImperfection(df, renderer=None, save_path=None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        iv.windowed_significance(save_results=False, window_size=timedelta(minutes=5))
    assert iv.results.ws_mwu_result is not None
    assert _relevant(caught) == []


def test_no_deprecation_warnings_in_gap_returns():
    # separate instance: windowed_significance recasts self.df's clock, which gap_returns
    # cannot join against afterwards
    df = datasets.mcar_df(n_cases=15, n_steps=(20, 30), p=0.2, seed=0)
    iv = IntravariableImperfection(df, renderer=None, save_path=None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        iv.gap_returns(save_results=False)
    assert _relevant(caught) == []
