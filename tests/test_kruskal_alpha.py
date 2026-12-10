"""The Kruskal-Wallis significance level is configurable and forwarded."""

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import kruskal

from imperfekt import datasets
from imperfekt.analysis.intravariable import gap_statistics
from imperfekt.analysis.intravariable.intravariable import Intravariable
from imperfekt.analysis.utils.kruskal_wallis import perform_statistical_analysis

matplotlib.use("Agg")


def _three_groups(shift):
    """Three groups of 10 values, group i shifted by i * shift."""
    frames = [
        pd.DataFrame({"g": f"g{i}", "v": np.arange(10) * 3.0 + i * shift + i * 0.1})
        for i in range(3)
    ]
    return pd.concat(frames, ignore_index=True)


def _kw_p(df):
    return kruskal(*[g["v"].values for _, g in df.groupby("g")]).pvalue


def _run(df, **kwargs):
    _, pval_fig, es_fig = perform_statistical_analysis(
        df,
        c="v",
        group_col="g",
        posthoc_method="dscf",
        renderer=None,
        save_results=False,
        **kwargs,
    )
    return pval_fig, es_fig


def test_alpha_controls_posthoc_between_001_and_005():
    df = _three_groups(shift=6)
    assert 0.01 < _kw_p(df) < 0.05

    assert _run(df, alpha=0.01) == (None, None)
    pval_fig, es_fig = _run(df, alpha=0.05)
    assert pval_fig is not None
    assert es_fig is not None


def test_alpha_010_enables_posthoc_and_default_stays_005():
    df = _three_groups(shift=5)
    assert 0.05 < _kw_p(df) < 0.10

    pval_fig, es_fig = _run(df, alpha=0.10)
    assert pval_fig is not None
    assert es_fig is not None
    assert _run(df) == (None, None)


def test_gap_statistics_gap_returns_forwards_alpha(monkeypatch):
    import polars as pl

    spans = pl.DataFrame(
        {
            "id": ["a"] * 6,
            "variable": ["v"] * 6,
            "time_length": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "return_value": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        }
    )
    captured = {}

    def fake_stat(analysis_pd, **kwargs):
        captured.update(kwargs)
        return None, None, None

    monkeypatch.setattr(gap_statistics, "perform_statistical_analysis", fake_stat)
    gap_statistics.gap_returns(
        spans,
        col="v",
        bins=[2.0, 4.0],
        plot_library="matplotlib",
        renderer=None,
        save_results=False,
        alpha=0.2,
    )
    assert captured["alpha"] == 0.2


def test_intravariable_gap_returns_forwards_alpha(monkeypatch):
    df = datasets.mar_df(n_cases=10, n_steps=(20, 30), seed=1)
    captured = {}

    def fake_stat(analysis_pd, **kwargs):
        captured.update(kwargs)
        return None, None, None

    monkeypatch.setattr(gap_statistics, "perform_statistical_analysis", fake_stat)
    Intravariable(df, alpha=0.01, renderer=None).gap_returns(save_results=False)
    assert captured["alpha"] == 0.01
