"""Preliminary analysis of the observed values."""

import matplotlib
import numpy as np
import polars as pl
import pytest

from imperfekt.analysis.preliminary.preliminary import Preliminary


@pytest.fixture(autouse=True)
def _no_plot_windows(monkeypatch):
    monkeypatch.setattr(matplotlib.pyplot, "show", lambda *a, **k: None)


def _corr_values(prelim: Preliminary) -> np.ndarray:
    """x/y 2x2 matrix regardless of the label column used by the pairwise branch."""
    corr = prelim.results.correlation
    return corr.select(["x", "y"]).to_numpy().astype(float)


def test_preliminary_listwise_correlation_is_spearman():
    rng = np.random.default_rng(3)
    x = rng.normal(size=200)
    df = pl.DataFrame(
        {
            "id": ["a"] * 100 + ["b"] * 100,
            "clock": np.arange(200),
            "x": x,
            "y": x**3,
        }
    )
    results = {}
    for use in ("listwise", "pairwise"):
        p = Preliminary(df, cols=["x", "y"], renderer=None, save_path=None)
        p.correlation(use=use, save_results=False)
        results[use] = _corr_values(p)

    # Pearson of x vs x**3 is clearly < 1 for normal x; Spearman is exactly 1.
    np.testing.assert_allclose(results["pairwise"], np.ones((2, 2)), atol=1e-12)
    np.testing.assert_allclose(results["listwise"], np.ones((2, 2)), atol=1e-12)
    np.testing.assert_allclose(results["listwise"], results["pairwise"], atol=1e-12)
