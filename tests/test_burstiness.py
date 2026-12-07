"""Burstiness is opt-in (not part of run()) and its global summary weighs every case equally."""

import matplotlib
import matplotlib.pyplot as plt
import polars as pl
import pytest

from imperfekt import Intravariable, Irregularity, datasets


@pytest.fixture(autouse=True)
def _no_plot_windows(monkeypatch):
    monkeypatch.setattr(matplotlib.pyplot, "show", lambda *a, **k: None)
    plt.close("all")


def _df() -> pl.DataFrame:
    return datasets.mcar_df(n_cases=20, n_steps=(2, 30), p=0.3, irregular=True, seed=3)


def test_run_does_not_compute_burstiness():
    irr = Irregularity(_df(), renderer=None)
    irr.run(save_results=False)

    assert irr.results.bu_case_burstiness is None
    assert irr.results.bu_global_burstiness is None


def test_global_burstiness_is_case_weighted():
    irr = Irregularity(_df(), renderer=None)
    irr.burstiness(save_results=False)

    cases = irr.results.bu_case_burstiness
    values = cases.filter((pl.col("n_intervals") >= 3) & pl.col("burstiness_coeff").is_not_null())[
        "burstiness_coeff"
    ]
    assert values.len() > 0
    glob = irr.results.bu_global_burstiness
    assert glob.columns == ["n_cases", "median", "mean"]
    assert glob.height == 1
    assert glob["n_cases"][0] == values.len()
    assert glob["median"][0] == pytest.approx(values.median())
    assert glob["mean"][0] == pytest.approx(values.mean())


def test_gap_burstiness_is_gone():
    from imperfekt.analysis.intravariable import gap_statistics

    iv = Intravariable(df=_df(), save_path=None, renderer=None)
    assert not hasattr(iv.results, "gs_gap_burstiness")
    assert not hasattr(gap_statistics, "compute_gap_burstiness")
