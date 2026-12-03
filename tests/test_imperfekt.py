"""Imperfekt orchestrator and package exports."""

import matplotlib
import pytest

from imperfekt import Imperfekt, datasets


@pytest.fixture(autouse=True)
def _no_plot_windows(monkeypatch):
    monkeypatch.setattr(matplotlib.pyplot, "show", lambda *a, **k: None)


def test_run_delivers_case_metrics_for_all_aspects():
    df = datasets.mcar_df(n_cases=15, n_steps=(20, 30), p=0.2, seed=0)
    imp = Imperfekt(df, renderer=None, save_path=None)
    imp.run(save_results=False, generate_html=False)

    for name in ("preliminary", "irregularity", "intravariable", "intervariable"):
        cm = getattr(imp, name).results.cm_case_metrics
        assert cm is not None and cm.height > 0, f"{name}: cm_case_metrics missing/empty"

    stratum_cols = [c for c in imp.irregularity.results.cm_case_metrics.columns if "stratum" in c]
    assert stratum_cols == []


def test_top_level_exports():
    import imperfekt
    from imperfekt import Irregularity, Preliminary  # noqa: F401

    assert "Preliminary" in imperfekt.__all__ and "Irregularity" in imperfekt.__all__
