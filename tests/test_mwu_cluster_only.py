"""mwu_two_subgroups reports only the case-weighted, cluster-robust results."""

import matplotlib
import numpy as np
import polars as pl
import pytest

from imperfekt import datasets
from imperfekt.analysis.intervariable.intervariable import Intervariable
from imperfekt.analysis.intravariable.intravariable import Intravariable
from imperfekt.analysis.utils.statistics_utils import clustered_rank_test, mwu_two_subgroups


@pytest.fixture(autouse=True)
def _no_plot_windows(monkeypatch):
    monkeypatch.setattr(matplotlib.pyplot, "show", lambda *a, **k: None)


def _unequal_cluster_frames():
    rng = np.random.default_rng(5)
    sizes = rng.integers(3, 30, 25)
    ids = np.repeat(np.arange(25), sizes)
    v = rng.normal(0, 1, 25)[ids] + rng.normal(0, 0.5, ids.size)
    in_group = rng.random(ids.size) < 0.5
    df = pl.DataFrame({"id": ids, "v": v})
    return df.filter(pl.Series(in_group)), df.filter(pl.Series(~in_group))


def test_windowed_significance_has_only_cluster_columns():
    df = datasets.mcar_df(n_cases=20, p=0.2, variables=["A", "B"], seed=1)
    iv = Intravariable(df=df, save_path=None, renderer=None)
    iv.windowed_significance(save_results=False)
    cols = iv.results.ws_mwu_result.columns
    assert {"p_val_cluster", "n_clusters", "effect_size"} <= set(cols)
    assert not {"p_val", "u_stat", "significance"} & set(cols)


def test_cluster_col_is_required():
    df1, df2 = _unequal_cluster_frames()
    with pytest.raises(TypeError):
        mwu_two_subgroups(df1, df2, col1="v", print_info=False, save_results=False)


def test_asymmetric_correlation_has_only_cluster_p_value():
    df = datasets.mcar_df(n_cases=20, p=0.2, variables=["A", "B", "C"], seed=1)
    iv = Intervariable(df=df, cols=["A", "B", "C"], save_path=None, renderer=None)
    iv.asymmetric_correlation(save_results=False)
    results = iv.results.ac_asymmetric_statistical_results
    assert results
    for pair, res in results.items():
        mwu = res["mann_whitney_u"]
        assert "p_val" not in mwu, pair
        assert "p_val_cluster" in mwu, pair


def test_effect_size_and_ci_come_from_clustered_rank_test():
    df1, df2 = _unequal_cluster_frames()
    res = mwu_two_subgroups(
        df1, df2, col1="v", print_info=False, save_results=False, cluster_col="id"
    )
    ref = clustered_rank_test(
        df1["v"].to_numpy(), df2["v"].to_numpy(), df1["id"].to_numpy(), df2["id"].to_numpy()
    )
    for key in ("effect_size", "ci_lower", "ci_upper"):
        assert res[key] == pytest.approx(ref[key], abs=1e-12)
