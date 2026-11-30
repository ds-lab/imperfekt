"""
Scenario: two parameters A and B that are often missing together, and B is additionally
missing when A is low. A third parameter C is missing completely at random as a control.

Expected:
- symmetric correlation: clearly positive phi between the masks of A and B
- asymmetric correlation: A is lower when B is missing (negative rank-biserial / Cliff's delta),
  but B's values do not depend on whether A is missing (the effect is one-directional)
"""

import numpy as np
import polars as pl
import pytest
from scipy.optimize import brentq

from imperfekt import datasets
from imperfekt.analysis.intervariable.intervariable import IntervariableImperfection

COLS = ["A", "B", "C"]


def simulate_co_missing_with_mar(
    n_cases: int = 80,
    p_joint: float = 0.15,
    p_a_extra: float = 0.05,
    p_b_low: float = 0.20,
    strength: float = 2.0,
    p_c: float = 0.15,
    seed: int = 1,
) -> pl.DataFrame:
    """
    A and B missing together with probability p_joint per row. On top of that, A is missing
    at random with p_a_extra and B with P = sigmoid(c - strength * z_A), i.e. more often when
    A is low; c is fitted so the average extra rate of B is p_b_low. C is MCAR with p_c.
    """
    _, complete = datasets.mcar_df(
        n_cases=n_cases, p=0.01, variables=COLS, seed=seed, return_complete=True
    )
    rng = np.random.default_rng(seed)
    n = complete.height
    a = complete["A"].to_numpy()
    z = (a - a.mean()) / a.std()

    def sigmoid(c: float) -> np.ndarray:
        return 1 / (1 + np.exp(-(c - strength * z)))

    p_b = sigmoid(brentq(lambda c: sigmoid(c).mean() - p_b_low, -20, 20))

    joint = rng.random(n) < p_joint
    masks = {
        "A": joint | (rng.random(n) < p_a_extra),
        "B": joint | (rng.random(n) < p_b),
        "C": rng.random(n) < p_c,
    }
    return complete.with_columns(
        pl.when(pl.Series(m)).then(None).otherwise(pl.col(c)).alias(c) for c, m in masks.items()
    )


@pytest.fixture(scope="module")
def analysis() -> IntervariableImperfection:
    iv = IntervariableImperfection(
        df=simulate_co_missing_with_mar(), cols=COLS, save_path=None, renderer=None
    )
    iv.symmetric_correlation(save_results=False, dendrogram=False)
    iv.asymmetric_correlation(save_results=False)
    iv.asymmetric_lagged_cross_correlation(save_results=False, max_lag=3)
    return iv


def effect(iv: IntervariableImperfection, indicated: str, observed: str) -> dict:
    return iv.results.ac_asymmetric_statistical_results[
        f"{indicated}_imperfect_vs_{observed}_observed"
    ]["mann_whitney_u"]


def test_symmetric_detects_co_missingness(analysis):
    phi = analysis.results.sc_symmetric_correlation
    phi_ab = phi["B"][COLS.index("A")]
    assert phi_ab > 0.3
    chi2 = analysis.results.sc_chi2_intervariable_matrix
    p_ab = chi2.filter((pl.col("col_i") == "A") & (pl.col("col_j") == "B"))["p_value"].item()
    assert p_ab < 1e-6


def test_asymmetric_detects_b_missing_when_a_low(analysis):
    res = effect(analysis, indicated="B", observed="A")
    assert res["effect_size"] < -0.5  # A clearly lower when B is missing
    assert res["ci_upper"] < 0
    assert res["p_val"] < 1e-6


def test_asymmetric_is_one_directional(analysis):
    # B's values do not drive A's missingness: no relevant effect in the reverse direction.
    reverse = effect(analysis, indicated="A", observed="B")
    forward = effect(analysis, indicated="B", observed="A")
    assert abs(reverse["effect_size"]) < 0.15
    assert abs(forward["effect_size"]) > 3 * abs(reverse["effect_size"])


def test_lagged_correlation_peaks_negative_at_lag_zero(analysis):
    ccf = analysis.results.ac_asymmetric_crosscorrelation["B_imperfect_vs_A_observed"]
    lag0 = ccf.filter(pl.col("lag") == 0)["crosscorr"].item()
    assert lag0 < -0.5
    assert lag0 == ccf["crosscorr"].min()


def test_cluster_robust_p_value_reported(analysis):
    forward = effect(analysis, indicated="B", observed="A")
    assert forward["p_val_cluster"] < 1e-6
    assert forward["n_clusters"] == 80


def test_clustered_rank_test_controls_false_positives():
    # Null: group membership is unrelated to the values, but both vary strongly between
    # cases. Row-level Mann-Whitney over-rejects; the clustered test must not.
    import scipy.stats as st

    from imperfekt.analysis.utils.statistics_utils import clustered_rank_test

    rng = np.random.default_rng(0)
    n_sim, n_cases, rows = 200, 60, 40
    fp_cluster = fp_mwu = 0
    for _ in range(n_sim):
        case = np.repeat(np.arange(n_cases), rows)
        values = rng.normal(0, 1, n_cases)[case] + rng.normal(0, 0.5, case.size)
        in_group = rng.random(case.size) < rng.uniform(0.05, 0.5, n_cases)[case]
        x1, x2 = values[in_group], values[~in_group]
        fp_cluster += clustered_rank_test(x1, x2, case[in_group], case[~in_group])["p_val"] < 0.05
        fp_mwu += st.mannwhitneyu(x1, x2).pvalue < 0.05
    assert fp_cluster / n_sim < 0.10
    assert fp_mwu / n_sim > 0.25  # documents why the clustered test is needed


def test_clustered_rank_test_matches_mwu_without_clustering():
    import scipy.stats as st

    from imperfekt.analysis.utils.statistics_utils import clustered_rank_test

    rng = np.random.default_rng(0)
    x1, x2 = rng.normal(0.2, 1, 300), rng.normal(0, 1, 500)
    p_cluster = clustered_rank_test(x1, x2, np.arange(300), np.arange(300, 800))["p_val"]
    assert p_cluster == pytest.approx(st.mannwhitneyu(x1, x2).pvalue, rel=0.1)


def test_row_set_sensitivity_exposes_occasions_bias(analysis):
    # C is missing completely at random, so its true phi to A is ~0. On occasions the rows
    # where everything is missing are dropped, which pushes phi(A, C) clearly below zero.
    sens = analysis.results.sc_row_set_sensitivity
    ac = sens.filter((pl.col("col_i") == "A") & (pl.col("col_j") == "C")).row(0, named=True)
    assert ac["phi_occasions"] < -0.08
    assert abs(ac["phi_all_rows"]) < 0.05
    assert ac["n_rows_all"] > ac["n_rows_occasions"]
    # The real co-missingness of A and B is visible in both row sets.
    ab = sens.filter((pl.col("col_i") == "A") & (pl.col("col_j") == "B")).row(0, named=True)
    assert ab["phi_occasions"] > 0.3 and ab["phi_all_rows"] > 0.3


def test_no_sensitivity_table_with_all_rows():
    iv = IntervariableImperfection(
        df=simulate_co_missing_with_mar(n_cases=20),
        cols=COLS,
        save_path=None,
        renderer=None,
        rows="all",
    )
    iv.symmetric_correlation(save_results=False, heatmap=False, dendrogram=False)
    assert iv.results.sc_row_set_sensitivity is None
    assert iv.results.sc_symmetric_correlation is not None  # computed even without plots


def test_asymmetric_correlation_saves_csv_per_pair(tmp_path):
    # Regression: the nested result dict could not be written to CSV, which made every pair
    # fail (and drop out of the results) whenever save_results=True.
    iv = IntervariableImperfection(
        df=simulate_co_missing_with_mar(n_cases=20), cols=COLS, save_path=tmp_path, renderer=None
    )
    iv.asymmetric_correlation(save_results=True)
    assert len(iv.results.ac_asymmetric_statistical_results) == 6
    files = list((tmp_path / "asymmetric").glob("*_statistical_comparison_results.csv"))
    assert len(files) == 6
    assert "mann_whitney_u_p_val_cluster" in pl.read_csv(files[0]).columns


@pytest.mark.parametrize("library", ["matplotlib", "plotly"])
def test_dendrogram_skips_variable_that_is_never_missing(library, monkeypatch):
    # mar_df keeps its driver (heartrate) fully observed, so its mask is constant and its phi
    # to every other variable is NaN. That used to break the dendrogram ("Distance matrix
    # must be symmetric") and abort symmetric_correlation() before the chi-squared test.
    import plotly.graph_objects as go

    monkeypatch.setattr(go.Figure, "show", lambda *a, **k: None)
    df = datasets.mar_df(n_cases=20)
    iv = IntervariableImperfection(df=df, save_path=None, renderer=None, plot_library=library)
    iv.symmetric_correlation(save_results=False)
    dendro = iv.results.plots.sc_correlation_dendogram
    assert dendro is not None
    assert iv.results.sc_chi2_intervariable_matrix is not None
    if library == "matplotlib":
        labels = [t.get_text() for t in dendro.axes[0].get_xticklabels()]
        assert "heartrate" not in labels and len(labels) == 3
