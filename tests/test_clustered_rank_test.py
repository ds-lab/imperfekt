"""Case-weighted clustered_rank_test: effect size, CI and false-positive control."""

import numpy as np
from scipy import stats

from imperfekt.analysis.utils.statistics_utils import cliffs_delta_ci, clustered_rank_test


def _split(values, case, in_group):
    return values[in_group], values[~in_group], case[in_group], case[~in_group]


def _pooled_rank_biserial(x1, x2):
    u1 = stats.mannwhitneyu(x1, x2).statistic
    return 2 * u1 / (len(x1) * len(x2)) - 1


def test_equal_size_clusters_match_pooled_rank_biserial():
    rng = np.random.default_rng(1)
    case = np.repeat(np.arange(30), 6)
    values = rng.normal(0, 1, 30)[case] + rng.normal(0, 0.5, case.size)
    in_group = rng.random(case.size) < 0.5
    x1, x2, c1, c2 = _split(values, case, in_group)

    res = clustered_rank_test(x1, x2, c1, c2)

    assert abs(res["effect_size"] - _pooled_rank_biserial(x1, x2)) < 1e-12


def test_long_cluster_is_downweighted():
    rng = np.random.default_rng(2)
    # one long cluster with a strong group effect, 40 short clusters without effect
    long_case = np.zeros(200, dtype=int)
    long_group = np.arange(200) < 100
    long_values = np.where(long_group, 5.0, -5.0) + rng.normal(0, 1, 200)
    short_case = np.repeat(np.arange(1, 41), 5)
    short_group = rng.random(short_case.size) < 0.5
    short_values = rng.normal(0, 1, short_case.size)

    case = np.concatenate([long_case, short_case])
    in_group = np.concatenate([long_group, short_group])
    values = np.concatenate([long_values, short_values])
    x1, x2, c1, c2 = _split(values, case, in_group)

    res = clustered_rank_test(x1, x2, c1, c2)

    assert _pooled_rank_biserial(x1, x2) > 0.3
    assert abs(res["effect_size"]) < 0.1

    # reference: weighted mean rank difference with weights 1 / cluster size
    ranks = stats.rankdata(np.concatenate([x1, x2]))
    cases = np.concatenate([c1, c2])
    is_g1 = np.arange(len(ranks)) < len(x1)
    _, inverse, counts = np.unique(cases, return_inverse=True, return_counts=True)
    w = 1 / counts[inverse]
    beta = np.average(ranks[is_g1], weights=w[is_g1]) - np.average(ranks[~is_g1], weights=w[~is_g1])
    assert abs(res["effect_size"] - 2 * beta / len(ranks)) < 1e-12


def test_false_positive_rate_with_unequal_clusters():
    rng = np.random.default_rng(3)
    n_sim, n_cases = 200, 40
    rejections = 0
    for _ in range(n_sim):
        sizes = rng.integers(3, 61, n_cases)
        case = np.repeat(np.arange(n_cases), sizes)
        values = rng.normal(0, 1, n_cases)[case] + rng.normal(0, 0.5, case.size)
        in_group = rng.random(case.size) < rng.uniform(0.05, 0.95, n_cases)[case]
        x1, x2, c1, c2 = _split(values, case, in_group)
        rejections += clustered_rank_test(x1, x2, c1, c2)["p_val"] < 0.05
    assert rejections / n_sim < 0.10


def test_ci_contains_effect_and_is_wider_than_cliffs_ci():
    rng = np.random.default_rng(4)
    n_cases = 40
    sizes = rng.integers(5, 40, n_cases)
    case = np.repeat(np.arange(n_cases), sizes)
    in_group = rng.random(case.size) < 0.5
    values = rng.normal(0, 1, n_cases)[case] + 0.5 * in_group + rng.normal(0, 0.5, case.size)
    x1, x2, c1, c2 = _split(values, case, in_group)

    res = clustered_rank_test(x1, x2, c1, c2)
    cliff = cliffs_delta_ci(x1, x2)

    assert res["ci_lower"] <= res["effect_size"] <= res["ci_upper"]
    assert res["ci_upper"] - res["ci_lower"] > cliff["ci_upper"] - cliff["ci_lower"]
