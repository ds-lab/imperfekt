"""The Markov transition matrix pools transitions with every case weighted equally."""

import numpy as np
import polars as pl
import pytest

from imperfekt.analysis.intravariable.markov_chain_summary import markov_chain_summary


def _mask_frame(values_by_case: list[list[int]], col="v") -> pl.DataFrame:
    ids, steps, vals = [], [], []
    for i, v in enumerate(values_by_case):
        ids += [f"c{i}"] * len(v)
        steps += list(range(1, len(v) + 1))
        vals += v
    return pl.DataFrame({"id": ids, "clock_no": steps, col: vals})


def _summary(values_by_case):
    return markov_chain_summary(
        _mask_frame(values_by_case), "v", id_col="id", clock_no_col="clock_no", save_results=False
    )


def test_every_case_weighs_the_same_whatever_its_length():
    # Case A: 100 transitions 0->0. Case B: one transition 0->1.
    res = _summary([[0] * 101, [0, 1]])

    np.testing.assert_allclose(res["transition_matrix"][0], [0.5, 0.5])
    assert np.all(np.isnan(res["transition_matrix"][1]))  # no transition leaves state 1 as the case ends there
    np.testing.assert_array_equal(res["transition_counts"], [[100, 1], [0, 0]])


def test_steady_state_comes_from_the_weighted_matrix():
    # Case A: alternating 0,1 (every transition switches). Case B: all 1s... plus a 1->0 return.
    res = _summary([[0, 1] * 10, [1, 1, 1, 1, 0]])
    matrix = res["transition_matrix"]
    assert not np.isnan(matrix).any()

    steady = res["steady_state"]
    np.testing.assert_allclose(steady @ matrix, steady, atol=1e-9)
    # Raw counts would give a different matrix: the weighting has an effect here.
    raw = res["transition_counts"] / res["transition_counts"].sum(axis=1, keepdims=True)
    assert not np.allclose(matrix, raw)


def test_equal_length_cases_give_the_unweighted_matrix():
    res = _summary([[0, 0, 1, 1, 0, 1], [1, 0, 0, 0, 1, 1], [0, 1, 0, 1, 1, 0]])

    counts = res["transition_counts"]
    np.testing.assert_allclose(
        res["transition_matrix"], counts / counts.sum(axis=1, keepdims=True)
    )


def test_compute_case_markov_p11_is_gone():
    from imperfekt.analysis.intravariable import markov_chain_summary as module

    assert not hasattr(module, "compute_case_markov_p11")
