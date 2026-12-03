"""Intravariable analysis: constant columns, Markov chain, gap-return bins."""

from datetime import datetime, timedelta

import matplotlib
import numpy as np
import polars as pl
import pytest

from imperfekt.analysis.intravariable import gap_statistics
from imperfekt.analysis.intravariable.intravariable import IntravariableImperfection
from imperfekt.analysis.intravariable.markov_chain_summary import markov_chain_summary


@pytest.fixture(autouse=True)
def _no_plot_windows(monkeypatch):
    monkeypatch.setattr(matplotlib.pyplot, "show", lambda *a, **k: None)


T0 = datetime(2024, 1, 1)


def _intravariable_frame(extra: dict | None = None) -> pl.DataFrame:
    rng = np.random.default_rng(5)
    n_cases, n_steps = 15, 30
    ids = [f"c{i:02d}" for i in range(n_cases) for _ in range(n_steps)]
    clock = [T0 + timedelta(minutes=t) for _ in range(n_cases) for t in range(n_steps)]
    n = len(ids)
    normal = rng.normal(size=n)
    normal[rng.random(n) < 0.3] = np.nan
    data = {
        "id": ids,
        "clock": clock,
        "always": rng.normal(size=n),  # never missing -> constant mask
        "normal": [None if np.isnan(v) else float(v) for v in normal],
    }
    data.update(extra or {})
    return pl.DataFrame(data, schema_overrides={"normal": pl.Float64})


def _intravariable(df=None) -> IntravariableImperfection:
    return IntravariableImperfection(
        df if df is not None else _intravariable_frame(),
        cols=["always", "normal"],  # constant column first: currently aborts the loop
        renderer=None,
        save_path=None,
    )


def test_intravariable_autocorrelation_survives_constant_column():
    iv = _intravariable()
    iv.autocorrelation(save_results=False, lags=3)
    res = iv.results.ac_autocorrelation
    assert "normal" in res, "constant column must not abort autocorrelation for other columns"
    assert np.all(np.isfinite(res["normal"]["autocorr"].to_numpy()))
    if "always" in res:
        assert np.all(np.isnan(res["always"]["autocorr"].to_numpy()))


def _mask_frame(values_by_case: list[list[int]], col="v") -> pl.DataFrame:
    ids, steps, vals = [], [], []
    for i, v in enumerate(values_by_case):
        ids += [f"c{i}"] * len(v)
        steps += list(range(1, len(v) + 1))
        vals += v
    return pl.DataFrame({"id": ids, "clock_no": steps, col: vals})


def test_markov_chain_never_missing_column_gives_2x2_with_nan_row():
    mask = _mask_frame([[0] * 12, [0] * 12])
    res = markov_chain_summary(mask, "v", id_col="id", clock_no_col="clock_no", save_results=False)
    tm = res["transition_matrix"]
    assert tm.shape == (2, 2)
    np.testing.assert_allclose(tm[0], [1.0, 0.0])
    assert np.all(np.isnan(tm[1]))
    assert np.all(np.isnan(res["steady_state"]))
    assert res["transition_counts"].shape == (2, 2)


def test_intravariable_run_builds_summary_with_never_missing_column():
    iv = _intravariable()
    iv.run(save_results=False)
    summary = iv._build_summary()
    assert summary is not None
    row = summary.filter(pl.col("name") == "mc_p_imp_to_obs")
    assert row.height == 1
    value = row["always"].item()  # summary is wide (name x variable), values are strings
    assert value is not None and np.isnan(float(value))


def test_gap_returns_bins_are_right_closed(monkeypatch):
    bins = [10.0, 20.0, 30.0]
    time_length = [1.0, 9.0, 10.0, 10.5, 15.0, 20.0, 20.5, 29.0, 30.0, 30.5, 100.0, 5.0]
    n = len(time_length)
    spans = pl.DataFrame(
        {
            "id": ["a"] * n,
            "variable": ["v"] * n,
            "time_length": time_length,
            "return_value": [float(i) for i in range(n)],  # unique -> identifies the row
        }
    )

    captured = {}

    def fake_stat(analysis_pd, **kwargs):
        captured["df"] = analysis_pd
        return None, None, None

    monkeypatch.setattr(gap_statistics, "perform_statistical_analysis", fake_stat)
    gap_statistics.gap_returns(
        spans, col="v", bins=bins, plot_library="matplotlib", renderer=None, save_results=False
    )

    labels = (
        [f"-inf - {bins[0]}"]
        + [f"{bins[i]}-{bins[i + 1]}" for i in range(len(bins) - 1)]
        + [f"{bins[-1]} - inf"]
    )
    # (b_i, b_{i+1}] -> index i+1 ; x <= b0 -> 0 ; x > b_last -> len(bins)
    expected_idx = np.searchsorted(np.array(bins), np.array(time_length), side="left")
    expected = {float(i): labels[j] for i, j in enumerate(expected_idx)}

    got_df = captured["df"]
    got = {float(r): str(b) for r, b in zip(got_df["return_value"], got_df["gap_bin"])}
    assert got == expected
