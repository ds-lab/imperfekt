"""Autocorrelation and lagged cross-correlation: within-case centring, gaps, constant series."""

from datetime import datetime

import matplotlib
import numpy as np
import polars as pl
import pytest

from imperfekt.analysis.intervariable.symmetric_correlation import lagged_cross_correlation
from imperfekt.analysis.intravariable.autocorrelation import acf


@pytest.fixture(autouse=True)
def _no_plot_windows(monkeypatch):
    monkeypatch.setattr(matplotlib.pyplot, "show", lambda *a, **k: None)


T0 = datetime(2024, 1, 1)


def _panel(rows_per_case: list[np.ndarray], col: str = "m") -> pl.DataFrame:
    ids, steps, vals = [], [], []
    for i, arr in enumerate(rows_per_case):
        ids += [f"c{i:03d}"] * len(arr)
        steps += list(range(1, len(arr) + 1))
        vals += list(arr)
    return pl.DataFrame({"id": ids, "clock_no": steps, col: vals})


def _run_acf(df, col="m", max_lag=3):
    return acf(df, col, id_col="id", clock_no_col="clock_no", max_lag=max_lag, save_results=False)


def test_acf_between_case_heterogeneity_is_not_autocorrelation():
    rng = np.random.default_rng(42)
    cases = [(rng.random(50) < (0.9 if i < 20 else 0.05)).astype(float) for i in range(40)]
    out = _run_acf(_panel(cases))
    assert out.height == 3
    assert np.all(np.abs(out["autocorr"].to_numpy()) < 0.1), out


def test_acf_real_within_case_dynamics():
    rng = np.random.default_rng(1)
    cases = []
    for _ in range(30):
        levels = (rng.random(10) < 0.5).astype(float)  # 10 blocks of length 5
        cases.append(np.repeat(levels, 5))
    out = _run_acf(_panel(cases))
    assert out["autocorr"][0] > 0.5, out


def test_acf_all_cases_constant_returns_nan_without_error():
    cases = [np.ones(20) if i % 2 == 0 else np.zeros(20) for i in range(10)]
    out = _run_acf(_panel(cases))  # total variance > 0, within-case variance == 0
    assert out.height == 3
    assert np.all(np.isnan(out["autocorr"].to_numpy())), out


def test_acf_with_nulls_matches_numpy_reference():
    rng = np.random.default_rng(7)
    max_lag = 3
    cases = []
    for i in range(12):
        n = int(rng.integers(15, 40))
        x = 10.0 * i + np.cumsum(rng.normal(size=n))  # different case levels + dynamics
        x[rng.random(n) < 0.25] = np.nan
        cases.append(x)
    df = _panel([np.where(np.isnan(c), None, c) for c in cases]).with_columns(
        pl.col("m").cast(pl.Float64)
    )
    out = _run_acf(df, max_lag=max_lag)

    centred = [c - np.nanmean(c) for c in cases]
    n_valid = sum(int((~np.isnan(d)).sum()) for d in centred)
    gamma0 = sum(float(np.nansum(d**2)) for d in centred) / n_valid
    expected = []
    for k in range(1, max_lag + 1):
        num, pairs = 0.0, 0
        for d in centred:
            a, b = d[k:], d[:-k]
            ok = ~np.isnan(a) & ~np.isnan(b)
            num += float((a[ok] * b[ok]).sum())
            pairs += int(ok.sum())
        expected.append(num / pairs / gamma0)

    np.testing.assert_allclose(out["autocorr"].to_numpy(), expected, rtol=1e-9, atol=1e-12)


def test_acf_total_variance_zero_returns_nan():
    df = pl.DataFrame(
        {"id": ["a"] * 10 + ["b"] * 10, "clock_no": list(range(1, 11)) * 2, "m": [0.0] * 20}
    )
    out = acf(df, "m", id_col="id", clock_no_col="clock_no", max_lag=3, save_results=False)
    assert out.height == 3
    assert np.all(np.isnan(out["autocorr"].to_numpy())), out


def _xy_panel(xs: list[np.ndarray], ys: list[np.ndarray]) -> pl.DataFrame:
    ids, steps, xv, yv = [], [], [], []
    for i, (x, y) in enumerate(zip(xs, ys)):
        ids += [f"c{i:03d}"] * len(x)
        steps += list(range(1, len(x) + 1))
        xv += [None if np.isnan(v) else float(v) for v in x]
        yv += [None if np.isnan(v) else float(v) for v in y]
    return pl.DataFrame(
        {"id": ids, "clock_no": steps, "x": xv, "y": yv},
        schema={"id": pl.String, "clock_no": pl.Int64, "x": pl.Float64, "y": pl.Float64},
    )


def _ccf(df, max_lag=3):
    return lagged_cross_correlation(
        df, "x", "y", id_col="id", clock_no_col="clock_no", max_lag=max_lag
    )


def test_cross_correlation_between_case_heterogeneity_is_not_correlation():
    rng = np.random.default_rng(42)
    xs, ys = [], []
    for i in range(40):
        p = 0.9 if i < 20 else 0.05  # shared case level, x and y independent within a case
        xs.append((rng.random(50) < p).astype(float))
        ys.append((rng.random(50) < p).astype(float))
    out = _ccf(_xy_panel(xs, ys), max_lag=3)
    assert out["lag"].to_list() == list(range(-3, 4))
    assert np.all(np.abs(out["crosscorr"].to_numpy()) < 0.1), out


def _reference_ccf(xs, ys, max_lag):
    dxs = [x - np.nanmean(x) for x in xs]
    dys = [y - np.nanmean(y) for y in ys]
    g0x = sum(float(np.nansum(d**2)) for d in dxs) / sum(int((~np.isnan(d)).sum()) for d in dxs)
    g0y = sum(float(np.nansum(d**2)) for d in dys) / sum(int((~np.isnan(d)).sum()) for d in dys)
    res = []
    for k in range(-max_lag, max_lag + 1):
        num, pairs = 0.0, 0
        for dx, dy in zip(dxs, dys):
            n = len(dx)
            if k >= 0:  # x_t paired with y_{t-k}  (shift(k))
                a, b = dx[k:], dy[: n - k]
            else:  # x_t paired with y_{t+|k|}  (shift(-|k|))
                m = -k
                a, b = dx[: n - m], dy[m:]
            ok = ~np.isnan(a) & ~np.isnan(b)
            num += float((a[ok] * b[ok]).sum())
            pairs += int(ok.sum())
        res.append(num / pairs / np.sqrt(g0x * g0y))
    return np.array(res)


def test_cross_correlation_matches_numpy_reference_with_gaps():
    rng = np.random.default_rng(7)
    max_lag = 3
    xs, ys = [], []
    for i in range(12):
        n = int(rng.integers(15, 40))
        base = np.cumsum(rng.normal(size=n))
        x = 10.0 * i + base + rng.normal(size=n)
        y = -5.0 * i + 0.8 * np.roll(base, 2) + rng.normal(size=n)  # lead/lag structure
        x[rng.random(n) < 0.25] = np.nan
        y[rng.random(n) < 0.25] = np.nan
        xs.append(x)
        ys.append(y)
    out = _ccf(_xy_panel(xs, ys), max_lag=max_lag)
    expected = _reference_ccf(xs, ys, max_lag)
    np.testing.assert_allclose(out["crosscorr"].to_numpy(), expected, rtol=1e-9, atol=1e-12)


def test_cross_correlation_total_variance_zero_returns_nan():
    rng = np.random.default_rng(0)
    xs = [np.zeros(20) for _ in range(5)]
    ys = [(rng.random(20) < 0.5).astype(float) for _ in range(5)]
    out = _ccf(_xy_panel(xs, ys), max_lag=2)  # currently raises ValueError
    assert out.height == 5
    assert np.all(np.isnan(out["crosscorr"].to_numpy())), out
