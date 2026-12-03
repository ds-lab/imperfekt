"""Tests for step 1 fixes (written test-first, before the implementation).

I3: ACF centres within cases; I6: Spearman listwise correlation; I5: plausibility mask is
fitted once on the cohort and sliced for groups/events; I7: run() delivers case metrics for
every aspect; plus the Preliminary/Irregularity exports.
"""

from datetime import datetime, timedelta

import matplotlib
import numpy as np
import polars as pl
import pytest

from imperfekt import Imperfekt, datasets
from imperfekt.analysis.intravariable.autocorrelation import acf
from imperfekt.analysis.preliminary.preliminary import Preliminary

T0 = datetime(2024, 1, 1)
FIVE_MINUTES_US = 5 * 60 * 10**6  # int window_size is compared to a Duration in microseconds


@pytest.fixture(autouse=True)
def _no_plot_windows(monkeypatch):
    monkeypatch.setattr(matplotlib.pyplot, "show", lambda *a, **k: None)


def _panel(rows_per_case: list[np.ndarray], col: str = "m") -> pl.DataFrame:
    ids, steps, vals = [], [], []
    for i, arr in enumerate(rows_per_case):
        ids += [f"c{i:03d}"] * len(arr)
        steps += list(range(1, len(arr) + 1))
        vals += list(arr)
    return pl.DataFrame({"id": ids, "clock_no": steps, col: vals})


def _run_acf(df, col="m", max_lag=3):
    return acf(df, col, id_col="id", clock_no_col="clock_no", max_lag=max_lag, save_results=False)


# --------------------------------------------------------------------------- ACF (I3)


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


# --------------------------------------------------------------- correlation (I6)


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


# ------------------------------------------------- mask fitted once (I5), group/event


def _plausibility_frame(seed: int = 0) -> pl.DataFrame:
    """Tight values for some rows and widely spread ones for others, all centred at 50."""
    rng = np.random.default_rng(seed)
    n_cases, n_steps = 20, 40
    rows = [
        (f"c{i:02d}", T0 + timedelta(minutes=t), i, t)
        for i in range(n_cases)
        for t in range(n_steps)
    ]
    ids, clocks, case_idx, t_idx = zip(*rows)
    return pl.DataFrame({"id": ids, "clock": clocks, "case": case_idx, "t": t_idx}), rng


def _expected_child_mask(parent_mask: pl.DataFrame, keep: pl.Expr, cols) -> pl.DataFrame:
    return parent_mask.filter(keep).select(["id", "clock", *cols]).sort(["id", "clock"])


def _child_mask(child, cols) -> pl.DataFrame:
    return child.mask.select(["id", "clock", *cols]).sort(["id", "clock"])


def test_grouped_analysis_uses_cohort_mask():
    base, rng = _plausibility_frame()
    n = base.height
    wide = base["case"].to_numpy() >= 10  # group "B": wide spread, group "A": tight
    v = 50.0 + np.where(wide, rng.normal(0, 30, n), rng.normal(0, 1, n))
    # Outlier for the cohort fences (~102), but inside group B's own fences (~130).
    first_b = int(np.argmax(wide))
    v[first_b] = 120.0
    df = base.select("id", "clock").with_columns(
        pl.Series("v", v),
        pl.Series("grp", np.where(wide, "B", "A")),
    )

    parent = Imperfekt(
        df,
        cols=["v"],
        imperfection="plausibility",
        renderer=None,
        save_path=None,
    )
    flagged_id, flagged_clock = df["id"][first_b], df["clock"][first_b]
    assert (
        parent.mask.filter((pl.col("id") == flagged_id) & (pl.col("clock") == flagged_clock))[
            "v"
        ].item()
        == 1
    )  # precondition: cohort flags it

    parent.run_grouped_analysis(annotation_col="grp", save_results=False)

    group_ids = {g: df.filter(pl.col("grp") == g)["id"].unique().to_list() for g in ("A", "B")}
    for g in ("A", "B"):
        expected = _expected_child_mask(parent.mask, pl.col("id").is_in(group_ids[g]), ["v"])
        actual = _child_mask(parent.group_results[g], ["v"])
        assert actual.equals(expected), f"group {g}: child mask differs from parent slice"

    child_b = parent.group_results["B"].mask
    assert (
        child_b.filter((pl.col("id") == flagged_id) & (pl.col("clock") == flagged_clock))[
            "v"
        ].item()
        == 1
    )


def test_event_analysis_uses_cohort_mask():
    base, rng = _plausibility_frame(seed=1)
    n = base.height
    minute = base["t"].to_numpy()
    in_event = (minute >= 15) & (minute <= 25)  # window around an event at minute 20
    v = 50.0 + np.where(in_event, rng.normal(0, 30, n), rng.normal(0, 1, n))
    first_event_row = int(np.argmax(in_event))
    # mcar_test needs a second column
    w = 50.0 + np.where(in_event, rng.normal(0, 30, n), rng.normal(0, 1, n))
    v[first_event_row] = 120.0  # cohort outlier, but inside the event subset's own fences
    df = base.select("id", "clock").with_columns(pl.Series("v", v), pl.Series("w", w))

    parent = Imperfekt(
        df,
        cols=["v", "w"],
        imperfection="plausibility",
        renderer=None,
        save_path=None,
    )
    flagged_id, flagged_clock = df["id"][first_event_row], df["clock"][first_event_row]
    assert (
        parent.mask.filter((pl.col("id") == flagged_id) & (pl.col("clock") == flagged_clock))[
            "v"
        ].item()
        == 1
    )  # precondition

    events = pl.DataFrame({"id": df["id"].unique().sort().to_list()}).with_columns(
        pl.lit(T0 + timedelta(minutes=20)).alias("clock")
    )
    parent.run_event_based_analysis(events, window_size=FIVE_MINUTES_US, save_results=False)

    window = pl.col("clock").is_between(T0 + timedelta(minutes=15), T0 + timedelta(minutes=25))
    for label, keep in (("event", window), ("non_event", ~window)):
        expected = _expected_child_mask(parent.mask, keep, ["v", "w"])
        actual = _child_mask(parent.event_results[label], ["v", "w"])
        assert actual.equals(expected), f"{label}: child mask differs from parent slice"

    ev = parent.event_results["event"].mask
    assert (
        ev.filter((pl.col("id") == flagged_id) & (pl.col("clock") == flagged_clock))["v"].item()
        == 1
    )


# ---------------------------------------------------------------- run() / I7


def test_run_delivers_case_metrics_for_all_aspects():
    df = datasets.mcar_df(n_cases=15, n_steps=(20, 30), p=0.2, seed=0)
    imp = Imperfekt(df, renderer=None, save_path=None)
    imp.run(save_results=False, generate_html=False)

    for name in ("preliminary", "irregularity", "intravariable", "intervariable"):
        cm = getattr(imp, name).results.cm_case_metrics
        assert cm is not None and cm.height > 0, f"{name}: cm_case_metrics missing/empty"

    stratum_cols = [c for c in imp.irregularity.results.cm_case_metrics.columns if "stratum" in c]
    assert stratum_cols == []


# ------------------------------------------------------------------- exports


def test_top_level_exports():
    from imperfekt import Irregularity, Preliminary  # noqa: F401
    import imperfekt

    assert "Preliminary" in imperfekt.__all__ and "Irregularity" in imperfekt.__all__
