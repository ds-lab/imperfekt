import matplotlib
import numpy as np
import polars as pl
import pytest

from imperfekt import datasets
from imperfekt.analysis.intervariable import marmnar


def test_module_does_not_use_pandas():
    assert not hasattr(marmnar, "pd")


def test_ffill_within_id_does_not_cross_cases():
    X = pl.DataFrame({"x": [1.0, None, None, None, 5.0]})
    ids = pl.Series("id", ["a", "a", "b", "b", "b"])
    out = marmnar._impute(X, ids, "ffill_within_id")["x"].to_list()
    # a: forward fill; b starts with nulls -> no earlier value in b -> column mean (3.0)
    assert out == [1.0, 1.0, 3.0, 3.0, 5.0]


@pytest.mark.parametrize(
    "strategy, expected",
    [("zero", [1.0, 0.0, 4.0]), ("mean", [1.0, 2.5, 4.0]), ("median", [1.0, 2.5, 4.0])],
)
def test_simple_imputation(strategy, expected):
    X = pl.DataFrame({"x": [1.0, None, 4.0]})
    assert marmnar._impute(X, pl.Series(["a"] * 3), strategy)["x"].to_list() == expected


def test_standardize_keeps_constant_column_finite():
    X = pl.DataFrame({"x": [1.0, 2.0, 3.0], "c": [7.0, 7.0, 7.0]})
    Xs, means, stds = marmnar._standardize(X)
    assert stds["c"] == 1.0
    assert Xs["c"].to_list() == [0.0, 0.0, 0.0]
    assert Xs["x"].std(ddof=0) == pytest.approx(1.0)


def test_lag_quantile_plot_matches_bins(monkeypatch):
    shown = []
    monkeypatch.setattr(matplotlib.pyplot, "show", lambda *a, **k: shown.append(1))
    lag = np.arange(1.0, 101.0)
    df = pl.DataFrame({"id": ["a"] * 100, "clock": np.arange(100), "v_lag1": lag})
    # missing exactly in the top 30 % of lagged values
    mask = pl.DataFrame({"id": ["a"] * 100, "clock": np.arange(100), "v": (lag > 70).astype(int)})
    fig = marmnar.plot_missingness_vs_lag_quantiles(df, mask, "v", q=10, renderer=None)
    assert shown == []  # no renderer -> nothing pops up
    rates = fig.axes[0].lines[0].get_ydata()
    np.testing.assert_allclose(rates, [0] * 7 + [1] * 3)


def test_mnar_dataset_is_detected():
    from imperfekt.analysis.intervariable.intervariable import IntervariableImperfection

    iv = IntervariableImperfection(df=datasets.mnar_df(n_cases=40), save_path=None, renderer=None)
    iv.mar_mnar_test(save_results=False)
    res = iv.results.mar_mnar_results
    assert (res["p_value"] < 0.05).all()
    assert (res["coef_lag1_mnar"] > 0).all()  # higher values -> more likely missing
