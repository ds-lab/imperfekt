from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from scipy.stats import chi2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from imperfekt.analysis.utils import pretty_printing
from imperfekt.config.global_settings import VITALS


def create_lagged_features(df: pl.DataFrame, id_col: str, cols: list) -> pl.DataFrame:
    """
    Adds t-1 to each row
    Parameters:
       df (pl.DataFrame): Input DataFrame
       id_col (str): Column to group by (e.g., patient ID)
       cols (list): List of columns to lag
    Returns:
       pl.DataFrame: DataFrame with lagged features
    """
    lagged_df = df.with_columns(
        [pl.col(col).shift(1).over(id_col).alias(f"{col}_lag1") for col in cols]
    )
    return lagged_df


def compute_severity_indicators(df: pl.DataFrame, cols: list) -> pl.DataFrame:
    """
    Simple severity indicators:
    - Count of abnormal values per timepoint
    - Trend direction (improving/worsening)

    Parameters:
       df (pl.DataFrame): Input DataFrame
       cols (list): List of columns to analyze
    Returns:
       pl.DataFrame: DataFrame with severity indicators
    """
    # Define normal ranges (based on National Early Warning Score)
    normal_ranges = VITALS.NORMAL_RANGES_MAR_MNAR_TEST

    abnormal = [
        ((pl.col(col) < normal_ranges[col][0]) | (pl.col(col) > normal_ranges[col][1])).cast(
            pl.Int8
        )
        for col in cols
        if col in normal_ranges
    ]
    improving = [
        (pl.col(col) - pl.col(f"{col}_lag1") > 0).cast(pl.Int8)
        for col in cols
        if f"{col}_lag1" in df.columns
    ]
    # Variables without a known normal range (or without a lag) contribute nothing; a constant
    # 0 keeps the predictor set the same for every dataset.
    severity_df = df.with_columns(
        (pl.sum_horizontal(abnormal) if abnormal else pl.lit(0, dtype=pl.Int8)).alias(
            "abnormal_count"
        ),
        (pl.sum_horizontal(improving) if improving else pl.lit(0, dtype=pl.Int8)).alias(
            "improving_count"
        ),
    )

    return severity_df


def _impute(X: pl.DataFrame, ids: pl.Series, strategy: str) -> pl.DataFrame:
    """
    Impute missing predictor values (nulls).
    strategy in {'zero','mean','median','ffill_within_id'}.

    'ffill_within_id' carries the last value forward within each case and falls back to the
    column mean where a case has no earlier value.
    """
    X = X.select(pl.all().cast(pl.Float64))
    if strategy == "zero":
        return X.fill_null(0.0)
    if strategy == "mean":
        return X.with_columns(pl.all().fill_null(pl.all().mean()))
    if strategy == "median":
        return X.with_columns(pl.all().fill_null(pl.all().median()))
    if strategy == "ffill_within_id":
        means = X.mean()
        filled = X.with_columns(ids.alias("__id__")).select(
            pl.exclude("__id__").forward_fill().over("__id__")
        )
        # backstop any remaining nulls (e.g., all-missing within an id)
        return filled.with_columns(pl.col(c).fill_null(means[c][0]) for c in X.columns)
    raise ValueError(
        f"impute_strategy must be one of zero|mean|median|ffill_within_id, got {strategy}"
    )


def _standardize(X: pl.DataFrame) -> tuple[pl.DataFrame, dict, dict]:
    """
    Z-score standardize columns of X (population SD; a zero SD is replaced by 1).
    Returns (X_std, means, stds) with means/stds as {column: value}.
    """
    means = X.mean().row(0, named=True)
    stds = {
        c: (v if v not in (0, 0.0) else 1.0) for c, v in X.std(ddof=0).row(0, named=True).items()
    }
    Xs = X.with_columns((pl.col(c) - means[c]) / stds[c] for c in X.columns)
    return Xs, means, stds


def _safe_auc(y_true, y_prob):
    """Return ROC AUC or NaN if only one class is present."""
    y_true = np.asarray(y_true)
    if np.unique(y_true).size < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_prob))


def temporal_mar_mnar_test(
    df: pl.DataFrame,
    mask_df: pl.DataFrame,
    id_col: str = "id",
    clock_col: str = "clock",
    cols: list | None = None,
    alpha: float = 0.05,
    impute_strategy: str = "mean",
    standardize: bool = True,
    save_path: str | Path | None = None,
    save_results: bool = False,
    renderer: str | None = None,
) -> pl.DataFrame:
    """
    Time-series aware MAR/MNAR test based on
    Parameters:
         df (pl.DataFrame): Original DataFrame with values
         mask_df (pl.DataFrame): DataFrame with same shape as df, but binary indicators of missingness
         id_col (str): Column name for grouping (e.g., patient ID)
         clock_col (str): Column name for time ordering
         cols (list | None): List of columns to test. If None, tests all except id_col and clock_col.
         alpha (float): Significance level for LRT
         impute_strategy (str): Strategy for imputing predictors ('zero', 'mean', 'median', 'ffill_within_id')
         standardize (bool): Whether to standardize predictors before modeling
         save_path (str | Path | None): Directory to save plots. If None, plots are not saved.
         save_results (bool): Whether to save results to disk in save_path. If False, results are only returned as a DataFrame.
         renderer (str | None): If set, the missingness-vs-lag plots are shown; otherwise they are only saved (if requested) and closed.
    Exploratory: rows of the same case are treated as independent, so p-values are too small with repeated measurements per case.

    Returns:
       polars.DataFrame: Results of the MAR/MNAR test
    """
    # make sure df and mask_df are sorted
    df = df.sort(by=[id_col, clock_col])
    mask_df = mask_df.sort(by=[id_col, clock_col])
    if cols is None:
        cols = [c for c in df.columns if c not in {id_col, clock_col}]
    # Step 1: Create lagged features
    df_with_lags = create_lagged_features(df, id_col, cols)

    for c in cols:
        plot_missingness_vs_lag_quantiles(
            df_with_lags,
            mask_df,
            var=c,
            id_col=id_col,
            clock_col=clock_col,
            save_path=save_path,
            save_results=save_results,
            renderer=renderer,
        )

    # Step 2: Add severity indicators
    df_enhanced = compute_severity_indicators(df_with_lags, cols)

    ids = df_enhanced[id_col]
    results = []

    for c1 in cols:
        # Skip if no missingness / nothing indicated
        if mask_df[c1].sum() == 0:
            continue

        # Imperfection indicator, y is the dependent variable
        dependent_variable = mask_df[c1].cast(pl.Int64).to_numpy()

        # MAR predictors: other columns + severity indicators
        mar_predictors = []
        for c2 in cols:
            if c2 != c1:
                mar_predictors.append(c2)
                if f"{c2}_lag1" in df_enhanced.columns:
                    mar_predictors.append(f"{c2}_lag1")

        mar_predictors.extend(["abnormal_count", "improving_count"])
        mnar_predictors = mar_predictors.copy()
        own_lag = f"{c1}_lag1"
        if own_lag in df_enhanced.columns:
            mnar_predictors.append(own_lag)

        # Get predictors
        X_mar = _impute(df_enhanced.select(mar_predictors), ids, impute_strategy)
        X_mnar = _impute(df_enhanced.select(mnar_predictors), ids, impute_strategy)

        # standardize (store SD of own_lag for back-transform)
        if standardize:
            # MNAR predictors are a superset of the MAR ones; standardize both with the
            # MNAR statistics so the shared columns are identical in both models
            X_mnar_std, means_union, stds_union = _standardize(X_mnar)
            X_mar_std = X_mar.with_columns(
                (pl.col(c) - means_union[c]) / stds_union[c] for c in X_mar.columns
            )
            stds_mnar = stds_union
        else:
            X_mar_std, X_mnar_std = X_mar, X_mnar
            stds_mnar = None
        mnar_columns = X_mnar_std.columns
        X_mar_std = X_mar_std.to_numpy()
        X_mnar_std = X_mnar_std.to_numpy()

        if len(dependent_variable) < 2:
            continue

        # Fit MAR model
        try:
            # Fit MAR
            mar_model = LogisticRegression(max_iter=1000, C=1e6)
            mar_model.fit(X_mar_std, dependent_variable)
            p_mar = mar_model.predict_proba(X_mar_std)[:, 1]
            ll_mar = _compute_log_likelihood(mar_model, X_mar_std, dependent_variable)
            auc_mar = _safe_auc(dependent_variable, p_mar)

            # Fit MNAR (MAR + own lag)
            mnar_model = LogisticRegression(max_iter=1000, C=1e6)
            mnar_model.fit(X_mnar_std, dependent_variable)
            p_mnar = mnar_model.predict_proba(X_mnar_std)[:, 1]
            ll_mnar = _compute_log_likelihood(mnar_model, X_mnar_std, dependent_variable)
            auc_mnar = _safe_auc(dependent_variable, p_mnar)

            # LRT (1 extra parameter: own lag)
            lrt = 2 * (ll_mnar - ll_mar)
            p_value = 1 - chi2.cdf(lrt, df=1)

            # Extract coefficient for own lag from MNAR model
            coef_map = dict(zip(mnar_columns, mnar_model.coef_[0]))
            coef_std = float(coef_map.get(own_lag, float("nan")))

            # Back-transform to raw units if standardized
            if standardize and stds_mnar is not None and own_lag in stds_mnar:
                s = float(stds_mnar[own_lag])
                coef_lag1_raw = float(coef_std / s) if s > 0 else float("nan")
            else:
                coef_lag1_raw = coef_std

            results.append(
                {
                    "column": c1,
                    "lrt_statistic": float(lrt),
                    "p_value": float(p_value),
                    "decision": "Likely MNAR"
                    if p_value < alpha
                    else "No strong evidence against MAR",
                    "sample_size": int(len(dependent_variable)),
                    "missing_count": int(dependent_variable.sum()),
                    "coef_lag1_mnar": coef_lag1_raw,  # positive = higher value at lag1 means higher missingness probability
                    "auc_mar": float(auc_mar),
                    "auc_mnar": float(auc_mnar),
                    "loglik_mar": float(ll_mar),  # higher is better
                    "loglik_mnar": float(ll_mnar),
                }
            )

        except Exception as e:
            results.append({"column": c1, "error": str(e)})

    if len(results) == 0:
        pretty_printing.rich_warning("No results for MAR-MNAR testing.")
        return pl.DataFrame(
            {
                "column": [],
                "lrt_statistic": [],
                "p_value": [],
                "decision": [],
                "sample_size": [],
                "missing_count": [],
                "coef_lag1_mnar": [],
                "auc_mar": [],
                "auc_mnar": [],
                "loglik_mar": [],
                "loglik_mnar": [],
            }
        )

    return pl.DataFrame(results)


def _compute_log_likelihood(model, X, y):
    """Helper to compute log-likelihood"""
    p = np.clip(model.predict_proba(X)[:, 1], 1e-12, 1 - 1e-12)
    return float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))


def plot_missingness_vs_lag_quantiles(
    df: pl.DataFrame,
    mask_df: pl.DataFrame,
    var: str,
    id_col="id",
    clock_col="clock",
    q=10,
    save_path: str | Path | None = None,
    save_results: bool = True,
    renderer: str | None = None,
):
    """
    Plot P(var missing at t) against quantile bins of var at t-1, with a normal-approximation
    95% CI per bin. Bins are the global quantiles of the lagged values (duplicate edges
    dropped, lowest edge included), like pandas.qcut.

    Returns:
        The matplotlib figure, or None if the lagged values do not span more than one bin edge.
    """
    lag_col = f"{var}_lag1"
    if lag_col not in df.columns:
        raise ValueError(f"{lag_col} not found. Create lag first.")

    lag = df.sort([id_col, clock_col])[lag_col].cast(pl.Float64).to_numpy()
    missing = mask_df.sort([id_col, clock_col])[var].cast(pl.Float64).to_numpy()
    valid = ~np.isnan(lag)  # only rows with a valid lag
    lag, missing = lag[valid], missing[valid]
    if lag.size == 0:
        return None

    edges = np.unique(np.quantile(lag, np.linspace(0, 1, q + 1)))
    if edges.size < 2:
        return None
    # right-closed bins (e_i, e_{i+1}], the lowest value goes into the first bin
    bin_idx = np.clip(np.searchsorted(edges, lag, side="left") - 1, 0, edges.size - 2)
    n = np.bincount(bin_idx, minlength=edges.size - 1)
    n_missing = np.bincount(bin_idx, weights=missing, minlength=edges.size - 1)
    observed = n > 0
    n, n_missing = n[observed], n_missing[observed]
    bin_center = ((edges[:-1] + edges[1:]) / 2)[observed]

    missing_rate = n_missing / n
    # approximate 95% CI (normal approx)
    z = 1.96
    se = np.sqrt(missing_rate * (1 - missing_rate) / n)
    ci_low = np.clip(missing_rate - z * se, 0, 1)
    ci_high = np.clip(missing_rate + z * se, 0, 1)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.errorbar(
        bin_center,
        missing_rate,
        yerr=[missing_rate - ci_low, ci_high - missing_rate],
        fmt="o-",
        capsize=3,
    )
    ax.set_xlabel(f"{var} (t-1) — quantile bin centers")
    ax.set_ylabel("P(missing at t)")
    ax.set_title(f"Missingness vs {var}_lag1 (overall, q={q})")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    if save_results and save_path is not None:
        fig.savefig(f"{save_path}/missingness_vs_{var}_lag1.png")
    if renderer:
        plt.show()
    plt.close(fig)
    return fig


if __name__ == "__main__":
    # Example usage
    df = pl.DataFrame(
        {
            "id": ["a"] * 10 + ["b"] * 10,
            "clock": [f"2023-10-01 12:{i:02d}:00" for i in range(10)] * 2,
            "clock_no": list(range(1, 11)) * 2,
            "heartrate": [1.0, 2.0, None, 4.0, 5.0, 6.0, None, 8.0, 9.0, 10.0] * 2,
            "resprate": [100.0, None, 10.0, 10.0, 140.0, None, 10.0, 10.0, 10.0, 10.0] * 2,
            "sbp": [20.0, 221.0, 22.0, None, 24.0, 252.0, 26.0, None, 28.0, 29.0] * 2,
            "o2sat": [30.0, 31.0, 32.0, None, 34.0, 35.0, 36.0, None, 38.0, 39.0] * 2,
        }
    ).with_columns(
        [
            pl.col("clock").str.strptime(pl.Datetime, format="%Y-%m-%d %H:%M:%S"),
        ]
    )

    mask_df = df.with_columns(
        [
            pl.col("heartrate").is_null().cast(pl.Int8).alias("heartrate"),
            pl.col("resprate").is_null().cast(pl.Int8).alias("resprate"),
            pl.col("sbp").is_null().cast(pl.Int8).alias("sbp"),
            pl.col("o2sat").is_null().cast(pl.Int8).alias("o2sat"),
        ]
    )

    # Run the MAR/MNAR test
    results = temporal_mar_mnar_test(df, mask_df, cols=["heartrate", "resprate", "sbp", "o2sat"])
    print(results)
