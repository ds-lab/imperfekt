from pathlib import Path

import numpy as np
import polars as pl
from statsmodels.tsa.seasonal import STL

from imperfekt.analysis.utils import pretty_printing


def acf(
    mask_df: pl.DataFrame,
    col: str,
    id_col: str = "id",
    clock_no_col: str = "clock_no",
    max_lag: int = 20,
    seasonal_trend_decomposition: bool = False,
    stl_period: int = 7,
    save_path: str | Path | None = None,
    save_results: bool = True,
    addition_to_save_path: str | None = None,
):
    """
    Compute lagged autocorrelation estimate of the imperfection indicator for a variable.
    Only uses positive lags (lag>0), because autocorrelation is symmetric.
    Ressource: https://en.wikipedia.org/wiki/Autocorrelation#:~:text=an%20estimate%20of%20the%20autocorrelation%20coefficient%20may%20be%20obtained%20as

    The panel autocorrelation centres within each case: d = x - mean_case(x), where the case
    mean runs over the case's non-null values. gamma_k = sum(d_t * d_{t-k}) / n_pairs_k over
    within-case pairs where both values exist, gamma_0 = sum(d^2) / N_valid, and
    rho_k = gamma_k / gamma_0. Centring within cases keeps differences between cases (for
    example cases that are missing more often overall) from appearing as autocorrelation.
    If the total variance is 0 (constant column) or every case is constant on its own
    (within-case variance 0), the autocorrelation is undefined and the result is NaN for all
    lags, with a message instead of an error.

    Example:
    If col is imperfect at time t, the autocorrelation at lag 1 will be positive if col is likely to also be imperfect at time t+1.

    Parameters:
        mask_df (pl.DataFrame): DataFrame with a mask indicating imperfect values (1=missing/noisy/indicated, 0=observed/normal).
        col (str): Column to analyze.
        id_col (str): ID column.
        clock_no_col (str): Time ordering column.
        max_lag (int): Maximum lag to compute.
        seasonal_trend_decomposition (bool): Whether to perform seasonal trend decomposition (default: False).
        stl_period (int): Seasonal period for decomposition (default: 7).
        save_path (str): Path to save the results CSV and STL plot (optional).
        save_results (bool): Whether to save the results (default: True).

    Returns:
        autocorrs (pl.DataFrame): DataFrame with columns 'lag' and 'autocorr' containing the autocorrelation values for each lag.
    """
    # Sort so that the within-case shifts follow time order.
    mask_df = mask_df.sort([id_col, clock_no_col])

    if max_lag < 1:
        raise ValueError("max_lag must be at least 1.")
    elif max_lag > mask_df.height:
        max_lag = mask_df.height - 1

    var_m = mask_df.select(pl.var(col)).item()
    if var_m is None or var_m == 0:
        pretty_printing.rich_info(
            f"Column '{col}' is constant, autocorrelation is not defined; returning NaN."
        )
        lags = np.arange(1, max_lag + 1)
        acf_df = pl.DataFrame(
            {"lag": lags, "autocorr": [float("nan")] * len(lags)},
            schema={"lag": pl.Int64, "autocorr": pl.Float64},
        )
        if save_results and save_path:
            acf_df.write_csv(Path(save_path) / str(addition_to_save_path or "autocorrelation.csv"))
        return acf_df

    # Centre within each case (mean over the case's non-null values; nulls stay null).
    d_col = "_acf_d"
    centred = mask_df.select(
        pl.col(id_col),
        (pl.col(col).cast(pl.Float64) - pl.col(col).cast(pl.Float64).mean().over(id_col)).alias(
            d_col
        ),
    )
    n_valid = centred.select(pl.col(d_col).is_not_null().sum()).item()
    gamma0 = centred.select((pl.col(d_col) ** 2).sum()).item() / n_valid if n_valid else 0.0

    lags = np.arange(1, max_lag + 1)
    acfs: list[float] = []
    if not gamma0 or not np.isfinite(gamma0) or gamma0 <= 1e-12 * max(var_m or 0.0, 1e-300):
        pretty_printing.rich_warning(
            f"Every case is constant for '{col}' (no variation within cases). "
            "Autocorrelation within cases is undefined; returning NaN."
        )
        acfs = [float("nan")] * len(lags)
    else:
        for lag in lags:
            # Shift within each case; only pairs where both values exist contribute.
            pairs = centred.with_columns(
                pl.col(d_col).shift(int(lag)).over(id_col).alias("_acf_d_lag")
            ).drop_nulls([d_col, "_acf_d_lag"])
            n_pairs = pairs.height
            if n_pairs == 0:
                break
            numer = pairs.select((pl.col(d_col) * pl.col("_acf_d_lag")).sum()).item()
            acfs.append(numer / n_pairs / gamma0)

    # Cut lags to fit the length of acfs
    lags = lags[: len(acfs)]
    acf_df = pl.DataFrame(
        {"lag": lags, "autocorr": acfs}, schema={"lag": pl.Int64, "autocorr": pl.Float64}
    )

    if seasonal_trend_decomposition:
        values = acf_df["autocorr"].to_numpy()
        if not np.all(np.isfinite(values)):
            pretty_printing.rich_warning(
                "Skipping STL decomposition: autocorrelation contains NaN values."
            )
        else:
            stl = STL(values, period=stl_period, robust=True)
            res = stl.fit()
            fig = res.plot()

            if save_path and save_results:
                fig.savefig(Path(save_path) / "stl_plot.png")
                print(f"STL plot saved to {Path(save_path) / 'stl_plot.png'}")

    if save_results and save_path:
        acf_df.write_csv(Path(save_path) / str(addition_to_save_path or "autocorrelation.csv"))
        print(
            f"Autocorrelation results saved to {Path(save_path) / (addition_to_save_path or 'autocorrelation.csv')}"
        )
    return acf_df


if __name__ == "__main__":
    # Example usage
    data = {
        "id": [
            "a",
            "a",
            "a",
            "a",
            "a",
            "a",
            "a",
            "a",
            "b",
            "b",
            "b",
            "b",
            "b",
            "b",
            "b",
            "b",
        ],
        "clock_no": [1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7, 8],
        "vital": [
            None,
            2.0,
            None,
            4.0,
            None,
            4.0,
            None,
            5.0,
            None,
            2.0,
            None,
            4.0,
            None,
            4.0,
            None,
            5.0,
        ],
    }
    df = pl.DataFrame(data)
    mask_df = df.with_columns(vital=pl.col("vital").is_null().cast(pl.Int8).alias("vital"))

    autocorrs = acf(mask_df, col="vital")
    print(autocorrs)
