import polars as pl

############################################################
#          Burstiness Coefficient Analysis                 #
############################################################


def compute_burstiness_coefficient(
    delta_t_df: pl.DataFrame,
    id_col: str = "id",
) -> pl.DataFrame:
    """
    Compute the burstiness coefficient B per case.

    B = (std - mean) / (std + mean)  (Goh & Barabasi, 2006), equivalently (CV - 1) / (CV + 1)
    with CV = std / mean.
    Range: [-1, 1]
        B = -1  perfectly regular (all intervals equal)
        B =  0  Poisson process (random)
        B >  0  bursty (clusters of events separated by long gaps)

    Cases with fewer than 3 intervals receive a null burstiness_coeff (std_interval is computed from 2 intervals on).

    Parameters:
        delta_t_df (pl.DataFrame): DataFrame with [id_col, ..., "interval_seconds"],
                                   one row per interval (not-null, > 0).
        id_col (str): Case identifier column.

    Returns:
        pl.DataFrame: One row per case with columns:
            id, n_intervals, mean_interval, std_interval, burstiness_coeff.
    """
    case_stats = (
        delta_t_df.group_by(id_col)
        .agg(
            pl.len().alias("n_intervals"),
            pl.col("interval_seconds").mean().alias("mean_interval"),
            pl.col("interval_seconds").std().alias("std_interval"),
        )
        .with_columns(
            pl.when(
                (pl.col("n_intervals") >= 3)
                & (pl.col("mean_interval") + pl.col("std_interval") != 0)
            )
            .then(
                (pl.col("std_interval") - pl.col("mean_interval"))
                / (pl.col("std_interval") + pl.col("mean_interval"))
            )
            .otherwise(None)
            .alias("burstiness_coeff")
        )
        .select([id_col, "n_intervals", "mean_interval", "std_interval", "burstiness_coeff"])
        .sort(id_col)
    )

    # Preserve cases that have 0 intervals (single-observation cases)
    all_cases = delta_t_df.select(pl.col(id_col).unique()).sort(id_col)
    case_stats = all_cases.join(case_stats, on=id_col, how="left")

    return case_stats


def compute_global_burstiness(case_burstiness: pl.DataFrame) -> pl.DataFrame:
    """
    Summarize the per-case burstiness coefficients, every case weighted equally.

    Only cases with at least 3 intervals and a defined coefficient enter; the others cannot
    be characterized individually.

    Parameters:
        case_burstiness (pl.DataFrame): Output of compute_burstiness_coefficient.

    Returns:
        pl.DataFrame: Single row with n_cases, median and mean of burstiness_coeff.
    """
    values = case_burstiness.filter(
        (pl.col("n_intervals") >= 3) & pl.col("burstiness_coeff").is_not_null()
    )["burstiness_coeff"]
    return pl.DataFrame(
        {"n_cases": [values.len()], "median": [values.median()], "mean": [values.mean()]}
    )
