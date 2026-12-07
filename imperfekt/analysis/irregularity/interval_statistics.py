import polars as pl

from imperfekt.analysis.utils import case_stats as case_stats_module

############################################################
#        Per-Case Interval Statistics                      #
############################################################


def compute_case_interval_statistics(
    delta_t_df: pl.DataFrame,
    id_col: str = "id",
) -> pl.DataFrame:
    """
    Compute per-case summary statistics of inter-observation intervals.

    Parameters:
        delta_t_df (pl.DataFrame): DataFrame with columns [id_col, ..., "interval_seconds"],
                                   one row per interval (already filtered: not-null, > 0).
        id_col (str): Case identifier column.

    Returns:
        pl.DataFrame: One row per case with columns:
            id, n_intervals, mean_seconds, median_seconds, std_seconds,
            cv, iqr_seconds, min_seconds, max_seconds.
    """
    durations = delta_t_df.select(id_col, pl.col("interval_seconds").alias("seconds"))
    case_stats = (
        delta_t_df.group_by(id_col)
        .agg(
            pl.len().alias("n_intervals"),
            pl.col("interval_seconds").mean().alias("mean_seconds"),
            pl.col("interval_seconds").median().alias("median_seconds"),
            pl.col("interval_seconds").std().alias("std_seconds"),
            pl.col("interval_seconds").min().alias("min_seconds"),
            pl.col("interval_seconds").max().alias("max_seconds"),
        )
        .join(case_stats_module.dispersion(durations, by=[id_col]), on=id_col, how="left")
        .select(
            [
                id_col,
                "n_intervals",
                "mean_seconds",
                "median_seconds",
                "std_seconds",
                "cv",
                pl.col("iqr").alias("iqr_seconds"),
                "qcod",
                "min_seconds",
                "max_seconds",
            ]
        )
        .sort(id_col)
    )

    return case_stats


############################################################
#        Per-Case Entropy and Adherence                    #
############################################################


def compute_case_interval_entropy_adherence(
    delta_t_df: pl.DataFrame,
    id_col: str = "id",
    bin_resolution_seconds: float = 60.0,
    adherence_tolerance: float = 0.5,
    min_intervals: int = 2,
) -> pl.DataFrame:
    """
    Compute per-case Shannon entropy and adherence rate of the interval distribution.

    Entropy measures how spread out each case's own interval lengths are.
    Entropy = 0 means all intervals fall in one bin (perfectly regular for that case,
    regardless of what that bin length is or what the dataset average looks like).

    Adherence measures how consistently each case follows *its own* dominant interval
    (not the dataset-wide dominant). A case with a unique but perfectly consistent
    rhythm scores adherence = 1.0.

    Parameters:
        delta_t_df (pl.DataFrame): DataFrame with columns [id_col, ..., "interval_seconds"],
                                   one row per interval (not-null, > 0).
        id_col (str): Case identifier column.
        bin_resolution_seconds (float): Bin width in seconds for discretizing intervals.
        adherence_tolerance (float): Fractional tolerance around each case's own dominant
                                     interval for adherence_rate computation. E.g. 0.5 means
                                     within [dominant * 0.5, dominant * 1.5].
        min_intervals (int): Minimum number of intervals required to compute metrics.
                             Cases with fewer intervals receive null for all metrics.

    Returns:
        pl.DataFrame: One row per case with columns:
            id, entropy_bits, normalized_entropy, adherence_rate, n_adhering_intervals.
            Cases with fewer than min_intervals intervals receive null for all metrics.
    """
    durations = delta_t_df.select(id_col, pl.col("interval_seconds").alias("seconds"))
    return case_stats_module.entropy_adherence(
        durations,
        by=[id_col],
        bin_resolution_seconds=bin_resolution_seconds,
        adherence_tolerance=adherence_tolerance,
        min_n=min_intervals,
    ).sort(id_col)
