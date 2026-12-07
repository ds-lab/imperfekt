import polars as pl

from imperfekt.analysis.utils import case_stats, masking


def compute_intervals(
    df: pl.DataFrame, cols: list[str], id_col: str = "id", clock_col: str = "clock"
) -> pl.DataFrame:
    """
    Compute the inter-observation intervals of every case.

    Only observation occasions (rows with at least one non-null value in ``cols``) enter the
    computation; all-null rows are dropped before differencing.

    Handles Datetime clock columns (intervals in seconds via .dt.total_seconds()) and numeric
    clock columns (plain difference, assumed to be seconds, cast to Float64).

    The "interval_seconds" column is the time between consecutive occasions of a case. The
    first occasion per case (null) and zero-length intervals (duplicate timestamps) are
    filtered out.

    Parameters:
        df (pl.DataFrame): Frame with the id, clock and value columns.
        cols (list[str]): Value columns that define an observation occasion.
        id_col (str): Case identifier column.
        clock_col (str): Timestamp column.

    Returns:
        pl.DataFrame: Occasion rows sorted by id and clock, one per interval, with an
            additional "interval_seconds" column.
    """
    sorted_df = df.filter(masking.occasion_filter(cols)).sort([id_col, clock_col])
    clock_dtype = sorted_df[clock_col].dtype

    is_temporal = (
        clock_dtype == pl.Datetime
        or clock_dtype == pl.Date
        or clock_dtype == pl.Duration
        or str(clock_dtype).startswith("Datetime")
    )

    diff = pl.col(clock_col).diff().over(id_col)
    interval = diff.dt.total_seconds() if is_temporal else diff.cast(pl.Float64)

    return (
        sorted_df.with_columns(interval.alias("interval_seconds"))
        .filter(pl.col("interval_seconds").is_not_null())
        .filter(pl.col("interval_seconds") > 0)
    )


def case_metrics(
    df: pl.DataFrame,
    cols: list[str],
    id_col: str = "id",
    clock_col: str = "clock",
    case_ids: pl.Series | list | None = None,
    bin_resolution_seconds: float = 60.0,
    adherence_tolerance: float = 0.5,
    min_intervals: int = 2,
) -> pl.DataFrame:
    """
    Compute the per-case irregularity metrics.

    Pure: no plots, no files, no output. These describe the *observation rhythm*, how
    regularly a case was sampled, independently of the observed values. Over the
    inter-observation intervals Δt of a case, measured between observation occasions
    (all-null rows excluded):

        interval_cv       : σ(Δt) / μ(Δt); unbounded ≥ 0. Null below two intervals.
        interval_qcod     : (Q3 − Q1) / (Q3 + Q1), a robust counterpart to interval_cv
                            (linear interpolation). Defined from one interval on (0 for one).
        interval_adh_rate : fraction of intervals within the adherence tolerance of the
                            case's dominant interval (inverted: low = more irregular).
                            Null below ``min_intervals`` intervals.
        interval_entropy  : Shannon entropy of the binned intervals, normalized by log2 of the
                            number of distinct bins. Null below ``min_intervals`` intervals.
        interval_median_seconds : median interval in seconds (level, descriptive only).
                            Defined from one interval on.
        interval_dominant_seconds : the case's dominant interval in seconds, the reference of
                            interval_adh_rate (level, descriptive only). Null where that is.

    A case with at most one occasion has no interval, so all metrics are null.

    Parameters:
        df (pl.DataFrame): Frame with the id, clock and value columns.
        cols (list[str]): Value columns that define an observation occasion.
        id_col (str): Case identifier column.
        clock_col (str): Timestamp column.
        case_ids (pl.Series | list | None): Cases that must appear in the result; those
            without an interval get null metrics. Defaults to the cases in ``df``.
        bin_resolution_seconds (float): Bin width for entropy/adherence computation.
        adherence_tolerance (float): Fractional tolerance around the dominant interval.
        min_intervals (int): Minimum number of intervals for entropy and adherence.

    Returns:
        pl.DataFrame: One row per case with id_col and the six metric columns.
    """
    durations = compute_intervals(df, cols, id_col, clock_col).select(
        id_col, pl.col("interval_seconds").alias("seconds")
    )
    dispersion = case_stats.dispersion(durations, by=[id_col])
    median = durations.group_by(id_col).agg(pl.col("seconds").median().alias("median_seconds"))
    regularity = case_stats.entropy_adherence(
        durations,
        by=[id_col],
        bin_resolution_seconds=bin_resolution_seconds,
        adherence_tolerance=adherence_tolerance,
        min_n=min_intervals,
    )
    cases = df.select(id_col).unique() if case_ids is None else pl.DataFrame({id_col: case_ids})
    return (
        cases.join(dispersion, on=id_col, how="left")
        .join(regularity, on=id_col, how="left")
        .join(median, on=id_col, how="left")
        .select(
            id_col,
            pl.col("cv").alias("interval_cv"),
            pl.col("qcod").alias("interval_qcod"),
            pl.col("adherence_rate").alias("interval_adh_rate"),
            pl.col("normalized_entropy").alias("interval_entropy"),
            pl.col("median_seconds").alias("interval_median_seconds"),
            pl.col("dominant_seconds").alias("interval_dominant_seconds"),
        )
        .sort(id_col)
    )
