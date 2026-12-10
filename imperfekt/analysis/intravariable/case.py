import polars as pl

from imperfekt.analysis.intravariable.gap_statistics import analyze_gap_lengths
from imperfekt.analysis.utils import case_stats


def case_metrics(
    mask: pl.DataFrame,
    cols: list[str],
    id_col: str = "id",
    clock_col: str = "clock",
    clock_no_col: str = "clock_no",
    bin_resolution_seconds: float = 60.0,
    adherence_tolerance: float = 0.5,
    min_intervals: int = 2,
    extended: bool = False,
) -> pl.DataFrame:
    """
    Compute the per-case, per-variable intravariable imperfection metrics.

    Pure: no plots, no files, no output. Every (case, variable) pair of the mask gets a
    row; metrics that are undefined for a pair are null.

    Metrics (T = rows of the case, T_i = rows where the variable is imperfect):
        indicated_pct      : |T_i| / |T| * 100, the overall imperfection burden, on [0, 100]
        indicated_centroid : mean position of T_i on the case's normalized [0, 1] timeline,
                             from its first to its last row (~0 front-loaded, ~0.5 symmetric,
                             ~1 back-loaded). Null without imperfect rows or without a time span.
        gap_adh_rate       : fraction of gaps within the adherence tolerance of the case's
                             dominant gap length (inverted: low = more imperfect)
        gap_entropy        : Shannon entropy of the binned gap lengths, normalized by log2 of
                             the number of distinct bins
        gap_median_seconds : median gap length in seconds (level, descriptive only). Null
                             without a gap; defined from a single gap on.
        gap_dominant_seconds : the case's dominant gap length in seconds, the reference of
                             gap_adh_rate (level, descriptive only). Null where gap_adh_rate is.

    With ``extended=True`` two more metrics follow, computed over the case's gap lengths like
    the interval metrics of the irregularity aspect:
        gap_cv             : σ / μ of the gap lengths; null below two gaps
        gap_qcod           : (Q3 − Q1) / (Q3 + Q1) of the gap lengths; null without a gap

    A gap is the time between two consecutive observed values of a variable that have at
    least one imperfect row between them. Gap entropy and adherence are null for fewer than
    ``min_intervals`` gaps.

    Parameters:
        mask (pl.DataFrame): Binary mask (1 = imperfect, 0 = observed) with the columns
            [id_col, clock_col, clock_no_col, *cols].
        cols (list[str]): Variables to analyze.
        id_col (str): Case identifier column.
        clock_col (str): Timestamp column (Datetime/Date, or numeric seconds).
        clock_no_col (str): Integer time-ordering column.
        bin_resolution_seconds (float): Bin width for entropy/adherence computation.
        adherence_tolerance (float): Fractional tolerance around the dominant gap length.
        min_intervals (int): Minimum number of gaps for entropy and adherence.
        extended (bool): Also compute gap_cv and gap_qcod.

    Returns:
        pl.DataFrame: One row per (id_col, variable) with the six metric columns (eight with
            ``extended``).
    """
    keys = [id_col, "variable"]
    long = mask.unpivot(
        on=cols,
        index=[id_col, clock_col, clock_no_col],
        variable_name="variable",
        value_name="_imperfect",
    )

    # Position of a row on the case's [0, 1] timeline; identical for every variable.
    # Datetime/Date clocks give seconds via .dt.total_seconds(); numeric clocks are seconds.
    dtype = mask.schema[clock_col]
    temporal = dtype == pl.Datetime or dtype == pl.Date or dtype == pl.Duration

    def seconds(diff: pl.Expr) -> pl.Expr:
        return diff.dt.total_seconds() if temporal else diff.cast(pl.Float64)

    span = seconds(pl.col(clock_col).max() - pl.col(clock_col).min())
    position = seconds(pl.col(clock_col) - pl.col(clock_col).min()) / span
    burden = long.group_by(keys).agg(
        (pl.col("_imperfect").mean() * 100).alias("indicated_pct"),
        pl.when(span > 0)
        .then(position.filter(pl.col("_imperfect") == 1).mean())
        .alias("indicated_centroid"),
    )

    gaps = analyze_gap_lengths(mask, cols, id_col, clock_col, clock_no_col).filter(
        (pl.col("count_clock_no") > 0) & pl.col("time_length").is_not_null()
    )
    regularity = case_stats.entropy_adherence(
        gaps.select(*keys, pl.col("time_length").cast(pl.Float64).alias("seconds")),
        by=keys,
        bin_resolution_seconds=bin_resolution_seconds,
        adherence_tolerance=adherence_tolerance,
        min_n=min_intervals,
    ).select(
        *keys,
        pl.col("adherence_rate").alias("gap_adh_rate"),
        pl.col("normalized_entropy").alias("gap_entropy"),
        pl.col("dominant_seconds").alias("gap_dominant_seconds"),
    )
    median_gap = gaps.group_by(keys).agg(
        pl.col("time_length").cast(pl.Float64).median().alias("gap_median_seconds")
    )

    frame = (
        mask.select(id_col)
        .unique()
        .join(pl.DataFrame({"variable": cols}), how="cross")
        .join(burden, on=keys, how="left")
        .join(regularity, on=keys, how="left")
        .join(median_gap, on=keys, how="left")
    )
    metrics = [
        "indicated_pct",
        "indicated_centroid",
        "gap_adh_rate",
        "gap_entropy",
        "gap_median_seconds",
        "gap_dominant_seconds",
    ]
    if extended:
        dispersion = case_stats.dispersion(
            gaps.select(*keys, pl.col("time_length").cast(pl.Float64).alias("seconds")), by=keys
        ).select(*keys, pl.col("cv").alias("gap_cv"), pl.col("qcod").alias("gap_qcod"))
        frame = frame.join(dispersion, on=keys, how="left")
        metrics += ["gap_cv", "gap_qcod"]
    return frame.select(*keys, *metrics).sort(keys)
