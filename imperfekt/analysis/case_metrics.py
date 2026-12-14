import polars as pl

from imperfekt.analysis.intervariable import case as intervariable_case
from imperfekt.analysis.intravariable import case as intravariable_case
from imperfekt.analysis.irregularity import case as irregularity_case
from imperfekt.analysis.preliminary import case as preliminary_case
from imperfekt.analysis.utils import masking

# Level metrics: the typical gap and interval length in seconds. They do describe data quality
# (temporal resolution, length of the gaps), but on an absolute time scale that mostly reflects
# the sampling protocol (e.g. 5 vs 60 minutes), unlike the scale-free quality metrics. stratify
# leaves them out so that strata do not split by protocol; compare_groups tests them only with
# include_levels=True.
LEVEL_METRICS = frozenset(
    {
        "gap_median_seconds",
        "gap_dominant_seconds",
        "interval_median_seconds",
        "interval_dominant_seconds",
    }
)

# Optional metrics, only computed with ``extended=True``. stratify leaves them out so the
# strata do not depend on the flag.
EXTENDED_METRICS = frozenset({"gap_cv", "gap_qcod"})


def case_metrics(
    df: pl.DataFrame,
    *,
    id_col: str = "id",
    clock_col: str = "clock",
    clock_no_col: str = "clock_no",
    cols: list | None = None,
    imperfection: str = "missingness",
    plausibility_method: str | None = "iqr",
    plausibility_threshold: float = 1.5,
    plausibility_scope: str = "global",
    plausibility_missing_as: str = "ignore",
    plausibility_reference_ranges: dict[str, tuple[int | float, int | float]] | None = None,
    intervariable_rows: str = "occasions",
    include_observed_values: bool = True,
    bin_resolution_seconds: float = 60.0,
    adherence_tolerance: float = 0.5,
    min_intervals: int = 2,
    min_obs_spread: int = 2,
    min_obs_slope: int = 2,
    slope_time_unit: str = "hour",
    extended: bool = False,
    mask: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """
    Compute the case-level metrics of all four aspects as one long table.

    Pure: no plots, no files, no output. Every case of ``df`` appears in every aspect, and
    for the per-variable aspects every (case, variable) pair does; metrics that are undefined
    for a case (for example interval metrics of a case with a single observation occasion)
    are null.

    Each case's values depend on that case only (apart from the plausibility bounds, which
    are fitted on the cohort in ``df`` unless ``mask`` is given), so the metrics of a subset
    of cases are the same as the subset of the metrics.

    Rows per aspect: preliminary uses the observed values only. Intravariable uses every row
    of ``df``. Irregularity uses the observation occasions (rows with at least one non-null
    value in ``cols``). Intervariable uses the rows chosen by ``intervariable_rows``.

    Parameters:
        df (pl.DataFrame): Data with the id, clock and value columns.
        id_col (str): Case identifier column.
        clock_col (str): Timestamp column.
        clock_no_col (str): Integer time-ordering column; generated if missing.
        cols (list | None): Value columns to analyze. Defaults to all other columns.
        imperfection (str): ``"missingness"`` (default) or ``"plausibility"``.
        plausibility_method (str | None): Outlier method: ``"iqr"``, ``"mad"`` or ``None``.
        plausibility_threshold (float): IQR multiplier or MAD Z-score cutoff.
        plausibility_scope (str): ``"global"`` or ``"per_id"`` bounds for the statistical method.
        plausibility_missing_as (str): How to treat originally-missing values in the mask.
        plausibility_reference_ranges (dict | None): Hard domain bounds per column.
        intervariable_rows (str): ``"occasions"`` (default) or ``"all"``; see
            Intervariable.
        include_observed_values (bool): Include the preliminary aspect (metrics of the
            observed values rather than of the imperfection).
        bin_resolution_seconds (float): Bin width for entropy/adherence of gaps and intervals.
        adherence_tolerance (float): Fractional tolerance for adherence.
        min_intervals (int): Minimum gaps or intervals for entropy and adherence.
        min_obs_spread (int): Minimum observations for value_iqr.
        min_obs_slope (int): Minimum observations for value_slope.
        slope_time_unit (str): Time unit of value_slope.
        extended (bool): Add the optional metrics ``gap_cv`` and ``gap_qcod`` (intravariable,
            dispersion of the gap lengths).
        mask (pl.DataFrame | None): Precomputed imperfection mask, row-aligned with ``df`` and
            sorted by id and clock, used instead of building one from ``imperfection``.

    Returns:
        pl.DataFrame: Columns ``id_col``, ``aspect`` ("preliminary", "intravariable",
            "intervariable", "irregularity"), ``variable`` (null for intervariable and
            irregularity), ``metric`` and ``value`` (Float64).
    """
    if intervariable_rows not in {"occasions", "all"}:
        raise ValueError(f"rows must be 'occasions' or 'all', got {intervariable_rows!r}")

    df = df.filter(pl.col(clock_col).is_not_null()).sort([id_col, clock_col])
    if clock_no_col not in df.columns:
        df = df.with_columns(pl.cum_count(id_col).over(id_col).alias(clock_no_col))
    cols = cols or [c for c in df.columns if c not in {id_col, clock_col, clock_no_col}]

    if mask is None:
        mask = masking.build_mask(
            df,
            imperfection,
            id_col,
            clock_col,
            clock_no_col,
            cols,
            plausibility_method=plausibility_method,
            plausibility_threshold=plausibility_threshold,
            plausibility_scope=plausibility_scope,
            plausibility_missing_as=plausibility_missing_as,
            plausibility_reference_ranges=plausibility_reference_ranges,
        )

    case_ids = df[id_col].unique().sort()

    # Occasions are defined on the raw values, matched into the mask by row key.
    intervariable_mask = mask
    if intervariable_rows == "occasions":
        key = [id_col, clock_no_col if clock_no_col in mask.columns else clock_col]
        occasions = df.filter(masking.occasion_filter(cols)).select(key)
        intervariable_mask = mask.join(occasions, on=key, how="semi")

    aspects = [
        (
            "intravariable",
            intravariable_case.case_metrics(
                mask=mask,
                cols=cols,
                id_col=id_col,
                clock_col=clock_col,
                clock_no_col=clock_no_col,
                bin_resolution_seconds=bin_resolution_seconds,
                adherence_tolerance=adherence_tolerance,
                min_intervals=min_intervals,
                extended=extended,
            ),
            True,
        ),
        (
            "intervariable",
            intervariable_case.case_metrics(
                mask=intervariable_mask, cols=cols, id_col=id_col, case_ids=case_ids
            ),
            False,
        ),
        (
            "irregularity",
            irregularity_case.case_metrics(
                df=df,
                cols=cols,
                id_col=id_col,
                clock_col=clock_col,
                case_ids=case_ids,
                bin_resolution_seconds=bin_resolution_seconds,
                adherence_tolerance=adherence_tolerance,
                min_intervals=min_intervals,
            ),
            False,
        ),
    ]
    if include_observed_values:
        preliminary = preliminary_case.case_metrics(
            df=df,
            cols=cols,
            id_col=id_col,
            clock_col=clock_col,
            clock_no_col=clock_no_col,
            min_obs_spread=min_obs_spread,
            min_obs_slope=min_obs_slope,
            slope_time_unit=slope_time_unit,
        )
        aspects.insert(0, ("preliminary", preliminary, True))

    return pl.concat(
        [_to_long(frame, aspect, id_col, per_variable) for aspect, frame, per_variable in aspects]
    )


def _to_long(frame: pl.DataFrame, aspect: str, id_col: str, per_variable: bool) -> pl.DataFrame:
    """Unpivot one aspect's wide frame (id [, variable], metrics...) into the long format."""
    index = [id_col, "variable"] if per_variable else [id_col]
    metrics = [c for c in frame.columns if c not in index]
    variable = pl.col("variable") if per_variable else pl.lit(None, dtype=pl.String)
    return frame.unpivot(metrics, index=index, variable_name="metric", value_name="value").select(
        id_col,
        pl.lit(aspect).alias("aspect"),
        variable.cast(pl.String).alias("variable"),
        "metric",
        pl.col("value").cast(pl.Float64),
    )


def write_case_summary(
    frame: pl.DataFrame, aspect: str, id_col: str, per_variable: bool, path
) -> None:
    """Write ``summarize`` of one aspect's wide case-metrics frame to ``path/case_summary.csv``."""
    from imperfekt.analysis.utils.group_comparison import summarize  # avoids an import cycle

    summarize(_to_long(frame, aspect, id_col, per_variable), id_col=id_col).write_csv(
        path / "case_summary.csv"
    )
