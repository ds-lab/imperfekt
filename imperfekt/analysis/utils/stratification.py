from collections.abc import Sequence

import numpy as np
import polars as pl
from scipy.stats import spearmanr

from imperfekt.analysis.case_metrics import EXTENDED_METRICS, LEVEL_METRICS
from imperfekt.analysis.utils import pretty_printing

# Schema of the pairwise correlation table
CORR_SCHEMA = {
    "axis_1": pl.Utf8,
    "axis_2": pl.Utf8,
    "corr": pl.Float64,
    "abs_corr": pl.Float64,
    "n_complete_cases": pl.Int64,
}


def is_inverted(axis: str, inverted_axes, match_suffix: bool = False) -> bool:
    """
    Whether an axis is one where a *lower* value means *more* imperfect.

    With match_suffix, an axis also counts as inverted when it ends in ``_<base>`` for a
    base name in the set. That is what lets a cross-variable mode work, where axes carry a
    variable prefix — ``hr_gap_adh_rate`` has to be recognised as ``gap_adh_rate``.

    Parameters:
        axis (str): Axis column name.
        inverted_axes: Base names of the inverted metrics.
        match_suffix (bool): Also match variable-prefixed axis names.

    Returns:
        bool: True if the axis direction is inverted.
    """
    if axis in inverted_axes:
        return True
    if match_suffix:
        return any(axis.endswith(f"_{base}") for base in inverted_axes)
    return False


def assign_strata(
    df: pl.DataFrame,
    axis_x: str,
    axis_y: str,
    x_median: float,
    y_median: float,
    stratum_col: str = "stratum",
    inverted_axes: frozenset[str] | set[str] = frozenset(),
    complete_col: str | Sequence[str] | None = None,
    complete_value: float = 0.0,
    complete_label: str = "Q_complete",
    labels: tuple[str, str, str, str] = ("Q_alpha", "Q_beta", "Q_gamma", "Q_delta"),
    match_axis_suffix: bool = False,
) -> pl.DataFrame:
    """
    Assign each row to a quadrant by median-bisecting two axes.

    Quadrants, where "high" means more imperfect on that axis:

        Q_alpha  low x,  low y
        Q_beta   high x, low y
        Q_gamma  low x,  high y
        Q_delta  high x, high y

    Rows with a null on either axis get a null stratum — they cannot be placed.

    Thresholds are passed in rather than computed here, which is what makes the
    function usable for leakage-free cross-validation: fit medians on a training
    fold and apply them to a held-out fold, or fit once on a pooled cohort and apply
    to each subgroup so the labels stay comparable across groups.

    Parameters:
        df (pl.DataFrame): Frame containing the axis columns.
        axis_x (str): Column name for the x-axis metric.
        axis_y (str): Column name for the y-axis metric.
        x_median (float): Threshold bisecting the x-axis.
        y_median (float): Threshold bisecting the y-axis.
        stratum_col (str): Name of the output column.
        inverted_axes (frozenset[str]): Axes where a *lower* value means *more*
            imperfect (e.g. an adherence rate). For these, "high" is ``<= median``.
        complete_col (str | Sequence[str] | None): Column identifying rows with no
            imperfection at all, which are labelled ``complete_label`` instead of being
            placed in a quadrant. Pass several columns for a wide layout, where a row
            counts as complete only when *every* one of them is at ``complete_value``.
            Pass None when the concept does not apply — an observation rhythm, for
            instance, always exists.
        complete_value (float): Value marking such rows.
        complete_label (str): Label given to them.
        labels (tuple[str, str, str, str]): Quadrant labels, in the order
            (low/low, high/low, low/high, high/high).
        match_axis_suffix (bool): Treat ``<var>_<base>`` as inverted when ``<base>`` is in
            inverted_axes. Needed when axes carry a variable prefix.

    Returns:
        pl.DataFrame: df with the stratum column added.
    """
    x_inv = is_inverted(axis_x, inverted_axes, match_axis_suffix)
    y_inv = is_inverted(axis_y, inverted_axes, match_axis_suffix)
    x_high = pl.col(axis_x) <= x_median if x_inv else pl.col(axis_x) > x_median
    y_high = pl.col(axis_y) <= y_median if y_inv else pl.col(axis_y) > y_median

    q_alpha, q_beta, q_gamma, q_delta = labels
    unplaceable = pl.col(axis_x).is_null() | pl.col(axis_y).is_null()

    # The complete check comes first: such rows have no imperfection to stratify, and
    # their axis values are typically null, which would otherwise leave them unlabelled.
    if complete_col is not None:
        complete_cols = [complete_col] if isinstance(complete_col, str) else list(complete_col)
        is_complete = pl.fold(
            acc=pl.lit(True),
            function=lambda acc, s: acc & (s == complete_value),
            exprs=[pl.col(c) for c in complete_cols],
        )
        expr = (
            pl.when(is_complete).then(pl.lit(complete_label)).when(unplaceable).then(pl.lit(None))
        )
    else:
        expr = pl.when(unplaceable).then(pl.lit(None))

    return df.with_columns(
        expr.when(~x_high & ~y_high)
        .then(pl.lit(q_alpha))
        .when(x_high & ~y_high)
        .then(pl.lit(q_beta))
        .when(~x_high & y_high)
        .then(pl.lit(q_gamma))
        .when(x_high & y_high)
        .then(pl.lit(q_delta))
        .otherwise(pl.lit(None))
        .alias(stratum_col)
    )


def pair_corr(df: pl.DataFrame, col_x: str, col_y: str) -> tuple[float, int]:
    """
    Spearman rank correlation between two columns over their complete pairs.

    Returns ``(nan, n_complete)`` when fewer than 3 complete pairs remain or when
    either column is constant — in both cases the correlation is undefined and the
    axis pair must not be selected.

    Parameters:
        df (pl.DataFrame): Frame containing both columns.
        col_x (str): First column name.
        col_y (str): Second column name.

    Returns:
        tuple[float, int]: (Spearman rho, number of complete pairs).
    """
    pair_df = df.select([col_x, col_y]).drop_nulls([col_x, col_y])
    n_complete = pair_df.height
    if n_complete < 3:
        return float("nan"), n_complete

    x = pair_df[col_x].to_numpy()
    y = pair_df[col_y].to_numpy()
    if np.nanstd(x) == 0 or np.nanstd(y) == 0:
        return float("nan"), n_complete
    return float(spearmanr(x, y).statistic), n_complete


def is_discriminating(df: pl.DataFrame, col: str, max_at_median: float = 0.5) -> bool:
    """
    Whether a candidate axis can meaningfully bisect the population.

    An axis where more than ``max_at_median`` of the values sit exactly on the
    median cannot split the cases into two halves — median-bisecting it produces a
    degenerate, near-single-quadrant assignment. Such axes are rejected before
    axis selection.

    Parameters:
        df (pl.DataFrame): Frame containing the column.
        col (str): Candidate axis column name.
        max_at_median (float): Maximum tolerated fraction of values equal to the median.

    Returns:
        bool: True if the axis discriminates, False if it is near-constant.
    """
    s = df[col].cast(pl.Float64).drop_nulls()
    if len(s) < 3:
        return False
    median = s.median()
    frac_at_median = (s == median).sum() / len(s)
    return float(frac_at_median) <= max_at_median


def pairwise_axis_correlations(
    df: pl.DataFrame,
    candidate_axes: list[str],
    discriminating_only: bool = False,
    max_at_median: float = 0.5,
) -> pl.DataFrame:
    """
    Correlation table for every pair of candidate axes, sorted most-orthogonal first.

    Parameters:
        df (pl.DataFrame): Frame containing the candidate axis columns.
        candidate_axes (list[str]): Axis column names to consider.
        discriminating_only (bool): If True, drop near-constant axes via is_discriminating().
        max_at_median (float): Threshold passed through to is_discriminating().

    Returns:
        pl.DataFrame: Columns axis_1, axis_2, corr, abs_corr, n_complete_cases,
                      sorted by abs_corr ascending (ties broken by more complete cases).
    """
    present_axes = [a for a in candidate_axes if a in df.columns]
    if discriminating_only:
        present_axes = [a for a in present_axes if is_discriminating(df, a, max_at_median)]

    corr_rows = []
    for i, ax_x in enumerate(present_axes):
        for ax_y in present_axes[i + 1 :]:
            corr, n_complete = pair_corr(df, ax_x, ax_y)
            corr_rows.append(
                {
                    "axis_1": ax_x,
                    "axis_2": ax_y,
                    "corr": corr,
                    "abs_corr": float(abs(corr)) if not np.isnan(corr) else float("nan"),
                    "n_complete_cases": n_complete,
                }
            )

    if not corr_rows:
        return pl.DataFrame(schema=CORR_SCHEMA)

    return pl.DataFrame(corr_rows).sort(
        ["abs_corr", "n_complete_cases"], descending=[False, True], nulls_last=True
    )


def select_axis_pair(
    corr_table: pl.DataFrame,
    fallback_x: str,
    fallback_y: str,
    context: str = "",
) -> tuple[str, str, float]:
    """
    Pick the least-correlated (most orthogonal) axis pair from a correlation table.

    Falls back to the supplied default pair — with a warning — when no pair has a
    defined correlation, which happens with too few complete cases or when every
    candidate axis is constant.

    Parameters:
        corr_table (pl.DataFrame): Output of pairwise_axis_correlations().
        fallback_x (str): Default x-axis if no valid pair exists.
        fallback_y (str): Default y-axis if no valid pair exists.
        context (str): Label (e.g. a variable name) prefixed onto the warning.

    Returns:
        tuple[str, str, float]: (axis_x, axis_y, Spearman rho of the selected pair).
    """
    if corr_table.height > 0:
        valid_pairs = corr_table.filter(pl.col("corr").is_not_null() & pl.col("corr").is_not_nan())
        if valid_pairs.height > 0:
            selected = valid_pairs.row(0, named=True)
            return selected["axis_1"], selected["axis_2"], float(selected["corr"])

    prefix = f"[{context}] " if context else ""
    pretty_printing.rich_warning(
        f"{prefix}Could not compute pairwise Spearman correlations for axis selection "
        "(too few complete cases or zero-variance metrics). "
        f"Falling back to default axes: {fallback_x} × {fallback_y}."
    )
    return fallback_x, fallback_y, float("nan")


# Per-aspect stratification settings.
#   inverted:     metrics where a lower value means more imperfect
#   fallback:     axis pair used when no pair has a defined correlation
#   fit_positive: metric that must be > 0 for a case to enter the fit; it is also the metric
#                 whose value 0 marks Q_complete (None: every case is fitted, no Q_complete)
#   discriminating: drop near-constant candidate axes before axis selection
_ASPECT_CONFIG = {
    "intravariable": {
        "inverted": frozenset({"gap_adh_rate"}),
        "fallback": ("indicated_pct", "gap_entropy"),
        "fit_positive": "indicated_pct",
        "discriminating": True,
    },
    "intervariable": {
        "inverted": frozenset(),
        "fallback": ("avg_indicated_pct", "breadth"),
        "fit_positive": "avg_indicated_pct",
        "discriminating": False,
    },
    "irregularity": {
        "inverted": frozenset({"interval_adh_rate"}),
        "fallback": ("interval_cv", "interval_adh_rate"),
        "fit_positive": None,
        "discriminating": False,
    },
}
_STRATIFY_ASPECTS = [*_ASPECT_CONFIG, "cross_variable"]


def stratify(
    case_long: pl.DataFrame,
    aspect: str,
    *,
    variable: str | None = None,
    thresholds: dict | None = None,
    id_col: str = "id",
) -> tuple[pl.DataFrame, dict]:
    """
    Stratify cases into imperfection quadrants from the long case-metrics table.

    Orthogonal Axis Stratification: of the candidate metric pairs, the least correlated
    (lowest absolute Spearman rho) is median-bisected into Q_alpha / Q_beta / Q_gamma /
    Q_delta ("high" means more imperfect on that axis). Intravariable and intervariable
    cases without any imperfection are labelled Q_complete.

    Without ``thresholds`` the axes and medians are fitted on ``case_long``. With
    ``thresholds`` (as returned by an earlier call) nothing is fitted: they are applied
    as they are and returned unchanged, so a fit on a training cohort can label a held-out
    cohort or a subgroup.

    Fit rules per aspect:
        intravariable: one variable at a time (``variable`` is required); fitted on the
            cases with indicated_pct > 0, near-constant axes excluded.
        intervariable: fitted on the cases with avg_indicated_pct > 0.
        irregularity: fitted on all cases; there is no Q_complete.
        cross_variable: one label per case; the axes are the same intravariable metric on
            two different variables, named ``{variable}_{metric}``. Needs at least two
            variables, otherwise a warning is issued and all strata are null.

    When fewer than two cases have both axes defined nothing can be fitted: the medians are
    None and all strata are null.

    Parameters:
        case_long (pl.DataFrame): Output of ``imperfekt.case_metrics``.
        aspect (str): "intravariable", "intervariable", "irregularity" or "cross_variable".
        variable (str | None): The variable to stratify; only for "intravariable".
        thresholds (dict | None): ``{"axis_x", "axis_y", "x", "y"}`` to apply instead of
            fitting.
        id_col (str): Case identifier column.

    Returns:
        tuple[pl.DataFrame, dict]: Labels with ``id_col`` (plus ``variable`` for
            intravariable) and ``stratum`` (String), and the thresholds dict.
    """
    if aspect not in _STRATIFY_ASPECTS:
        raise ValueError(f"aspect must be one of {_STRATIFY_ASPECTS}, got {aspect!r}")
    if aspect == "intravariable" and variable is None:
        raise ValueError("aspect 'intravariable' needs a variable; call once per variable")
    if aspect != "intravariable" and variable is not None:
        raise ValueError(f"variable is only valid for aspect 'intravariable', not {aspect!r}")

    source = "intravariable" if aspect == "cross_variable" else aspect
    table = case_long.filter(pl.col("aspect") == source)
    if aspect == "intravariable":
        table = table.filter(pl.col("variable") == variable)
    table = table.filter(~pl.col("metric").is_in(LEVEL_METRICS | EXTENDED_METRICS))
    if table.height == 0:
        raise ValueError(
            f"no rows for aspect {aspect!r}" + (f", variable {variable!r}" if variable else "")
        )

    metrics = table["metric"].unique(maintain_order=True).to_list()
    if aspect == "cross_variable":
        variables = table["variable"].unique(maintain_order=True).to_list()
        wide = table.with_columns(
            (pl.col("variable") + "_" + pl.col("metric")).alias("axis")
        ).pivot(on="axis", index=id_col, values="value")
        stratum_kwargs = {
            "inverted_axes": _ASPECT_CONFIG["intravariable"]["inverted"],
            "complete_col": [f"{v}_indicated_pct" for v in variables],
            "match_axis_suffix": True,
        }
        if thresholds is None:
            thresholds = _fit_cross_variable(wide, metrics, variables)
    else:
        cfg = _ASPECT_CONFIG[aspect]
        wide = table.pivot(on="metric", index=id_col, values="value")
        stratum_kwargs = {
            "inverted_axes": cfg["inverted"],
            "complete_col": cfg["fit_positive"],
        }
        if thresholds is None:
            thresholds = _fit_single(wide, metrics, cfg, context=variable or "")

    if thresholds["x"] is None or thresholds["y"] is None:
        labelled = wide.with_columns(pl.lit(None, dtype=pl.String).alias("stratum"))
    else:
        labelled = assign_strata(
            wide,
            thresholds["axis_x"],
            thresholds["axis_y"],
            thresholds["x"],
            thresholds["y"],
            **stratum_kwargs,
        )

    labels = labelled.select(id_col, "stratum")
    if aspect == "intravariable":
        labels = labels.select(id_col, pl.lit(variable).alias("variable"), "stratum")
    return labels, thresholds


def _fit_thresholds(
    fit_df: pl.DataFrame, corr_table: pl.DataFrame, fallback: tuple[str, str], context: str
) -> dict:
    """Select the most orthogonal axis pair and fit its medians on ``fit_df``."""
    axis_x, axis_y, _ = select_axis_pair(corr_table, fallback[0], fallback[1], context)
    complete = fit_df.filter(pl.col(axis_x).is_not_null() & pl.col(axis_y).is_not_null())
    if complete.height < 2:
        return {"axis_x": axis_x, "axis_y": axis_y, "x": None, "y": None}
    return {
        "axis_x": axis_x,
        "axis_y": axis_y,
        "x": float(complete.select(pl.col(axis_x).cast(pl.Float64).median()).item()),
        "y": float(complete.select(pl.col(axis_y).cast(pl.Float64).median()).item()),
    }


def _fit_single(wide: pl.DataFrame, metrics: list[str], cfg: dict, context: str) -> dict:
    """Fit for one aspect (and variable): two different metrics as the axes."""
    fit_df = wide
    if cfg["fit_positive"] is not None:
        fit_df = wide.filter(pl.col(cfg["fit_positive"]) > 0)
    corr_table = pairwise_axis_correlations(
        fit_df, metrics, discriminating_only=cfg["discriminating"]
    )
    return _fit_thresholds(fit_df, corr_table, cfg["fallback"], context)


def _fit_cross_variable(wide: pl.DataFrame, metrics: list[str], variables: list[str]) -> dict:
    """Fit for the cross-variable stratification: the same metric on two variables."""
    if len(variables) < 2:
        pretty_printing.rich_warning(
            "Cross-variable stratification needs at least 2 variables; "
            f"got {len(variables)}. Skipping it."
        )
        return {"axis_x": None, "axis_y": None, "x": None, "y": None}

    candidates = [f"{v}_{m}" for m in metrics for v in variables]
    present = [a for a in candidates if a in wide.columns and is_discriminating(wide, a)]
    excluded = [a for a in candidates if a in wide.columns and a not in present]
    if excluded:
        pretty_printing.rich_warning(
            "Excluded non-discriminating cross-variable axes (near-constant or too "
            "few cases): " + ", ".join(excluded)
        )

    corr_rows = []
    for metric in metrics:
        metric_axes = [f"{v}_{metric}" for v in variables if f"{v}_{metric}" in present]
        for i, ax_x in enumerate(metric_axes):
            for ax_y in metric_axes[i + 1 :]:
                corr, n_complete = pair_corr(wide, ax_x, ax_y)
                corr_rows.append(
                    {
                        "metric": metric,
                        "axis_1": ax_x,
                        "axis_2": ax_y,
                        "corr": corr,
                        "abs_corr": float(abs(corr)) if not np.isnan(corr) else float("nan"),
                        "n_complete_cases": n_complete,
                    }
                )
    corr_table = (
        pl.DataFrame(corr_rows).sort(
            ["abs_corr", "n_complete_cases"], descending=[False, True], nulls_last=True
        )
        if corr_rows
        else pl.DataFrame(schema={"metric": pl.Utf8, **CORR_SCHEMA})
    )
    fallback = (f"{variables[0]}_indicated_pct", f"{variables[1]}_indicated_pct")
    return _fit_thresholds(wide, corr_table, fallback, "cross-variable")
