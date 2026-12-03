import polars as pl

from imperfekt.analysis.intervariable import row_statistics


def case_metrics(
    mask: pl.DataFrame,
    cols: list[str],
    id_col: str = "id",
    case_ids: pl.Series | list | None = None,
) -> pl.DataFrame:
    """
    Compute the per-case intervariable imperfection metrics.

    Pure: no plots, no files, no output. These describe how imperfection is distributed
    *across* variables within a case, over the rows of ``mask`` (D = number of variables,
    T = rows of the case):

        avg_indicated_pct : mean fraction of variables imperfect per row, averaged over all
                            T, on [0, 100]
        co_concentration  : the same mean, restricted to rows with at least one imperfect
                            variable, on [0, 100]. Null without such rows.
        breadth           : fraction of variables that are imperfect at some point
        max_pair_overlap  : strongest pairwise co-dropout, max over variable pairs of
                            |T_i ∩ T_j| / min(|T_i|, |T_j|). A pair in which one variable is
                            never imperfect counts as 0, so the metric is 0 (not null) for a
                            case without imperfection; null only with fewer than two variables.
        pattern_entropy   : Shannon entropy of the row-level co-dropout bitmask patterns of
                            the imperfect rows, normalized by log2 of the number of distinct
                            patterns. 0 with a single pattern (also with a single imperfect
                            row); null without imperfect rows.

    Parameters:
        mask (pl.DataFrame): Binary mask (1 = imperfect, 0 = observed) with [id_col, *cols].
            Pass the rows the analysis should see, e.g. only the observation occasions.
        cols (list[str]): Variables to analyze.
        id_col (str): Case identifier column.
        case_ids (pl.Series | list | None): Cases that must appear in the result; those
            without rows in ``mask`` get null metrics. Defaults to the cases in ``mask``.

    Returns:
        pl.DataFrame: One row per case with id_col and the five metric columns.
    """
    metrics = row_statistics.compute_case_intervariable_metrics(
        mask_df=mask, cols=cols, id_col=id_col
    ).rename(
        {
            "avg_indicated_vars_pct": "avg_indicated_pct",
            "co_missingness_concentration": "co_concentration",
            "missing_variable_breadth": "breadth",
            "max_pairwise_co_missingness": "max_pair_overlap",
        }
    )
    cases = mask.select(id_col).unique() if case_ids is None else pl.DataFrame({id_col: case_ids})
    return (
        cases.join(metrics, on=id_col, how="left")
        .select(
            id_col,
            "avg_indicated_pct",
            "co_concentration",
            "breadth",
            "max_pair_overlap",
            "pattern_entropy",
        )
        .sort(id_col)
    )
