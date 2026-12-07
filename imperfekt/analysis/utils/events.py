from datetime import timedelta

import numpy as np
import polars as pl

from imperfekt.analysis.utils.statistics_utils import clustered_rank_test


def filter_events_df(
    events_df: pl.DataFrame,
    event_name_col: str | None = None,
    included_event_names: list | None = None,
) -> pl.DataFrame:
    """
    Filter events DataFrame based on included event names.

    Parameters:
        events_df (pl.DataFrame): The DataFrame containing event data.
        event_name_col (str): The column name in events_df that contains event names.
        included_event_names (list): A list of event names to include in the filtered DataFrame.
    Returns:
        pl.DataFrame: The filtered DataFrame containing only the specified event names.
    """
    if included_event_names is not None and event_name_col is not None:
        events_df = events_df.filter(pl.col(event_name_col).is_in(included_event_names))

    return events_df


def create_event_mask(
    df: pl.DataFrame,
    events_df: pl.DataFrame,
    id_col: str = "id",
    clock_col: str = "clock",
    window_size: timedelta | int | float = 0,
    window_location: str = "both",
    remove_ids_without_events: bool = True,
) -> tuple:
    """
    Creates a mask DataFrame based on events and a specified window size.

    Parameters:
        df (pl.DataFrame): The main DataFrame containing time series data.
        events_df (pl.DataFrame): DataFrame containing event timestamps.
        id_col (str): Column name for unique identifiers in both DataFrames. Default: "id"
        clock_col (str): Column name for timestamps in both DataFrames. Default: "clock"
        window_size (timedelta | int | float): Size of the window around each event timestamp.
            A ``timedelta`` is used as is; an ``int`` or ``float`` means seconds when the clock
            column is a Datetime. If the clock column is numeric, the number is interpreted in
            units of the clock. Default: 0 -> Finds closest time match. Negative values raise
            a ValueError.
        window_location (str): Location of the window relative to the event ('both', 'before', 'after'). Only considered if window_size > 0. Default: "both"
        remove_ids_without_events (bool): If True, removes IDs without events from the mask. Default: True

    Returns:
        pl.DataFrame: A mask DataFrame with the same shape as df, where True indicates
                      rows within the specified window around any event timestamp.
    """
    clock_is_datetime = df.schema[clock_col].is_temporal()
    window = window_size
    if isinstance(window, timedelta):
        if not clock_is_datetime:
            raise ValueError("A timedelta window requires a Datetime clock column.")
        zero = timedelta(0)
    else:
        if clock_is_datetime:
            window = timedelta(seconds=window)
            zero = timedelta(0)
        else:
            zero = 0
    if window < zero:
        raise ValueError("window_size must not be negative.")
    has_window = window > zero

    df = df.sort(by=[id_col, clock_col]).with_row_index("unique_id")
    events_df = events_df.sort(by=[id_col, clock_col]).with_row_index("event_id")

    # Find closest timestamp in df to each events_df
    merged_df = df.join(events_df, on=id_col, how="left", suffix="_event").with_columns(
        (pl.col(clock_col) - pl.col(f"{clock_col}_event")).abs().alias("time_diff")
    )

    if has_window:
        if window_location == "both":
            event_matches = merged_df.filter(pl.col("time_diff") <= window)
        elif window_location == "before":
            event_matches = merged_df.filter(
                (pl.col("time_diff") <= window) & (pl.col(clock_col) < pl.col(f"{clock_col}_event"))
            )
        elif window_location == "after":
            event_matches = merged_df.filter(
                (pl.col("time_diff") <= window) & (pl.col(clock_col) > pl.col(f"{clock_col}_event"))
            )
    else:
        # minimize time_diff per event, the timestamps don't match exactly
        min_time_diff_df = merged_df.group_by([id_col, "event_id"]).agg(
            pl.col("time_diff").min().alias("min_time_diff")
        )
        event_matches = merged_df.join(
            min_time_diff_df, on=["event_id", id_col], how="left"
        ).filter(pl.col("time_diff") == pl.col("min_time_diff"))

    mask = df.with_columns(
        pl.col("unique_id").is_in(event_matches["unique_id"].implode()).alias("event_mask")
    )

    if remove_ids_without_events:
        # Remove IDs without events (all timestamps are annotated with event_mask 'false')
        temp = mask.select(id_col, "event_mask").group_by(id_col).n_unique()
        temp = temp.filter(pl.col("event_mask") == 2)
        mask = mask.with_columns(pl.col(id_col).is_in(temp[id_col].implode()).alias("id_in_events"))
        mask = mask.filter(pl.col("id_in_events")).drop("id_in_events")

    return event_matches, mask


def calculate_event_percentage(event_mask: pl.DataFrame) -> float:
    """
    Calculates the percentage of events occurring within a specified window.

    Parameters:
        event_mask (pl.DataFrame): The mask DataFrame indicating event occurrences.

    Returns:
        float: The percentage of events in the mask.
    """
    # Calculate the event percentage
    event_count = event_mask.filter(pl.col("event_mask")).height
    total_count = event_mask.height
    event_percentage = (event_count / total_count) * 100

    return event_percentage


def compare_event_imperfection(
    mask: pl.DataFrame,
    event_mask: pl.DataFrame,
    cols: list[str],
    id_col: str = "id",
    clock_col: str = "clock",
    alpha: float = 0.05,
) -> pl.DataFrame:
    """
    Compare the imperfection share of event and non-event rows, one row per column.

    ``mask`` holds 0/1 values per column (nulls ignored), ``event_mask`` a boolean
    ``event_mask``; both are joined on (id, clock). Shares are case-weighted (each case
    counts equally, in percent); the CI and ``p_val_cluster`` come from
    ``clustered_rank_test`` with the cases as clusters.
    """
    joined = mask.join(
        event_mask.select([id_col, clock_col, "event_mask"]), on=[id_col, clock_col], how="inner"
    ).with_columns(pl.col("event_mask").fill_null(False))

    rows = []
    for col in cols:
        sub = joined.filter(pl.col(col).is_not_null())
        x = sub[col].to_numpy().astype(float)
        ev = sub["event_mask"].to_numpy()
        ids = sub[id_col].to_numpy()
        _, inv, counts = np.unique(ids, return_inverse=True, return_counts=True)
        w = 1 / counts[inv]

        def share(sel):
            return 100 * np.sum(w[sel] * x[sel]) / np.sum(w[sel]) if sel.any() else np.nan

        res = clustered_rank_test(x[ev], x[~ev], ids[ev], ids[~ev])
        event_pct, non_event_pct = share(ev), share(~ev)
        rows.append(
            {
                "variable": col,
                "n_event_rows": int(ev.sum()),
                "n_non_event_rows": int((~ev).sum()),
                "event_pct": event_pct,
                "non_event_pct": non_event_pct,
                "difference_pct": event_pct - non_event_pct,
                "ci_lower_pct": 100 * res["ci_lower"],
                "ci_upper_pct": 100 * res["ci_upper"],
                "p_val_cluster": res["p_val"],
                "significance_cluster": bool(res["p_val"] < alpha),
                "n_clusters": res["n_clusters"],
            }
        )
    return pl.DataFrame(
        rows,
        schema={
            "variable": pl.String,
            "n_event_rows": pl.Int64,
            "n_non_event_rows": pl.Int64,
            "event_pct": pl.Float64,
            "non_event_pct": pl.Float64,
            "difference_pct": pl.Float64,
            "ci_lower_pct": pl.Float64,
            "ci_upper_pct": pl.Float64,
            "p_val_cluster": pl.Float64,
            "significance_cluster": pl.Boolean,
            "n_clusters": pl.Int64,
        },
    )
