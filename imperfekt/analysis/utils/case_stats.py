"""Per-case statistics of durations, shared by the gap (intravariable) and interval (irregularity) metrics."""

import polars as pl


def dispersion(
    durations: pl.DataFrame, by: list[str], col: str = "seconds", min_n_qcod: int = 1
) -> pl.DataFrame:
    """
    Coefficient of variation, quartile coefficient of dispersion and IQR per group.

    Quartiles use linear interpolation.

    Parameters:
        durations (pl.DataFrame): One row per duration, with the grouping columns and ``col``.
        by (list[str]): Grouping columns, e.g. the case id or case id and variable.
        col (str): Column holding the durations.
        min_n_qcod (int): Minimum number of durations for ``qcod``.

    Returns:
        pl.DataFrame: One row per group with ``by`` and
            cv   : std / mean; null below two durations or for a non-positive mean
            qcod : (Q3 - Q1) / (Q3 + Q1); null below ``min_n_qcod`` durations or for Q3 + Q1 <= 0
            iqr  : Q3 - Q1
    """
    return (
        durations.group_by(by)
        .agg(
            pl.len().alias("_n"),
            pl.col(col).mean().alias("_mean"),
            pl.col(col).std().alias("_std"),
            pl.col(col).quantile(0.25, interpolation="linear").alias("_q25"),
            pl.col(col).quantile(0.75, interpolation="linear").alias("_q75"),
        )
        .with_columns(
            pl.when((pl.col("_n") >= 2) & (pl.col("_mean") > 0))
            .then(pl.col("_std") / pl.col("_mean"))
            .alias("cv"),
            pl.when((pl.col("_n") >= min_n_qcod) & ((pl.col("_q75") + pl.col("_q25")) > 0))
            .then((pl.col("_q75") - pl.col("_q25")) / (pl.col("_q75") + pl.col("_q25")))
            .alias("qcod"),
            (pl.col("_q75") - pl.col("_q25")).alias("iqr"),
        )
        .select([*by, "cv", "qcod", "iqr"])
    )


def entropy_adherence(
    durations: pl.DataFrame,
    by: list[str],
    bin_resolution_seconds: float = 60.0,
    adherence_tolerance: float = 0.5,
    min_n: int = 2,
    col: str = "seconds",
) -> pl.DataFrame:
    """
    Shannon entropy and adherence rate of the duration distribution per group.

    Durations are binned to ``bin_resolution_seconds``. Entropy is normalized by log2 of the
    number of distinct bins (0 for a single bin). Adherence is the fraction of durations
    within ``adherence_tolerance`` of the group's own dominant bin (the most frequent one,
    the longest on ties).

    Parameters:
        durations (pl.DataFrame): One row per duration, with the grouping columns and ``col``.
        by (list[str]): Grouping columns, e.g. the case id or case id and variable.
        bin_resolution_seconds (float): Bin width in seconds.
        adherence_tolerance (float): Fractional tolerance around the dominant duration.
        min_n (int): Minimum number of durations; groups with fewer get null in every metric.
        col (str): Column holding the durations, in seconds.

    Returns:
        pl.DataFrame: One row per group with ``by`` and entropy_bits, normalized_entropy,
            adherence_rate, n_adhering_intervals, dominant_seconds (Float64): the dominant
            bin in seconds. Null exactly where adherence_rate is null.
    """
    binned = durations.with_columns(
        (pl.col(col) / bin_resolution_seconds).round(0).cast(pl.Int64).alias("_bin")
    )
    per_bin = (
        binned.group_by([*by, "_bin"])
        .agg(pl.len().alias("_count"))
        .with_columns(pl.col("_count").sum().over(by).alias("_n"))
        .with_columns((pl.col("_count").cast(pl.Float64) / pl.col("_n")).alias("_p"))
        .with_columns((-pl.col("_p") * pl.col("_p").log(base=2.0)).alias("_contrib"))
    )
    per_group = (
        per_bin.group_by(by)
        .agg(
            # .sort() before .sum() is not cosmetic: polars aggregates groups in parallel
            # with no guaranteed element order, and float addition is not associative, so an
            # unsorted sum makes the entropy differ in its last digits between runs.
            pl.col("_contrib").sort().sum().alias("entropy_bits"),
            pl.col("_bin").count().cast(pl.Int64).alias("_n_bins"),
            pl.col("_bin").sort_by(["_count", "_bin"], descending=True).first().alias("_dominant"),
            pl.col("_n").first().alias("_n"),
        )
        .with_columns(
            pl.when(pl.col("_n_bins") > 1)
            .then(pl.col("entropy_bits") / pl.col("_n_bins").cast(pl.Float64).log(base=2.0))
            .otherwise(0.0)
            .alias("normalized_entropy"),
            (pl.col("_dominant") * bin_resolution_seconds).alias("_dominant_seconds"),
        )
    )
    adhering = (
        binned.join(per_group.select([*by, "_dominant_seconds"]), on=by, how="left")
        .filter(
            pl.col(col).is_between(
                pl.col("_dominant_seconds") * (1.0 - adherence_tolerance),
                pl.col("_dominant_seconds") * (1.0 + adherence_tolerance),
            )
        )
        .group_by(by)
        .agg(pl.len().cast(pl.Float64).alias("n_adhering_intervals"))
    )
    too_few = pl.col("_n") < min_n
    return (
        per_group.join(adhering, on=by, how="left")
        .with_columns(pl.col("n_adhering_intervals").fill_null(0.0))
        .with_columns(
            (pl.col("n_adhering_intervals") / pl.col("_n")).alias("adherence_rate"),
        )
        .with_columns(
            *[
                pl.when(too_few).then(None).otherwise(pl.col(c)).alias(c)
                for c in (
                    "entropy_bits",
                    "normalized_entropy",
                    "adherence_rate",
                    "n_adhering_intervals",
                )
            ],
            pl.when(too_few)
            .then(None)
            .otherwise(pl.col("_dominant_seconds"))
            .alias("dominant_seconds"),
        )
        .select(
            [
                *by,
                "entropy_bits",
                "normalized_entropy",
                "adherence_rate",
                "n_adhering_intervals",
                "dominant_seconds",
            ]
        )
    )
