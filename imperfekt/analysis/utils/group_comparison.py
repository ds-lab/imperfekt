import numpy as np
import polars as pl
import scipy.stats as stats

from imperfekt.analysis.case_metrics import LEVEL_METRICS
from imperfekt.analysis.utils import pretty_printing
from imperfekt.analysis.utils.kruskal_wallis import kruskal_wallis_effect_size_ci
from imperfekt.analysis.utils.statistics_utils import (
    benjamini_hochberg,
    cliffs_delta_ci,
    hodges_lehmann,
    hodges_lehmann_ci,
)

# Minimum defined values a metric needs in every group to be testable
MIN_DEFINED_PER_GROUP = 3

# (aspect, facet column, FDR family) in the order the aspects are compared.
#
# Families are corrected separately: the observed-value metrics answer a different
# question (does the case-mix differ?) from the imperfection metrics (does the data
# quality differ?). Folding them into one family would inflate the q-values of the
# primary imperfection findings purely as a side effect of also describing the cohort.
# The measurement metrics (MEASUREMENT_METRICS) form a third family across aspects.
_ASPECTS = (
    ("preliminary", "variable", "observed_values"),
    ("intravariable", "variable", "imperfection"),
    ("intervariable", None, "imperfection"),
    ("irregularity", None, "imperfection"),
)

# Measurement behaviour (how many measurements, how often): a third FDR family, so the
# q-values of the other two families do not depend on these metrics or on include_levels.
MEASUREMENT_METRICS = frozenset({"value_n"}) | LEVEL_METRICS

# Schema of the pairwise post-hoc frame, used to build a correctly-typed empty result
POSTHOC_SCHEMA = {
    "aspect": pl.Utf8,
    "variable": pl.Utf8,
    "metric": pl.Utf8,
    "group_1": pl.Utf8,
    "group_2": pl.Utf8,
    "p_value": pl.Float64,
    "cliffs_delta": pl.Float64,
    "ci_lower": pl.Float64,
    "ci_upper": pl.Float64,
    "direction": pl.Utf8,
}


def _facet_values(frames: dict[str, pl.DataFrame], facet_col: str | None) -> list:
    """Sorted union of facet values across all group frames; [None] when unfaceted."""
    if facet_col is None:
        return [None]
    values = set()
    for df in frames.values():
        if facet_col in df.columns:
            values.update(df[facet_col].drop_nulls().unique().to_list())
    return sorted(values)


def _slice(df: pl.DataFrame, facet_col: str | None, facet_value) -> pl.DataFrame:
    """Restrict a group frame to one facet value (a no-op when unfaceted)."""
    if facet_col is None or facet_value is None:
        return df
    return df.filter(pl.col(facet_col) == facet_value)


def _defined_values(df: pl.DataFrame, metric: str) -> np.ndarray:
    """Non-null, non-nan values of a metric as a float array."""
    if metric not in df.columns or df.height == 0:
        return np.array([], dtype=float)
    v = df[metric].cast(pl.Float64).drop_nulls().to_numpy()
    return v[~np.isnan(v)]


def _tukey_whiskers(values: np.ndarray, q25: float, q75: float) -> tuple[float, float]:
    """
    Tukey whisker ends: the most extreme values still within 1.5 IQR of the quartiles.

    Returned instead of the raw min/max so a box plot drawn from the descriptives alone
    matches what a box plot drawn from the raw values would show.
    """
    iqr = q75 - q25
    lo_fence, hi_fence = q25 - 1.5 * iqr, q75 + 1.5 * iqr
    inliers = values[(values >= lo_fence) & (values <= hi_fence)]
    if inliers.size == 0:
        return float(q25), float(q75)
    return float(np.min(inliers)), float(np.max(inliers))


def describe_groups(
    frames: dict[str, pl.DataFrame],
    metric_cols: list[str],
    facet_col: str | None = None,
    aspect: str = "",
) -> pl.DataFrame:
    """
    Descriptives: one row per (aspect, facet_value, metric, group).

    Reports median [q25, q75], mean (std), n_defined / pct_defined, and the total n in each
    group, plus the observed range and the Tukey whisker ends. The five-number summary is
    what lets plot_descriptives_boxplot draw a faithful box plot from this frame alone,
    without keeping the per-case values around.

    Parameters:
        frames (dict[str, pl.DataFrame]): Per-case metric frame keyed by group label.
        metric_cols (list[str]): Metric columns to describe.
        facet_col (str | None): Column to facet by (e.g. "variable"), or None.
        aspect (str): Aspect label recorded in the output. (e.g. "intravariable", "intervariable", "irregularity")

    Returns:
        pl.DataFrame: aspect, variable, metric, group, n, n_defined, pct_defined,
                      mean, std, median, q25, q75, min, max, whisker_low, whisker_high.
    """
    rows = []
    for facet_value in _facet_values(frames, facet_col):
        for metric in metric_cols:
            for group, df in frames.items():
                sub = _slice(df, facet_col, facet_value)
                values = _defined_values(sub, metric)
                n_total = sub.height
                n_defined = len(values)
                q25 = float(np.percentile(values, 25)) if n_defined else float("nan")
                q75 = float(np.percentile(values, 75)) if n_defined else float("nan")
                whisker_low, whisker_high = (
                    _tukey_whiskers(values, q25, q75) if n_defined else (float("nan"), float("nan"))
                )
                rows.append(
                    {
                        "aspect": aspect,
                        "variable": facet_value,
                        "metric": metric,
                        "group": str(group),
                        "n": n_total,
                        "n_defined": n_defined,
                        "pct_defined": (n_defined / n_total * 100) if n_total else float("nan"),
                        "mean": float(np.mean(values)) if n_defined else float("nan"),
                        "std": float(np.std(values, ddof=1)) if n_defined > 1 else float("nan"),
                        "median": float(np.median(values)) if n_defined else float("nan"),
                        "q25": q25,
                        "q75": q75,
                        "min": float(np.min(values)) if n_defined else float("nan"),
                        "max": float(np.max(values)) if n_defined else float("nan"),
                        "whisker_low": whisker_low,
                        "whisker_high": whisker_high,
                    }
                )

    if not rows:
        return pl.DataFrame(
            schema={
                "aspect": pl.Utf8,
                "variable": pl.Utf8,
                "metric": pl.Utf8,
                "group": pl.Utf8,
                "n": pl.Int64,
                "n_defined": pl.Int64,
                "pct_defined": pl.Float64,
                "mean": pl.Float64,
                "std": pl.Float64,
                "median": pl.Float64,
                "q25": pl.Float64,
                "q75": pl.Float64,
                "min": pl.Float64,
                "max": pl.Float64,
                "whisker_low": pl.Float64,
                "whisker_high": pl.Float64,
            }
        )
    return pl.DataFrame(rows)


def _definedness_p_value(
    frames: dict[str, pl.DataFrame], metric: str, facet_col: str | None, facet_value
) -> float:
    """
    Chi-square p-value for "is this metric computable equally often in every group?".

    A metric that is defined in 90% of one group and 60% of another yields an effect
    size computed on a self-selected subsample — an artefact of differential
    computability rather than a real difference in the metric. Returns nan when the
    contingency table is degenerate (all-defined or all-missing everywhere).
    """
    table = []
    for df in frames.values():
        sub = _slice(df, facet_col, facet_value)
        n_defined = len(_defined_values(sub, metric))
        table.append([n_defined, sub.height - n_defined])

    arr = np.array(table, dtype=float)
    if arr.sum() == 0 or (arr[:, 0].sum() == 0) or (arr[:, 1].sum() == 0):
        return float("nan")
    try:
        return float(stats.chi2_contingency(arr).pvalue)
    except ValueError:
        return float("nan")


def _compare_frames(
    frames: dict[str, pl.DataFrame],
    metric_cols: list[str],
    alpha: float = 0.05,
    facet_col: str | None = None,
    aspect: str = "",
    n_bootstrap: int = 1000,
    random_state: int = 42,
) -> pl.DataFrame:
    """
    Omnibus test of every metric across groups.

    Two groups   -> Mann-Whitney U; effect size is Cliff's delta with an analytic CI
                    (Cliff 1993), plus the Hodges-Lehmann median difference and its
                    distribution-free CI, which express the direction in the metric's own units.
    k > 2 groups -> Kruskal-Wallis; effect size is eta-squared (H-based) with a
                    bootstrap CI. Pairwise detail comes from posthoc_pairwise(), which
                    the caller runs only for metrics surviving FDR correction.

    Metrics with fewer than MIN_DEFINED_PER_GROUP defined values in any group, or with
    no variance once pooled, are recorded with a skipped_reason rather than dropped —
    a silently absent row reads as "tested and null", which is not what happened.

    p-values are returned uncorrected; the caller applies Benjamini-Hochberg across
    the full family of tests.

    Parameters:
        frames (dict[str, pl.DataFrame]): Per-case metric frame keyed by group label.
        metric_cols (list[str]): Metric columns to test.
        alpha (float): Significance level (recorded; the caller decides on q).
        facet_col (str | None): Column to facet by (e.g. "variable"), or None.
        aspect (str): Aspect label recorded in the output.
        n_bootstrap (int): Bootstrap resamples for the Kruskal-Wallis eta-squared CI.
            Unused for two groups, where Cliff's delta gets an analytic interval.
        random_state (int): Seed for the bootstrap and for Hodges-Lehmann subsampling.

    Returns:
        pl.DataFrame: One row per (aspect, variable, metric) — see the module docstring
                      of imperfekt.analysis.imperfekt for the full column list.
    """
    group_labels = sorted(str(g) for g in frames)
    n_groups = len(group_labels)
    ordered = {g: frames[k] for g, k in zip(group_labels, sorted(frames, key=str))}

    rows = []
    for facet_value in _facet_values(
        frames, facet_col
    ):  # intravarialbe has "variable", other aspects have None
        for metric in metric_cols:
            row = {
                "aspect": aspect,
                "variable": facet_value,
                "metric": metric,
                "n_groups": n_groups,
                "test": None,
                "statistic": float("nan"),
                "p_value": float("nan"),
                "effect_size": float("nan"),
                "effect_size_name": None,
                "ci_lower": float("nan"),
                "ci_upper": float("nan"),
                "direction": None,
                "group_high": None,
                "group_low": None,
                "hodges_lehmann": float("nan"),
                "hl_ci_lower": float("nan"),
                "hl_ci_upper": float("nan"),
                "definedness_p_value": _definedness_p_value(
                    ordered, metric, facet_col, facet_value
                ),
                "skipped_reason": None,
            }

            samples = {
                g: _defined_values(_slice(df, facet_col, facet_value), metric)
                for g, df in ordered.items()
            }

            too_small = [g for g, v in samples.items() if len(v) < MIN_DEFINED_PER_GROUP]
            if too_small:
                row["skipped_reason"] = (
                    f"fewer than {MIN_DEFINED_PER_GROUP} defined values in group(s): "
                    + ", ".join(too_small)
                )
                rows.append(row)
                continue

            pooled = np.concatenate(list(samples.values()))
            if np.nanstd(pooled) == 0:
                row["skipped_reason"] = "zero variance across the pooled sample"
                rows.append(row)
                continue

            if n_groups == 2:
                g1, g2 = group_labels
                x, y = samples[g1], samples[g2]

                mwu = stats.mannwhitneyu(x, y, alternative="two-sided")
                row["test"] = "mannwhitneyu"
                row["statistic"] = float(mwu.statistic)
                row["p_value"] = float(mwu.pvalue)

                es = cliffs_delta_ci(x, y)
                row["effect_size"] = float(es["effect_size"])
                row["effect_size_name"] = "cliffs_delta"
                row["ci_lower"] = float(es["ci_lower"])
                row["ci_upper"] = float(es["ci_upper"])

                row["hodges_lehmann"] = hodges_lehmann(x, y, random_state=random_state)
                hl_lo, hl_hi = hodges_lehmann_ci(x, y, alpha=alpha, random_state=random_state)
                row["hl_ci_lower"] = hl_lo
                row["hl_ci_upper"] = hl_hi

                # Cliff's delta is signed relative to the first (alphabetical) group.
                delta = row["effect_size"]
                if delta > 0:
                    row["group_high"], row["group_low"] = g1, g2
                    row["direction"] = f"higher in {g1}"
                elif delta < 0:
                    row["group_high"], row["group_low"] = g2, g1
                    row["direction"] = f"higher in {g2}"
                else:
                    row["direction"] = "no difference"
            else:
                groups_list = [samples[g] for g in group_labels]
                h_stat, p_value = stats.kruskal(*groups_list)
                row["test"] = "kruskal"
                row["statistic"] = float(h_stat)
                row["p_value"] = float(p_value)

                # eta-squared from H: (H - k + 1) / (n - k)
                n_total = sum(len(v) for v in groups_list)
                row["effect_size"] = float(h_stat - n_groups + 1) / (n_total - n_groups)
                row["effect_size_name"] = "eta_squared_h"
                try:
                    es = kruskal_wallis_effect_size_ci(
                        groups_list, n_bootstrap=n_bootstrap, random_state=random_state
                    )
                    row["ci_lower"] = float(es["ci_lower"])
                    row["ci_upper"] = float(es["ci_upper"])
                except ValueError:
                    pretty_printing.rich_warning(
                        f"Bootstrap CI unavailable for {aspect}/{facet_value}/{metric} "
                        "(a resample had no variance); reporting the point estimate only."
                    )
                # Direction by median; with all medians equal there is no high or low group.
                medians = {g: float(np.median(v)) for g, v in samples.items()}
                high = max(medians, key=lambda g: medians[g])
                low = min(medians, key=lambda g: medians[g])
                if medians[high] == medians[low]:
                    row["direction"] = "equal medians"
                else:
                    row["group_high"], row["group_low"] = high, low
                    row["direction"] = f"{high} > {low}"

            rows.append(row)

    return pl.DataFrame(rows, infer_schema_length=None)


def posthoc_pairwise(
    frames: dict[str, pl.DataFrame],
    metric: str,
    facet_col: str | None = None,
    facet_value=None,
    aspect: str = "",
    random_state: int = 42,
) -> pl.DataFrame:
    """
    All-pairs post-hoc comparison for one metric, for the k > 2 group case.

    Uses the Dwass-Steel-Critchlow-Fligner test, which controls the family-wise error
    rate across the pairwise comparisons directly rather than adjusting Dunn's
    rank-sum tests after the fact. Each pair also gets a Cliff's delta with an
    analytic CI (Cliff 1993), since DSCF returns only p-values.

    Run this only for metrics whose Kruskal-Wallis omnibus survived FDR correction —
    unconditional post-hoc testing inflates the error rate the omnibus was there to
    contain.

    Parameters:
        frames (dict[str, pl.DataFrame]): Per-case metric frame keyed by group label.
        metric (str): The metric to compare.
        facet_col (str | None): Column to facet by, or None.
        facet_value: The facet value to restrict to.
        aspect (str): Aspect label recorded in the output.
        random_state (int): Reserved for reproducibility of any sampling.

    Returns:
        pl.DataFrame: aspect, variable, metric, group_1, group_2, p_value,
                      cliffs_delta, ci_lower, ci_upper, direction.
    """
    import pandas as pd
    import scikit_posthocs as sp

    group_labels = sorted(str(g) for g in frames)
    ordered = {g: frames[k] for g, k in zip(group_labels, sorted(frames, key=str))}

    samples = {
        g: _defined_values(_slice(df, facet_col, facet_value), metric) for g, df in ordered.items()
    }
    usable = [g for g in group_labels if len(samples[g]) >= MIN_DEFINED_PER_GROUP]
    if len(usable) < 2:
        return pl.DataFrame(schema=POSTHOC_SCHEMA)

    long_df = pd.DataFrame(
        {
            "value": np.concatenate([samples[g] for g in usable]),
            "group": np.concatenate([[g] * len(samples[g]) for g in usable]),
        }
    )
    try:
        dscf = sp.posthoc_dscf(long_df, val_col="value", group_col="group")
    except Exception as exc:  # noqa: BLE001 — degenerate input should not abort the run
        pretty_printing.rich_warning(
            f"DSCF post-hoc failed for {aspect}/{facet_value}/{metric}: {exc}"
        )
        return pl.DataFrame(schema=POSTHOC_SCHEMA)

    rows = []
    for i, g1 in enumerate(usable):
        for g2 in usable[i + 1 :]:
            x, y = samples[g1], samples[g2]
            es = cliffs_delta_ci(x, y)
            delta = float(es["effect_size"])
            rows.append(
                {
                    "aspect": aspect,
                    "variable": facet_value,
                    "metric": metric,
                    "group_1": g1,
                    "group_2": g2,
                    "p_value": float(dscf.loc[g1, g2]),
                    "cliffs_delta": delta,
                    "ci_lower": float(es["ci_lower"]),
                    "ci_upper": float(es["ci_upper"]),
                    "direction": (
                        f"higher in {g1}"
                        if delta > 0
                        else f"higher in {g2}"
                        if delta < 0
                        else "no difference"
                    ),
                }
            )

    if not rows:
        return pl.DataFrame(schema=POSTHOC_SCHEMA)
    return pl.DataFrame(rows, infer_schema_length=None)


def _fdr_by_family(results: pl.DataFrame, p_col: str) -> np.ndarray:
    """
    Benjamini-Hochberg applied separately within each FDR family.

    A multiplicity correction controls the error rate over the set of hypotheses that
    answer one question. The observed-value metrics ask whether the cohorts differ;
    the imperfection metrics ask whether their data quality differs. Correcting them
    together would mean that describing the cohort more thoroughly raises the
    q-values of the imperfection findings, which is not a real loss of evidence.

    Parameters:
        results (pl.DataFrame): Comparison frame carrying a "family" column.
        p_col (str): Column of uncorrected p-values to correct.

    Returns:
        np.ndarray: q-values in the input row order; NaN where the p-value was NaN.
    """
    p_values = results[p_col].to_numpy().astype(float)
    families = results["family"].to_numpy()
    q_values = np.full(p_values.shape, np.nan)
    for family in np.unique(families):
        idx = np.flatnonzero(families == family)
        q_values[idx] = benjamini_hochberg(p_values[idx])
    return q_values


def _group_frames(
    case_long: pl.DataFrame,
    groups: pl.DataFrame,
    aspect: str,
    facet_col: str | None,
    id_col: str,
    min_cases: int,
) -> tuple[dict[str, pl.DataFrame], list[str]]:
    """One aspect's wide per-case frame per group, and the metric columns; small groups dropped."""
    long = case_long.filter(pl.col("aspect") == aspect)
    index = [id_col, facet_col] if facet_col else [id_col]
    wide = long.pivot(on="metric", index=index, values="value")
    metric_cols = [c for c in wide.columns if c not in index]

    frames = {}
    for group in sorted(groups["group"].unique().to_list(), key=str):
        group_ids = groups.filter(pl.col("group") == group).select(id_col)
        frame = wide.join(group_ids, on=id_col, how="semi")
        n_ids = frame[id_col].n_unique()
        if n_ids < min_cases:
            pretty_printing.rich_warning(
                f"Group '{group}' has only {n_ids} case(s) with {aspect} metrics — "
                "excluded from the comparison."
            )
            continue
        frames[str(group)] = frame
    return frames, metric_cols


def summarize(case_long: pl.DataFrame, *, id_col: str = "id") -> pl.DataFrame:
    """
    Describe the whole cohort: the distribution of every case-level metric over the cases.

    Every case counts equally. The cohort is treated as a single group, so the values are
    identical to the descriptives of ``compare_groups``: null and NaN are undefined, the
    quartiles are linear (``np.percentile``).

    Parameters:
        case_long (pl.DataFrame): Output of ``imperfekt.case_metrics``.
        id_col (str): Case identifier column.

    Returns:
        pl.DataFrame: One row per (aspect, variable, metric) with n, n_defined, pct_defined,
            mean, std, median, q25, q75, min, max, whisker_low and whisker_high.
    """
    everyone = case_long.select(id_col).unique().with_columns(pl.lit("all").alias("group"))
    present = set(case_long["aspect"].unique().to_list())
    described = []
    for aspect, facet_col, _ in _ASPECTS:
        if aspect in present:
            frames, metric_cols = _group_frames(case_long, everyone, aspect, facet_col, id_col, 1)
            described.append(describe_groups(frames, metric_cols, facet_col, aspect))
    return pl.concat(described, how="vertical_relaxed").drop("group")


def compare_groups(
    case_long: pl.DataFrame,
    groups: pl.DataFrame,
    *,
    id_col: str = "id",
    alpha: float = 0.05,
    n_bootstrap: int = 1000,
    min_cases: int = 3,
    include_levels: bool = False,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """
    Test whether the case-level metrics differ between groups.

    For every metric of every aspect, compares the per-case values across groups with a
    rank-based test (Mann-Whitney for two groups, Kruskal-Wallis for more) and reports
    the magnitude as an effect size with a confidence interval; for two groups the
    Hodges-Lehmann median difference gives the direction in the metric's own units.

    Benjamini-Hochberg FDR correction is applied per family of tests, across all variables
    and metrics within each family: the imperfection metrics (intravariable, intervariable,
    irregularity), the metrics of the observed values (preliminary), and the measurement
    metrics (``value_n`` and, with ``include_levels``, the level metrics) are corrected
    separately. For more than two groups, pairwise DSCF post-hoc tests run only for
    metrics whose omnibus survives the correction.

    A group with fewer than ``min_cases`` cases is excluded with a warning; an aspect with
    fewer than two usable groups is skipped.

    Parameters:
        case_long (pl.DataFrame): Output of ``imperfekt.case_metrics``.
        groups (pl.DataFrame): Columns ``id_col`` and ``group``, one row per case.
        id_col (str): Case identifier column.
        alpha (float): Significance level for the q-values.
        n_bootstrap (int): Bootstrap resamples for the Kruskal-Wallis eta-squared CI.
            Unused for two groups, where Cliff's delta gets an analytic interval.
        min_cases (int): Minimum cases a group needs in an aspect.
        include_levels (bool): Also compare the level metrics (``gap_median_seconds``,
            ``gap_dominant_seconds``, ``interval_median_seconds``,
            ``interval_dominant_seconds``), in the measurement family. Off by default.

    Returns:
        tuple: (descriptives per aspect/variable/metric/group, results per
            aspect/variable/metric incl. q_value, definedness_q_value and significant,
            posthoc per group pair; empty for two groups). All three are empty frames when
            no aspect had two usable groups.
    """
    groups = groups.select(id_col, "group").drop_nulls().unique(subset=[id_col])
    descriptives, comparisons = [], []
    aspect_frames: dict[str, tuple[dict, str | None]] = {}

    present = set(case_long["aspect"].unique().to_list())
    for aspect, facet_col, family in _ASPECTS:
        if aspect not in present:
            continue
        frames, metric_cols = _group_frames(case_long, groups, aspect, facet_col, id_col, min_cases)
        if not include_levels:
            metric_cols = [m for m in metric_cols if m not in LEVEL_METRICS]
        family_col = (
            pl.when(pl.col("metric").is_in(MEASUREMENT_METRICS))
            .then(pl.lit("measurement"))
            .otherwise(pl.lit(family))
            .alias("family")
        )
        if len(frames) < 2:
            pretty_printing.rich_warning(
                f"Fewer than 2 usable groups for the {aspect} comparison — skipping it."
            )
            continue
        aspect_frames[aspect] = (frames, facet_col)
        descriptives.append(
            describe_groups(frames, metric_cols, facet_col=facet_col, aspect=aspect).with_columns(
                family_col
            )
        )
        comparisons.append(
            _compare_frames(
                frames,
                metric_cols,
                alpha=alpha,
                facet_col=facet_col,
                aspect=aspect,
                n_bootstrap=n_bootstrap,
            ).with_columns(family_col)
        )

    if not comparisons:
        pretty_printing.rich_warning(
            "No aspect had enough usable groups — no group comparison was performed."
        )
        return (
            pl.DataFrame(),
            pl.DataFrame(),
            pl.DataFrame(),
        )

    results = pl.concat(comparisons, how="vertical_relaxed")
    results = results.with_columns(
        pl.Series("q_value", _fdr_by_family(results, "p_value")),
        pl.Series("definedness_q_value", _fdr_by_family(results, "definedness_p_value")),
    ).with_columns((pl.col("q_value") < alpha).fill_null(False).alias("significant"))

    return (
        pl.concat(descriptives, how="vertical_relaxed"),
        results,
        _run_posthoc(results, aspect_frames),
    )


def _run_posthoc(results: pl.DataFrame, aspect_frames: dict) -> pl.DataFrame:
    """
    Pairwise post-hoc tests for metrics whose omnibus survived FDR correction.

    Only relevant with more than two groups; with two, the omnibus already is the
    pairwise comparison. Gating on the omnibus is what keeps the pairwise error rate
    contained.

    Parameters:
        results (pl.DataFrame): The FDR-corrected comparison frame.
        aspect_frames (dict): aspect -> (group frames, facet column).

    Returns:
        pl.DataFrame: Pairwise comparisons with FDR-corrected q-values.
    """
    surviving = results.filter(
        (pl.col("n_groups") > 2) & pl.col("significant") & pl.col("skipped_reason").is_null()
    )
    if surviving.height == 0:
        return pl.DataFrame(schema={**POSTHOC_SCHEMA, "family": pl.Utf8, "q_value": pl.Float64})

    posthoc_frames = []
    for row in surviving.iter_rows(named=True):
        frames, facet_col = aspect_frames[row["aspect"]]
        posthoc_frames.append(
            posthoc_pairwise(
                frames,
                metric=row["metric"],
                facet_col=facet_col,
                facet_value=row["variable"],
                aspect=row["aspect"],
            ).with_columns(pl.lit(row["family"]).alias("family"))
        )

    posthoc = pl.concat(posthoc_frames, how="vertical_relaxed")
    if posthoc.height == 0:
        return posthoc.with_columns(pl.lit(None).cast(pl.Float64).alias("q_value"))

    # Split by family for the same reason the omnibus q-values are.
    return posthoc.with_columns(pl.Series("q_value", _fdr_by_family(posthoc, "p_value")))
