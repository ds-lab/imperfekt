from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import polars as pl
import upsetty
from scipy.stats import chi2

from imperfekt.analysis.utils import pretty_printing


def get_patterns(
    mask_df: pl.DataFrame,
    cols: list[str] | None = None,
) -> pl.DataFrame:
    """
    Extract patterns from the DataFrame based on the mask DataFrame.

    Parameters:
        df (pl.DataFrame): The DataFrame containing the data.
        mask_df (pl.DataFrame): The DataFrame containing the mask indicating imperfect values. (1=missing/noisy/indicated, 0=observed/normal)
        indicated_col (str): The column to check.
        id_col (str): The column that identifies each subject/unit.
        clock_col (str): The name of the timestamp column.

    Returns:
        pl.DataFrame: A DataFrame containing the patterns.
    """
    if cols is None:
        cols = mask_df.columns
    patterns = mask_df.group_by(cols).agg(pl.len().alias("count")).sort(cols, descending=True)

    return patterns


def little_mcar(
    df: pl.DataFrame,
    mask_df: pl.DataFrame,
    id_col: str = "id",
    clock_col: str = "clock",
    cols: list[str] | None = None,
    alpha: float = 0.05,
) -> dict:
    """
    Perform Little's MCAR test on the specified columns of a DataFrame.

    Parameters:
        df (pl.DataFrame): The DataFrame containing the data.
        mask_df (pl.DataFrame): The DataFrame containing the mask indicating imperfect values. (1=missing/noisy/indicated, 0=observed/normal)
        id_col (str): The column that identifies each subject/unit.
        clock_col (str): The column that represents the time dimension.
        cols (list[str]): The columns to include in the test.
        alpha (float): The significance level for the test.

    Rows where a tested value is null while its mask is not 1 (e.g. missing values under a
    plausibility mask) have neither a value nor a flag and are dropped with a warning.

    Exploratory: rows of the same case are treated as independent, so p-values are too small with repeated measurements per case.

    Returns:
        dict: Results of the MCAR test.
    """
    if cols is None:
        cols = df.columns
    m = len(cols)
    if m < 2:
        raise ValueError("Little's MCAR test requires at least two columns to compare patterns.")

    cols_indices = {c: j for j, c in enumerate(cols)}

    # Pattern as bitmask
    df = df.join(mask_df, on=[id_col, clock_col], how="inner", suffix="_mask")
    # Drop rows with a null value that is not flagged: they carry neither a value nor a flag.
    n_before = df.height
    df = df.filter(
        ~pl.any_horizontal(
            pl.col(c).is_null() & (pl.col(c + "_mask") != 1).fill_null(True) for c in cols
        )
    )
    if n_before > df.height:
        pretty_printing.rich_warning(
            f"⚠️ Dropped {n_before - df.height} rows with null values that are not flagged in the mask."
        )
    for j, c in enumerate(cols):
        df = df.with_columns(
            (pl.when(pl.col(c + "_mask") == 1).then(1 << j).otherwise(0)).alias(f"flag_{j}")
        )
    # Sum flags across columns to get one integer pattern per row
    flag_cols = [f"flag_{j}" for j in range(m)]
    df = df.with_columns(pl.sum_horizontal(pl.col(f) for f in flag_cols).alias("mdp")).drop(
        flag_cols
    )

    # Remap patterns to consecutive indices 0..num_patterns−1
    uniq = df.select("mdp").unique().sort("mdp").to_series().to_list()
    df = df.with_columns(
        pl.col("mdp").map_elements(lambda x: uniq.index(x), return_dtype=pl.Int32).alias("mdp")
    )

    complete_cases = df.filter(pl.col("mdp") == 0)
    if complete_cases.height < m:
        raise ValueError("Not enough complete cases to estimate global mean and covariance.")

    global_mean = complete_cases.select(cols).mean().to_numpy().flatten()
    # Use numpy for covariance as polars doesn't have a direct cov matrix function
    global_cov = np.atleast_2d(np.cov(complete_cases.select(cols).to_numpy(), rowvar=False))

    # Loop over each pattern
    test_statistic = 0
    df_sum = 0  # for degrees of freedom
    num_patterns = len(uniq)

    for pat in range(num_patterns):
        group = df.filter(pl.col("mdp") == pat)
        # Determine observed columns (mask == 0 for this pattern)
        observed_cols = [
            c for c in cols if group.select(pl.col(c + "_mask").sum()).to_series()[0] == 0
        ]
        if len(observed_cols) < 1 or group.height < 2:
            continue

        observed_group_data = group.select(observed_cols).to_numpy()
        mean_vec = np.mean(observed_group_data, axis=0)
        observed_cols_indices = [cols_indices[c] for c in observed_cols]
        inv_cov = np.linalg.pinv(global_cov[np.ix_(observed_cols_indices, observed_cols_indices)])

        diff = mean_vec - global_mean[observed_cols_indices]
        d = diff.T @ inv_cov @ diff
        test_statistic += d * group.shape[0]
        df_sum += len(observed_cols)

    degrees_of_freedom = df_sum - m
    p_value = (
        1 - chi2.cdf(test_statistic, degrees_of_freedom) if degrees_of_freedom > 0 else float("nan")
    )

    # phi coefficient measuring the strength of association
    phi = (test_statistic / df.height) ** 0.5
    # Cramer's V statistic measuring the strength of association
    cramers_denominator = df.height * min(num_patterns - 1, m - 1)
    cramers_v = (
        (test_statistic / cramers_denominator) ** 0.5 if cramers_denominator > 0 else float("nan")
    )

    return {
        "test_statistic": test_statistic,
        "degrees_of_freedom": degrees_of_freedom,
        "p_value": p_value,
        "significant": bool(p_value < alpha),
        "phi": phi,
        "cramers_v": cramers_v,
        "complete_cases": complete_cases.shape[0],
    }


def mcar_test(
    df: pl.DataFrame,
    mask_df: pl.DataFrame,
    id_col: str = "id",
    clock_col: str = "clock",
    cols: list[str] | None = None,
    alpha: float = 0.05,
) -> dict:
    """
    Perform Little's MCAR test on the specified columns of a DataFrame.
    Answers the questions:
    1. What row-wise patterns of imperfection (missingness, noise,...) are present in the data? (patterns)
    2. Across all variables together, is there any systematic structure to who is imperfect? (little_mcar_test)

    Parameters:
        df (pl.DataFrame): The DataFrame containing the data.
        mask_df (pl.DataFrame): The DataFrame containing the mask indicating imperfect values. (1=missing/noisy/indicated, 0=observed/normal)
        id_col (str): The column that identifies each subject/unit.
        clock_col (str): The column that represents the time dimension.
        cols (list[str]): The columns to include in the test.
        alpha (float): The significance level for the test.

    Returns:
        dict: A dictionary containing the results of Little's MCAR test and the patterns of imperfection.
    """
    if cols is None:
        cols = df.columns
    # Check if the DataFrame contains any non-numeric columns
    non_numeric_cols = df.select(pl.col(cols).exclude(pl.Float64, pl.Int64, pl.Boolean))
    if non_numeric_cols.is_empty():
        df_numeric = df.select(pl.col(cols), pl.col(id_col), pl.col(clock_col))
        mask_df = mask_df.select(pl.col(cols), pl.col(id_col), pl.col(clock_col))
    else:
        df_numeric = df.select(pl.all().exclude(non_numeric_cols.columns))
        mask_df = mask_df.select(pl.all().exclude(non_numeric_cols.columns))

    if non_numeric_cols.shape[1] > 0:
        pretty_printing.rich_warning(
            f"⚠️ Non-numeric columns detected in the DataFrame: {non_numeric_cols.columns}. "
            "Little's MCAR test requires numeric data. "
            "Please convert non-numeric columns to numeric types or exclude them from the analysis."
        )
        if len(cols) - len(non_numeric_cols.columns) < 2:
            raise ValueError(
                "Little's MCAR test requires at least two numeric columns to compare patterns."
            )

    mdp = get_patterns(mask_df=mask_df, cols=cols)

    little_result = little_mcar(
        df_numeric,
        mask_df=mask_df,
        cols=cols,
        id_col=id_col,
        clock_col=clock_col,
        alpha=alpha,
    )

    results = {
        "little_mcar_test": little_result,
        "patterns": mdp,
    }

    return results


def _upset_matplotlib(
    mask_df: pl.DataFrame,
    cols: list[str],
    include_complete: bool = False,
    max_intersections: int | None = 30,
) -> plt.Figure:
    """Minimal matplotlib upset plot: intersection sizes (top), set sizes and membership matrix (bottom).

    Parameters:
        include_complete (bool): Whether to show the combination without any imperfection
            (all variables observed/normal). It usually dominates the y-axis, so it is hidden by default.
        max_intersections (int | None): Show only the largest N combinations. None shows all.
    """
    combos = (
        mask_df.select([pl.col(c).cast(pl.Boolean) for c in cols])
        .group_by(cols)
        .len()
        .sort("len", descending=True)
    )
    if not include_complete:
        combos = combos.filter(pl.any_horizontal(cols))
    n_total_combos = combos.height
    if max_intersections is not None:
        combos = combos.head(max_intersections)
    sizes = combos["len"].to_numpy()
    membership = combos.select(cols).to_numpy().astype(bool)  # (n_combos, n_cols)
    set_sizes = np.array([int(mask_df[c].cast(pl.Int64).sum()) for c in cols])
    n_combos, n_cols = membership.shape

    if n_combos == 0:
        # Nothing imperfect in the analysed rows (e.g. block missingness removed by
        # rows="occasions"): show that instead of an empty, degenerate grid.
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.axis("off")
        ax.text(0.5, 0.5, "No imperfect values in the analysed rows", ha="center", va="center")
        fig.suptitle("Co-Imperfection Upset Plot")
        return fig

    fig, ((ax_empty, ax_bar), (ax_sets, ax_matrix)) = plt.subplots(
        2,
        2,
        figsize=(max(8.0, 0.5 * n_combos + 4), 5.5 + 0.4 * n_cols),
        gridspec_kw={"width_ratios": [1, 4], "height_ratios": [3, max(1.0, 0.4 * n_cols)]},
    )
    ax_empty.axis("off")
    x = np.arange(n_combos)
    ax_bar.bar(x, sizes, color="#333333")
    for xi, s in zip(x, sizes):
        ax_bar.text(xi, s, str(s), ha="center", va="bottom", fontsize=7)
    ax_bar.set_ylabel("Intersection size")
    if n_combos < n_total_combos:
        ax_bar.set_title(f"Top {n_combos} of {n_total_combos} combinations", fontsize=9)
    ax_bar.set_xticks([])
    ax_bar.set_xlim(-0.5, n_combos - 0.5)
    ax_bar.spines[["top", "right"]].set_visible(False)

    for xi in x:
        ax_matrix.scatter([xi] * n_cols, range(n_cols), color="#dddddd", s=40, zorder=1)
        active = np.where(membership[xi])[0]
        if active.size:
            ax_matrix.scatter([xi] * active.size, active, color="#333333", s=40, zorder=2)
            if active.size > 1:
                ax_matrix.plot([xi, xi], [active.min(), active.max()], color="#333333", zorder=2)
    ax_matrix.set_yticks(range(n_cols), labels=cols)
    ax_matrix.set_xticks([])
    ax_matrix.set_xlim(-0.5, n_combos - 0.5)
    ax_matrix.set_ylim(-0.5, n_cols - 0.5)
    for spine in ax_matrix.spines.values():
        spine.set_visible(False)

    ax_sets.barh(range(n_cols), set_sizes, color="#333333")
    for yi, s in enumerate(set_sizes):
        ax_sets.text(s, yi, f"{s} ", ha="right", va="center", rotation=90, fontsize=7)
    ax_sets.set_ylim(-0.5, n_cols - 0.5)
    ax_sets.set_xlim(max(int(set_sizes.max()), 1) * 1.15, 0)  # inverted, room for labels
    ax_sets.set_yticks([])
    ax_sets.set_xlabel("Set size")
    ax_sets.spines[["top", "left"]].set_visible(False)

    fig.suptitle("Co-Imperfection Upset Plot")
    fig.tight_layout()
    return fig


def upset(
    mask_df: pl.DataFrame,
    cols: list[str] | None = None,
    id_col: str = "id",
    clock_col: str = "clock",
    clock_no_col: str = "clock_no",
    renderer: str | None = "browser",
    save_path: str | Path | None = None,
    save_results: bool = True,
    library: str = "plotly",
    include_complete: bool = False,
    max_intersections: int | None = 30,
) -> "go.Figure | plt.Figure":
    """
    Visualizes co-imperfection in the DataFrame using an upset plot (upsetty for plotly).

    Parameters:
        mask_df (pl.DataFrame): DataFrame with binary values indicating imperfection (1 for missing/noisy/indicated, 0 for present/normal/expected).
        cols (list[str]): List of column names to include in the upset plot. If None, all columns except id_col, clock_col, and clock_no_col will be used.
        id_col (str): Column name for the ID column. Default is "id".
        clock_col (str): Column name for the clock column. Default is "clock".
        clock_no_col (str): Column name for the clock number column. Default is "clock_no".
        renderer (str): Renderer to use for displaying the plot. Default is "browser".
        save_path (str | Path | None): Path to save the figure. If None, the figure will not be saved.
        save_results (bool): Whether to save the figure to the specified path. Default is False.
        library (str): "plotly" or "matplotlib". Default is "plotly".
        include_complete (bool): Matplotlib only. Whether to show the combination without any
            imperfection (all variables fine). Default is False.
        max_intersections (int | None): Matplotlib only. Show only the N largest combinations.
            None shows all. Default is 30.

    Returns:
        None: Displays the upset plot visualization.
    """
    if cols is None:
        cols = [c for c in mask_df.columns if c not in [id_col, clock_col, clock_no_col]]
    mask_df = mask_df.select(cols)

    if library.lower() == "matplotlib":
        fig = _upset_matplotlib(
            mask_df, cols, include_complete=include_complete, max_intersections=max_intersections
        )
        if save_results and save_path:
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"Upset plot saved to {save_path}")
        if renderer:
            plt.show()
        plt.close(fig)
        return fig
    if library.lower() != "plotly":
        raise ValueError(f"Library '{library}' is not supported. Choose 'plotly' or 'matplotlib'.")
    pd_df = mask_df.to_pandas().astype(bool)
    upset = upsetty.Upset.generate_plot(pd_df)  # ty:ignore[invalid-argument-type]
    if renderer:
        upset.show(renderer=renderer, width=1600, height=600)
    if save_results and save_path:
        upset.write_image(save_path, width=1600, height=600)
        print(f"Upset plot saved to {save_path}")

    return upset


if __name__ == "__main__":
    # Example usage
    df = pl.DataFrame(
        {
            "id": ["a"] * 10 + ["b"] * 10,
            "clock": [f"2023-10-01 12:{i:02d}:00" for i in range(10)] * 2,
            "clock_no": list(range(1, 11)) * 2,
            "A": [1.0, 2.0, None, 4.0, 5.0, 6.0, None, 8.0, 9.0, 10.0] * 2,
            "B": [10.0, None, 12.0, 113.0, 14.0, None, 116.0, 17.0, 18.0, 19.0] * 2,
            "C": [20.0, 221.0, 22.0, None, 24.0, 252.0, 26.0, None, 28.0, 29.0] * 2,
        }
    ).with_columns(
        [
            pl.col("clock").str.strptime(pl.Datetime, format="%Y-%m-%d %H:%M:%S"),
        ]
    )
    mask_df = df.with_columns(
        [
            pl.col("A").is_null().cast(pl.Int8).alias("A"),
            pl.col("B").is_null().cast(pl.Int8).alias("B"),
            pl.col("C").is_null().cast(pl.Int8).alias("C"),
        ]
    )

    print("=== MCAR Test ===")
    try:
        result = mcar_test(df, mask_df, cols=["A", "B", "C"])
        print(f"Little's MCAR test p-value: {result[0]['little_mcar_test']['p_value']:.4f}")
        print(f"Phi coefficient: {result[0]['little_mcar_test']['phi']:.4f}")
        print(f"Number of patterns: {result[0]['patterns'].height}")
    except Exception as e:
        print(f"MCAR test failed: {e}")
