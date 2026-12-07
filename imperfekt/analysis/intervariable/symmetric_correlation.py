from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import plotly.figure_factory as ff
import plotly.graph_objects as go
import polars as pl
import scipy.cluster.hierarchy as sch
from scipy.spatial.distance import squareform
from scipy.stats import chi2_contingency

from imperfekt.analysis.utils import pretty_printing

############################################################
#               CO-IMPERFECTION STATISTICS                  #
############################################################


def chi2_intervariable_imperfection_statistics(
    mask_df: pl.DataFrame, col_i: str, col_j: str
) -> dict:
    """
    Calculate chi-squared statistics for imperfection association between two columns.
    Computes the chi-squared statistic, p-value, degrees of freedom, observed counts,
    expected counts, and Cramér's V statistic for the association of imperfection
    between two columns in a DataFrame.

    Parameters:
        mask_df (pl.DataFrame): DataFrame with binary values indicating imperfection (1 for missing/noisy/indicated, 0 for present/normal/expected).
        col_i (str): The first column name to check for imperfection.
        col_j (str): The second column name to check for imperfection.

    Exploratory: rows of the same case are treated as independent, so p-values are too small with repeated measurements per case.

    Returns:
        dict: A dictionary containing the chi-squared statistic, p-value, degrees of freedom, observed counts, expected counts, and Cramér's V statistic.
            - chi2: The chi-squared statistic.
            - p_value: The p-value of the chi-squared test. Is considered significant if it is less than the significance level (commonly 0.05).
            - dof: The degrees of freedom of the chi-squared test.
            - observed: The observed counts of imperfection in a 2x2 contingency table.
            - expected: The expected counts of imperfection in a 2x2 contingency table.
            - cramer_v: Cramér's V statistic, which measures the association between two categorical variables.
                - Cramér's V can be categorizesd as follows (https://www.scribbr.de/statistik/cramers-v/):
                    - 0.00: Negligible association
                    - 0.10: Weak association
                    - 0.30: Moderate association
                    - 0.50: Strong association
                    - 1.00: Perfect association
    """
    df2 = mask_df.with_columns(
        [
            pl.col(col_i).alias("Mi"),
            pl.col(col_j).alias("Mj"),
        ]
    )
    cont = (
        df2.group_by(["Mi", "Mj"])
        .agg(pl.len().alias("n"))
        .to_pandas()
        .pivot(index="Mi", columns="Mj", values="n")
        .fillna(0)
    )
    # Ensure 2x2 shape
    for idx in [0, 1]:
        if idx not in cont.index:
            cont.loc[idx] = 0
    for col in [0, 1]:
        if col not in cont.columns:
            cont[col] = 0
    cont = cont.sort_index().sort_index(axis=1)
    observed = cont.loc[[0, 1], [0, 1]].values

    # A variable that is never (or always) imperfect leaves a row or column of the table
    # empty: there is no association to test, and chi2_contingency would raise.
    if (observed.sum(axis=0) == 0).any() or (observed.sum(axis=1) == 0).any():
        return {
            "chi2": np.nan,
            "p_value": np.nan,
            "dof": 1,
            "observed": observed,
            "expected": None,
            "cramer_v": np.nan,
        }

    chi2, p, dof, expected = chi2_contingency(observed)

    n_total = observed.sum()
    cramer_v = np.sqrt(chi2 / n_total)

    return {
        "chi2": chi2,
        "p_value": p,
        "dof": dof,
        "observed": observed,
        "expected": expected,
        "cramer_v": cramer_v,
    }


def chi2_intervariable_imperfection_matrix(
    mask_df: pl.DataFrame,
    cols: list[str] | None = None,
    save_path: str | Path | None = None,
    save_results: bool = True,
) -> pl.DataFrame:
    """
    Create a matrix of chi-squared statistics for imperfection association between variables.

    Parameters:
        mask_df (pl.DataFrame): DataFrame with binary values indicating imperfection (1 for missing/noisy/indicated, 0 for present/normal/expected).
        cols (list[str] | None): List of column names to include in the matrix. If None, all columns except id_col, clock_col, and clock_no_col will be used.
        save_path (str | Path | None): Path to save the resulting DataFrame as a CSV file. If None, the DataFrame will not be saved.
        save_results (bool): Whether to save the results to the specified path.

    Returns:
        pl.DataFrame: A DataFrame containing the chi-squared statistics for imperfection association.
    """
    if cols is None:
        cols = mask_df.columns
    data = []
    for i in cols:
        for j in cols:
            if i == j:
                continue
            else:
                stats = chi2_intervariable_imperfection_statistics(mask_df, i, j)
                data.append(
                    {
                        "col_i": i,
                        "col_j": j,
                        "chi2": stats["chi2"],
                        "p_value": stats["p_value"],
                        "dof": stats["dof"],
                        # "observed": stats["observed"].tolist(),
                        # "expected": stats["expected"].tolist(),
                        "cramer_v": stats["cramer_v"],
                    }
                )
    data = pl.DataFrame(data)

    if save_path and save_results:
        # Save the results to a CSV file if a path is provided
        data.write_csv(save_path)
        print(f"Chi-squared matrix saved to {save_path}")

    return data


def row_set_sensitivity(
    mask_occasions: pl.DataFrame,
    mask_all: pl.DataFrame,
    cols: list[str],
) -> pl.DataFrame:
    """
    Compare the pairwise co-imperfection (phi and chi-squared p-value) on the occasion rows
    with the same statistics on every row.

    Restricting to occasions (rows with at least one observed value) is a selection that
    depends on the masks themselves. It drops exactly the rows where all variables are
    missing together, which pushes phi downwards: two variables that are missing
    independently can show a clearly negative phi on occasions. Computing on every row
    avoids that selection, but on an upsampled grid the artificial all-null rows push phi
    upwards instead. Neither row set is unbiased in every setting, so this table shows both:
    a large difference means the row choice, not the data, drives the result for that pair.

    Parameters:
        mask_occasions (pl.DataFrame): Mask restricted to the occasion rows.
        mask_all (pl.DataFrame): Mask on every row.
        cols (list[str]): Columns to compare.

    Returns:
        pl.DataFrame: One row per unordered pair with phi_occasions, phi_all_rows,
            phi_difference (all rows minus occasions), p_value_occasions, p_value_all_rows
            and the row counts of both sets.
    """
    phi_occ = mask_occasions.select(cols).corr().fill_null(0)
    phi_all = mask_all.select(cols).corr().fill_null(0)
    rows = []
    for a, col_i in enumerate(cols):
        for col_j in cols[a + 1 :]:
            p_occ = chi2_intervariable_imperfection_statistics(mask_occasions, col_i, col_j)
            p_all = chi2_intervariable_imperfection_statistics(mask_all, col_i, col_j)
            rows.append(
                {
                    "col_i": col_i,
                    "col_j": col_j,
                    "phi_occasions": phi_occ[col_j][a],
                    "phi_all_rows": phi_all[col_j][a],
                    "phi_difference": phi_all[col_j][a] - phi_occ[col_j][a],
                    "p_value_occasions": p_occ["p_value"],
                    "p_value_all_rows": p_all["p_value"],
                    "n_rows_occasions": mask_occasions.height,
                    "n_rows_all": mask_all.height,
                }
            )
    return pl.DataFrame(rows)


def corr_matrix(
    mask_df: pl.DataFrame,
    id_col: str = "id",
    clock_no_col: str = "clock_no",
    clock_col: str = "clock",
) -> pl.DataFrame:
    """
    Computes the correlation matrix of imperfection across columns in a DataFrame.

    Parameters:
        mask_df (pl.DataFrame): with boolean values indicating imperfection (1 for missing/noisy/indicated, 0 for present/normal/expected).

    Returns:
        pl.DataFrame containing the correlation matrix of imperfection.
    """
    mask_df = mask_df.select(
        [pl.col(c) for c in mask_df.columns if c not in [id_col, clock_no_col, clock_col]]
    )
    return mask_df.corr().fill_null(0)


def lagged_cross_correlation(
    mask_df: pl.DataFrame,
    col_x: str,
    col_y: str,
    id_col: str = "id",
    clock_no_col: str = "clock_no",
    max_lag: int = 10,
) -> pl.DataFrame:
    """
    Compute lagged cross-correlation between imperfection indicators of two variables.
    The function computes the cross-correlation for lags from -max_lag to +max_lag, where negative lags indicate
    that col_x leads col_y, and positive lags indicate that col_y leads col_x.
    Order of col_x and col_y does not matter; however the order of the cross-correlation values will be flipped.

    The cross-correlation centres within each case: dx = x - mean_case(x) and
    dy = y - mean_case(y), where the case means run over the case's non-null values.
    gamma_xy(k) = sum(dx_t * dy_{t-k}) / n_pairs_k over within-case pairs (y shifted inside the
    case) where both values exist, gamma_xx(0) = sum(dx^2) / N_valid (same for y), and
    rho_xy(k) = gamma_xy(k) / sqrt(gamma_xx(0) * gamma_yy(0)). Centring within cases keeps
    differences between cases (for example cases that are missing more often overall, for both
    variables) from appearing as cross-correlation. If either series is constant overall or
    within every case, the result is NaN for all lags (with a message), not an error.

    Example:
    If col_x leads col_y by 2 time points, the cross-correlation at lag -2 will be positive.
    Meaning that if col_x is missing, col_y is likely to be missing 2 time points later.
    Or: At a positive lag, the cross-correlation indicates how likely col_y is to be missing after col_x is missing.

    Parameters:
        mask_df (pl.DataFrame): DataFrame with binary values indicating imperfection (1 for missing/noisy/indicated, 0 for present/normal/expected).
        col_x (str): First variable.
        col_y (str): Second variable.
        id_col (str): ID column.
        clock_no_col (str): Time ordering column.
        max_lag (int): Maximum lag (both positive and negative) to compute.
        save_path (str): Path to save the results CSV (optional).
        save_results (bool): Whether to save the results (default: True).

    Returns:
        pl.DataFrame: A DataFrame with columns "lag" and "crosscorr" containing the lag values and corresponding cross-correlation coefficients.
    """
    if max_lag < 1:
        raise ValueError("max_lag must be at least 1.")
    elif max_lag > mask_df.height:
        max_lag = mask_df.height - 1

    lags = np.arange(-max_lag, max_lag + 1)
    nan_result = pl.DataFrame(
        {"lag": lags, "crosscorr": [float("nan")] * len(lags)},
        schema={"lag": pl.Int64, "crosscorr": pl.Float64},
    )

    mask_df = mask_df.sort([id_col, clock_no_col])

    # Total variance 0: a series that is always or never indicated has no correlation.
    var_x, var_y = mask_df.select(pl.var(col_x), pl.var(col_y)).row(0)
    if not var_x or not var_y:
        constant = [c for c, v in ((col_x, var_x), (col_y, var_y)) if not v]
        pretty_printing.rich_info(
            f"Column(s) {', '.join(constant)} constant, cross-correlation is not defined; "
            "returning NaN."
        )
        return nan_result

    # Centre within each case (mean over the case's non-null values; nulls stay null).
    dx, dy = "_ccf_dx", "_ccf_dy"
    centred = mask_df.select(
        pl.col(id_col),
        (pl.col(col_x).cast(pl.Float64) - pl.col(col_x).cast(pl.Float64).mean().over(id_col)).alias(
            dx
        ),
        (pl.col(col_y).cast(pl.Float64) - pl.col(col_y).cast(pl.Float64).mean().over(id_col)).alias(
            dy
        ),
    )
    n_x = centred.select(pl.col(dx).is_not_null().sum()).item()
    n_y = centred.select(pl.col(dy).is_not_null().sum()).item()
    gamma0_x = centred.select((pl.col(dx) ** 2).sum()).item() / n_x if n_x else 0.0
    gamma0_y = centred.select((pl.col(dy) ** 2).sum()).item() / n_y if n_y else 0.0
    # Tolerance relative to the total variance guards against float noise in constant cases.
    tol_x = 1e-12 * max(var_x, 1e-300)
    tol_y = 1e-12 * max(var_y, 1e-300)
    if gamma0_x <= tol_x or gamma0_y <= tol_y:
        pretty_printing.rich_warning(
            f"Every case is constant for '{col_x}' or '{col_y}' (no variation within cases). "
            "Within-case cross-correlation is undefined; returning NaN."
        )
        return nan_result
    denom = float(np.sqrt(gamma0_x * gamma0_y))

    # gamma_xy(k) = sum(dx_t * dy_{t-k}) / n_pairs_k over within-case pairs where both exist.
    stats = centred.select(
        [
            pl.col(dx).mul(pl.col(dy).shift(int(lag)).over(id_col)).sum().alias(f"num_{lag}")
            for lag in lags
        ]
        + [
            (pl.col(dx).is_not_null() & pl.col(dy).shift(int(lag)).over(id_col).is_not_null())
            .sum()
            .alias(f"n_{lag}")
            for lag in lags
        ]
    ).row(0)
    nums, ns = stats[: len(lags)], stats[len(lags) :]
    crosscorrs = [(num / n / denom) if n else float("nan") for num, n in zip(nums, ns)]

    return pl.DataFrame(
        {"lag": lags, "crosscorr": crosscorrs},
        schema={"lag": pl.Int64, "crosscorr": pl.Float64},
    )


############################################################
#      CO-IMPERFECTION EXPLORATION AND VISUALIZATION        #
############################################################


def co_imperfection_heatmap(
    corr_matrix: pl.DataFrame,
    renderer: str | None = "browser",
    save_path: str | Path | None = None,
    save_results: bool = True,
    library: str = "plotly",
) -> "go.Figure | plt.Figure":
    """
    Visualizes the correlation matrix of imperfection using Plotly.

    Parameters:
        corr_matrix (pl.DataFrame): DataFrame containing the correlation matrix of imperfection extracted by `symmetric_correlation`.
        renderer (str): Renderer to use for displaying the plot. Default is "browser".
        save_path (str | Path | None): Path to save the figure. If None, the figure will not be saved.
        save_results (bool): Whether to save the figure to the specified path. Default is False.
        library (str): "plotly" or "matplotlib". Default is "plotly".

    Returns:
        figure: A Plotly or Matplotlib figure representing the heatmap of the correlation matrix of imperfection.
    """
    cols = corr_matrix.columns
    corr_matrix_values = corr_matrix.to_pandas().values
    text_labels = corr_matrix_values.round(4).astype(str)

    if library.lower() == "matplotlib":
        n = len(cols)
        size = max(6.0, 0.6 * n + 2)
        fig, ax = plt.subplots(figsize=(size, size))
        im = ax.imshow(corr_matrix_values, cmap="RdBu", vmin=-1, vmax=1)
        ax.set_xticks(range(n), labels=cols, rotation=45, ha="left")
        ax.set_yticks(range(n), labels=cols)
        ax.xaxis.tick_top()
        for i in range(n):
            for j in range(n):
                ax.text(
                    j, i, f"{corr_matrix_values[i, j]:.4f}", ha="center", va="center", fontsize=8
                )
        fig.colorbar(im, ax=ax, label="Phi coefficient (Φ)")
        ax.set_title("Imperfection Correlation Heatmap", pad=20)
        fig.tight_layout()
        if save_results and save_path:
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"Heatmap saved to {save_path}")
        if renderer:
            plt.show()
        plt.close(fig)
        return fig
    if library.lower() != "plotly":
        raise ValueError(f"Library '{library}' is not supported. Choose 'plotly' or 'matplotlib'.")

    fig = go.Figure(
        data=go.Heatmap(
            z=corr_matrix_values,
            x=cols,
            y=cols,
            text=text_labels,
            texttemplate="%{text}",
            colorscale="RdBu",
            zmin=-1,
            zmax=1,
            colorbar=dict(title="Phi coefficient (Φ)"),
        )
    )

    fig.update_layout(
        title="Imperfection Correlation Heatmap",
        xaxis=dict(side="top"),
        width=700,
        height=700,
        yaxis_autorange="reversed",  # So that the first row is at the top
        template="plotly_white",
    )

    if renderer:
        fig.show(renderer=renderer)

    if save_results and save_path:
        fig.write_image(save_path)
        print(f"Heatmap saved to {save_path}")

    return fig


def co_imperfection_dendogram(
    corr_matrix: pl.DataFrame,
    renderer: str | None = "browser",
    save_path: str | Path | None = None,
    save_results: bool = True,
    library: str = "plotly",
) -> "go.Figure | plt.Figure":
    """
    Visualizes the co-imperfection dendrogram using scipy and plotly.

    Parameters:
        corr_matrix (pl.DataFrame): DataFrame containing the correlation matrix of imperfection extracted by `symmetric_correlation`.
        renderer (str): Renderer to use for displaying the plot. Default is "browser".
        save_path (str | Path | None): Path to save the figure. If None, the figure will not be saved.
        save_results (bool): Whether to save the figure to the specified path. Default is False.
        library (str): "plotly" or "matplotlib". Default is "plotly".
    Returns:
        figure: A Plotly or Matplotlib figure of the dendrogram, or None if fewer than two
            variables have a varying imperfection indicator.
    """
    pd_corr_matrix = corr_matrix.to_pandas()

    # 0) A variable that is never (or always) imperfect has a constant mask, so its phi to
    #    every other variable is undefined (NaN). It cannot be placed in the hierarchy.
    values = pd_corr_matrix.values.astype(float)
    off_diag = values.copy()
    np.fill_diagonal(off_diag, np.nan)
    constant = [c for i, c in enumerate(pd_corr_matrix.columns) if np.all(np.isnan(off_diag[i]))]
    if constant:
        print(
            "Dendrogram: leaving out "
            + ", ".join(constant)
            + " (imperfection indicator is constant, correlation undefined)."
        )
        pd_corr_matrix = pd_corr_matrix.drop(
            index=pd_corr_matrix.index[[c in constant for c in pd_corr_matrix.columns]],
            columns=constant,
        )
    if len(pd_corr_matrix.columns) < 2:
        print("Dendrogram: fewer than two variables with varying imperfection, nothing to cluster.")
        return None

    # 1) Compute the raw distance matrix
    dist = 1.0 - pd_corr_matrix.values

    # 2) Force exact symmetry (average with its transpose)
    dist = (dist + dist.T) / 2.0

    # 3) Zero‐out the diagonal (distance to itself must be 0)
    np.fill_diagonal(dist, 0.0)

    # 4) Convert to “condensed” form and run linkage
    dist = np.nan_to_num(dist, nan=1.0)  # undefined pairs count as uncorrelated
    condensed = squareform(dist, checks=False)
    linkage = sch.linkage(condensed, method="average")

    if library.lower() == "matplotlib":
        fig, ax = plt.subplots(figsize=(max(6.0, 0.6 * len(pd_corr_matrix.columns) + 2), 5))
        sch.dendrogram(linkage, labels=pd_corr_matrix.columns.tolist(), orientation="top", ax=ax)
        ax.set_title("Dendrogram of Imperfection Patterns (1 – Pearson r)")
        ax.set_xlabel("Variable")
        ax.set_ylabel("Distance")
        fig.tight_layout()
        if save_results and save_path:
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"Dendrogram saved to {save_path}")
        if renderer:
            plt.show()
        plt.close(fig)
        return fig
    if library.lower() != "plotly":
        raise ValueError(f"Library '{library}' is not supported. Choose 'plotly' or 'matplotlib'.")

    # 5) Create the dendrogram
    fig = ff.create_dendrogram(
        pd_corr_matrix.values,
        orientation="bottom",
        labels=pd_corr_matrix.columns.tolist(),
        linkagefun=lambda x: linkage,
    )
    fig.update_layout(
        title="Dendrogram of Imperfection Patterns (1 – Pearson r)",
        xaxis_title="Variable",
        yaxis_title="Distance",
        template="plotly_white",
    )
    if renderer:
        fig.show(renderer=renderer)
    if save_results and save_path:
        fig.write_image(save_path)
        print(f"Dendrogram saved to {save_path}")

    return fig


if __name__ == "__main__":
    # Example usage
    # Create a sample DataFrame with imperfect values
    data = {
        "id": [1, 2, 3, 4],
        "A": [1, 2, None, 4],
        "B": [None, 2, 3, 4],
        "C": [1, None, None, 4],
        "D": [1, 2, 3, None],
    }
    df = pl.DataFrame(data)

    from imperfekt.analysis.utils import masking

    mask_df = masking.create_missingness_mask(df)

    cm = corr_matrix(mask_df)
    print(cm)
    co_imperfection_heatmap(cm)
    co_imperfection_dendogram(cm)

    chi2 = chi2_intervariable_imperfection_statistics(mask_df, "A", "B")
    print(chi2)

    # Example usage
    df = pl.DataFrame(
        {
            "id": ["b", "b", "b", "b", "b", "b"],
            "clock_no": [1, 2, 3, 4, 5, 6],
            "var1": [1.0, None, 2.0, None, 4.5, None],
            "var2": [None, 4.0, None, 5.0, None, 2.0],
        }
    )
    mask_df = df.select(
        pl.col("id"),
        pl.col("clock_no"),
        (pl.col("var1").is_null().cast(pl.Int8)).alias("var1"),
        (pl.col("var2").is_null().cast(pl.Int8)).alias("var2"),
    )
    print(mask_df)

    ccfs = lagged_cross_correlation(mask_df, "var1", "var2")
    print(ccfs)
