from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import polars as pl

from imperfekt.analysis.utils import pretty_printing


def markov_chain_summary(
    mask_df: pl.DataFrame,
    col: str,
    id_col: str = "id",
    clock_no_col: str = "clock_no",
    labels: list = ["Observed", "Imperfect"],
    save_path: str | Path | None = None,
    save_results: bool = True,
) -> dict:
    """
    Summarize the imperfection pattern of a variable as a two-state Markov chain.
    Example:
    Computes the transition probabilities between observed and imperfect values
    in a time-ordered sequence for each ID, and returns the transition matrix,
    transition counts, steady-state distribution, and labels for the states.

    Parameters:
        mask_df (pl.DataFrame): DataFrame with a mask indicating imperfect values (1=missing/noisy/indicated, 0=observed/normal).
        col (str): Column to analyze.
        id_col (str): ID column.
        clock_no_col (str): Time ordering column.
        save_path (str, optional): Path to save the results. If None, results are not saved.

    Returns:
        dict: A dictionary containing:
            - transition_matrix: Transition probabilities between states.
                Transition Matrix (rows: from, cols: to):
                    [[0.95 0.05]
                    [0.20 0.80]]
                    0.95: If a value is observed, there’s a 95% chance the next value is also observed.
                    0.05: If a value is observed, there’s a 5% chance the next value is imperfect.
                    0.20: If a value is imperfect, there’s a 20% chance the next value is observed.
                    0.80: If a value is imperfect, there’s an 80% chance the next value is also imperfect.
            - transition_counts: Counts of transitions between states.
            - steady_state: Steady-state distribution of the Markov chain.
                Steady-state probabilities (Observed, Imperfect):
                    [0.85, 0.15]
                    0.85: Over the long run, 85% of values are observed.
                    0.15: 15% of values are imperfect.
            - labels: Labels for the states (e.g., "Observed", "Imperfect").
    """
    # Create current and next state columns
    transitions_df = (
        mask_df.sort(id_col, clock_no_col)
        .with_columns(
            current_state=pl.col(col),
        )
        .with_columns(
            next_state=pl.col("current_state").shift(-1).over(id_col),
        )
        .filter(pl.col("next_state").is_not_null())
    )

    # Always build the 2x2 count matrix over the states {0, 1}; states that never occur
    # (e.g. a column that is never missing) stay 0.
    transition_counts = np.zeros((2, 2), dtype=int)
    for cur, nxt, n in (
        transitions_df.group_by("current_state", "next_state").agg(pl.len().alias("n")).iter_rows()
    ):
        transition_counts[int(cur), int(nxt)] = n

    # Normalize rows -> transition probabilities. A state without outgoing transitions has no
    # defined probabilities (NaN, not 0).
    row_sums = transition_counts.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        transition_matrix = np.where(row_sums > 0, transition_counts / row_sums, np.nan)

    # Calculate steady-state distribution (undefined if any row is undefined)
    if np.isnan(transition_matrix).any():
        steady_state = np.full(2, np.nan)
    else:
        try:
            eigvals, eigvecs = np.linalg.eig(transition_matrix.T)
            idx = np.isclose(eigvals, 1)
            if not idx.any():
                steady_state = np.full(2, np.nan)
            else:
                v = np.real(eigvecs[:, idx][:, 0])
                steady_state = v / v.sum()
        except np.linalg.LinAlgError:
            steady_state = np.full(2, np.nan)

    # Ensure the save_path directory exists
    if save_path and save_results:
        with open(save_path, "w") as f:
            f.write("Transition Matrix:\n")
            np.savetxt(f, transition_matrix, fmt="%.3f", delimiter=", ")
            f.write("\nTransition Counts:\n")
            np.savetxt(f, transition_counts, fmt="%d", delimiter=", ")
            f.write("\nSteady State Distribution:\n")
            np.savetxt(f, steady_state.reshape(1, -1), fmt="%.3f", delimiter=", ")

    return {
        "transition_matrix": transition_matrix,
        "transition_counts": transition_counts,
        "steady_state": steady_state,
        "labels": labels,
    }


def compute_case_markov_p11(
    mask_df: pl.DataFrame,
    cols: list,
    id_col: str = "id",
    clock_no_col: str = "clock_no",
    min_observations: int = 10,
) -> pl.DataFrame:
    """
    Compute per-case, per-variable Markov persistence probability P(1→1).

    P(1→1) is the probability that imperfection at time t is followed by
    imperfection at t+1. High values indicate clustered / persistent imperfection;
    low values indicate isolated, scattered imperfect observations.

    Cases with fewer than min_observations observations receive null.

    Parameters:
        mask_df (pl.DataFrame): Binary mask (1=imperfect, 0=observed) with columns
                                [id_col, clock_no_col, ...variable cols...].
        cols (list): Variable columns to compute P(1→1) for.
        id_col (str): Case identifier column.
        clock_no_col (str): Integer time-ordering column.
        min_observations (int): Minimum observations per case for a valid estimate.

    Returns:
        pl.DataFrame: One row per (id_col, variable) with columns:
            id_col, variable, mc_p11 (float in [0, 1] or null).
    """
    long = (
        mask_df.sort([id_col, clock_no_col])
        .unpivot(
            index=[id_col, clock_no_col],
            on=cols,
            variable_name="variable",
            value_name="state",
        )
        .with_columns(
            pl.col("state")
            .shift(-1)
            .over([id_col, "variable"])
            .alias("next_state")  # get next state for case x variable
        )
        .filter(pl.col("next_state").is_not_null())
    )

    obs_counts = (
        mask_df.group_by(id_col).agg(
            pl.len().alias("_n_obs")
        )  # necessary to later check if we have enough observations to compute a valid P(1→1)
    )

    # obs_count should be greater min_observations for all cases, otherwise abort here
    if obs_counts.select(pl.col("_n_obs").min()).item() < min_observations:
        pretty_printing.rich_warning(
            f"⚠️ All cases have fewer than {min_observations} observations. Cannot compute valid P(1→1) estimates. Returning empty DataFrame."
        )
        id_dtype = mask_df.schema[id_col]
        return pl.DataFrame(
            {id_col: [], "variable": [], "mc_p11": []},
            schema={id_col: id_dtype, "variable": pl.String, "mc_p11": pl.Float64},
        )

    transitions_11 = (
        long.filter((pl.col("state") == 1) & (pl.col("next_state") == 1))  # both indicated
        .group_by([id_col, "variable"])
        .agg(
            pl.len().alias("_n11")
        )  # rows where we have an indicated value at time t followed by an indicated value at t+1
    )

    transitions_1x = (
        long.filter(pl.col("state") == 1)
        .group_by([id_col, "variable"])
        .agg(
            pl.len().alias("_n1x")
        )  # rows where we have an indicated value at time t, regardless of next state
    )

    all_pairs = (
        mask_df.select(id_col)
        .unique()
        .join(pl.DataFrame({"variable": cols}), how="cross")
        .sort(
            [id_col, "variable"]
        )  # ensure all (id, variable) pairs are present, even those with no transitions
    )

    result = (
        all_pairs.join(obs_counts, on=id_col, how="left")
        .join(transitions_1x, on=[id_col, "variable"], how="left")
        .join(transitions_11, on=[id_col, "variable"], how="left")
        .with_columns(
            pl.when(pl.col("_n_obs").ge(min_observations) & pl.col("_n1x").gt(0))
            .then(pl.col("_n11").fill_null(0).cast(pl.Float64) / pl.col("_n1x").cast(pl.Float64))
            .otherwise(None)  #
            .alias("mc_p11")
        )
        .select([id_col, "variable", "mc_p11"])
        .sort([id_col, "variable"])
    )

    return result


def plot_markov_heatmap(
    probs,
    labels,
    title="Markov Chain Transition Matrix",
    renderer="browser",
    save_path: str | Path | None = None,
    save_results: bool = True,
    library: str = "plotly",
) -> "go.Figure | plt.Figure":
    """
    Plot a Markov chain transition matrix as a heatmap.

    Parameters:
        probs (np.ndarray): Transition matrix.
        labels (list): Labels for the states.
        title (str): Title of the heatmap.
        renderer (str): Renderer for Plotly (e.g., "browser", "notebook").
        save_path (str, optional): Path to save the heatmap image. If None, the image is not saved.
        save_results (bool): Whether to save the figure. Defaults to False.
        library (str): "plotly" or "matplotlib". Default is "plotly".

    Returns:
        None: Displays the heatmap.
    """
    if save_results and save_path:
        save_path = Path(save_path) if not isinstance(save_path, Path) else save_path
        if not save_path.suffix == ".png":
            save_path = save_path.with_suffix(".png")

    if library.lower() == "matplotlib":
        probs_arr = np.asarray(probs, dtype=float)
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(probs_arr, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(labels)), labels=labels)
        ax.set_yticks(range(len(labels)), labels=labels)
        for i in range(probs_arr.shape[0]):
            for j in range(probs_arr.shape[1]):
                v = probs_arr[i, j]
                ax.text(
                    j,
                    i,
                    f"{v:.3f}",
                    ha="center",
                    va="center",
                    color="white" if v > 0.5 else "black",
                )
        fig.colorbar(im, ax=ax)
        ax.set_title(title)
        ax.set_xlabel("To State")
        ax.set_ylabel("From State")
        fig.tight_layout()
        if save_results and save_path:
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"Markov heatmap saved to {save_path}")
        if renderer:
            plt.show()
        plt.close(fig)
        return fig
    if library.lower() != "plotly":
        raise ValueError(f"Library '{library}' is not supported. Choose 'plotly' or 'matplotlib'.")

    fig = go.Figure(
        data=go.Heatmap(
            z=probs,
            x=labels,
            y=labels,
            colorscale="Blues",
            zmin=0,
            zmax=1,
            text=[[f"{v:.3f}" for v in row] for row in probs],
            texttemplate="%{text}",
        )
    )
    fig.update_layout(title=title, xaxis_title="To State", yaxis_title="From State")

    if renderer:
        fig.show(renderer=renderer)

    if save_results and save_path:
        fig.write_image(save_path)
        print(f"Markov heatmap saved to {save_path}")

    return fig


if __name__ == "__main__":
    # Example usage
    data = {
        "id": [
            "a",
            "a",
            "a",
            "a",
            "a",
            "a",
            "a",
            "a",
            "b",
            "b",
            "b",
            "b",
            "b",
            "b",
            "b",
            "b",
        ],
        "clock_no": [1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7, 8],
        "clock": [1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7, 8],
        "vital": [
            None,
            2.0,
            None,
            4.0,
            None,
            4.0,
            None,
            5.0,
            None,
            None,
            4.0,
            None,
            None,
            4.0,
            None,
            None,
        ],
    }
    df = pl.DataFrame(data)
    mask_df = df.with_columns(vital=pl.col("vital").is_null().cast(pl.Int8).alias("vital"))

    result = markov_chain_summary(mask_df, col="vital")
    print("Transition Matrix:\n", result["transition_matrix"])
    print("Steady State Distribution:\n", result["steady_state"])
    print("Labels:", result["labels"])
