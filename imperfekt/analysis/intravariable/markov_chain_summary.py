from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import polars as pl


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

    The matrix is pooled over cases, every case weighted equally: each transition of a case
    counts 1 / (the case's number of transitions), so a case with 200 slots weighs as much
    as one with 3. Rows are then normalized. The counts are the raw, unweighted ones, and the
    steady state is computed from the weighted matrix.

    Parameters:
        mask_df (pl.DataFrame): DataFrame with a mask indicating imperfect values (1=missing/noisy/indicated, 0=observed/normal).
        col (str): Column to analyze.
        id_col (str): ID column.
        clock_no_col (str): Time ordering column.
        save_path (str, optional): Path to save the results. If None, results are not saved.

    Returns:
        dict: A dictionary containing:
            - transition_matrix: Transition probabilities between states (case-weighted).
                Transition Matrix (rows: from, cols: to):
                    [[0.95 0.05]
                    [0.20 0.80]]
                    0.95: If a value is observed, there’s a 95% chance the next value is also observed.
                    0.05: If a value is observed, there’s a 5% chance the next value is imperfect.
                    0.20: If a value is imperfect, there’s a 20% chance the next value is observed.
                    0.80: If a value is imperfect, there’s an 80% chance the next value is also imperfect.
            - transition_counts: Raw (unweighted) counts of transitions between states.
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
    weighted_counts = np.zeros((2, 2))
    per_case = transitions_df.group_by(id_col, "current_state", "next_state").agg(
        pl.len().alias("n")
    )
    per_case = per_case.with_columns((pl.col("n") / pl.col("n").sum().over(id_col)).alias("weight"))
    for cur, nxt, n, weight in per_case.select(
        "current_state", "next_state", "n", "weight"
    ).iter_rows():
        transition_counts[int(cur), int(nxt)] += n
        weighted_counts[int(cur), int(nxt)] += weight

    # Normalize rows -> transition probabilities. A state without outgoing transitions has no
    # defined probabilities (NaN, not 0).
    row_sums = weighted_counts.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        transition_matrix = np.where(row_sums > 0, weighted_counts / row_sums, np.nan)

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
