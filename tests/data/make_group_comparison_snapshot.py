"""Generate tests/data/group_comparison_v0.8.0_{descriptives,results,posthoc}.csv.

Historical generator: it only runs on the v0.8.0 code (old metrics-mode ``run_grouped_analysis``
that built one ``Imperfekt`` per group). It is not meant to be re-run.

Dataset and grouping (see ``grouped_dataset``): the case-metrics dataset
``mcar_df(n_cases=40, n_steps=(2, 40), p=0.3, irregular=True, seed=0)``. Cases are assigned to
groups g0, g1, g2 by case index modulo 3. To make the omnibus tests significant (so posthoc rows
exist), every second row of "heartrate" is additionally nulled in g1 and every row of "heartrate"
whose row index is not divisible by 3 in g2, so the missingness rate differs per group.

The only places where the old per-group path and the new cohort path may legitimately differ are
cases without any observation occasion and columns that are entirely null within a group; the
dataset avoids both (asserted below).
"""

from pathlib import Path

import polars as pl

from imperfekt import datasets
from imperfekt.analysis.imperfekt import Imperfekt

DATA = Path(__file__).parent
N_BOOTSTRAP = 200
COLS = ["heartrate", "resprate", "o2sat", "sbp"]


def grouped_dataset() -> pl.DataFrame:
    df = datasets.mcar_df(n_cases=40, n_steps=(2, 40), p=0.3, irregular=True, seed=0)
    ids = sorted(df["id"].unique().to_list())
    group_of = {i: f"g{k % 3}" for k, i in enumerate(ids)}
    row = pl.int_range(pl.len()).over("id")
    df = df.with_columns(
        pl.col("id").replace_strict(group_of).alias("group"),
        row.alias("_row"),
    ).with_columns(
        pl.when(
            ((pl.col("group") == "g1") & (pl.col("_row") % 2 == 0))
            | ((pl.col("group") == "g2") & (pl.col("_row") % 3 != 0))
        )
        .then(None)
        .otherwise(pl.col("heartrate"))
        .alias("heartrate")
    )
    return df.drop("_row")


def check_dataset(df: pl.DataFrame) -> None:
    occasions = df.filter(pl.any_horizontal(pl.col(c).is_not_null() for c in COLS))
    assert occasions["id"].n_unique() == df["id"].n_unique(), "case without any occasion"
    for g, part in df.group_by("group"):
        assert all(part[c].null_count() < part.height for c in COLS), f"all-null column in {g}"


def main() -> None:
    df = grouped_dataset()
    check_dataset(df)
    imp = Imperfekt(df, cols=COLS, renderer=None, save_path=None)
    imp.run_grouped_analysis(
        annotation_col="group", save_results=False, n_bootstrap=N_BOOTSTRAP, analysis_mode="metrics"
    )
    frames = {
        "descriptives": imp.group_comparison_descriptives,
        "results": imp.group_comparison_results,
        "posthoc": imp.group_comparison_posthoc,
    }
    for name, frame in frames.items():
        frame.write_csv(DATA / f"group_comparison_v0.8.0_{name}.csv")
        print(name, frame.height, "rows;", frame.columns)


if __name__ == "__main__":
    main()
