"""Generate tests/data/strata_v0.8.0.csv: strata and thresholds of the v0.8.0 code.

Historical generator: it only runs on the v0.8.0 code (``case_metrics(stratify=True)`` on the
four aspect classes), before ``stratify()`` replaced it. It is not meant to be re-run.

Output is one long table: aspect | variable | id | stratum | axis_x | axis_y | x | y.
``variable`` is null except for the per-variable intravariable stratification; the four
threshold columns repeat on every row of one stratification. The dataset is the one of the
case-metrics snapshot.
"""

from pathlib import Path

import polars as pl

from imperfekt import datasets
from imperfekt.analysis.imperfekt import Imperfekt

OUT = Path(__file__).parent / "strata_v0.8.0.csv"


def _part(cm: pl.DataFrame, aspect: str, stratum: str, prefix: str, variable: bool) -> pl.DataFrame:
    return cm.select(
        pl.lit(aspect).alias("aspect"),
        (pl.col("variable") if variable else pl.lit(None, dtype=pl.String)).alias("variable"),
        "id",
        pl.col(stratum).alias("stratum"),
        pl.col(f"{prefix}axis_x").alias("axis_x"),
        pl.col(f"{prefix}axis_y").alias("axis_y"),
        pl.col(f"{prefix}axis_x_median_threshold").alias("x"),
        pl.col(f"{prefix}axis_y_median_threshold").alias("y"),
    )


def main() -> None:
    df = datasets.mcar_df(n_cases=40, n_steps=(2, 40), p=0.3, irregular=True, seed=0)
    imp = Imperfekt(df, renderer=None, save_path=None)
    parts = []
    for obj in (imp.intravariable, imp.intervariable, imp.irregularity):
        obj.case_metrics(stratify=True, save_results=False)
    intra = imp.intravariable.results.cm_case_metrics
    parts.append(_part(intra, "intravariable", "imperfection_stratum", "", True))
    parts.append(_part(intra, "cross_variable", "cross_variable_stratum", "cv_", False).unique())
    inter = imp.intervariable.results.cm_case_metrics
    parts.append(_part(inter, "intervariable", "intervariable_stratum", "", False))
    irr = imp.irregularity.results.cm_case_metrics
    parts.append(_part(irr, "irregularity", "irregularity_stratum", "", False))
    out = pl.concat(parts).sort("aspect", "variable", "id", nulls_last=True)
    out.write_csv(OUT)
    print(out.height, "rows written to", OUT)


if __name__ == "__main__":
    main()
