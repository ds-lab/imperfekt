"""Generate tests/data/case_metrics_v0.8.0.csv: per-aspect case metrics of the v0.8.0 code.

Run once with the pre-refactor code (``uv run python tests/data/make_case_metrics_snapshot.py``).
Output is the long format id | aspect | variable | metric | value.
Historical generator: it only runs on v0.8.0 code (it relies on ``case_metrics(stratify=...)``).
"""

from pathlib import Path

import polars as pl

from imperfekt import datasets
from imperfekt.analysis.imperfekt import Imperfekt

OUT = Path(__file__).parent / "case_metrics_v0.8.0.csv"


def _long(
    aspect: str, cm: pl.DataFrame, metric_cols: list[str], per_variable: bool
) -> pl.DataFrame:
    ids = ["id", "variable"] if per_variable else ["id"]
    long = cm.select([*ids, *metric_cols]).unpivot(
        metric_cols, index=ids, variable_name="metric", value_name="value"
    )
    if not per_variable:
        long = long.with_columns(pl.lit(None, dtype=pl.String).alias("variable"))
    return long.select(
        "id",
        pl.lit(aspect).alias("aspect"),
        "variable",
        "metric",
        pl.col("value").cast(pl.Float64),
    )


def main() -> None:
    df = datasets.mcar_df(n_cases=40, n_steps=(2, 40), p=0.3, irregular=True, seed=0)
    imp = Imperfekt(df, renderer=None, save_path=None)
    specs = [
        ("preliminary", imp.preliminary, {}, True),
        ("intravariable", imp.intravariable, {"stratify": False}, True),
        ("intervariable", imp.intervariable, {"stratify": False}, False),
        ("irregularity", imp.irregularity, {"stratify": False}, False),
    ]
    parts = []
    for aspect, obj, kwargs, per_variable in specs:
        obj.case_metrics(save_results=False, **kwargs)
        cm = obj.results.cm_case_metrics
        parts.append(_long(aspect, cm, type(obj).CASE_METRIC_COLS, per_variable))
    out = pl.concat(parts).sort("aspect", "id", "variable", "metric", nulls_last=True)
    out.write_csv(OUT)
    print(out.height, "rows written to", OUT)


if __name__ == "__main__":
    main()
