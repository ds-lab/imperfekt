"""
Example datasets with known imperfection patterns, ready to pass to ``Imperfekt``.

    from imperfekt import Imperfekt, datasets

    df = datasets.mcar_df(n_cases=100, p=0.2)
    analyzer = Imperfekt(df, id_col="id", clock_col="clock", save_path="results/mcar")
    analyzer.run()
"""

from imperfekt.datasets.synthetic import (
    block_df,
    mar_df,
    mcar_df,
    mnar_df,
    sequential_df,
    time_trend_df,
)

__all__ = [
    "block_df",
    "mar_df",
    "mcar_df",
    "mnar_df",
    "sequential_df",
    "time_trend_df",
]
