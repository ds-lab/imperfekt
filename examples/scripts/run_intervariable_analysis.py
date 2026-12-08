# %%
from pathlib import Path

import polars as pl

from imperfekt import datasets
from imperfekt.analysis.intervariable import intervariable

pl.Config.set_tbl_cols(25)
SAVE_RESULTS_PATH = Path(__file__).resolve().parent / "results" / "intervariable"
RENDERER = None
SAVE_RESULTS = True

# Synthetic MAR data: 60 cases of unequal length
vitals_df = datasets.mar_df(n_cases=60, n_steps=(24, 72), seed=0)
cols = [c for c in vitals_df.columns if c not in ("id", "clock")]
print(vitals_df.sample(5))

intervariable = intervariable.Intervariable(
    df=vitals_df,
    id_col="id",
    clock_col="clock",
    cols=cols,
    save_path=SAVE_RESULTS_PATH,
    renderer=RENDERER,
)
# %%
##############################
#       ROW COMPLETENESS     #
##############################
intervariable = intervariable.row_statistics(save_results=SAVE_RESULTS, analyze_all_null_rows=True)
# %%
##############################
#       CO-imperfection       #
##############################
intervariable = intervariable.symmetric_correlation(
    save_results=SAVE_RESULTS, dendrogram=False, heatmap=True
)
intervariable = intervariable.symmetric_lagged_cross_correlation(
    save_results=SAVE_RESULTS, max_lag=10
)

# %%
##############################
#    ASYMMETRIC ANALYSIS     #
##############################
# Is imperfection in variable X associated with observed values of variables Y, Z, etc.?
# Little's MCAR test for imperfection association across variables
intervariable = intervariable.mcar_test(save_results=SAVE_RESULTS)
intervariable = intervariable.mar_mnar_test(save_results=SAVE_RESULTS)
# %%
# Conditional distribution of a column based on the observations of another column
intervariable = intervariable.asymmetric_correlation(save_results=SAVE_RESULTS)
intervariable = intervariable.asymmetric_lagged_cross_correlation(
    save_results=SAVE_RESULTS, max_lag=10
)
# %%
##############################
#           MASKING          #
##############################
# intervariable.visualize_missingness(save_results=SAVE_RESULTS)
# %%
intervariable.generate_html_report()
