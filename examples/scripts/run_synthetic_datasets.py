# %%
"""
Synthetic Datasets: what does imperfekt report for each missingness pattern?
============================================================================
Runs the full imperfekt analysis on each example dataset in ``imperfekt.datasets``,
where the missingness mechanism is known, and prints a side-by-side comparison of the
case-level metrics. Use it to see what each metric responds to before looking at
real data.

  mcar_df        values missing independently at random (reference pattern)
  mar_df         missingness depends on another, fully observed variable (heartrate)
  mnar_df        missingness depends on the missing value itself (high values go missing)
  sequential_df  each variable drops out in contiguous runs
  block_df       all variables drop out together (co-missingness)
  time_trend_df  missingness increases over each case's stay (back-loaded)

Results (CSVs, plots, HTML reports) are written to SAVE_RESULTS_PATH/<dataset>.
"""

from pathlib import Path

import polars as pl

from imperfekt import Imperfekt, datasets

pl.Config.set_tbl_cols(20)
pl.Config.set_tbl_width_chars(200)
pl.Config.set_float_precision(3)

SAVE_RESULTS_PATH = Path("results/synthetic_datasets")
RENDERER = None  # set to "notebook_connected" or "browser" for plots
RUN_FULL_ANALYSIS = True  # False: compute only the case metrics (much faster)
GENERATE_HTML = True

DATASETS = {
    "mcar": datasets.mcar_df,
    "mar": datasets.mar_df,
    "mnar": datasets.mnar_df,
    "sequential": datasets.sequential_df,
    "block": datasets.block_df,
    "time_trend": datasets.time_trend_df,
}

# %%
####################################
# 1. RUN IMPERFEKT ON EACH DATASET #
####################################
analyzers = {}
for name, make_df in DATASETS.items():
    df = make_df(n_cases=100, seed=0)
    analyzer = Imperfekt(
        df=df,
        id_col="id",
        clock_col="clock",
        save_path=SAVE_RESULTS_PATH / name,
        renderer=RENDERER,
        # The example data sits on its real 5-minute sampling schedule, so an all-null row
        # is information (block dropouts), not a resampling artefact.
        intervariable_rows="all",
    )
    if RUN_FULL_ANALYSIS:
        analyzer.run(save_results=True, generate_html=GENERATE_HTML, addition_to_title=f"({name})")
    # Bin width matches the 5-minute sampling interval of the example data.
    analyzer.intravariable.case_metrics(bin_resolution_seconds=300.0, save_results=True)
    analyzer.intervariable.case_metrics(save_results=True)
    analyzers[name] = analyzer

# %%
####################################
# 2. COMPARE CASE METRICS          #
####################################
# Median over cases (and variables, for the intravariable metrics). Each row is one
# missingness pattern; read down a column to see which pattern moves that metric.
rows = []
for name, analyzer in analyzers.items():
    intra = analyzer.intravariable.results.cm_case_metrics
    inter = analyzer.intervariable.results.cm_case_metrics
    rows.append(
        {
            "dataset": name,
            **{c: intra[c].median() for c in analyzer.intravariable.CASE_METRIC_COLS},
            **{c: inter[c].median() for c in analyzer.intervariable.CASE_METRIC_COLS},
        }
    )
comparison = pl.DataFrame(rows)

print("\n=== Median case metrics per missingness pattern ===")
print(comparison)

# What to look for:
#   indicated_centroid  ~0.5 everywhere except time_trend (back-loaded, > 0.5)
#   gap_entropy         0 for sequential and block: every gap has the same length
#   co_concentration    100 for block: when anything is missing, everything is
#   max_pair_overlap    1 for block: variables always drop out together
#   pattern_entropy     0 for block: only one co-missingness pattern occurs

# %%
####################################
# 3. MAR vs MNAR: WHAT THE MASK HIDES
####################################
# MAR and MNAR can look alike in the case metrics; the difference is in the values.
# With return_complete=True the generators also return the fully observed data.
for name in ("mar", "mnar"):
    observed, complete = DATASETS[name](n_cases=100, seed=0, return_complete=True)
    bias = {v: observed[v].mean() - complete[v].mean() for v in ["heartrate", "sbp"]}
    print(f"{name}: observed mean - true mean = {bias}")
# mnar: the observed means are biased downward, because high values are the ones missing.
# mar: heartrate is fully observed (it is the driver). The other means stay unbiased here
#      because the simulated vitals are independent of heartrate; the dependence is between
#      missingness and heartrate instead, which is what the MAR/MNAR test looks for.

# %%
