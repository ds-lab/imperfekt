# %%
from datetime import timedelta
from pathlib import Path

import numpy as np
import polars as pl

from imperfekt import datasets
from imperfekt.analysis.imperfekt import Imperfekt

pl.Config.set_tbl_cols(25)
pl.Config.set_tbl_rows(24)
SAVE_RESULTS_PATH = Path(__file__).resolve().parent / "results" / "imperfekt_analysis"
if not SAVE_RESULTS_PATH.exists():
    SAVE_RESULTS_PATH.mkdir(parents=True, exist_ok=True)
RENDERER = None
SAVE_RESULTS = True
CHEAP_MODE = True
# Synthetic MAR data: 60 cases of unequal length, 5-minute sampling
vitals_df = datasets.mar_df(n_cases=60, n_steps=(24, 72), seed=0)
cols = [c for c in vitals_df.columns if c not in ("id", "clock")]
print(vitals_df.height)
print(f"Unique IDs: {vitals_df.select(pl.col('id').n_unique()).item()}")

imp = Imperfekt(
    df=vitals_df,
    id_col="id",
    clock_col="clock",
    cols=cols,
    save_path=SAVE_RESULTS_PATH,
    plot_library="matplotlib",
    renderer=RENDERER,
)

# %% Run the main analysis
imp.run(save_results=SAVE_RESULTS, cheap_mode=CHEAP_MODE)
# %%
# Run the grouped analysis
# analysis_mode="full" runs the analysis for each unique value in the 'group' column.
# e.g., Results for the 'X' group will be in './analysis_results/X/'.
# The default analysis_mode="metrics" instead computes the case metrics once and compares groups.
rng = np.random.default_rng(0)
ids = vitals_df["id"].unique(maintain_order=True)
group_df = pl.DataFrame({"id": ids, "group": rng.choice(["A", "B", "C"], size=ids.len())})
imp.run_grouped_analysis(
    annotation_df=group_df,
    annotation_col="group",
    save_results=SAVE_RESULTS,
    analysis_mode="full",
    addition_to_title="Group",
    cheap_mode=CHEAP_MODE,  # Cheap mode only performs a subset of the full analysis which includes basic statistics and correlation analyses
)
# %% Run event-based analysis, here: one synthetic event per case (at its median clock)
# DF will be split into windows around each event occurrence
events_df = (
    vitals_df.group_by("id")
    .agg(pl.col("clock").median())
    .with_columns(pl.lit("synthetic_event").alias("event_name"))
)

event_list = ["synthetic_event"]

imp.run_event_based_analysis(
    events_df=events_df,
    event_name_col="event_name",
    included_event_names=event_list,
    window_size=timedelta(minutes=10),  # 5-minute sampling: marks about 5 rows per event
    window_location="both",  # is ignored if window_size=0, result: exact event time only
    remove_ids_without_events=True,
    save_results=False,
)
# Case-weighted comparison of imperfection in event vs. non-event rows
print(imp.event_comparison)
