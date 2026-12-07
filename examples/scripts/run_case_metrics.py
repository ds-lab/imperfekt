# %%
"""
Case metrics and imperfection strata
====================================
``imperfekt.case_metrics`` computes the case-level metrics of all aspects as one long table
(id | aspect | variable | metric | value). ``imperfekt.stratify`` then assigns each case to
one of five imperfection strata (Q_complete / Q_alpha / Q_beta / Q_gamma / Q_delta) using
the least-correlated pair of metrics as axes, median-bisected.

Demonstrated:
  1. Irregularity   — temporal observation spacing
  2. Intravariable  — per-variable missingness pattern (one stratum per case x variable)
  3. Intervariable  — cross-variable co-missingness structure
  4. Cross-variable — one metric measured on two variables (one stratum per case)
  5. Fit on a training cohort, apply to a held-out cohort

Replace the synthetic dataset block with your own data load and adjust
SAVE_RESULTS_PATH as needed.
"""

from datetime import datetime, timedelta
from pathlib import Path

import polars as pl

from imperfekt import case_metrics, stratify

pl.Config.set_tbl_cols(20)
pl.Config.set_tbl_rows(30)

SAVE_RESULTS_PATH = Path("results/case_metrics")
SAVE_RESULTS = True

# %%
##############################
#       SYNTHETIC DATA       #
##############################
# 20 cases, 40 observations each. Missingness and observation spacing are
# deliberately varied so that all four quadrants are populated.
#
# Replace this block with:
#   vitals_df = pl.read_parquet(data_path / "vitals.parquet")
#   cols = VITALS.PARAMS

rng_state = 42
import random

random.seed(rng_state)

N_CASES = 20
N_OBS = 40
base_time = datetime(2023, 1, 1, 0, 0, 0)

rows = []
for case_id in range(N_CASES):
    # Vary inter-observation spacing: regular, bursty, or random
    pattern = case_id % 4
    t = base_time + timedelta(hours=case_id * 2)
    for i in range(N_OBS):
        if pattern == 0:  # regular ~60s spacing
            gap = 60
        elif pattern == 1:  # bursty: alternating short/long
            gap = 10 if i % 5 != 0 else 300
        elif pattern == 2:  # random uniform
            gap = random.randint(30, 180)
        else:  # sparse, wide gaps
            gap = random.randint(120, 600)
        t += timedelta(seconds=gap)

        # missingness: cases 0-9 low, 10-19 high; some bursty
        missing_prob = 0.05 if case_id < 10 else 0.30
        if case_id >= 15 and 10 <= i <= 15:
            missing_prob = 0.90  # concentrated gap burst

        hr = None if random.random() < missing_prob else float(70 + random.randint(-15, 15))
        bp = None if random.random() < missing_prob * 0.7 else float(120 + random.randint(-20, 20))
        rows.append((str(case_id), t, hr, bp, i))

vitals_df = pl.DataFrame(
    rows,
    schema=["id", "clock", "heartrate", "blood_pressure", "clock_no"],
    orient="row",
)
cols = ["heartrate", "blood_pressure"]

print(f"Dataset: {vitals_df['id'].n_unique()} cases, {vitals_df.height} rows")
print(vitals_df.head(5))

# %%
##############################
#       CASE METRICS         #
##############################
# One long table for the cohort; preliminary (observed values) is not needed here.
cm = case_metrics(vitals_df, cols=cols, include_observed_values=False)
print(cm.head(10))

if SAVE_RESULTS:
    SAVE_RESULTS_PATH.mkdir(parents=True, exist_ok=True)
    cm.write_csv(SAVE_RESULTS_PATH / "case_metrics.csv")


def prevalence(labels: pl.DataFrame) -> pl.DataFrame:
    """Share of cases per stratum."""
    return (
        labels.filter(pl.col("stratum").is_not_null())
        .group_by("stratum")
        .agg(pl.len().alias("n"))
        .with_columns((pl.col("n") / labels.height * 100).round(1).alias("pct"))
        .sort("stratum")
    )


# %%
##############################
# 1. IRREGULARITY            #
##############################
labels, thresholds = stratify(cm, "irregularity")
print("\n=== Irregularity: fitted axes and medians ===")
print(thresholds)
print(prevalence(labels))

# %%
##############################
# 2. INTRAVARIABLE           #
##############################
# Axes are selected per variable, so stratify() is called once per variable.
for var in cols:
    labels, thresholds = stratify(cm, "intravariable", variable=var)
    print(f"\n=== Intravariable: {var} ({thresholds['axis_x']} x {thresholds['axis_y']}) ===")
    print(prevalence(labels))

# %%
##############################
# 3. INTERVARIABLE           #
##############################
labels, thresholds = stratify(cm, "intervariable")
print("\n=== Intervariable: fitted axes and medians ===")
print(thresholds)
print(prevalence(labels))

# %%
##############################
# 4. CROSS-VARIABLE          #
##############################
# The same metric on two different variables, e.g. heartrate_gap_entropy x blood_pressure_gap_entropy.
labels, thresholds = stratify(cm, "cross_variable")
print("\n=== Cross-variable: fitted axes and medians ===")
print(thresholds)
print(prevalence(labels))

# %%
##############################
# 5. FIT THEN APPLY          #
##############################
# Fit the thresholds on a training cohort and apply them unchanged to held-out cases, so the
# labels are comparable and nothing of the test cases leaks into the fit.
ids = sorted(cm["id"].unique().to_list())
split = int(0.8 * len(ids))
cm_train = cm.filter(pl.col("id").is_in(ids[:split]))
cm_test = cm.filter(pl.col("id").is_in(ids[split:]))

_, fitted = stratify(cm_train, "irregularity")
test_labels, _ = stratify(cm_test, "irregularity", thresholds=fitted)
print("\n=== Irregularity: held-out cases labelled with the training thresholds ===")
print(test_labels)
