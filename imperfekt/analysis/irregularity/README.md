# Irregularity Analysis Module

This module provides a suite of analyses for quantifying the **irregularity of the observation time grid** in panel data. Irregularity refers to unevenness in the spacing of observations across time — entities may be observed densely, sparsely, or in bursts, and this structure is meaningful independently of any variable-level imperfection.

---

## Table of Contents

1. [Overview](#overview)
2. [Dependencies](#dependencies)
3. [Class Structure](#class-structure)
4. [Analysis Methods](#analysis-methods)
   - [Interval Statistics](#1-interval-statistics-interval_statistics)
   - [Burstiness](#2-burstiness-burstiness)
   - [Interval Autocorrelation](#3-interval-autocorrelation-interval_autocorrelation)
   - [Case-Level Irregularity Metrics](#4-case-level-irregularity-metrics-case_metrics)
5. [Usage Example](#usage-example)
6. [References](#references)

---

## Overview

The `Irregularity` class analyzes the structure of the **inter-observation interval** (delta_t): the time between consecutive observations for each case.

An observation is a row with at least one non-null value in `cols` (default: every column except `id_col` and `clock_col`). All-null rows, such as the empty steps of data resampled onto a regular grid, are not observations and are skipped before the intervals are computed. On raw, irregular data there are no such rows. A case needs at least two observations to have an interval.

It addresses questions such as:

- How variable is the spacing between observations, per case?
- Is there a dominant observation rhythm per case, and how closely does the case adhere to it?
- Do observations cluster in bursts (dense periods followed by long gaps)?
- Are successive gaps correlated — does a long gap tend to be followed by another long gap?
- How can individual entities be ranked and stratified by their overall irregularity?

The clock column (`clock_col`) may be a `Datetime` column or a numeric column (integer/float representing seconds). All interval computations produce a `Float64` `interval_seconds` column regardless of input type.

---

## Class Structure

```
Irregularity
├── Parameters (constructor)
│   ├── df: pl.DataFrame              # Input data
│   ├── id_col: str                   # Case identifier column (default: "id")
│   ├── clock_col: str                # Time/clock column — Datetime or numeric seconds (default: "clock")
│   ├── clock_no_col: str             # Integer time-ordering column, generated if missing (default: "clock_no")
│   ├── cols: list | None             # Value columns that define an observation (default: all except id/clock/clock_no)
│   ├── save_path: Path               # Output directory (optional)
│   ├── plot_library: str             # "matplotlib" or "plotly" (default: "matplotlib")
│   └── renderer: str                 # Plotly renderer (default: "notebook_connected")
│
├── Methods
│   ├── interval_statistics()         # CV violin plot of the per-case interval CV
│   ├── burstiness()                  # Burstiness coefficient per case (not part of run())
│   ├── interval_autocorrelation()    # Autocorrelation of the interval sequence
│   ├── case_metrics()                # Case-level metrics, one row per case
│   ├── run()                         # Execute all analyses
│   └── generate_html_report()        # Create HTML summary report
│
└── results: IrregularityResults
    ├── bu_case_burstiness: pl.DataFrame
    ├── bu_global_burstiness: pl.DataFrame
    ├── ia_autocorrelation: pl.DataFrame
    ├── cm_case_metrics: pl.DataFrame
    └── plots: IrregularityPlots
        ├── ins_cv_violin
        ├── bu_burstiness_violin
        └── ia_acf_plot
```

---

## Analysis Methods

### 1. Interval Statistics (`interval_statistics`)

Plots the distribution of the per-case **coefficient of variation (CV)**, the primary irregularity score ($\text{CV} = \sigma / \mu$; 0 for a perfectly regular grid, higher values indicate increasing irregularity). The values are `interval_cv` of `results.cm_case_metrics`; the method computes that table if `case_metrics()` has not run yet. The numbers per case are described in [Case-Level Irregularity Metrics](#4-case-level-irregularity-metrics-case_metrics).

#### Visualization

**Violin plot**: distribution of per-case CV values across the cohort.

---

### 2. Burstiness (`burstiness`)

Quantifies whether observations cluster in **bursts** — dense periods of activity separated by long gaps. Not part of `run()`: call `burstiness()` explicitly. Since $B = (\text{CV} - 1) / (\text{CV} + 1)$, it is a monotone transform of `interval_cv` and carries no additional information.


#### Burstiness Coefficient

$$
B = \frac{\sigma - \mu}{\sigma + \mu}
$$

Where $\mu$ and $\sigma$ are the mean and standard deviation of inter-observation intervals for a case (Goh & Barabasi, 2008) [[2]](#references).

| Value | Interpretation |
|-------|----------------|
| $B = -1$ | Perfectly regular (all intervals equal) |
| $B = 0$ | Poisson process (random, memoryless) |
| $B > 0$ | Bursty (clusters of activity separated by long gaps) |
| $B = 1$ | Maximally bursty (single burst, otherwise silent) |

Entities with fewer than 3 intervals receive a null `burstiness_coeff` (`std_interval` is still computed from 2 intervals on).

`results.bu_global_burstiness` has one row, `n_cases`, `median` and `mean` of the case coefficients over the cases with at least 3 intervals, so every case weighs the same.

#### Visualization

**Violin plot**: distribution of per-case burstiness coefficients across the cohort.

---

### 3. Interval Autocorrelation (`interval_autocorrelation`)

Tests whether **successive inter-observation gaps are correlated** — i.e., whether a long gap tends to be followed by another long gap (or short by short) $k$ steps later.

Custom implementation (reuses `autocorrelation.acf()` from `intravariable`)

#### Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `lags` | 20 | Maximum number of lags to compute |

#### Interpretation

| Pattern | Interpretation |
|---------|----------------|
| High positive ACF at lag 1 | Long gaps tend to follow long gaps (persistent clustering) |
| Near-zero ACF | Gap lengths are approximately uncorrelated (Poisson-like) |
| Negative ACF | Alternating short/long gaps (anti-persistent) |
| Periodic spikes | Systematic rhythm in gap structure |

#### Visualization

**Scatter/line plot**: autocorrelation coefficient vs. lag number.

---

### 4. Case-Level Irregularity Metrics (`case_metrics`)

Computes the canonical case-level irregularity metrics — one row per case.

Independent of `interval_statistics()`; it does not need it. A case with at most one observation occasion gets a row with null metrics.

#### Metrics

Over the inter-observation intervals $\Delta t$ of a case:

| Metric | Formula | Range | High irregularity |
|--------|---------|-------|-------------------|
| `interval_cv` | $\sigma(\Delta t) / \mu(\Delta t)$ | $\ge 0$, unbounded | higher |
| `interval_qcod` | $\dfrac{Q_3(\Delta t) - Q_1(\Delta t)}{Q_3(\Delta t) + Q_1(\Delta t)}$ | $[0, 1]$ | higher |
| `interval_adh_rate` | $\dfrac{1}{\lvert\Delta t\rvert}\sum_{l \in \Delta t}\mathbb{I}(\lvert l - \delta^{*}\rvert \le \epsilon\,\delta^{*})$ | $[0, 1]$ | **lower** (inverted) |
| `interval_entropy` | $\dfrac{-\sum_k p_k \log_2 p_k}{\log_2 K_{\text{interval}}}$ | $[0, 1]$ | higher |

where $\delta^{*}$ is the case's dominant interval bin, $\epsilon$ the adherence tolerance,
$K_{\text{interval}}$ the number of distinct interval bins and $p_k$ the empirical frequency of bin $k$.

Two further metrics are *levels* in absolute seconds. They describe data quality too, but on a
time scale that mostly reflects the sampling protocol, so `stratify` does not use them and
`compare_groups` tests them only with `include_levels=True`.

| Metric | Description |
|--------|-------------|
| `interval_median_seconds` | Median interval of the case in seconds; defined from one interval on |
| `interval_dominant_seconds` | The case's dominant interval in seconds (the reference of `interval_adh_rate`); null where `interval_adh_rate` is null |

`interval_cv` is the only unbounded metric in the framework; the rank-based comparisons in
[Group Comparison](../README.md) handle that without transformation.

#### Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `bin_resolution_seconds` | 60.0 | Bin width for entropy/adherence computation |
| `adherence_tolerance` | 0.5 | Fractional tolerance $\epsilon$ for `interval_adh_rate` |
| `min_intervals` | 2 | Minimum intervals for entropy/adherence |
| `save_results` | `True` | Write CSVs to `save_path`, including `case_summary.csv` (`imperfekt.summarize` of the table) |

#### Strata

Strata are not part of `case_metrics()`. Pass the long table (`imperfekt.case_metrics(df)`) to
`imperfekt.stratify(cm, "irregularity")`, which median-bisects the least-correlated pair of the four
metrics into $Q_{\alpha}$–$Q_{\delta}$ (for `interval_adh_rate`, "high irregularity" means
**below** the median; there is no `Q_complete`). Fitting and applying external thresholds are
described in [Strata](../README.md#strata).

#### Output

**`cm_case_metrics`** — one row per case:

| Field | Description |
|-------|-------------|
| `interval_cv` | Per-case coefficient of variation of intervals |
| `interval_qcod` | Per-case quartile coefficient of dispersion |
| `interval_adh_rate` | Per-case adherence to own dominant rhythm |
| `interval_entropy` | Per-case normalized Shannon entropy of intervals |
| `interval_median_seconds` | Per-case median interval in seconds (level metric) |
| `interval_dominant_seconds` | Per-case dominant interval in seconds (level metric) |

---

## Usage Example

```python
import polars as pl
from pathlib import Path
from imperfekt import Irregularity

df = pl.DataFrame(
    {
        "patient": ["a", "a", "a", "a", "a", "b", "b", "b", "b"],
        "time": [0, 60, 120, 180, 240, 0, 60, 500, 560],  # seconds (numeric)
    }
)

analysis = Irregularity(
    df=df,
    id_col="patient",
    clock_col="time",
    save_path=Path("results/irregularity"),
    plot_library="matplotlib",
    renderer="notebook_connected",
)

# Run all analyses (including case metrics)
analysis.run(
    save_results=True,
    bin_resolution_seconds=60.0,
    adherence_tolerance=0.5,
    autocorrelation_lags=20,
)

# Access results
print(analysis.results.cm_case_metrics)  # Per-case metrics
print(analysis.results.ia_autocorrelation)  # Global interval autocorrelation

# Run individual analyses and chain
analysis.case_metrics().interval_statistics().burstiness()  # burstiness only on request

# HTML report (written to save_path/irregularity_report.html)
analysis.generate_html_report()

# Strata: fit on a training cohort, apply the thresholds to a held-out one
# (both Irregularity and imperfekt.case_metrics accept a Datetime clock or numeric seconds)
import imperfekt
from imperfekt import datasets

train_df, test_df = datasets.mcar_df(n_cases=50), datasets.mcar_df(n_cases=50, seed=1)
cm_train, cm_test = imperfekt.case_metrics(train_df), imperfekt.case_metrics(test_df)
_, thresholds = imperfekt.stratify(cm_train, "irregularity")
test_labels, _ = imperfekt.stratify(cm_test, "irregularity", thresholds=thresholds)
```

---

## References

1. **Shannon, C. E.** (1948). A mathematical theory of communication. *Bell System Technical Journal*, 27(3), 379–423. https://doi.org/10.1002/j.1538-7305.1948.tb01338.x
   - Used for: Shannon entropy formula for quantifying spread of the interval distribution (per case in `case_metrics`).

2. **Goh, K.-I., & Barabási, A.-L.** (2008). Burstiness and memory in complex systems. *EPL (Europhysics Letters)*, 81(4), 48002. https://doi.org/10.1209/0295-5075/81/48002
   - Used for: Burstiness coefficient $B = (\sigma - \mu) / (\sigma + \mu)$.

3. **Wikipedia contributors.** Autocorrelation. *Wikipedia, The Free Encyclopedia*. https://en.wikipedia.org/wiki/Autocorrelation
   - Used for: Sample autocorrelation coefficient estimator formula.
