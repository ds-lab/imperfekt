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
   - [Case Entropy & Adherence](#4-case-entropy--adherence-case_entropy_adherence)
   - [Case-Level Irregularity Metrics](#5-case-level-irregularity-metrics-case_metrics)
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
│   ├── save_path: Path               # Output directory (optional)
│   ├── plot_library: str             # "matplotlib" or "plotly" (default: "matplotlib")
│   └── renderer: str                 # Plotly renderer (default: "notebook_connected")
│
├── Methods
│   ├── interval_statistics()         # Per-case interval summary statistics
│   ├── burstiness()                  # Burstiness coefficient per case and globally
│   ├── interval_autocorrelation()    # Autocorrelation of the interval sequence
│   ├── case_entropy_adherence()    # Per-case Shannon entropy and adherence rate
│   ├── case_metrics()                # Case-level metrics, one row per case
│   └── run()                         # Execute all analyses
│
└── results: IrregularityResults
    ├── ins_case_statistics: pl.DataFrame
    ├── bu_case_burstiness: pl.DataFrame
    ├── bu_global_burstiness: pl.DataFrame
    ├── ia_autocorrelation: pl.DataFrame
    ├── ea_case_entropy_adherence: pl.DataFrame
    ├── cm_case_metrics: pl.DataFrame
    └── plots: IrregularityPlots
        ├── ins_cv_violin
        ├── bu_burstiness_violin
        └── ia_acf_plot
```

---

## Analysis Methods

### 1. Interval Statistics (`interval_statistics`)

Computes per-case summary statistics of inter-observation intervals. The **coefficient of variation (CV)** is the primary irregularity score.


#### Metrics Computed

| Metric | Description |
|--------|-------------|
| `n_intervals` | Number of inter-observation intervals for this case |
| `mean_seconds` | Mean interval length |
| `median_seconds` | Median interval length |
| `std_seconds` | Standard deviation of interval lengths |
| `cv` | Coefficient of variation: $\text{CV} = \sigma / \mu$. CV = 0 for a perfectly regular grid; higher values indicate increasing irregularity |
| `iqr_seconds` | Interquartile range (Q75 − Q25) of interval lengths |
| `min_seconds` | Shortest interval |
| `max_seconds` | Longest interval |

Entities with only one observation (zero intervals after differencing) are preserved in the output with NaN for all statistics.

#### Visualization

**Violin plot**: distribution of per-case CV values across the cohort.

---

### 2. Burstiness (`burstiness`)

Quantifies whether observations cluster in **bursts** — dense periods of activity separated by long gaps.


#### Burstiness Coefficient

$$
B = \frac{\sigma - \mu}{\sigma + \mu}
$$

Where $\mu$ and $\sigma$ are the mean and standard deviation of inter-observation intervals for an case (Goh & Barabasi, 2008) [[2]](#references).

| Value | Interpretation |
|-------|----------------|
| $B = -1$ | Perfectly regular (all intervals equal) |
| $B = 0$ | Poisson process (random, memoryless) |
| $B > 0$ | Bursty (clusters of activity separated by long gaps) |
| $B = 1$ | Maximally bursty (single burst, otherwise silent) |

Entities with fewer than 3 intervals receive NaN for `std_interval` and `burstiness_coeff`.

Global burstiness is computed over all pooled intervals (again entities with fewer than 3 intervals are removed).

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

### 4. Case Entropy & Adherence (`case_entropy_adherence`)

Computes **per-case** Shannon entropy and adherence rate — entropy and adherence of each case's own interval distribution.

#### Key design choice: adherence to own dominant

Adherence is measured against each case's **own** dominant interval, not a dataset-wide dominant. A patient with a unique but perfectly consistent 45-minute rhythm scores `adherence_rate = 1.0`. A dataset-wide dominant would conflate dataset-level and case-level irregularity.

#### Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `bin_resolution_seconds` | 60.0 | Bin width for discretizing intervals |
| `adherence_tolerance` | 0.5 | Fractional tolerance around each case's own dominant interval |
| `min_intervals` | 2 | Minimum intervals required; entities below this threshold receive NaN |

#### Method

For each case $i$ with $N_i$ intervals and bin resolution $r$:

**Empirical distribution:**

$$p_{i,j} = \frac{n_{i,j}}{N_i}$$

where $n_{i,j}$ is the count of case $i$'s intervals falling in bin $j$.

**Shannon entropy:**

$$H_i = -\sum_{j} p_{i,j} \log_2 p_{i,j}, \qquad \tilde{H}_i = \frac{H_i}{\log_2 K_i} \in [0, 1]$$

where $K_i$ is the number of distinct bins for case $i$. Defined as 0 when $K_i = 1$.

**Adherence rate:**

$$A_i = \frac{1}{N_i} \sum_{k} \mathbf{1}\!\left[\Delta t_{i,k} \in \left[\delta_i^* (1 - \tau),\; \delta_i^* (1 + \tau)\right]\right]$$

where $\delta_i^* = b_i^* \cdot r$ is the center of case $i$'s own dominant bin and $\tau$ is `adherence_tolerance`.

#### Output

| Field | Description |
|-------|-------------|
| `entropy_bits` | Raw Shannon entropy $H_i$ in bits |
| `normalized_entropy` | $\tilde{H}_i \in [0, 1]$: 0 = perfectly regular, 1 = maximally irregular |
| `adherence_rate` | $A_i \in [0, 1]$: fraction of intervals near this case's own dominant rhythm |
| `n_adhering_intervals` | Count of intervals within the adherence band |

---

### 5. Case-Level Irregularity Metrics (`case_metrics`)

Computes the canonical case-level irregularity metrics — one row per case.

Independent of `interval_statistics()` and `case_entropy_adherence()`; it neither needs nor runs
them. A case with at most one observation occasion gets a row with null metrics.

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

Two further metrics are descriptive *levels*: they locate a case on the time scale but say
nothing about data quality, so `stratify` and `compare_groups` do not use them.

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

---

## Usage Example

```python
import polars as pl
from pathlib import Path
from imperfekt.analysis.irregularity import Irregularity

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
print(analysis.results.ins_case_statistics)  # CV and interval stats per case
print(analysis.results.bu_case_burstiness)  # Burstiness per case
print(analysis.results.ea_case_entropy_adherence)  # Entropy and adherence per case
print(analysis.results.cm_case_metrics)  # Per-case metrics
print(analysis.results.ia_autocorrelation)  # Global interval autocorrelation

# Run individual analyses and chain
analysis.interval_statistics().case_entropy_adherence().case_metrics()

# Strata: fit on a training cohort, apply the thresholds to a held-out one
import imperfekt

cm_train = imperfekt.case_metrics(train_df, id_col="patient", clock_col="time")
cm_test = imperfekt.case_metrics(test_df, id_col="patient", clock_col="time")
_, thresholds = imperfekt.stratify(cm_train, "irregularity", id_col="patient")
test_labels, _ = imperfekt.stratify(cm_test, "irregularity", thresholds=thresholds, id_col="patient")
```

---

## References

1. **Shannon, C. E.** (1948). A mathematical theory of communication. *Bell System Technical Journal*, 27(3), 379–423. https://doi.org/10.1002/j.1538-7305.1948.tb01338.x
   - Used for: Shannon entropy formula for quantifying spread of the interval distribution (per case in `case_entropy_adherence`).

2. **Goh, K.-I., & Barabási, A.-L.** (2008). Burstiness and memory in complex systems. *EPL (Europhysics Letters)*, 81(4), 48002. https://doi.org/10.1209/0295-5075/81/48002
   - Used for: Burstiness coefficient $B = (\sigma - \mu) / (\sigma + \mu)$.

3. **Wikipedia contributors.** Autocorrelation. *Wikipedia, The Free Encyclopedia*. https://en.wikipedia.org/wiki/Autocorrelation
   - Used for: Sample autocorrelation coefficient estimator formula.
