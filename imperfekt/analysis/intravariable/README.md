# Intravariable Imperfection Analysis Module

This module provides a comprehensive suite of analyses for examining **intravariable imperfection patterns** in time-series data. "Imperfection" refers to missingness, noise, or any anomaly that can be indicated using a binary mask.

---

## Table of Contents

1. [Overview](#overview)
2. [Class Structure](#class-structure)
3. [Analysis Methods](#analysis-methods)
   - [Column Statistics](#1-column-statistics-column_statistics)
   - [Gap Statistics](#2-gap-statistics-gap_statistics)
   - [Gap Returns](#3-gap-returns-gap_returns)
   - [Markov Chain Summary](#4-markov-chain-summary-markov_chain_summary)
   - [Autocorrelation](#5-autocorrelation-autocorrelation)
   - [Windowed Significance](#6-windowed-significance-windowed_significance)
   - [DateTime Statistics](#7-datetime-statistics-date_time_statistics)
   - [Case-Level Metrics](#8-case-level-metrics-case_metrics)
4. [Usage Example](#usage-example)
5. [References](#references)

---

## Overview

The `Intravariable` class analyzes imperfection patterns **within individual variables** over time. It addresses questions such as:

- How prevalent is imperfection in each variable?
- Do imperfect values cluster together (temporal autocorrelation)?
- What is the transition behavior between observed and imperfect states?
- Are there systematic patterns by time of day, month, or weekday?
- Do values after gaps differ systematically from other values (MNAR patterns)?

---

## Class Structure

```
Intravariable
├── Parameters (constructor)
│   ├── df: pl.DataFrame              # Original data
│   ├── imperfection: str             # Type of imperfection (optional, default: "missingness")
│   ├── mask_df: pl.DataFrame         # Custom binary mask (optional, can be calculated for missingness)
│   ├── id_col: str                   # Unique identifier column name (optional, default: "id")
│   ├── clock_col: str                # Temporal ordering column name (optional, default: "clock")
│   ├── clock_no_col: str             # Integer time index column name (optional, default: "clock_no", column will be generated based on clock_col)
│   ├── cols: list                    # Columns to analyze (optional)
│   ├── alpha: float                  # Significance level (optional, default: 0.05)
│   ├── save_path: Path               # Output directory (optional)
│   ├── plot_library: str             # "matplotlib" or "plotly" (optional, default: "matplotlib")
│   ├── renderer: str                 # Plotly renderer (optional, default: "notebook_connected")
│   ├── plausibility_method: str      # "iqr" (default), "mad" or None; only used if mask_df is None
│   ├── plausibility_threshold: float # IQR multiplier / MAD Z-score cutoff (default: 1.5)
│   ├── plausibility_scope: str       # "global" (default) or "per_id" bounds
│   ├── plausibility_missing_as: str  # Treatment of originally missing values (default: "ignore")
│   └── plausibility_reference_ranges: dict  # Hard domain bounds per column (optional)
│
├── Methods
│   ├── column_statistics()           # Plots of the per-case imperfection percentage
│   ├── gap_statistics()              # Gap lengths
│   ├── gap_returns(gap_and_return_bins=None)  # Values after gaps (Kruskal-Wallis)
│   ├── markov_chain_summary()        # Transition probabilities
│   ├── autocorrelation()             # Temporal autocorrelation of imperfection
│   ├── windowed_significance()       # Values near imperfect instances
│   ├── date_time_statistics()        # Temporal distribution patterns
│   ├── case_metrics()                # Per-(case × variable) metrics
│   ├── run()                         # Execute all analyses
│   └── generate_html_report()        # Create HTML summary
│
└── results: IntravariableResults
    ├── gs_gaps_observation_runs: pl.DataFrame
    ├── gs_gaps_df: dict[str, pl.DataFrame]
    ├── gr_gap_returns: pl.DataFrame
    ├── gr_gap_kruskal: dict
    ├── gr_gap_and_return_bins: list                       # bin edges used by gap_returns() (set when it runs)
    ├── mc_markov_summary: dict
    ├── ac_autocorrelation: dict
    ├── ws_observations_around_indicated: dict
    ├── ws_mwu_result: pl.DataFrame
    ├── dt_date_time_statistics: dict
    ├── cm_case_metrics: pl.DataFrame                      # one row per (case × variable)
    └── plots: IntravariablePlots
```

`gap_statistics`, `gap_returns`, `windowed_significance` and `date_time_statistics` need a Datetime clock; the other methods also accept a numeric clock in seconds.

---

## Analysis Methods

### 1. Column Statistics (`column_statistics`)

Plots the prevalence of imperfection for each variable at the case (ID) level: the per-case `indicated_pct` (percentage of imperfect values, $\frac{indicated\_count}{n} \times 100$) from `results.cm_case_metrics`, as histogram and boxplot per variable. The method computes the table if `case_metrics()` has not run yet.

#### Visualization

- **Histogram**: Distribution of imperfection percentages across cases
- **Boxplot**: Summary of imperfection rates per variable

---

### 2. Gap Statistics (`gap_statistics`)

Analyzes the temporal structure of gaps (consecutive imperfect values). The values observed after gaps are analyzed by `gap_returns()` (next section).

**Library**: [Polars](https://docs.pola.rs/)

#### Gap Length Analysis

Computes the duration between consecutive observed values:

$$
\text{gaplength}_i = t_{\text{next}} - t_{\text{prev}}
$$

Where $t$ represents timestamps of observed (non-imperfect) values.

The per-case dominant gap, adherence and entropy are in `case_metrics()`. The burstiness coefficient belongs to the irregularity aspect.

#### Visualization

- **Violin Plot**: Gap length distributions per variable

---

### 3. Gap Returns (`gap_returns`)

`gap_returns(gap_and_return_bins=None, save_results=True)` investigates whether values **after gaps** differ systematically from values after shorter gaps — a potential indicator of **Missing Not At Random (MNAR)** patterns.

1. **Binning**: Gap lengths are divided into quantile-based bins (default: 8 bins at 0.125 quantile intervals; pass `gap_and_return_bins`, e.g. `[0.25, 0.5, 0.75]`, to change them; the bin edges used are stored in `results.gr_gap_and_return_bins`)
2. **Kruskal-Wallis Test**: Non-parametric test comparing return values across gap-length bins

> **Exploratory**: rows of the same case are treated as independent, so p-values are too small with repeated measurements per case.

##### Kruskal-Wallis H-Statistic

$$
H = \frac{12}{N(N+1)} \sum_{i=1}^{k} \frac{R_i^2}{n_i} - 3(N+1)
$$

Where [[1]](#references):
- $k$ = number of groups (gap bins)
- $n_i$ = sample size of group $i$
- $R_i$ = sum of ranks in group $i$
- $N$ = total sample size

##### Effect Size (Eta-squared)

$$
\eta^2 = \frac{H - k + 1}{N - k}
$$

##### Post-hoc Testing

If the Kruskal-Wallis test is significant ($p < 0.05$), pairwise comparisons are performed using the **Dwass-Steel-Critchlow-Fligner (DSCF)** test [[2]](#references).

#### Interpretation

- **$H_0$**: Return values are identically distributed across all gap-length bins
- **$H_1$**: At least one gap-length bin has a different distribution of return values
- Significant results suggest MNAR: the value after a gap depends on the gap duration

#### Visualization

- **Boxplot**: Return values by gap-length bin
- **Heatmaps**: Post-hoc p-values and effect sizes

---

### 4. Markov Chain Summary (`markov_chain_summary`)

Models imperfection as a **two-state Markov chain** to quantify transition dynamics between observed and imperfect states.

**Library**: [NumPy](https://numpy.org/) (eigenvalue computation)

#### States

| State | Value | Description |
|-------|-------|-------------|
| 0 | Observed | Value is present/normal |
| 1 | Imperfect | Value is missing/noisy/indicated |

#### Transition Matrix

The transition probability matrix $\mathbf{P}$ is estimated from observed state sequences:

$$
\mathbf{P} = \begin{pmatrix} P_{00} & P_{01} \\ P_{10} & P_{11} \end{pmatrix}
$$

Where $P_{ij} = P(X_{t+1} = j \mid X_t = i)$ is estimated as:

$$
\hat{P}_{ij} = \frac{\sum_c w_c\, n_{c,ij}}{\sum_k \sum_c w_c\, n_{c,ik}}, \qquad w_c = \frac{1}{\sum_{i,j} n_{c,ij}}
$$

- $n_{c,ij}$ = count of transitions from state $i$ to state $j$ in case $c$
- The matrix is pooled over cases, every case weighted equally: each transition of a case counts $1/(\text{its number of transitions})$, so a case with 200 slots weighs as much as one with 3. `transition_counts` stays the raw count, and the steady state comes from the weighted matrix.

#### Steady-State Distribution

The long-run proportion of time spent in each state, computed as the left eigenvector of $\mathbf{P}$ corresponding to eigenvalue 1:

$$
\boldsymbol{\pi} \mathbf{P} = \boldsymbol{\pi}, \quad \sum_i \pi_i = 1
$$

#### Interpretation

| Metric | Interpretation |
|--------|----------------|
| $P_{00}$ high | Observed values tend to persist |
| $P_{11}$ high | Imperfect values cluster together (bursty imperfection) |
| $\pi_1$ | Long-run imperfection rate |

#### Visualization

**Transition Matrix Heatmap**: Visual representation of transition probabilities

---

### 5. Autocorrelation (`autocorrelation`)

Measures the temporal correlation of imperfection with its own lagged values.

**Library**: Custom implementation (see `autocorrelation.py`)

**Source**: [Wikipedia: Autocorrelation](https://en.wikipedia.org/wiki/Autocorrelation) [[3]](#references)

#### Autocorrelation Estimator

$$
d_t = m_t - \bar{m}_c, \qquad
\hat{R}(k) = \frac{\gamma_k}{\gamma_0}, \quad
\gamma_k = \frac{1}{n_k}\sum_{(t,\,t-k)} d_t\, d_{t-k}, \quad
\gamma_0 = \frac{1}{N}\sum_t d_t^2
$$

Where:
- $m_t \in \{0, 1\}$ is the imperfection indicator at time $t$
- $\bar{m}_c$ is the mean imperfection rate of the case $c$ the row belongs to (centring **within case**, so cases that are imperfect more often overall do not appear as autocorrelation)
- $\gamma_k$ is averaged over the $n_k$ within-case pairs $(t, t-k)$ where both values exist; $N$ is the number of values
- If the indicator is constant, or constant within every case, the result is `NaN` for all lags

#### Panel Data Adaptation

- Centring and lags are computed **within each ID** (via `pl.shift().over(id_col)`)
- Invalid (cross-ID) lag pairs are excluded

#### Interpretation

| Pattern | Interpretation |
|---------|----------------|
| High positive ACF at lag 1 | Imperfection clusters (bursty) |
| Rapid decay | Short-term memory only |
| Periodic spikes | Systematic patterns (e.g., every $k$ observations) |

#### Visualization

**Lag Plot**: Autocorrelation coefficient vs. lag number

---

### 6. Windowed Significance (`windowed_significance`)

Extracts observed values within a temporal window around imperfect instances to investigate **local context effects**.

**Library**: [Polars](https://docs.pola.rs/)

#### Method

For each imperfect instance at time $t^*$:

1. Define a window: $[t^* - \Delta t, t^* + \Delta t]$ (default $\Delta t = 5$ minutes)
2. Collect all **observed** values of the same variable within this window
3. Compare the distribution of "near-imperfect" values to the remaining values (all other rows of the variable) with a case-weighted, cluster-robust rank test (`p_val_cluster`, case-weighted rank-biserial `effect_size` with CI)

#### Window Location Options

| Option | Window |
|--------|--------|
| `"before"` | $[t^* - \Delta t, t^*]$ |
| `"after"` | $[t^* , t^* + \Delta t]$ |
| `"both"` | $[t^* - \Delta t, t^* + \Delta t]$ |

#### Use Case

Helps identify **MNAR patterns**: if values near imperfect instances differ systematically (e.g., extreme values are more likely to be followed by missingness), this suggests the imperfection mechanism depends on the underlying value.

#### Visualization

- **Overlay Histogram**: Distribution of values near imperfect instances vs. all values
- **Multi-boxplot**: Comparison across variables

---

### 7. DateTime Statistics (`date_time_statistics`)

Analyzes imperfection patterns by calendar/clock time to detect **provider-level or system-level** patterns.

**Library**: [Polars](https://docs.pola.rs/), [Plotly](https://plotly.com/python/)

#### Temporal Groupings

| Grouping | Purpose |
|----------|---------|
| **Month** | Seasonal patterns, system updates |
| **Weekday** | Workflow differences (weekday vs. weekend) |
| **Hour** | Shift changes, workload variations |

#### Metrics per Group

- **Mean imperfection rate**: $\bar{m}_g = \frac{1}{n_g} \sum_{i \in g} m_i$
- **Count**: Total imperfect instances in group

#### Visualization

**Month × Hour Heatmap**: Two-dimensional view of imperfection rates across months and hours of day

---

### 8. Case-Level Metrics (`case_metrics`)

Computes the canonical case-level intravariable metrics — one row per (case × variable) —
stored in `results.cm_case_metrics`.

Independent of `column_statistics()` and `gap_statistics()`; it neither needs nor runs them. `column_statistics()` plots from this table and computes it itself if it is missing.

#### Metrics

With $T$ the timestamps of a case and $\mathcal{T}_i$ those where variable $i$ is imperfect:

| Metric | Formula | Range | High imperfection |
|--------|---------|-------|-------------------|
| `indicated_pct` | $\lvert\mathcal{T}_i\rvert / T$ | $[0, 100]$ | higher |
| `indicated_centroid` | $\dfrac{1}{\lvert\mathcal{T}_i\rvert}\sum_{t \in \mathcal{T}_i}\dfrac{t - t_{\min}}{t_{\max} - t_{\min}}$ | $[0, 1]$ | positional, not ordered |
| `gap_adh_rate` | $\dfrac{1}{\lvert\Delta t_{\text{gap}}\rvert}\sum_{l}\mathbb{I}(\lvert l - \delta^{*}_{\text{gap}}\rvert \le \epsilon\,\delta^{*}_{\text{gap}})$ | $[0, 1]$ | **lower** (inverted) |
| `gap_entropy` | $\dfrac{-\sum_k p_k \log_2 p_k}{\log_2 K_{\text{gap}}}$ | $[0, 1]$ | higher |

Two further metrics are *levels* in absolute seconds. They describe data quality too, but on a
time scale that mostly reflects the sampling protocol, so `stratify` does not use them and
`compare_groups` tests them only with `include_levels=True`.

| Metric | Description |
|--------|-------------|
| `gap_median_seconds` | Median gap length of the case and variable in seconds; null without a gap, defined from one gap on |
| `gap_dominant_seconds` | The dominant gap length in seconds (the reference of `gap_adh_rate`); null where `gap_adh_rate` is null |

`indicated_centroid` describes *where* the imperfection sits on the case's normalized timeline
($\approx 0$ front-loaded, $\approx 0.5$ symmetric, $\approx 1$ back-loaded) rather than how much
of it there is, which is why it has no "more imperfect" direction.

> **Limitation — gaps at the start or end of a case's timeline**: `time_length` (gap duration in
> seconds) is `null` for any gap with no preceding or following observation within the same case.
> Without a bracketing observation the gap boundary is unanchored and its duration undefined.
> `gap_adh_rate` and `gap_entropy` therefore require at least `min_intervals` (default 2) gaps
> with a finite duration and are `null` otherwise.

#### Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `bin_resolution_seconds` | 60.0 | Bin width for entropy/adherence computation |
| `adherence_tolerance` | 0.5 | Fractional tolerance $\epsilon$ for `gap_adh_rate` |
| `min_intervals` | 2 | Minimum gaps for `gap_adh_rate` and `gap_entropy` |
| `extended` | `False` | Also compute `gap_cv` and `gap_qcod` (σ/μ and quartile coefficient of dispersion of the gap lengths; null below two gaps for `gap_cv`). Not used by `stratify` |
| `save_results` | `True` | Write CSVs to `save_path`, including `case_summary.csv` (`imperfekt.summarize` of the table) |

#### Strata

Strata are not part of `case_metrics()`. Pass the long table (`imperfekt.case_metrics(df)`) to
`imperfekt.stratify`: `stratify(cm, "intravariable", variable="hr")` pairs two different metrics of
one variable, and `stratify(cm, "cross_variable")` pairs one metric across two variables. Fitting,
applying external thresholds and the `Q_*` labels are described in
[Strata](../README.md#strata).

#### Output

`results.cm_case_metrics` — one row per (case × variable) with the four quality metrics and the two level metrics (plus `gap_cv` and `gap_qcod` with `extended=True`).

---

## Usage Example

```python
import polars as pl
from pathlib import Path
from datetime import timedelta
from imperfekt import Intravariable

# Load your data
df = pl.DataFrame(
    {
        "patient": ["a", "a", "a", "a", "b", "b", "b"],
        "time": [
            "2023-01-01 08:00",
            "2023-01-01 08:05",
            "2023-01-01 08:10",
            "2023-01-01 08:15",
            "2023-01-02 12:00",
            "2023-01-02 12:05",
            "2023-01-02 12:10",
        ],
        "heartrate": [60, None, 70, None, 80, 85, None],
        "blood_pressure": [120, 125, None, None, 130, None, 140],
    }
).with_columns(pl.col("time").str.strptime(pl.Datetime, format="%Y-%m-%d %H:%M"))

# Initialize analysis
analysis = Intravariable(
    df=df,
    imperfection="missingness",
    id_col="patient",
    clock_col="time",
    clock_no_col="clock_no",
    cols=["heartrate", "blood_pressure"],
    alpha=0.05,
    save_path=Path("results/intravariable"),
    plot_library="plotly",
    renderer="notebook_connected",
)

# Run all analyses
analysis.run(
    save_results=True,
    bin_resolution_seconds=60.0,  # bin width for gap entropy and adherence
    adherence_tolerance=0.5,  # tolerance around the dominant gap for adherence rate
    window_size=timedelta(minutes=5),
    window_location="both",
    gap_and_return_bins=None,  # quantile bins for gap_returns(); None = 0.125 steps (needs more gaps than this toy frame has; run() reports the error and continues)
    autocorrelation_lags=20,
)

# Generate HTML report
analysis.generate_html_report(
    report_path="intravariable_report.html"
)
```

---

## References

1. **Kruskal, W. H., & Wallis, W. A.** (1952). Use of ranks in one-criterion variance analysis. *Journal of the American Statistical Association*, 47(260), 583-621. https://doi.org/10.1080/01621459.1952.10483441
   - Used for: Kruskal-Wallis H-statistic formula for comparing gap-return distributions.
   - Implementation: [scipy.stats](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.kruskal.html)

2. **Dwass, M.** (1960). Some k-sample rank-order tests. In *Contributions to Probability and Statistics* (pp. 198-202). Stanford University Press.
   - Used for: Dwass-Steel-Critchlow-Fligner post-hoc test for pairwise comparisons.
   - Implementation: [scikit-posthocs](https://scikit-posthocs.readthedocs.io/)

3. **Wikipedia contributors.** Autocorrelation. *Wikipedia, The Free Encyclopedia*. https://en.wikipedia.org/wiki/Autocorrelation
   - Used for: Sample autocorrelation coefficient estimator formula (here centred within case).
