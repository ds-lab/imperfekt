# Analysis Module

This module provides statistical analysis tools for characterizing imperfection (missingness and plausibility) in time-series data.

## Structure

| Submodule | Purpose |
|-----------|---------|
| `preliminary/` | Descriptive statistics, normality tests, correlation, and autocorrelation |
| `intravariable/` | Within-column analysis: gap patterns, Markov chains, windowed significance |
| `intervariable/` | Between-column analysis: MCAR tests, MAR/MNAR detection, symmetric/asymmetric correlation |
| `irregularity/` | Time-grid irregularity: interval statistics, burstiness (on request), interval autocorrelation, case metrics |
| `utils/` | Shared utilities: statistics, group comparison, stratification, visualization, HTML reporting |

## Usage

```python
import polars as pl
from imperfekt import Imperfekt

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
        "resprate": [12, 14, None, 16, 18, None, 20],
    }
).with_columns(pl.col("time").str.strptime(pl.Datetime, format="%Y-%m-%d %H:%M"))

analyzer = Imperfekt(
    df=df,
    id_col="patient",
    clock_col="time",
    clock_no_col="time_no",
    save_path="/path",
    plot_library="matplotlib",
    renderer="notebook_connected",
)
# Run all analyses
analyzer.run()

# Run preliminary analysis only
analyzer.preliminary.run()
```

## Case-Level Metrics

Each aspect exposes a `case_metrics()` method producing one row per case (per case × variable
where the aspect is per-variable). These are the comparable unit of analysis: 19 columns in
total, split into two kinds, plus four level metrics.

Intravariable metrics are computed on every row. Intervariable metrics are computed on the
observation occasions (rows with at least one observed value) unless
`intervariable_rows="all"`, and irregularity metrics always are, so a case without any occasion
has null intervariable and irregularity metrics. See [Gridded data](../../README.md#gridded-data).

All aspects at once, as one long table `id | aspect | variable | metric | value` with every case
in every aspect (pure: no plots or files):

```python
import imperfekt
cm = imperfekt.case_metrics(df)   # or analyzer.case_metrics(), which uses the analyzer's mask
```

**Imperfection metrics** — 13 constructed indices describing the *shape of the imperfection*,
all bounded except `interval_cv`:

| Aspect | Shape | Metrics |
|--------|-------|---------|
| [Intravariable](intravariable/README.md#7-case-level-metrics-case_metrics) | per case × variable | `indicated_pct`, `indicated_centroid`, `gap_adh_rate`, `gap_entropy` |
| [Intervariable](intervariable/README.md#7-case-level-metrics-case_metrics) | per case | `avg_indicated_pct`, `co_concentration`, `breadth`, `max_pair_overlap`, `pattern_entropy` |
| [Irregularity](irregularity/README.md#4-case-level-irregularity-metrics-case_metrics) | per case | `interval_cv`, `interval_qcod`, `interval_adh_rate`, `interval_entropy` |

**Observed-value summary measures** — 7 plain descriptive statistics of *the data itself*, in
each variable's own units (`value_slope` in units per hour). 

| Aspect | Shape | Metrics |
|--------|-------|---------|
| [Preliminary](preliminary/README.md#6-case-level-observed-value-metrics-case_metrics) | per case × variable | `value_n`, `value_mean`, `value_min`, `value_max`, `value_iqr`, `value_slope`, `value_first` |

**Level metrics** — four time scales per case. They describe data quality (temporal resolution,
length of the gaps), but in absolute seconds, which mostly reflect the sampling protocol rather
than quality relative to it. So `stratify` does not use them (its median splits would separate
sampling protocols), and `compare_groups` tests them only with `include_levels=True`: `gap_median_seconds`, `gap_dominant_seconds`
(intravariable) and `interval_median_seconds`, `interval_dominant_seconds` (irregularity). They
keep the heterogeneity between cases visible, for example a cohort sampled at both 5 and 60 minutes.

**Extended metrics** — `case_metrics(extended=True)` (on `imperfekt.case_metrics`, the aspect and
`Imperfekt`) adds `gap_cv` and `gap_qcod`, the dispersion of each case's gap lengths
(intravariable). They are off by default, so the default table is unchanged. `stratify` ignores
them, so strata do not depend on the flag; `compare_groups` tests them when present and
`summarize` lists them.

### Summary of the cohort

`imperfekt.summarize` describes the whole cohort from the long table: one row per
(aspect, variable, metric) with n, n_defined, median, quartiles, mean, std, range and whisker ends.
Every case counts equally, and the values equal the descriptives of the group comparison with one
group. `case_metrics(save_results=True)` of each aspect writes the same table as `case_summary.csv`.

```python
summary = imperfekt.summarize(imperfekt.case_metrics(df))
```

### Strata

`imperfekt.stratify(cm, aspect, variable=None, thresholds=None)` assigns each case to an
imperfection quadrant ($Q_{\alpha}$–$Q_{\delta}$, plus `Q_complete` for cases without any
imperfection in the intra- and intervariable aspects) by median-bisecting the least-correlated pair
of metrics of one aspect (`"intravariable"` with `variable=`, `"intervariable"`, `"irregularity"`,
or `"cross_variable"` for one metric measured on two variables). It is a pure function of the long
table and returns `(labels, thresholds)`, where `thresholds` is a flat dict
`{"axis_x", "axis_y", "x", "y"}`. Without `thresholds` it fits them on the table it is given; with
them it only applies them and returns the same dict, which is what makes leakage-free
cross-validation and comparable labels across subgroups possible:

```python
cm_train, cm_test = imperfekt.case_metrics(train_df), imperfekt.case_metrics(test_df)
labels, th = imperfekt.stratify(cm_train, "irregularity")                 # fit
test_labels, _ = imperfekt.stratify(cm_test, "irregularity", thresholds=th)  # apply
```

The quadrant assignment itself lives in [`utils/stratification.py`](utils/stratification.py) as a
generic `assign_strata(df, axis_x, axis_y, x_median, y_median, ...)`; call it directly to
median-bisect any pair of columns with your own labels.

### Metric Orthogonality

Axis selection for `stratify()` only looks at the pairs *within* one aspect.
`cross_aspect_correlation()` joins every aspect's case metrics on the
case id and correlates all of them against each other — Spearman, pairwise-complete, with a
Fisher-z CI, because a $\rho$ near zero over few cases is an absence of evidence rather than
evidence of absence. Pairs are labelled `within_aspect` / `cross_aspect` and sorted by descending
$|\rho|$: the claim is that *all* pairs are low, so the largest one is the binding evidence.

```python
analyzer.cross_aspect_correlation()        # add include_observed_values=True for the value_* metrics
analyzer.cross_aspect_correlations         # one row per metric pair
analyzer.cross_aspect_correlation_matrix   # the same values, square, for a heatmap
```

Some pairs are high by construction rather than by cohort — `avg_indicated_pct` is
`co_concentration` scaled by the fraction of imperfect timestamps, and it is also the mean of the
per-variable `indicated_pct` values. Read those as a property of the metric definitions.

## Group Comparison

`run_grouped_analysis(annotation_col=..., analysis_mode="metrics")` computes the case-level metrics
once for the whole cohort and then tests whether they differ between groups (`group_results` stays
empty; `analysis_mode="full"` instead runs a separate analysis per group). The comparison is also
available directly on the long table:

```python
descriptives, results, posthoc = imperfekt.compare_groups(cm, groups)  # groups: id | group
```

It answers **three** questions, kept deliberately distinct:

| Family | Metrics | Question |
|--------|---------|----------|
| `imperfection` | intravariable, intervariable, irregularity | Does the *data quality* differ between groups? |
| `observed_values` | preliminary, except `value_n` | Does the *data itself* — the case-mix — differ between groups? |
| `measurement` | `value_n`; with `include_levels=True` also the four level metrics | Does the *measurement behaviour* — how many measurements, how often — differ between groups? |

The second is what makes the first interpretable. If a group has both more missingness *and*
higher heart rates, the imperfection finding may reflect case-mix rather than the data-generating
process; reading the two tables side by side is what separates them. The measurement family
answers the question that comes before both: were the groups measured equally often at all?
`include_levels=True` (on `compare_groups` and `run_grouped_analysis`) adds the median and
dominant gap and interval lengths to it; off by default.

```python
analyzer.run_grouped_analysis(annotation_col="outcome", analysis_mode="metrics")

analyzer.group_comparison_results  # effect size + CI + q per metric, with a `family` column
analyzer.group_comparison_descriptives  # median [IQR], mean (SD), n per group
analyzer.group_comparison_posthoc  # pairwise comparisons (k > 2 groups only)
analyzer.group_comparison_plots  # forest plot per aspect

# The Table 1 view: observed values per group, in the variables' own units
analyzer.group_comparison_descriptives.filter(pl.col("aspect") == "preliminary")
```

### Method

The metrics are bounded and skewed, and `interval_cv` is unbounded and heavy-tailed, so every test
is rank-based:

| Groups | Omnibus test | Effect size | Direction |
|--------|--------------|-------------|-----------|
| 2 | Mann–Whitney U | Cliff's $\delta$ + analytic CI (Cliff 1993) | Hodges–Lehmann median difference + distribution-free CI |
| > 2 | Kruskal–Wallis | $\eta^2_H$ + bootstrap CI | group with the highest median, then DSCF pairwise post-hoc |

Three deliberate choices:

- **The effect size is the primary readout, not the p-value.** At cohort sizes typical for this
  library essentially every metric reaches significance, so the q-value gates a finding while the
  effect size ranks it. Cliff's $\delta$ is unit-free, which is what makes metrics on different
  scales comparable on one forest plot.
- **Benjamini–Hochberg FDR is applied once per family** — across all aspects, variables and
  metrics *within* a family, but never across families. Bonferroni controls the wrong error rate
  for many correlated metrics, and correcting per aspect would under-correct; but correcting the
  two families together would mean that describing the cohort more thoroughly raises the
  q-values of the imperfection findings, which is not a real loss of evidence. A multiplicity
  correction controls the error rate over the hypotheses answering *one* question, and these are
  three. In particular, `value_n` and `include_levels` leave the q-values of the other two
  families unchanged. Both `q_value` and `definedness_q_value` are corrected this way.
- **Definedness is tested too.** `gap_adh_rate` is `null` for a case with no gaps, `interval_*` for
  a case with fewer than two intervals, `value_*` (except the count `value_n`, which is 0) for a case in which the variable was never
  recorded. If a metric is computable more often in one group than another, any effect size is
  computed on a self-selected subsample. `pct_defined` appears in the descriptives and
  `definedness_q_value` in the results. For the observed-value metrics `pct_defined` reads
  directly as "% of cases in which this variable was ever recorded", so differential availability
  is itself a reportable finding.

Metrics that cannot be tested — fewer than three defined values in a group, or no pooled variance —
are reported with a `skipped_reason` rather than dropped, so an absent row never reads as a null
result.

Two notes specific to the observed-value family. Its metrics are computed on observed values only,
so under MNAR a case's mean is a biased estimate of its true mean and the bias may differ by group.
And because those metrics are in the variables' own clinical units rather than bounded, that aspect
gets **one box plot per variable** (`preliminary_descriptives_box_{variable}.png`) instead of one
shared figure — a panel holding SpO₂ next to lactate would flatten the smaller of the two.

## Detailed Documentation

Each submodule contains its own README with further details:

- [Preliminary Analysis](preliminary/README.md)
- [Intravariable Analysis](intravariable/README.md)
- [Intervariable Analysis](intervariable/README.md)
- [Irregularity Analysis](irregularity/README.md)

### Overview Figure
![Imperfekt Analysis Matrix](imperfekt.png "Imperfekt Analysis Matrix")


