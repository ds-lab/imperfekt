# Changelog

## 1.0.0

First stable release. The analysis API was cleaned up between 0.8 and 1.0 without deprecation
aliases; the guiding principle is that every case counts equally. The details are in the sections
of 0.9.0, 0.10.0 and 1.0.0 below.

### Migrating from 0.8

| 0.8 | 1.0 |
|---|---|
| `IntravariableImperfection`, `IntervariableImperfection` | `Intravariable`, `Intervariable` |
| `case_metrics(stratify=...)`, `assign_strata()`, strata columns in `cm_case_metrics` | `imperfekt.stratify(case_long, aspect, ...)` on the long table from `imperfekt.case_metrics(df)` |
| group comparison inside `run_grouped_analysis` | `imperfekt.compare_groups(case_long, groups)`; `run_grouped_analysis(analysis_mode="metrics")` no longer fills `group_results` |
| `case_metrics()` running `column_statistics()` / `gap_statistics()` / `row_statistics()` / `interval_statistics()` first | call those explicitly if you need their results |
| `preliminary/case_metrics.py`, `compute_case_value_metrics` | `preliminary/case.py`, `case.case_metrics` |
| pooled cohort figures (`*_summary.csv`, `cs_overall_statistics`, `gs_gap_dominant`, `rs_overall_statistics`, `ins_global_statistics`) | `imperfekt.summarize(case_long)` |
| per-case tables `cs_case_level_statistics`, `rs_case_level_statistics`, `ins_case_statistics`, `ea_case_entropy_adherence` | `results.cm_case_metrics` |
| `Irregularity.dominant_frequency()` | `interval_dominant_seconds`, `interval_adh_rate` in `case_metrics` |
| `Irregularity.run()` computing burstiness; `gs_gap_burstiness` | call `Irregularity.burstiness()` explicitly; `bu_global_burstiness` is case-weighted |
| `gap_statistics(bin_resolution_seconds=..., adherence_tolerance=...)` | pass them to `case_metrics()` |
| `Preliminary.run(lags, use, save_results)` | `run(save_results, lags, use)`; every `run()` returns `self` |
| `mwu_two_subgroups(...)` with `p_val`, `u_stat`, `significance` (also in `ws_mwu_result`, `ac_asymmetric_statistical_results`) | `cluster_col` is required; use `p_val_cluster` / `significance_cluster`; `effect_size` and CI are case-weighted |

Results change without an API change in a few places: the Markov transition matrix and
`clustered_rank_test` are case-weighted, gap entropy/adherence are null below `min_intervals`,
`interval_qcod`/`iqr_seconds` use linear quartiles, and every case appears in every aspect's
case table.

### Breaking

- **`mwu_two_subgroups` requires `cluster_col`; `p_val`, `u_stat` and `significance` are removed.**
  Only `p_val_cluster` / `significance_cluster` remain, and `effect_size` and the CI are
  case-weighted and cluster-robust. `clustered_rank_test` is case-weighted (every case counts
  equally) and also returns `effect_size`, `ci_lower`, `ci_upper`. Affects `ws_mwu_result` and
  `ac_asymmetric_statistical_results`.

### Added

- `Imperfekt.event_comparison` (also saved as `events/event_comparison.csv`) from the new
  `compare_event_imperfection`: case-weighted imperfection share in event vs. non-event rows per
  column, with CI and cluster-robust p-value.

### Changed

- Pooled tests that treat rows of the same case as independent are documented as exploratory:
  Kruskal-Wallis in `gap_returns`, χ² in `symmetric_correlation`, Little's MCAR, the MAR/MNAR
  test and the lagged asymmetric (rank-biserial) cross-correlation.
- All READMEs checked against the 1.0 API: examples import from the top-level package
  (`from imperfekt import ...`), formulas match the within-case estimators, and result fields,
  parameters and column names are up to date.

### Fixed

- `Intravariable.windowed_significance()` no longer overwrites `self.df`, so `gap_returns()` works after it.
- `little_mcar` drops rows with a null value that is not flagged in the mask (missing values under a plausibility mask) with a warning, instead of failing with a `LinAlgError`.
- `little_mcar` returns NaN for Cramér's V (one pattern) and for the p-value (no degrees of freedom) instead of dividing by zero.
- `asymmetric_correlation()` lost every pair when the data frame had columns outside `cols`
  (`extract_observations_on_conditional` expected all of them in the mask).
- `mar_mnar_test()` failed for variables without a known vital-sign normal range (any column
  names other than the built-in vitals); the severity indicator is then 0.
- `asymmetric_correlation()` with a renderer printed "Error analyzing ..." (and skipped the p-value)
  when the lag-0 correlation was undefined, e.g. for a variable that is never missing.

## 0.10.0

### Breaking

- **`IntravariableImperfection` is now `Intravariable`, `IntervariableImperfection` is now
  `Intervariable`.** No aliases.
- **`run()` of `Preliminary` takes `save_results` first** (`run(save_results, lags, use)`). All
  four aspects' `run()` return `self` and report a failing sub-analysis with an error panel
  instead of stopping (`Preliminary` and `Intervariable` included).
- **`Irregularity` sorts its frame by (id, clock) and adds `clock_no`** like the other aspects;
  it has the new parameter `clock_no_col`. Its `df` and `save_path` are converted the same way.
- **`generate_html_report()` of `Irregularity` warns** instead of not existing.
- **The pooled `*_summary.csv` files and `_build_summary()` are removed** from
  `Intravariable`, `Intervariable` and `Irregularity`. The cohort
  figures now come from the case-level metrics, where every case counts equally
  (`imperfekt.summarize`, see below). The individual test results (Kruskal-Wallis, Mann-Whitney,
  Markov, MCAR, MAR/MNAR, symmetric correlation) are still written to their own files.
- **`Irregularity.dominant_frequency()` is removed**, with `domf_frequency_summary`,
  `domf_bin_counts`, the `domf_interval_frequency_bar` plot, `compute_dominant_frequency` and
  `plot_interval_frequency_bar`. Use `interval_dominant_seconds` and `interval_adh_rate` of
  `case_metrics`.
- **Pooled result fields are removed:** `cs_overall_statistics` (and `analyze_column_imperfection`),
  `gs_gap_dominant` (and `compute_gap_dominant_length`), `rs_overall_statistics` (and
  `analyze_row_imperfection`), `ins_global_statistics` (and `compute_global_interval_statistics`).
  The HTML reports no longer show the overall tables; their case-level parts remain.
- **`Intravariable.gap_statistics()` no longer takes `bin_resolution_seconds` and
  `adherence_tolerance`**, and `gs_bin_resolution_seconds` / `gs_adherence_tolerance` are removed.
  `case_metrics()` still takes them.
- **`entropy_adherence` returns an additional `dominant_seconds` column.**
- **One case table per aspect:** `cs_case_level_statistics` (and `analyze_column_imperfection_per_id`,
  the `threshold` parameter of `column_statistics()`), `rs_case_level_statistics` (and
  `analyze_row_imperfection_per_id`), `ins_case_statistics` (and `compute_case_interval_statistics`)
  and `ea_case_entropy_adherence` (with `Irregularity.case_entropy_adherence()` and
  `compute_case_interval_entropy_adherence`) are removed. Use `results.cm_case_metrics`.
  `column_statistics()`, `row_statistics()` and `interval_statistics()` still draw their plots,
  now from `cm_case_metrics`, which they compute (without saving) if it is missing; their
  per-case CSVs are gone. The HTML reports read `cm_case_metrics` as well.
- **The Markov transition matrix is case-weighted:** every case's transitions count
  1 / (its number of transitions), so the matrix is pooled over cases with every case weighted
  equally. `transition_counts` stays the raw count; `steady_state` comes from the weighted matrix.
  `compute_case_markov_p11` is removed (unused).
- **`Irregularity.run()` no longer calls `burstiness()`;** call it explicitly. `bu_global_burstiness`
  is one row (`n_cases`, `median`, `mean`) over the cases' burstiness coefficients with at least
  3 intervals, instead of a pooled coefficient. `gs_gap_burstiness` and `compute_gap_burstiness`
  are removed.

### Added

- `imperfekt.analysis.aspect.Aspect`, the base class of `Preliminary`, `Intravariable`,
  `Intervariable` and `Irregularity` (input preparation, paths, case-metrics persistence, HTML
  report).
- `imperfekt.analysis.utils.masking.build_mask`, the single place that builds the missingness or
  plausibility mask.
- **`case_metrics(..., extended=True)`** (on `imperfekt.case_metrics`, `Imperfekt.case_metrics`,
  `Intravariable.case_metrics` and `intravariable.case.case_metrics`) adds `gap_cv`
  and `gap_qcod`, the dispersion of each case's gap lengths. Default output is unchanged.
  `EXTENDED_METRICS` lists them; `stratify` ignores them, `compare_groups` and `summarize` include
  them when present.
- **`imperfekt.summarize(case_long)`** describes the whole cohort from the long case-metrics
  table: one row per (aspect, variable, metric) with `n`, `n_defined`, `pct_defined`, `mean`,
  `std`, `median`, `q25`, `q75`, `min`, `max`, `whisker_low` and `whisker_high`. It is the group
  comparison's descriptives with the cohort as a single group.
- **Four descriptive level metrics:** `gap_median_seconds`, `gap_dominant_seconds`,
  `interval_median_seconds` and `interval_dominant_seconds`. They are in `case_metrics` and the
  classes' `CASE_METRIC_COLS`, but `stratify` and `compare_groups` ignore them.
- **`case_metrics(save_results=True)` also writes `case_metrics/case_summary.csv`** in all four
  aspect classes.

## 0.9.0

### Breaking

- **`imperfekt/analysis/preliminary/case_metrics.py` is now `preliminary/case.py`, and
  `compute_case_value_metrics` is `case.case_metrics`.** The case-level math of every aspect
  lives in a pure `case.py` (no plots, files or output); the aspect classes call it directly.
- **The classes' `case_metrics()` no longer run other analyses first.**
  `IntravariableImperfection.case_metrics()` does not run `column_statistics()` or
  `gap_statistics()`, `IntervariableImperfection.case_metrics()` not `row_statistics()`, and
  `Irregularity.case_metrics()` not `interval_statistics()`; so those results (and their plots)
  are no longer filled as a side effect. Call them explicitly if you need them.
  `gap_statistics.compute_case_gap_metrics` is removed; its
  entropy, adherence and centroid are computed in `intravariable/case.py`.
- **Every case appears in every aspect.** Case metrics of `Irregularity` (cases with at most
  one occasion) and of `IntervariableImperfection` with `rows="occasions"` (cases without
  occasion) used to be missing; the top-level table now has a row for every case, and for
  every (case, variable) pair in the per-variable aspects, with null where a metric is
  undefined. `Irregularity.case_metrics()` keeps a row (all null) for such cases.
- **Entropy and adherence share one implementation with a minimum count.** Gap entropy and
  gap adherence are now null for fewer than `min_intervals` (default 2) gaps, as the interval
  metrics already were, instead of entropy 0 / adherence 1 for a single gap.
  `IntravariableImperfection.case_metrics()` has the new parameter `min_intervals`.
- **`interval_qcod` and `iqr_seconds` use linear interpolation.** `Irregularity` used
  `nearest` for the quartiles, unlike `value_iqr` and `gap_qcod`; the per-case interval
  QCOD and IQR change for short interval series.
- **`indicated_centroid` is defined for cases with fewer than two observed values.** It is
  computed whenever a value is missing and the case has a time span, no longer depends on the
  gap table and no longer assumes the clock-number column is called `clock_no`.
- **Strata are no longer part of the classes.** The `stratify` parameter of the four
  `case_metrics()` methods, `assign_strata()` and `assign_strata_cross_variable()` of the
  classes and the constants `STRATUM_COL`, `COMPLETE_COL`, `CROSS_VARIABLE_STRATUM_COL` and
  `INVERTED_AXES` are removed, as are the axis and stratum columns of `cm_case_metrics`, the
  strata part of the `Irregularity` summary and the results fields `cm_pairwise_correlations`
  and `cm_cross_variable_correlations`. Use `imperfekt.stratify` on the long table instead.
- **`run_grouped_analysis(analysis_mode="metrics")` does not fill `group_results`.** It computes
  the case metrics once for the whole cohort and compares the groups with `compare_groups`; the
  per-group `Imperfekt` objects exist only in `analysis_mode="full"`. In `full` mode the cheap
  path no longer assigns strata.
- **Removed the example `examples/scripts/run_composite_score.py`**; `run_case_metrics.py`
  covers it and now uses `stratify`.

### Added

- **`imperfekt.case_metrics(df, ...)`** returns the case-level metrics of all four aspects as
  one long table `id | aspect | variable | metric | value` (`value` is Float64, `variable` is
  null for intervariable and irregularity). `Imperfekt.case_metrics()` does the same on the
  object's mask (including the cohort plausibility mask) and stores it in
  `case_metrics_table`. `cross_aspect_correlation` is built on this table.
- **`imperfekt.stratify(case_long, aspect, variable=None, thresholds=None, id_col="id")`**
  assigns the quadrants Q_alpha to Q_delta (and Q_complete) from the long case-metrics table
  for `"intravariable"` (one variable per call), `"intervariable"`, `"irregularity"` and
  `"cross_variable"`. It returns `(labels, thresholds)`; passing the thresholds back applies
  them unchanged, e.g. fitted on a training cohort and applied to a test cohort.
- **`imperfekt.compare_groups(case_long, groups, ...)`** tests the case metrics between groups
  on the long table and returns `(descriptives, results, posthoc)`, with the FDR correction per
  family and the post-hoc gating that `run_grouped_analysis` used to do internally.

### Fixed

- **Group and event analyses no longer share the `cols` list with the parent object.** The
  child `Imperfekt` objects received the same list, so `_initial_check()` removing a column
  that is not in a subset also removed it from the parent. They now get a copy.
- **Corrected docstrings for `max_pair_overlap` and `pattern_entropy`.** `max_pair_overlap` is
  0, not null, without co-imperfection; `pattern_entropy` is 0, not null, for a single
  imperfect row. The behaviour is unchanged.

## 0.8.0

### Fixed

- **The autocorrelation of the imperfection indicator now centres within each case.**
  `acf()` used the mean of the whole cohort, so cases that are missing at different overall
  rates produced a spurious autocorrelation (cases with 90 % and 5 % missingness and no
  temporal dependence gave about 0.69). The estimator is now d = x - mean_case(x),
  gamma_k = sum(d_t * d_{t-k}) / n_pairs_k, gamma_0 = sum(d^2) / N, rho_k = gamma_k / gamma_0,
  where only pairs with both values present count. If every case is constant on its own the
  result is NaN for all lags with a warning instead of an error (a constant total series still
  raises). Autocorrelation numbers in Preliminary, Intravariable and Irregularity change
  compared with 0.7.3.
- **`Preliminary.correlation(use="listwise")` now computes Spearman, as documented.** It
  computed Pearson on the raw values, while `use="pairwise"` was already Spearman. Listwise
  correlations change compared with 0.7.3, also in `cheap_mode`, which uses the listwise
  default.
- **Grouped and event-based analysis with `imperfection="plausibility"` no longer refit the
  plausibility bounds per subset.** The IQR/MAD fences were recomputed for every group, so
  the same value could be plausible in one group and implausible in the cohort. The mask is
  now fitted once on the whole cohort and sliced for each group and for the event and
  non-event subsets. Plausibility results of group and event analyses change compared with
  0.7.3. `Imperfekt` takes a new optional `mask` parameter for this (internal use).
- **Breaking: unit of the event window.** `window_size` in `create_event_mask` and
  `Imperfekt.run_event_based_analysis` now takes a `timedelta` (used as is) or an `int`/`float`
  meaning seconds (for a Datetime clock; for a numeric clock the number stays in clock units).
  Before, a number was compared with a Duration and meant microseconds, so `window_size=300`
  marked only the closest row. A negative window raises `ValueError`.
- **The symmetric lagged cross-correlation of the imperfection indicators now centres within
  each case**, like the autocorrelation: dx = x - mean_case(x), dy = y - mean_case(y),
  gamma_xy(k) = sum(dx_t * dy_{t-k}) / n_pairs_k, rho = gamma_xy(k) / sqrt(gamma_xx(0) *
  gamma_yy(0)). Cases with different overall missingness no longer produce a spurious
  cross-correlation; cross-correlation numbers change compared with 0.7.3. The asymmetric
  lagged correlation is unchanged.
- **Constant columns no longer abort the analysis.** `acf()` and `lagged_cross_correlation()`
  return NaN for all lags (with a message) when a series is constant, instead of raising
  `ValueError`, which made `autocorrelation()` skip every column after it.
- **`markov_chain_summary` no longer fails for a column with only one observed state** (for
  example never missing; `IndexError` in the summary). The count matrix is always 2x2; a
  state without outgoing transitions gives NaN in `transition_matrix` (not 0) and the steady
  state is NaN.

### Changed

- Fixed polars 2.0 deprecations: `is_in` with a Series now uses `implode()`, `cut` in
  `gap_returns` is replaced by `bin_intervals(..., right_closed=True)` (same right-closed
  bins), and numpy booleans are converted to `bool` before they enter polars constructors.

- **Requires `polars>=2.0.0`** (was `>=0.20.0`). Under Polars 1.42–1.44, `concat(how="horizontal")`
  raised a DeprecationWarning; since 2.0 it requires equal heights by default, which is what
  imperfekt relies on.
- `Imperfekt.run()` now delivers `case_metrics` for all four aspects: `IntravariableImperfection.run()`
  and `IntervariableImperfection.run()` call it (they did not before), so
  `results.cm_case_metrics` is filled everywhere.
- `Irregularity.run()` computes `case_metrics` without irregularity strata (`stratify=False`),
  consistent with the other aspects; the strata columns are no longer in
  `cm_case_metrics`/the irregularity summary after `run()`. Call `case_metrics(stratify=True)`
  to get them.

### Added

- `Preliminary` and `Irregularity` are exported from the top-level package.

## 0.7.3

### Changed

- **`marmnar` no longer uses pandas.** Imputation, standardization and the quantile bins of
  the missingness-vs-lag plot are polars/numpy; sklearn gets numpy arrays. Results are
  identical: the design matrices agree to 1e-14, test results with standardization to
  1e-12. Without standardization (`standardize=False`) results can differ by up to ~1e-3 in
  the LRT statistic; that is the tolerance of the logistic-regression optimizer on the
  poorly conditioned unscaled predictors (with a tight tolerance old and new agree to 3e-7).
  The plot's bin centres now use the exact quantile edges instead of pandas' rounded labels
  (shift below 0.01 % of the axis range). This also removes the dependency on pandas'
  categorical-groupby default, which changed in pandas 3.

### Fixed

- `plot_missingness_vs_lag_quantiles` called `plt.show()` unconditionally and never closed
  its figure, so every MAR/MNAR test popped up one plot per variable even with
  `renderer=None` and leaked figures. It now shows only with a renderer
  (`temporal_mar_mnar_test(..., renderer=...)`, passed on by `mar_mnar_test()`), closes the
  figure and returns it. If all lagged values are equal (a single bin edge) it returns `None`
  instead of drawing an empty plot.
- The matplotlib upset plot no longer draws an empty, degenerate grid when the analysed rows
  contain no imperfect value (e.g. pure block missingness with `rows="occasions"`); it shows
  a short note instead.

## 0.7.2

### Fixed

- **Dendrogram failed with newer SciPy** (`AttributeError: module 'scipy.cluster.hierarchy'
  has no attribute 'distance'`, e.g. on Python 3.14). `squareform` is now imported from
  `scipy.spatial.distance` directly instead of through the no longer re-exported
  `scipy.cluster.hierarchy.distance`.
- **A variable that is never (or always) imperfect broke `symmetric_correlation()`.** Its
  mask is constant, so its phi to every other variable is NaN. The dendrogram raised
  "Distance matrix must be symmetric", which aborted the method before the chi-squared test.
  The dendrogram now leaves such variables out (with a note) and returns `None` if fewer than
  two remain; the chi-squared test returns NaN for pairs involving them instead of raising.

## 0.7.1

### Fixed

- **Asymmetric correlation lost all results with `save_results=True`.** The result dict
  contains nested statistics, which polars cannot write to CSV; the exception was caught per
  pair, so every pair silently dropped out of the results, plots and HTML report (the error
  was only printed with a renderer). The statistics are now flattened into prefixed columns
  and written to one file per pair
  (`<obs>_o_<indicated>_i_statistical_comparison_results.csv`); previously all pairs would
  have overwritten the same file.

## 0.7.0

### Changed (behaviour)

- **Effect-size confidence intervals are analytic instead of bootstrapped.**
  `mwu_two_subgroups` and the pairwise effect sizes of the Kruskal–Wallis post-hoc now use
  `cliffs_delta_ci` (Cliff's consistent variance estimator) instead of a 1000-iteration
  bootstrap. Point estimates (rank-biserial correlation = Cliff's delta) and p-values are
  unchanged; the interval bounds differ slightly (typically in the third decimal). The
  asymmetric correlation runs about 5x faster on 10k rows, more on larger data.
- `IntervariableImperfection.symmetric_correlation()` always computes
  `results.sc_symmetric_correlation`, also with `heatmap=False` and `dendrogram=False`
  (previously `None` then).
- The matplotlib upset plot hides the combination without any imperfection by default
  (`include_complete=False`), since it usually dominates the y-axis.

### Added

- **Matplotlib everywhere.** With `plot_library="matplotlib"` no plot goes through Plotly
  any more, so saving figures no longer needs Kaleido/Chrome (`plotly_get_chrome` error).
  New matplotlib versions of the MCAR upset plot, co-imperfection heatmap and dendrogram,
  Markov transition heatmap, month × hour heatmap and the preliminary correlation heatmap.
  The functions take a `library` argument; called directly they still default to Plotly.
- `mcar.upset(..., include_complete=False, max_intersections=30)` (matplotlib only).
- **Cluster-robust p-values.** `statistics_utils.clustered_rank_test`: rank-sum comparison
  with a case-clustered (CR1) standard error. `mwu_two_subgroups(..., cluster_col=...)` adds
  `p_val_cluster`, `significance_cluster` and `n_clusters`. Used by the asymmetric
  correlation and by `windowed_significance()` (summary rows `ws_mwu_p_val_cluster`,
  `ws_mwu_significance_cluster`) and shown in the HTML reports. In simulations the
  row-level Mann–Whitney test flagged an unrelated variable in 45 % of runs at α = 5 %, the
  clustered test in 3.5 %.
- **Row-set sensitivity of the co-imperfection.** With `rows="occasions"`,
  `symmetric_correlation()` also computes phi and the chi-squared p-value on every row
  (`results.sc_row_set_sensitivity`, `symmetric/row_set_sensitivity.csv`, HTML report
  section) and warns if phi differs by 0.1 or more for a pair. Restricting to occasions
  removes the rows where all variables are missing together and can bias phi downwards.
- `tests/test_co_missing_with_mar.py`: simulation of two parameters that are often missing
  together, one of them also when the other is low, with an MCAR control.

### Fixed

- `pyarrow` is now a declared dependency. polars' `.to_pandas()` needs it, and a fresh
  install failed at the start of `run()` without it.
- `_average_ranks` in the asymmetric analysis used a Python loop over all tied values; it now
  calls `scipy.stats.rankdata` (identical results).

### Note

- `p_val` / `significance` of the Mann–Whitney comparisons are unchanged and still treat
  every row as independent. With repeated measurements per case use `p_val_cluster`.

## 0.6.0

### Changed (behaviour)

- **Irregularity measures intervals between observation occasions only.** An occasion is a
  row with at least one non-null value in the analysed columns. Previously the intervals were
  taken between all rows, so on data resampled onto a regular grid every interval equalled
  the grid step, all four case metrics (`interval_cv`, `interval_qcod`, `interval_adh_rate`,
  `interval_entropy`) had zero variance, and the group comparison silently skipped them. This
  is a correction and has no switch. Results on raw, irregular data (no all-null rows) are
  unchanged; all irregularity results on gridded data change.
- **Intervariable runs on the observation occasions by default.** See
  `intervariable_rows` below. On gridded data this changes every intervariable result,
  including the group comparison and the cross-aspect correlation; on data without all-null
  rows nothing changes.
- Cases without any observation occasion now drop out of the intervariable and irregularity
  results while remaining in the intravariable results, so case counts can differ between
  aspects.

### Added

- `Imperfekt(..., intervariable_rows="occasions")` and `IntervariableImperfection(..., rows=...)`:
  `"occasions"` (default) analyses only rows with at least one observed value, for grids that
  are a resampling artefact; `"all"` restores the previous behaviour, for grids that are the
  real measurement schedule. The setting is passed on to the instances created by
  `run_grouped_analysis` and `run_event_based_analysis`.
- `Irregularity(..., cols=...)`: the columns that define an observation occasion. Defaults
  to every column except `id_col` and `clock_col`; `Imperfekt` passes its own `cols`.
- `masking.occasion_filter(cols)`: the shared row filter.
- README section "Diagnosing block missingness": how to tell interrupted schedules from
  resampling artefacts with `rs_empty_statistics` and `dominant_frequency`.

### Note

- The all-null row statistics of `IntervariableImperfection.row_statistics()`
  (`rs_empty_statistics`, `rs_empty_case_level_statistics`) always cover every row, also with
  `rows="occasions"`, since they describe the rows that setting drops.
