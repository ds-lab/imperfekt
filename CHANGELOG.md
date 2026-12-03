# Changelog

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
