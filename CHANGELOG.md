# Changelog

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
