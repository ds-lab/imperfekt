from datetime import timedelta
from pathlib import Path

import numpy as np
import polars as pl

from imperfekt.analysis import case_metrics as case_metrics_module
from imperfekt.analysis.intervariable.intervariable import IntervariableImperfection
from imperfekt.analysis.intravariable.intravariable import IntravariableImperfection
from imperfekt.analysis.irregularity.irregularity import Irregularity
from imperfekt.analysis.preliminary.preliminary import Preliminary
from imperfekt.analysis.utils import (
    group_comparison,
    masking,
    pretty_printing,
    statistics_utils,
    stratification,
    visualization_utils,
)
from imperfekt.analysis.utils.events import (
    calculate_event_percentage,
    create_event_mask,
    filter_events_df,
)


class Imperfekt:
    def __init__(
        self,
        df: pl.DataFrame,
        id_col: str = "id",
        clock_col: str = "clock",
        clock_no_col: str = "clock_no",
        cols: list | None = None,
        alpha: float = 0.05,
        save_path: Path | None = None,
        plot_library: str = "matplotlib",
        renderer: str | None = "notebook_connected",
        imperfection: str = "missingness",
        plausibility_method: str | None = "iqr",
        plausibility_threshold: float = 1.5,
        plausibility_scope: str = "global",
        plausibility_missing_as: str = "ignore",
        plausibility_reference_ranges: dict[str, tuple[int | float, int | float]] | None = None,
        intervariable_rows: str = "occasions",
        mask: pl.DataFrame | None = None,
    ):
        """
        Initializes the Imperfekt analysis and its four aspect modules.

        Rows per aspect: intravariable analyses every row, so on a resampled grid it
        reports the share of grid steps without a value. Irregularity always measures
        intervals between observation occasions (rows with at least one non-null value in
        cols). Intervariable uses the rows chosen by ``intervariable_rows``. Preliminary uses
        only observed values, so the row set does not matter there. Consequently a case
        without any occasion has null metrics in the irregularity and (with "occasions")
        intervariable case metrics, but still has a row in every aspect.

        Parameters:
            df (pl.DataFrame): The dataframe to analyze.
            id_col (str): The column representing unique identifiers.
            clock_col (str): The column representing time or clock.
            clock_no_col (str): The column representing the clock number.
            cols (list): List of columns to analyze. If None, all columns except id_col and clock_col will be used.
            alpha (float): The significance level for hypothesis testing.
            save_path (Path): Path to save results. If None, results will not be saved.
            plot_library (str): The plotting library to use ('matplotlib' or 'plotly').
            renderer (str): The renderer for Plotly visualizations.
            imperfection (str): The type of imperfection to analyze. ``"missingness"`` (default) or ``"plausibility"``.
            plausibility_method (str | None): Outlier method for plausibility mask: ``"iqr"`` (default), ``"mad"``, or ``None``.
            plausibility_threshold (float): IQR multiplier or MAD Z-score cutoff. Defaults to 1.5.
            plausibility_scope (str): ``"global"`` or ``"per_id"`` bounds for the statistical method.
            plausibility_missing_as (str): How to treat originally-missing values in the plausibility mask.
            plausibility_reference_ranges (dict | None): Hard domain bounds per column, e.g. ``{"heart_rate": (0, 300)}``.
            intervariable_rows (str): Rows the intervariable analysis runs on. ``"occasions"``
                (default) keeps only rows with at least one observed value, for a grid that
                is a resampling artefact; ``"all"`` keeps every row, for a grid that is the
                real measurement schedule. See IntervariableImperfection.__init__.
            mask (pl.DataFrame | None): Precomputed imperfection mask, used only when
                ``imperfection="plausibility"``; the plausibility bounds are then not fitted
                again. Internal, for group/event analysis: the bounds come from the whole
                cohort. Must be row-aligned with ``df`` (same rows, identified by
                ``id_col`` and ``clock_col``) and contain the columns ``cols``; otherwise a
                ValueError is raised.
        """
        if not renderer and not save_path:
            pretty_printing.rich_warning(
                "⚠️ No renderer or save_path provided. "
                "Visualizations will not be displayed or saved."
            )
        # Dataframe that will be analyzed
        self.df = df
        # Relevant columns for the analysis
        self.id_col = id_col
        self.clock_col = clock_col
        self.clock_no_col = clock_no_col
        self.cols = cols or [c for c in df.columns if c not in {id_col, clock_col, clock_no_col}]
        self._initial_check()
        self._generate_clock_no_col()

        # Imperfection type and plausibility parameters
        self.imperfection = imperfection
        self.plausibility_method = plausibility_method
        self.plausibility_threshold = plausibility_threshold
        self.plausibility_scope = plausibility_scope
        self.plausibility_missing_as = plausibility_missing_as
        self.plausibility_reference_ranges = plausibility_reference_ranges
        self.intervariable_rows = intervariable_rows

        self.missingness_mask = masking.create_missingness_mask(
            df=self.df,
            id_col=id_col,
            clock_col=clock_col,
            clock_no_col=clock_no_col,
            cols=self.cols,
        )

        if imperfection == "missingness":
            self.mask = self.missingness_mask
        elif imperfection == "plausibility" and mask is not None:
            if mask.height != self.df.height:
                raise ValueError(
                    f"mask has {mask.height} rows but df has {self.df.height}; "
                    "the mask must be row-aligned with df."
                )
            missing_cols = [
                c for c in [self.id_col, self.clock_col, *self.cols] if c not in mask.columns
            ]
            if missing_cols:
                raise ValueError(f"mask is missing required columns: {missing_cols}")
            self.mask = mask.sort([self.id_col, self.clock_col])
        elif imperfection == "plausibility":
            self.mask = masking.create_plausibility_mask(
                df=self.df,
                id_col=self.id_col,
                clock_col=self.clock_col,
                clock_no_col=self.clock_no_col,
                cols=self.cols,
                method=plausibility_method,
                threshold=plausibility_threshold,
                scope=plausibility_scope,
                missing_as=plausibility_missing_as,
                reference_ranges=plausibility_reference_ranges,
            )
        else:
            raise ValueError(
                f"Unsupported imperfection type: {imperfection!r}. "
                "Supported types: 'missingness', 'plausibility'."
            )

        self.alpha = alpha

        # Result persistence
        self.save_path = save_path
        if self.save_path is not None:
            self.save_path = Path(self.save_path)
            self.save_path.mkdir(parents=True, exist_ok=True)

        # Plotting library
        if plot_library not in ["matplotlib", "plotly"]:
            raise ValueError(
                f"Unsupported plot library: {plot_library}. Supported libraries: 'matplotlib', 'plotly'."
            )
        self.plot_library = plot_library

        # Plot rendering
        self.renderer = renderer

        self.preliminary = Preliminary(
            df=self.df,
            id_col=self.id_col,
            clock_col=self.clock_col,
            clock_no_col=self.clock_no_col,
            cols=self.cols,
            alpha=self.alpha,
            save_path=self.save_path / "preliminary" if self.save_path is not None else None,
            plot_library=self.plot_library,
            renderer=self.renderer,
        )

        self.intravariable = IntravariableImperfection(
            df=self.df,
            mask_df=self.mask,
            id_col=self.id_col,
            clock_col=self.clock_col,
            clock_no_col=self.clock_no_col,
            cols=self.cols,
            alpha=self.alpha,
            save_path=self.save_path / "intravariable" if self.save_path is not None else None,
            plot_library=self.plot_library,
            renderer=self.renderer,
        )

        self.intervariable = IntervariableImperfection(
            df=self.df,
            mask_df=self.mask,
            id_col=self.id_col,
            clock_col=self.clock_col,
            clock_no_col=self.clock_no_col,
            cols=self.cols,
            alpha=self.alpha,
            save_path=self.save_path / "intervariable" if self.save_path is not None else None,
            plot_library=self.plot_library,
            renderer=self.renderer,
            rows=self.intervariable_rows,
        )

        self.irregularity = Irregularity(
            df=self.df,
            id_col=self.id_col,
            clock_col=self.clock_col,
            cols=self.cols,
            save_path=self.save_path / "irregularity" if self.save_path is not None else None,
            plot_library=self.plot_library,
            renderer=self.renderer,
        )

        # Result Persistence
        self.group_results = {}
        self.event_results = {}

        # Group comparison results, populated by run_grouped_analysis in 'metrics' mode
        self.group_comparison_descriptives: pl.DataFrame | None = None
        self.group_comparison_results: pl.DataFrame | None = None
        self.group_comparison_posthoc: pl.DataFrame | None = None
        self.group_comparison_plots: dict = {}

        # Case-level metrics of all aspects, populated by case_metrics()
        self.case_metrics_table: pl.DataFrame | None = None

        # Cross-aspect metric orthogonality
        self.cross_aspect_correlations: pl.DataFrame | None = None
        self.cross_aspect_correlation_matrix: pl.DataFrame | None = None

    def run(
        self,
        save_results: bool = True,
        generate_html: bool = True,
        addition_to_title: str | None = None,
        cheap_mode: bool = False,
    ):
        """
        Runs the preliminary analysis, intravariable analysis, and intervariable analysis.
        To run each analysis individually and define parameters, call their respective run methods, e.g.: <imperfect_object>.preliminary.run(save_results=True,lags=10,use='pairwise').
        Access results using <imperfect_object>.preliminary.results, <imperfect_object>.intravariable.results, and <imperfect_object>.intervariable.results.
        ``case_metrics`` is computed for all four aspects (preliminary, irregularity,
        intravariable, intervariable) and available as ``results.cm_case_metrics``. The
        same metrics as one long table come from ``Imperfekt.case_metrics()``.

        Parameters:
            save_results (bool): If True, saves the results of the analysis.
            generate_html (bool): If True, generates HTML reports for the analysis.
            addition_to_title (str): Additional string to add to the title of the HTML reports.
            cheap_mode (bool): If True, runs a faster, less comprehensive analysis. Includes: DataFrame description, Observed Value Correlation, Column-level imperfection statistics, Gap statistics, Datetime statistics, Row-level imperfection statistics, MCAR test, MAR/MNAR test, Symmetric Correlation.
        """
        pretty_printing.rich_info("Starting analysis...")
        if cheap_mode:
            self.preliminary.describe_df(save_results=save_results).correlation(
                save_results=save_results
            )
            self.irregularity.interval_statistics(save_results=save_results)
            self.intravariable.column_statistics(save_results=save_results).gap_statistics(
                save_results=save_results
            ).date_time_statistics(save_results=save_results)
            self.intervariable.row_statistics(save_results=save_results).mcar_test(
                save_results=save_results
            ).mar_mnar_test(save_results=save_results).symmetric_correlation(
                save_results=save_results
            )
            pretty_printing.rich_info("Cheap mode analysis complete.")
        else:
            self.preliminary.run(save_results=save_results)
            self.irregularity.run(save_results=save_results)
            self.intravariable.run(save_results=save_results)
            self.intervariable.run(save_results=save_results)
            pretty_printing.rich_info("Full analysis complete.")
        if generate_html:
            self.generate_html_reports(addition_to_title=addition_to_title)

    def case_metrics(
        self,
        include_observed_values: bool = True,
        bin_resolution_seconds: float = 60.0,
        adherence_tolerance: float = 0.5,
        min_intervals: int = 2,
        min_obs_spread: int = 2,
        min_obs_slope: int = 2,
        slope_time_unit: str = "hour",
    ) -> pl.DataFrame:
        """
        Compute the case-level metrics of all four aspects as one long table.

        Uses the imperfection mask of this object, so with ``imperfection="plausibility"``
        the plausibility bounds are those fitted on the whole cohort. Every case appears in
        every aspect (null where a metric is undefined); see ``imperfekt.case_metrics`` for
        the layout of the table and the parameters.

        Results stored in:
            self.case_metrics_table — columns id_col, aspect, variable, metric, value

        Returns:
            pl.DataFrame: The long table, also stored on self.case_metrics_table.
        """
        self.case_metrics_table = case_metrics_module.case_metrics(
            self.df,
            id_col=self.id_col,
            clock_col=self.clock_col,
            clock_no_col=self.clock_no_col,
            cols=self.cols,
            intervariable_rows=self.intervariable_rows,
            include_observed_values=include_observed_values,
            bin_resolution_seconds=bin_resolution_seconds,
            adherence_tolerance=adherence_tolerance,
            min_intervals=min_intervals,
            min_obs_spread=min_obs_spread,
            min_obs_slope=min_obs_slope,
            slope_time_unit=slope_time_unit,
            mask=self.mask,
        )
        return self.case_metrics_table

    def run_grouped_analysis(
        self,
        annotation_col: str,
        annotation_df: pl.DataFrame | None = None,
        save_results: bool = True,
        top_n_groups: int | None = None,
        addition_to_title: str | None = None,
        cheap_mode: bool = False,
        analysis_mode: str = "metrics",  # 'full' or 'metrics'
        n_bootstrap: int = 1000,
    ):
        """
        Runs a grouped analysis based on an annotation dataframe.
        RQ: Does the imperfection analysis reveal any differences between groups?

        For each group in the annotation column, it filters the main dataframe
        and runs the complete Imperfekt analysis. Results are saved in
        subdirectories named after each group and can be retrieved under <imperfect_object>.group_results.
        To limit the number of classes/groups analyzed, use the top_n_groups parameter.

        Parameters:
            annotation_df (pl.DataFrame, optional): Dataframe with at least two columns:
                                          the id_col and the annotation_col. If None, the main dataframe is used.
            annotation_col (str): The column name in annotation_df to group by.
            save_results (bool): If True, saves the results of the analysis.
            top_n_groups (int, optional): If set, limits the analysis to the
                                          top N largest groups. Defaults to None.
            analysis_mode (str): The mode of analysis to run. Can be 'full' or 'metrics'. Defaults to 'metrics'.
                                 In 'metrics' mode the case-level metrics are compared between
                                 groups; see _check_group_differences for the method.
            n_bootstrap (int): Bootstrap resamples for the Kruskal-Wallis effect-size CI
                                 ('metrics' mode, more than two groups). The two-group effect
                                 size gets an analytic interval and does not bootstrap.

        Returns:
            None, updates the dict under <imperfect_object>.group_results.
        """
        pretty_printing.rich_info(f"Starting grouped analysis on column '{annotation_col}'...")

        if annotation_df is not None:
            if self.id_col not in annotation_df.columns:
                raise ValueError(
                    f"ID column '{self.id_col}' not found in the annotation dataframe."
                )
            if annotation_col not in annotation_df.columns:
                raise ValueError(
                    f"Annotation column '{annotation_col}' not found in the annotation dataframe."
                )

            # Keep only relevant columns and drop duplicates
            annotation_df = annotation_df.select([self.id_col, annotation_col]).unique(
                subset=[self.id_col]
            )

            merged_df = self.df.join(annotation_df, on=self.id_col, how="inner")
        else:
            if annotation_col not in self.df.columns:
                raise ValueError(
                    f"Annotation column '{annotation_col}' not found in the main dataframe."
                )
            merged_df = self.df

        # Calculate group sizes and filter for top N if requested
        group_counts = (
            merged_df.group_by(annotation_col)
            .agg(pl.n_unique(self.id_col).alias("count"))
            .sort("count", descending=True)
        )

        if top_n_groups:
            pretty_printing.rich_info(
                f"Limiting analysis to the top {top_n_groups} largest groups."
            )
            group_counts = group_counts.head(top_n_groups)

        groups = group_counts[annotation_col].to_list()

        if not groups:
            pretty_printing.rich_warning(
                "No common cases found between the main dataframe and the annotation dataframe. "
                "Grouped analysis cannot be performed."
            )
            return

        for group in groups:
            if group is None:
                pretty_printing.rich_warning(
                    "Skipping group with `None` value in annotation column."
                )
                continue

            pretty_printing.rich_info(f"Running analysis for group: {group}")
            group_df = merged_df.filter(pl.col(annotation_col) == group)

            if self.save_path and analysis_mode == "full":
                group_save_path = self.save_path / str(group)
                group_save_path.mkdir(parents=True, exist_ok=True)
            else:
                group_save_path = None

            self.group_results[group] = Imperfekt(
                df=group_df,
                id_col=self.id_col,
                clock_col=self.clock_col,
                clock_no_col=self.clock_no_col,
                cols=list(self.cols),
                alpha=self.alpha,
                save_path=group_save_path,
                plot_library=self.plot_library,
                renderer=self.renderer,
                imperfection=self.imperfection,
                plausibility_method=self.plausibility_method,
                plausibility_threshold=self.plausibility_threshold,
                plausibility_scope=self.plausibility_scope,
                plausibility_missing_as=self.plausibility_missing_as,
                plausibility_reference_ranges=self.plausibility_reference_ranges,
                intervariable_rows=self.intervariable_rows,
                mask=self.mask.filter(
                    pl.col(self.id_col).is_in(group_df[self.id_col].unique().implode())
                )
                if self.imperfection == "plausibility"
                else None,
            )

            if analysis_mode == "full":
                if not cheap_mode:
                    self.group_results[group].run(save_results=save_results)
                else:
                    self.group_results[group].preliminary.describe_df(
                        save_results=save_results
                    ).correlation(save_results=save_results).case_metrics(save_results=save_results)
                    self.group_results[group].intravariable.column_statistics(
                        save_results=save_results
                    ).gap_statistics(save_results=save_results).date_time_statistics(
                        save_results=save_results
                    ).case_metrics(stratify=True, save_results=save_results)
                    self.group_results[group].intervariable.row_statistics(
                        save_results=save_results
                    ).mcar_test(save_results=save_results).mar_mnar_test(
                        save_results=save_results
                    ).symmetric_correlation(save_results=save_results).case_metrics(
                        stratify=True, save_results=save_results
                    )
                    self.group_results[group].irregularity.case_metrics(
                        stratify=True, save_results=save_results
                    )
                if group_save_path:
                    self.group_results[group].generate_html_reports(
                        addition_to_title=f"{addition_to_title} - Group: {group}"
                    )
            elif analysis_mode == "metrics":
                # The observed-value summaries: no stratification exists to disable, since
                # there is no "more imperfect" direction for a raw measurement.
                self.group_results[group].preliminary.case_metrics(save_results=False)
                # stratify=False: the quadrant thresholds would be fitted separately per
                # group, so the resulting labels would not be comparable between groups.
                # The raw metrics are what gets compared.
                self.group_results[group].intravariable.case_metrics(
                    stratify=False, save_results=False
                )
                self.group_results[group].intervariable.case_metrics(
                    stratify=False, save_results=False
                )
                self.group_results[group].irregularity.case_metrics(
                    stratify=False, save_results=False
                )

            else:
                raise ValueError(
                    f"Unsupported analysis_mode: {analysis_mode}. Supported modes: 'full', 'metrics'."
                )

        if analysis_mode == "metrics":
            # check if groups are significantly different in their metrics and store as table including mean (and std) per metric per group
            self._check_group_differences(
                save_results=save_results,
                n_bootstrap=n_bootstrap,
            )
        pretty_printing.rich_info("Grouped analysis complete.")

    # (aspect label, attribute on Imperfekt, module class, facet column, FDR family).
    #
    # Two families, corrected separately: the observed-value metrics answer a different
    # question (does the case-mix differ?) from the imperfection metrics (does the data
    # quality differ?). Folding them into one family would inflate the q-values of the
    # primary imperfection findings purely as a side effect of also describing the cohort.
    _GROUP_COMPARISON_ASPECTS = (
        ("preliminary", "preliminary", Preliminary, "variable", "observed_values"),
        ("intravariable", "intravariable", IntravariableImperfection, "variable", "imperfection"),
        ("intervariable", "intervariable", IntervariableImperfection, None, "imperfection"),
        ("irregularity", "irregularity", Irregularity, None, "imperfection"),
    )

    def _collect_group_frames(self, attr: str) -> dict:
        """
        Gather one aspect's per-case metric frame from every group.

        The case count can differ between aspects: a case without any observation
        occasion has intravariable metrics but no irregularity or (with
        intervariable_rows="occasions") intervariable metrics. Each aspect is compared
        over the cases it has.

        Parameters:
            attr (str): Attribute name of the analysis module on each group's Imperfekt.

        Returns:
            dict: Group label -> per-case metric DataFrame.
        """
        frames = {}
        for group, imp in self.group_results.items():
            metrics = getattr(getattr(imp, attr), "results").cm_case_metrics
            if metrics is None or metrics.height == 0:
                pretty_printing.rich_warning(
                    f"No {attr} case metrics for group '{group}' — excluded from the comparison."
                )
                continue
            n_ids = metrics[self.id_col].n_unique()
            if n_ids < 3:
                pretty_printing.rich_warning(
                    f"Group '{group}' has only {n_ids} case(s) with {attr} metrics — "
                    "excluded from the comparison."
                )
                continue
            frames[str(group)] = metrics
        return frames

    def _check_group_differences(
        self,
        save_results: bool = True,
        n_bootstrap: int = 1000,
    ):
        """
        Test whether the case-level imperfection metrics differ between groups.

        RQ: does the imperfection analysis reveal any differences between groups?

        For every metric of every aspect, compares the per-case values across groups
        with a rank-based test (Mann-Whitney for two groups, Kruskal-Wallis for more),
        and reports the magnitude as an effect size with a confidence interval. For two
        groups the Hodges-Lehmann median difference gives the direction in the metric's
        own units.

        Benjamini-Hochberg FDR correction is applied per family of tests: the
        imperfection metrics (intravariable, intervariable, irregularity) and the metrics of
        the observed values (preliminary) are corrected separately (see ``_fdr_by_family``),
        across all variables and metrics within each family.
        For more than two groups, pairwise DSCF post-hoc tests run only for metrics whose omnibus survives the correction.

        Results stored in:
            self.group_comparison_descriptives — per (aspect, variable, metric, group)
            self.group_comparison_results      — per (aspect, variable, metric)
            self.group_comparison_posthoc      — per group pair; empty for two groups
            self.group_comparison_plots        — per aspect, a forest plot of the effect
                                                 sizes and a box plot of the descriptives

        Parameters:
            save_results (bool): Whether to save CSVs and figures to save_path.
            n_bootstrap (int): Bootstrap resamples for the Kruskal-Wallis eta-squared CI.
                Unused for two groups: Cliff's delta gets an analytic interval, which is
                both exact and far cheaper than bootstrapping a rank statistic.

        Returns:
            None. Updates the attributes listed above.
        """
        path = None
        if self.save_path and save_results:
            path = self.save_path / "group_comparison"
            path.mkdir(parents=True, exist_ok=True)

        descriptives, comparisons = [], []
        # Keep each aspect's frames so the post-hoc pass can re-slice them.
        aspect_frames: dict[str, tuple[dict, str | None]] = {}

        for aspect, attr, module_cls, facet_col, family in self._GROUP_COMPARISON_ASPECTS:
            frames = self._collect_group_frames(attr)
            if len(frames) < 2:
                pretty_printing.rich_warning(
                    f"Fewer than 2 usable groups for the {aspect} comparison — skipping it."
                )
                continue

            aspect_frames[aspect] = (frames, facet_col)
            metric_cols = module_cls.CASE_METRIC_COLS

            descriptives.append(
                group_comparison.describe_groups(
                    frames, metric_cols, facet_col=facet_col, aspect=aspect
                ).with_columns(pl.lit(family).alias("family"))
            )
            comparisons.append(
                group_comparison.compare_groups(
                    frames,
                    metric_cols,
                    alpha=self.alpha,
                    facet_col=facet_col,
                    aspect=aspect,
                    n_bootstrap=n_bootstrap,
                ).with_columns(pl.lit(family).alias("family"))
            )

        if not comparisons:
            pretty_printing.rich_warning(
                "No aspect had enough usable groups — no group comparison was performed."
            )
            self.group_comparison_descriptives = None
            self.group_comparison_results = None
            self.group_comparison_posthoc = None
            return

        self.group_comparison_descriptives = pl.concat(descriptives, how="vertical_relaxed")
        results = pl.concat(comparisons, how="vertical_relaxed")

        results = results.with_columns(
            pl.Series("q_value", self._fdr_by_family(results, "p_value")),
            pl.Series("definedness_q_value", self._fdr_by_family(results, "definedness_p_value")),
        ).with_columns((pl.col("q_value") < self.alpha).fill_null(False).alias("significant"))
        self.group_comparison_results = results

        self.group_comparison_posthoc = self._run_group_posthoc(results, aspect_frames)
        self.group_comparison_plots = self._plot_group_differences(
            results, self.group_comparison_descriptives, path, save_results
        )

        if save_results and path:
            self.group_comparison_descriptives.write_csv(path / "descriptives.csv")
            self.group_comparison_results.write_csv(path / "comparisons.csv")
            if self.group_comparison_posthoc.height > 0:
                self.group_comparison_posthoc.write_csv(path / "posthoc.csv")

        if self.renderer:
            self._report_group_differences(results)

    @staticmethod
    def _fdr_by_family(results: pl.DataFrame, p_col: str) -> np.ndarray:
        """
        Benjamini-Hochberg applied separately within each FDR family.

        A multiplicity correction controls the error rate over the set of hypotheses that
        answer one question. The observed-value metrics ask whether the cohorts differ;
        the imperfection metrics ask whether their data quality differs. Correcting them
        together would mean that describing the cohort more thoroughly raises the
        q-values of the imperfection findings, which is not a real loss of evidence.

        Parameters:
            results (pl.DataFrame): Comparison frame carrying a "family" column.
            p_col (str): Column of uncorrected p-values to correct.

        Returns:
            np.ndarray: q-values in the input row order; NaN where the p-value was NaN.
        """
        p_values = results[p_col].to_numpy().astype(float)
        families = results["family"].to_numpy()
        q_values = np.full(p_values.shape, np.nan)
        for family in np.unique(families):
            idx = np.flatnonzero(families == family)
            q_values[idx] = statistics_utils.benjamini_hochberg(p_values[idx])
        return q_values

    def _run_group_posthoc(
        self,
        results: pl.DataFrame,
        aspect_frames: dict,
    ) -> pl.DataFrame:
        """
        Pairwise post-hoc tests for metrics whose omnibus survived FDR correction.

        Only relevant with more than two groups — with two, the omnibus already is the
        pairwise comparison. Gating on the omnibus is what keeps the pairwise error rate
        contained; running post-hoc unconditionally would defeat it.

        Parameters:
            results (pl.DataFrame): The FDR-corrected comparison frame.
            aspect_frames (dict): aspect -> (group frames, facet column).

        Returns:
            pl.DataFrame: Pairwise comparisons with FDR-corrected q-values.
        """
        surviving = results.filter(
            (pl.col("n_groups") > 2) & pl.col("significant") & pl.col("skipped_reason").is_null()
        )
        if surviving.height == 0:
            return pl.DataFrame(
                schema={
                    **group_comparison.POSTHOC_SCHEMA,
                    "family": pl.Utf8,
                    "q_value": pl.Float64,
                }
            )

        posthoc_frames = []
        for row in surviving.iter_rows(named=True):
            frames, facet_col = aspect_frames[row["aspect"]]
            posthoc_frames.append(
                group_comparison.posthoc_pairwise(
                    frames,
                    metric=row["metric"],
                    facet_col=facet_col,
                    facet_value=row["variable"],
                    aspect=row["aspect"],
                ).with_columns(pl.lit(row["family"]).alias("family"))
            )

        posthoc = pl.concat(posthoc_frames, how="vertical_relaxed")
        if posthoc.height == 0:
            return posthoc.with_columns(pl.lit(None).cast(pl.Float64).alias("q_value"))

        # Split by family for the same reason the omnibus q-values are.
        return posthoc.with_columns(pl.Series("q_value", self._fdr_by_family(posthoc, "p_value")))

    def _plot_group_differences(
        self,
        results: pl.DataFrame,
        descriptives: pl.DataFrame,
        path: Path | None,
        save_results: bool,
    ) -> dict:
        """
        Two figures per aspect: a forest plot of effect sizes and a descriptives box plot.

        The forest plot ranks the comparisons; the box plot shows the distributions those
        comparisons were computed from, which is what tells you whether an effect is a shift
        of the whole distribution or a tail.

        Parameters:
            results (pl.DataFrame): The FDR-corrected comparison frame.
            descriptives (pl.DataFrame): The per-group descriptives frame.
            path (Path | None): Directory to save figures into.
            save_results (bool): Whether to save the figures.

        Returns:
            dict: "<aspect>_forest" / "<aspect>_descriptives" -> figure object.
        """
        plots = {}
        for aspect in results["aspect"].unique().to_list():
            aspect_results = results.filter(
                (pl.col("aspect") == aspect) & pl.col("skipped_reason").is_null()
            )
            if aspect_results.height == 0:
                continue

            effect_name = aspect_results["effect_size_name"][0]
            try:
                plots[f"{aspect}_forest"] = visualization_utils.plot_effect_size_forest(
                    aspect_results,
                    facet_col="variable",
                    title=f"{aspect.capitalize()} — group differences",
                    xaxis_title=f"{effect_name} (95% CI)",
                    reference_line=0.0,
                    library=self.plot_library,
                    renderer=self.renderer,
                    save_path=(
                        path / f"{aspect}_effect_size_forest.png" if path is not None else None
                    ),
                    save_results=save_results,
                )
            except ValueError as exc:
                pretty_printing.rich_warning(f"Could not plot {aspect} forest plot: {exc}")

            aspect_descriptives = descriptives.filter(pl.col("aspect") == aspect)
            if aspect_descriptives.height == 0:
                continue
            plots.update(
                self._plot_aspect_descriptives(aspect, aspect_descriptives, path, save_results)
            )
        return plots

    def _plot_aspect_descriptives(
        self,
        aspect: str,
        aspect_descriptives: pl.DataFrame,
        path: Path | None,
        save_results: bool,
    ) -> dict:
        """
        Box plots of one aspect's per-group distributions.

        The imperfection aspects get a single figure: their metrics are all bounded
        proportions or entropies, so putting every variable in one panel is readable.
        The observed-value metrics are in the variables' own clinical units, and a panel
        holding SpO2 (~97) beside lactate (~2) would flatten the smaller one to a line —
        so that aspect gets one figure per variable, leaving one unit per panel.

        Parameters:
            aspect (str): Aspect label.
            aspect_descriptives (pl.DataFrame): Descriptives rows for this aspect.
            path (Path | None): Directory to save figures into.
            save_results (bool): Whether to save the figures.

        Returns:
            dict: Plot key -> figure object.
        """
        if aspect == "preliminary":
            slices = [
                (
                    f"{aspect}_descriptives_{variable}",
                    f"{aspect}_descriptives_box_{variable}.png",
                    f"Observed values — {variable} per group",
                    aspect_descriptives.filter(pl.col("variable") == variable),
                    None,
                )
                for variable in aspect_descriptives["variable"].unique().sort().to_list()
            ]
        else:
            slices = [
                (
                    f"{aspect}_descriptives",
                    f"{aspect}_descriptives_box.png",
                    f"{aspect.capitalize()} — metric distributions per group",
                    aspect_descriptives,
                    "variable",
                )
            ]

        plots = {}
        for key, filename, title, frame, facet_col in slices:
            if frame.height == 0:
                continue
            try:
                plots[key] = visualization_utils.plot_descriptives_boxplot(
                    frame,
                    group_col="group",
                    metric_col="metric",
                    facet_col=facet_col,
                    title=title,
                    library=self.plot_library,
                    renderer=self.renderer,
                    save_path=(path / filename if path is not None else None),
                    save_results=save_results,
                )
            except ValueError as exc:
                pretty_printing.rich_warning(f"Could not plot {key} box plot: {exc}")
        return plots

    def _report_group_differences(self, results: pl.DataFrame):
        """Print a short summary of the comparison to the console."""
        tested = results.filter(pl.col("skipped_reason").is_null())
        skipped = results.height - tested.height

        # n_groups can differ between aspects if a group was excluded from one of them.
        group_counts = sorted(set(results["n_groups"].to_list()))
        groups_desc = "/".join(str(n) for n in group_counts)
        pretty_printing.rich_info(
            f"Group comparison: {tested.height} metric(s) tested across "
            f"{groups_desc} groups" + (f", {skipped} skipped." if skipped else ".")
        )
        # Reported per family, because the two families were corrected separately and
        # answer different questions — a combined count would misrepresent both.
        for family in sorted(set(results["family"].to_list())):
            family_tested = tested.filter(pl.col("family") == family)
            if family_tested.height == 0:
                continue
            pretty_printing.rich_info(
                f"  {family}: {int(family_tested['significant'].sum())} of "
                f"{family_tested.height} surviving FDR correction at alpha={self.alpha}"
            )
        if tested.height:
            print(
                tested.with_columns(pl.col("effect_size").abs().alias("_abs"))
                .sort("_abs", descending=True)
                .head(5)
                .select(
                    [
                        "family",
                        "aspect",
                        "variable",
                        "metric",
                        "effect_size",
                        "ci_lower",
                        "ci_upper",
                        "q_value",
                        "direction",
                    ]
                )
            )

    def _case_metric_axes(
        self, include_observed_values: bool, variables: list | None
    ) -> tuple[pl.DataFrame | None, dict]:
        """
        Pivot the long case-metric table into one case-per-row frame.

        Axis names are ``{variable}_{metric}`` for the per-variable aspects and
        ``{metric}`` for the rest, prefixed with the aspect only where two aspects would
        otherwise claim the same name. Computes the table if it does not exist yet.

        Parameters:
            include_observed_values (bool): Include the preliminary aspect's metrics.
            variables (list | None): Variables to include for the per-variable aspects.

        Returns:
            tuple: (wide frame or None, axis name -> {aspect, variable, metric}).
        """
        keep_variables = variables if variables is not None else self.cols
        if self.case_metrics_table is None:
            self.case_metrics()

        tidy = self.case_metrics_table.filter(
            pl.col("variable").is_null() | pl.col("variable").is_in(keep_variables)
        )
        if not include_observed_values:
            tidy = tidy.filter(pl.col("aspect") != "preliminary")
        if tidy.height == 0:
            return None, {}

        tidy = tidy.with_columns(
            pl.when(pl.col("variable").is_null())
            .then(pl.col("metric"))
            .otherwise(pl.col("variable") + "_" + pl.col("metric"))
            .alias("axis")
        )
        # Disambiguate only where it is actually needed, so axis names stay readable.
        tidy = tidy.with_columns(
            pl.when(pl.col("aspect").n_unique().over("axis") > 1)
            .then(pl.col("aspect") + "_" + pl.col("axis"))
            .otherwise(pl.col("axis"))
            .alias("axis")
        )

        meta = {
            row["axis"]: {
                "aspect": row["aspect"],
                "variable": row["variable"],
                "metric": row["metric"],
            }
            for row in tidy.select(["axis", "aspect", "variable", "metric"])
            .unique(maintain_order=True)
            .iter_rows(named=True)
        }
        wide = tidy.pivot(on="axis", index=self.id_col, values="value")
        return wide, meta

    def cross_aspect_correlation(
        self,
        include_observed_values: bool = False,
        variables: list | None = None,
        confidence_level: float = 0.95,
        save_results: bool = True,
    ) -> pl.DataFrame:
        """
        Spearman correlations between every pair of case-level metrics, across aspects
        to verify whether the imperfection dimensions measure distinct attributes of data quality.

        Every pair carries a Fisher-z confidence interval alongside the point estimate.
        For an orthogonality claim the interval is the substance: a rho near zero over few
        cases is an absence of evidence, not evidence of absence, and only the width tells
        the two apart.

        Cases are joined by id across aspects, and each pair uses the cases defined on
        both axes (n_complete_cases). A case without any observation occasion has null
        irregularity and (by default) intervariable metrics, so pairs involving those
        aspects can rest on fewer cases than intravariable pairs. The metrics are taken
        from ``case_metrics_table``, which is computed first if it does not exist.

        Note that some pairs are related by construction and are expected to correlate:
        ``avg_indicated_pct`` is ``co_concentration`` scaled by the fraction of imperfect
        timestamps, for instance.

        Results stored in:
            self.cross_aspect_correlations       — one row per metric pair
            self.cross_aspect_correlation_matrix — the same values as a square matrix

        Parameters:
            include_observed_values (bool): Also include the preliminary aspect's observed-
                value metrics. Off by default: they describe the measurements, not the
                imperfection, and are a separate question — the same split the grouped
                analysis makes with its two FDR families.
            variables (list | None): Restrict the per-variable aspects to these variables.
                Defaults to all analysed columns, which makes the axis count grow as
                n_variables x n_metrics.
            confidence_level (float): Coverage of the Fisher-z intervals.
            save_results (bool): Whether to save CSVs to save_path.

        Returns:
            pl.DataFrame: The pair table, also stored on self.cross_aspect_correlations.
        """
        path = None
        if self.save_path and save_results:
            path = self.save_path / "cross_aspect_correlation"
            path.mkdir(parents=True, exist_ok=True)

        joined, meta = self._case_metric_axes(include_observed_values, variables)
        axes = list(meta)

        # Schema of the cross-aspect correlation table, used to build a typed empty result.
        _CROSS_ASPECT_SCHEMA = {
            "axis_1": pl.Utf8,
            "aspect_1": pl.Utf8,
            "variable_1": pl.Utf8,
            "metric_1": pl.Utf8,
            "axis_2": pl.Utf8,
            "aspect_2": pl.Utf8,
            "variable_2": pl.Utf8,
            "metric_2": pl.Utf8,
            "pair_type": pl.Utf8,
            "corr": pl.Float64,
            "abs_corr": pl.Float64,
            "ci_lower": pl.Float64,
            "ci_upper": pl.Float64,
            "n_complete_cases": pl.Int64,
        }

        if joined is None or len(axes) < 2:
            pretty_printing.rich_warning(
                "Fewer than two case-level metrics are available — no cross-aspect "
                "correlation was computed."
            )
            self.cross_aspect_correlations = None
            self.cross_aspect_correlation_matrix = None
            return pl.DataFrame(schema=_CROSS_ASPECT_SCHEMA)

        rows = []
        for i, axis_x in enumerate(axes):
            for axis_y in axes[i + 1 :]:
                corr, n_complete = stratification.pair_corr(joined, axis_x, axis_y)
                ci_lower, ci_upper = statistics_utils.spearman_ci(
                    corr, n_complete, confidence_level
                )
                meta_x, meta_y = meta[axis_x], meta[axis_y]
                rows.append(
                    {
                        "axis_1": axis_x,
                        "aspect_1": meta_x["aspect"],
                        "variable_1": meta_x["variable"],
                        "metric_1": meta_x["metric"],
                        "axis_2": axis_y,
                        "aspect_2": meta_y["aspect"],
                        "variable_2": meta_y["variable"],
                        "metric_2": meta_y["metric"],
                        "pair_type": (
                            "within_aspect"
                            if meta_x["aspect"] == meta_y["aspect"]
                            else "cross_aspect"
                        ),
                        "corr": corr,
                        "abs_corr": float(abs(corr)) if not np.isnan(corr) else float("nan"),
                        "ci_lower": ci_lower,
                        "ci_upper": ci_upper,
                        "n_complete_cases": n_complete,
                    }
                )

        table = pl.DataFrame(rows, schema=_CROSS_ASPECT_SCHEMA).sort(
            ["abs_corr", "n_complete_cases"], descending=[True, True], nulls_last=True
        )
        self.cross_aspect_correlations = table
        self.cross_aspect_correlation_matrix = self._build_correlation_matrix(table, axes)

        if save_results and path:
            table.write_csv(path / "cross_aspect_correlations.csv")
            self.cross_aspect_correlation_matrix.write_csv(path / "correlation_matrix.csv")

        if self.renderer:
            self._report_cross_aspect_correlation(table)

        return table

    @staticmethod
    def _build_correlation_matrix(table: pl.DataFrame, axes: list[str]) -> pl.DataFrame:
        """
        Reshape the pair table into a square, symmetric correlation matrix.

        The long table is the one to analyse; this form is for plotting a heatmap and for
        dropping into a report, and carries an "axis" label column naming each row.

        Parameters:
            table (pl.DataFrame): Output of cross_aspect_correlation().
            axes (list[str]): Axis names, defining the row and column order.

        Returns:
            pl.DataFrame: An "axis" column followed by one column per axis.
        """
        lookup = {
            (row["axis_1"], row["axis_2"]): row["corr"] for row in table.iter_rows(named=True)
        }
        matrix = {"axis": axes}
        for axis_y in axes:
            matrix[axis_y] = [
                1.0
                if axis_x == axis_y
                else lookup.get((axis_x, axis_y), lookup.get((axis_y, axis_x), float("nan")))
                for axis_x in axes
            ]
        return pl.DataFrame(matrix)

    def _report_cross_aspect_correlation(self, table: pl.DataFrame) -> None:
        """Print a short summary of the metric orthogonality to the console."""
        defined = table.filter(pl.col("abs_corr").is_not_null() & pl.col("abs_corr").is_not_nan())
        undefined = table.height - defined.height
        pretty_printing.rich_info(
            f"Cross-aspect correlation: {defined.height} metric pair(s) with a defined "
            "Spearman correlation" + (f", {undefined} undefined." if undefined else ".")
        )
        if defined.height == 0:
            return

        for pair_type in ("cross_aspect", "within_aspect"):
            subset = defined.filter(pl.col("pair_type") == pair_type)
            if subset.height == 0:
                continue
            pretty_printing.rich_info(
                f"  {pair_type}: median |rho|={subset['abs_corr'].median():.3f}, "
                f"max |rho|={subset['abs_corr'].max():.3f}, "
                f"{int((subset['abs_corr'] >= 0.5).sum())} of {subset.height} at |rho| >= 0.5"
            )
        print(
            defined.head(5).select(
                [
                    "pair_type",
                    "axis_1",
                    "axis_2",
                    "corr",
                    "ci_lower",
                    "ci_upper",
                    "n_complete_cases",
                ]
            )
        )

    def run_event_based_analysis(
        self,
        events_df: pl.DataFrame,
        event_name_col: str | None = None,
        included_event_names: list | None = None,
        window_size: timedelta | int | float = 0,
        window_location: str = "both",  # 'both', 'before', 'after'
        remove_ids_without_events: bool = True,
        save_results: bool = True,
    ):
        """
        Runs event-based analysis on the specified timestamps.
        RQ: Do on-scene events (interventions) impact data imperfection?

        This method extracts a binary event mask from a event_df to split the initial df into event and non-event subsets.
        Subsequently, all analyzes that do not depend on ordered timestamps are performed and their results stored in <imperfect_object>.event_results.

        Included Analyses are:
        - Preliminary: DataFrame description, Observed Value Correlation, Normality tests.
        - Intravariable Imperfection: Column-level imperfection statistics, Datetime statistics.
        - Intervariable Imperfection: Row-level imperfection statistics, MCAR test, Symmetric and Asymmetric Correlation.

        Parameters:
            events_df (pl.DataFrame): A DataFrame containing event data with at least the ID and clock columns.
            event_name_col (str): The column name in events_df that contains event names.
            included_event_names (list): A list of event names to include in the analysis. Requires event_name_col to be set.
            window_size (timedelta | int | float): The size of the time window around each event.
                A ``timedelta`` is used as is; an ``int`` or ``float`` means seconds (for a Datetime
                clock). For a numeric clock the number is in clock units. 0 (default) marks only the
                closest row to each event. Negative values raise a ValueError.
            window_location (str): The location of the time window relative to the event ('both', 'before', 'after').
            remove_ids_without_events (bool): Whether to remove IDs that do not have any associated events.
            save_results (bool): Whether to save the results of the analysis.

        Returns:
            None, updates <imperfect_object>.event_results
        """
        pretty_printing.rich_info("Starting event-based analysis...")

        if self.id_col not in events_df.columns:
            raise ValueError(f"ID column '{self.id_col}' not found in the event dataframe.")
        if self.clock_col not in events_df.columns:
            raise ValueError(f"Clock column '{self.clock_col}' not found in the event dataframe.")

        # Create a mask based on events_df and window_size/location
        events_df = filter_events_df(
            events_df,
            event_name_col=event_name_col,
            included_event_names=included_event_names,
        )
        _, events_mask = create_event_mask(
            df=self.df,
            events_df=events_df,
            id_col=self.id_col,
            clock_col=self.clock_col,
            window_size=window_size,
            window_location=window_location,
            remove_ids_without_events=remove_ids_without_events,
        )

        event_percentage = calculate_event_percentage(events_mask)
        if self.renderer:
            pretty_printing.rich_info(
                f"Percentage of timestamps that could be affected by events: {event_percentage:.2f}%"
            )

        # Split the main dataframe into event and non-event subsets
        joined_df = self.df.join(
            events_mask.select([self.id_col, self.clock_col, "event_mask"]),
            on=[self.id_col, self.clock_col],
            how="inner",
        ).with_columns(pl.col("event_mask").fill_null(False))

        event_df = joined_df.filter(pl.col("event_mask")).drop("event_mask")
        non_event_df = joined_df.filter(~pl.col("event_mask")).drop("event_mask")

        # Slice the cohort plausibility mask the same way as df (bounds are fitted once)
        event_masks: list[pl.DataFrame | None] = [None, None]
        if self.imperfection == "plausibility":
            joined_mask = self.mask.join(
                events_mask.select([self.id_col, self.clock_col, "event_mask"]),
                on=[self.id_col, self.clock_col],
                how="inner",
            ).with_columns(pl.col("event_mask").fill_null(False))
            event_masks = [
                joined_mask.filter(pl.col("event_mask")).drop("event_mask"),
                joined_mask.filter(~pl.col("event_mask")).drop("event_mask"),
            ]

        if self.save_path:
            event_save_path = self.save_path / "events"
            event_save_path.mkdir(parents=True, exist_ok=True)
        else:
            event_save_path = None

        for df, label, child_mask in zip(
            [event_df, non_event_df], ["event", "non_event"], event_masks
        ):
            self.event_results[label] = Imperfekt(
                df=df,
                id_col=self.id_col,
                clock_col=self.clock_col,
                clock_no_col=self.clock_no_col,
                cols=list(self.cols),
                alpha=self.alpha,
                save_path=event_save_path / label if event_save_path is not None else None,
                plot_library=self.plot_library,
                renderer=self.renderer,
                imperfection=self.imperfection,
                plausibility_method=self.plausibility_method,
                plausibility_threshold=self.plausibility_threshold,
                plausibility_scope=self.plausibility_scope,
                plausibility_missing_as=self.plausibility_missing_as,
                plausibility_reference_ranges=self.plausibility_reference_ranges,
                intervariable_rows=self.intervariable_rows,
                mask=child_mask,
            )

            # Perform a speced-down run that only runs analysis that don't depend on ordered continuous data (for example gap statistics breaks by the split)
            self.event_results[label].preliminary = (
                self.event_results[label]
                .preliminary.describe_df(save_results=save_results)
                .multivariate_normality(save_results=save_results)
                .shapiro_wilk(save_results=save_results)
                .correlation(save_results=save_results)
            )
            self.event_results[label].intravariable = (
                self.event_results[label]
                .intravariable.column_statistics(save_results=save_results)
                .date_time_statistics(save_results=save_results)
            )
            self.event_results[label].intervariable = (
                self.event_results[label]
                .intervariable.row_statistics(save_results=save_results)
                .symmetric_correlation(save_results=save_results)
                .mcar_test(save_results=save_results)
                .asymmetric_correlation(save_results=save_results)
            )

            if event_save_path:
                if label == "event":
                    title = f"Event Timestamps - {event_percentage:.2f}%"
                else:
                    title = f"Non-event Timestamps - {(100 - event_percentage):.2f}%"
                self.event_results[label].generate_html_reports(addition_to_title=title)

    def generate_html_reports(self, addition_to_title: str | None = None):
        """
        Generates HTML reports for the analysis results.
        """
        self.preliminary.generate_html_report(title=addition_to_title)
        self.intravariable.generate_html_report(title=addition_to_title)
        self.intervariable.generate_html_report(title=addition_to_title)
        pretty_printing.rich_info("HTML reports generated.")

    def _generate_clock_no_col(self):
        """Generates a clock number column based on ordered timestamps (clock_col)."""
        self.df = self.df.sort([self.id_col, self.clock_col])
        if self.clock_no_col not in self.df.columns:
            self.df = self.df.with_columns(
                pl.cum_count(self.id_col).over(self.id_col).alias(self.clock_no_col)
            )

    def _path(self, subpath: str) -> Path | None:
        """Generates a full path for saving results."""
        if self.save_path is not None:
            return self.save_path / subpath
        return None

    def _initial_check(self):
        """
        Performs initial checks on the dataframe to ensure it has the necessary columns.
        Raises:
            ValueError: If required columns are missing.
        """
        if self.df.height < 50:
            pretty_printing.rich_warning(
                "The dataframe has less than 50 rows. "
                "This may not be sufficient for a meaningful analysis."
            )
        if self.id_col not in self.df.columns:
            pretty_printing.rich_warning(
                f"Column '{self.id_col}' not found in the dataframe. "
                "This column is required for analysis."
            )
        if self.clock_col not in self.df.columns:
            pretty_printing.rich_warning(
                f"Column '{self.clock_col}' not found in the dataframe. "
                "A time column is required for analysis."
            )
        else:
            ## Check if the clock_col has null values, if so remove them
            clock_null_rows = self.df.filter(pl.col(self.clock_col).is_null())
            if clock_null_rows.height > 0:
                pretty_printing.rich_warning(
                    f"Time column '{self.clock_col}' contains {clock_null_rows.height} null values. "
                    f"{clock_null_rows.height} rows with null values will be removed."
                )
                self.df = self.df.filter(pl.col(self.clock_col).is_not_null())
        ## Check if only one column is provided for analysis
        if len(self.cols) == 1:
            pretty_printing.rich_warning(
                "Only one column specified for analysis. "
                "Consider providing more columns for a comprehensive analysis."
            )
        ## Check if all values are null in a column of cols and raise a warning
        for col in self.cols:
            if col not in self.df.columns:
                pretty_printing.rich_warning(
                    f"Column '{col}' not found in the dataframe. "
                    "This column was passed in the Preliminary init. Check cols parameter."
                )
                self.cols.remove(col)
            elif self.df[col].is_null().all():
                pretty_printing.rich_warning(
                    f"Column '{col}' contains all null values / no observed values."
                )
            ## Check if all values are observed / no missing data
            elif not self.df[col].is_null().any():
                pretty_printing.rich_warning(
                    f"Column '{col}' has no missing data. Missingness analysis won't be feasible."
                )
