import itertools
import traceback
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import polars as pl
from scipy.stats import spearmanr

from imperfekt.analysis.intervariable import (
    asymmetric_analysis,
    marmnar,
    mcar,
    row_statistics,
    symmetric_correlation,
)
from imperfekt.analysis.utils import (
    masking,
    pretty_printing,
    stratification,
    visualization_utils,
)
from imperfekt.config.global_settings import VITALS


class IntervariablePlots:
    def __init__(self):
        self.rs_case_level_histogram: go.Figure | plt.Figure | None = None
        self.rs_case_level_boxplot: go.Figure | plt.Figure | None = None
        self.mcar_upset_plot: go.Figure | None = None
        self.sc_lag_scatter_plot: dict[str, go.Figure | plt.Figure | None] = {}
        self.sc_correlation_heatmap: go.Figure | plt.Figure | None = None
        self.sc_correlation_dendogram: go.Figure | plt.Figure | None = None
        self.ac_multi_histogram: dict[str, go.Figure | plt.Figure | None] = {}
        self.ac_multi_boxplot: dict[str, go.Figure | plt.Figure | None] = {}
        self.ac_lag_scatter_plot: dict[str, go.Figure | plt.Figure | None] = {}


class IntervariableResults:
    def __init__(self):
        # Analytical results
        self.rs_overall_statistics: pl.DataFrame | None = None
        self.rs_case_level_statistics: pl.DataFrame | None = None
        self.rs_empty_statistics: tuple | None = None
        self.rs_empty_case_level_statistics: pl.DataFrame | None = None
        self.mcar_results: dict = {}
        self.mar_mnar_results: pl.DataFrame | None = None
        self.sc_symmetric_correlation: pl.DataFrame | None = None
        self.sc_chi2_intervariable_matrix: pl.DataFrame | None = None
        self.sc_row_set_sensitivity: pl.DataFrame | None = None
        self.sc_symmetric_crosscorrelation: dict[str, pl.DataFrame] = {}
        self.ac_asymmetric_statistical_results: dict[str, pl.DataFrame] = {}
        self.ac_asymmetric_crosscorrelation: dict[str, pl.DataFrame] = {}
        self.cm_case_metrics: pl.DataFrame | None = None
        self.cm_pairwise_correlations: pl.DataFrame | None = None
        # Plots
        self.plots = IntervariablePlots()


class IntervariableImperfection:
    """
    A class to analyze intervariable "imperfection" on a Polars DataFrame. Imperfection refers to missingness, noise etc. things that can be indicated using a binary mask.
    It provides methods to analyze row completeness, co-imperfection, cross-correlation and asymmetric observations on imperfect data.
    It also includes the visualization of imperfection over time per subject.
    The results can be saved to a specified path.

    Parameters:
        df (pl.DataFrame): The DataFrame to analyze.
        imperfection (str): The type of imperfection to analyze (e.g., "missingness").
        mask_df (pl.DataFrame): A DataFrame with binary values indicating imperfection (1 for missing/noisy/indicated, 0 for present/normal/expected). Can be used for custom imperfection analysis.
        id_col (str): The column name for the ID.
        clock_col (str): The column name for the clock.
        clock_no_col (str): The column name for the clock number.
        cols (list): The list of columns to analyze for imperfection.
        alpha (float): The significance level for hypothesis testing.
        save_path (Path): The path to save the results.
        plot_library (str): The plotting library to use ('matplotlib' or 'plotly').
        renderer (str): The renderer to use for visualizations.
        plausibility_method (str | None): Outlier method for the plausibility mask: ``"iqr"``
            (default), ``"mad"``, or ``None``. Only used if mask_df is None.
        plausibility_threshold (float): IQR multiplier or MAD Z-score cutoff. Defaults to 1.5.
        plausibility_scope (str): ``"global"`` or ``"per_id"`` bounds for the statistical method.
        plausibility_missing_as (str): How to treat originally-missing values in the
            plausibility mask.
        plausibility_reference_ranges (dict | None): Hard domain bounds per column, e.g.
            ``{"heart_rate": (0, 300)}``.
        rows (str): Which rows every intervariable analysis is computed on.

            ``"occasions"`` (default): only rows with at least one non-null value in
            ``cols``, i.e. the actual measurement times. Use this when the time grid is
            a resampling artefact, e.g. irregular measurements upsampled onto a
            1-minute grid. There, an all-null row only says that nothing was measured
            in that minute; keeping it lets the "everything missing" pattern dominate
            and mixes measurement frequency into the per-measurement completeness.

            ``"all"``: every row. Use this when the grid is the real measurement
            schedule, e.g. a monitor with fixed sampling slots, where an all-null row
            carries information (a detached sensor, a dropped transmission). If you
            suspect block missingness (all variables dropping out together), use
            ``"all"``: with ``"occasions"`` those rows are not occasions, so the
            whole-row co-missingness pattern does not appear in any intervariable
            result.

            Occasions are defined on the raw values in ``df``, not on the imperfection
            mask: in plausibility mode a row of measured but implausible values is an
            occasion. With ``"occasions"`` lags in the lagged analyses count occasions
            rather than grid steps, and cases without any occasion drop out of every
            intervariable result. The ``clock_no_col`` values are kept (not renumbered),
            so they still refer to the row's position in the original frame. The
            all-null row statistics of ``row_statistics()`` always cover every row: they
            show how many rows the restriction drops. To decide between the two
            settings, see "Diagnosing block missingness" in the README.

            Bias of ``"occasions"`` in the symmetric co-imperfection: keeping only rows
            with at least one observed value is a selection on the masks themselves. It
            removes exactly the rows where all variables are missing together, so
            variables that are missing independently of each other can show a clearly
            negative phi (in a simulation with an MCAR control variable -0.13 on
            occasions versus -0.005 on all rows). ``symmetric_correlation()`` therefore
            also reports phi and the chi-squared p-value on every row
            (``results.sc_row_set_sensitivity``); a large difference means the row
            choice drives the result for that pair.

    Methods:
        __init__(...):
            Initializes the IntervariableImperfection class with the parameters above.
        row_statistics(save_results):
            Analyzes row completeness in the DataFrame, including all-null rows and row-wise imperfection statistics.
        symmetric_correlation(save_results):
            Analyzes co-imperfection in the DataFrame, including pairwise imperfection statistics and correlation.
        mcar_test(save_results):
            Performs Little's MCAR test on the DataFrame to check if the imperfect data is completely at random (MCAR).
        mar_mnar_test(save_results):
            Performs MAR/MNAR test on the DataFrame to check if the missing data is missing at random (MAR) or not missing at random (MNAR).
        symmetric_lagged_cross_correlation(save_results, max_lag):
            Analyzes lagged cross-correlation in the DataFrame, including the calculation of cross-correlations between pairs of columns.
        asymmetric_correlation(save_results, max_lag):
            Analyzes asymmetric missing-observation correlations, comparing missing patterns of one variable with observed values of another.
        asymmetric_lagged_cross_correlation(save_results, max_lag):
            Analyzes asymmetric lagged cross-correlation between pairs of columns, focusing on missing vs observed values.
        visualize_missingness(save_results):
            Visualizes the missingness over time per subject, showing the percentage of imperfect values for each
            variable over time.
        run(save_results,lagged_crosscorr_max_lag,asymmetric_analysis_window_size,asymmetric_analysis_window_location,
                asymmetric_analysis_window_exclude_imperfect_ts,asymmetric_analysis_window_get_unique):
            Runs all analyses in the IntervariableImperfection class, including row completeness, co-imperfection,
            Little's MCAR test, asymmetric observations on imperfect data, lagged cross-correlation,
            and visualization of missingness.

        _path(sub_path):
            Helper method to generate a full path for saving results.
        _generate_clock_no_col():
            Helper method that generates a clock number column if it does not exist in the DataFrame.
    """

    # --- Class-level configuration ---------------------------------------------

    # Canonical case-level intervariable metrics, one row per case (across all variables).
    CASE_METRIC_COLS: list[str] = [
        "avg_indicated_pct",
        "co_concentration",
        "breadth",
        "max_pair_overlap",
        "pattern_entropy",
    ]
    # Axes where a *lower* value means *more* imperfect (none for intervariable — all higher = more imperfect)
    INVERTED_AXES: frozenset = frozenset()
    # Output column of assign_strata, and the metric identifying zero-imperfection rows
    STRATUM_COL: str = "intervariable_stratum"
    COMPLETE_COL: str = "avg_indicated_pct"

    def __init__(
        self,
        df: pl.DataFrame,
        imperfection: str = "missingness",
        mask_df: pl.DataFrame | None = None,
        id_col: str = "id",
        clock_col: str = "clock",
        clock_no_col: str = "clock_no",
        cols: list | None = None,
        alpha: float = 0.05,
        save_path: Path | None = None,
        plot_library: str = "matplotlib",
        renderer: str | None = "notebook_connected",
        plausibility_method: str | None = "iqr",
        plausibility_threshold: float = 1.5,
        plausibility_scope: str = "global",
        plausibility_missing_as: str = "ignore",
        plausibility_reference_ranges: dict | None = None,
        rows: str = "occasions",
    ):
        if rows not in {"occasions", "all"}:
            raise ValueError(f"rows must be 'occasions' or 'all', got {rows!r}")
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
        self._generate_clock_no_col()
        self.cols = cols or [c for c in df.columns if c not in {id_col, clock_col, clock_no_col}]

        # Binary indicator mask for imperfection
        self.imperfection = imperfection
        if mask_df is not None:
            self.mask = mask_df
        elif imperfection == "missingness":
            self.mask = masking.create_missingness_mask(
                df=self.df,
                id_col=self.id_col,
                clock_col=self.clock_col,
                clock_no_col=self.clock_no_col,
                cols=self.cols,
            )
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
        self.save_path = Path(save_path) if save_path else None

        # Plotting library
        if plot_library not in ["matplotlib", "plotly"]:
            raise ValueError(
                f"Unsupported plot library: {plot_library}. Supported libraries: 'matplotlib', 'plotly'."
            )
        self.plot_library = plot_library

        # Plotly rendering
        self.renderer = renderer

        # Results
        self.results = IntervariableResults()

        # Analysis parameters init
        self.sc_max_lag: int = 10
        self.ac_max_lag: int = 10

        # Restrict df and mask to the same row set, so every method below shares it. The
        # mask is built on the full frame first, so cohort-fitted plausibility bounds do
        # not depend on this choice. The all-null row statistics are the one exception:
        # they describe the rows the restriction removes, so they keep the full mask.
        self.rows = rows
        self._full_mask = self.mask
        if rows == "occasions":
            self._restrict_to_occasions()

    def row_statistics(self, save_results: bool = True, analyze_all_null_rows: bool = True):
        """Analyzes row completeness in the DataFrame, including all-null rows and row-wise imperfection statistics.

        The all-null row statistics (rs_empty_statistics, rs_empty_case_level_statistics)
        are always computed on every row, whatever ``rows`` is set to: with "occasions"
        they would be zero by construction in missingness mode, and on every row they
        show how many rows the occasion restriction drops and how those rows are
        distributed over the cases — the first place to look for block missingness. The
        row-wise imperfection statistics use the ``rows`` setting like every other method.

        Parameters:
            save_results (bool): Whether to save the results to files. Defaults to True.
            analyze_all_null_rows (bool): Whether to compute the all-null row statistics.

        Returns:
            self: Returns the instance of IntervariableImperfection for method chaining.
        """
        new_path_level_name = "row_statistics"
        if self.save_path and save_results:
            path = self.save_path / new_path_level_name
            path.mkdir(parents=True, exist_ok=True)

        if analyze_all_null_rows:
            # 1. All-null rows overall
            self.results.rs_empty_statistics = row_statistics.analyze_all_null_rows(
                mask_df=self._full_mask,
                cols=self.cols,
                id_col=self.id_col,
                clock_col=self.clock_col,
                clock_no_col=self.clock_no_col,
                save_path=self._path(f"{new_path_level_name}/all_null_rows_stats.csv")
                if self.save_path
                else None,
                save_results=save_results,
            )
            if self.renderer and self.results.rs_empty_statistics is not None:
                pretty_printing.rich_info(
                    f"All null rows: {self.results.rs_empty_statistics[0]}, Percentage: {self.results.rs_empty_statistics[1]:.4f}%\n"
                )

            # 2. All-null rows per ID
            self.results.rs_empty_case_level_statistics = (
                row_statistics.analyze_all_null_rows_per_id(
                    mask_df=self._full_mask,
                    cols=self.cols,
                    id_col=self.id_col,
                    clock_col=self.clock_col,
                    clock_no_col=self.clock_no_col,
                    save_path=self._path(f"{new_path_level_name}/all_null_rows_per_id_stats.csv"),
                    save_results=save_results,
                )
            )
            if self.renderer:
                print("All null rows per ID:")
                print(
                    self.results.rs_empty_case_level_statistics.describe(interpolation="linear"),
                    "\n",
                )

            visualization_utils.plot_histogram(
                self.results.rs_empty_case_level_statistics,
                x="null_vitals_pct",
                title="All Null Vitals Percentage (per ID)",
                xaxis_title="All Null Vitals Percentage",
                yaxis_title="#Cases",
                renderer=self.renderer,
                save_path=self._path(f"{new_path_level_name}/null_vitals_pct_per_id_histogram.png"),
                library=self.plot_library,
                save_results=save_results,
            )
            visualization_utils.plot_boxplot(
                self.results.rs_empty_case_level_statistics,
                y="null_vitals_pct",
                title="All Null Vitals Boxplot (per ID)",
                yaxis_title="All Null Vitals Percentage",
                boxpoints="false",
                renderer=self.renderer,
                save_path=self._path(f"{new_path_level_name}/null_vitals_pct_per_id_boxplot.png"),
                save_results=save_results,
                library=self.plot_library,
            )

        # 3. Row-wise imperfect-variable completeness
        self.results.rs_overall_statistics = row_statistics.analyze_row_imperfection(
            mask_df=self.mask,
            cols=self.cols,
            id_col=self.id_col,
            clock_col=self.clock_col,
            clock_no_col=self.clock_no_col,
            save_path=self._path(f"{new_path_level_name}/row_completeness_stats.csv")
            if self.save_path
            else None,
            save_results=save_results,
        )

        if self.renderer and self.results.rs_overall_statistics is not None:
            print("Row Completeness Stats:")
            print(
                self.results.rs_overall_statistics.describe(interpolation="linear"),
                "\n",
            )

        if self.results.rs_overall_statistics is not None:
            visualization_utils.plot_histogram(
                self.results.rs_overall_statistics,
                x="indicated_vars_pct",
                title="Imperfect Variables Per Row Percentage",
                xaxis_title="Imperfect Variables Percentage",
                yaxis_title="#Cases",
                renderer=self.renderer,
                save_path=self._path(f"{new_path_level_name}/indicated_vars_pct_histogram.png"),
                save_results=save_results,
                library=self.plot_library,
            )
        if self.results.rs_overall_statistics is not None:
            visualization_utils.plot_histogram(
                self.results.rs_overall_statistics,
                x="indicated_vars_pct",
                title="Imperfect Variables Per Row Percentage",
                xaxis_title="Imperfect Variables Percentage",
                yaxis_title="#Cases",
                renderer=self.renderer,
                save_path=self._path(f"{new_path_level_name}/indicated_vars_pct_histogram.png"),
                save_results=save_results,
                library=self.plot_library,
            )

        # 4. Imperfect-variable stats per ID
        self.results.rs_case_level_statistics = row_statistics.analyze_row_imperfection_per_id(
            mask_df=self.mask,
            cols=self.cols,
            id_col=self.id_col,
            clock_col=self.clock_col,
            clock_no_col=self.clock_no_col,
            save_path=self._path(f"{new_path_level_name}/row_completeness_per_id_stats.csv")
            if self.save_path
            else None,
            save_results=save_results,
        )

        if self.renderer:
            print("Row Completeness Stats (per ID):")
            print(
                self.results.rs_case_level_statistics.describe(interpolation="linear"),
                "\n",
            )

        case_level_histogram = visualization_utils.plot_histogram(
            self.results.rs_case_level_statistics,
            x="avg_indicated_vars_pct",
            title="Average Imperfect Variables Per Row Percentage (per ID)",
            xaxis_title="Average Imperfect Variables Percentage",
            yaxis_title="#Cases",
            renderer=self.renderer,
            save_path=self._path(
                f"{new_path_level_name}/avg_indicated_vars_pct_per_id_histogram.png"
            ),
            save_results=save_results,
            library=self.plot_library,
        )
        case_level_boxplot = visualization_utils.plot_boxplot(
            self.results.rs_case_level_statistics,
            y="avg_indicated_vars_pct",
            title="Average Imperfect Variables Per Row Boxplot (per ID)",
            yaxis_title="Average Imperfect Variables Percentage",
            renderer=self.renderer,
            save_path=self._path(
                f"{new_path_level_name}/avg_indicated_vars_pct_per_id_boxplot.png"
            ),
            save_results=save_results,
            library=self.plot_library,
        )

        self.results.plots.rs_case_level_histogram = case_level_histogram
        self.results.plots.rs_case_level_boxplot = case_level_boxplot

        return self

    def mcar_test(self, save_results: bool = True):
        """Performs Little's MCAR test on the DataFrame to check if the imperfect data is completely at random (MCAR).
        Parameters:
            save_results (bool): Whether to save the results to files. Defaults to True.

        Returns:
            pl.DataFrame: A DataFrame containing the results of Little's MCAR test.
        """
        new_path_level_name = "mcar_test"
        if self.save_path and save_results:
            path = self.save_path / new_path_level_name
            path.mkdir(parents=True, exist_ok=True)

        # Perform Little's MCAR test for imperfection association across variables
        self.results.mcar_results = mcar.mcar_test(
            df=self.df,
            mask_df=self.mask,
            id_col=self.id_col,
            clock_col=self.clock_col,
            cols=self.cols,
            alpha=self.alpha,
        )

        if self.renderer:
            print(
                "Little's MCAR Test Results - Observed vs. Imperfect Association across Variables:"
            )
            print("What patterns occur?")
            print(self.results.mcar_results["patterns"])
            print("Little's MCAR Test Summary:")
            print(
                "Across all variables together, is there any systematic structure to who is imperfect?"
            )
            print(self.results.mcar_results["little_mcar_test"])

        self.results.plots.mcar_upset_plot = mcar.upset(
            mask_df=self.mask,
            cols=self.cols,
            renderer=self.renderer,
            save_path=self._path(f"{new_path_level_name}/co_imperfection_upset_plot.png"),
            save_results=save_results,
            library=self.plot_library,
        )

        if self.save_path and save_results:
            out_path = self._path(f"{new_path_level_name}/little_mcar_test_results.csv")
            if out_path:
                patterns_csv = self.results.mcar_results["patterns"].write_csv(None, separator="\t")
                with open(out_path, "w") as f:
                    f.write("mcar_test:\n")
                    f.write(str(self.results.mcar_results["little_mcar_test"]) + "\n")
                    f.write("Patterns:\n")
                    f.write(patterns_csv)

        return self

    def mar_mnar_test(
        self,
        save_results: bool = True,
        impute_strategy: str = VITALS.IMPUTATION_VALUE_MAR_MNAR_TEST,
        standardize: bool = VITALS.STANDARDIZE_MAR_MNAR_TEST,
    ):
        """
        Performs MAR/MNAR test on the DataFrame to check if the imperfect data is missing at random (MAR) or not at random (MNAR).
        Parameters:
            save_results (bool): Whether to save the results to files. Defaults to True.
            impute_strategy (str): The imputation strategy to use. Defaults to "mean". Options are: zero, mean, median, ffill_within_id.
            standardize (bool): Whether to standardize the data. Defaults to True.
        Returns:
            self: Returns the instance of IntervariableImperfection for method chaining.
        """
        new_path_level_name = "mar_mnar_test"
        if self.save_path and save_results:
            path = self.save_path / new_path_level_name
            path.mkdir(parents=True, exist_ok=True)

        self.results.mar_mnar_results = marmnar.temporal_mar_mnar_test(
            self.df,
            self.mask,
            self.id_col,
            self.clock_col,
            self.cols,
            self.alpha,
            impute_strategy=impute_strategy,
            standardize=standardize,
            save_path=self._path(new_path_level_name),
            save_results=save_results,
            renderer=self.renderer,
        )

        if self.save_path and save_results:
            self.results.mar_mnar_results.write_csv(
                self._path(f"{new_path_level_name}/mar_mnar_test_results.csv")
            )

        return self

    def symmetric_correlation(
        self,
        save_results: bool = True,
        heatmap: bool = True,
        dendrogram: bool = True,
        chi_squared_test: bool = True,
    ):
        """Analyzes co-imperfection in the DataFrame, including pairwise imperfection statistics and correlation.

        Parameters:
            save_results (bool): Whether to save the results to files. Defaults to True.
            upset_plot (bool): Whether to create an UpSet plot for co-imperfection. Defaults to True.
            heatmap (bool): Whether to create a heatmap for co-imperfection correlation. Defaults to True.
            dendrogram (bool): Whether to create a dendrogram for co-imperfection correlation. Defaults to True.
            chi_squared_test (bool): Whether to perform Chi-squared test for imperfection association between variables. Defaults to True.

        With rows="occasions" and dropped all-null rows, phi and the chi-squared p-value are
        additionally computed on every row and stored in ``results.sc_row_set_sensitivity``
        (see the ``rows`` parameter for why). A warning is shown if phi differs by 0.1 or
        more for any pair.

        Returns:
            self: Returns the instance of IntervariableImperfection for method chaining.
        """
        new_path_level_name = "symmetric"
        if self.save_path and save_results:
            path = self.save_path / new_path_level_name
            path.mkdir(parents=True, exist_ok=True)

        # Correlation of imperfection (always computed, also without plots)
        self.results.sc_symmetric_correlation = symmetric_correlation.corr_matrix(
            self.mask,
            id_col=self.id_col,
            clock_no_col=self.clock_no_col,
            clock_col=self.clock_col,
        )

        # Sensitivity of the co-imperfection to the row set (occasions vs. all rows)
        if self.rows == "occasions" and self._full_mask.height > self.mask.height:
            sens = symmetric_correlation.row_set_sensitivity(
                mask_occasions=self.mask, mask_all=self._full_mask, cols=self.cols
            )
            self.results.sc_row_set_sensitivity = sens
            out_path = self._path(f"{new_path_level_name}/row_set_sensitivity.csv")
            if save_results and out_path:
                sens.write_csv(out_path)
            max_diff = sens["phi_difference"].abs().max() if sens.height else 0.0
            if max_diff is not None and max_diff >= 0.1:
                worst = sens.sort(pl.col("phi_difference").abs(), descending=True).row(
                    0, named=True
                )
                pretty_printing.rich_warning(
                    "Co-imperfection depends on the row set: phi("
                    f"{worst['col_i']}, {worst['col_j']}) is {worst['phi_occasions']:+.3f} on "
                    f"occasions but {worst['phi_all_rows']:+.3f} on all rows. Restricting to "
                    "occasions removes the rows where everything is missing and can bias phi "
                    "downwards; see results.sc_row_set_sensitivity and the 'rows' parameter."
                )

        if heatmap or dendrogram:
            if heatmap:
                self.results.plots.sc_correlation_heatmap = (
                    symmetric_correlation.co_imperfection_heatmap(
                        corr_matrix=self.results.sc_symmetric_correlation,
                        renderer=self.renderer,
                        save_path=self._path(f"{new_path_level_name}/co_imperfection_heatmap.png"),
                        save_results=save_results,
                        library=self.plot_library,
                    )
                )

            if dendrogram:
                self.results.plots.sc_correlation_dendogram = (
                    symmetric_correlation.co_imperfection_dendogram(
                        corr_matrix=self.results.sc_symmetric_correlation,
                        renderer=self.renderer,
                        save_path=self._path(
                            f"{new_path_level_name}/co_imperfection_dendrogram.png"
                        ),
                        save_results=save_results,
                        library=self.plot_library,
                    )
                )

        # Chi-squared test for imperfection association between variables
        if chi_squared_test:
            self.results.sc_chi2_intervariable_matrix = (
                symmetric_correlation.chi2_intervariable_imperfection_matrix(
                    mask_df=self.mask,
                    cols=self.cols,
                    save_path=self._path(f"{new_path_level_name}/chi2_intervariable.csv"),
                    save_results=save_results,
                )
            )
            if self.renderer:
                print(self.results.sc_chi2_intervariable_matrix)

        return self

    def symmetric_lagged_cross_correlation(self, save_results: bool = True, max_lag: int = 10):
        """Analyzes lagged cross-correlation in the DataFrame, including the calculation of cross-correlations between pairs of columns.

        Parameters:
            save_results (bool): Whether to save the results to files. Defaults to True.
            max_lag (int): The maximum lag to consider for cross-correlation. Defaults to 10.

        Returns:
            self: Returns the instance of IntervariableImperfection for method chaining.
        """
        self.sc_max_lag = max_lag
        new_path_level_name = "symmetric"
        if self.save_path and save_results:
            path = self.save_path / new_path_level_name
            path.mkdir(parents=True, exist_ok=True)

        for col_x in self.cols:
            for col_y in self.cols:
                if col_x == col_y:
                    continue
                try:
                    pair_key = f"{col_x}_vs_{col_y}"
                    self.results.sc_symmetric_crosscorrelation[pair_key] = (
                        symmetric_correlation.lagged_cross_correlation(
                            mask_df=self.mask,
                            col_x=col_x,
                            col_y=col_y,
                            id_col=self.id_col,
                            clock_no_col=self.clock_no_col,
                            max_lag=max_lag,
                        )
                    )

                    if self.renderer:
                        print(f"Cross-correlation between {col_x} and {col_y}:")
                        print(
                            "Lags:",
                            self.results.sc_symmetric_crosscorrelation[pair_key]["lag"],
                        )
                        print(
                            "Cross-correlations:",
                            self.results.sc_symmetric_crosscorrelation[pair_key]["crosscorr"],
                            "\n",
                        )

                    self.results.plots.sc_lag_scatter_plot[pair_key] = (
                        visualization_utils.plot_scatter(
                            x=self.results.sc_symmetric_crosscorrelation[pair_key][
                                "lag"
                            ].to_numpy(),
                            y=self.results.sc_symmetric_crosscorrelation[pair_key][
                                "crosscorr"
                            ].to_numpy(),
                            title=f"{col_x} - {col_y} Cross-Correlation",
                            xaxis_title="Lags",
                            yaxis_title="Phi coefficient",
                            renderer=self.renderer,
                            library=self.plot_library,
                            save_path=self._path(
                                f"{new_path_level_name}/{col_x}_vs_{col_y}_cross_correlation.png"
                            ),
                            save_results=save_results,
                        )
                    )

                except ValueError as e:
                    print(f"Skipping {col_x} vs {col_y}: {e}")

        if save_results and self.save_path:
            all_ccfs = pl.DataFrame(
                {"col_pair": [], "lag": [], "crosscorr": []},
                schema=pl.Schema(
                    {
                        "col_pair": pl.String(),
                        "lag": pl.Int64(),
                        "crosscorr": pl.Float64(),
                    }
                ),
            )
            for k, v in self.results.sc_symmetric_crosscorrelation.items():
                if v is None:
                    continue
                all_ccfs = pl.concat(
                    [
                        all_ccfs,
                        pl.DataFrame(
                            {
                                "col_pair": k,
                                "lag": v["lag"],
                                "crosscorr": v["crosscorr"],
                            }
                        ),
                    ],
                    how="vertical",
                )
            all_ccfs.write_csv(self._path(f"{new_path_level_name}/symmetric_crosscorrelation.csv"))

        return self

    def asymmetric_correlation(self, save_results: bool = True):
        """Analyzes asymmetric missing-observation correlations, comparing missing patterns of one variable with observed values of another.

        Parameters:
            save_results (bool): Whether to save the results to files. Defaults to True.
            max_lag (int): Maximum lag for asymmetric correlation analysis. Defaults to 10.

        Returns:
            self: Returns the instance of IntervariableImperfection for method chaining.
        """
        new_path_level_name = "asymmetric"
        if self.save_path and save_results:
            path = self.save_path / new_path_level_name
            path.mkdir(parents=True, exist_ok=True)

        # Ensure datetime format for temporal analysis
        numeric_cols = self.df.select(pl.selectors.numeric()).columns
        analysis_cols = [c for c in self.cols if c in numeric_cols]

        if not analysis_cols:
            pretty_printing.rich_warning("No numeric columns found for asymmetric analysis.")
            return self

        # Detailed statistical comparison for each missing-observation pair (asymmetric correlation and MWU)
        for indicated_col in analysis_cols:
            for obs_col in analysis_cols:
                if indicated_col == obs_col:
                    continue
                if self.renderer:
                    print(f"Analyzing: Missing {indicated_col} vs Observed {obs_col}")

                try:
                    # Comprehensive statistical comparison
                    stats_result, histogram_fig, boxplot_fig = (
                        asymmetric_analysis.asymmetric_statistical_comparison(
                            df=self.df,
                            mask_df=self.mask,
                            indicated_col=indicated_col,
                            observation_col=obs_col,
                            id_col=self.id_col,
                            clock_col=self.clock_col,
                            clock_no_col=self.clock_no_col,
                            statistical_tests=True,
                            save_path=self._path(new_path_level_name),
                            save_results=save_results,
                            renderer=self.renderer,
                            plot_library=self.plot_library,
                        )
                    )

                    pair_key = f"{indicated_col}_imperfect_vs_{obs_col}_observed"
                    self.results.ac_asymmetric_statistical_results[pair_key] = stats_result
                    self.results.plots.ac_multi_histogram[pair_key] = histogram_fig
                    self.results.plots.ac_multi_boxplot[pair_key] = boxplot_fig

                    if self.renderer:
                        print(f"  Correlation (lag=0): {stats_result['correlation']:.4f}")
                        if "conditional_stats" in stats_result:
                            print(
                                f"  When {indicated_col} missing: {obs_col} mean = {stats_result['conditional_stats']['missing_mean']:.3f}"
                            )

                        if "mannwhitney" in stats_result:
                            print(
                                f"  Mann-Whitney p-value: {stats_result['mannwhitney']['p_value']:.4f}, significant = {stats_result['mannwhitney']['p_value'] < self.alpha}"
                            )
                        print()

                except Exception as e:
                    if self.renderer:
                        print(f"  Error analyzing {indicated_col} vs {obs_col}: {e}")
                    continue

        return self

    def asymmetric_lagged_cross_correlation(self, save_results: bool = True, max_lag: int = 10):
        """Analyzes asymmetric lagged cross-correlation between pairs of columns, focusing on missing vs observed values.

        Parameters:
            save_results (bool): Whether to save the results to files. Defaults to True.
            max_lag (int): The maximum lag to consider for cross-correlation. Defaults to 10.

        Returns:
            self: Returns the instance of IntervariableImperfection for method chaining.
        """
        self.ac_max_lag = max_lag
        new_path_level_name = "asymmetric"
        if self.save_path and save_results:
            path = self.save_path / new_path_level_name
            path.mkdir(parents=True, exist_ok=True)

        # Ensure datetime format for temporal analysis
        numeric_cols = self.df.select(pl.selectors.numeric()).columns
        analysis_cols = [c for c in self.cols if c in numeric_cols]

        # Generate lagged correlation
        for indicated_col in analysis_cols:
            for obs_col in analysis_cols:
                if indicated_col == obs_col:
                    continue

                try:
                    # Generate lagged correlation for visualization
                    pair_key = f"{indicated_col}_imperfect_vs_{obs_col}_observed"
                    self.results.ac_asymmetric_crosscorrelation[pair_key] = (
                        asymmetric_analysis.asymmetric_missing_observation_lagged_correlation(
                            df=self.df,
                            mask_df=self.mask,
                            indicated_col=indicated_col,
                            observation_col=obs_col,
                            id_col=self.id_col,
                            clock_no_col=self.clock_no_col,
                            max_lag=max_lag,
                        )
                    )

                    # Visualize lagged correlations
                    self.results.plots.ac_lag_scatter_plot[pair_key] = (
                        visualization_utils.plot_scatter(
                            x=self.results.ac_asymmetric_crosscorrelation[pair_key][
                                "lag"
                            ].to_numpy(),
                            y=self.results.ac_asymmetric_crosscorrelation[pair_key][
                                "crosscorr"
                            ].to_numpy(),
                            title=f"Asymmetric Correlation: Missing {indicated_col} vs Observed {obs_col}",
                            xaxis_title="Lag",
                            yaxis_title="Rank-Biserial Correlation",
                            renderer=self.renderer,
                            save_path=self._path(
                                f"{new_path_level_name}/lagged_correlation_{indicated_col}_missing_vs_{obs_col}_observed.png"
                            ),
                            save_results=save_results,
                            library=self.plot_library,
                        )
                    )
                except Exception as e:
                    if self.renderer:
                        print(f"    Could not generate visualization: {e}")

        if save_results and self.save_path:
            # Save all asymmetric correlation results to a single CSV file
            all_ccfs = pl.DataFrame(
                {"col_pair": [], "lag": [], "crosscorr": []},
                schema=pl.Schema(
                    {
                        "col_pair": pl.String(),
                        "lag": pl.Int64(),
                        "crosscorr": pl.Float64(),
                    }
                ),
            )
            for k, v in self.results.ac_asymmetric_crosscorrelation.items():
                # replace all nulls in v with 0
                if v is None:
                    continue
                all_ccfs = pl.concat(
                    [
                        all_ccfs,
                        pl.DataFrame(
                            {
                                "col_pair": k,
                                "lag": v["lag"].to_numpy(),
                                "crosscorr": v["crosscorr"].to_numpy(),
                            }
                        ),
                    ],
                    how="vertical",
                )
            all_ccfs.write_csv(self._path(f"{new_path_level_name}/asymmetric_crosscorrelation.csv"))
        return self

    def visualize_missingness(self, save_results: bool = True) -> None:
        """Visualizes the missingness over time per subject, showing the percentage of imperfect values for each variable over time.

        Parameters:
            save_results (bool): Whether to save the results to files. Defaults to True.
        Returns:
            None: This method does not return anything, it saves the visualizations to files.
        """
        new_path_level_name = "visualize_missingness"
        if self.save_path and save_results:
            path = self.save_path / new_path_level_name
            path.mkdir(parents=True, exist_ok=True)

        matrix_full = masking.create_missingness_mask_long_table(
            df=self.df,
            cols=self.cols,
            id_col=self.id_col,
            clock_no_col=self.clock_no_col,
        )
        masking.plot_missingness_mask(
            matrix_full,
            title="Overall Missingness Heatmap",
            id_col=self.id_col,
            clock_no_col=self.clock_no_col,
            renderer=self.renderer,
            save_path=self._path(f"{new_path_level_name}/overall_imperfection_heatmap.html"),
            save_results=save_results,
        )

        for c in self.cols:
            matrix = masking.create_missingness_mask_per_col_long_table(
                self.df, col=c, id_col=self.id_col, clock_no_col=self.clock_no_col
            )
            masking.plot_missingness_mask(
                matrix,
                title=f"Missingness Heatmap for {c}",
                id_col=self.id_col,
                clock_no_col=self.clock_no_col,
                renderer=self.renderer,
                save_path=self._path(f"{new_path_level_name}/imperfection_heatmap_{c}.html"),
                save_results=save_results,
            )

    def run(
        self,
        save_results: bool = True,
        lagged_crosscorr_max_lag: int = 10,
        asymmetric_analysis_max_lag: int = 10,
    ):
        """Runs all analyses in the IntervariableImperfection class, including row completeness, co-imperfection, Little's MCAR test, asymmetric imperfection, lagged cross-correlation, and visualization of missingness.

        Parameters:
            save_results (bool): Whether to save the results to files. Defaults to True.
            lagged_crosscorr_max_lag (int): The maximum lag to consider for cross-correlation. Defaults to 10.
            asymmetric_analysis_max_lag (int): The maximum lag to consider for asymmetric missing-observation correlation. Defaults to 10.
        Returns:
            None: This method does not return anything, it runs all analyses and saves the results to files.
        """
        try:
            self.row_statistics(save_results=save_results)
        except Exception as e:
            print(traceback.format_exc())
            print(f"🚩Error in row completeness analysis: {e}")
        try:
            self.symmetric_correlation(save_results=save_results)
        except Exception as e:
            print(traceback.format_exc())
            print(f"🚩Error in co-imperfection analysis: {e}")
        try:
            self.symmetric_lagged_cross_correlation(
                save_results=save_results, max_lag=lagged_crosscorr_max_lag
            )
        except Exception as e:
            print(traceback.format_exc())
            print(f"🚩Error in cross-correlation analysis: {e}")
        try:
            self.mcar_test(save_results=save_results)
        except Exception as e:
            print(traceback.format_exc())
            print(f"🚩Error in Little's MCAR test: {e}")
        try:
            self.mar_mnar_test(save_results=save_results)
        except Exception as e:
            print(traceback.format_exc())
            print(f"🚩Error in MAR/MNAR test: {e}")
        try:
            self.asymmetric_correlation(save_results=save_results)
        except Exception as e:
            print(traceback.format_exc())
            print(f"🚩Error in asymmetric correlation analysis: {e}")
        try:
            self.asymmetric_lagged_cross_correlation(
                save_results=save_results, max_lag=asymmetric_analysis_max_lag
            )
        except Exception as e:
            print(traceback.format_exc())
            print(f"🚩Error in asymmetric lagged cross-correlation analysis: {e}")
        try:
            self.case_metrics(stratify=False, save_results=save_results)
        except Exception as e:
            print(traceback.format_exc())
            print(f"🚩Error in case metrics: {e}")
        try:
            self._build_summary(save_results=save_results)
        except Exception as e:
            print(traceback.format_exc())
            print(f"🚩Error building intervariable summary: {e}")

    def generate_html_report(
        self, report_path: str = "intervariable_report.html", title: str | None = None
    ):
        """Generates an HTML report from the analysis results."""
        if not self.save_path:
            pretty_printing.rich_warning("⚠️ Cannot generate report without a save_path.")
            return
        else:
            self.save_path = Path(self.save_path)
            self.save_path.mkdir(parents=True, exist_ok=True)

        from .html_report_generator import IntervariableHTMLReportGenerator

        # Create report generator and generate report
        report_generator = IntervariableHTMLReportGenerator(self)
        full_report_path = report_generator.generate_report(report_path, title=title)

        pretty_printing.rich_info(f"✅ Report generated at [green]{full_report_path}[/green]")

    def _path(self, subpath: str) -> Path | None:
        if self.save_path:
            return self.save_path / subpath
        return None

    def _build_summary(self, save_results: bool = True) -> pl.DataFrame:
        """Build a tall two-column (name / value) summary CSV from all sub-analysis results.

        Written to <save_path>/intervariable_summary.csv when save_results is True
        and self.save_path is set.

        Returns:
            pl.DataFrame with columns ["name", "value"] (both pl.Utf8).
        """
        rows: list[tuple[str, str | None]] = []

        def _add(name: str, value) -> None:
            rows.append((name, str(value) if value is not None else None))

        # --- Row statistics ---
        if self.results.rs_overall_statistics is not None:
            try:
                rs = self.results.rs_overall_statistics
                _add("rs_indicated_vars_pct_mean", rs["indicated_vars_pct"].mean())
                _add("rs_indicated_vars_pct_median", rs["indicated_vars_pct"].median())
                _add(
                    "rs_indicated_vars_pct_p25",
                    rs["indicated_vars_pct"].quantile(0.25, interpolation="nearest"),
                )
                _add(
                    "rs_indicated_vars_pct_p75",
                    rs["indicated_vars_pct"].quantile(0.75, interpolation="nearest"),
                )
                _add("rs_indicated_vars_pct_max", rs["indicated_vars_pct"].max())
            except Exception:
                pass

        # --- MCAR test ---
        if self.results.mcar_results is not None:
            try:
                mcar_r = self.results.mcar_results["little_mcar_test"]
                _add("mcar_test_statistic", mcar_r.get("test_statistic"))
                _add("mcar_p_value", mcar_r.get("p_value"))
                _add("mcar_cramers_v", mcar_r.get("cramers_v"))
            except Exception:
                pass

        # --- MAR/MNAR test ---
        if self.results.mar_mnar_results is not None:
            try:
                for row in self.results.mar_mnar_results.iter_rows(named=True):
                    col = row["column"]
                    _add(f"mar_mnar_{col}_lrt_statistic", row.get("lrt_statistic"))
                    _add(f"mar_mnar_{col}_p_value", row.get("p_value"))
                    auc_mar = row.get("auc_mar")
                    auc_mnar = row.get("auc_mnar")
                    auc_delta = (
                        (auc_mnar - auc_mar)
                        if (auc_mar is not None and auc_mnar is not None)
                        else None
                    )
                    _add(f"mar_mnar_{col}_auc_delta", auc_delta)
            except Exception:
                pass

        # --- Symmetric correlation (upper triangle only, col_i < col_j lexicographically) ---
        if self.results.sc_chi2_intervariable_matrix is not None:
            try:
                for row in self.results.sc_chi2_intervariable_matrix.iter_rows(named=True):
                    ci, cj = row["col_i"], row["col_j"]
                    if ci < cj:
                        _add(f"sc_{ci}__{cj}_cramers_v", row.get("cramer_v"))
                        _add(f"sc_{ci}__{cj}_p_value", row.get("p_value"))
            except Exception:
                pass

        # --- Asymmetric cross-correlation at lag 0 ---
        if self.results.ac_asymmetric_crosscorrelation:
            try:
                for pair_key, ccf_df in self.results.ac_asymmetric_crosscorrelation.items():
                    if ccf_df is None:
                        continue
                    lag0_rows = ccf_df.filter(pl.col("lag") == 0)
                    if not lag0_rows.is_empty():
                        val = lag0_rows["crosscorr"][0]
                        _add(f"ac_{pair_key}_lag0", val if val == val else None)  # NaN check
            except Exception:
                pass

        # --- Metadata ---
        _add("meta_alpha", self.alpha)

        summary = pl.DataFrame(
            {"name": [r[0] for r in rows], "value": [r[1] for r in rows]},
            schema={"name": pl.Utf8, "value": pl.Utf8},
        )

        if self.save_path and save_results:
            summary.write_csv(self.save_path / "intervariable_summary.csv")

        return summary

    @staticmethod
    def assign_strata(
        df: pl.DataFrame,
        axis_x: str,
        axis_y: str,
        x_median: float,
        y_median: float,
    ) -> pl.DataFrame:
        """
        Assign each row to an intervariable imperfection quadrant by median-bisecting two axes.

        Returns df with an added "intervariable_stratum" column
        (Q_complete / Q_alpha / Q_beta / Q_gamma / Q_delta / null).

        Q_complete is assigned to cases with avg_indicated_pct == 0 (no missingness).
        All axes: higher = more imperfect (no inverted axes).

        Thin wrapper over stratification.assign_strata() supplying this module's
        conventions.

        Parameters:
            df (pl.DataFrame): Input DataFrame containing the axis columns and avg_indicated_pct.
            axis_x (str): Column name for the x-axis metric.
            axis_y (str): Column name for the y-axis metric.
            x_median (float): Median threshold for the x-axis.
            y_median (float): Median threshold for the y-axis.
        """
        return stratification.assign_strata(
            df,
            axis_x,
            axis_y,
            x_median,
            y_median,
            stratum_col=IntervariableImperfection.STRATUM_COL,
            inverted_axes=IntervariableImperfection.INVERTED_AXES,
            complete_col=IntervariableImperfection.COMPLETE_COL,
        )

    def case_metrics(
        self,
        stratify: bool = False,
        save_results: bool = True,
    ) -> "IntervariableImperfection":
        """
        Compute the case-level intervariable imperfection metrics, one row per case.

        These describe how imperfection is distributed *across* variables within a case,
        so unlike the intravariable metrics they are computed over all variables jointly
        rather than per variable (D = number of variables, T = timestamps):

            avg_indicated_pct : mean fraction of variables imperfect per timestamp,
                                averaged over all T — on [0, 100]
            co_concentration  : the same mean, but restricted to timestamps that have at
                                least one imperfect variable — on [0, 100]
            breadth           : fraction of variables that are imperfect at some point
            max_pair_overlap  : strongest pairwise co-dropout, max over variable pairs of
                                |T_i ∩ T_j| / min(|T_i|, |T_j|)
            pattern_entropy   : Shannon entropy of the row-level co-dropout bitmask
                                patterns, normalized by log2 of the number of patterns

        With stratify=True, each case is additionally assigned to an imperfection stratum:
        Q_complete for cases with no imperfection, otherwise the Q_alpha / Q_beta /
        Q_gamma / Q_delta quadrant obtained by median-bisecting the least-correlated
        (most orthogonal) pair of the above metrics.

        Runs row_statistics() automatically if not already done.

        Results stored in:
            self.results.cm_case_metrics          — one row per case
            self.results.cm_pairwise_correlations — correlation table used to select axes,
                                                    None unless stratify=True

        Parameters:
            stratify (bool): Also assign imperfection strata. Defaults to False.
            save_results (bool): Whether to save CSVs to save_path.

        Returns:
            self: Supports method chaining.
        """
        new_path_level_name = "case_metrics"
        path = None
        if self.save_path and save_results:
            path = self.save_path / new_path_level_name
            path.mkdir(parents=True, exist_ok=True)

        if self.results.rs_case_level_statistics is None:
            self.row_statistics(save_results=save_results)

        base = row_statistics.compute_case_intervariable_metrics(
            mask_df=self.mask,
            cols=self.cols,
            id_col=self.id_col,
            clock_col=self.clock_col,
            clock_no_col=self.clock_no_col,
        )
        if base is None:
            pretty_printing.rich_warning(
                "Could not compute intervariable case metrics (no complete cases?)."
            )
            return self

        base = base.rename(
            {
                "avg_indicated_vars_pct": "avg_indicated_pct",
                "co_missingness_concentration": "co_concentration",
                "missing_variable_breadth": "breadth",
                "max_pairwise_co_missingness": "max_pair_overlap",
            }
        )

        metric_cols = [self.id_col, *self.CASE_METRIC_COLS]

        if not stratify:
            self.results.cm_case_metrics = base.select(metric_cols)
            self.results.cm_pairwise_correlations = None
            if save_results and path:
                self.results.cm_case_metrics.write_csv(path / "case_metrics.csv")
            return self

        # Axis selection and median computation are done on imperfect cases only.
        # Q_complete cases (avg_indicated_pct == 0) are structurally excluded from
        # quadrant assignment and would bias the median thresholds if included.
        imperfect_base = base.filter(pl.col("avg_indicated_pct") > 0)

        corr_table = stratification.pairwise_axis_correlations(
            imperfect_base, self.CASE_METRIC_COLS
        )
        self.results.cm_pairwise_correlations = corr_table

        # Thresholds are fitted on imperfect cases only, so Q_complete cases do not drag
        # the medians down, but every case gets labelled.
        scores, axis_x, axis_y, selected_corr = stratification.fit_and_stratify(
            base,
            fit_df=imperfect_base,
            corr_table=corr_table,
            assign_fn=self.assign_strata,
            stratum_col=self.STRATUM_COL,
            fallback_x="avg_indicated_pct",
            fallback_y="breadth",
        )

        scores = scores.select(
            [
                *metric_cols,
                "axis_x",
                "axis_y",
                "axis_pair_corr",
                "axis_x_median_threshold",
                "axis_y_median_threshold",
                "intervariable_stratum",
            ]
        )
        self.results.cm_case_metrics = scores

        if self.renderer:
            stratified = scores.filter(pl.col("intervariable_stratum").is_not_null())
            total = len(stratified)
            prevalence = (
                stratified.group_by("intervariable_stratum")
                .agg(pl.len().alias("n"))
                .with_columns((pl.col("n") / total * 100).round(1).alias("pct"))
                .sort("intervariable_stratum")
            )
            pretty_printing.rich_info(
                f"Intervariable case metrics — selected axes: {axis_x} × {axis_y} "
                f"(corr={selected_corr:.3f})"
            )
            print(prevalence)

        if save_results and path:
            scores.write_csv(path / "case_metrics.csv")
            corr_table.write_csv(path / "pairwise_axis_correlations.csv")

        return self

    def _restrict_to_occasions(self):
        """
        Drop the all-null rows from self.df and the matching rows from self.mask.

        The occasions are taken from the raw values, then matched into the mask by key:
        (id, clock_no) when the mask carries clock_no, which is unique per case, otherwise
        (id, clock).
        """
        n_rows = self.df.height
        self.df = self.df.filter(masking.occasion_filter(self.cols))
        n_dropped = n_rows - self.df.height
        if n_dropped == 0:
            return

        key = [
            self.id_col,
            self.clock_no_col if self.clock_no_col in self.mask.columns else self.clock_col,
        ]
        self.mask = self.mask.join(self.df.select(key), on=key, how="semi")
        if self.renderer:
            pretty_printing.rich_info(
                f"Intervariable: {n_dropped} of {n_rows} rows have no observed value in any "
                "analysed column and are excluded (rows='occasions')."
            )

    def _generate_clock_no_col(self):
        self.df = self.df.sort([self.id_col, self.clock_col])
        if self.clock_no_col not in self.df.columns:
            self.df = self.df.with_columns(
                pl.cum_count(self.id_col).over(self.id_col).alias(self.clock_no_col)
            )


if __name__ == "__main__":
    # -----------------------------------------------------------------------
    # Verification dataset — all expected values are hand-calculable.
    #
    # Layout: 2 patients (A, B), 10 observations each at 60-second intervals.
    #
    # hr missingness:  A=[2,3,7], B=[1,5,6]  →  6/20 = 30%
    # bp missingness:  A=[5],     B=[8]       →  2/20 = 10%
    #
    # Row-level indicated_vars (how many of {hr, bp} are missing each row):
    #   A: rows 2,3 → hr only (1); row 5 → bp only (1); row 7 → hr only (1)
    #   B: row 1 → hr only (1); rows 5,6 → hr only (1 each); row 8 → bp only (1)
    #   All other rows → 0 missing
    #   indicated_vars values: 8 rows with 1 missing, 12 rows with 0 missing
    #   mean = 8/20 = 0.4,  median = 0.0,  p25 = 0.0,  p75 = 1.0,  max = 1
    #   indicated_vars_pct: 8 rows at 50%, 12 rows at 0%
    #   mean_pct = 20%,  median_pct = 0%
    #
    # Symmetric co-imperfection: hr and bp are never both missing in the same row
    #   → chi2 = 0, cramers_v = 0, p_value = 1.0
    #
    # MCAR: with no co-occurrence, test_statistic should be near 0.
    #
    # Asymmetric lag-0: hr_imperfect_vs_bp_observed and bp_imperfect_vs_hr_observed
    #   → rank-biserial correlation at lag 0 comparing bp/hr values in missing vs
    #     observed rows; with the values chosen uniformly, expect near 0.
    # -----------------------------------------------------------------------

    from datetime import datetime
    from pathlib import Path

    base_A = datetime(2023, 1, 1, 8, 0, 0)
    base_B = datetime(2023, 1, 2, 8, 0, 0)

    from datetime import timedelta

    times_A = [base_A + timedelta(seconds=60 * i) for i in range(10)]
    times_B = [base_B + timedelta(seconds=60 * i) for i in range(10)]

    # hr: None at A[2,3,7] and B[1,5,6]
    hr_A = [70.0, 72.0, None, None, 68.0, 74.0, 71.0, None, 69.0, 73.0]
    hr_B = [65.0, None, 66.0, 67.0, 64.0, None, None, 63.0, 68.0, 65.0]

    # bp: None at A[5] and B[8]  — never co-missing with hr
    bp_A = [120.0, 118.0, 122.0, 119.0, 121.0, None, 117.0, 123.0, 120.0, 119.0]
    bp_B = [115.0, 116.0, 114.0, 117.0, 115.0, 118.0, 116.0, 119.0, None, 114.0]

    rows = [("A", times_A[i], hr_A[i], bp_A[i], i) for i in range(10)] + [
        ("B", times_B[i], hr_B[i], bp_B[i], i) for i in range(10)
    ]
    rows = [("A", times_A[i], hr_A[i], bp_A[i], i) for i in range(10)] + [
        ("B", times_B[i], hr_B[i], bp_B[i], i) for i in range(10)
    ]

    df = pl.DataFrame(
        rows,
        schema=["patient", "time", "heartrate", "blood_pressure", "clock_no"],
        orient="row",
    )

    intervariable_imperfection = IntervariableImperfection(
        df=df,
        id_col="patient",
        clock_col="time",
        clock_no_col="clock_no",
        cols=["heartrate", "blood_pressure"],
        renderer=None,
        save_path=Path("test"),
    )
    intervariable_imperfection.run(
        save_results=True, lagged_crosscorr_max_lag=5, asymmetric_analysis_max_lag=5
    )

    print("\n=== intervariable_summary.csv ===")
    print(pl.read_csv("test/intervariable_summary.csv"))
