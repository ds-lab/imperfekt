import traceback
from pathlib import Path

import polars as pl

from imperfekt.analysis.aspect import Aspect
from imperfekt.analysis.intravariable import autocorrelation
from imperfekt.analysis.irregularity import burstiness as burstiness_module
from imperfekt.analysis.irregularity import case as case_module
from imperfekt.analysis.utils import pretty_printing, visualization_utils


class IrregularityPlots:
    def __init__(self):
        self.ins_cv_violin = None
        self.bu_burstiness_violin = None
        self.ia_acf_plot = None


class IrregularityResults:
    def __init__(self):
        # Burstiness
        self.bu_case_burstiness: pl.DataFrame | None = None
        self.bu_global_burstiness: pl.DataFrame | None = None
        # Interval autocorrelation
        self.ia_autocorrelation: pl.DataFrame | None = None
        # Case-level irregularity metrics, one row per case
        self.cm_case_metrics: pl.DataFrame | None = None
        # Plots
        self.plots = IrregularityPlots()


class Irregularity(Aspect):
    # --- Class-level configuration ---------------------------------------------

    ASPECT = "irregularity"
    PER_VARIABLE = False

    # Canonical case-level irregularity metrics, one row per case.
    CASE_METRIC_COLS: list[str] = [
        "interval_cv",
        "interval_qcod",
        "interval_adh_rate",
        "interval_entropy",
        "interval_median_seconds",
        "interval_dominant_seconds",
    ]

    def __init__(
        self,
        df: pl.DataFrame,
        id_col: str = "id",
        clock_col: str = "clock",
        clock_no_col: str = "clock_no",
        cols: list | None = None,
        save_path: Path | None = None,
        plot_library: str = "matplotlib",
        renderer: str | None = "notebook_connected",
    ):
        """
        Initializes the Irregularity analysis class.

        Intervals are measured between observation occasions only: rows with at least one
        non-null value in ``cols``. A row in which every analysed column is null is not an
        observation (on data resampled onto a regular grid, every grid step without a
        measurement is such a row), so it does not start or end an interval. On raw,
        irregular data there are no such rows and nothing is dropped.

        Parameters:
            df (pl.DataFrame): The dataframe to analyze.
            id_col (str): The column representing unique identifiers.
            clock_col (str): The column representing time or clock. May be a Datetime
                             column or a numeric column (integer/float representing seconds).
            clock_no_col (str): The integer time-ordering column; generated if missing.
            cols (list | None): The observed value columns that define an occasion. If None,
                                all columns except id_col, clock_col and clock_no_col are used.
            save_path (Path | None): Path to save results. If None, results will not be saved.
            plot_library (str): The plotting library to use ('matplotlib' or 'plotly').
            renderer (str): The renderer for Plotly visualizations.
        """
        super().__init__(
            df=df,
            id_col=id_col,
            clock_col=clock_col,
            clock_no_col=clock_no_col,
            cols=cols,
            save_path=save_path,
            plot_library=plot_library,
            renderer=renderer,
        )

        # Results
        self.results = IrregularityResults()

        # Cached inter-observation interval DataFrame (computed lazily)
        self._delta_t_df: pl.DataFrame | None = None

    def _report_generator(self):
        from .html_report_generator import IrregularityHTMLReportGenerator

        return IrregularityHTMLReportGenerator(self)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _compute_intervals(self) -> pl.DataFrame:
        """
        Compute and cache per-case inter-observation intervals.

        Only observation occasions (rows with at least one non-null value in self.cols)
        enter the computation; all-null rows are dropped before differencing. Every
        analysis method reads its intervals from here, so they all share this row set.

        Handles both Datetime clock columns (intervals converted to seconds via
        .dt.total_seconds()) and numeric clock columns (intervals, assumed as seconds, and computed as
        a plain numeric difference, cast to Float64).

        The resulting "interval_seconds" column represents the gap between
        consecutive observations. Null values (first observation per case)
        and zero-length intervals (duplicate timestamps) are filtered out.

        Returns:
            pl.DataFrame: Sorted DataFrame with an additional "interval_seconds" column.
        """
        if self._delta_t_df is None:
            self._delta_t_df = case_module.compute_intervals(
                self.df.drop(self.clock_no_col), self.cols, self.id_col, self.clock_col
            )
        return self._delta_t_df

    # ------------------------------------------------------------------
    # Analysis methods
    # ------------------------------------------------------------------

    def interval_statistics(self, save_results: bool = True) -> "Irregularity":
        """
        Plot the distribution of the per-case interval coefficient of variation.

        The coefficient of variation (CV = std / mean) per case is the primary
        irregularity score: CV = 0 for a perfectly regular time grid, increasing
        values indicate increasing irregularity. The values are the ``interval_cv`` column
        of ``results.cm_case_metrics``, which is computed here (without saving) if
        case_metrics() has not run yet.

        Results stored in:
            self.results.plots.ins_cv_violin    — violin plot of per-case CV values

        Parameters:
            save_results (bool): Whether to save the plot to save_path.

        Returns:
            self: Supports method chaining.
        """
        new_path_level_name = "interval_statistics"
        path = None
        if self.save_path and save_results:
            path = self.save_path / new_path_level_name
            path.mkdir(parents=True, exist_ok=True)

        if self.results.cm_case_metrics is None:
            self.case_metrics(save_results=False)

        # Violin of CV values across cases (drop cases without a CV)
        cv_df = self.results.cm_case_metrics.filter(pl.col("interval_cv").is_not_null())
        if cv_df.height > 0:
            cv_violin = visualization_utils.plot_violin(
                cv_df,
                y="interval_cv",
                title="Per-Case Coefficient of Variation of Inter-Observation Intervals",
                yaxis_title="CV (std / mean)",
                library=self.plot_library,
                renderer=self.renderer,
                save_path=self._path(f"{new_path_level_name}/cv_violin.png"),
                save_results=save_results,
            )
            self.results.plots.ins_cv_violin = cv_violin

        return self

    def burstiness(self, save_results: bool = True) -> "Irregularity":
        """
        Compute the burstiness coefficient B per case and summarize it over the cases.

        Not part of run(); call it explicitly. B = (std - mean) / (std + mean)
        [Goh & Barabasi, 2008], equivalently B = (CV - 1) / (CV + 1) with CV = std / mean,
        so it carries no information beyond the interval CV in case_metrics().
        Range [-1, 1]: B = -1 perfectly regular, B = 0 Poisson, B > 0 bursty.

        Entities with fewer than 3 intervals receive a null burstiness_coeff.

        Results stored in:
            self.results.bu_case_burstiness    — one row per case
            self.results.bu_global_burstiness    — one row: n_cases, median and mean of B over
                                                   the cases with at least 3 intervals
            self.results.plots.bu_burstiness_violin — violin of case B values

        Parameters:
            save_results (bool): Whether to save CSVs and plots to save_path.

        Returns:
            self: Supports method chaining.
        """
        new_path_level_name = "burstiness"
        path = None
        if self.save_path and save_results:
            path = self.save_path / new_path_level_name
            path.mkdir(parents=True, exist_ok=True)

        delta_t_df = self._compute_intervals()

        self.results.bu_case_burstiness = burstiness_module.compute_burstiness_coefficient(
            delta_t_df, id_col=self.id_col
        )
        self.results.bu_global_burstiness = burstiness_module.compute_global_burstiness(
            self.results.bu_case_burstiness
        )

        if self.renderer:
            pretty_printing.rich_info(
                "Burstiness — Case Level (B=1: bursty, B=-1: perfectly periodic):"
            )
            print(
                self.results.bu_case_burstiness.describe(
                    interpolation="linear", percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]
                )
            )
            pretty_printing.rich_info(
                "Burstiness — Over cases (B=1: bursty, B=-1: perfectly periodic):"
            )
            print(self.results.bu_global_burstiness)

        if save_results and path:
            self.results.bu_case_burstiness.write_csv(path / "case_burstiness.csv")
            self.results.bu_global_burstiness.write_csv(path / "global_burstiness.csv")

        b_df = self.results.bu_case_burstiness.filter(pl.col("burstiness_coeff").is_not_null())
        if b_df.height > 0:
            b_violin = visualization_utils.plot_violin(
                b_df,
                y="burstiness_coeff",
                title="Per-Case Burstiness Coefficient",
                yaxis_title="Burstiness Coefficient B",
                library=self.plot_library,
                renderer=self.renderer,
                save_path=self._path(f"{new_path_level_name}/burstiness_violin.png")
                if path
                else None,
                save_results=save_results,
            )
            self.results.plots.bu_burstiness_violin = b_violin

        return self

    def interval_autocorrelation(self, lags: int = 20, save_results: bool = True) -> "Irregularity":
        """
        Compute the autocorrelation of inter-observation intervals across lags.

        A positive autocorrelation at lag k means that a long gap tends to be
        followed by another long gap k steps later (and vice versa for short gaps).

        Reuses the existing acf() function from intravariable.autocorrelation,
        treating the interval sequence as the signal.

        Results stored in:
            self.results.ia_autocorrelation    — DataFrame with columns lag, autocorr
            self.results.plots.ia_acf_plot     — scatter/line plot of lag vs autocorr

        Parameters:
            lags (int): Maximum number of lags to compute.
            save_results (bool): Whether to save CSVs and plots to save_path.

        Returns:
            self: Supports method chaining.
        """
        new_path_level_name = "interval_autocorrelation"
        path = None
        if self.save_path and save_results:
            path = self.save_path / new_path_level_name
            path.mkdir(parents=True, exist_ok=True)

        delta_t_df = self._compute_intervals()

        # Add a sequential integer index per case to serve as clock_no_col for acf()
        interval_no_col = "_interval_no"
        acf_input = delta_t_df.with_columns(
            pl.int_range(pl.len()).over(self.id_col).alias(interval_no_col)
        )

        self.results.ia_autocorrelation = autocorrelation.acf(
            mask_df=acf_input,
            col="interval_seconds",
            id_col=self.id_col,
            clock_no_col=interval_no_col,
            max_lag=lags,
            save_path=self._path(new_path_level_name),
            save_results=save_results,
            addition_to_save_path="interval_autocorrelation.csv",
        )

        if self.renderer:
            pretty_printing.rich_info(
                "Interval Autocorrelation: correlation of each gap with the gap k steps later. "
                "Positive = long gaps tend to follow long gaps; "
                "near-zero = gaps are uncorrelated (Poisson-like); "
                "negative = gaps alternate short/long."
            )
            print(self.results.ia_autocorrelation)

        acf_fig = visualization_utils.plot_scatter(
            x=self.results.ia_autocorrelation["lag"].to_numpy(),
            y=self.results.ia_autocorrelation["autocorr"].to_numpy(),
            title="Autocorrelation of Inter-Observation Intervals",
            xaxis_title="Lag",
            yaxis_title="Autocorrelation",
            save_path=self._path(f"{new_path_level_name}/interval_acf_plot.png") if path else None,
            save_results=save_results,
            renderer=self.renderer,
            library=self.plot_library,
        )
        self.results.plots.ia_acf_plot = acf_fig

        return self

    def case_metrics(
        self,
        bin_resolution_seconds: float = 60.0,
        adherence_tolerance: float = 0.5,
        min_intervals: int = 2,
        save_results: bool = True,
    ) -> "Irregularity":
        """
        Compute the case-level irregularity metrics, one row per case.

        These describe the *observation rhythm* — how regularly a case was sampled —
        independently of the observed values. Over the inter-observation intervals
        Δt of a case, measured between observation occasions (all-null rows excluded):

            interval_cv        : σ(Δt) / μ(Δt), the coefficient of variation.
                                 Unbounded ≥ 0; the only unbounded metric.
            interval_qcod      : (Q3 − Q1) / (Q3 + Q1), the quartile coefficient of
                                 dispersion (linear interpolation) — a robust counterpart
                                 to interval_cv
            interval_adh_rate  : fraction of intervals within the adherence tolerance
                                 of the case's dominant interval
                                 (inverted: low adherence = high irregularity)
            interval_entropy   : Shannon entropy of the binned interval distribution,
                                 normalized by log2 of the number of distinct bins

        Strata are not part of this method: pass ``imperfekt.case_metrics`` output to
        ``imperfekt.stratify``.

        Computed by irregularity.case.case_metrics() on this object's frame;
        interval_statistics() does not have to run first. Every case of the frame gets a row; cases with at most one observation occasion have null metrics.

        Results stored in:
            self.results.cm_case_metrics — one row per case

        Parameters:
            bin_resolution_seconds (float): Bin width for entropy/adherence computation.
            adherence_tolerance (float): Fractional tolerance for interval_adh_rate.
            min_intervals (int): Minimum intervals for entropy/adherence computation.
            save_results (bool): Whether to save CSVs to save_path.

        Returns:
            self: Supports method chaining.
        """
        base = case_module.case_metrics(
            df=self.df,
            cols=self.cols,
            id_col=self.id_col,
            clock_col=self.clock_col,
            case_ids=self.df[self.id_col].unique(),
            bin_resolution_seconds=bin_resolution_seconds,
            adherence_tolerance=adherence_tolerance,
            min_intervals=min_intervals,
        )

        self._store_case_metrics(base.select([self.id_col, *self.CASE_METRIC_COLS]), save_results)
        return self

    def run(
        self,
        save_results: bool = True,
        bin_resolution_seconds: float = 60.0,
        adherence_tolerance: float = 0.5,
        min_intervals: int = 2,
        autocorrelation_lags: int = 20,
    ) -> "Irregularity":
        """
        Run all irregularity analyses in sequence.

        Parameters:
            save_results (bool): Whether to save results to save_path.
            bin_resolution_seconds (float): Bin width for entropy and adherence.
            adherence_tolerance (float): Tolerance for the adherence rate.
            autocorrelation_lags (int): Number of lags for interval_autocorrelation().

        Returns:
            self: Supports method chaining.
        """
        try:
            self.case_metrics(
                bin_resolution_seconds=bin_resolution_seconds,
                adherence_tolerance=adherence_tolerance,
                min_intervals=min_intervals,
                save_results=save_results,
            )
        except Exception as e:
            print(traceback.format_exc())
            pretty_printing.rich_error(f"Error in case_metrics: {e}")

        try:
            self.interval_statistics(save_results=save_results)
        except Exception as e:
            print(traceback.format_exc())
            pretty_printing.rich_error(f"Error in interval_statistics: {e}")

        try:
            self.interval_autocorrelation(lags=autocorrelation_lags, save_results=save_results)
        except Exception as e:
            print(traceback.format_exc())
            pretty_printing.rich_error(f"Error in interval_autocorrelation: {e}")

        return self


if __name__ == "__main__":
    df = pl.DataFrame(
        {
            "id": [
                "a",
                "a",
                "a",
                "a",
                "a",
                "b",
                "b",
                "b",
                "b",
                "b",
                "c",
                "c",
                "c",
                "c",
                "c",
                "d",
                "d",
            ],
            "clock": [
                # a — irregular gaps (bursty)
                "2023-01-01 00:00:00",
                "2023-01-01 00:02:00",
                "2023-01-01 00:10:00",
                "2023-01-01 00:15:00",
                "2023-01-01 00:20:00",
                # b — very regular, 5-minute cadence
                "2023-01-01 00:00:00",
                "2023-01-01 00:05:00",
                "2023-01-01 00:10:00",
                "2023-01-01 00:15:00",
                "2023-01-01 00:20:00",
                # c — moderately irregular (evenly spaced but not perfectly so)
                "2023-01-01 00:00:00",
                "2023-01-01 00:04:00",
                "2023-01-01 00:07:00",
                "2023-01-01 00:11:00",
                "2023-01-01 00:16:00",
                # d — only 2 observations, too few for burstiness
                "2023-02-02 00:25:00",
                "2023-02-02 00:30:00",
            ],
            "heartrate": [
                60,
                None,
                70,
                65,
                None,
                72,
                74,
                71,
                73,
                70,
                80,
                None,
                85,
                82,
                None,
                90,
                None,
            ],
            "blood_pressure": [
                120,
                130,
                None,
                None,
                None,
                118,
                120,
                119,
                121,
                117,
                135,
                140,
                None,
                None,
                None,
                125,
                None,
            ],
        }
    ).with_columns(
        [
            pl.col("clock").str.strptime(pl.Datetime, format="%Y-%m-%d %H:%M:%S"),
        ]
    )

    print(df)
    irregularity_analysis = Irregularity(
        df, save_path=Path("results/irregularity_example"), renderer="notebook_connected"
    )
    irregularity_analysis.run(save_results=True)
