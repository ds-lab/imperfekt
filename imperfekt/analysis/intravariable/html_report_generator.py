"""HTML report generator of the intravariable imperfection analysis."""

from pathlib import Path

import polars as pl

from imperfekt.analysis.utils.html_reporting_helpers import (
    build_meta,
    column_median,
    dataframe_to_html_table,
    fig_to_html,
    format_p,
    human_duration,
    not_computed,
    pandas_to_html_table,
    render_kpi,
    render_plots,
    render_report,
    render_section,
)

EXPLORATORY_NOTE = (
    '<p class="note">Exploratory: rows of the same case are treated as independent, so '
    "p-values are too small with repeated measurements per case.</p>"
)


class IntravariableHTMLReportGenerator:
    """Generates the HTML report of the intravariable imperfection analysis results."""

    def __init__(self, analysis_instance):
        """
        Args:
            analysis_instance: The Intravariable instance containing the results.
        """
        self.analysis = analysis_instance

    def generate_report(
        self,
        report_path: str = "intravariable_report.html",
        title: str | None = None,
        aspect_links: dict[str, str] | None = None,
    ) -> Path:
        """
        Writes the HTML report to ``save_path / report_path``.

        Args:
            report_path: The filename of the report.
            title: Optional addition to the report title.
            aspect_links: Display name -> relative href of the reports of all aspects.

        Returns:
            Path to the generated report file.
        """
        full_report_path = self.analysis.save_path / report_path
        full_report_path.write_text(
            self._generate_html_content(title, aspect_links), encoding="utf-8"
        )
        return full_report_path

    def _generate_html_content(
        self, title: str | None = None, aspect_links: dict[str, str] | None = None
    ) -> str:
        sections = [
            ("column-statistics", "Column statistics", self._column_statistics_section()),
            ("gap-statistics", "Gap statistics", self._gap_statistics_section()),
            ("gap-returns", "Gap returns", self._gap_returns_section()),
            ("markov-chain", "Markov chain", self._markov_section()),
            ("autocorrelation", "Autocorrelation", self._autocorrelation_section()),
            (
                "windowed-significance",
                "Windowed significance",
                self._windowed_significance_section(),
            ),
            ("date-and-time", "Date and time", self._datetime_section()),
        ]
        return render_report(
            aspect="Intravariable",
            title=title,
            meta=build_meta(self.analysis),
            kpis=self._kpis(),
            sections=sections,
            heading="How is each variable imperfect over time?",
            intro="How much of each variable is imperfect, how long the gaps are and whether "
            "imperfections cluster, switch or follow the time of day.",
            aspect_links=aspect_links,
        )

    def _kpis(self) -> list[str]:
        cm = self.analysis.results.cm_case_metrics
        affected = share = None
        if cm is not None and cm.height > 0:
            per_variable = (
                cm.group_by("variable")
                .agg(pl.col("indicated_pct").median().alias("median"))
                .drop_nulls()
                .sort("median", descending=True)
            )
            if per_variable.height > 0:
                affected = (str(per_variable["variable"][0]), per_variable["median"][0])
            median_share = column_median(cm, "indicated_pct")
            share = None if median_share is None else f"{median_share:.2f}%"
        gap_length = column_median(cm, "gap_median_seconds")
        adherence = column_median(cm, "gap_adh_rate")
        return [
            render_kpi(
                "Most affected variable",
                None if affected is None else affected[0],
                "" if affected is None else f"median {affected[1]:.2f}% imperfect",
            ),
            render_kpi("Median imperfect share", share, "per case and variable"),
            render_kpi(
                "Median gap length",
                None if gap_length is None else human_duration(gap_length),
                "per case and variable",
            ),
            render_kpi(
                "Median gap adherence",
                None if adherence is None else f"{adherence:.2f}",
                "share of gaps near the dominant length",
            ),
        ]

    def _column_statistics_section(self) -> str:
        results = self.analysis.results
        title = "Column statistics"
        description = (
            "How much of each column is imperfect per case, and how that share varies across cases."
        )
        if results.cm_case_metrics is None:
            return render_section(
                "column-statistics",
                title,
                not_computed("column_statistics"),
                label="descriptive",
                description=description,
            )
        wide = (
            results.cm_case_metrics.pivot(
                on="variable", index=self.analysis.id_col, values="indicated_pct"
            )
            .drop(self.analysis.id_col)
            .to_pandas()
            .describe()
        )
        body = "<h3>Imperfect share per case (%)</h3>" + pandas_to_html_table(wide)
        plots = results.plots
        body += render_plots(
            [
                (
                    f"Distribution across cases: {col}",
                    fig_to_html(plots.cs_imperfection_histogram.get(col))
                    + fig_to_html(plots.cs_imperfection_boxplot.get(col)),
                )
                for col in self.analysis.cols
                if col in plots.cs_imperfection_histogram or col in plots.cs_imperfection_boxplot
            ]
        )
        return render_section(
            "column-statistics", title, body, label="descriptive", description=description
        )

    def _gap_statistics_section(self) -> str:
        results = self.analysis.results
        title = "Gap statistics"
        description = (
            "Length of the gaps of each column: time_length in seconds, count_clock_no as "
            "number of discrete timestamps."
        )
        if results.gs_gaps_observation_runs is None:
            return render_section(
                "gap-statistics",
                title,
                not_computed("gap_statistics"),
                label="descriptive",
                description=description,
            )
        items = []
        for col in self.analysis.cols:
            gaps = results.gs_gaps_df.get(col)
            if gaps is None or gaps.is_empty():
                continue
            summary = gaps.to_pandas()[["time_length", "count_clock_no"]].describe()
            body = pandas_to_html_table(summary)
            if col in results.plots.gs_gap_lengths_violin:
                body += fig_to_html(results.plots.gs_gap_lengths_violin[col])
            items.append((f"Gap lengths: {col}", body))
        return render_section(
            "gap-statistics",
            title,
            render_plots(items),
            label="descriptive",
            description=description,
        )

    def _gap_returns_section(self) -> str:
        results = self.analysis.results
        title = "Gap returns"
        description = (
            "Whether the first value after a gap (the gap return) depends on the gap length, "
            "tested with Kruskal–Wallis and post hoc pairwise tests."
        )
        if results.gr_gap_returns is None:
            return render_section(
                "gap-returns",
                title,
                not_computed("gap_returns"),
                label="exploratory",
                description=description,
            )
        body = EXPLORATORY_NOTE
        bins = self.analysis.gr_gap_and_return_bins
        body += (
            f'<p class="note">Gap-length bins: {bins} (quantiles in steps of 0.125 if not '
            "given).</p>"
        )
        rows = [
            {
                "Column": col,
                "H": kw.get("statistic"),
                "p-value": format_p(kw.get("p_value")),
                "eta²": kw.get("effect_size"),
                "Confidence interval": f"{kw.get('ci_lower', float('nan')):.4g} – "
                f"{kw.get('ci_upper', float('nan')):.4g}",
            }
            for col, kw in results.gr_gap_kruskal.items()
            if isinstance(kw, dict)
        ]
        if rows:
            body += "<h3>Kruskal–Wallis</h3>"
            body += dataframe_to_html_table(pl.DataFrame(rows, strict=False), "Kruskal–Wallis")
        plots = results.plots
        items = []
        for col in self.analysis.cols:
            figures = [
                fig_to_html(source[col])
                for source in (
                    plots.gr_gap_returns_boxplot,
                    plots.gr_posthoc_pval_heatmap,
                    plots.gr_posthoc_es_heatmap,
                )
                if source.get(col)
            ]
            if figures:
                items.append((f"Gap returns: {col}", "".join(figures)))
        body += render_plots(items)
        return render_section(
            "gap-returns", title, body, label="exploratory", description=description
        )

    def _markov_section(self) -> str:
        results = self.analysis.results
        title = "Markov chain"
        description = (
            "Transition probabilities between observed and imperfect values, pooled over "
            "cases with every case weighted equally; they show persistence or switching of "
            "imperfections."
        )
        body = not_computed("markov_chain_summary")
        if results.mc_markov_summary:
            body = render_plots(
                [
                    (f"Transition matrix: {col}", fig_to_html(results.plots.mc_heatmap[col]))
                    for col in self.analysis.cols
                    if col in results.plots.mc_heatmap
                ]
            )
        return render_section(
            "markov-chain", title, body, label="descriptive", description=description
        )

    def _autocorrelation_section(self) -> str:
        results = self.analysis.results
        title = "Autocorrelation"
        description = (
            "Whether imperfections cluster or repeat periodically in time: the "
            "autocorrelation of the binary imperfection mask across lags "
            f"(lags = {self.analysis.ac_autocorrelation_lags})."
        )
        body = not_computed("autocorrelation")
        if results.ac_autocorrelation:
            body = render_plots(
                [
                    (f"Autocorrelation: {col}", fig_to_html(results.plots.ac_lag_plot[col]))
                    for col in self.analysis.cols
                    if col in results.plots.ac_lag_plot
                ]
            )
        return render_section(
            "autocorrelation", title, body, label="descriptive", description=description
        )

    def _windowed_significance_section(self) -> str:
        results = self.analysis.results
        title = "Windowed significance"
        description = (
            "Mann–Whitney U tests compare values within a time window around an imperfect "
            "timestamp with values outside it."
        )
        if results.ws_mwu_result is None:
            return render_section(
                "windowed-significance",
                title,
                not_computed("windowed_significance"),
                label="case-robust",
                description=description,
            )
        analysis = self.analysis
        body = (
            f'<p class="note">Window: {analysis.ws_window_size}, location: '
            f"{analysis.ws_window_location}. <code>p_val_cluster</code> and "
            "<code>significance_cluster</code> account for rows of the same case belonging "
            "together; the rank-biserial effect size and its CI are case-weighted, so every "
            "case counts equally whatever its length.</p>"
        )
        body += pandas_to_html_table(results.ws_mwu_result.to_pandas(), index=False)
        plots = results.plots
        items = []
        for col in analysis.cols:
            figures = [
                fig_to_html(source[col])
                for source in (plots.ws_overlay_histogram, plots.ws_multi_boxplot)
                if col in source
            ]
            if figures:
                items.append((f"Windowed significance: {col}", "".join(figures)))
        body += render_plots(items)
        return render_section(
            "windowed-significance", title, body, label="case-robust", description=description
        )

    def _datetime_section(self) -> str:
        results = self.analysis.results
        title = "Date and time"
        description = (
            "Imperfections by month, weekday and hour of the day; the heatmaps show "
            "seasonality and daily cycles."
        )
        if not results.dt_date_time_statistics:
            return render_section(
                "date-and-time",
                title,
                not_computed("date_time_statistics"),
                label="descriptive",
                description=description,
            )
        items = []
        for col in self.analysis.cols:
            body = ""
            for name, table in results.dt_date_time_statistics.get(col, {}).items():
                body += f"<h3>{name}</h3>" + pandas_to_html_table(table.to_pandas(), index=False)
            if col in results.plots.dt_month_daytime_heatmap:
                body += fig_to_html(results.plots.dt_month_daytime_heatmap[col])
            if body:
                items.append((f"Date and time: {col}", body))
        return render_section(
            "date-and-time",
            title,
            render_plots(items),
            label="descriptive",
            description=description,
        )
