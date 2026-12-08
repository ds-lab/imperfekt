"""HTML report generator of the preliminary analysis."""

from pathlib import Path

from imperfekt.analysis.utils.html_reporting_helpers import (
    build_meta,
    dataframe_to_html_table,
    fig_to_html,
    format_p,
    not_computed,
    render_kpi,
    render_plots,
    render_report,
    render_section,
)


class PreliminaryHTMLReportGenerator:
    """Generates the HTML report of the preliminary analysis results."""

    def __init__(self, analysis_instance):
        """
        Args:
            analysis_instance: The Preliminary instance containing the results.
        """
        self.analysis = analysis_instance

    def generate_report(
        self,
        report_path: str = "preliminary_report.html",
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
            (
                "descriptive-statistics",
                "Descriptive statistics",
                self._descriptive_statistics_section(),
            ),
            ("normality-tests", "Normality tests", self._normality_section()),
            ("autocorrelation", "Autocorrelation", self._autocorrelation_section()),
            ("correlation", "Correlation", self._correlation_section()),
        ]
        return render_report(
            aspect="Preliminary",
            title=title,
            meta=build_meta(self.analysis),
            kpis=self._kpis(),
            sections=sections,
            heading="What do the observed values look like?",
            intro="Distribution, normality, temporal dependence and correlation of the "
            "observed values, independent of any imperfection.",
            aspect_links=aspect_links,
        )

    def _kpis(self) -> list[str]:
        analysis = self.analysis
        results = analysis.results
        n_cases = analysis.df[analysis.id_col].n_unique()

        shapiro = results.shapiro_wilk
        non_normal = None
        if not shapiro.is_empty():
            significance = next(c for c in shapiro.columns if c.startswith("Significance"))
            non_normal = (int(shapiro[significance].sum()), shapiro.height)

        mv = results.multivariate_normality
        return [
            render_kpi("Cases", str(n_cases), "unique ids"),
            render_kpi("Rows", str(analysis.df.height), "observations"),
            render_kpi(
                "Non-normal variables",
                None if non_normal is None else f"{non_normal[0]}/{non_normal[1]}",
                f"Shapiro–Wilk, α = {analysis.alpha}",
            ),
            render_kpi(
                "Multivariate normal",
                None if mv.is_empty() else ("yes" if mv["normal"][0] else "no"),
                "" if mv.is_empty() else f"Henze–Zirkler p = {format_p(float(mv['pval'][0]))}",
            ),
        ]

    def _descriptive_statistics_section(self) -> str:
        results = self.analysis.results
        title = "Descriptive statistics"
        description = (
            "Location, spread and extremes of each numeric column; violin plots show the shape."
        )
        if results.descriptive_stats.is_empty():
            return render_section(
                "descriptive-statistics",
                title,
                not_computed("describe_df"),
                label="descriptive",
                description=description,
            )
        body = dataframe_to_html_table(results.descriptive_stats, title)
        body += render_plots(
            [
                (f"Violin plot: {col}", fig_to_html(plot))
                for col, plot in results.plots.violin.items()
            ]
        )
        return render_section(
            "descriptive-statistics", title, body, label="descriptive", description=description
        )

    def _normality_section(self) -> str:
        results = self.analysis.results
        title = "Normality tests"
        description = (
            "Tests of the null hypothesis of normality: p &lt; α rejects it, so non-normal "
            "variables may need a transformation or non-parametric methods."
        )
        body = ""
        if not results.shapiro_wilk.is_empty():
            body += "<h3>Shapiro–Wilk (per column)</h3>"
            body += dataframe_to_html_table(results.shapiro_wilk, "Shapiro–Wilk")
        if not results.multivariate_normality.is_empty():
            body += "<h3>Henze–Zirkler (joint)</h3>"
            body += dataframe_to_html_table(results.multivariate_normality, "Henze–Zirkler")
        if results.plots.qq_plot:
            body += "<h3>Q-Q plots</h3>"
            body += (
                '<p class="note">A straight line means consistency with normality; a curve '
                "indicates skew, and bends at the ends indicate heavier or lighter tails.</p>"
            )
            body += render_plots(
                [
                    (f"Q-Q plot: {col}", fig_to_html(plot))
                    for col, plot in results.plots.qq_plot.items()
                ]
            )
        return render_section(
            "normality-tests",
            title,
            body or not_computed("shapiro_wilk"),
            description=description,
        )

    def _autocorrelation_section(self) -> str:
        results = self.analysis.results
        title = "Autocorrelation"
        description = (
            "Temporal dependence within each variable: positive values at lag k indicate "
            "persistence, negative values alternation, repeating peaks a cycle."
        )
        body = not_computed("autocorrelation")
        if results.autocorrelation and results.plots.autocorrelation_lag_plot:
            body = render_plots(
                [
                    (f"Autocorrelation: {col}", fig_to_html(plot))
                    for col, plot in results.plots.autocorrelation_lag_plot.items()
                ]
            )
        return render_section(
            "autocorrelation", title, body, label="descriptive", description=description
        )

    def _correlation_section(self) -> str:
        results = self.analysis.results
        title = "Correlation"
        description = (
            "Linear association between numeric variables (Pearson's r from −1 to 1); "
            "|r| near 1 is a strong relationship, the sign gives the direction."
        )
        if results.correlation.is_empty():
            return render_section(
                "correlation",
                title,
                not_computed("correlation"),
                label="descriptive",
                description=description,
            )
        body = dataframe_to_html_table(results.correlation, title)
        if results.plots.correlation_heatmap:
            body += fig_to_html(results.plots.correlation_heatmap)
        return render_section(
            "correlation", title, body, label="descriptive", description=description
        )
