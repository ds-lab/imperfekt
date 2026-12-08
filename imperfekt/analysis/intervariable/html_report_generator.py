"""HTML report generator of the intervariable imperfection analysis."""

from pathlib import Path

import polars as pl

from imperfekt.analysis.utils.html_reporting_helpers import (
    build_meta,
    column_median,
    dataframe_to_html_table,
    fig_to_html,
    format_p,
    not_computed,
    pandas_to_html_table,
    render_kpi,
    render_label,
    render_plots,
    render_report,
    render_section,
)

EXPLORATORY_NOTE = (
    '<p class="note">Exploratory: rows of the same case are treated as independent, so '
    "p-values are too small with repeated measurements per case.</p>"
)


def _pair_title(pair_key: str) -> str:
    return pair_key.replace("_vs_", " vs ").replace("_", " ").title()


class IntervariableHTMLReportGenerator:
    """Generates the HTML report of the intervariable imperfection analysis results."""

    def __init__(self, analysis_instance):
        """
        Args:
            analysis_instance: The Intervariable instance containing the results.
        """
        self.analysis = analysis_instance

    def generate_report(
        self,
        report_path: str = "intervariable_report.html",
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
            ("row-statistics", "Row statistics", self._row_statistics_section()),
            ("mcar-test", "MCAR test", self._mcar_section()),
            ("mar-mnar-test", "MAR/MNAR test", self._mar_mnar_section()),
            (
                "symmetric-correlation",
                "Symmetric correlation",
                self._symmetric_correlation_section(),
            ),
            (
                "asymmetric-correlation",
                "Asymmetric correlation",
                self._asymmetric_correlation_section(),
            ),
        ]
        return render_report(
            aspect="Intervariable",
            title=title,
            meta=build_meta(self.analysis),
            kpis=self._kpis(),
            sections=sections,
            heading="Do imperfections of different variables occur together?",
            intro="How complete each row is, whether the imperfection mechanism looks "
            "random, and how imperfections of different variables relate.",
            aspect_links=aspect_links,
        )

    def _kpis(self) -> list[str]:
        results = self.analysis.results
        empty = results.rs_empty_statistics
        co_concentration = column_median(results.cm_case_metrics, "co_concentration")

        p_value = None
        if results.mcar_results is not None:
            little = results.mcar_results.get("little_mcar_test")
            if isinstance(little, dict) and little.get("p_value") is not None:
                p_value = format_p(float(little["p_value"]))

        mnar = None
        mar_mnar = results.mar_mnar_results
        if mar_mnar is not None and mar_mnar.height > 0:
            mnar = f"{(mar_mnar['decision'] == 'Likely MNAR').sum()}/{mar_mnar.height}"
        return [
            render_kpi(
                "All-imperfect rows",
                None if not empty else str(empty[0]),
                "" if not empty else f"{empty[1]:.2f}% of rows",
            ),
            render_kpi(
                "Median co-concentration",
                None if co_concentration is None else f"{co_concentration:.2f}%",
                "of variables imperfect when any is",
            ),
            render_kpi("Little's MCAR p", p_value, "exploratory"),
            render_kpi("Likely MNAR", mnar, "exploratory"),
        ]

    def _row_statistics_section(self) -> str:
        results = self.analysis.results
        title = "Row statistics"
        description = (
            "How complete each row (timestamp) is across all columns, summarised per case."
        )
        if results.cm_case_metrics is None:
            return render_section(
                "row-statistics",
                title,
                not_computed("row_statistics"),
                label="descriptive",
                description=description,
            )
        body = ""
        if results.rs_empty_statistics:
            count, pct = results.rs_empty_statistics
            body += f'<p class="note">All-imperfect rows: {count} ({pct:.2f}% of rows).</p>'
        per_case = results.cm_case_metrics.drop(self.analysis.id_col).to_pandas().describe()
        body += "<h3>Row completeness per case</h3>" + pandas_to_html_table(per_case)
        plots = results.plots
        if plots.rs_case_level_histogram and plots.rs_case_level_boxplot:
            body += render_plots(
                [
                    (
                        "Average share of imperfect variables per case",
                        fig_to_html(plots.rs_case_level_histogram)
                        + fig_to_html(plots.rs_case_level_boxplot),
                    )
                ]
            )
        return render_section(
            "row-statistics", title, body, label="descriptive", description=description
        )

    def _mcar_section(self) -> str:
        results = self.analysis.results
        title = "MCAR test"
        description = (
            "Little's test of whether data are missing completely at random; a significant "
            "result (p &lt; α) means missingness is not completely at random."
        )
        if results.mcar_results is None:
            return render_section(
                "mcar-test",
                title,
                not_computed("mcar_test"),
                label="exploratory",
                description=description,
            )
        body = EXPLORATORY_NOTE
        little = results.mcar_results.get("little_mcar_test")
        if isinstance(little, dict):
            alpha = self.analysis.alpha
            verdict = "Reject MCAR" if little.get("significant") else "No evidence against MCAR"
            rows = [
                ("Test statistic (χ²)", little.get("test_statistic"), "Chi-squared statistic"),
                ("Degrees of freedom", little.get("degrees_of_freedom"), ""),
                ("p-value", format_p(float(little["p_value"])), "Probability under MCAR"),
                (f"Significant (α = {alpha})", verdict, ""),
                ("Phi", little.get("phi"), "Effect size, 0 = no association"),
                ("Cramér's V", little.get("cramers_v"), "Normalised effect size"),
                ("Complete cases", little.get("complete_cases"), "Rows without missing values"),
            ]
            table = pl.DataFrame(
                {
                    "Statistic": [r[0] for r in rows],
                    "Value": [_plain(r[1]) for r in rows],
                    "Interpretation": [r[2] for r in rows],
                }
            )
            body += "<h3>Little's MCAR test</h3>" + dataframe_to_html_table(table, title)
        patterns = results.mcar_results.get("patterns")
        if patterns is not None:
            body += "<h3>Missing data patterns</h3>" + pandas_to_html_table(
                patterns.to_pandas(), index=False
            )
        if results.plots.mcar_upset_plot:
            body += "<h3>Co-imperfection UpSet plot</h3>" + fig_to_html(
                results.plots.mcar_upset_plot
            )
        return render_section(
            "mcar-test", title, body, label="exploratory", description=description
        )

    def _mar_mnar_section(self) -> str:
        results = self.analysis.results
        title = "MAR/MNAR test"
        description = (
            "Likelihood-ratio test of a MAR model (other variables as predictors) against a "
            "MNAR model that adds the variable's own lagged value."
        )
        if results.mar_mnar_results is None:
            return render_section(
                "mar-mnar-test",
                title,
                not_computed("mar_mnar_test"),
                label="exploratory",
                description=description,
            )
        body = EXPLORATORY_NOTE + pandas_to_html_table(
            results.mar_mnar_results.to_pandas(), index=False
        )
        return render_section(
            "mar-mnar-test", title, body, label="exploratory", description=description
        )

    def _symmetric_correlation_section(self) -> str:
        results = self.analysis.results
        title = "Symmetric correlation"
        description = (
            "Whether missingness in variable A is associated with missingness in variable B, "
            "treating both sides equally."
        )
        body = ""
        plots = results.plots
        if results.sc_symmetric_correlation is not None and plots.sc_correlation_heatmap:
            body += "<h3>Imperfection correlation (Pearson)</h3>"
            body += fig_to_html(plots.sc_correlation_heatmap)
        sens = results.sc_row_set_sensitivity
        if sens is not None and sens.height > 0:
            body += "<h3>Row-set sensitivity (occasions vs. all rows)</h3>"
            body += (
                '<p class="note">The co-imperfection is computed on occasions only (rows with '
                "at least one observed value). That removes exactly the rows where all "
                "variables are missing together, so phi can come out too small, even negative "
                "for variables that are missing independently. On every row, artificial "
                "all-null rows of an upsampled grid make phi too large instead. If phi differs "
                "clearly between the two columns, the row choice drives the result for that "
                'pair: check how the data was recorded (see "Diagnosing block missingness" '
                "in the README) before interpreting it.</p>"
            )
            body += pandas_to_html_table(sens.to_pandas(), index=False)
        if results.sc_chi2_intervariable_matrix is not None:
            body += "<h3>Chi-squared tests of independence</h3>"
            body += (
                '<p class="note">Cramér\'s V: 0.1 weak, 0.3 moderate, 0.5 strong, 1.0 perfect '
                "association.</p>"
            )
            body += pandas_to_html_table(
                results.sc_chi2_intervariable_matrix.to_pandas(), index=False
            )
        if plots.sc_lag_scatter_plot:
            body += "<h3>Lagged cross-correlation</h3>"
            body += (
                f'<p class="note">Lags up to {self.analysis.sc_max_lag}. If A leads B by 2 '
                "time points, the cross-correlation at lag −2 is positive: when A is missing, "
                "B is likely missing 2 time points later.</p>"
            )
            body += render_plots(
                [
                    (_pair_title(pair), fig_to_html(fig))
                    for pair, fig in plots.sc_lag_scatter_plot.items()
                ]
            )
        return render_section(
            "symmetric-correlation",
            title,
            body or not_computed("symmetric_correlation"),
            label="exploratory",
            description=description,
        )

    def _asymmetric_correlation_section(self) -> str:
        results = self.analysis.results
        title = "Asymmetric correlation"
        description = (
            "Whether the observed values of variable A change depending on whether variable "
            "B is imperfect; A and B play different roles."
        )
        body = ""
        stats = results.ac_asymmetric_statistical_results
        if stats:
            rows = []
            for pair, result in stats.items():
                if not isinstance(result, dict):
                    continue
                rows.append(
                    {
                        "Pair": _pair_title(pair),
                        "Correlation (lag 0)": result.get("correlation"),
                        "Cluster-robust p": format_p(
                            result.get("mann_whitney_u", {}).get("p_val_cluster")
                        ),
                        "Mean (missing)": result.get("stats_when_missing", {}).get("mean"),
                        "Mean (observed)": result.get("stats_when_present", {}).get("mean"),
                    }
                )
            if rows:
                body += (
                    f"<h3>Conditional comparison {render_label('case-robust')}</h3>"
                    '<p class="note">Mann–Whitney U compares observed values when the other '
                    "variable is missing with those when it is observed. Plain p-values treat "
                    "every row as independent and are far too small; use the cluster-robust "
                    "p-value, which accounts for rows of the same case belonging together.</p>"
                )
                body += dataframe_to_html_table(pl.DataFrame(rows, strict=False), title)
        plots = results.plots
        pairs = sorted({*plots.ac_multi_histogram, *plots.ac_multi_boxplot})
        if pairs:
            body += "<h3>Distribution comparison</h3>"
            body += render_plots(
                [
                    (
                        _pair_title(pair),
                        fig_to_html(plots.ac_multi_histogram.get(pair))
                        + fig_to_html(plots.ac_multi_boxplot.get(pair)),
                    )
                    for pair in pairs
                ]
            )
        if plots.ac_lag_scatter_plot:
            body += "<h3>Lagged cross-correlation</h3>"
            body += (
                f'<p class="note">Lags up to {self.analysis.ac_max_lag}. Negative lags: '
                "missingness in the indicated column leads changes in the observed column; "
                "positive lags: observed values precede the missingness.</p>"
            )
            body += render_plots(
                [
                    (_pair_title(pair), fig_to_html(fig))
                    for pair, fig in plots.ac_lag_scatter_plot.items()
                ]
            )
        return render_section(
            "asymmetric-correlation",
            title,
            body or not_computed("asymmetric_correlation"),
            label="exploratory",
            description=description,
        )


def _plain(value) -> str:
    """Table cell text of a test result value, which may be a numpy scalar."""
    if hasattr(value, "item"):
        value = value.item()
    return f"{value:.4g}" if isinstance(value, float) else str(value)
