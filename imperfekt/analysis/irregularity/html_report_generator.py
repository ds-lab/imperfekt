"""HTML report generator of the irregularity analysis."""

from pathlib import Path

import polars as pl

from imperfekt.analysis.utils.html_reporting_helpers import (
    build_meta,
    column_median,
    dataframe_to_html_table,
    fig_to_html,
    human_duration,
    not_computed,
    render_kpi,
    render_report,
    render_section,
)

# (column, worse when) of the interval statistics table
INTERVAL_METRICS = [
    ("interval_cv", "higher"),
    ("interval_qcod", "higher"),
    ("interval_adh_rate", "lower"),
    ("interval_entropy", "higher"),
]


class IrregularityHTMLReportGenerator:
    """Generates the HTML report of the irregularity analysis results."""

    def __init__(self, analysis_instance):
        """
        Args:
            analysis_instance: The Irregularity instance containing the results.
        """
        self.analysis = analysis_instance

    def generate_report(
        self,
        report_path: str = "irregularity_report.html",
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
            ("interval-statistics", "Interval statistics", self._interval_statistics_section()),
            ("burstiness", "Burstiness", self._burstiness_section()),
            (
                "interval-autocorrelation",
                "Interval autocorrelation",
                self._interval_autocorrelation_section(),
            ),
            ("case-metrics", "Case metrics", self._case_metrics_section()),
        ]
        return render_report(
            aspect="Irregularity",
            title=title,
            meta=build_meta(self.analysis),
            kpis=self._kpis(),
            sections=sections,
            heading="How regular is the observation rhythm?",
            intro="How evenly cases were sampled over time, independent of the observed values.",
            aspect_links=aspect_links,
        )

    def _kpis(self) -> list[str]:
        results = self.analysis.results
        cm = results.cm_case_metrics
        interval = column_median(cm, "interval_median_seconds")
        cv = column_median(cm, "interval_cv")
        adherence = column_median(cm, "interval_adh_rate")
        burstiness = column_median(results.bu_global_burstiness, "median")
        return [
            render_kpi(
                "Median interval",
                None if interval is None else human_duration(interval),
                "median over cases",
            ),
            render_kpi(
                "Median interval CV",
                None if cv is None else f"{cv:.2f}",
                "0 = perfectly regular",
            ),
            render_kpi(
                "Median rhythm adherence",
                None if adherence is None else f"{adherence:.2f}",
                "share of intervals near the dominant one",
            ),
            render_kpi(
                "Burstiness",
                None if burstiness is None else f"{burstiness:.2f}",
                "−1 periodic · 0 random · 1 bursty",
            ),
        ]

    def _interval_statistics_section(self) -> str:
        results = self.analysis.results
        title = "Interval statistics"
        description = (
            "Spread of the intervals between observations per case; the coefficient of "
            "variation is the primary irregularity score."
        )
        cm = results.cm_case_metrics
        if cm is None:
            return render_section(
                "interval-statistics",
                title,
                not_computed("case_metrics"),
                label="descriptive",
                description=description,
            )
        rows = []
        for col, worse in INTERVAL_METRICS:
            values = cm[col].drop_nulls().drop_nans()
            rows.append(
                {
                    "Metric": col,
                    "Median": values.median(),
                    "IQR": values.quantile(0.75) - values.quantile(0.25) if len(values) else None,
                    "Worse when": worse,
                }
            )
        body = dataframe_to_html_table(pl.DataFrame(rows, strict=False), title)
        body += fig_to_html(results.plots.ins_cv_violin)
        return render_section(
            "interval-statistics", title, body, label="descriptive", description=description
        )

    def _burstiness_section(self) -> str:
        results = self.analysis.results
        title = "Burstiness"
        description = (
            "Burstiness B = (CV − 1) / (CV + 1) per case, from −1 (periodic) over 0 (random) "
            "to 1 (bursty); it carries no information beyond the interval CV."
        )
        if results.bu_global_burstiness is None:
            return render_section(
                "burstiness",
                title,
                not_computed("burstiness"),
                label="descriptive",
                description=description,
            )
        body = (
            '<p class="note">Summary over cases with at least 3 intervals, every case '
            "weighted equally.</p>"
        )
        body += dataframe_to_html_table(results.bu_global_burstiness, title)
        body += fig_to_html(results.plots.bu_burstiness_violin)
        return render_section(
            "burstiness", title, body, label="descriptive", description=description
        )

    def _interval_autocorrelation_section(self) -> str:
        results = self.analysis.results
        title = "Interval autocorrelation"
        description = (
            "Whether a long interval tends to follow a long interval (positive) or alternate "
            "with short ones (negative)."
        )
        if results.ia_autocorrelation is None:
            return render_section(
                "interval-autocorrelation",
                title,
                not_computed("interval_autocorrelation"),
                label="exploratory",
                description=description,
            )
        body = (
            '<p class="note">Intervals are centred within each case. Read the shape across '
            "lags rather than single values.</p>"
        )
        body += fig_to_html(results.plots.ia_acf_plot)
        return render_section(
            "interval-autocorrelation", title, body, label="exploratory", description=description
        )

    def _case_metrics_section(self) -> str:
        cm = self.analysis.results.cm_case_metrics
        title = "Case metrics"
        description = "The ten cases with the highest interval CV, the most irregular ones."
        if cm is None:
            return render_section(
                "case-metrics",
                title,
                not_computed("case_metrics"),
                label="descriptive",
                description=description,
            )
        top = (
            cm.filter(pl.col("interval_cv").is_not_null())
            .sort("interval_cv", descending=True)
            .head(10)
            .select(
                pl.col(self.analysis.id_col),
                pl.col("interval_median_seconds").map_elements(
                    human_duration, return_dtype=pl.String
                ),
                "interval_cv",
                "interval_adh_rate",
                "interval_entropy",
            )
        )
        return render_section(
            "case-metrics",
            title,
            dataframe_to_html_table(top, title),
            label="descriptive",
            description=description,
        )
