import warnings
from pathlib import Path

import polars as pl

from imperfekt.analysis import case_metrics as case_metrics_module
from imperfekt.analysis.utils import pretty_printing


class Aspect:
    """
    Base class of the four analysis aspects (Preliminary, Intravariable, Intervariable,
    Irregularity): input preparation, result paths, case-metrics persistence and the HTML report.

    Subclasses set ``ASPECT`` (name used in case_summary.csv) and ``PER_VARIABLE`` (whether the
    case metrics have one row per case and variable), and may override ``_report_generator``.
    """

    ASPECT: str = ""
    PER_VARIABLE: bool = False

    def __init__(
        self,
        df: pl.DataFrame,
        id_col: str = "id",
        clock_col: str = "clock",
        clock_no_col: str = "clock_no",
        cols: list | None = None,
        save_path: Path | str | None = None,
        plot_library: str = "matplotlib",
        renderer: str | None = "notebook_connected",
    ):
        if not renderer and not save_path:
            pretty_printing.rich_warning(
                "⚠️ No renderer or save_path provided. "
                "Visualizations will not be displayed or saved."
            )
        # Dataframe that will be analyzed (a pandas DataFrame is converted to Polars)
        self.df: pl.DataFrame = df if isinstance(df, pl.DataFrame) else pl.DataFrame(df)
        self.id_col = id_col
        self.clock_col = clock_col
        self.clock_no_col = clock_no_col
        self._generate_clock_no_col()
        self.cols = cols or [
            c for c in self.df.columns if c not in {id_col, clock_col, clock_no_col}
        ]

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

    def _report_generator(self):
        """The HTML report generator of this aspect, or None if it has none."""
        return None

    def generate_html_report(
        self,
        report_path: str | None = None,
        title: str | None = None,
        aspect_links: dict[str, str] | None = None,
    ):
        """
        Generates an HTML report from the analysis results.

        Parameters:
            report_path (str | None): File name of the report in save_path.
            title (str | None): Optional addition to the report title.
            aspect_links (dict[str, str] | None): Display name -> relative href of the reports
                of all aspects, rendered as the aspect switcher. None: no switcher.
        """
        generator = self._report_generator()
        if generator is None:
            warnings.warn(f"{type(self).__name__} has no HTML report.", stacklevel=2)
            return
        if not self.save_path:
            pretty_printing.rich_warning("⚠️ Cannot generate report without a save_path.")
            return
        self.save_path.mkdir(parents=True, exist_ok=True)

        full_report_path = generator.generate_report(
            report_path or f"{self.ASPECT}_report.html", title=title, aspect_links=aspect_links
        )
        pretty_printing.rich_info(f"✅ Report generated at [green]{full_report_path}[/green]")

    def _path(self, subpath: str) -> Path | None:
        """Generates a full path for saving results."""
        if self.save_path:
            return self.save_path / subpath
        return None

    def _store_case_metrics(self, frame: pl.DataFrame, save_results: bool) -> None:
        """Store the case-metrics frame in results and write case_metrics.csv and case_summary.csv."""
        self.results.cm_case_metrics = frame
        if save_results and self.save_path:
            path = self.save_path / "case_metrics"
            path.mkdir(parents=True, exist_ok=True)
            frame.write_csv(path / "case_metrics.csv")
            case_metrics_module.write_case_summary(
                frame, self.ASPECT, self.id_col, self.PER_VARIABLE, path
            )

    def _generate_clock_no_col(self):
        """Sorts by (id, clock) and generates the clock_no_col if it does not exist."""
        self.df = self.df.sort([self.id_col, self.clock_col])
        if self.clock_no_col not in self.df.columns:
            self.df = self.df.with_columns(
                pl.cum_count(self.id_col).over(self.id_col).alias(self.clock_no_col)
            )
