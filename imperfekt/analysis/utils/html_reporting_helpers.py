import base64
import html
import io
import math
from datetime import datetime

import matplotlib
import pandas as pd
import plotly.graph_objects as go
import plotly.offline
import polars as pl

import imperfekt


def matplotlib_fig_to_html(fig) -> str:
    """Converts a Matplotlib figure to an HTML img tag."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=150)
    buf.seek(0)
    img_b64 = base64.b64encode(buf.read()).decode("utf-8")
    buf.close()
    return f'<img src="data:image/png;base64,{img_b64}" alt=""/>'


def fig_to_html(fig) -> str:
    """Converts a plotly or matplotlib figure to HTML."""
    if isinstance(fig, go.Figure):
        return fig.to_html(full_html=False, include_plotlyjs=False, config={"responsive": True})
    elif isinstance(fig, matplotlib.figure.Figure):
        return matplotlib_fig_to_html(fig)
    return ""


def dataframe_to_html_table(df: pl.DataFrame, title: str = "") -> str:
    """Converts a Polars DataFrame to an HTML table."""
    if df.is_empty():
        return f'<p class="muted">No data available for {title}</p>'

    out = '<div class="table-wrap"><table><thead><tr>'
    out += "".join(
        f'<th class="num">{col}</th>' if dtype.is_numeric() else f"<th>{col}</th>"
        for col, dtype in df.schema.items()
    )
    out += "</tr></thead><tbody>"
    for row in df.iter_rows():
        out += "<tr>"
        for val in row:
            numeric = isinstance(val, (int, float)) and not isinstance(val, bool)
            text = "N/A" if val is None else f"{val:.4g}" if isinstance(val, float) else str(val)
            out += f'<td class="num">{text}</td>' if numeric else f"<td>{text}</td>"
        out += "</tr>"
    return out + "</tbody></table></div>"


def pandas_to_html_table(pdf, index: bool = True) -> str:
    """Converts a pandas DataFrame to an HTML table inside a scrollable wrapper."""
    numeric = [pd.api.types.is_numeric_dtype(dt) for dt in pdf.dtypes]
    head = "<th></th>" if index else ""
    for col, is_num in zip(pdf.columns, numeric):
        name = html.escape(" / ".join(map(str, col)) if isinstance(col, tuple) else str(col))
        head += f'<th class="num">{name}</th>' if is_num else f"<th>{name}</th>"
    out = f'<div class="table-wrap"><table border="0"><thead><tr>{head}</tr></thead><tbody>'
    for idx, row in zip(pdf.index, pdf.itertuples(index=False)):
        out += "<tr>"
        if index:
            label = " / ".join(map(str, idx)) if isinstance(idx, tuple) else str(idx)
            out += f"<th>{html.escape(label)}</th>"
        for val, is_num in zip(row, numeric):
            text = "NaN" if pd.isna(val) else f"{val:.4g}" if isinstance(val, float) else str(val)
            text = html.escape(text)
            out += f'<td class="num">{text}</td>' if is_num else f"<td>{text}</td>"
        out += "</tr>"
    return out + "</tbody></table></div>"


def format_p(p) -> str:
    """Formats a p-value: "< 0.001" below 0.001, else three decimals; None/NaN as "–"."""
    if p is None or math.isnan(p):
        return "–"
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def human_duration(seconds) -> str:
    """Formats seconds as "40 s", "15.0 min", "2.5 h" or "3.0 d"; None/NaN as "–"."""
    if seconds is None or math.isnan(seconds):
        return "–"
    if seconds < 60:
        return f"{seconds:.0f} s"
    if seconds < 3600:
        return f"{seconds / 60:.1f} min"
    if seconds < 86400:
        return f"{seconds / 3600:.1f} h"
    return f"{seconds / 86400:.1f} d"


def column_median(df: pl.DataFrame | None, col: str) -> float | None:
    """Median of a column without nulls/NaN, or None if there is no value."""
    if df is None or col not in df.columns:
        return None
    median = df[col].drop_nulls().drop_nans().median()
    return None if median is None else float(median)


def build_meta(analysis) -> list[tuple[str, str]]:
    """Meta line entries shared by all aspects, read from the analysis instance."""
    n_cases = analysis.df[analysis.id_col].n_unique()
    meta = []
    if hasattr(analysis, "imperfection"):
        meta.append(("Imperfection", analysis.imperfection))
    meta += [
        ("Cases", str(n_cases)),
        ("Rows", str(analysis.df.height)),
        ("Variables", ", ".join(map(str, analysis.cols))),
    ]
    if hasattr(analysis, "alpha"):
        meta.append(("α", str(analysis.alpha)))
    return meta


def not_computed(method: str) -> str:
    """Placeholder shown in place of the content of a section whose results are missing."""
    return f'<p class="muted">Not computed. Run {method}() first.</p>'


def render_plots(items: list[tuple[str, str]]) -> str:
    """Native <details> blocks, one per (summary, html) pair; the first one is open."""
    return "".join(
        f'<details class="plot"{" open" if i == 0 else ""}><summary>{summary}</summary>'
        f"{body}</details>"
        for i, (summary, body) in enumerate(items)
    )


def render_kpi(label: str, value: str | None, note: str) -> str:
    """One KPI tile; a value of None renders as the "not computed" tile."""
    if value is None:
        value, note = "–", "not computed"
    return (
        f'<div class="kpi"><span class="kpi-label">{label}</span>'
        f'<span class="kpi-value">{value}</span><span class="kpi-note">{note}</span></div>'
    )


_LABELS = {
    "descriptive": "Descriptive",
    "exploratory": "Exploratory",
    "case-robust": "Case-robust",
}


def render_label(label: str) -> str:
    """The small label badge of a section."""
    return f'<span class="label label-{label}">{_LABELS[label]}</span>'


def render_section(
    section_id: str,
    title: str,
    body: str,
    *,
    label: str | None = None,
    description: str | None = None,
) -> str:
    """A report section as a card."""
    badge = render_label(label) if label else ""
    desc = f'<p class="description">{description}</p>' if description else ""
    return (
        f'<section class="section" id="{section_id}"><div class="section-head">'
        f"<h2>{title}</h2>{badge}</div>{desc}{body}</section>"
    )


def render_report(
    *,
    aspect: str,
    title: str | None,
    meta: list[tuple[str, str]],
    kpis: list[str],
    sections: list[tuple[str, str, str]],
    heading: str,
    intro: str,
    aspect_links: dict[str, str] | None = None,
) -> str:
    """
    The complete HTML page of an aspect report.

    Args:
        aspect: Display name of the aspect, e.g. "Intravariable".
        title: Optional addition to the page title.
        meta: (label, value) pairs of the meta line.
        kpis: The rendered KPI tiles.
        sections: (section_id, title, html) per section; the title is used in the table of contents.
        heading: One-line question the report answers.
        intro: One sentence introducing the report.
        aspect_links: Display name -> relative href of the reports of all aspects, for the switcher.
    """
    page_title = f"{aspect} report" + (f" – {title}" if title else "")
    switcher = ""
    if aspect_links:
        links = "".join(
            '<a href="#" aria-current="page">' + name + "</a>"
            if name == aspect
            else f'<a href="{href}">{name}</a>'
            for name, href in aspect_links.items()
        )
        switcher = f'<nav class="aspect-nav" aria-label="Aspects">{links}</nav>'
    meta_items = [*meta, ("Generated", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))]
    meta_html = (
        "".join(
            f'<span class="meta-item"><span class="muted">{label}</span> {value}</span>'
            for label, value in meta_items
        )
        + f'<span class="meta-item muted">imperfekt {imperfekt.__version__}</span>'
    )
    toc = "".join(f'<a href="#{sid}">{stitle}</a>' for sid, stitle, _ in sections)
    body = (
        f'<h1>{heading}</h1><p class="intro">{intro}</p>'
        f'<div class="kpis">{"".join(kpis)}</div>' + "".join(s for _, _, s in sections)
    )
    plotly_script = ""
    if "plotly-graph-div" in body:
        version = plotly.offline.get_plotlyjs_version()
        plotly_script = f'<script src="https://cdn.plot.ly/plotly-{version}.min.js"></script>'
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{html.escape(page_title)}</title>
{plotly_script}
<style>{get_report_css()}</style>
</head>
<body>
<header class="top">
<div class="top-row">
<div class="brand"><span class="wordmark">imperfekt</span><span class="report-name">{page_title}</span></div>
{switcher}
</div>
<div class="meta">{meta_html}</div>
</header>
<div class="layout">
<nav class="toc" aria-label="On this page"><div class="toc-title">On this page</div>{toc}</nav>
<main class="main">{body}</main>
</div>
</body>
</html>
"""


def get_report_css() -> str:
    """CSS of the shared report template."""
    return """
*{box-sizing:border-box}
body{margin:0;background:#F6F6F3;color:#17191C;line-height:1.5;font-size:15px;
font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Inter,Roboto,sans-serif}
a{color:#2457C5}
.muted{color:#5B616B}
.top{background:#FFFFFF;border-bottom:1px solid #E3E3DE;padding:14px 24px}
.top-row{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:12px}
.wordmark{font-weight:700;font-size:1.1rem;margin-right:12px}
.report-name{color:#5B616B}
.aspect-nav{display:flex;flex-wrap:wrap;gap:4px}
.aspect-nav a{padding:4px 12px;border-radius:6px;text-decoration:none;color:#5B616B;border:1px solid transparent}
.aspect-nav a:hover{color:#2457C5}
.aspect-nav a[aria-current]{color:#17191C;border-color:#E3E3DE;background:#F6F6F3;font-weight:600}
.meta{display:flex;flex-wrap:wrap;gap:4px 20px;margin-top:8px;font-size:.85rem}
.layout{display:flex;flex-wrap:wrap;gap:24px;max-width:1280px;margin:0 auto;padding:24px;align-items:flex-start}
.toc{flex:0 0 200px;position:sticky;top:16px;display:flex;flex-direction:column;gap:2px;font-size:.9rem}
.toc-title{font-size:.75rem;text-transform:uppercase;letter-spacing:.05em;color:#5B616B;margin-bottom:6px}
.toc a{text-decoration:none;padding:3px 0}
.toc a:hover{text-decoration:underline}
.main{flex:1 1 560px;min-width:0}
h1{font-size:1.5rem;margin:0 0 6px}
.intro{margin:0 0 18px;color:#5B616B}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin-bottom:20px}
.kpi{display:flex;flex-direction:column;gap:2px;background:#FFFFFF;border:1px solid #E3E3DE;border-radius:10px;padding:14px 16px}
.kpi-label{font-size:.8rem;color:#5B616B}
.kpi-value{font-size:1.5rem;font-weight:600;font-family:ui-monospace,SFMono-Regular,Menlo,monospace}
.kpi-note{font-size:.78rem;color:#5B616B}
.section{background:#FFFFFF;border:1px solid #E3E3DE;border-radius:10px;padding:20px 22px;margin-bottom:16px;scroll-margin-top:16px}
.section-head{display:flex;flex-wrap:wrap;align-items:center;gap:10px}
.section h2{font-size:1.15rem;margin:0}
.section h3{font-size:1rem;margin:20px 0 6px}
.description{margin:6px 0 14px;color:#5B616B}
.note{margin:10px 0;color:#5B616B;font-size:.9rem}
.label{font-size:.72rem;font-weight:600;padding:2px 8px;border-radius:999px}
.label-descriptive{background:#EEF1F6;color:#2B3A55}
.label-exploratory{background:#FCEFE3;color:#8A3D06}
.label-case-robust{background:#E6F0EA;color:#1F5A36}
.table-wrap{overflow-x:auto;margin:10px 0}
table{border-collapse:collapse;width:100%;font-size:.88rem}
th{text-align:left;font-weight:600;color:#5B616B;border-bottom:1px solid #E3E3DE;padding:6px 10px;white-space:nowrap}
td{border-bottom:1px solid #EFEFEA;padding:6px 10px}
th.num{text-align:right}
td.num{text-align:right;font-family:ui-monospace,SFMono-Regular,Menlo,monospace}
tbody tr:last-child td{border-bottom:0}
details.plot{border:1px solid #E3E3DE;border-radius:8px;margin:10px 0}
details.plot summary{cursor:pointer;padding:8px 12px;font-weight:600;font-size:.9rem}
details.plot[open] summary{border-bottom:1px solid #E3E3DE}
details.plot>*:not(summary){margin:12px;max-width:calc(100% - 24px)}
img{display:block;max-width:min(100%,860px);height:auto;margin:0 auto}
@media (max-width:800px){.toc{position:static;flex-basis:100%}.layout{padding:14px}}
"""
