"""HTML report markup contract of the four aspects."""

import re
from html.parser import HTMLParser

import matplotlib
import plotly.offline
import polars as pl
import pytest

import imperfekt
from imperfekt import (
    Imperfekt,
    Intervariable,
    Intravariable,
    Irregularity,
    Preliminary,
    datasets,
)

matplotlib.use("Agg")

ASPECTS = ["preliminary", "irregularity", "intravariable", "intervariable"]
ASPECT_CLASSES = [Preliminary, Irregularity, Intravariable, Intervariable]
EMOJI = re.compile("[\U0001f300-\U0001faff☀-➿]")
VOID_TAGS = {"meta", "link", "img", "br", "hr", "input", "area", "base", "col", "source"}


class Node:
    def __init__(self, tag, attrs, parent=None):
        self.tag = tag
        self.attrs = dict(attrs)
        self.parent = parent
        self.children = []
        self.texts = []

    @property
    def classes(self):
        return (self.attrs.get("class") or "").split()

    def walk(self):
        yield self
        for child in self.children:
            yield from child.walk()

    def find_all(self, tag, cls=None):
        return [n for n in self.walk() if n.tag == tag and (cls is None or cls in n.classes)]

    def text(self):
        return "".join(self.texts) + "".join(c.text() for c in self.children)


class _Parser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.root = Node("root", [])
        self.cur = self.root

    def handle_starttag(self, tag, attrs):
        node = Node(tag, attrs, self.cur)
        self.cur.children.append(node)
        if tag not in VOID_TAGS:
            self.cur = node

    def handle_endtag(self, tag):
        node = self.cur
        while node is not self.root and node.tag != tag:
            node = node.parent
        if node is not self.root:
            self.cur = node.parent

    def handle_data(self, data):
        self.cur.texts.append(data)


def parse(path):
    parser = _Parser()
    parser.feed(path.read_text(encoding="utf-8"))
    return parser.root


def kpis(root):
    """(label, value, note) of every kpi tile."""
    tiles = []
    for tile in root.find_all("div", "kpi"):
        parts = [
            n.text().strip()
            for cls in ("kpi-label", "kpi-value", "kpi-note")
            for n in tile.find_all("span", cls)[:1]
        ]
        tiles.append(tuple(parts))
    return tiles


def kpi_by_label(root, fragment):
    return next(t for t in kpis(root) if fragment in t[0])


def section(root, section_id):
    found = [n for n in root.find_all("section", "section") if n.attrs.get("id") == section_id]
    assert len(found) == 1, f"section #{section_id} not found exactly once"
    return found[0]


def format_p(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


PLOTLY_SRC = f"https://cdn.plot.ly/plotly-{plotly.offline.get_plotlyjs_version()}.min.js"


def script_srcs(root):
    return [s.attrs["src"] for s in root.find_all("script") if s.attrs.get("src")]


def report_path(save_path, aspect):
    return save_path / aspect / f"{aspect}_report.html"


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    save_path = tmp_path_factory.mktemp("reports")
    df = datasets.mar_df(n_cases=12, n_steps=(12, 24), seed=0)
    imp = Imperfekt(df, save_path=save_path, renderer=None, plot_library="matplotlib")
    imp.run()
    roots = {
        a: parse(report_path(save_path, a)) for a in ASPECTS if report_path(save_path, a).exists()
    }
    return imp, save_path, roots


@pytest.fixture
def roots(run):
    return run[2]


def test_all_reports_exist_with_version(run):
    _, save_path, _ = run
    for aspect in ASPECTS:
        path = report_path(save_path, aspect)
        assert path.exists(), f"{path} missing"
        assert f"imperfekt {imperfekt.__version__}" in path.read_text(encoding="utf-8")


def test_toc_anchors_resolve_and_ids_are_unique(roots):
    assert set(roots) == set(ASPECTS)
    for root in roots.values():
        ids = [n.attrs["id"] for n in root.walk() if "id" in n.attrs]
        assert len(ids) == len(set(ids))
        toc_ids = [
            a.attrs["href"][1:]
            for toc in root.find_all("nav", "toc")
            for a in toc.find_all("a")
            if a.attrs.get("href", "").startswith("#")
        ]
        assert toc_ids
        assert all(i in ids for i in toc_ids)
        section_ids = [n.attrs["id"] for n in root.find_all("section", "section")]
        assert section_ids
        assert set(section_ids) <= set(toc_ids)


def test_aspect_nav_links_to_other_reports(run):
    _, save_path, roots = run
    assert set(roots) == set(ASPECTS)
    for aspect, root in roots.items():
        navs = root.find_all("nav", "aspect-nav")
        assert len(navs) == 1
        hrefs = [
            a.attrs["href"]
            for a in navs[0].find_all("a")
            if a.attrs.get("href") and not a.attrs["href"].startswith("#")
        ]
        folder = report_path(save_path, aspect).parent
        targets = {(folder / h).resolve() for h in hrefs}
        expected = {report_path(save_path, o).resolve() for o in ASPECTS if o != aspect}
        assert expected <= targets
        assert all(t.exists() for t in targets)


def test_standalone_report_has_no_aspect_nav(tmp_path):
    df = datasets.mar_df(n_cases=6, n_steps=(8, 12), seed=0)
    irr = Irregularity(df, save_path=tmp_path, renderer=None)
    irr.run(save_results=False)
    irr.generate_html_report()
    path = tmp_path / "irregularity_report.html"
    assert path.exists()
    assert parse(path).find_all("nav", "aspect-nav") == []


def test_sections_carry_their_labels(roots):
    expected = {
        "intravariable": {
            "gap-returns": "label-exploratory",
            "windowed-significance": "label-case-robust",
        },
        "intervariable": {
            "mcar-test": "label-exploratory",
            "mar-mnar-test": "label-exploratory",
            "symmetric-correlation": "label-exploratory",
            "asymmetric-correlation": "label-exploratory",
        },
    }
    for aspect, sections in expected.items():
        root = roots[aspect]
        for section_id, label in sections.items():
            assert section(root, section_id).find_all("span", label), f"{aspect}#{section_id}"


def test_every_report_has_four_kpi_tiles(roots):
    assert set(roots) == set(ASPECTS)
    for root in roots.values():
        assert len(root.find_all("div", "kpi")) == 4


def test_irregularity_kpis(run):
    imp, _, roots = run
    cv = imp.irregularity.results.cm_case_metrics["interval_cv"].drop_nulls().median()
    root = roots["irregularity"]
    assert f"{cv:.2f}" in [value for _, value, _ in kpis(root)]
    _, value, note = kpi_by_label(root, "Burstiness")
    assert value == "–"
    assert note == "not computed"


def test_intervariable_mcar_kpi_shows_p_value(run):
    imp, _, roots = run
    p = imp.intervariable.results.mcar_results["little_mcar_test"]["p_value"]
    _, value, _ = kpi_by_label(roots["intervariable"], "MCAR")
    assert value == format_p(p)


def test_plotly_report_has_one_pinned_script(tmp_path):
    df = datasets.mar_df(n_cases=6, n_steps=(8, 12), seed=0)
    obj = Intravariable(df, save_path=tmp_path, renderer=None, plot_library="plotly")
    obj.run(save_results=False)
    obj.generate_html_report()
    text = (tmp_path / "intravariable_report.html").read_text(encoding="utf-8")
    assert "plotly-graph-div" in text
    assert script_srcs(parse(tmp_path / "intravariable_report.html")) == [PLOTLY_SRC]
    assert "plotly-latest" not in text


def test_matplotlib_reports_load_plotly_only_for_plotly_figures(run):
    """No JavaScript of our own; plotly.js only when a Plotly figure is embedded."""
    _, save_path, _ = run
    for aspect in ASPECTS:
        path = report_path(save_path, aspect)
        text = path.read_text(encoding="utf-8")
        if "plotly-graph-div" in text:
            assert script_srcs(parse(path)) == [PLOTLY_SRC], aspect
        else:
            assert "<script" not in text.lower(), aspect


def test_reports_contain_no_emoji(run):
    _, save_path, _ = run
    for aspect in ASPECTS:
        text = report_path(save_path, aspect).read_text(encoding="utf-8")
        text = re.sub(r"""src=(["'])data:.*?\1""", "", text, flags=re.S)
        assert not EMOJI.search(text), aspect


@pytest.mark.parametrize("cls", ASPECT_CLASSES)
def test_report_without_analysis_shows_placeholders(cls, tmp_path):
    df: pl.DataFrame = datasets.mar_df(n_cases=4, n_steps=(6, 8), seed=0)
    obj = cls(df, save_path=tmp_path, renderer=None)
    obj.generate_html_report()
    path = tmp_path / f"{cls.ASPECT}_report.html"
    assert path.exists()
    tiles = kpis(parse(path))
    assert len(tiles) == 4
    assert any(value == "–" for _, value, _ in tiles)


@pytest.mark.parametrize("index", [True, False])
def test_pandas_to_html_table_marks_numeric_column_with_num_class(index):
    import pandas as pd

    from imperfekt.analysis.utils.html_reporting_helpers import pandas_to_html_table

    pdf = pd.DataFrame({"name": ["a", "b"], "value": [1.5, 2.5]})
    root = _Parser()
    root.feed(pandas_to_html_table(pdf, index=index))
    table = root.root
    ths = {th.text().strip(): th for th in table.find_all("th")}
    assert "num" in ths["value"].classes
    assert "num" not in ths["name"].classes

    for row in table.find_all("tr"):
        tds = row.find_all("td")
        if not tds:
            continue
        assert "num" not in tds[-2].classes
        assert "num" in tds[-1].classes
