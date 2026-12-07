"""Every aspect class writes case_metrics/case_summary.csv; the pooled summaries are gone."""

import matplotlib
import matplotlib.pyplot as plt
import polars as pl
import pytest

from imperfekt import (
    IntervariableImperfection,
    IntravariableImperfection,
    Irregularity,
    Preliminary,
    case_metrics,
    datasets,
)
from imperfekt.analysis.irregularity.irregularity import IrregularityResults

CLASSES = {
    "preliminary": Preliminary,
    "intravariable": IntravariableImperfection,
    "intervariable": IntervariableImperfection,
    "irregularity": Irregularity,
}


@pytest.fixture(autouse=True)
def _no_plot_windows(monkeypatch):
    monkeypatch.setattr(matplotlib.pyplot, "show", lambda *a, **k: None)
    plt.close("all")


def _df() -> pl.DataFrame:
    return datasets.mcar_df(n_cases=8, n_steps=(10, 20), p=0.3, irregular=True, seed=2)


@pytest.mark.parametrize("aspect", CLASSES)
def test_case_metrics_writes_case_summary(tmp_path, aspect):
    from imperfekt import summarize

    df = _df()
    CLASSES[aspect](df=df, save_path=tmp_path, renderer=None).case_metrics(save_results=True)

    path = tmp_path / "case_metrics" / "case_summary.csv"
    assert path.exists()
    written = pl.read_csv(path, schema_overrides={"variable": pl.String})
    expected = summarize(case_metrics(df).filter(pl.col("aspect") == aspect))
    keys = ["aspect", "variable", "metric"]
    assert set(written["aspect"]) == {aspect}
    assert written.height == expected.height
    assert written.sort(keys, nulls_last=True).select(*keys, "n").equals(
        expected.sort(keys, nulls_last=True).select(*keys, "n")
    )


@pytest.mark.parametrize("aspect", ["intravariable", "intervariable", "irregularity"])
def test_run_writes_no_pooled_summary_csv(tmp_path, aspect):
    CLASSES[aspect](df=_df(), save_path=tmp_path, renderer=None).run(save_results=True)

    assert list(tmp_path.glob("*_summary.csv")) == []


def test_pooled_duplicates_are_removed():
    assert not hasattr(Irregularity, "dominant_frequency")
    irregularity = IrregularityResults()
    assert not hasattr(irregularity, "ins_global_statistics")
    assert not hasattr(irregularity, "domf_frequency_summary")

    intra = IntravariableImperfection(df=_df(), save_path=None, renderer=None).results
    assert not hasattr(intra, "cs_overall_statistics")
    assert not hasattr(intra, "gs_gap_dominant")

    inter = IntervariableImperfection(df=_df(), save_path=None, renderer=None).results
    assert not hasattr(inter, "rs_overall_statistics")
