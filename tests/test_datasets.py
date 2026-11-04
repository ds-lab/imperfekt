import numpy as np
import polars as pl
import pytest

from imperfekt import datasets
from imperfekt.analysis.intervariable.intervariable import IntervariableImperfection
from imperfekt.analysis.intravariable.intravariable import IntravariableImperfection

VITALS = ["heartrate", "resprate", "o2sat", "sbp"]
GENERATORS = [
    datasets.mcar_df,
    datasets.mar_df,
    datasets.mnar_df,
    datasets.sequential_df,
    datasets.block_df,
    datasets.time_trend_df,
]


def missing_rate(df: pl.DataFrame, cols: list[str] = VITALS) -> float:
    return sum(df[c].null_count() for c in cols) / (df.height * len(cols))


def intravariable_metrics(df: pl.DataFrame) -> pl.DataFrame:
    iv = IntravariableImperfection(df=df, cols=VITALS, save_path=None, renderer=None)
    iv.case_metrics(bin_resolution_seconds=300.0, save_results=False)
    return iv.results.cm_case_metrics


def intervariable_metrics(df: pl.DataFrame, rows: str = "occasions") -> pl.DataFrame:
    iv = IntervariableImperfection(df=df, cols=VITALS, save_path=None, renderer=None, rows=rows)
    iv.case_metrics(save_results=False)
    return iv.results.cm_case_metrics


# --------------------------------------------------------------------------- #
# Shape and contract
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("make_df", GENERATORS)
def test_layout_matches_imperfekt_input(make_df):
    df = make_df(n_cases=10, n_steps=20)
    assert df.columns == ["id", "clock", *VITALS]
    assert df.schema["clock"] == pl.Datetime("us")
    assert df["id"].n_unique() == 10
    assert df.height == 200
    assert df.equals(df.sort(["id", "clock"]))


@pytest.mark.parametrize("make_df", GENERATORS)
def test_missing_values_are_nulls_not_nan(make_df):
    # imperfekt's mask uses is_null(); NaN would silently count as observed.
    df = make_df(n_cases=10)
    assert all(df[c].is_nan().sum() == 0 for c in VITALS)
    assert missing_rate(df) > 0


@pytest.mark.parametrize("make_df", GENERATORS)
def test_same_seed_same_frame(make_df):
    assert make_df(seed=3).equals(make_df(seed=3))
    assert not make_df(seed=3).equals(make_df(seed=4))


@pytest.mark.parametrize("make_df", GENERATORS)
def test_complete_frame_is_fully_observed_and_agrees_where_observed(make_df):
    observed, complete = make_df(n_cases=10, return_complete=True)
    assert missing_rate(complete) == 0
    for c in VITALS:
        both = pl.DataFrame({"o": observed[c], "c": complete[c]}).drop_nulls()
        assert (both["o"] == both["c"]).all()


def test_variable_case_lengths_and_custom_variables():
    df = datasets.mcar_df(n_cases=30, n_steps=(5, 15), variables=["a", "b"])
    lengths = df.group_by("id").len()["len"]
    assert lengths.min() >= 5 and lengths.max() <= 15 and lengths.n_unique() > 1
    assert df.columns == ["id", "clock", "a", "b"]


def test_irregular_sampling_has_varying_intervals():
    regular = datasets.mcar_df(n_cases=5)
    irregular = datasets.mcar_df(n_cases=5, irregular=True)

    def interval_sd(df: pl.DataFrame) -> float:
        return df.select(pl.col("clock").diff().over("id").dt.total_seconds().std()).item()

    assert interval_sd(regular) == 0
    assert interval_sd(irregular) > 0


@pytest.mark.parametrize(
    "call",
    [
        lambda: datasets.mcar_df(p=0.0),
        lambda: datasets.mcar_df(p=1.0),
        lambda: datasets.mcar_df(n_steps=1),
        lambda: datasets.mcar_df(n_cases=0),
        lambda: datasets.mar_df(driver="not_a_variable"),
        lambda: datasets.mar_df(variables=["only_one"]),
        lambda: datasets.block_df(block_width=5),
        lambda: datasets.sequential_df(seq_len=0),
        lambda: datasets.time_trend_df(p_end=1.5),
    ],
)
def test_invalid_parameters_raise(call):
    with pytest.raises(ValueError):
        call()


# --------------------------------------------------------------------------- #
# Each pattern has the property it promises
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("p", [0.1, 0.3])
def test_mcar_rate(p):
    assert missing_rate(datasets.mcar_df(p=p)) == pytest.approx(p, abs=0.02)


def test_mar_driver_is_observed_and_drives_missingness():
    df = datasets.mar_df(p=0.3, strength=2.0)
    assert df["heartrate"].null_count() == 0
    assert missing_rate(df, ["resprate", "o2sat", "sbp"]) == pytest.approx(0.3, abs=0.02)
    hr_when_missing = df.filter(pl.col("sbp").is_null())["heartrate"].mean()
    hr_when_observed = df.filter(pl.col("sbp").is_not_null())["heartrate"].mean()
    assert hr_when_missing > hr_when_observed + 5


def test_mnar_hides_high_values():
    observed, complete = datasets.mnar_df(p=0.3, strength=2.0, return_complete=True)
    assert missing_rate(observed) == pytest.approx(0.3, abs=0.02)
    for c in VITALS:
        assert observed[c].mean() < complete[c].mean()


@pytest.mark.parametrize("make_df", [datasets.sequential_df, datasets.block_df])
def test_run_patterns_approximate_target_rate(make_df):
    # Overlapping runs make the realised rate a little lower than p.
    assert 0.12 < missing_rate(make_df(p=0.2)) <= 0.2


def test_block_default_drops_whole_rows():
    df = datasets.block_df()
    n_missing = df.select(pl.sum_horizontal(pl.col(c).is_null() for c in VITALS)).to_series()
    assert set(n_missing.unique().to_list()) == {0, len(VITALS)}


def test_time_trend_is_back_loaded():
    df = datasets.time_trend_df(n_cases=50, n_steps=100, p_start=0.0, p_end=0.6)
    halves = (
        df.with_columns((pl.col("clock").rank("ordinal").over("id") > 50).alias("second_half"))
        .group_by("second_half")
        .agg(pl.col("sbp").is_null().mean().alias("rate"))
    )
    rate = dict(zip(halves["second_half"], halves["rate"]))
    assert rate[True] > rate[False] + 0.2


# --------------------------------------------------------------------------- #
# imperfekt's case metrics pick up each pattern
# --------------------------------------------------------------------------- #


def test_indicated_pct_recovers_mcar_rate():
    metrics = intravariable_metrics(datasets.mcar_df(p=0.2))
    assert metrics["indicated_pct"].mean() == pytest.approx(20, abs=2)


def test_centroid_separates_time_trend_from_mcar():
    mcar = intravariable_metrics(datasets.mcar_df())["indicated_centroid"].median()
    back = intravariable_metrics(datasets.time_trend_df())["indicated_centroid"].median()
    front = intravariable_metrics(datasets.time_trend_df(p_start=0.5, p_end=0.05))[
        "indicated_centroid"
    ].median()
    assert mcar == pytest.approx(0.5, abs=0.05)
    assert back > 0.6
    assert front < 0.4


@pytest.mark.parametrize("make_df", [datasets.sequential_df, datasets.block_df])
def test_run_patterns_have_single_gap_length(make_df):
    # Every internal gap spans exactly one run, so the gap-length distribution collapses.
    mcar = intravariable_metrics(datasets.mcar_df())["gap_entropy"].median()
    runs = intravariable_metrics(make_df())["gap_entropy"].median()
    assert mcar > 0.4
    assert runs == 0.0


def test_block_pattern_is_pure_co_missingness():
    # Whole-row dropouts on the sampling schedule: the all-null rows are the signal, so
    # they must stay in (rows="all"); dropping them would erase the blocks.
    metrics = intervariable_metrics(datasets.block_df(), rows="all")
    # Cases that happened to get no block are fully observed and have no co-missingness.
    metrics = metrics.filter(pl.col("avg_indicated_pct") > 0)
    assert metrics.height > 0
    for col, expected in [
        ("co_concentration", 100.0),
        ("max_pair_overlap", 1.0),
        ("pattern_entropy", 0.0),
    ]:
        values = metrics[col].drop_nulls()
        assert np.allclose(values.to_numpy(), expected), col


def test_mcar_has_only_chance_co_missingness():
    metrics = intervariable_metrics(datasets.mcar_df())
    assert metrics["co_concentration"].median() < 50
    assert metrics["max_pair_overlap"].median() < 0.7
