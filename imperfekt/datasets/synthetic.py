"""
Synthetic example datasets with known imperfection patterns.

Every generator returns a wide polars DataFrame in the layout imperfekt expects
(``id``, ``clock``, one column per variable) with missing values as polars nulls,
so it can be passed straight to ``Imperfekt``. The complete (fully observed) values
are simulated vital signs: a per-case baseline plus AR(1) fluctuation, so the
observed-value analyses (preliminary, MAR/MNAR test) have realistic input too.

The missingness mechanisms follow the taxonomy of PyGrinder
(https://github.com/WenjieDu/PyGrinder): MCAR, MAR (logistic), MNAR (value-based),
sequential runs, co-missing blocks and time-dependent missingness. They are
reimplemented here in numpy with an explicit seed instead of depending on PyGrinder,
which requires torch.
"""

from collections.abc import Callable
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from imperfekt.config.global_settings import VITALS

# mean, between-case sd, within-case sd, lower bound, upper bound
_VITAL_PROFILES: dict[str, tuple[float, float, float, float, float]] = {
    "heartrate": (85.0, 15.0, 5.0, 30.0, 220.0),
    "resprate": (18.0, 4.0, 2.0, 5.0, 60.0),
    "o2sat": (96.0, 2.5, 1.0, 70.0, 100.0),
    "sbp": (125.0, 20.0, 8.0, 60.0, 250.0),
}
_GENERIC_PROFILE = (0.0, 1.0, 0.5, -np.inf, np.inf)
_AR_COEF = 0.8


class _Panel:
    """Complete panel in flat form: one row per (case, timestamp), one column per variable."""

    def __init__(
        self,
        values: np.ndarray,
        case_bounds: list[tuple[int, int]],
        t_norm: np.ndarray,
        variables: list[str],
    ):
        self.values = values  # (n_rows, n_vars)
        self.case_bounds = case_bounds  # [start, end) row slice of each case
        self.t_norm = t_norm  # position of each row on its case's [0, 1] timeline
        self.variables = variables


# A mask function receives the complete panel and returns a boolean array of the same
# shape (True = missing).
MaskFn = Callable[[_Panel, np.random.Generator], np.ndarray]


def _simulate_panel(
    n_cases: int,
    n_steps: int | tuple[int, int],
    variables: list[str],
    freq_seconds: float,
    irregular: bool,
    rng: np.random.Generator,
) -> tuple[_Panel, list[str], list[datetime]]:
    if n_cases < 1:
        raise ValueError(f"n_cases must be >= 1, got {n_cases}")
    lo, hi = (n_steps, n_steps) if isinstance(n_steps, int) else n_steps
    if lo < 2 or hi < lo:
        raise ValueError(f"n_steps must be >= 2 (or a valid (min, max) range), got {n_steps}")

    width = len(str(n_cases - 1))
    profiles = [_VITAL_PROFILES.get(v, _GENERIC_PROFILE) for v in variables]
    blocks: list[np.ndarray] = []
    ids: list[str] = []
    clocks: list[datetime] = []
    t_norms: list[np.ndarray] = []
    bounds: list[tuple[int, int]] = []
    row = 0
    for i in range(n_cases):
        length = int(rng.integers(lo, hi + 1))

        if irregular:
            # Gamma intervals with the requested mean and a CV of 0.5, at least one second.
            intervals = np.maximum(np.round(rng.gamma(4.0, freq_seconds / 4.0, length - 1)), 1.0)
        else:
            intervals = np.full(length - 1, float(freq_seconds))
        offsets = np.concatenate([[0.0], np.cumsum(intervals)])
        start = datetime(2024, 1, 1) + timedelta(days=int(rng.integers(0, 365)))
        clocks.extend(start + timedelta(seconds=float(s)) for s in offsets)
        t_norms.append(offsets / offsets[-1])

        case_values = np.empty((length, len(variables)))
        for j, (mean, between_sd, within_sd, v_lo, v_hi) in enumerate(profiles):
            noise = rng.normal(0.0, within_sd * np.sqrt(1 - _AR_COEF**2), length)
            noise[0] = rng.normal(0.0, within_sd)
            for k in range(1, length):
                noise[k] += _AR_COEF * noise[k - 1]
            baseline = rng.normal(mean, between_sd)
            case_values[:, j] = np.clip(baseline + noise, v_lo, v_hi)
        blocks.append(case_values)

        ids.extend([f"case_{i:0{width}d}"] * length)
        bounds.append((row, row + length))
        row += length

    values = np.round(np.vstack(blocks), 1)
    return _Panel(values, bounds, np.concatenate(t_norms), variables), ids, clocks


def _build(
    mask_fn: MaskFn,
    n_cases: int,
    n_steps: int | tuple[int, int],
    variables: list[str] | None,
    freq_seconds: float,
    irregular: bool,
    seed: int | None,
    return_complete: bool,
) -> pl.DataFrame | tuple[pl.DataFrame, pl.DataFrame]:
    rng = np.random.default_rng(seed)
    variables = list(variables) if variables is not None else list(VITALS.PARAMS)
    if not variables:
        raise ValueError("variables must contain at least one column name")
    panel, ids, clocks = _simulate_panel(n_cases, n_steps, variables, freq_seconds, irregular, rng)
    missing = mask_fn(panel, rng)

    index = {"id": ids, "clock": clocks}
    complete = pl.DataFrame({**index, **{v: panel.values[:, j] for j, v in enumerate(variables)}})
    observed = complete.with_columns(
        pl.when(pl.Series(missing[:, j])).then(None).otherwise(pl.col(v)).alias(v)
        for j, v in enumerate(variables)
    )
    return (observed, complete) if return_complete else observed


def _check_rate(name: str, p: float) -> None:
    if not 0.0 < p < 1.0:
        raise ValueError(f"{name} must be in (0, 1), got {p}")


def _fit_logistic_intercept(score: np.ndarray, p: float) -> float:
    """Intercept a such that mean(sigmoid(a + score)) == p, found by bisection."""
    lo, hi = -50.0, 50.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if np.mean(1.0 / (1.0 + np.exp(-(mid + score)))) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _logistic_mask(score: np.ndarray, p: float, rng: np.random.Generator) -> np.ndarray:
    prob = 1.0 / (1.0 + np.exp(-(_fit_logistic_intercept(score, p) + score)))
    return np.asarray(rng.random(score.shape) < prob)


def _standardize(x: np.ndarray) -> np.ndarray:
    sd = x.std(axis=0)
    return np.asarray((x - x.mean(axis=0)) / np.where(sd > 0, sd, 1.0))


def _place_runs(
    panel: _Panel,
    rng: np.random.Generator,
    runs_per_case: Callable[[int], float],
    run_len: int,
    width: int,
) -> np.ndarray:
    """Place contiguous runs of ``run_len`` steps over ``width`` randomly chosen variables."""
    n_vars = len(panel.variables)
    missing = np.zeros(panel.values.shape, dtype=bool)
    for start, end in panel.case_bounds:
        length = end - start
        for _ in range(rng.poisson(runs_per_case(length))):
            t0 = start + int(rng.integers(0, max(length - run_len, 0) + 1))
            cols = rng.choice(n_vars, size=width, replace=False)
            missing[t0 : min(t0 + run_len, end), cols] = True
    return missing


# --------------------------------------------------------------------------- #
# Public generators
# --------------------------------------------------------------------------- #


def mcar_df(
    n_cases: int = 100,
    n_steps: int | tuple[int, int] = (24, 72),
    p: float = 0.2,
    variables: list[str] | None = None,
    freq_seconds: float = 300.0,
    irregular: bool = False,
    seed: int | None = 0,
    return_complete: bool = False,
) -> pl.DataFrame | tuple[pl.DataFrame, pl.DataFrame]:
    """
    Missing completely at random: every value is missing independently with probability ``p``.

    This is the reference pattern: no time structure, no co-missingness beyond chance,
    no dependence on values.

    Parameters:
        n_cases (int): Number of cases (encounters).
        n_steps (int | tuple[int, int]): Observations per case, or a (min, max) range from
            which each case's length is drawn uniformly.
        p (float): Probability that a value is missing.
        variables (list[str] | None): Variable names. Defaults to the vitals in
            ``VITALS.PARAMS`` (heartrate, resprate, o2sat, sbp), which get realistic value
            profiles; other names are simulated as standardized signals.
        freq_seconds (float): Sampling interval in seconds (mean interval if irregular).
        irregular (bool): If True, intervals are drawn from a gamma distribution (CV 0.5)
            instead of a fixed grid.
        seed (int | None): Random seed; the same seed always yields the same frame.
        return_complete (bool): If True, also return the fully observed frame.

    Returns:
        pl.DataFrame: Columns ``id``, ``clock`` and one column per variable, with nulls.
        If ``return_complete`` is True, a tuple ``(observed, complete)``.
    """
    _check_rate("p", p)

    def mask(panel: _Panel, rng: np.random.Generator) -> np.ndarray:
        return np.asarray(rng.random(panel.values.shape) < p)

    return _build(mask, n_cases, n_steps, variables, freq_seconds, irregular, seed, return_complete)


def mar_df(
    n_cases: int = 100,
    n_steps: int | tuple[int, int] = (24, 72),
    p: float = 0.3,
    strength: float = 2.0,
    driver: str | None = None,
    variables: list[str] | None = None,
    freq_seconds: float = 300.0,
    irregular: bool = False,
    seed: int | None = 0,
    return_complete: bool = False,
) -> pl.DataFrame | tuple[pl.DataFrame, pl.DataFrame]:
    """
    Missing at random: missingness of the other variables depends on the observed value of
    a fully observed ``driver`` variable, through a logistic model.

    P(missing) = sigmoid(a + strength * z_driver), with ``a`` fitted so the average missing
    rate of the non-driver variables is ``p``. Positive ``strength`` means high driver values
    make the other variables more likely to be missing; negative reverses it.

    Parameters:
        p (float): Target missing rate of the non-driver variables.
        strength (float): Logistic coefficient on the standardized driver value.
        driver (str | None): The fully observed variable. Defaults to the first variable.
        Other parameters: see ``mcar_df``.

    Returns:
        pl.DataFrame | tuple[pl.DataFrame, pl.DataFrame]: See ``mcar_df``.
    """
    _check_rate("p", p)

    def mask(panel: _Panel, rng: np.random.Generator) -> np.ndarray:
        if len(panel.variables) < 2:
            raise ValueError("mar_df needs at least two variables (a driver and a target)")
        d = panel.variables.index(driver) if driver is not None else 0
        z = _standardize(panel.values[:, [d]])
        score = np.repeat(strength * z, len(panel.variables), axis=1)
        missing = _logistic_mask(score, p, rng)
        missing[:, d] = False
        return missing

    if driver is not None and driver not in (variables or VITALS.PARAMS):
        raise ValueError(f"driver '{driver}' is not one of the variables")
    return _build(mask, n_cases, n_steps, variables, freq_seconds, irregular, seed, return_complete)


def mnar_df(
    n_cases: int = 100,
    n_steps: int | tuple[int, int] = (24, 72),
    p: float = 0.3,
    strength: float = 2.0,
    variables: list[str] | None = None,
    freq_seconds: float = 300.0,
    irregular: bool = False,
    seed: int | None = 0,
    return_complete: bool = False,
) -> pl.DataFrame | tuple[pl.DataFrame, pl.DataFrame]:
    """
    Missing not at random: each value's own (unobserved) magnitude decides whether it is missing.

    P(missing) = sigmoid(a + strength * z_value), with z standardized per variable and ``a``
    fitted so the average missing rate is ``p``. With positive ``strength`` high values go
    missing, so the observed mean is biased downward; compare against the frame returned by
    ``return_complete=True`` to see the bias.

    Parameters:
        p (float): Target missing rate.
        strength (float): Logistic coefficient on the standardized value itself.
        Other parameters: see ``mcar_df``.

    Returns:
        pl.DataFrame | tuple[pl.DataFrame, pl.DataFrame]: See ``mcar_df``.
    """
    _check_rate("p", p)

    def mask(panel: _Panel, rng: np.random.Generator) -> np.ndarray:
        return _logistic_mask(strength * _standardize(panel.values), p, rng)

    return _build(mask, n_cases, n_steps, variables, freq_seconds, irregular, seed, return_complete)


def sequential_df(
    n_cases: int = 100,
    n_steps: int | tuple[int, int] = (24, 72),
    p: float = 0.2,
    seq_len: int = 6,
    variables: list[str] | None = None,
    freq_seconds: float = 300.0,
    irregular: bool = False,
    seed: int | None = 0,
    return_complete: bool = False,
) -> pl.DataFrame | tuple[pl.DataFrame, pl.DataFrame]:
    """
    Sequential missingness: each variable independently loses contiguous runs of
    ``seq_len`` observations (e.g. a sensor that drops out for a while).

    Each (case, variable) gets on average ``p * n_steps / seq_len`` runs, so roughly a
    fraction ``p`` of values is missing (slightly less, since runs can overlap).

    Parameters:
        p (float): Approximate missing rate.
        seq_len (int): Length of each missing run, in observations.
        Other parameters: see ``mcar_df``.

    Returns:
        pl.DataFrame | tuple[pl.DataFrame, pl.DataFrame]: See ``mcar_df``.
    """
    _check_rate("p", p)
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}")

    def mask(panel: _Panel, rng: np.random.Generator) -> np.ndarray:
        n_vars = len(panel.variables)
        return _place_runs(panel, rng, lambda n: p * n * n_vars / seq_len, seq_len, width=1)

    return _build(mask, n_cases, n_steps, variables, freq_seconds, irregular, seed, return_complete)


def block_df(
    n_cases: int = 100,
    n_steps: int | tuple[int, int] = (24, 72),
    p: float = 0.2,
    block_len: int = 6,
    block_width: int | None = None,
    variables: list[str] | None = None,
    freq_seconds: float = 300.0,
    irregular: bool = False,
    seed: int | None = 0,
    return_complete: bool = False,
) -> pl.DataFrame | tuple[pl.DataFrame, pl.DataFrame]:
    """
    Block missingness: ``block_width`` variables go missing together for ``block_len``
    consecutive observations (e.g. a monitor that is disconnected).

    This is the co-missingness pattern: variables drop out at the same time. Blocks are
    placed so that roughly a fraction ``p`` of all values is missing (slightly less, since
    blocks can overlap).

    Parameters:
        p (float): Approximate missing rate.
        block_len (int): Length of each block, in observations.
        block_width (int | None): Number of variables per block, chosen at random for each
            block. Defaults to all variables (whole-row dropouts). Whole-row dropouts are
            all-null rows, which ``Imperfekt`` excludes from the intervariable analysis by
            default; pass ``intervariable_rows="all"`` to keep them.
        Other parameters: see ``mcar_df``.

    Returns:
        pl.DataFrame | tuple[pl.DataFrame, pl.DataFrame]: See ``mcar_df``.
    """
    _check_rate("p", p)
    if block_len < 1:
        raise ValueError(f"block_len must be >= 1, got {block_len}")

    def mask(panel: _Panel, rng: np.random.Generator) -> np.ndarray:
        n_vars = len(panel.variables)
        width = n_vars if block_width is None else block_width
        if not 1 <= width <= n_vars:
            raise ValueError(f"block_width must be between 1 and {n_vars}, got {block_width}")
        return _place_runs(
            panel, rng, lambda n: p * n * n_vars / (block_len * width), block_len, width
        )

    return _build(mask, n_cases, n_steps, variables, freq_seconds, irregular, seed, return_complete)


def time_trend_df(
    n_cases: int = 100,
    n_steps: int | tuple[int, int] = (24, 72),
    p_start: float = 0.05,
    p_end: float = 0.5,
    variables: list[str] | None = None,
    freq_seconds: float = 300.0,
    irregular: bool = False,
    seed: int | None = 0,
    return_complete: bool = False,
) -> pl.DataFrame | tuple[pl.DataFrame, pl.DataFrame]:
    """
    Time-dependent missingness: the missing probability changes linearly over each case's
    stay, from ``p_start`` at the first observation to ``p_end`` at the last (e.g. fewer
    measurements once a patient has stabilized).

    With the defaults missingness is back-loaded; swap the two values for front-loaded.

    Parameters:
        p_start (float): Missing probability at the start of each case.
        p_end (float): Missing probability at the end of each case.
        Other parameters: see ``mcar_df``.

    Returns:
        pl.DataFrame | tuple[pl.DataFrame, pl.DataFrame]: See ``mcar_df``.
    """
    for name, value in (("p_start", p_start), ("p_end", p_end)):
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be in [0, 1], got {value}")

    def mask(panel: _Panel, rng: np.random.Generator) -> np.ndarray:
        prob = p_start + (p_end - p_start) * panel.t_norm
        return np.asarray(rng.random(panel.values.shape) < prob[:, None])

    return _build(mask, n_cases, n_steps, variables, freq_seconds, irregular, seed, return_complete)
