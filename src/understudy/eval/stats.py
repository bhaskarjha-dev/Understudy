"""Statistical tests, intervals, 5-pt MDE sample-size derivations, and Wald SPRT."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class McNemarResult:
    """Result of an exact two-sided McNemar test on paired binary outcomes."""

    n: int
    rate_a: float
    rate_b: float
    delta: float
    discordant_a_only: int
    discordant_b_only: int
    p_value: float
    effect_size_h: float

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)


@dataclass(frozen=True)
class SprtResult:
    """Result of a sequential probability ratio test (Wald SPRT)."""

    method: str
    alpha: float
    beta: float
    p0: float
    p1: float
    upper_bound: float
    lower_bound: float
    n_stop: int
    n_discordant_stop: int
    n_max: int
    llr_final: float
    decision: str
    llr_trajectory: list[float]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def wilson_ci(successes: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Return exact two-sided Wilson score interval clamped to [0, 1]."""
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if successes < 0 or successes > n:
        raise ValueError(f"successes={successes} out of bounds [0, {n}]")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    p_hat = successes / n
    denom = 1.0 + (z * z) / n
    center = (p_hat + (z * z) / (2.0 * n)) / denom
    margin = (z * math.sqrt((p_hat * (1.0 - p_hat)) / n + (z * z) / (4.0 * n * n))) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


def cohens_h(p_a: float, p_b: float) -> float:
    """Return Cohen's h effect size between two proportions."""
    p_a_clamped = min(1.0, max(0.0, p_a))
    p_b_clamped = min(1.0, max(0.0, p_b))
    return 2.0 * math.asin(math.sqrt(p_a_clamped)) - 2.0 * math.asin(math.sqrt(p_b_clamped))


def paired_bootstrap_delta(
    outcomes_a: Sequence[int | bool],
    outcomes_b: Sequence[int | bool],
    resamples: int = 10000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Compute paired mean difference (A - B) and bootstrap percentile CI."""
    if len(outcomes_a) != len(outcomes_b):
        raise ValueError("Paired outcome sequences must have equal length.")
    n = len(outcomes_a)
    if n == 0:
        raise ValueError("Outcome sequences must be non-empty.")

    arr_a = np.asarray(outcomes_a, dtype=np.float64)
    arr_b = np.asarray(outcomes_b, dtype=np.float64)
    diffs = arr_a - arr_b
    observed = float(np.mean(diffs))

    if resamples <= 0:
        return (observed, observed, observed)

    rng = np.random.default_rng(seed)
    # Chunked resampling avoids excessive memory allocation when n * resamples is large
    chunk_size = min(resamples, 2000)
    boot_means: list[np.ndarray] = []
    remaining = resamples
    while remaining > 0:
        k = min(chunk_size, remaining)
        idx = rng.integers(0, n, size=(k, n))
        boot_means.append(diffs[idx].mean(axis=1))
        remaining -= k
    samples = np.concatenate(boot_means)
    low = float(np.quantile(samples, alpha / 2.0))
    high = float(np.quantile(samples, 1.0 - alpha / 2.0))
    return (observed, low, high)


def mcnemar_exact(
    outcomes_a: Sequence[int | bool],
    outcomes_b: Sequence[int | bool],
) -> McNemarResult:
    """Run exact two-sided McNemar test over paired binary trial outcomes."""
    if len(outcomes_a) != len(outcomes_b):
        raise ValueError("Paired outcome sequences must have equal length.")
    n = len(outcomes_a)
    if n == 0:
        raise ValueError("Outcome sequences must be non-empty.")

    a_arr = np.asarray(outcomes_a, dtype=np.int64)
    b_arr = np.asarray(outcomes_b, dtype=np.int64)
    a_only = int(np.sum((a_arr == 1) & (b_arr == 0)))
    b_only = int(np.sum((a_arr == 0) & (b_arr == 1)))
    discordant = a_only + b_only

    p_val = (
        1.0
        if discordant == 0
        else float(stats.binomtest(min(a_only, b_only), discordant, 0.5).pvalue)
    )
    rate_a = float(np.mean(a_arr))
    rate_b = float(np.mean(b_arr))
    return McNemarResult(
        n=n,
        rate_a=rate_a,
        rate_b=rate_b,
        delta=rate_a - rate_b,
        discordant_a_only=a_only,
        discordant_b_only=b_only,
        p_value=p_val,
        effect_size_h=cohens_h(rate_a, rate_b),
    )


def sample_size_two_proportion(
    p_base: float,
    delta: float = 0.05,
    alpha: float = 0.05,
    power: float = 0.80,
    paired_correlation: float = 0.0,
) -> int:
    """Compute required episodes per policy arm to detect a delta change in success rate.

    Uses the standard two-sided two-proportion normal power equation, with an optional
    design-effect multiplier (1 - paired_correlation) for positively correlated paired rollouts.
    """
    if not (0.0 <= p_base <= 1.0):
        raise ValueError(f"p_base={p_base} must be in [0, 1]")
    if delta <= 0.0:
        raise ValueError(f"delta={delta} must be positive")
    if not (0.0 < alpha < 1.0 and 0.0 < power < 1.0):
        raise ValueError("alpha and power must be strictly in (0, 1)")
    if not (0.0 <= paired_correlation < 1.0):
        raise ValueError("paired_correlation must be in [0, 1)")

    p1 = p_base
    p2 = p_base + delta if p_base + delta <= 1.0 else max(0.0, p_base - delta)
    p_bar = 0.5 * (p1 + p2)

    z_alpha = float(stats.norm.ppf(1.0 - alpha / 2.0))
    z_beta = float(stats.norm.ppf(power))
    numerator = (
        z_alpha * math.sqrt(2.0 * p_bar * (1.0 - p_bar))
        + z_beta * math.sqrt(p1 * (1.0 - p1) + p2 * (1.0 - p2))
    ) ** 2
    n_unpaired = numerator / (delta * delta)
    n_effective = n_unpaired * (1.0 - paired_correlation)
    return max(1, math.ceil(n_effective))


def achievable_mde_at_n(
    n_per_arm: int,
    p_base: float = 0.50,
    alpha: float = 0.05,
    power: float = 0.80,
    paired_correlation: float = 0.0,
) -> float:
    """Return minimum detectable percentage-point difference at fixed n_per_arm via bisection."""
    if n_per_arm <= 0:
        raise ValueError(f"n_per_arm must be positive, got {n_per_arm}")
    low = 1e-4
    high = min(0.99, 1.0 - p_base) if p_base < 0.5 else min(0.99, p_base)
    for _ in range(60):
        mid = 0.5 * (low + high)
        req_n = sample_size_two_proportion(
            p_base=p_base,
            delta=mid,
            alpha=alpha,
            power=power,
            paired_correlation=paired_correlation,
        )
        if req_n <= n_per_arm:
            high = mid
        else:
            low = mid
    return high


def run_bernoulli_sprt(
    outcomes: Sequence[int | bool],
    p0: float = 0.50,
    p1: float = 0.65,
    alpha: float = 0.05,
    beta: float = 0.20,
) -> SprtResult:
    """Run Wald SPRT on a stream of Bernoulli trials (1 vs 0) testing H0: p=p0 vs H1: p=p1."""
    if not (0.0 < p0 < p1 < 1.0):
        raise ValueError(f"Require 0 < p0 < p1 < 1, got p0={p0}, p1={p1}")
    if not (0.0 < alpha < 0.5 and 0.0 < beta < 0.5):
        raise ValueError("alpha and beta must be in (0, 0.5)")

    upper = math.log((1.0 - beta) / alpha)
    lower = math.log(beta / (1.0 - alpha))
    step_win = math.log(p1 / p0)
    step_loss = math.log((1.0 - p1) / (1.0 - p0))

    llr = 0.0
    trajectory: list[float] = []
    decision = "continue_horizon_reached"
    n_stop = len(outcomes)

    for idx, val in enumerate(outcomes, start=1):
        llr += step_win if bool(val) else step_loss
        trajectory.append(llr)
        if llr >= upper:
            decision = "accept_h1"
            n_stop = idx
            break
        if llr <= lower:
            decision = "accept_h0"
            n_stop = idx
            break

    return SprtResult(
        method="wald_sprt",
        alpha=alpha,
        beta=beta,
        p0=p0,
        p1=p1,
        upper_bound=upper,
        lower_bound=lower,
        n_stop=n_stop,
        n_discordant_stop=n_stop,
        n_max=len(outcomes),
        llr_final=llr,
        decision=decision,
        llr_trajectory=trajectory,
    )


def run_paired_sprt(
    outcomes_a: Sequence[int | bool],
    outcomes_b: Sequence[int | bool],
    p0: float = 0.50,
    p1: float = 0.65,
    alpha: float = 0.05,
    beta: float = 0.20,
) -> SprtResult:
    """Run paired conditional Wald SPRT on discordant episodes between policy A and B."""
    if len(outcomes_a) != len(outcomes_b):
        raise ValueError("Paired outcome sequences must have equal length.")
    if not (0.0 < p0 < p1 < 1.0):
        raise ValueError(f"Require 0 < p0 < p1 < 1, got p0={p0}, p1={p1}")

    upper = math.log((1.0 - beta) / alpha)
    lower = math.log(beta / (1.0 - alpha))
    step_win = math.log(p1 / p0)
    step_loss = math.log((1.0 - p1) / (1.0 - p0))

    llr = 0.0
    trajectory: list[float] = []
    decision = "continue_horizon_reached"
    n_stop = len(outcomes_a)
    n_discordant = 0

    for idx, (a_val, b_val) in enumerate(zip(outcomes_a, outcomes_b, strict=True), start=1):
        a_win = bool(a_val)
        b_win = bool(b_val)
        if a_win != b_win:
            n_discordant += 1
            llr += step_win if a_win else step_loss
        trajectory.append(llr)
        if llr >= upper:
            decision = "accept_h1"
            n_stop = idx
            break
        if llr <= lower:
            decision = "accept_h0"
            n_stop = idx
            break

    return SprtResult(
        method="wald_sprt",
        alpha=alpha,
        beta=beta,
        p0=p0,
        p1=p1,
        upper_bound=upper,
        lower_bound=lower,
        n_stop=n_stop,
        n_discordant_stop=n_discordant,
        n_max=len(outcomes_a),
        llr_final=llr,
        decision=decision,
        llr_trajectory=trajectory,
    )
