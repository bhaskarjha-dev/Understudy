"""Spike S4: Analytical 5-pt MDE sample-size derivation and Monte Carlo SPRT calibration."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from understudy.eval.stats import (
    achievable_mde_at_n,
    run_bernoulli_sprt,
    sample_size_two_proportion,
)


def main() -> int:
    baselines = [0.20, 0.35, 0.50, 0.65, 0.80, 0.90]
    power_table = {
        f"{p:.2f}": {
            "unpaired_n": sample_size_two_proportion(p, delta=0.05, alpha=0.05, power=0.80),
            "paired_rho_0.3_n": sample_size_two_proportion(
                p, delta=0.05, alpha=0.05, power=0.80, paired_correlation=0.3
            ),
        }
        for p in baselines
    }

    # Verify monotonicity: required N peaks near p_base=0.475-0.50 and shrinks near extremes
    assert power_table["0.50"]["unpaired_n"] > power_table["0.90"]["unpaired_n"]

    mde_200 = achievable_mde_at_n(200, p_base=0.50, alpha=0.05, power=0.80)
    mde_500 = achievable_mde_at_n(500, p_base=0.50, alpha=0.05, power=0.80)
    assert mde_500 < mde_200

    # Empirical SPRT Type I / Type II error calibration on synthetic Bernoulli streams
    rng = np.random.default_rng(42)
    n_trials = 1000
    horizon = 500
    alpha, beta = 0.05, 0.20
    p0, p1 = 0.50, 0.65

    false_positives = 0
    for _ in range(n_trials):
        stream = rng.binomial(1, p0, size=horizon).tolist()
        res = run_bernoulli_sprt(stream, p0=p0, p1=p1, alpha=alpha, beta=beta)
        if res.decision == "accept_h1":
            false_positives += 1

    false_negatives = 0
    for _ in range(n_trials):
        stream = rng.binomial(1, p1, size=horizon).tolist()
        res = run_bernoulli_sprt(stream, p0=p0, p1=p1, alpha=alpha, beta=beta)
        if res.decision == "accept_h0":
            false_negatives += 1

    emp_alpha = false_positives / n_trials
    emp_beta = false_negatives / n_trials
    assert emp_alpha <= alpha + 0.02, f"Empirical Type I error too high: {emp_alpha}"
    assert emp_beta <= beta + 0.02, f"Empirical Type II error too high: {emp_beta}"

    summary = {
        "power_table_5pt_mde": power_table,
        "worst_case_unpaired_n_at_0.475": sample_size_two_proportion(0.475, delta=0.05),
        "achievable_mde_n200_p50": round(mde_200, 4),
        "achievable_mde_n500_p50": round(mde_500, 4),
        "sprt_calibration": {
            "p0": p0,
            "p1": p1,
            "target_alpha": alpha,
            "target_beta": beta,
            "empirical_alpha": emp_alpha,
            "empirical_beta": emp_beta,
            "trials": n_trials,
            "horizon": horizon,
        },
    }
    out_dir = Path("artifacts/spikes")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "s4_power_cal.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
