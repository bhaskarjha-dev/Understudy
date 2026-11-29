"""Standalone Kaggle 2x T4 / Colab T4 training script generator for multi-seed matrix."""

from __future__ import annotations

from pathlib import Path

KAGGLE_TEMPLATE = '''#!/usr/bin/env python3
"""Standalone Kaggle 2x T4 / Colab T4 runner for Understudy Stage-4 training matrix.

Uses fp16 + GradScaler on free-tier T4 GPUs against the exact pinned
configs/demo_manifest.json subsets from lerobot/libero.
"""

from pathlib import Path

from understudy.train.trainer import train_single_run


def run_matrix(
    policies: tuple[str, ...] = ("act", "diffusion", "smolvla"),
    budgets: tuple[int, ...] = (10, 25, 50),
    seeds: tuple[int, ...] = (0, 1, 2),
) -> None:
    cfg_path = Path("configs/experiment.yaml")
    for policy in policies:
        for budget in budgets:
            for seed in seeds:
                summary = train_single_run(
                    config_path=cfg_path,
                    policy_name=policy,
                    demo_budget=budget,
                    seed=seed,
                )
                print(
                    f"[TRAIN DONE] {summary['run_id']} loss={summary['training']['loss_final']} "
                    f"vram={summary['compute']['peak_vram_gb']}GB gpu_h={summary['compute']['gpu_hours']}"
                )


if __name__ == "__main__":
    run_matrix()
'''


def export_kaggle_runner(output_path: Path = Path("scripts/kaggle_train_matrix.py")) -> Path:
    """Write reproducible free-tier notebook/CLI training matrix script."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(KAGGLE_TEMPLATE, encoding="utf-8")
    return output_path
