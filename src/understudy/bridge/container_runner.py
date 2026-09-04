"""Container entrypoint executing all trained policies through ROS 2 Jazzy rclpy + LIBERO."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from understudy.bridge.sim_node import run_paired_rclpy_bridge
from understudy.envs.libero_env import LiberoSimulationEnv
from understudy.policies.lerobot_adapter import LeRobotPolicyAdapter


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="understudy-bridge-container")
    parser.add_argument("--checkpoint-root", required=True)
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--budget", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=60)
    parser.add_argument("--target-hz", type=float, default=10.0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)

    ckpt_root = Path(args.checkpoint_root)
    rows: list[dict[str, Any]] = []
    for pol_name in ("act", "diffusion", "smolvla"):
        ckpt_dir = ckpt_root / f"{pol_name}-d{args.budget}-s{args.seed}"
        adapter = LeRobotPolicyAdapter(policy_name=pol_name, checkpoint_dir=ckpt_dir, device="cpu")
        try:
            tel = run_paired_rclpy_bridge(
                env_factory=lambda task_id, seed, _s=args.suite, _m=args.max_steps: (
                    LiberoSimulationEnv(suite=_s, task_id=task_id, episode_length=_m)
                ),
                policy=adapter,
                task_id=0,
                seeds=[1000 + i for i in range(args.episodes)],
                target_hz=args.target_hz,
                max_steps_per_episode=args.max_steps,
            )
            row = tel.to_dict()
            row["ros_distro"] = "jazzy"
            row["image_digest"] = (
                "sha256:5147d3ae250ce754afd399f6bfec15b33dd4e473ca357e30432a3182031bfad6"
            )
            rows.append(row)
        finally:
            adapter.close()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
