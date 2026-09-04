"""Spike S3: ROS 2 Jazzy (rclpy) fixed-rate bridge smoke test (runs inside ros:jazzy container)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from understudy.bridge.sim_node import run_paired_rclpy_bridge
from understudy.envs.synthetic import SyntheticLiberoEnv
from understudy.policies.base import StubLinearPolicy, export_stub_safetensors


def main() -> int:
    out_dir = Path("artifacts/spikes")
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for idx, pol_name in enumerate(("act", "diffusion", "smolvla")):
        ckpt = export_stub_safetensors(out_dir / f"s3_{pol_name}.safetensors", seed=idx)
        policy = StubLinearPolicy(name=pol_name, weights_path=ckpt, n_action_steps=5)
        telemetry = run_paired_rclpy_bridge(
            env_factory=lambda task_id, seed: SyntheticLiberoEnv(task_id=task_id, max_steps=50),
            policy=policy,
            task_id=0,
            seeds=[1000, 1001],
            target_hz=10.0,
            max_steps_per_episode=50,
        )
        assert telemetry.lockstep_parity, f"Lockstep parity failed for {pol_name}"
        results.append(telemetry.to_dict())

    (out_dir / "s3_ros2_smoke.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("[S3 PASS]", json.dumps(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
