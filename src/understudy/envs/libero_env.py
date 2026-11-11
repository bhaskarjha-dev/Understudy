"""LIBERO MuJoCo 3.8.1 simulation environment wrapper via LeRobot 0.7.0."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from understudy.eval.failure_coder import EpisodeTrace, parse_libero_stage


def ensure_libero_config() -> Path:
    """Create non-interactive LIBERO config.yaml before importing libero if missing."""
    cfg_dir = Path(os.environ.get("LIBERO_CONFIG_PATH", "~/.libero")).expanduser()
    cfg_file = cfg_dir / "config.yaml"
    if cfg_file.exists():
        return cfg_file
    spec = importlib.util.find_spec("libero")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("Could not locate installed libero package.")
    pkg_root = Path(next(iter(spec.submodule_search_locations))) / "libero"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "benchmark_root": str(pkg_root),
        "bddl_files": str(pkg_root / "bddl_files"),
        "init_states": str(pkg_root / "init_files"),
        "datasets": str(pkg_root.parent / "datasets"),
        "assets": str(pkg_root / "assets"),
    }
    cfg_file.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return cfg_file


def get_libero_suite_tasks(suite_name: str = "libero_spatial") -> list[tuple[int, str]]:
    """Return ordered (task_id, language_instruction) pairs for a LIBERO suite."""
    ensure_libero_config()
    from libero.libero import benchmark  # type: ignore[import-not-found]

    bench = benchmark.get_benchmark_dict()
    if suite_name not in bench:
        raise ValueError(f"Unknown LIBERO suite {suite_name!r}. Available: {sorted(bench)}")
    suite = bench[suite_name]()
    return [(idx, str(suite.get_task(idx).language)) for idx in range(len(suite.tasks))]


class LiberoSimulationEnv:
    """Single-episode deterministic wrapper around LeRobot 0.7.0 LiberoEnvConfig."""

    def __init__(
        self,
        suite: str = "libero_spatial",
        task_id: int = 0,
        episode_length: int = 280,
        image_size: int = 256,
        control_mode: str = "relative",
        fps: int = 20,
    ) -> None:
        ensure_libero_config()
        from lerobot.envs.configs import LiberoEnvConfig
        from lerobot.envs.factory import make_env

        self.suite = suite
        self.task_id = task_id
        self.episode_length = episode_length
        self.simulation_only = True
        self._cfg = LiberoEnvConfig(
            task=suite,
            task_ids=[task_id],
            fps=fps,
            episode_length=episode_length,
            observation_height=image_size,
            observation_width=image_size,
            control_mode=control_mode,
            init_states=True,
            hard_reset=True,
        )
        self._env_dict: dict[str, dict[int, Any]] | None = None
        self._vec_env: Any = None
        self._make_env = make_env
        self._task_instruction = dict(get_libero_suite_tasks(suite))[task_id]

        # Per-episode telemetry accumulators
        self._seed = 0
        self._steps = 0
        self._prev_eef: np.ndarray | None = None
        self._stall_run = 0
        self._max_stall = 0
        self._sat_steps = 0
        self._min_gripper = 1.0
        self._max_eef_z = 0.0
        self._min_eef_z = 10.0

    @property
    def task_instruction(self) -> str:
        return self._task_instruction

    def reset(self, seed: int) -> dict[str, Any]:
        """Recreate vector env for clean initial-state determinism on exact seed."""
        self.close()
        self._env_dict = self._make_env(self._cfg, n_envs=1)
        suite_key = next(iter(self._env_dict))
        tid_key = next(iter(self._env_dict[suite_key]))
        self._vec_env = self._env_dict[suite_key][tid_key]
        obs_batch, _info = self._vec_env.reset(seed=seed)

        self._seed = seed
        self._steps = 0
        self._stall_run = 0
        self._max_stall = 0
        self._sat_steps = 0
        state = np.asarray(obs_batch["observation.state"][0], dtype=np.float32)
        self._prev_eef = state[:3].copy()
        self._min_gripper = float(np.mean(state[6:8]))
        self._max_eef_z = float(state[2])
        self._min_eef_z = float(state[2])
        return self._unbatch(obs_batch)

    def _unbatch(self, obs_batch: dict[str, Any]) -> dict[str, Any]:
        return {
            "observation.state": np.asarray(obs_batch["observation.state"][0], dtype=np.float32),
            "observation.images.image": np.asarray(
                obs_batch["observation.images.image"][0], dtype=np.uint8
            ),
            "observation.images.image2": np.asarray(
                obs_batch["observation.images.image2"][0], dtype=np.uint8
            ),
        }

    def step(self, action: np.ndarray) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        if self._vec_env is None:
            raise RuntimeError("Call reset(seed) before step(action).")
        act = np.clip(np.asarray(action, dtype=np.float32).reshape(7), -1.0, 1.0)
        if int(np.sum(np.abs(act) >= 0.98)) >= 2:
            self._sat_steps += 1

        obs_batch, reward_arr, terminated_arr, truncated_arr, info_raw = self._vec_env.step(
            act[None, :]
        )
        self._steps += 1
        unbatched = self._unbatch(obs_batch)
        state = unbatched["observation.state"]
        eef = state[:3]
        if self._prev_eef is not None and float(np.linalg.norm(eef - self._prev_eef)) < 1e-3:
            self._stall_run += 1
            self._max_stall = max(self._max_stall, self._stall_run)
        else:
            self._stall_run = 0
        self._prev_eef = eef.copy()
        self._min_gripper = min(self._min_gripper, float(np.mean(state[6:8])))
        self._max_eef_z = max(self._max_eef_z, float(eef[2]))
        self._min_eef_z = min(self._min_eef_z, float(eef[2]))

        reward = float(np.asarray(reward_arr).reshape(-1)[0])
        terminated = bool(np.asarray(terminated_arr).reshape(-1)[0])
        truncated = bool(np.asarray(truncated_arr).reshape(-1)[0])
        is_success = bool(
            info_raw.get("is_success", [False])[0]
            if isinstance(info_raw, dict) and "is_success" in info_raw
            else reward > 0.5
        )
        done = terminated or truncated or is_success or (self._steps >= self.episode_length)

        lift_proxy = max(0.0, self._max_eef_z - self._min_eef_z)
        gripper_closed = self._min_gripper < 0.025
        stage = parse_libero_stage(
            min_eef_target_dist=0.05 if gripper_closed else 0.10,
            gripper_closed_near_target=gripper_closed,
            max_object_lift_m=lift_proxy,
            at_goal_region=is_success,
            success=is_success,
        )
        trace = EpisodeTrace(
            episode_id=f"libero-{self.suite}-t{self.task_id}-s{self._seed}",
            policy="libero",
            seed=self._seed,
            task_id=self.task_id,
            success=is_success,
            steps=self._steps,
            max_steps=self.episode_length,
            min_eef_target_dist=0.05 if gripper_closed else 0.12,
            max_object_lift_m=lift_proxy,
            gripper_closed_near_target=gripper_closed,
            object_dropped_after_lift=bool(
                lift_proxy >= 0.05 and float(np.mean(state[6:8])) > 0.035 and not is_success
            ),
            saturated_action_steps=self._sat_steps,
            max_consecutive_stall_steps=self._max_stall,
            final_stage=stage,
        )
        return unbatched, reward, done, {"success": is_success, "stage": stage, "trace": trace}

    def close(self) -> None:
        if self._vec_env is not None:
            try:
                self._vec_env.close()
            finally:
                self._vec_env = None
                self._env_dict = None
