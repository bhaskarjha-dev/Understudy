"""Deterministic offline synthetic LIBERO-schema fixture environment for CI and make demo."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from understudy.envs.demo_subsets import EpisodeRecord
from understudy.eval.failure_coder import EpisodeTrace, parse_libero_stage

SYNTHETIC_TASKS: tuple[str, ...] = (
    "pick up the black bowl between the plate and the ramekin and place it on the plate",
    "pick up the black bowl next to the ramekin and place it on the plate",
    "pick up the black bowl from table center and place it on the plate",
    "pick up the black bowl on the cookie box and place it on the plate",
    "pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate",
    "pick up the black bowl on the ramekin and place it on the plate",
    "pick up the black bowl next to the cookie box and place it on the plate",
    "pick up the black bowl on the stove and place it on the plate",
    "pick up the black bowl next to the plate and place it on the plate",
    "pick up the black bowl on the wooden cabinet and place it on the plate",
)


def make_synthetic_episode_catalog(episodes_per_task: int = 5) -> list[EpisodeRecord]:
    """Generate deterministic episode metadata matching 10 LIBERO spatial tasks."""
    records: list[EpisodeRecord] = []
    idx = 0
    for task_idx, task_name in enumerate(SYNTHETIC_TASKS):
        for _ in range(episodes_per_task):
            records.append(
                EpisodeRecord(
                    episode_index=idx,
                    task_index=task_idx,
                    task_name=task_name,
                    length=120,
                )
            )
            idx += 1
    return records


@dataclass
class SyntheticEpisodeResult:
    """Result and kinematic trace from one synthetic rollout."""

    success: bool
    trace: EpisodeTrace


class SyntheticLiberoEnv:
    """Lightweight offline LIBERO-compatible kinematic double (zero MuJoCo/GUI required)."""

    def __init__(self, task_id: int = 0, image_size: int = 64, max_steps: int = 40) -> None:
        if not (0 <= task_id < len(SYNTHETIC_TASKS)):
            raise ValueError(f"task_id must be in 0..{len(SYNTHETIC_TASKS) - 1}, got {task_id}")
        self.task_id = task_id
        self.task_instruction = SYNTHETIC_TASKS[task_id]
        self.image_size = image_size
        self.max_steps = max_steps
        self._step_count = 0
        self._seed = 0
        self._eef: np.ndarray = np.zeros(3, dtype=np.float32)
        self._obj: np.ndarray = np.array([0.25, 0.0, 0.02], dtype=np.float32)
        self._goal: np.ndarray = np.array([0.0, 0.25, 0.02], dtype=np.float32)
        self._gripper = 1.0
        self._grasped = False
        self._min_dist = 1.0
        self._max_lift = 0.0
        self._closed_near = False
        self._dropped = False
        self._sat_steps = 0
        self._stall_steps = 0
        self._max_stall = 0

    def reset(self, seed: int) -> dict[str, Any]:
        rng = np.random.default_rng(seed * 31 + self.task_id)
        self._seed = seed
        self._step_count = 0
        self._eef = np.array([0.0, 0.0, 0.18], dtype=np.float32)
        jitter = rng.uniform(-0.03, 0.03, size=2).astype(np.float32)
        self._obj = np.array([0.22 + jitter[0], -0.05 + jitter[1], 0.02], dtype=np.float32)
        self._goal = np.array([-0.15, 0.20, 0.02], dtype=np.float32)
        self._gripper = 1.0
        self._grasped = False
        self._min_dist = float(np.linalg.norm(self._eef - self._obj))
        self._max_lift = 0.0
        self._closed_near = False
        self._dropped = False
        self._sat_steps = 0
        self._stall_steps = 0
        self._max_stall = 0
        return self._obs()

    def _obs(self) -> dict[str, Any]:
        state = np.array(
            [
                self._eef[0],
                self._eef[1],
                self._eef[2],
                0.0,
                0.0,
                0.0,
                self._gripper,
                self._gripper,
            ],
            dtype=np.float32,
        )
        # Render deterministic synthetic RGB patches encoding EEF and object XY coordinates
        img1 = np.full((self.image_size, self.image_size, 3), 40, dtype=np.uint8)
        img2 = np.full((self.image_size, self.image_size, 3), 60, dtype=np.uint8)
        cx = int(np.clip((self._eef[0] + 0.5) * self.image_size, 2, self.image_size - 3))
        cy = int(np.clip((self._eef[1] + 0.5) * self.image_size, 2, self.image_size - 3))
        img1[cy - 2 : cy + 2, cx - 2 : cx + 2] = [220, 80, 80]
        ox = int(np.clip((self._obj[0] + 0.5) * self.image_size, 2, self.image_size - 3))
        oy = int(np.clip((self._obj[1] + 0.5) * self.image_size, 2, self.image_size - 3))
        img1[oy - 2 : oy + 2, ox - 2 : ox + 2] = [80, 220, 120]
        return {
            "observation.state": state,
            "observation.images.image": img1,
            "observation.images.image2": img2,
        }

    def step(self, action: np.ndarray) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float32).reshape(7), -1.0, 1.0)
        delta_xyz = act[:3] * 0.04
        prev_eef = self._eef.copy()
        self._eef = np.clip(self._eef + delta_xyz, -0.5, 0.5).astype(np.float32)
        self._gripper = float(act[6])
        self._step_count += 1

        if int(np.sum(np.abs(act) >= 0.98)) >= 2:
            self._sat_steps += 1
        if float(np.linalg.norm(self._eef - prev_eef)) < 1e-3:
            self._stall_steps += 1
            self._max_stall = max(self._max_stall, self._stall_steps)
        else:
            self._stall_steps = 0

        dist_obj = float(np.linalg.norm(self._eef - self._obj))
        self._min_dist = min(self._min_dist, dist_obj)
        if dist_obj <= 0.07 and self._gripper < 0.0:
            self._grasped = True
            self._closed_near = True
        if self._grasped:
            if self._gripper >= 0.2:
                self._grasped = False
                if (
                    self._max_lift >= 0.05
                    and float(np.linalg.norm(self._obj[:2] - self._goal[:2])) > 0.08
                ):
                    self._dropped = True
            else:
                self._obj = self._eef.copy()
                self._max_lift = max(self._max_lift, float(self._obj[2] - 0.02))

        at_goal = float(np.linalg.norm(self._obj[:2] - self._goal[:2])) <= 0.08
        success = at_goal and not self._grasped and self._obj[2] <= 0.05
        done = success or (self._step_count >= self.max_steps)

        stage = parse_libero_stage(
            min_eef_target_dist=self._min_dist,
            gripper_closed_near_target=self._closed_near,
            max_object_lift_m=self._max_lift,
            at_goal_region=at_goal,
            success=success,
        )
        info = {
            "success": success,
            "stage": stage,
            "trace": EpisodeTrace(
                episode_id=f"synth-t{self.task_id}-s{self._seed}",
                policy="synthetic",
                seed=self._seed,
                task_id=self.task_id,
                success=success,
                steps=self._step_count,
                max_steps=self.max_steps,
                min_eef_target_dist=self._min_dist,
                max_object_lift_m=self._max_lift,
                gripper_closed_near_target=self._closed_near,
                object_dropped_after_lift=self._dropped,
                saturated_action_steps=self._sat_steps,
                max_consecutive_stall_steps=self._max_stall,
                final_stage=stage,
            ),
        }
        return self._obs(), float(success), done, info
