"""Failure taxonomy pre-tagging, watched-rollout coding ledger, and Cohen's kappa."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

FAILURE_CODES: tuple[str, ...] = (
    "approach_miss",
    "grasp_slip",
    "premature_release",
    "orientation_error",
    "stall",
    "joint_limit_saturation",
    "timeout_partial",
)

SUBSTAGE_ORDER: tuple[str, ...] = (
    "init",
    "approach",
    "grasp",
    "lift",
    "transport",
    "place",
    "complete",
)


@dataclass(frozen=True)
class EpisodeTrace:
    """Compact kinematic/contact telemetry captured per simulation rollout."""

    episode_id: str
    policy: str
    seed: int
    task_id: int
    success: bool
    steps: int
    max_steps: int
    min_eef_target_dist: float
    max_object_lift_m: float
    gripper_closed_near_target: bool
    object_dropped_after_lift: bool
    saturated_action_steps: int
    max_consecutive_stall_steps: int
    final_stage: str
    orientation_error_rad: float = 0.0
    video_path: str | None = None


@dataclass(frozen=True)
class CodedFailure:
    """Watched-rollout failure classification entry stored in eval/codes.jsonl."""

    episode_id: str
    policy: str
    seed: int
    task_id: int
    primary_code: str
    heuristic_code: str
    coder_a: str
    coder_b: str | None = None
    video_path: str | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def parse_libero_stage(
    min_eef_target_dist: float,
    gripper_closed_near_target: bool,
    max_object_lift_m: float,
    at_goal_region: bool,
    success: bool,
) -> str:
    """Deterministically infer highest reached manipulation stage from telemetry."""
    if success:
        return "complete"
    if at_goal_region and max_object_lift_m >= 0.04:
        return "place"
    if max_object_lift_m >= 0.05 and gripper_closed_near_target:
        return "transport"
    if max_object_lift_m >= 0.02 and gripper_closed_near_target:
        return "lift"
    if gripper_closed_near_target:
        return "grasp"
    if min_eef_target_dist <= 0.12:
        return "approach"
    return "init"


def classify_failure_trace(trace: EpisodeTrace) -> str:
    """Apply codebook telemetry rules to pre-classify a failed rollout."""
    if trace.success:
        raise ValueError(f"Episode {trace.episode_id} succeeded; cannot classify as failure.")

    if trace.saturated_action_steps >= 20:
        return "joint_limit_saturation"
    if trace.max_consecutive_stall_steps >= 40:
        return "stall"
    if trace.object_dropped_after_lift and trace.max_object_lift_m >= 0.05:
        return "premature_release"
    if trace.gripper_closed_near_target and trace.max_object_lift_m < 0.05:
        return "grasp_slip"
    if trace.min_eef_target_dist <= 0.08 and trace.orientation_error_rad > 0.65:
        return "orientation_error"
    if trace.final_stage in {"transport", "place"} and trace.steps >= trace.max_steps:
        return "timeout_partial"
    return "approach_miss"


def cohens_kappa(labels_a: Sequence[str], labels_b: Sequence[str]) -> float:
    """Compute unweighted Cohen's kappa between two categorical coding sequences."""
    if len(labels_a) != len(labels_b):
        raise ValueError("Coder label lists must have identical length.")
    n = len(labels_a)
    if n == 0:
        raise ValueError("Cannot compute Cohen's kappa on empty sequences.")

    categories = sorted(set(labels_a) | set(labels_b))
    idx = {cat: i for i, cat in enumerate(categories)}
    mat = np.zeros((len(categories), len(categories)), dtype=np.float64)
    for la, lb in zip(labels_a, labels_b, strict=True):
        mat[idx[la], idx[lb]] += 1.0

    p_o = float(np.trace(mat) / n)
    row_marginals = mat.sum(axis=1) / n
    col_marginals = mat.sum(axis=0) / n
    p_e = float(np.sum(row_marginals * col_marginals))
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(p_o - 1.0) < 1e-12 else 0.0
    return (p_o - p_e) / (1.0 - p_e)


def write_failure_codes(path: Path, records: Sequence[CodedFailure]) -> None:
    """Write failure codes cleanly as compact JSONL sorted by episode_id."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(
            {
                k: v
                for k, v in rec.to_dict().items()
                if v is not None and not (k == "notes" and v == "")
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        for rec in sorted(records, key=lambda r: r.episode_id)
    ]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def load_failure_codes(path: Path) -> list[CodedFailure]:
    """Load CodedFailure entries from JSONL."""
    if not path.exists():
        return []
    out: list[CodedFailure] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        raw = json.loads(line)
        out.append(CodedFailure(**raw))
    return out
