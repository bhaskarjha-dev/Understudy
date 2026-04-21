"""Deterministic nested {10, 25, 50} LIBERO demonstration prefix builder and verifier."""

from __future__ import annotations

import hashlib
import itertools
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class EpisodeRecord:
    """Metadata row describing one demonstration episode in a LeRobot dataset."""

    episode_index: int
    task_index: int
    task_name: str
    length: int


def build_nested_prefixes(
    episodes: Sequence[EpisodeRecord],
    budgets: Sequence[int] = (10, 25, 50),
    allowed_task_indices: set[int] | None = None,
) -> dict[int, list[int]]:
    """Select nested episode indices (budget_1 subset of budget_2 subset of ...) stratified by task.

    Round-robin sampling across sorted task_index ensures every task receives balanced
    coverage while strictly guaranteeing prefix inclusion: subsets[b1] is a prefix/subset
    of subsets[b2] whenever b1 <= b2.
    """
    sorted_budgets = sorted(set(budgets))
    if not sorted_budgets or sorted_budgets[0] <= 0:
        raise ValueError(f"Budgets must be positive integers, got {budgets}")

    by_task: dict[int, list[int]] = {}
    for ep in sorted(episodes, key=lambda e: (e.task_index, e.episode_index)):
        if allowed_task_indices is not None and ep.task_index not in allowed_task_indices:
            continue
        by_task.setdefault(ep.task_index, []).append(ep.episode_index)

    if not by_task:
        raise ValueError("No eligible episodes found for the requested task filter.")

    task_ids = sorted(by_task)
    ordered_pool: list[int] = []
    pos = {tid: 0 for tid in task_ids}
    while True:
        added = False
        for tid in task_ids:
            idx = pos[tid]
            if idx < len(by_task[tid]):
                ordered_pool.append(by_task[tid][idx])
                pos[tid] = idx + 1
                added = True
        if not added:
            break

    max_budget = sorted_budgets[-1]
    if len(ordered_pool) < max_budget:
        raise ValueError(
            f"Requested max budget {max_budget} exceeds available episodes ({len(ordered_pool)})."
        )

    return {b: ordered_pool[:b] for b in sorted_budgets}


def verify_nested_prefixes(subsets: Mapping[int, Sequence[int]]) -> None:
    """Assert strict nesting (10 subset of 25 subset of 50) and uniqueness within each subset."""
    budgets = sorted(subsets)
    for b in budgets:
        ep_list = list(subsets[b])
        if len(ep_list) != b:
            raise AssertionError(f"Budget {b} contains {len(ep_list)} episodes instead of {b}.")
        if len(set(ep_list)) != len(ep_list):
            raise AssertionError(f"Budget {b} contains duplicate episode indices.")

    for prev_b, next_b in itertools.pairwise(budgets):
        prev_list = list(subsets[prev_b])
        next_list = list(subsets[next_b])
        if next_list[:prev_b] != prev_list:
            raise AssertionError(f"Budget {prev_b} is not an exact prefix of budget {next_b}.")


def compute_manifest_digest(subsets: Mapping[int, Sequence[int]], revision: str) -> str:
    """Return deterministic SHA-256 checksum over revision and nested episode lists."""
    payload = {
        "revision": revision,
        "subsets": {str(k): list(v) for k, v in sorted(subsets.items())},
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def save_demo_manifest(
    path: Path,
    repo_id: str,
    revision: str,
    suite: str,
    subsets: dict[int, list[int]],
    task_map: dict[int, str],
) -> dict[str, Any]:
    """Verify nesting invariants, write manifest JSON, and return the manifest dictionary."""
    verify_nested_prefixes(subsets)
    digest = compute_manifest_digest(subsets, revision=revision)
    manifest: dict[str, Any] = {
        "schema_version": "1.0.0",
        "simulation_only": True,
        "repo_id": repo_id,
        "revision": revision,
        "suite": suite,
        "sha256": digest,
        "tasks": {str(k): v for k, v in sorted(task_map.items())},
        "subsets": {str(k): v for k, v in sorted(subsets.items())},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def load_demo_manifest(path: Path) -> dict[str, Any]:
    """Load and verify a committed nested demonstration manifest JSON."""
    data = json.loads(path.read_text(encoding="utf-8"))
    subsets = {int(k): list(v) for k, v in data["subsets"].items()}
    verify_nested_prefixes(subsets)
    expected = compute_manifest_digest(subsets, revision=str(data["revision"]))
    if data.get("sha256") != expected:
        raise ValueError(f"Manifest SHA-256 mismatch in {path}: {data.get('sha256')} != {expected}")
    return data
