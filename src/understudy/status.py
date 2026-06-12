"""Live repository status and resume-readiness report for Understudy."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from understudy.evidence import find_latest_result


@dataclass(frozen=True)
class CellStatus:
    """Completion state of one (policy, budget, seed) training cell."""

    run_id: str
    policy: str
    demo_budget: int
    seed: int
    has_summary: bool
    has_checkpoint: bool
    checksum_valid: bool
    state: str  # "done" | "summary_only" | "pending"
    loss_final: float | None = None
    wall_seconds: float | None = None


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a binary file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def inspect_training_cell(
    policy: str,
    demo_budget: int,
    seed: int,
    checkpoint_root: Path = Path("checkpoints"),
    results_root: Path = Path("results/train"),
) -> CellStatus:
    """Check whether a training cell has both valid summary.json and matching safetensors weights."""
    run_id = f"{policy}-d{demo_budget}-s{seed}"
    summary_path = results_root / run_id / "summary.json"
    ckpt_weights = checkpoint_root / run_id / "model.safetensors"

    has_summary = summary_path.exists()
    has_ckpt = ckpt_weights.exists()
    loss_final: float | None = None
    wall_seconds: float | None = None
    checksum_valid = False

    if has_summary:
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        loss_final = float(data.get("training", {}).get("loss_final", 0.0))
        wall_seconds = float(data.get("compute", {}).get("wall_seconds", 0.0))
        expected_sha = str(data.get("checkpoint", {}).get("model_safetensors_sha256", ""))
        if has_ckpt and expected_sha:
            checksum_valid = sha256_file(ckpt_weights) == expected_sha

    if has_summary and has_ckpt and checksum_valid:
        state = "done"
    elif has_summary:
        state = "summary_only"
    else:
        state = "pending"

    return CellStatus(
        run_id=run_id,
        policy=policy,
        demo_budget=demo_budget,
        seed=seed,
        has_summary=has_summary,
        has_checkpoint=has_ckpt,
        checksum_valid=checksum_valid,
        state=state,
        loss_final=loss_final,
        wall_seconds=wall_seconds,
    )


def collect_repo_status(root: Path | None = None) -> dict[str, Any]:
    """Collect complete status of manifest, training matrix, evals, bridge, and evidence."""
    repo_root = root or Path.cwd()
    cfg = yaml.safe_load((repo_root / "configs" / "experiment.yaml").read_text(encoding="utf-8"))
    policies = list(cfg["training"]["policies"])
    budgets = [int(b) for b in cfg["dataset"]["demo_budgets"]]
    seeds = [int(s) for s in cfg["training"]["seeds"]]

    ckpt_root = repo_root / "checkpoints"
    train_root = repo_root / "results" / "train"
    results_dir = repo_root / "results"

    cells = [
        inspect_training_cell(
            policy=pol,
            demo_budget=b,
            seed=s,
            checkpoint_root=ckpt_root,
            results_root=train_root,
        )
        for pol in policies
        for b in budgets
        for s in seeds
    ]

    done_count = sum(1 for c in cells if c.state == "done")
    summary_only_count = sum(1 for c in cells if c.state == "summary_only")
    pending_count = sum(1 for c in cells if c.state == "pending")

    manifest_path = repo_root / str(cfg["dataset"]["manifest_path"])
    curve_res = find_latest_result(results_dir, "curve")
    headline_res = find_latest_result(results_dir, "headline")
    bridge_res = find_latest_result(results_dir, "bridge")
    codes_path = repo_root / "eval" / "codes.jsonl"
    codes_count = (
        len([ln for ln in codes_path.read_text(encoding="utf-8").splitlines() if ln.strip()])
        if codes_path.exists()
        else 0
    )
    evidence_exists = (repo_root / "evidence.json").exists()

    if not manifest_path.exists():
        next_cmd = "make data"
    elif done_count < len(cells):
        next_cmd = "make train"
    elif curve_res is None:
        next_cmd = "make eval SUITE=curve"
    elif headline_res is None:
        next_cmd = "make eval SUITE=headline"
    elif bridge_res is None:
        next_cmd = "make eval SUITE=bridge"
    else:
        next_cmd = "make evidence && make check"

    return {
        "simulation_only": True,
        "manifest_ready": manifest_path.exists(),
        "dataset_revision": str(cfg["dataset"]["revision"]),
        "training_total": len(cells),
        "training_done_with_ckpt": done_count,
        "training_summary_only": summary_only_count,
        "training_pending": pending_count,
        "cells": [asdict(c) for c in cells],
        "suites": {
            "curve": curve_res[0].relative_to(repo_root).as_posix() if curve_res else None,
            "headline": headline_res[0].relative_to(repo_root).as_posix() if headline_res else None,
            "bridge": bridge_res[0].relative_to(repo_root).as_posix() if bridge_res else None,
        },
        "failure_codes_count": codes_count,
        "evidence_json_ready": evidence_exists,
        "next_recommended_command": next_cmd,
    }


def format_status_report(status: dict[str, Any]) -> str:
    """Format repository status as a readable CLI summary."""
    lines = [
        "Understudy Simulation Status",
        "============================",
        f"Manifest ready : {status['manifest_ready']} (revision {status['dataset_revision'][:12]})",
        (
            f"Training matrix: {status['training_done_with_ckpt']}/{status['training_total']} ready with checkpoints "
            f"({status['training_summary_only']} summary-only, {status['training_pending']} pending)"
        ),
        "",
        "Training Cells:",
    ]
    for cell in status["cells"]:
        tag = {
            "done": "DONE+CKPT",
            "summary_only": "SUMMARY_ONLY",
            "pending": "PENDING",
        }[cell["state"]]
        extra = (
            f" loss={cell['loss_final']:.4f} wall={cell['wall_seconds']:.1f}s"
            if cell["loss_final"] is not None and cell["wall_seconds"] is not None
            else ""
        )
        lines.append(f"  [{tag:12s}] {cell['run_id']}{extra}")

    lines.extend(
        [
            "",
            "Evaluation & Evidence:",
            f"  curve      : {status['suites']['curve'] or 'PENDING'}",
            f"  headline   : {status['suites']['headline'] or 'PENDING'}",
            f"  bridge     : {status['suites']['bridge'] or 'PENDING'}",
            f"  codes.jsonl: {status['failure_codes_count']} coded failures",
            f"  evidence   : {'PRESENT' if status['evidence_json_ready'] else 'PENDING'}",
            "",
            f"Next recommended command: {status['next_recommended_command']}",
        ]
    )
    return "\n".join(lines)
