"""Tests for live status inspection and SHA-verified training resume tracking."""

from __future__ import annotations

import json
from pathlib import Path

from understudy.status import (
    collect_repo_status,
    format_status_report,
    inspect_training_cell,
    sha256_file,
)


def test_inspect_training_cell_states(tmp_path: Path) -> None:
    ckpt_root = tmp_path / "checkpoints"
    res_root = tmp_path / "results" / "train"

    pending = inspect_training_cell("act", 10, 0, checkpoint_root=ckpt_root, results_root=res_root)
    assert pending.state == "pending"

    # Create summary without checkpoint weights -> summary_only
    run_dir = res_root / "act-d10-s0"
    run_dir.mkdir(parents=True)
    weights_dir = ckpt_root / "act-d10-s0"
    weights_dir.mkdir(parents=True)
    weights_file = weights_dir / "model.safetensors"
    weights_file.write_bytes(b"test-weights-bytes")
    digest = sha256_file(weights_file)

    summary_payload = {
        "training": {"loss_final": 0.42},
        "compute": {"wall_seconds": 12.5},
        "checkpoint": {"model_safetensors_sha256": digest},
    }
    (run_dir / "summary.json").write_text(json.dumps(summary_payload), encoding="utf-8")

    done = inspect_training_cell("act", 10, 0, checkpoint_root=ckpt_root, results_root=res_root)
    assert done.state == "done"
    assert done.checksum_valid is True

    # Remove weights -> summary_only (forces clean retrain on resume if weights absent)
    weights_file.unlink()
    summary_only = inspect_training_cell(
        "act", 10, 0, checkpoint_root=ckpt_root, results_root=res_root
    )
    assert summary_only.state == "summary_only"


def test_collect_repo_status_runs_cleanly() -> None:
    root = Path(__file__).resolve().parents[1]
    status = collect_repo_status(root)
    assert status["simulation_only"] is True
    assert status["training_total"] == 27
    report = format_status_report(status)
    assert "Understudy Simulation Status" in report
    assert "act-d50-s0" in report
