"""Unit tests for policy adapters, bridge metrics, trace extraction, and Kaggle export."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from understudy.bridge.policy_node import compute_loop_metrics
from understudy.eval.rollout import _extract_episode_trace_from_rollout
from understudy.policies.base import (
    ActionChunkQueue,
    PolicyObservation,
    StubLinearPolicy,
    export_stub_safetensors,
)
from understudy.train.kaggle_runner import export_kaggle_runner


def test_action_chunk_queue_and_stub_safetensors_roundtrip(tmp_path: Path) -> None:
    ckpt = export_stub_safetensors(tmp_path / "stub.safetensors", seed=3)
    pol = StubLinearPolicy(name="act", weights_path=ckpt, n_action_steps=4)
    pol.reset(seed=10)
    obs = PolicyObservation(
        state=np.zeros(8, dtype=np.float32),
        image_main=np.full((32, 32, 3), 120, dtype=np.uint8),
        image_wrist=np.full((32, 32, 3), 80, dtype=np.uint8),
        task_instruction="pick up the black bowl",
    )
    act = pol.act(obs)
    assert act.shape == (7,)
    assert np.all(act >= -1.0) and np.all(act <= 1.0)

    q = ActionChunkQueue(n_action_steps=3)
    q.push_chunk(np.full((5, 7), 2.0, dtype=np.float32))
    out = q.pop()
    assert np.allclose(out, 1.0)


def test_compute_loop_metrics_and_trace_extraction() -> None:
    metrics = compute_loop_metrics(
        [1.0, 2.0, 3.0, 4.0], [100.0, 100.5, 99.5, 100.0], target_hz=10.0
    )
    assert 9.9 <= metrics["achieved_hz"] <= 10.1
    assert metrics["latency_p50_ms"] > 0.0
    assert metrics["jitter_ms"] >= 0.0

    states = np.zeros((15, 8), dtype=np.float32)
    states[:, 2] = np.linspace(0.0, 0.08, 15)
    states[:, 6:8] = 0.01
    actions = np.zeros((15, 7), dtype=np.float32)
    trace = _extract_episode_trace_from_rollout(
        episode_id="ep-0",
        policy_name="act",
        seed=1000,
        task_id=0,
        success=False,
        states=states,
        actions=actions,
        max_steps=280,
    )
    assert trace.final_stage == "transport"
    assert trace.max_object_lift_m >= 0.05


def test_kaggle_runner_export_valid_python(tmp_path: Path) -> None:
    out = export_kaggle_runner(tmp_path / "kaggle_train_matrix.py")
    assert out.exists()
    text = out.read_text(encoding="utf-8")
    assert "train_single_run" in text
    assert "Modal" not in text
