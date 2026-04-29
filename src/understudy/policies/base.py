"""Uniform PolicyAdapter protocol and deterministic offline stub adapter."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
from safetensors.torch import load_file, save_file


@dataclass(frozen=True)
class PolicyObservation:
    """Single simulation or ROS 2 observation frame delivered to a policy."""

    state: np.ndarray  # float32 shape (8,)
    image_main: np.ndarray  # uint8 shape (H, W, 3)
    image_wrist: np.ndarray  # uint8 shape (H, W, 3)
    task_instruction: str


class PolicyAdapter(Protocol):
    """Policy-blind control interface shared by ACT, Diffusion Policy, SmolVLA, and stubs."""

    @property
    def policy_name(self) -> str:
        """Canonical short identifier ('act', 'diffusion', 'smolvla', 'stub')."""

    def reset(self, seed: int) -> None:
        """Reset internal action chunk queues and RNG state deterministically."""

    def act(self, obs: PolicyObservation) -> np.ndarray:
        """Return a 7-dim float32 continuous action clamped to [-1, 1]."""

    def close(self) -> None:
        """Release model/GPU resources cleanly."""


class ActionChunkQueue:
    """Manages fixed-horizon action chunking for open/receding-horizon execution."""

    def __init__(self, n_action_steps: int = 10) -> None:
        if n_action_steps <= 0:
            raise ValueError(f"n_action_steps must be positive, got {n_action_steps}")
        self.n_action_steps = n_action_steps
        self._queue: deque[np.ndarray] = deque()

    def clear(self) -> None:
        self._queue.clear()

    def is_empty(self) -> bool:
        return len(self._queue) == 0

    def push_chunk(self, chunk: np.ndarray) -> None:
        """Queue up to n_action_steps actions from a (T, 7) chunk."""
        arr = np.asarray(chunk, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        for row in arr[: self.n_action_steps]:
            self._queue.append(np.clip(row, -1.0, 1.0).astype(np.float32))

    def pop(self) -> np.ndarray:
        return self._queue.popleft()


class StubLinearPolicy:
    """Tiny safetensors-backed linear policy used for fast offline verification and demo."""

    def __init__(
        self,
        name: str,
        weights_path: Path | None = None,
        bias: float = 0.0,
        n_action_steps: int = 5,
    ) -> None:
        self._name = name
        self._queue = ActionChunkQueue(n_action_steps=n_action_steps)
        self._rng = np.random.default_rng(0)
        if weights_path is not None:
            tensors = load_file(str(weights_path))
            self._weight = tensors["weight"].detach().cpu().numpy().astype(np.float32)
            self._bias = tensors["bias"].detach().cpu().numpy().astype(np.float32)
        else:
            self._weight = np.full((7, 8), 0.05, dtype=np.float32)
            self._bias = np.full((7,), bias, dtype=np.float32)

    @property
    def policy_name(self) -> str:
        return self._name

    def reset(self, seed: int) -> None:
        self._queue.clear()
        self._rng = np.random.default_rng(seed)

    def act(self, obs: PolicyObservation) -> np.ndarray:
        if self._queue.is_empty():
            state = np.asarray(obs.state, dtype=np.float32).reshape(8)
            img_signal = float(np.mean(obs.image_main)) / 255.0 - 0.5
            base = (self._weight @ state) + self._bias + 0.02 * img_signal
            chunk = np.tile(np.tanh(base), (self._queue.n_action_steps, 1))
            self._queue.push_chunk(chunk)
        return self._queue.pop()

    def close(self) -> None:
        self._queue.clear()


def export_stub_safetensors(output_path: Path, seed: int = 0, scale: float = 0.08) -> Path:
    """Create a tiny deterministic safetensors checkpoint for offline demo and bridge tests."""
    rng = np.random.default_rng(seed)
    weight = torch.from_numpy(rng.normal(0.0, scale, size=(7, 8)).astype(np.float32))
    bias = torch.from_numpy(rng.normal(0.0, scale, size=(7,)).astype(np.float32))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_file({"weight": weight, "bias": bias}, str(output_path))
    return output_path


def dict_to_policy_observation(obs: dict[str, Any], task_instruction: str) -> PolicyObservation:
    """Convert raw environment observation dict into a typed PolicyObservation."""
    return PolicyObservation(
        state=np.asarray(obs["observation.state"], dtype=np.float32).reshape(8),
        image_main=np.asarray(obs["observation.images.image"], dtype=np.uint8),
        image_wrist=np.asarray(obs["observation.images.image2"], dtype=np.uint8),
        task_instruction=task_instruction,
    )
