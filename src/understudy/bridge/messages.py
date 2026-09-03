"""Pure-Python ROS 2 message converters, safety action clamp, and watchdog."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class RosImagePayload:
    """Serializable mirror of sensor_msgs/msg/Image."""

    height: int
    width: int
    encoding: str
    step: int
    data: bytes
    stamp_ns: int
    frame_id: str


@dataclass(frozen=True)
class RosJointStatePayload:
    """Serializable mirror of sensor_msgs/msg/JointState for 8-dim LIBERO state."""

    names: tuple[str, ...]
    position: tuple[float, ...]
    stamp_ns: int
    frame_id: str


@dataclass(frozen=True)
class RosActionCommand:
    """Serializable mirror of geometry/trajectory action payload (7-dim LIBERO delta)."""

    values: tuple[float, ...]
    stamp_ns: int
    clamped: bool


LIBERO_STATE_NAMES: tuple[str, ...] = (
    "eef_x",
    "eef_y",
    "eef_z",
    "eef_rx",
    "eef_ry",
    "eef_rz",
    "gripper_left",
    "gripper_right",
)


def image_array_to_ros(
    image: np.ndarray,
    stamp_ns: int,
    frame_id: str,
) -> RosImagePayload:
    """Convert an HWC uint8 numpy image into a sensor_msgs/Image-compatible payload."""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB image, got shape {image.shape}")
    arr = np.ascontiguousarray(image, dtype=np.uint8)
    height, width, _ = arr.shape
    return RosImagePayload(
        height=height,
        width=width,
        encoding="rgb8",
        step=width * 3,
        data=arr.tobytes(),
        stamp_ns=stamp_ns,
        frame_id=frame_id,
    )


def ros_to_image_array(payload: RosImagePayload) -> np.ndarray:
    """Reconstruct an HWC uint8 numpy image from a RosImagePayload."""
    if payload.encoding != "rgb8":
        raise ValueError(f"Unsupported encoding {payload.encoding!r}; expected 'rgb8'")
    expected_bytes = payload.height * payload.width * 3
    if len(payload.data) != expected_bytes:
        raise ValueError(
            f"Byte length mismatch: got {len(payload.data)}, expected {expected_bytes}"
        )
    arr = np.frombuffer(payload.data, dtype=np.uint8)
    return arr.reshape((payload.height, payload.width, 3)).copy()


def state_array_to_ros(
    state: np.ndarray, stamp_ns: int, frame_id: str = "panda_base"
) -> RosJointStatePayload:
    """Convert an 8-dim LIBERO proprioception vector to a JointState payload."""
    flat = np.asarray(state, dtype=np.float64).reshape(-1)
    if flat.shape[0] != len(LIBERO_STATE_NAMES):
        raise ValueError(f"Expected {len(LIBERO_STATE_NAMES)}-dim state, got {flat.shape[0]}")
    if not np.all(np.isfinite(flat)):
        raise ValueError("State contains non-finite values.")
    return RosJointStatePayload(
        names=LIBERO_STATE_NAMES,
        position=tuple(float(v) for v in flat),
        stamp_ns=stamp_ns,
        frame_id=frame_id,
    )


def ros_to_state_array(payload: RosJointStatePayload) -> np.ndarray:
    """Reconstruct float32 proprioception state vector from a JointState payload."""
    return np.asarray(payload.position, dtype=np.float32)


def clamp_action(
    action: np.ndarray,
    low: float = -1.0,
    high: float = 1.0,
) -> tuple[np.ndarray, bool]:
    """Clamp 7-dim LIBERO end-effector delta + gripper action strictly to [low, high]."""
    arr = np.asarray(action, dtype=np.float32).reshape(-1)
    if arr.shape[0] != 7:
        raise ValueError(f"Expected 7-dim action, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Action contains NaN or Inf values.")
    clipped = np.clip(arr, low, high)
    was_clamped = not np.array_equal(arr, clipped)
    return clipped.astype(np.float32), was_clamped


class CommandWatchdog:
    """Tracks action freshness and returns safe zero-delta hold commands on timeout."""

    def __init__(self, timeout_ms: float = 250.0, action_dim: int = 7) -> None:
        if timeout_ms <= 0.0:
            raise ValueError(f"timeout_ms must be positive, got {timeout_ms}")
        self.timeout_ns = int(timeout_ms * 1_000_000)
        self.action_dim = action_dim
        self._last_cmd: np.ndarray = np.zeros(action_dim, dtype=np.float32)
        self._last_stamp_ns: int | None = None
        self.timeout_events: int = 0

    def update(self, action: np.ndarray, stamp_ns: int) -> None:
        clamped, _ = clamp_action(action)
        self._last_cmd = clamped
        self._last_stamp_ns = stamp_ns

    def read_command(self, now_ns: int) -> tuple[np.ndarray, bool]:
        """Return (action, timed_out). Timed-out commands zero delta pose and hold gripper."""
        if self._last_stamp_ns is None or (now_ns - self._last_stamp_ns) > self.timeout_ns:
            self.timeout_events += 1
            safe = np.zeros(self.action_dim, dtype=np.float32)
            # Hold last gripper sign if previously commanded, zero all 6 EEF deltas
            if self._last_stamp_ns is not None:
                safe[-1] = float(self._last_cmd[-1])
            return safe, True
        return self._last_cmd.copy(), False


def observation_dict_to_ros(
    obs: dict[str, Any],
    stamp_ns: int,
) -> tuple[RosJointStatePayload, RosImagePayload, RosImagePayload]:
    """Serialize a LIBERO observation dictionary into typed ROS 2 message payloads."""
    state_msg = state_array_to_ros(np.asarray(obs["observation.state"]), stamp_ns=stamp_ns)
    img1_msg = image_array_to_ros(
        np.asarray(obs["observation.images.image"]),
        stamp_ns=stamp_ns,
        frame_id="agentview_camera",
    )
    img2_msg = image_array_to_ros(
        np.asarray(obs["observation.images.image2"]),
        stamp_ns=stamp_ns,
        frame_id="wrist_camera",
    )
    return state_msg, img1_msg, img2_msg
