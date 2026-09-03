"""Pure-Python ROS 2 Jazzy (rclpy) policy node with fixed-rate control loop telemetry."""

from __future__ import annotations

import json
import os
import signal
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from understudy.bridge.health import HealthState, start_health_server
from understudy.bridge.messages import RosImagePayload, clamp_action, ros_to_image_array
from understudy.policies.base import PolicyAdapter, PolicyObservation, StubLinearPolicy


@dataclass(frozen=True)
class BridgeTelemetry:
    """Timing, jitter, control rate, and parity summary for a ROS 2 policy run."""

    policy: str
    target_hz: float
    achieved_hz: float
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float
    jitter_ms: float
    jitter_p95_ms: float
    steps: int
    episodes: int
    success_rate: float
    lockstep_parity: bool
    lockstep_max_action_diff: float
    watchdog_timeouts: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy": self.policy,
            "target_hz": self.target_hz,
            "achieved_hz": self.achieved_hz,
            "latency_p50_ms": self.latency_p50_ms,
            "latency_p95_ms": self.latency_p95_ms,
            "latency_p99_ms": self.latency_p99_ms,
            "jitter_ms": self.jitter_ms,
            "jitter_p95_ms": self.jitter_p95_ms,
            "steps": self.steps,
            "episodes": self.episodes,
            "success_rate": self.success_rate,
            "lockstep_parity": self.lockstep_parity,
            "lockstep_max_action_diff": self.lockstep_max_action_diff,
            "watchdog_timeouts": self.watchdog_timeouts,
        }


def compute_loop_metrics(
    latencies_ms: list[float],
    tick_periods_ms: list[float],
    target_hz: float,
) -> dict[str, float]:
    """Compute latency percentiles, period jitter, and achieved control Hz."""
    if not latencies_ms or not tick_periods_ms:
        return {
            "achieved_hz": 0.0,
            "latency_p50_ms": 0.0,
            "latency_p95_ms": 0.0,
            "latency_p99_ms": 0.0,
            "jitter_ms": 0.0,
            "jitter_p95_ms": 0.0,
        }
    lat = np.asarray(latencies_ms, dtype=np.float64)
    per = np.asarray(tick_periods_ms, dtype=np.float64)
    target_period_ms = 1000.0 / target_hz
    period_errors = np.abs(per - target_period_ms)
    mean_period_s = float(np.mean(per)) / 1000.0
    return {
        "achieved_hz": round(1.0 / max(mean_period_s, 1e-9), 3),
        "latency_p50_ms": round(float(np.percentile(lat, 50)), 4),
        "latency_p95_ms": round(float(np.percentile(lat, 95)), 4),
        "latency_p99_ms": round(float(np.percentile(lat, 99)), 4),
        "jitter_ms": round(float(np.std(per)), 4),
        "jitter_p95_ms": round(float(np.percentile(period_errors, 95)), 4),
    }


def run_rclpy_policy_node(
    policy: PolicyAdapter,
    target_hz: float = 10.0,
    health_port: int = 8080,
    max_ticks: int | None = None,
) -> dict[str, Any]:
    """Run the live ROS 2 Jazzy rclpy policy node subscribing to sensor topics and publishing actions."""
    import rclpy  # type: ignore[import-not-found]
    from rclpy.node import Node  # type: ignore[import-not-found]
    from sensor_msgs.msg import Image, JointState  # type: ignore[import-not-found]
    from std_msgs.msg import Float64MultiArray, String  # type: ignore[import-not-found]

    health = HealthState()
    http_server = start_health_server(port=health_port, state=health)
    stop_event = threading.Event()

    def _handle_sigterm(_signum: int, _frame: object) -> None:
        stop_event.set()

    signal.signal(signal.SIGTERM, _handle_sigterm)
    signal.signal(signal.SIGINT, _handle_sigterm)

    rclpy.init()

    class UnderstudyPolicyNode(Node):
        def __init__(self) -> None:
            super().__init__("understudy_policy_node")
            self._lock = threading.Lock()
            self._latest_state: np.ndarray | None = None
            self._latest_img1: np.ndarray | None = None
            self._latest_img2: np.ndarray | None = None
            self._latest_task: str = "pick up the black bowl and place it on the plate"
            self._latest_obs_ns: int = 0
            self._last_tick_ns: int | None = None
            self.latencies_ms: list[float] = []
            self.periods_ms: list[float] = []
            self.tick_count = 0

            self.create_subscription(
                JointState, "/understudy/observation/state", self._on_state, 10
            )
            self.create_subscription(Image, "/understudy/observation/image", self._on_img1, 10)
            self.create_subscription(Image, "/understudy/observation/image2", self._on_img2, 10)
            self.create_subscription(String, "/understudy/task", self._on_task, 10)
            self.action_pub = self.create_publisher(Float64MultiArray, "/understudy/action", 10)
            self.create_timer(1.0 / target_hz, self._on_timer)
            health.set_ready(True, policy=policy.policy_name, target_hz=target_hz)

        def _on_state(self, msg: JointState) -> None:
            with self._lock:
                self._latest_state = np.asarray(msg.position, dtype=np.float32).reshape(8)
                self._latest_obs_ns = int(msg.header.stamp.sec) * 1_000_000_000 + int(
                    msg.header.stamp.nanosec
                )

        def _on_img1(self, msg: Image) -> None:
            payload = RosImagePayload(
                height=int(msg.height),
                width=int(msg.width),
                encoding=str(msg.encoding),
                step=int(msg.step),
                data=bytes(msg.data),
                stamp_ns=0,
                frame_id=str(msg.header.frame_id),
            )
            with self._lock:
                self._latest_img1 = ros_to_image_array(payload)

        def _on_img2(self, msg: Image) -> None:
            payload = RosImagePayload(
                height=int(msg.height),
                width=int(msg.width),
                encoding=str(msg.encoding),
                step=int(msg.step),
                data=bytes(msg.data),
                stamp_ns=0,
                frame_id=str(msg.header.frame_id),
            )
            with self._lock:
                self._latest_img2 = ros_to_image_array(payload)

        def _on_task(self, msg: String) -> None:
            with self._lock:
                self._latest_task = str(msg.data)

        def _on_timer(self) -> None:
            now_ns = time.monotonic_ns()
            if self._last_tick_ns is not None:
                self.periods_ms.append((now_ns - self._last_tick_ns) / 1_000_000.0)
            self._last_tick_ns = now_ns

            with self._lock:
                if (
                    self._latest_state is None
                    or self._latest_img1 is None
                    or self._latest_img2 is None
                ):
                    return
                obs = PolicyObservation(
                    state=self._latest_state.copy(),
                    image_main=self._latest_img1.copy(),
                    image_wrist=self._latest_img2.copy(),
                    task_instruction=self._latest_task,
                )

            t0 = time.perf_counter_ns()
            raw_action = policy.act(obs)
            clamped, _ = clamp_action(raw_action)
            infer_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
            self.latencies_ms.append(infer_ms)

            msg = Float64MultiArray()
            msg.data = [float(x) for x in clamped]
            self.action_pub.publish(msg)
            self.tick_count += 1
            if max_ticks is not None and self.tick_count >= max_ticks:
                stop_event.set()

    node = UnderstudyPolicyNode()
    try:
        while rclpy.ok() and not stop_event.is_set():
            rclpy.spin_once(node, timeout_sec=0.02)
    finally:
        summary: dict[str, Any] = dict(
            compute_loop_metrics(node.latencies_ms, node.periods_ms, target_hz=target_hz)
        )
        summary["policy"] = policy.policy_name
        summary["target_hz"] = target_hz
        summary["ticks"] = node.tick_count
        print(json.dumps({"event": "policy_node_shutdown", **summary}), flush=True)
        node.destroy_node()
        rclpy.shutdown()
        http_server.shutdown()
        policy.close()
    return summary


if __name__ == "__main__":
    weights = os.environ.get("UNDERSTUDY_CHECKPOINT_PATH")
    ckpt_path = Path(weights) if weights else None
    pol = StubLinearPolicy(
        name=os.environ.get("UNDERSTUDY_POLICY_TYPE", "stub"), weights_path=ckpt_path
    )
    pol.reset(seed=int(os.environ.get("UNDERSTUDY_SEED", "0")))
    run_rclpy_policy_node(
        policy=pol,
        target_hz=float(os.environ.get("UNDERSTUDY_TARGET_HZ", "10.0")),
        health_port=int(os.environ.get("PORT", "8080")),
    )
    sys.exit(0)
