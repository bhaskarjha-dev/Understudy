"""Pure-Python ROS 2 Jazzy (rclpy) MuJoCo LIBERO simulator node and lockstep bridge runner."""

from __future__ import annotations

import json
import signal
import threading
import time
from typing import Any

import numpy as np

from understudy.bridge.messages import CommandWatchdog, clamp_action, observation_dict_to_ros
from understudy.bridge.policy_node import BridgeTelemetry, compute_loop_metrics
from understudy.policies.base import PolicyAdapter, PolicyObservation, dict_to_policy_observation


def run_paired_rclpy_bridge(
    env_factory: Any,
    policy: PolicyAdapter,
    task_id: int,
    seeds: list[int],
    target_hz: float = 10.0,
    max_steps_per_episode: int = 280,
    watchdog_timeout_ms: float = 250.0,
    lockstep_atol: float = 1e-5,
) -> BridgeTelemetry:
    """Run all policies through live ROS 2 Jazzy (rclpy) pub/sub and verify lockstep parity."""
    import rclpy  # type: ignore[import-not-found]
    from rclpy.executors import SingleThreadedExecutor  # type: ignore[import-not-found]
    from rclpy.node import Node  # type: ignore[import-not-found]
    from sensor_msgs.msg import Image, JointState  # type: ignore[import-not-found]
    from std_msgs.msg import Float64MultiArray, String  # type: ignore[import-not-found]

    # 1. Capture lockstep reference actions directly via PolicyAdapter on the exact same seeds
    ref_actions_by_seed: dict[int, list[np.ndarray]] = {}
    ref_successes: list[int] = []
    for seed in seeds:
        env = env_factory(task_id=task_id, seed=seed)
        obs = env.reset(seed=seed)
        policy.reset(seed=seed)
        actions: list[np.ndarray] = []
        done = False
        info: dict[str, Any] = {}
        step_i = 0
        while not done and step_i < max_steps_per_episode:
            p_obs = dict_to_policy_observation(obs, task_instruction=env.task_instruction)
            act, _ = clamp_action(policy.act(p_obs))
            actions.append(act)
            obs, _rew, done, info = env.step(act)
            step_i += 1
        ref_actions_by_seed[seed] = actions
        ref_successes.append(int(bool(info.get("success", False))))
        if hasattr(env, "close"):
            env.close()

    # 2. Execute live ROS 2 Jazzy rclpy pub/sub loop at fixed target_hz
    stop_event = threading.Event()
    signal.signal(signal.SIGTERM, lambda _s, _f: stop_event.set())

    rclpy.init()

    class BridgePairNode(Node):
        def __init__(self) -> None:
            super().__init__("understudy_bridge_pair")
            self.state_pub = self.create_publisher(JointState, "/understudy/observation/state", 10)
            self.img1_pub = self.create_publisher(Image, "/understudy/observation/image", 10)
            self.img2_pub = self.create_publisher(Image, "/understudy/observation/image2", 10)
            self.task_pub = self.create_publisher(String, "/understudy/task", 10)
            self.act_pub = self.create_publisher(Float64MultiArray, "/understudy/action", 10)

            self._lock = threading.Lock()
            self._pending_obs: PolicyObservation | None = None
            self._obs_sent_ns: int = 0
            self._latest_cmd: np.ndarray | None = None
            self._cmd_ready = threading.Event()
            self.latencies_ms: list[float] = []
            self.periods_ms: list[float] = []
            self._last_step_ns: int | None = None
            self._obs_state_buf: np.ndarray | None = None
            self._obs_img1_buf: np.ndarray | None = None
            self._obs_img2_buf: np.ndarray | None = None
            self._obs_task_buf: str | None = None

            self.create_subscription(
                JointState, "/understudy/observation/state", self._on_state, 10
            )
            self.create_subscription(Image, "/understudy/observation/image", self._on_img1, 10)
            self.create_subscription(Image, "/understudy/observation/image2", self._on_img2, 10)
            self.create_subscription(String, "/understudy/task", self._on_task, 10)
            self.create_subscription(Float64MultiArray, "/understudy/action", self._on_action, 10)

        def _on_state(self, msg: JointState) -> None:
            with self._lock:
                self._obs_state_buf = np.asarray(msg.position, dtype=np.float32).reshape(8)
                self._maybe_infer()

        def _on_img1(self, msg: Image) -> None:
            with self._lock:
                self._obs_img1_buf = (
                    np.frombuffer(bytes(msg.data), dtype=np.uint8)
                    .reshape((int(msg.height), int(msg.width), 3))
                    .copy()
                )
                self._maybe_infer()

        def _on_img2(self, msg: Image) -> None:
            with self._lock:
                self._obs_img2_buf = (
                    np.frombuffer(bytes(msg.data), dtype=np.uint8)
                    .reshape((int(msg.height), int(msg.width), 3))
                    .copy()
                )
                self._maybe_infer()

        def _on_task(self, msg: String) -> None:
            with self._lock:
                self._obs_task_buf = str(msg.data)
                self._maybe_infer()

        def _maybe_infer(self) -> None:
            if (
                self._obs_state_buf is None
                or self._obs_img1_buf is None
                or self._obs_img2_buf is None
                or self._obs_task_buf is None
                or self._cmd_ready.is_set()
            ):
                return
            obs = PolicyObservation(
                state=self._obs_state_buf,
                image_main=self._obs_img1_buf,
                image_wrist=self._obs_img2_buf,
                task_instruction=self._obs_task_buf,
            )
            self._obs_state_buf = None
            self._obs_img1_buf = None
            self._obs_img2_buf = None
            self._obs_task_buf = None
            raw_act = policy.act(obs)
            clamped, _ = clamp_action(raw_act)
            out = Float64MultiArray()
            out.data = [float(x) for x in clamped]
            self.act_pub.publish(out)

        def _on_action(self, msg: Float64MultiArray) -> None:
            recv_ns = time.perf_counter_ns()
            self.latencies_ms.append((recv_ns - self._obs_sent_ns) / 1_000_000.0)
            self._latest_cmd = np.asarray(msg.data, dtype=np.float32).reshape(7)
            self._cmd_ready.set()

        def publish_observation(self, obs: dict[str, Any], task_instruction: str) -> None:
            now_ns = time.time_ns()
            s_msg, i1_msg, i2_msg = observation_dict_to_ros(obs, stamp_ns=now_ns)

            sec = now_ns // 1_000_000_000
            nsec = now_ns % 1_000_000_000

            task_ros = String()
            task_ros.data = task_instruction
            self.task_pub.publish(task_ros)

            js = JointState()
            js.header.stamp.sec = sec
            js.header.stamp.nanosec = nsec
            js.header.frame_id = s_msg.frame_id
            js.name = list(s_msg.names)
            js.position = list(s_msg.position)

            def _to_ros_img(src: Any) -> Image:
                im = Image()
                im.header.stamp.sec = sec
                im.header.stamp.nanosec = nsec
                im.header.frame_id = src.frame_id
                im.height = src.height
                im.width = src.width
                im.encoding = src.encoding
                im.step = src.step
                im.data = list(src.data)
                return im

            self._cmd_ready.clear()
            self._obs_sent_ns = time.perf_counter_ns()
            self.img1_pub.publish(_to_ros_img(i1_msg))
            self.img2_pub.publish(_to_ros_img(i2_msg))
            self.state_pub.publish(js)

    node = BridgePairNode()
    executor = SingleThreadedExecutor()
    executor.add_node(node)

    watchdog = CommandWatchdog(timeout_ms=watchdog_timeout_ms)
    period_s = 1.0 / target_hz
    ros_successes: list[int] = []
    max_diff = 0.0
    total_steps = 0

    try:
        for seed in seeds:
            if stop_event.is_set():
                break
            env = env_factory(task_id=task_id, seed=seed)
            obs = env.reset(seed=seed)
            policy.reset(seed=seed)
            done = False
            info = {}
            step_i = 0
            ref_list = ref_actions_by_seed[seed]

            while not done and step_i < max_steps_per_episode and not stop_event.is_set():
                tick_start_ns = time.perf_counter_ns()
                node.publish_observation(obs, task_instruction=env.task_instruction)

                deadline = time.perf_counter() + max(10.0, watchdog_timeout_ms / 1000.0)
                while not node._cmd_ready.is_set() and time.perf_counter() < deadline:
                    executor.spin_once(timeout_sec=0.002)

                if node._latest_cmd is not None and node._cmd_ready.is_set():
                    watchdog.update(node._latest_cmd, stamp_ns=time.time_ns())
                    cmd, _timed_out = watchdog.read_command(now_ns=time.time_ns())
                else:
                    cmd, _timed_out = watchdog.read_command(now_ns=time.time_ns())

                if step_i < len(ref_list):
                    diff = float(np.max(np.abs(cmd - ref_list[step_i])))
                    max_diff = max(max_diff, diff)

                obs, _rew, done, info = env.step(cmd)
                step_i += 1
                total_steps += 1

                elapsed_s = (time.perf_counter_ns() - tick_start_ns) / 1_000_000_000.0
                if elapsed_s < period_s:
                    time.sleep(period_s - elapsed_s)
                tick_end_ns = time.perf_counter_ns()
                node.periods_ms.append((tick_end_ns - tick_start_ns) / 1_000_000.0)

            ros_successes.append(int(bool(info.get("success", False))))
            if hasattr(env, "close"):
                env.close()

        metrics = compute_loop_metrics(node.latencies_ms, node.periods_ms, target_hz=target_hz)
        parity = (ros_successes == ref_successes) and (max_diff <= lockstep_atol)
        telemetry = BridgeTelemetry(
            policy=policy.policy_name,
            target_hz=target_hz,
            achieved_hz=metrics["achieved_hz"],
            latency_p50_ms=metrics["latency_p50_ms"],
            latency_p95_ms=metrics["latency_p95_ms"],
            latency_p99_ms=metrics["latency_p99_ms"],
            jitter_ms=metrics["jitter_ms"],
            jitter_p95_ms=metrics["jitter_p95_ms"],
            steps=total_steps,
            episodes=len(seeds),
            success_rate=sum(ros_successes) / max(len(ros_successes), 1),
            lockstep_parity=parity,
            lockstep_max_action_diff=round(max_diff, 8),
            watchdog_timeouts=watchdog.timeout_events,
        )
        print(json.dumps({"event": "bridge_complete", **telemetry.to_dict()}), flush=True)
        return telemetry
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()
