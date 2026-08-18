# Deployment Contract (`C7`) - ROS 2 Jazzy Bridge Container

- **Base image:** Digest-pinned `ros:jazzy-ros-base` (Ubuntu 24.04 Noble, Python 3.12 native `rclpy`).
- **Execution user:** Non-root `understudy` (UID/GID `10001`).
- **Network & DDS isolation:**
  - `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST` (prevents unintended cross-host DDS multicast leakage)
  - `ROS_DOMAIN_ID` configurable via environment (default `42`)
  - `MUJOCO_GL=osmesa` (CPU container default) or `egl` (GPU passthrough)
- **Runtime configuration environment variables:**
  - `UNDERSTUDY_POLICY_TYPE`: `act` | `diffusion` | `smolvla` | `stub`
  - `UNDERSTUDY_CHECKPOINT_DIR`: mounted read-only directory holding `safetensors` weights and config JSON (never `pickle`)
  - `UNDERSTUDY_TARGET_HZ`: fixed control rate in Hz (default `10.0`)
  - `UNDERSTUDY_WATCHDOG_MS`: safe command timeout in milliseconds (default `250.0`)
  - `UNDERSTUDY_LIBERO_SUITE`: LIBERO suite name (default `libero_spatial`)
  - `UNDERSTUDY_TASK_ID`: integer task ID `0..9`
  - `UNDERSTUDY_SEED`: deterministic rollout seed
  - `PORT`: optional HTTP health/readiness probe server port (default `8080`, serving `/healthz` and `/readyz`)
- **Observability & Lifecycle:**
  - Structured JSON logs on `stdout` carrying `run_id`, `policy`, `achieved_hz`, `latency_p50_ms`, `latency_p95_ms`, `latency_p99_ms`, and `jitter_ms`.
  - Clean `SIGTERM` handler flushes metrics JSON, stops `rclpy` executor, closes MuJoCo context, and exits `0`.
