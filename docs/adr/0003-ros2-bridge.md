# ADR 0003: ROS 2 Jazzy Containerized Control Bridge

## Status
Accepted (verified by Spike S3)

## Context
Policies must drive the simulated LIBERO arm at a fixed control rate (`Hz`) over ROS 2 Jazzy while measuring observation-to-command latency (`p50`, `p95`, `p99`), period jitter, achieved control rate, and lockstep parity without introducing C++ build complexity or real-time kernel claims.

## Decision
1. **Pure Python `rclpy` over digest-pinned `ros:jazzy-ros-base`:**
   - Base image pinned to `ros:jazzy-ros-base@sha256:5147d3ae250ce754afd399f6bfec15b33dd4e473ca357e30432a3182031bfad6` (Ubuntu 24.04, Python 3.12).
   - Non-root user `understudy` (UID/GID `10001`), `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`, `MUJOCO_GL=osmesa`, CPU-only `torch==2.15.0+cpu`, and `/healthz` + `/readyz` probes on `$PORT`.
2. **Topic contract and safety boundaries:**
   - Simulator publishes `sensor_msgs/JointState` (`/understudy/observation/state`), dual `sensor_msgs/Image` (`/understudy/observation/image`, `/understudy/observation/image2`), and `std_msgs/String` (`/understudy/task`).
   - Policy node computes actions from `safetensors` checkpoints (never `pickle`) and publishes 7-dim `std_msgs/Float64MultiArray` (`/understudy/action`) strictly clamped to `[-1.0, 1.0]`.
   - `CommandWatchdog` enforces a `250 ms` freshness timeout, zeroing end-effector velocity deltas and holding gripper state on stale commands.
3. **Spike S3 verification (stub `act`/`diffusion`/`smolvla` adapters at `10.0 Hz`, 100 steps each):**
   - Achieved `9.988-9.989 Hz`, `p50` latency `1.12-1.19 ms`, `p95` latency `2.42-2.72 ms`, `p99` latency `2.66-2.96 ms`, jitter `0.053-0.063 ms`, `0` watchdog timeouts, and `lockstep_parity=true` (`max_action_diff=0.0`).

## Revisit Triggers
- If full SmolVLA CPU inference exceeds a single `10 Hz` period (`100 ms`), decouple inference onto a dedicated async worker thread draining `ActionChunkQueue` (`n_action_steps=10`) and measure both chunk-inference latency and control-loop jitter separately.
