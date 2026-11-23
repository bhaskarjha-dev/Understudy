# ADR 0001: Simulation Environment, Dependency Pins, and Nested Demo Subsets

## Status
Accepted (verified by Spike S1 and `make data`)

## Context
Understudy requires deterministic closed-loop manipulation rollouts and shared demonstrations across three policy families in simulation only, with zero drift across local GPU runs, Docker containers, and CI.

## Decision
1. **Runtime and package pins:**
   - Python `3.12` (`.python-version`, `requires-python = ">=3.12,<3.14"`) matching `ros:jazzy-ros-base` native `rclpy` ABI.
   - `lerobot==0.7.0`, `hf-libero==0.1.5` (`robosuite==1.4.0`, `bddl==1.0.1`), `mujoco==3.8.1` (`hf-libero` enforces `mujoco<3.9.0,>=3.0.0`), `torch==2.15.0`.
   - Dependencies locked in `uv.lock` (176 packages).
2. **Rendering backends:**
   - Local GPU runs (`NVIDIA RTX 3500 Ada 12 GB`): `MUJOCO_GL=egl`.
   - CPU-only CI and ROS 2 Jazzy container runs: `MUJOCO_GL=osmesa` with `libosmesa6-dev`.
3. **Non-interactive LIBERO setup and reset determinism:**
   - `understudy.envs.libero_env.ensure_libero_config()` writes `$LIBERO_CONFIG_PATH/config.yaml` automatically if absent, eliminating `libero`'s interactive `input()` prompt on fresh environments.
   - Because LeRobot's `LiberoEnv.reset()` advances `init_state_id` across repeated resets of the same environment instance, `LiberoSimulationEnv.reset(seed)` instantiates a clean environment handle per episode so identical `(task_id, seed)` pairs remain bit-identical (`state_diff=0.0`, `img_diff=0` verified in Spike S1).
4. **Dataset revision and stratified nested demonstration prefixes:**
   - Pinned `lerobot/libero` to commit SHA `a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4`.
   - Inspection of the 10 `libero_spatial` tasks inside `lerobot/libero` found 432 episodes (`35` to `47` per task). Therefore, `{10, 25, 50}` demo budgets represent stratified total demonstrations across the 10 tasks (`10` = 1/task, `25` = 2-3/task, `50` = 5/task), strictly nested (`10 subset of 25 subset of 50`) and checksum-locked in `configs/demo_manifest.json`.

## Revisit Triggers
- Any CVE or wheel incompatibility in `lerobot==0.7.0` or `mujoco==3.8.1` triggers a lockfile bump and re-run of Spike S1.
