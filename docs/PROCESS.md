# Engineering Process

Understudy follows a spec-first, test-driven, empirically gated engineering workflow built around explicit architectural decision records (`docs/adr/`), pre-registered evaluation protocols (`eval/protocol.yaml`), and automated CI checks (`make check`).

## 1. Empirical Spikes Before Full-Scale Runs

Before running multi-seed training or hundreds of rollout episodes, four targeted spikes (`scripts/spikes/`) verified the critical system assumptions:

1. **Spike S1 (`s1_libero_check.py`):** Verified `lerobot==0.7.0`, `hf-libero==0.1.5`, and `mujoco==3.8.1` on Python `3.12.16` with `MUJOCO_GL=egl`, resolved non-interactive `~/.libero/config.yaml` setup, and established bit-identical 2-seed trajectory determinism (`state_diff=0.0`, `img_diff=0`). Recorded in [0001-environment-and-pins.md](adr/0001-environment-and-pins.md).
2. **Spike S2 (`s2_vram_smoke.py`):** Benchmarked `ACT` (51.57M params, 1.23 GB peak VRAM), `Diffusion Policy` (277.94M params, 5.24 GB peak VRAM), and fine-tuned `SmolVLA` (450.05M total / 99.88M trainable params, 2.34 GB peak VRAM) in `bf16` on the local `RTX 3500 Ada 12 GB` GPU. Recorded in [0002-training-and-gpu.md](adr/0002-training-and-gpu.md).
3. **Spike S3 (`s3_ros2_smoke.py`):** Verified the non-root `ros:jazzy-ros-base` (`rclpy`) container with CPU PyTorch (`2.15.0+cpu`) and `osmesa` rendering across all three policy stubs at `10.0 Hz`, measuring `9.99 Hz` achieved control rate, `< 3 ms` p99 latency, `~0.06 ms` jitter, and `lockstep_parity=true`. Recorded in [0003-ros2-bridge.md](adr/0003-ros2-bridge.md).
4. **Spike S4 (`s4_power_cal.py`):** Calibrated the two-proportion 5-point MDE sample-size equation (`1,565` episodes/arm at `p=0.50`, `1,569` worst case) and verified Wald SPRT Type I (`0.058`) and Type II (`0.185`) error rates across 1,000 Monte Carlo streams.

## 2. Automated Gates and Test-First Core

- **Pure-Python statistical and safety core (`src/understudy/eval/stats.py`, `src/understudy/bridge/messages.py`, `src/understudy/envs/demo_subsets.py`):** Written alongside `32` deterministic invariant cases (`eval/cases.jsonl`) and Hypothesis property tests (`tests/`), decoupled from GPU and ROS runtime dependencies so `make test` and `make demo` execute offline in seconds.
- **Contract validation (`contracts/`):** JSON Schema Draft 2020-12 definitions enforce `C2` (`results.json`) and `C8` (`evidence.json`) completeness and prevent hand-edited headline summaries.
- **Continuous verification (`make check`):** Runs `uv lock --check`, `ruff check`, `ruff format --check`, strict `pyrefly` type checking, `understudy-check` (simulation-label guard, file size `<= 200 KB`, prose hygiene), `pytest`, and `gitleaks`.

## 3. Manual Review Checkpoints

- **Watched-rollout failure verification:** Rendered MP4 clips from `60` failed simulation episodes (`artifacts/failures/`, inspected via `6`-frame contact sheets) were reviewed alongside `EpisodeTrace` telemetry to audit primary failure classifications (`eval/codes.jsonl`, `kappa = 0.78261` across `30` double-coded clips) in [failure-analysis.md](failure-analysis.md).
- **ROS 2 container boundary audit:** Container logs, `/healthz` and `/readyz` probe behavior, DDS task-topic synchronization (`_obs_task_buf` fix in `sim_node.py`), `SIGTERM` shutdown, and latency/jitter telemetry (`7.064 Hz` ACT, `4.491 Hz` Diffusion, `0.962 Hz` SmolVLA, `lockstep_max_action_diff = 0.0`) were verified before locking `results/bridge/2026-11-29-c590bd8/results.json`.
- **Clean tree audit:** All large artifacts (`checkpoints/`, `*.safetensors`, `*.mp4`, `*.mcap`) remain outside git tracking, while `make evidence` regenerates `evidence.json` and the top `README.md` table directly from committed `results/` JSON files.
