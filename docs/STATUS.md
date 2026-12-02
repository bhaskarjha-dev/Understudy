# Understudy Status and Execution Roadmap (Simulation Only)

This document tracks verified project progress and the exact pending execution queue so development can resume cleanly on any Linux or WSL2 GPU workstation.

## 1. Completed Milestones

| Stage | Deliverable | Verification Status | Reference |
|---|---|---|---|
| Stage 1: Environment & Pins | Python `3.12`, `uv.lock`, `lerobot==0.7.0`, `hf-libero==0.1.5`, `mujoco==3.8.1`, `torch==2.15.0` | Verified on RTX 3500 Ada 12 GB (`MUJOCO_GL=egl`) and CI config | [0001-environment-and-pins.md](adr/0001-environment-and-pins.md) |
| Stage 1: Spike S1 | Non-interactive LIBERO setup and bit-identical 2-seed trajectory determinism (`state_diff=0.0`, `img_diff=0`) | Passed (`scripts/spikes/s1_libero_check.py`) | [0001-environment-and-pins.md](adr/0001-environment-and-pins.md) |
| Stage 1: Spike S2 | `bf16` VRAM and throughput smoke tests (`ACT`: 1.23 GB, `Diffusion`: 5.24 GB, `SmolVLA`: 2.34 GB) | Passed (`scripts/spikes/s2_vram_smoke.py`) | [0002-training-and-gpu.md](adr/0002-training-and-gpu.md) |
| Stage 1: Spike S3 | Digest-pinned `ros:jazzy-ros-base` non-root container (`rclpy` + CPU PyTorch, `9.99 Hz`, `p99 < 3 ms`, `lockstep_parity=true`) | Passed (`scripts/spikes/s3_ros2_smoke.py`) | [0003-ros2-bridge.md](adr/0003-ros2-bridge.md) |
| Stage 1: Spike S4 | Exact 5-pt MDE sample-size derivation (`1,565`/arm at `p=0.50`, `1,569` worst case) and Wald SPRT Monte Carlo calibration (`alpha=0.058`, `beta=0.185`) | Passed (`scripts/spikes/s4_power_cal.py`) | [power-and-sequential.md](power-and-sequential.md) |
| Stage 2: Data & Harness | Pinned `lerobot/libero` SHA `a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4`, nested `{10, 25, 50}` demo manifest, `C2`/`C8` schemas, `32` cases (`eval/cases.jsonl`), offline synthetic fixture (`make demo`) | Passed (`make data`, `make check`, `make demo`) | [demo_manifest.json](../configs/demo_manifest.json) |
| Stage 3: Core Pipeline | `PolicyAdapter` (`ACT`, `Diffusion`, `SmolVLA`, stubs), resume-safe `trainer.py`, batched `rollout.py`, ROS 2 `rclpy` bridge, `evidence.py`, `guards.py`, `status.py`, unit + Hypothesis tests | Passed (`make check`, `make demo`, `make evidence`) | [architecture.md](architecture.md) |
| Stage 4 (27/27): Matrix Training | All `27` runs (`{act, diffusion, smolvla} x {10, 25, 50} x {0, 1, 2}`) trained in `bf16` (`3.6627` GPU-h total, `0.0 INR`) | Completed (`results/train/*/summary.json`) | [summary.json](../results/train/act-d50-s0/summary.json) |
| Stage 4: Curve Evaluation | `5,400` episodes (`27` checkpoints x `200` seeded rollouts, `MUJOCO_GL=egl`) | Passed (`results/curve/2026-12-01-c590bd8/results.json`) | [report.md](report.md) |
| Stage 4: Headline & SPRT | `1,500` paired episodes (`ACT 43.0%`, `SmolVLA 42.0%`, `Diffusion 31.4%`; SPRT `n_stop=73`, `accept_h0`) | Passed (`results/headline/2026-12-02-c590bd8/results.json`) | [report.md](report.md) |
| Stage 5: Watched Failure Coding | `60` watched MP4 clips coded against `eval/codebook.md`; `30`-clip calibration `kappa=0.78261` | Passed (`eval/codes.jsonl`, `918` rows, `<= 200 KB`) | [failure-analysis.md](failure-analysis.md) |
| Stage 5: ROS 2 Jazzy Bridge | Trained `d50-s0` adapters inside `understudy-ros2:latest` (`lockstep_parity=true`, `diff=0.0`, `0` timeouts) | Passed (`results/bridge/2026-11-29-c590bd8/results.json`) | [report.md](report.md) |

## 2. Final Reproducibility Commands

Run `make status` at any time to verify completed training cells dynamically (`results/train/*/summary.json` paired with `checkpoints/*/model.safetensors`), or reproduce evaluation and evidence aggregation:

1. **Train matrix with SHA-256 skip:** `make train` (verifies `checkpoints/*/model.safetensors` by SHA-256 and skips completed runs unless `--force` is passed).
2. **Offline verification and evidence generation:** `make evidence && make check && make demo && make status`.

## 3. Fresh Machine Bootstrap (Linux / WSL2 Ubuntu)

```bash
# 1. Sync environment and verify offline suite
make setup
make check
make demo
make status

# 2. Build ROS 2 Jazzy bridge image (requires Docker)
docker build -t understudy-ros2:latest .

# 3. Continue training and evaluation from current state
make train
make eval SUITE=curve
make eval SUITE=headline
make eval SUITE=bridge
make evidence
```
