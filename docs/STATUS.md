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
| Stage 4 (1/27): `act-d50-s0` | First baseline checkpoint trained (`4,000` steps, `batch_size=16`, `1.758 GB` VRAM, `1259.95s`, `loss=0.25839`) | Saved in `results/train/act-d50-s0/summary.json` | [summary.json](../results/train/act-d50-s0/summary.json) |

## 2. Pending Execution Queue (Next Laptop / GPU Session)

Run `make status` at any time to inspect completed vs. pending cells dynamically (`results/train/*/summary.json` paired with `checkpoints/*/model.safetensors`).

1. **Train remaining 26 checkpoints (`{act, diffusion, smolvla} x {10, 25, 50} demos x seeds {0, 1, 2}`):**
   - `make train` automatically verifies existing checkpoints by SHA-256 and skips completed cells (pass `--force` to overwrite).
   - Multi-seed runs can also be split per policy (`make train POLICY=diffusion`, `make train POLICY=smolvla`) or exported to Kaggle `2x T4` (`scripts/kaggle_train_matrix.py`).
2. **Data-efficiency curve evaluation (`200` seeded episodes/cell across all 27 checkpoints):**
   - `make eval SUITE=curve` writes `results/curve/<date>-<sha>/results.json`.
3. **Headline evaluation (`500` disjoint seeded episodes/policy + paired tests + failure clips):**
   - `make eval SUITE=headline` evaluates seeds `1000..1499`, writes `results/headline/<date>-<sha>/results.json` and `samples.jsonl`, runs Wald SPRT, renders failure MP4 clips into `artifacts/failures/`, and populates initial telemetry pre-tags in `eval/codes.jsonl`.
4. **Watched-rollout failure verification and double-coding (`docs/failure-analysis.md`):**
   - Inspect rendered failure MP4 clips in `artifacts/failures/` against `eval/codebook.md`, verify/override `eval/codes.jsonl`, double-code 30 clips, compute Cohen's kappa, and write `docs/failure-analysis.md`.
5. **ROS 2 Jazzy bridge evaluation (`make eval SUITE=bridge`):**
   - Build `docker build -t understudy-ros2:latest .` on the target host and run `make eval SUITE=bridge` to record real trained `ACT`, `Diffusion Policy`, and `SmolVLA` latency (`p50/p95/p99`), jitter, achieved `Hz`, and lockstep parity into `results/bridge/<date>-<sha>/results.json`.
6. **Final report and evidence regeneration:**
   - Author `docs/report.md` summarizing simulation findings and non-claims, run `make evidence`, and verify `make check && make demo`.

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
