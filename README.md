# Understudy

**Scope: Simulation only.** All experiments, policy training, roll-out evaluations, and ROS 2 Jazzy control loops run inside the simulated **LIBERO** manipulation benchmark using **LeRobot 0.7.0** and **MuJoCo 3.8.1**. Physical hardware deployment is not claimed.

Understudy compares three robot manipulation policies trained on identical LIBERO demonstrations across three random seeds and nested demonstration budgets (`10`, `25`, `50` demos):
- **ACT** (Action Chunking with Transformers, trained from scratch)
- **Diffusion Policy** (trained from scratch)
- **SmolVLA** (compact ~450M vision-language-action model, fine-tuned)

Each cell is evaluated across 200 to 500 disjoint seeded simulation episodes with Wilson 95% confidence intervals, paired bootstrap comparisons, McNemar tests, an analytical 5-point minimum detectable effect (MDE) sample-size calculation, one sequential probability ratio test (SPRT), watched-rollout failure coding, and fixed-rate ROS 2 Jazzy (`rclpy`) control-loop telemetry (observation-to-command latency, jitter, and achieved control rate in Hz).

## Evidence Summary (Simulation Only)

<!-- EVIDENCE_TABLE_START -->
| Row ID | Claim | Metric | Value [95% CI] | n | Method | Command | Date | Commit | Environment | Results |
|---|---|---|---|---|---|---|---|---|---|---|
| `understudy-curve` | ACT, Diffusion Policy, SmolVLA data-efficiency curve (10, 25, 50 demos x 3 seeds) | Mean success rate across {10, 25, 50} demos | act=0.388; diffusion=0.194; smolvla=0.312 (per-cell Wilson 95% CI in results) | 27 cells | LIBERO via LeRobot 0.7.0 (simulation) | `make eval SUITE=curve` | 2026-12-01 | c590bd821575 | MuJoCo 3.8.1 (simulation) | [results/curve/2026-12-01-c590bd8/results.json](results/curve/2026-12-01-c590bd8/results.json) |
| `understudy-eval-200` | 200-500 seeded episodes/cell + paired CIs and McNemar comparisons | Success rate [Wilson 95% CI], paired bootstrap delta & McNemar | act=0.430 [0.387, 0.474]; diffusion=0.314 [0.275, 0.356]; smolvla=0.420 [0.378, 0.464] (Wilson 95% CI + paired bootstrap) | 500 | Disjoint LIBERO seeds (simulation) | `make eval SUITE=headline` | 2026-12-02 | c590bd821575 | MuJoCo 3.8.1 (simulation) | [results/headline/2026-12-02-c590bd8/results.json](results/headline/2026-12-02-c590bd8/results.json) |
| `understudy-power-seq` | 5-pt sample-size derivation & sequential probability ratio test (SPRT) | Worst-case N for 5-pt MDE & Wald SPRT stop | N_5pt=1569/arm; SPRT=accept_h0 @ n=73 (alpha=0.05, beta=0.2) | n_stop=73 | Exact two-proportion power + paired Wald SPRT (simulation) | `make evidence` | 2026-12-02 | c590bd821575 | CPU (simulation) | [results/headline/2026-12-02-c590bd8/results.json](results/headline/2026-12-02-c590bd8/results.json) |
| `understudy-failures` | Watched roll-out failure analysis across failed episodes | Failure taxonomy counts & reviewed clips | 918 coded (timeout_partial=818, approach_miss=33, stall=33, joint_limit_saturation=15) (Double-coded kappa in docs/failure-analysis.md) | 918 | Watched roll-outs + trace classification (simulation) | `make evidence` | 2026-12-02 | c590bd821575 | LIBERO MuJoCo (simulation) | [eval/codes.jsonl](eval/codes.jsonl) |
| `understudy-ros2-rate` | ROS 2 Jazzy node latency, jitter & achieved control Hz | p50/p95/p99 latency (ms), jitter (ms), actual Hz, lockstep parity | act: p95=82.01ms, jit=21.25ms, 7.06Hz; diffusion: p95=709.72ms, jit=207.58ms, 4.49Hz; smolvla: p95=8771.09ms, jit=2631.10ms, 0.96Hz (p50/p95/p99 percentiles in results) | 3 policies | ROS 2 Jazzy Docker (rclpy, simulation) | `make eval SUITE=bridge` | 2026-11-29 | c590bd821575 | ros:jazzy-ros-base (simulation) | [results/bridge/2026-11-29-c590bd8/results.json](results/bridge/2026-11-29-c590bd8/results.json) |
<!-- EVIDENCE_TABLE_END -->

## Non-Claims

- **Simulation only:** Every curve, headline success interval, failure taxonomy count, and ROS 2 control loop runs in simulated LIBERO (`MuJoCo 3.8.1`).
- **Pure Python `rclpy` interface:** Both ROS 2 Jazzy nodes are pure Python `rclpy` inside `ros:jazzy-ros-base` (`ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`). Real-time kernel (`PREEMPT_RT`) guarantees and C++/MoveIt hardware plugins are not claimed.

## Quickstart (Linux / WSL2)

```bash
make setup
make check
make demo
make status
```

## Documentation

- [Benchmark Report](docs/report.md)
- [Watched Failure Analysis](docs/failure-analysis.md)
- [Power Analysis and Sequential Testing](docs/power-and-sequential.md)
- [Architecture](docs/architecture.md)
- [Engineering Process](docs/PROCESS.md)
- [Current Status and Roadmap](docs/STATUS.md)
- ADRs: [Environment and Pins](docs/adr/0001-environment-and-pins.md), [Training and GPU Plan](docs/adr/0002-training-and-gpu.md), [ROS 2 Jazzy Bridge](docs/adr/0003-ros2-bridge.md)

