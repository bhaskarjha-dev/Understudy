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
| `understudy-curve` | ACT, Diffusion Policy, SmolVLA data-efficiency curve (10, 25, 50 demos x 3 seeds) | Success rate at 10, 25, 50 demos | Pending run | 3 seeds/cell | LIBERO via LeRobot 0.7.0 (simulation) | `make eval SUITE=curve` | - | - | MuJoCo 3.8.1 (simulation) | - |
| `understudy-eval-200` | 200-500 seeded episodes/cell + paired CIs and McNemar comparisons | Success rate [Wilson 95% CI], paired delta & McNemar | Pending run | 200-500 | Disjoint LIBERO seeds (simulation) | `make eval SUITE=headline` | - | - | MuJoCo 3.8.1 (simulation) | - |
| `understudy-power-seq` | 5-pt sample-size derivation & sequential probability ratio test (SPRT) | Required N for 5-pt MDE + SPRT boundary | Pending run | SPRT | Exact power formula + sequential run (simulation) | `make evidence` | - | - | CPU (simulation) | - |
| `understudy-failures` | Watched roll-out failure analysis across failed episodes | Failure taxonomy counts & reviewed clips | Pending run | Failures | Watched roll-outs + trace classification (simulation) | `make evidence` | - | - | LIBERO MuJoCo (simulation) | - |
| `understudy-ros2-rate` | ROS 2 Jazzy node latency, jitter & achieved control Hz | p50/p95/p99 latency (ms), jitter (ms), actual Hz, lockstep parity | Pending run | 3 policies | ROS 2 Jazzy Docker (rclpy, simulation) | `make eval SUITE=bridge` | - | - | ros:jazzy-ros-base (simulation) | - |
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

- [Architecture](docs/architecture.md)
- [Engineering Process](docs/PROCESS.md)
- [Current Status and Roadmap](docs/STATUS.md)
- [Power Analysis and Sequential Testing](docs/power-and-sequential.md)
- ADRs: [Environment and Pins](docs/adr/0001-environment-and-pins.md), [Training and GPU Plan](docs/adr/0002-training-and-gpu.md), [ROS 2 Jazzy Bridge](docs/adr/0003-ros2-bridge.md)

