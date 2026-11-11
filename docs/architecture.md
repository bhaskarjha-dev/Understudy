# Understudy Architecture (Simulation Only)

All components operate exclusively in simulated LIBERO (`MuJoCo 3.8.1` via `LeRobot 0.7.0`) and a containerized ROS 2 Jazzy (`rclpy`) loop.

```mermaid
flowchart LR
    DATA["1. Data Pipeline (lerobot/libero @ a1aaacb7)<br/>Stratified Nested {10, 25, 50} Demo Manifest"] --> TRAIN
    subgraph TRAIN["2. Unified Trainer (3 Policies x 3 Seeds x 3 Budgets)"]
        ACT["ACT (from scratch)"]
        DIFF["Diffusion Policy (from scratch)"]
        SMOL["SmolVLA (~450M fine-tune)"]
    end
    TRAIN --> EVAL["3. Paired Rollout Evaluator<br/>200-500 Disjoint Seeds/Cell + Wilson/McNemar + 5-pt Power + Wald SPRT"]
    EVAL --> FAIL["4. Failure Analysis<br/>Telemetry Pre-Tagger + MP4 Clips + eval/codes.jsonl"]
    TRAIN --> BRIDGE["5. ROS 2 Jazzy Docker Bridge (rclpy)<br/>Fixed-Rate Loop: Latency, Jitter, Hz, Parity"]
    EVAL --> EVD["make evidence -> C2 results.json + C8 evidence.json + README.md"]
    FAIL --> EVD
    BRIDGE --> EVD
```

## Core Seams

- **`PolicyAdapter` (`src/understudy/policies/base.py`):** Uniform `reset(seed)` and `act(obs)` contract with `ActionChunkQueue`, shared identically by rollout evaluation and the ROS 2 Jazzy `policy_node`.
- **`LiberoSimulationEnv` (`src/understudy/envs/libero_env.py`):** Enforces non-interactive LIBERO setup, clean per-episode environment resets, canonical observation shapes (`8`-dim state, dual `256x256x3` RGB cameras), and sub-stage trajectory telemetry (`EpisodeTrace`).
- **`DemoPrefixDataset` (`src/understudy/envs/demo_subsets.py`):** Guarantees byte-identical nested `{10, 25, 50}` episode subsets verified by SHA-256 digest (`configs/demo_manifest.json`).
- **Pure-Python ROS 2 Message & Safety Layer (`src/understudy/bridge/messages.py`):** Testable offline without `rclpy`; enforces action bounds `[-1.0, 1.0]` and `250 ms` `CommandWatchdog` timeout safety.
- **Evidence & Guard Layer (`src/understudy/evidence.py`, `src/understudy/guards.py`):** Validates `C2` (`results.json`) and `C8` (`evidence.json`) JSON Schemas, compiles `README.md` evidence rows, and fails CI if `"simulation"` labels are absent.
