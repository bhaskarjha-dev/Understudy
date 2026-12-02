# Understudy Simulation Benchmark Report (Simulation Only)

> **Scope Notice:** All training, rollout evaluations, failure analyses, and ROS 2 Jazzy closed-loop tests reported here were conducted **entirely in simulation** (`MuJoCo` / `LIBERO Spatial`). No real robot hardware, physical teleoperation, or sim-to-real transfer was executed or claimed.

## 1. Experimental Setup and Budget Accounting

Understudy evaluates three imitation-learning policy families across data-efficiency (`10`, `25`, `50` demonstrations x `3` seeds), paired statistical comparison (`500` seeded episodes/policy), watched-rollout failure classification, and containerized ROS 2 Jazzy inference parity:

- **Benchmark and Dataset:** `lerobot/libero` (`libero_spatial`, `10` tasks) pinned at Hugging Face commit `a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4`, nested demonstration manifest `configs/demo_manifest.json` (`1,175` / `2,874` / `5,716` frames across `10` / `25` / `50` demos), rendered with `MUJOCO_GL=egl` (offline curve & headline) and `osmesa` (ROS 2 CPU container).
- **Policies Trained (`27` runs):**
  - `ACT` (`51.57M` total / `51.57M` trainable params, `batch_size=16`, `bf16`, `n_action_steps=10`, peak `1.761 GB` VRAM, `0.9918` GPU-h across `9` runs)
  - `Diffusion Policy` (`277.94M` total / `277.94M` trainable params, `batch_size=16`, `bf16`, peak `5.269 GB` VRAM, `1.0746` GPU-h across `9` runs)
  - `SmolVLA` (`450.05M` total / `99.88M` trainable params, fine-tuned from `lerobot/smolvla_base`, `batch_size=8`, `bf16`, peak `3.388 GB` VRAM, `1.5963` GPU-h across `9` runs)
- **Compute and Cost Ledger:** All `27` training runs executed locally on an `NVIDIA RTX 3500 Ada 12 GB` GPU (`3.6627` training GPU-h, `108.33 INR` amortized cloud-equivalent reference at `configs/prices.yaml`). Including `5,400` curve episodes (`3.5771` GPU-h), `1,500` headline episodes + failure clip rendering (`4.8157` GPU-h), and CPU bridge evaluation (`0.1188` compute-h), total reported compute across artifacts is `12.1743` hours with **`0.0 INR`** out-of-pocket cash spend.

## 2. Data-Efficiency Curve (`5,400` Episodes across `27` Checkpoints)

Every trained checkpoint was rolled out across `200` deterministic simulation seeds (`1000..1919`, `20` per task) in `results/curve/2026-12-01-c590bd8/results.json`. Mean rates aggregate `n = 600` episodes per `(policy, demo_budget)` with `10,000`-resample bootstrap 95% confidence intervals.

| Policy | Demo Budget | Seed 0 | Seed 1 | Seed 2 | Mean Success Rate | Bootstrap 95% CI |
|---|---:|---:|---:|---:|---:|---:|
| `ACT` | `10` | `0.2450` | `0.3750` | `0.3000` | **`0.3067`** | `[0.2711, 0.3447]` |
| `ACT` | `25` | `0.3950` | `0.2650` | `0.3650` | **`0.3417`** | `[0.3048, 0.3805]` |
| `ACT` | `50` | `0.4800` | `0.5200` | `0.5450` | **`0.5150`** | `[0.4750, 0.5548]` |
| `SmolVLA` | `10` | `0.1800` | `0.2150` | `0.2300` | **`0.2083`** | `[0.1777, 0.2426]` |
| `SmolVLA` | `25` | `0.2750` | `0.3150` | `0.2950` | **`0.2950`** | `[0.2599, 0.3327]` |
| `SmolVLA` | `50` | `0.4250` | `0.4800` | `0.3900` | **`0.4317`** | `[0.3926, 0.4716]` |
| `Diffusion` | `10` | `0.0200` | `0.1050` | `0.0500` | **`0.0583`** | `[0.0422, 0.0801]` |
| `Diffusion` | `25` | `0.2300` | `0.1850` | `0.2100` | **`0.2083`** | `[0.1777, 0.2426]` |
| `Diffusion` | `50` | `0.3400` | `0.2950` | `0.3150` | **`0.3167`** | `[0.2807, 0.3550]` |

**Key takeaway:** On single-suite in-domain `LIBERO Spatial` simulation, scratch-trained `ACT` matches or leads both larger architectures across every demonstration budget (`+9.83` pp over `SmolVLA` at `10` demos, `+8.33` pp at `50` demos across seeds). Pretrained `SmolVLA` degrades much more gracefully than `Diffusion Policy` under extreme low data (`20.83%` vs. `5.83%` at `10` demos) while remaining competitive at `50` demos (`43.17%`).

## 3. Paired Headline Comparison (`500` Episodes per Policy)

To measure head-to-head performance at `d50-s0` (`results/headline/2026-12-02-c590bd8/results.json`), all three policies executed on identical paired evaluation seeds (`50` episodes per task x `10` tasks = `500` episodes/policy, `1,500` total):

- **`ACT` (`d50-s0`):** **`43.0%`** (`215 / 500`), Wilson 95% CI `[38.73%, 47.38%]`
- **`SmolVLA` (`d50-s0`):** **`42.0%`** (`210 / 500`), Wilson 95% CI `[37.75%, 46.37%]`
- **`Diffusion Policy` (`d50-s0`):** **`31.4%`** (`157 / 500`), Wilson 95% CI `[27.49%, 35.60%]`

### Table 3.1: Paired Statistical Tests (`n = 500` Matched Seeds)

| Comparison (`A` vs. `B`) | Delta (`A - B`) | Bootstrap 95% CI | McNemar Exact `p` | Cohen's `h` | Discordant Pairs (`A` only vs. `B` only) |
|---|---:|---:|---:|---:|---:|
| `SmolVLA` vs. `ACT` | `-1.0 pp` | `[-7.4 pp, +5.2 pp]` | `0.800733` | `-0.02023` | `123` vs. `128` |
| `SmolVLA` vs. `Diffusion` | `+10.6 pp` | `[+5.0 pp, +16.0 pp]` | `0.000227` | `+0.22047` | `127` vs. `74` |
| `Diffusion` vs. `ACT` | `-11.6 pp` | `[-17.4 pp, -5.8 pp]` | `0.000120` | `-0.24070` | `82` vs. `140` |

### Table 3.2: Per-Task Success Breakdown (`50` Episodes / Task)

| Task | `ACT` | `Diffusion` | `SmolVLA` | Dominant Observation |
|---|---:|---:|---:|---|
| Task 0 | `15/50` (`30%`) | `27/50` (`54%`) | `25/50` (`50%`) | ACT often hovers `timeout_partial` over plate |
| Task 1 | `40/50` (`80%`) | `12/50` (`24%`) | `23/50` (`46%`) | ACT strong on beside-ramekin pick |
| Task 2 | `26/50` (`52%`) | `25/50` (`50%`) | `16/50` (`32%`) | SmolVLA misses center bowl more frequently |
| Task 3 | `18/50` (`36%`) | `21/50` (`42%`) | `25/50` (`50%`) | Balanced mid-range performance |
| Task 4 (drawer) | `13/50` (`26%`) | `13/50` (`26%`) | `14/50` (`28%`) | Tight drawer rim releases across all policies |
| Task 5 (ramekin) | `16/50` (`32%`) | `11/50` (`22%`) | `2/50` (`4%`) | SmolVLA collapses via mid-transport `grasp_slip` |
| Task 6 (cookie box) | `25/50` (`50%`) | `12/50` (`24%`) | `34/50` (`68%`) | SmolVLA strongest around cookie-box clutter |
| Task 7 (stove) | `5/50` (`10%`) | `8/50` (`16%`) | `22/50` (`44%`) | SmolVLA generalizes better to elevated stove |
| Task 8 (plate side) | `35/50` (`70%`) | `26/50` (`52%`) | `29/50` (`58%`) | Clean nearby grasp topology |
| Task 9 (cabinet) | `22/50` (`44%`) | `2/50` (`4%`) | `20/50` (`40%`) | Diffusion fails to lift from elevated cabinet |

## 4. Power Analysis and Sequential Monitoring (`Wald SPRT`)

- **Why `5` percentage points require `~1,565` episodes:** Under two-proportion power (`alpha = 0.05`, power `= 0.80`, baseline `p = 0.50`), detecting a `5.0`-point gap requires `1,565` episodes per arm (`1,569` worst case at `p = 0.475`). At `n = 200` (curve cells) and `n = 500` (headline), the achievable minimum detectable effects (MDEs) are `13.83` pp and `8.81` pp respectively.
- **Empirical interpretation:** Both `+10.6` pp (`SmolVLA` over `Diffusion`, `p = 0.000227`) and `-11.6` pp (`Diffusion` behind `ACT`, `p = 0.000120`) exceed the `8.81` pp MDE and reach clear statistical separation. Conversely, `SmolVLA` vs. `ACT` at `-1.0` pp (`95% CI [-7.4, +5.2]` pp, `p = 0.800733`) sits squarely inside statistical parity at `n = 500`, and sequential Wald SPRT monitoring (`p0 = 0.50`, `p1 = 0.65`, `alpha = 0.05`, `beta = 0.20`) crossed the lower boundary at **`n_stop = 73`** discordant pairs (`llr_final = -1.62385 <= -1.55814`, `accept_h0`). Full derivations live in [power-and-sequential.md](power-and-sequential.md).

## 5. Watched-Rollout Failure Summary

Watched verification of `60` failure MP4 clips (`20` per policy) and double-coding calibration across `30` clips (`26/30 = 86.67%` agreement, **`kappa = 0.78261`**) shows that `approach_miss` (`33/60 = 55.0%`) and `premature_release` (`13/60 = 21.7%`) dominate physical failure mechanisms, followed by `timeout_partial` (`6/60 = 10.0%`), `grasp_slip` (`6/60 = 10.0%`), and `stall` (`2/60 = 3.3%`). Unwatched heuristic pre-tags agreed with watched inspection only `6/60 (10.0%)` of the time because end-effector travel arc height inflated the coarse lift proxy. Detailed per-clip logs, discrepancy adjudications, and policy-specific breakdowns are documented in [failure-analysis.md](failure-analysis.md) and `eval/codes.jsonl`.

## 6. Containerized ROS 2 Jazzy Bridge Evaluation (`CPU / OSMesa`)

Running trained `d50-s0` checkpoints across two live DDS-coupled nodes (`sim_node` and `policy_node`) inside `understudy-ros2:latest` (`ros:jazzy-ros-base`, digest `sha256:5147d3ae250ce754afd399f6bfec15b33dd4e473ca357e30432a3182031bfad6`, `10.0 Hz` target, `120` control steps over `2` episodes in `results/bridge/2026-11-29-c590bd8/results.json`) measures runtime control viability under CPU execution:

| Policy | Target Hz | Achieved Hz | `p50` (ms) | `p95` (ms) | `p99` (ms) | Jitter (ms) | Jitter `p95` (ms) | Lockstep Max Diff | Watchdog Timeouts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ACT` | `10.0` | **`7.064`** | `28.01` | `82.01` | `90.18` | `21.25` | `90.79` | `0.0` | `0` |
| `Diffusion` | `10.0` | **`4.491`** | `26.05` | `709.72` | `763.07` | `207.58` | `728.04` | `0.0` | `0` |
| `SmolVLA` | `10.0` | **`0.962`** | `27.00` | `8771.09` | `8903.73` | `2631.10` | `8790.19` | `0.0` | `0` |

- **Chunking tail latency vs. parity:** Action chunking yields fast `~26-28 ms` median steps across all policies while popping cached chunk elements, but exposes sharp tail spikes (`p95 = 709.7 ms` for `Diffusion` UNet denoising and `p95 = 8,771.1 ms` for `SmolVLA` VLM chunk inference on CPU), collapsing closed-loop `SmolVLA` throughput below `1.0 Hz`.
- **DDS topic synchronization fix:** An initial `SmolVLA` lockstep mismatch (`1.04476`) traced to separate `observation` image/state callbacks firing before the matching `/understudy/observation/task` string arrived over DDS; synchronizing `_obs_task_buf` readiness inside `BridgePairNode` (`src/understudy/bridge/sim_node.py`) restored bit-exact **`lockstep_max_action_diff = 0.0`** across all three trained checkpoints.

## 7. Explicit Non-Claims

1. **No physical hardware validation:** Every environment step, contact event, failure code, and control-loop measurement ran in MuJoCo simulation (`LIBERO Spatial`).
2. **No out-of-distribution generalization claims:** Policies were trained and tested solely within `libero_spatial`; language/object generalization outside those 10 scenes was not tested.
3. **Headline compares `seed 0` checkpoints (`d50-s0`):** Multi-seed robustness (`seeds 0, 1, 2`) is evaluated in the `5,400`-episode `curve` matrix, whereas the `500`-episode paired `headline` test evaluates `d50-s0` (`ACT` `48.0%` at `n=200` / `43.0%` at `n=500`; `SmolVLA` `42.5%` at `n=200` / `42.0%` at `n=500`).
4. **CPU ROS 2 bridge timing:** Bridge latency/jitter inside `understudy-ros2:latest` reflects single-container CPU PyTorch + `osmesa` execution, not dedicated edge GPU deployment.
