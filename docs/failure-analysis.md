# Watched-Rollout Failure Analysis (Simulation Only)

This report documents the watched-rollout failure taxonomy audit for the Stage 4 paired headline evaluation (`500` episodes per policy on LIBERO Spatial, `d50-s0`, seeds `1000..1949`) in simulation.

## 1. Audit Scope and Heuristic Bias Finding

Across the `1,500` paired headline episodes (`ACT`: `215/500`, `Diffusion Policy`: `157/500`, `SmolVLA`: `210/500`), `918` episodes ended in failure (`ACT`: `285`, `Diffusion Policy`: `343`, `SmolVLA`: `290`) and are recorded in `eval/codes.jsonl`. A stratified video sample of `60` failed rollouts (`20` per policy, `2` per task across tasks `0..9`) was rendered as MP4 clips (`artifacts/failures/`) and inspected across `6`-frame contact sheets (`artifacts/failure_sheets/sheet_00.png` through `sheet_11.png`) against `eval/codebook.md`.

Comparing automated kinematic pre-tags against watched video labels reveals a strong heuristic skew:
- Telemetry pre-tags agreed with watched labels on only **`6 / 60` (`10.0%`)** clips (`act-t0-s1000`, `act-t0-s1001`, `act-t3-s1300`, `act-t4-s1400`, `smolvla-t4-s1401`, and `smolvla-t7-s1706`).
- Because the vectorized MuJoCo wrapper does not expose separate per-object pose channels mid-rollout, `_extract_episode_trace_from_rollout` approximates object lift from end-effector vertical excursion (`eef_z_span`, measuring `0.233 m` to `0.438 m` on watched clips). Vertical clearance trajectories over fixtures such as the stove, cookie box, or cabinet therefore triggered `stage=transport` and pre-labeled **`59 / 60`** watched failures as `timeout_partial` (plus `1` `joint_limit_saturation`), masking early spatial misses and drops.
- This discrepancy validates why direct watched-rollout visual inspection is required alongside coarse telemetry (`eval/codes.jsonl`).

## 2. Failure Mode Distribution: Watched Sample vs. Telemetry Ledger

### Table 2.1: Watched Failure Verification (`n = 60` MP4 Clips)

| Primary Failure Code | ACT (`n=20`) | Diffusion (`n=20`) | SmolVLA (`n=20`) | Total (`n=60`) | Share |
|---|---:|---:|---:|---:|---:|
| `approach_miss` | 8 (40.0%) | 13 (65.0%) | 12 (60.0%) | **33** | **55.0%** |
| `premature_release` | 5 (25.0%) | 5 (25.0%) | 3 (15.0%) | **13** | **21.7%** |
| `timeout_partial` | 4 (20.0%) | 0 (0.0%) | 2 (10.0%) | **6** | **10.0%** |
| `grasp_slip` | 1 (5.0%) | 2 (10.0%) | 3 (15.0%) | **6** | **10.0%** |
| `stall` | 2 (10.0%) | 0 (0.0%) | 0 (0.0%) | **2** | **3.3%** |
| `joint_limit_saturation` | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | **0** | **0.0%** |
| `orientation_error` | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | **0** | **0.0%** |

### Table 2.2: Full 918-Episode Ledger (`eval/codes.jsonl` Post-Audit)

In the full `918`-row ledger, the `60` watched entries carry verified human labels (`primary_code` + `coder_a`), while the `858` unwatched telemetry entries retain heuristic pre-tags (`timeout_partial`: `812` unwatched + `6` watched = `818`; `stall`: `31` unwatched + `2` watched = `33`; `joint_limit_saturation`: `15` unwatched; plus watched-only `approach_miss`: `33`, `premature_release`: `13`, `grasp_slip`: `6`). Note that `ACT` alone accounts for `16 / 16` heuristic `joint_limit_saturation` hits (`15` unwatched plus `act-t3-s1302`, where watched inspection showed the bowl dropped outside the plate rim before terminal saturation).

## 3. Inter-Rater Reliability (`30`-Clip Double-Coded Calibration)

Following `eval/codebook.md`, a balanced `30`-clip calibration subset (the first rendered clip per `(policy, task_id)` across all `10` tasks and `3` policies) was coded independently across two passes (`coder_a` and `coder_b`) with unweighted Cohen's kappa computed by `understudy.eval.failure_coder.cohens_kappa`:

- **Calibration sample size:** `n = 30` (`10` ACT, `10` Diffusion Policy, `10` SmolVLA)
- **Raw agreement:** **`26 / 30` (`86.67%`)**
- **Unweighted Cohen's kappa:** **`kappa = 0.78261`**

### Discrepancy Resolution Notes (`4` Borderline Clips)

| Episode ID | Pass A (`coder_a`) | Pass B (`coder_b`) | Resolved `primary_code` | Adjudication Rule Applied |
|---|---|---|---|---|
| `act-t0-s1000` | `timeout_partial` | `stall` | `timeout_partial` | Bowl sits carried cleanly above target plate at step 111 through horizon 280 without release trigger; goal-zone arrival takes precedence over mid-air hover dwell. |
| `act-t3-s1300` | `timeout_partial` | `stall` | `timeout_partial` | Bowl lifted cleanly from cookie box and held over left plate rim as horizon expires, matching horizon-limited completion. |
| `diffusion-t2-s1201` | `approach_miss` | `grasp_slip` | `approach_miss` | Gripper nudges bowl off-axis at start without closing around rim or initiating lift (`max_object_lift` never achieved visually). |
| `smolvla-t6-s1610` | `premature_release` | `orientation_error` | `premature_release` | Bowl tilts partly because release occurred off-center on the left outer rim of the plate rather than seated inside; release-zone offset is primary. |

## 4. Policy-Specific Root Causes and Per-Task Interaction

Pairing the watched clips with per-task success counts from `results/headline/*/samples.jsonl` (`50` episodes per task) exposes distinct failure mechanisms across the three architectures:

1. **ACT (`43.0%` overall; `215/500`)**:
   - **Strengths:** Dominates close-workspace tabletop picks such as `Task 1` (`40/50 = 80%`) and `Task 8` (`35/50 = 70%`).
   - **Failure profile:** Most watched failures occur from either Spatial/Pre-grasp `approach_miss` (`8/20`, e.g., `act-t7-s1700`, `act-t7-s1701` on the stove where ACT achieves only `5/50 = 10%`) or late-stage hesitation: `4/20` clips hold the bowl cleanly above the plate rim until step `280` expires (`timeout_partial`: `act-t0-s1000`, `act-t0-s1001`, `act-t3-s1300`, `act-t4-s1400`), and `2/20` freeze mid-trajectory (`stall`: `act-t8-s1802`, `act-t8-s1804`). Action-chunk averaging appears to damp final gripper-open commitment when hovering above the plate.
2. **Diffusion Policy (`31.4%` overall; `157/500`)**:
   - **Strengths:** Competitive on central tabletop configurations such as `Task 0` (`27/50 = 54%`), `Task 2` (`25/50 = 50%`), and `Task 8` (`26/50 = 52%`).
   - **Failure profile:** Dominated by `approach_miss` (`13/20`, `65%`) and inaccurate bowl placement `premature_release` (`5/20`, `25%`). On elevated fixtures such as `Task 9` (`bowl on cabinet`, `2/50 = 4%`) and `Task 7` (`bowl on stove`, `8/50 = 16%`), Diffusion consistently translates directly toward the plate empty (`diffusion-t9-s1900`, `diffusion-t9-s1901`, `diffusion-t7-s1700`) rather than reaching up onto the higher surface. On `Task 5` (`ramekin`), it lifts cleanly then loses grip mid-transport (`grasp_slip` in `diffusion-t5-s1500` and `diffusion-t5-s1501`).
3. **SmolVLA (`42.0%` overall; `210/500`)**:
   - **Strengths:** Outperforms both baselines on cluttered front-mid picks `Task 6` (`34/50 = 68%`) and elevated `Task 7` stove picks (`22/50 = 44%`).
   - **Failure profile:** Exhibits sharp task-specific variance, collapsing to `2/50 (4%)` on `Task 5` (`bowl on ramekin`). Watched clips `smolvla-t5-s1500` and `smolvla-t5-s1501` catch the physical mechanism: SmolVLA reaches and grasps the bowl off the ramekin by frame `55`, then slips/flips the bowl mid-air during lateral transport toward the plate (`grasp_slip`, visible falling inverted behind the stove at frame `167`), and suffers a similar slip in `smolvla-t1-s1101`. Remaining watched errors are spatial `approach_miss` (`12/20`), rim-edge `premature_release` (`smolvla-t4-s1400`, `smolvla-t6-s1610`, `smolvla-t6-s1611`), and `2` late-grasp/unreleased `timeout_partial` episodes (`smolvla-t4-s1401`, `smolvla-t7-s1706`).
