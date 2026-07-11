# Watched-Rollout Failure Analysis Codebook

Every failed evaluation episode in `results/headline/` is eligible for watched-rollout failure inspection (`eval/codes.jsonl`). Automated kinematic/telemetry rules assign candidate pre-tags, which are confirmed or overridden by inspecting rendered rollout MP4 clips alongside end-effector and gripper telemetry.

## Failure Codes (Mutually Exclusive Primary Code + Optional Secondary Tags)

| Code | Operational Definition | Telemetry Pre-Tag Heuristic | Watched Video Verification Cue |
|---|---|---|---|
| `approach_miss` | End-effector fails to align over or reach the target object within grasp tolerance. | Minimum EEF-to-target distance stays above threshold (`> 0.08 m`) or gripper never closes near target. | Arm hovers off-axis, collides beside object, or misses target bowl/handle spatially. |
| `grasp_slip` | Gripper closes on target object, briefly moves or contacts it, then loses hold during grasp/lift. | Gripper closes (`gripper_qpos` transitions closed) with object displacement, followed by object drop prior to lift completion. | Fingers pinch edge/rim of bowl or object slips out of jaws on lift initiation. |
| `premature_release` | Robot successfully lifts/transports object, then opens gripper before reaching goal zone. | Object achieves lifted height (`delta_z > 0.05 m`), then gripper opens while EEF is outside goal region. | Object dropped mid-air or beside plate rim rather than seated inside target plate. |
| `orientation_error` | Arm reaches target vicinity with wrong wrist roll/pitch/yaw, causing collision or failed insertion/grasp. | Position distance `< 0.08 m` while angular/orientation drift or tilted wrist prevents stable grasp/placement. | Gripper approaches sideways/inverted or collides with surrounding bowl/table rim. |
| `stall` | Policy outputs near-zero motion or oscillatory micro-steps without progressing across sub-stages. | Rolling window EEF displacement `< 0.01 m` over `>= 40` consecutive steps while not at goal. | Arm freezes mid-trajectory or dithers in place until horizon timeout. |
| `joint_limit_saturation` | Policy outputs saturated delta actions or drives joint positions against kinematic limits. | Action norm saturated (`>= 0.98` on `>= 2` axes for `>= 20` steps) or joint limit contact triggered. | Arm presses into table, self-limit, or workspace boundary repeatedly. |
| `timeout_partial` | Clean progress toward goal without catastrophic error, but horizon expires just before completion. | Monotonic progress through grasp and transport sub-stages (`stage >= transport`), horizon reached without drop. | Object arrives over target plate as step 280 terminates episode. |

## Double-Coding & Reliability Protocol

- **Double-coded calibration subset:** `30` failed rollout clips sampled across `ACT`, `Diffusion Policy`, and `SmolVLA` are coded independently across two passes/raters (`coder_a` and `coder_b`) with blind policy identity.
- **Agreement metric:** Unweighted Cohen's kappa (`eval.failure_coder.cohens_kappa`) across the 7 primary failure codes, reported with discrepancy resolution notes in `docs/failure-analysis.md`.
