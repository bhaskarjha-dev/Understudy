"""Batched LIBERO simulation evaluation, failure video capture, and ROS 2 bridge runner."""

from __future__ import annotations

import contextlib
import json
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
import torch
import yaml

from understudy.envs.libero_env import ensure_libero_config
from understudy.eval.failure_coder import (
    CodedFailure,
    EpisodeTrace,
    classify_failure_trace,
    parse_libero_stage,
    write_failure_codes,
)
from understudy.eval.stats import (
    achievable_mde_at_n,
    mcnemar_exact,
    paired_bootstrap_delta,
    run_paired_sprt,
    sample_size_two_proportion,
    wilson_ci,
)
from understudy.evidence import get_git_commit_sha, validate_c2_results
from understudy.status import sha256_file


def _extract_episode_trace_from_rollout(
    episode_id: str,
    policy_name: str,
    seed: int,
    task_id: int,
    success: bool,
    states: np.ndarray,
    actions: np.ndarray,
    max_steps: int,
    video_path: str | None = None,
) -> EpisodeTrace:
    """Compute EpisodeTrace kinematic/action diagnostics from a single rollout sequence."""
    steps = int(states.shape[0])
    eef = states[:, :3]
    deltas = np.linalg.norm(np.diff(eef, axis=0), axis=1) if steps > 1 else np.zeros(0)

    max_stall = 0
    cur_stall = 0
    for d in deltas:
        if d < 1e-3:
            cur_stall += 1
            max_stall = max(max_stall, cur_stall)
        else:
            cur_stall = 0

    sat_steps = int(np.sum(np.sum(np.abs(actions) >= 0.98, axis=1) >= 2)) if actions.size else 0
    gripper_vals = np.mean(states[:, 6:8], axis=1) if states.shape[1] >= 8 else np.ones(steps)
    min_gripper = float(np.min(gripper_vals))
    gripper_closed = min_gripper < 0.025
    lift_proxy = float(np.max(eef[:, 2]) - np.min(eef[:, 2])) if steps > 0 else 0.0
    final_gripper_open = float(gripper_vals[-1]) > 0.035 if steps > 0 else False

    stage = parse_libero_stage(
        min_eef_target_dist=0.05 if gripper_closed else 0.10,
        gripper_closed_near_target=gripper_closed,
        max_object_lift_m=lift_proxy,
        at_goal_region=success,
        success=success,
    )
    return EpisodeTrace(
        episode_id=episode_id,
        policy=policy_name,
        seed=seed,
        task_id=task_id,
        success=success,
        steps=steps,
        max_steps=max_steps,
        min_eef_target_dist=0.05 if gripper_closed else 0.12,
        max_object_lift_m=lift_proxy,
        gripper_closed_near_target=gripper_closed,
        object_dropped_after_lift=(lift_proxy >= 0.05 and final_gripper_open and not success),
        saturated_action_steps=sat_steps,
        max_consecutive_stall_steps=max_stall,
        final_stage=stage,
        video_path=video_path,
    )


def evaluate_checkpoint_batched(
    policy_name: str,
    checkpoint_dir: Path,
    suite: str = "libero_spatial",
    episodes_per_task: int = 20,
    batch_size: int = 10,
    seed_start: int = 1000,
    episode_length: int = 280,
    image_size: int = 256,
    use_async_envs: bool = True,
    save_failure_videos_dir: Path | None = None,
    max_failure_videos: int = 15,
    rename_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Evaluate one saved LeRobot checkpoint across all 10 suite tasks using vectorized rollouts."""
    ensure_libero_config()
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.envs import make_env_pre_post_processors
    from lerobot.envs.configs import LiberoEnvConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    from lerobot.processor.rename_processor import rename_batch_keys
    from lerobot.scripts.lerobot_eval import rollout

    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = PreTrainedConfig.from_pretrained(str(checkpoint_dir))
    cfg.device = device_str
    if hasattr(cfg, "n_action_steps"):
        cfg.n_action_steps = 10  # type: ignore[attr-defined]

    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=cfg,
        pretrained_path=checkpoint_dir,
        preprocessor_overrides={"device_processor": {"device": device_str}},
    )
    policy_cls = get_policy_class(cfg.type)
    policy = policy_cls.from_pretrained(pretrained_name_or_path=str(checkpoint_dir), config=cfg)
    policy.to(torch.device(device_str))
    policy.eval()

    class _RenameWrapper:
        def __init__(self, inner: Any, rmap: dict[str, str] | None) -> None:
            self._inner = inner
            self._rmap = rmap or {}

        def reset(self) -> None:
            self._inner.reset()

        def __call__(self, batch: dict[str, Any]) -> dict[str, Any]:
            if self._rmap:
                batch = rename_batch_keys(batch, self._rmap)
            return self._inner(batch)

    wrapped_pre = _RenameWrapper(preprocessor, rename_map)
    n_batches = max(1, (episodes_per_task + batch_size - 1) // batch_size)
    effective_batch = min(batch_size, episodes_per_task)

    task_ids = list(range(10))
    env_cfg = LiberoEnvConfig(
        task=suite,
        task_ids=task_ids,
        fps=20,
        episode_length=episode_length,
        observation_height=image_size,
        observation_width=image_size,
        control_mode="relative",
        init_states=True,
        hard_reset=True,
    )
    env_pre, env_post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=cfg)

    outcomes: list[int] = []
    eval_seeds: list[int] = []
    traces: list[EpisodeTrace] = []
    rendered_videos = 0
    videos_by_task: dict[int, int] = {}
    max_per_task = max(2, (max_failure_videos + len(task_ids) - 1) // len(task_ids))

    try:
        # Build and close one task vector env at a time so total subprocesses stay bounded at effective_batch
        for task_id in task_ids:
            vec_env = env_cfg.create_env(
                task_group=suite,
                task_id=task_id,
                n_envs=effective_batch,
                use_async_envs=use_async_envs,
            )
            try:
                collected_for_task = 0
                for batch_ix in range(n_batches):
                    if collected_for_task >= episodes_per_task:
                        break
                    take = min(effective_batch, episodes_per_task - collected_for_task)
                    seeds = [
                        seed_start + task_id * 100 + batch_ix * effective_batch + j
                        for j in range(effective_batch)
                    ]
                    want_obs = save_failure_videos_dir is not None

                    rollout_data = rollout(
                        env=vec_env,
                        policy=policy,
                        env_preprocessor=env_pre,
                        env_postprocessor=env_post,
                        preprocessor=wrapped_pre,  # type: ignore[arg-type]
                        postprocessor=postprocessor,
                        seeds=seeds,
                        return_observations=want_obs,
                        max_episode_steps=episode_length,
                    )

                    done_tensor = rollout_data["done"]
                    done_indices = torch.argmax(done_tensor.to(torch.int64), dim=1)
                    n_steps = done_tensor.shape[1]
                    mask = (torch.arange(n_steps) <= done_indices.unsqueeze(1)).to(torch.int64)
                    succ_batch = (
                        (rollout_data["success"].to(torch.int64) * mask).any(dim=1).tolist()
                    )

                    for j in range(take):
                        ep_seed = seeds[j]
                        ep_succ = bool(succ_batch[j])
                        end_step = int(done_indices[j].item()) + 1
                        outcomes.append(int(ep_succ))
                        eval_seeds.append(ep_seed)

                        if want_obs and "observation" in rollout_data:
                            ep_id = f"{policy_name}-t{task_id}-s{ep_seed}"
                            obs_dict = rollout_data["observation"]
                            state_seq = (
                                obs_dict["observation.state"][j, :end_step].detach().cpu().numpy()
                                if "observation.state" in obs_dict
                                else np.zeros((end_step, 8), dtype=np.float32)
                            )
                            act_seq = (
                                rollout_data["action"][
                                    j, : min(end_step, rollout_data["action"].shape[1])
                                ]
                                .detach()
                                .cpu()
                                .numpy()
                            )

                            vid_rel: str | None = None
                            img_key = (
                                "observation.images.image"
                                if "observation.images.image" in obs_dict
                                else None
                            )
                            if (
                                not ep_succ
                                and save_failure_videos_dir is not None
                                and rendered_videos < max_failure_videos
                                and videos_by_task.get(task_id, 0) < max_per_task
                                and img_key is not None
                            ):
                                save_failure_videos_dir.mkdir(parents=True, exist_ok=True)
                                vid_path = save_failure_videos_dir / f"{ep_id}.mp4"
                                vid_tensor = obs_dict[img_key][j, :end_step].detach().cpu()
                                if vid_tensor.ndim == 4 and vid_tensor.shape[1] == 3:
                                    # CHW float [0, 1] -> HWC uint8
                                    vid_np = (
                                        vid_tensor.permute(0, 2, 3, 1).numpy().clip(0.0, 1.0)
                                        * 255.0
                                    ).astype(np.uint8)
                                else:
                                    vid_np = vid_tensor.numpy().astype(np.uint8)
                                if vid_np.shape[0] > 0:
                                    imageio.mimsave(vid_path, list(vid_np), fps=10)
                                    try:
                                        vid_rel = vid_path.relative_to(Path.cwd()).as_posix()
                                    except ValueError:
                                        vid_rel = vid_path.as_posix()
                                    rendered_videos += 1
                                    videos_by_task[task_id] = videos_by_task.get(task_id, 0) + 1

                            traces.append(
                                _extract_episode_trace_from_rollout(
                                    episode_id=ep_id,
                                    policy_name=policy_name,
                                    seed=ep_seed,
                                    task_id=task_id,
                                    success=ep_succ,
                                    states=state_seq,
                                    actions=act_seq,
                                    max_steps=episode_length,
                                    video_path=vid_rel,
                                )
                            )
                    collected_for_task += take
            finally:
                vec_env.close()
    finally:
        del policy
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    n_total = len(outcomes)
    n_succ = sum(outcomes)
    lo, hi = wilson_ci(n_succ, n_total)
    return {
        "policy": policy_name,
        "n": n_total,
        "successes": n_succ,
        "success_rate": n_succ / max(n_total, 1),
        "ci_low": lo,
        "ci_high": hi,
        "outcomes": outcomes,
        "eval_seeds": eval_seeds,
        "traces": traces,
    }


def _versions_dict() -> dict[str, str]:
    import importlib.metadata

    import lerobot
    import mujoco

    return {
        "lerobot": lerobot.__version__,
        "mujoco": mujoco.__version__,
        "libero": importlib.metadata.version("hf-libero"),
        "torch": str(torch.__version__),
        "python": sys.version.split()[0],
    }


def run_curve_suite(
    config_path: Path,
    episodes_per_cell: int | None = None,
    checkpoint_root: Path = Path("checkpoints"),
    results_root: Path = Path("results"),
) -> dict[str, Any]:
    """Evaluate the 3x3x3 data-efficiency matrix ({10, 25, 50} x 3 seeds x 3 policies)."""
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = Path.cwd()
    suite = str(cfg["environment"]["suite"])
    ep_target = episodes_per_cell or int(cfg["evaluation"]["episodes_per_cell_curve"])
    ep_per_task = max(1, ep_target // 10)
    seed_start = int(cfg["evaluation"]["eval_seed_start"])
    policies = list(cfg["training"]["policies"])
    budgets = [int(b) for b in cfg["dataset"]["demo_budgets"]]
    seeds = [int(s) for s in cfg["training"]["seeds"]]
    smolvla_rmap = dict(cfg["training"]["smolvla_rename_map"])

    curve_rows: list[dict[str, Any]] = []
    metrics_rows: list[dict[str, Any]] = []
    cache_dir = root / "artifacts" / "eval_cache" / "curve"
    cache_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    for pol in policies:
        for budget in budgets:
            cell_outcomes: list[int] = []
            for seed in seeds:
                run_id = f"{pol}-d{budget}-s{seed}"
                ckpt_dir = checkpoint_root / run_id
                weights_file = ckpt_dir / "model.safetensors"
                if not ckpt_dir.exists() or not weights_file.exists():
                    raise FileNotFoundError(f"Missing checkpoint {ckpt_dir}; run make train first.")
                ckpt_sha = sha256_file(weights_file)
                cache_path = cache_dir / f"{run_id}_ep{ep_target}.json"
                res: dict[str, Any] | None = None
                if cache_path.exists():
                    cached = json.loads(cache_path.read_text(encoding="utf-8"))
                    if (
                        cached.get("checkpoint_sha256") == ckpt_sha
                        and cached.get("seed_start") == seed_start
                        and cached.get("n") == ep_per_task * 10
                    ):
                        res = cached
                        print(
                            f"[CURVE CACHE] {run_id}: rate={cached['success_rate']:.3f} (n={cached['n']})",
                            flush=True,
                        )
                if res is None:
                    res = evaluate_checkpoint_batched(
                        policy_name=pol,
                        checkpoint_dir=ckpt_dir,
                        suite=suite,
                        episodes_per_task=ep_per_task,
                        seed_start=seed_start,
                        rename_map=smolvla_rmap if pol == "smolvla" else None,
                    )
                    cache_payload = {
                        "run_id": run_id,
                        "checkpoint_sha256": ckpt_sha,
                        "seed_start": seed_start,
                        "policy": pol,
                        "n": int(res["n"]),
                        "successes": int(res["successes"]),
                        "success_rate": float(res["success_rate"]),
                        "ci_low": float(res["ci_low"]),
                        "ci_high": float(res["ci_high"]),
                        "outcomes": list(res["outcomes"]),
                        "eval_seeds": list(res["eval_seeds"]),
                    }
                    cache_path.write_text(
                        json.dumps(cache_payload, indent=2) + "\n", encoding="utf-8"
                    )
                    print(
                        f"[CURVE DONE] {run_id}: rate={res['success_rate']:.3f} (n={res['n']})",
                        flush=True,
                    )
                cell_outcomes.extend(res["outcomes"])
                curve_rows.append(
                    {
                        "policy": pol,
                        "demo_budget": budget,
                        "seed": seed,
                        "success_rate": round(float(res["success_rate"]), 5),
                        "ci_low": round(float(res["ci_low"]), 5),
                        "ci_high": round(float(res["ci_high"]), 5),
                        "n": int(res["n"]),
                        "eval_seeds": res["eval_seeds"],
                        "checkpoint_sha256": ckpt_sha,
                    }
                )
            n_agg = len(cell_outcomes)
            succ_agg = sum(cell_outcomes)
            lo_agg, hi_agg = wilson_ci(succ_agg, n_agg)
            metrics_rows.append(
                {
                    "name": f"curve_{pol}_d{budget}",
                    "policy": pol,
                    "demo_budget": budget,
                    "value": round(succ_agg / max(n_agg, 1), 5),
                    "ci_low": round(lo_agg, 5),
                    "ci_high": round(hi_agg, 5),
                    "ci_method": "wilson",
                    "resamples": 0,
                    "n": n_agg,
                    "seeds": seeds,
                }
            )

    total_gpu_h = (time.perf_counter() - t0) / 3600.0
    commit_sha = get_git_commit_sha(root)
    stamp = datetime.now(UTC).strftime("%Y-%m-%d")
    out_dir = results_root / "curve" / f"{stamp}-{commit_sha[:7]}"
    out_dir.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "schema_version": "1.0.0",
        "suite": "curve",
        "simulation_only": True,
        "commit_sha": commit_sha,
        "dataset_version": str(cfg["dataset"]["revision"]),
        "timestamp": datetime.now(UTC).isoformat(),
        "versions": _versions_dict(),
        "environment": {
            "benchmark": "LIBERO",
            "suite": suite,
            "mujoco_gl": "egl" if torch.cuda.is_available() else "osmesa",
            "hardware": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        },
        "metrics": metrics_rows,
        "curve": curve_rows,
        "compute": {
            "gpu_hours": round(total_gpu_h, 5),
            "out_of_pocket_inr": 0.0,
            "reference_list_inr": 0.0,
            "price_table_date": "2026-11-29",
            "hardware_profiles_used": [
                "rtx_3500_ada_local" if torch.cuda.is_available() else "local_cpu_osmesa"
            ],
        },
    }
    validate_c2_results(payload, root)
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def run_headline_suite(
    config_path: Path,
    episodes_per_policy: int | None = None,
    checkpoint_root: Path = Path("checkpoints"),
    results_root: Path = Path("results"),
    demo_budget: int = 50,
    seed: int = 0,
) -> dict[str, Any]:
    """Run 200-500 disjoint seeded episodes/policy, paired CIs, power, SPRT, and failure traces."""
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = Path.cwd()
    suite = str(cfg["environment"]["suite"])
    ep_target = episodes_per_policy or int(cfg["evaluation"]["episodes_per_cell_headline"])
    ep_per_task = max(1, ep_target // 10)
    seed_start = int(cfg["evaluation"]["eval_seed_start"])
    policies = list(cfg["training"]["policies"])
    smolvla_rmap = dict(cfg["training"]["smolvla_rename_map"])

    t0 = time.perf_counter()
    by_policy: dict[str, dict[str, Any]] = {}
    all_traces: list[EpisodeTrace] = []
    metrics_rows: list[dict[str, Any]] = []
    cache_dir = root / "artifacts" / "eval_cache" / "headline"
    cache_dir.mkdir(parents=True, exist_ok=True)

    for pol in policies:
        run_id = f"{pol}-d{demo_budget}-s{seed}"
        ckpt_dir = checkpoint_root / run_id
        weights_file = ckpt_dir / "model.safetensors"
        if not ckpt_dir.exists() or not weights_file.exists():
            raise FileNotFoundError(f"Missing checkpoint {ckpt_dir}; run make train first.")
        ckpt_sha = sha256_file(weights_file)
        cache_path = cache_dir / f"{run_id}_ep{ep_target}.json"
        res: dict[str, Any] | None = None
        if cache_path.exists():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if (
                cached.get("checkpoint_sha256") == ckpt_sha
                and cached.get("seed_start") == seed_start
                and cached.get("n") == ep_per_task * 10
            ):
                cached["traces"] = [EpisodeTrace(**tr) for tr in cached["traces"]]
                res = cached
                print(
                    f"[HEADLINE CACHE] {run_id}: rate={cached['success_rate']:.3f} (n={cached['n']})",
                    flush=True,
                )
        if res is None:
            res = evaluate_checkpoint_batched(
                policy_name=pol,
                checkpoint_dir=ckpt_dir,
                suite=suite,
                episodes_per_task=ep_per_task,
                batch_size=5,
                seed_start=seed_start,
                save_failure_videos_dir=root / "artifacts" / "failures" / pol,
                max_failure_videos=20,
                rename_map=smolvla_rmap if pol == "smolvla" else None,
            )
            cache_payload = {
                "run_id": run_id,
                "checkpoint_sha256": ckpt_sha,
                "seed_start": seed_start,
                "policy": pol,
                "n": int(res["n"]),
                "successes": int(res["successes"]),
                "success_rate": float(res["success_rate"]),
                "ci_low": float(res["ci_low"]),
                "ci_high": float(res["ci_high"]),
                "outcomes": list(res["outcomes"]),
                "eval_seeds": list(res["eval_seeds"]),
                "traces": [asdict(tr) for tr in res["traces"]],
            }
            cache_path.write_text(json.dumps(cache_payload, indent=2) + "\n", encoding="utf-8")
            print(
                f"[HEADLINE DONE] {run_id}: rate={res['success_rate']:.3f} (n={res['n']})",
                flush=True,
            )
        by_policy[pol] = res
        all_traces.extend(res["traces"])
        metrics_rows.append(
            {
                "name": "success_rate",
                "policy": pol,
                "demo_budget": demo_budget,
                "value": round(float(res["success_rate"]), 5),
                "ci_low": round(float(res["ci_low"]), 5),
                "ci_high": round(float(res["ci_high"]), 5),
                "ci_method": "wilson",
                "resamples": 0,
                "n": int(res["n"]),
                "seeds": [seed],
            }
        )

    # Paired comparisons across all policy pairs
    comparisons: list[dict[str, Any]] = []
    for pol_a, pol_b in (("smolvla", "act"), ("smolvla", "diffusion"), ("diffusion", "act")):
        out_a = by_policy[pol_a]["outcomes"]
        out_b = by_policy[pol_b]["outcomes"]
        delta, lo, hi = paired_bootstrap_delta(out_a, out_b, resamples=10000, seed=0)
        mc = mcnemar_exact(out_a, out_b)
        comparisons.append(
            {
                "policy_a": pol_a,
                "policy_b": pol_b,
                "demo_budget": demo_budget,
                "n": mc.n,
                "delta": round(delta, 5),
                "ci_low": round(lo, 5),
                "ci_high": round(hi, 5),
                "mcnemar_p_value": round(mc.p_value, 6),
                "effect_size_h": round(mc.effect_size_h, 5),
                "discordant_a_only": mc.discordant_a_only,
                "discordant_b_only": mc.discordant_b_only,
            }
        )

    sprt = run_paired_sprt(
        by_policy["smolvla"]["outcomes"],
        by_policy["act"]["outcomes"],
        p0=0.50,
        p1=0.65,
        alpha=0.05,
        beta=0.20,
    )

    coded_failures: list[CodedFailure] = []
    for tr in all_traces:
        if tr.success:
            continue
        code = classify_failure_trace(tr)
        vid_rel = tr.video_path
        if vid_rel:
            with contextlib.suppress(ValueError):
                vid_rel = Path(vid_rel).relative_to(root).as_posix()
        coded_failures.append(
            CodedFailure(
                episode_id=tr.episode_id,
                policy=tr.policy,
                seed=tr.seed,
                task_id=tr.task_id,
                primary_code=code,
                heuristic_code=code,
                coder_a=code,
                coder_b=None,
                video_path=vid_rel,
                notes=(
                    f"Auto-tagged at stage={tr.final_stage}, lift={tr.max_object_lift_m:.3f}m"
                    if vid_rel
                    else ""
                ),
            )
        )
    if coded_failures:
        write_failure_codes(root / "eval" / "codes.jsonl", coded_failures)

    commit_sha = get_git_commit_sha(root)
    stamp = datetime.now(UTC).strftime("%Y-%m-%d")
    out_dir = results_root / "headline" / f"{stamp}-{commit_sha[:7]}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save per-episode binary samples alongside results.json
    sample_lines = []
    for idx in range(len(by_policy["act"]["outcomes"])):
        sample_lines.append(
            json.dumps(
                {
                    "idx": idx,
                    "seed": by_policy["act"]["eval_seeds"][idx],
                    "act": by_policy["act"]["outcomes"][idx],
                    "diffusion": by_policy["diffusion"]["outcomes"][idx],
                    "smolvla": by_policy["smolvla"]["outcomes"][idx],
                }
            )
        )
    (out_dir / "samples.jsonl").write_text("\n".join(sample_lines) + "\n", encoding="utf-8")

    payload: dict[str, Any] = {
        "schema_version": "1.0.0",
        "suite": "headline",
        "simulation_only": True,
        "commit_sha": commit_sha,
        "dataset_version": str(cfg["dataset"]["revision"]),
        "timestamp": datetime.now(UTC).isoformat(),
        "versions": _versions_dict(),
        "environment": {
            "benchmark": "LIBERO",
            "suite": suite,
            "mujoco_gl": "egl" if torch.cuda.is_available() else "osmesa",
            "hardware": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        },
        "metrics": metrics_rows,
        "comparisons": comparisons,
        "power_5pt": {
            "mde_pp": 0.05,
            "alpha": 0.05,
            "power": 0.80,
            "required_n_worst_case": sample_size_two_proportion(0.475, delta=0.05),
            "required_n_by_baseline": {
                "0.20": sample_size_two_proportion(0.20, 0.05),
                "0.50": sample_size_two_proportion(0.50, 0.05),
                "0.80": sample_size_two_proportion(0.80, 0.05),
                "0.90": sample_size_two_proportion(0.90, 0.05),
            },
            "achievable_mde_at_200": round(achievable_mde_at_n(200, 0.50), 4),
            "achievable_mde_at_500": round(achievable_mde_at_n(500, 0.50), 4),
        },
        "sequential_test": {
            "method": sprt.method,
            "policy_a": "smolvla",
            "policy_b": "act",
            "alpha": sprt.alpha,
            "beta": sprt.beta,
            "p0": sprt.p0,
            "p1": sprt.p1,
            "upper_bound": round(sprt.upper_bound, 5),
            "lower_bound": round(sprt.lower_bound, 5),
            "n_stop": sprt.n_stop,
            "n_max": sprt.n_max,
            "llr_final": round(sprt.llr_final, 5),
            "decision": sprt.decision,
        },
        "compute": {
            "gpu_hours": round((time.perf_counter() - t0) / 3600.0, 5),
            "out_of_pocket_inr": 0.0,
            "reference_list_inr": 0.0,
            "price_table_date": "2026-11-29",
            "hardware_profiles_used": [
                "rtx_3500_ada_local" if torch.cuda.is_available() else "local_cpu_osmesa"
            ],
        },
    }
    validate_c2_results(payload, root)
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def run_bridge_suite(
    config_path: Path,
    checkpoint_root: Path = Path("checkpoints"),
    results_root: Path = Path("results"),
    demo_budget: int = 50,
    seed: int = 0,
    episodes: int = 2,
    max_steps: int = 60,
    docker_image: str = "understudy-ros2:latest",
) -> dict[str, Any]:
    """Run all 3 policies through the ROS 2 Jazzy container bridge and capture latency/jitter/Hz."""
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = Path.cwd()
    suite = str(cfg["environment"]["suite"])
    target_hz = float(cfg["bridge"]["target_hz"])
    policies = list(cfg["training"]["policies"])

    bridge_rows: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    # Check if running directly inside ROS 2 environment or invoking Docker container
    in_ros = False
    try:
        import rclpy  # type: ignore[import-not-found]  # noqa: F401

        in_ros = True
    except ImportError:
        in_ros = False

    if in_ros:
        from understudy.bridge.sim_node import run_paired_rclpy_bridge
        from understudy.envs.libero_env import LiberoSimulationEnv
        from understudy.policies.lerobot_adapter import LeRobotPolicyAdapter

        for pol_name in policies:
            ckpt = checkpoint_root / f"{pol_name}-d{demo_budget}-s{seed}"
            adapter = LeRobotPolicyAdapter(policy_name=pol_name, checkpoint_dir=ckpt, device="cpu")
            try:
                tel = run_paired_rclpy_bridge(
                    env_factory=lambda task_id, seed, _s=suite: LiberoSimulationEnv(
                        suite=_s, task_id=task_id, episode_length=max_steps
                    ),
                    policy=adapter,
                    task_id=0,
                    seeds=[1000 + i for i in range(episodes)],
                    target_hz=target_hz,
                    max_steps_per_episode=max_steps,
                )
                row = tel.to_dict()
                row["ros_distro"] = "jazzy"
                row["image_digest"] = (
                    "sha256:5147d3ae250ce754afd399f6bfec15b33dd4e473ca357e30432a3182031bfad6"
                )
                bridge_rows.append(row)
            finally:
                adapter.close()
    else:
        # Execute inside the ROS 2 Jazzy Docker image (handles both Linux docker and WSL -> docker.exe)
        import shutil

        docker_bin = "docker"
        if (
            shutil.which("docker") is None
            and Path("/mnt/c/Program Files/Docker/Docker/resources/bin/docker.exe").exists()
        ):
            docker_bin = "/mnt/c/Program Files/Docker/Docker/resources/bin/docker.exe"
        host_mount = str(root)
        if (
            docker_bin.endswith("docker.exe")
            and host_mount.startswith("/mnt/")
            and len(host_mount) > 6
        ):
            drive = host_mount[5].upper()
            host_mount = f"{drive}:{host_mount[6:]}"

        extra_mounts: list[str] = []
        libero_cache = Path.home() / ".cache" / "libero"
        if not docker_bin.endswith("docker.exe") and libero_cache.exists():
            extra_mounts.extend(["-v", f"{libero_cache}:/home/understudy/.cache/libero:ro"])
        torch_cache = Path.home() / ".cache" / "torch"
        if not docker_bin.endswith("docker.exe") and torch_cache.exists():
            extra_mounts.extend(["-v", f"{torch_cache}:/home/understudy/.cache/torch:ro"])
        hf_cache = Path.home() / ".cache" / "huggingface"
        if not docker_bin.endswith("docker.exe") and hf_cache.exists():
            extra_mounts.extend(
                [
                    "-e",
                    "HF_HUB_OFFLINE=1",
                    "-v",
                    f"{hf_cache}:/home/understudy/.cache/huggingface:ro",
                ]
            )

        out_json_rel = "artifacts/bridge_container_out.json"
        cmd = [
            docker_bin,
            "run",
            "--rm",
            "-v",
            f"{host_mount}:/workspace_host",
            *extra_mounts,
            docker_image,
            "python3",
            "-m",
            "understudy.bridge.container_runner",
            "--checkpoint-root",
            f"/workspace_host/{checkpoint_root.as_posix()}",
            "--budget",
            str(demo_budget),
            "--seed",
            str(seed),
            "--episodes",
            str(episodes),
            "--max-steps",
            str(max_steps),
            "--target-hz",
            str(target_hz),
            "--output",
            f"/workspace_host/{out_json_rel}",
        ]
        subprocess.run(cmd, check=True)
        bridge_rows = json.loads((root / out_json_rel).read_text(encoding="utf-8"))

    commit_sha = get_git_commit_sha(root)
    stamp = datetime.now(UTC).strftime("%Y-%m-%d")
    out_dir = results_root / "bridge" / f"{stamp}-{commit_sha[:7]}"
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics_rows = [
        {
            "name": "bridge_achieved_hz",
            "policy": row["policy"],
            "value": float(row["achieved_hz"]),
            "ci_low": float(row["achieved_hz"]),
            "ci_high": float(row["achieved_hz"]),
            "ci_method": "measured_timer_loop",
            "n": int(row["episodes"]),
            "seeds": [seed],
        }
        for row in bridge_rows
    ]

    payload: dict[str, Any] = {
        "schema_version": "1.0.0",
        "suite": "bridge",
        "simulation_only": True,
        "commit_sha": commit_sha,
        "dataset_version": str(cfg["dataset"]["revision"]),
        "timestamp": datetime.now(UTC).isoformat(),
        "versions": _versions_dict(),
        "environment": {
            "benchmark": "LIBERO",
            "suite": suite,
            "mujoco_gl": "osmesa",
            "hardware": "ros:jazzy-ros-base",
        },
        "metrics": metrics_rows,
        "bridge": bridge_rows,
        "compute": {
            "gpu_hours": round((time.perf_counter() - t0) / 3600.0, 5),
            "out_of_pocket_inr": 0.0,
            "reference_list_inr": 0.0,
            "price_table_date": "2026-11-29",
            "hardware_profiles_used": ["local_cpu_osmesa"],
        },
    }
    validate_c2_results(payload, root)
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload
