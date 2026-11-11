"""Unified LeRobot 0.7.0 trainer for ACT, Diffusion Policy, and fine-tuned SmolVLA."""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import yaml

from understudy.envs.demo_subsets import load_demo_manifest
from understudy.status import inspect_training_cell, sha256_file


@dataclass(frozen=True)
class TrainRunConfig:
    """Hyperparameters and hardware configuration for one (policy, budget, seed) training run."""

    policy: str
    demo_budget: int
    seed: int
    steps: int
    batch_size: int
    lr: float
    mixed_precision: str
    hardware_profile: str
    n_action_steps: int = 10


DEFAULT_TRAIN_RECIPES: dict[str, dict[str, Any]] = {
    "act": {
        "steps_by_budget": {10: 1500, 25: 2500, 50: 3500},
        "batch_size": 16,
        "lr": 1e-4,
        "chunk_size": 50,
        "n_action_steps": 10,
    },
    "diffusion": {
        "steps_by_budget": {10: 1500, 25: 2500, 50: 3500},
        "batch_size": 16,
        "lr": 1e-4,
        "n_obs_steps": 2,
        "horizon": 32,
        "n_action_steps": 10,
        "drop_n_last_frames": 21,
        "crop_shape": (224, 224),
        "noise_scheduler_type": "DDIM",
        "num_inference_steps": 16,
    },
    "smolvla": {
        "steps_by_budget": {10: 1200, 25: 2000, 50: 3000},
        "batch_size": 8,
        "lr": 1e-4,
        "chunk_size": 50,
        "n_action_steps": 10,
    },
}


def _set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _detect_hardware_profile(prices_cfg: dict[str, Any]) -> tuple[str, str, str]:
    """Return (profile_key, gpu_name, default_precision)."""
    if not torch.cuda.is_available():
        return "local_cpu_osmesa", "CPU", "no"
    name = torch.cuda.get_device_name(0)
    lower = name.lower()
    if "t4" in lower:
        profile = "kaggle_2x_t4_free" if torch.cuda.device_count() >= 2 else "colab_t4_free"
        return profile, name, "fp16"
    if "ada" in lower or "3500" in lower:
        return "rtx_3500_ada_local", name, "bf16"
    _ = prices_cfg
    return "rtx_3500_ada_local", name, "bf16"


def train_single_run(
    config_path: Path,
    policy_name: str,
    demo_budget: int,
    seed: int,
    steps_override: int | None = None,
    batch_size_override: int | None = None,
    checkpoint_root: Path = Path("checkpoints"),
    results_root: Path = Path("results/train"),
    prices_path: Path = Path("configs/prices.yaml"),
    skip_existing: bool = True,
) -> dict[str, Any]:
    """Train one (policy, demo_budget, seed) cell and persist safetensors + summary JSON."""
    if skip_existing:
        cell = inspect_training_cell(
            policy=policy_name,
            demo_budget=demo_budget,
            seed=seed,
            checkpoint_root=checkpoint_root,
            results_root=results_root,
        )
        if cell.state == "done":
            summary_path = results_root / cell.run_id / "summary.json"
            print(f"[TRAIN SKIP] {cell.run_id} already verified on disk.", flush=True)
            return json.loads(summary_path.read_text(encoding="utf-8"))

    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
    from lerobot.datasets.factory import resolve_delta_timestamps
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
    from lerobot.policies.factory import make_policy, make_pre_post_processors
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.processor.rename_processor import rename_batch_keys
    from lerobot.utils.constants import IMAGENET_STATS

    if policy_name not in DEFAULT_TRAIN_RECIPES:
        raise ValueError(f"Unsupported policy {policy_name!r}")

    exp_cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    prices_cfg = yaml.safe_load(prices_path.read_text(encoding="utf-8"))
    manifest = load_demo_manifest(Path(exp_cfg["dataset"]["manifest_path"]))
    repo_id = str(manifest["repo_id"])
    revision = str(manifest["revision"])
    episodes = [int(ep) for ep in manifest["subsets"][str(demo_budget)]]

    recipe = DEFAULT_TRAIN_RECIPES[policy_name]
    steps = steps_override or int(recipe["steps_by_budget"][demo_budget])
    batch_size = batch_size_override or int(recipe["batch_size"])
    lr = float(recipe["lr"])

    profile_key, gpu_name, precision = _detect_hardware_profile(prices_cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _set_deterministic_seed(seed)

    ds_meta = LeRobotDatasetMetadata(repo_id=repo_id, revision=revision)
    rename_map: dict[str, str] = {}
    pretrained_path: str | None = None
    policy_cfg: PreTrainedConfig

    if policy_name == "act":
        policy_cfg = ACTConfig(
            chunk_size=int(recipe["chunk_size"]),
            n_action_steps=int(recipe["n_action_steps"]),
            device=device.type,
        )
    elif policy_name == "diffusion":
        policy_cfg = DiffusionConfig(
            n_obs_steps=int(recipe["n_obs_steps"]),
            horizon=int(recipe["horizon"]),
            n_action_steps=int(recipe["n_action_steps"]),
            drop_n_last_frames=int(recipe["drop_n_last_frames"]),
            crop_shape=tuple(recipe["crop_shape"]),
            noise_scheduler_type=str(recipe["noise_scheduler_type"]),
            num_inference_steps=int(recipe["num_inference_steps"]),
            device=device.type,
        )
    else:
        rename_map = dict(exp_cfg["training"]["smolvla_rename_map"])
        base_model = str(exp_cfg["training"]["smolvla_base_model"])
        smol_cfg = SmolVLAConfig.from_pretrained(base_model)
        smol_cfg.pretrained_path = Path(base_model)
        smol_cfg.input_features = None
        smol_cfg.output_features = None
        smol_cfg.empty_cameras = int(exp_cfg["training"]["smolvla_empty_cameras"])
        smol_cfg.chunk_size = int(recipe["chunk_size"])
        smol_cfg.n_action_steps = int(recipe["n_action_steps"])
        smol_cfg.freeze_vision_encoder = True
        smol_cfg.train_expert_only = True
        smol_cfg.device = device.type
        policy_cfg = smol_cfg
        pretrained_path = base_model

    delta_ts = resolve_delta_timestamps(policy_cfg, ds_meta, rename_map=rename_map or None)
    dataset = LeRobotDataset(
        repo_id=repo_id,
        episodes=episodes,
        delta_timestamps=delta_ts,
        revision=revision,
        video_backend="pyav",
        return_uint8=True,
    )
    raw_stats = dataset.meta.stats or {}
    stats_tensors: dict[str, dict[str, torch.Tensor]] = {
        k: {sk: torch.as_tensor(sv, dtype=torch.float32) for sk, sv in v.items()}
        for k, v in raw_stats.items()
    }
    for key in dataset.meta.camera_keys:
        if key not in dataset.meta.depth_keys:
            stats_tensors.setdefault(key, {})
            for s_name, s_val in IMAGENET_STATS.items():
                stats_tensors[key][s_name] = torch.tensor(s_val, dtype=torch.float32)

    policy = make_policy(
        cfg=policy_cfg,
        ds_meta=dataset.meta,
        rename_map=rename_map or None,
        pretrained_path=pretrained_path,
    )
    policy.to(device)
    policy.train()

    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy.config,
        dataset_stats=stats_tensors,
    )

    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=min(batch_size, len(dataset)),
        shuffle=True,
        num_workers=4,
        persistent_workers=True,
        prefetch_factor=4,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )
    optimizer = torch.optim.AdamW(cast(Any, policy.get_optim_params()), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(steps, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=(precision == "fp16" and device.type == "cuda"))

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    data_iter = iter(loader)
    losses: list[float] = []

    for step_idx in range(steps):
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch = next(data_iter)

        for cam_key in dataset.meta.camera_keys:
            if cam_key in batch and batch[cam_key].dtype == torch.uint8:
                batch[cam_key] = batch[cam_key].to(dtype=torch.float32) / 255.0
        if rename_map:
            batch = rename_batch_keys(batch, rename_map)
        batch = preprocessor(batch)

        optimizer.zero_grad(set_to_none=True)
        amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
        use_amp = precision in {"bf16", "fp16"} and device.type == "cuda"
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            loss, _out = policy(batch)

        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
            optimizer.step()
        scheduler.step()
        loss_val = float(loss.item())
        losses.append(loss_val)
        if (step_idx + 1) % 250 == 0 or step_idx + 1 == steps:
            print(
                f"[{policy_name}-d{demo_budget}-s{seed}] step {step_idx + 1}/{steps} loss={loss_val:.4f}",
                flush=True,
            )

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    gpu_hours = wall_s / 3600.0
    peak_vram_gb = (
        torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
    )

    run_id = f"{policy_name}-d{demo_budget}-s{seed}"
    ckpt_dir = checkpoint_root / run_id
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(ckpt_dir)
    preprocessor.save_pretrained(ckpt_dir)
    postprocessor.save_pretrained(ckpt_dir)
    ckpt_sha = sha256_file(ckpt_dir / "model.safetensors")

    profile_cfg = prices_cfg["hardware_profiles"][profile_key]
    out_of_pocket_inr = gpu_hours * float(profile_cfg["out_of_pocket_inr_per_hour"])
    ref_list_inr = (
        gpu_hours
        * float(profile_cfg["reference_cloud_equivalent_usd_per_hour"])
        * float(prices_cfg["usd_to_inr"])
    )

    run_cfg = TrainRunConfig(
        policy=policy_name,
        demo_budget=demo_budget,
        seed=seed,
        steps=steps,
        batch_size=batch_size,
        lr=lr,
        mixed_precision=precision,
        hardware_profile=profile_key,
        n_action_steps=int(recipe["n_action_steps"]),
    )
    summary: dict[str, Any] = {
        "schema_version": "1.0.0",
        "simulation_only": True,
        "run_id": run_id,
        "config": asdict(run_cfg),
        "dataset": {
            "repo_id": repo_id,
            "revision": revision,
            "suite": str(manifest["suite"]),
            "manifest_sha256": str(manifest["sha256"]),
            "num_episodes": len(episodes),
            "num_frames": len(dataset),
        },
        "training": {
            "total_params": sum(p.numel() for p in policy.parameters()),
            "trainable_params": sum(p.numel() for p in policy.parameters() if p.requires_grad),
            "loss_initial": round(losses[0], 5),
            "loss_final": round(float(np.mean(losses[-min(50, len(losses)) :])), 5),
            "steps_per_sec": round(steps / max(wall_s, 1e-6), 3),
        },
        "checkpoint": {
            "path": ckpt_dir.as_posix(),
            "model_safetensors_sha256": ckpt_sha,
        },
        "compute": {
            "hardware_profile": profile_key,
            "gpu_model": gpu_name,
            "gpu_hours": round(gpu_hours, 6),
            "wall_seconds": round(wall_s, 2),
            "peak_vram_gb": round(peak_vram_gb, 3),
            "out_of_pocket_inr": round(out_of_pocket_inr, 4),
            "reference_list_inr": round(ref_list_inr, 4),
            "price_table_date": str(prices_cfg["price_table_date"]),
        },
        "timestamp": datetime.now(UTC).isoformat(),
    }

    summary_dir = results_root / run_id
    summary_dir.mkdir(parents=True, exist_ok=True)
    (summary_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    del policy, optimizer, loader, dataset
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary
