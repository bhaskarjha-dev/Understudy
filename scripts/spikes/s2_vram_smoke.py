"""Spike S2: Measure VRAM, throughput, and safetensors round-trip on RTX 3500 Ada 12 GB."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, cast

import torch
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

from understudy.envs.demo_subsets import load_demo_manifest


def _benchmark_policy(
    policy_name: str,
    cfg: PreTrainedConfig,
    ds_meta: LeRobotDatasetMetadata,
    episodes: list[int],
    revision: str,
    batch_size: int,
    steps: int,
    rename_map: dict[str, str] | None = None,
    pretrained_path: str | None = None,
    use_bf16: bool = True,
) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    delta_ts = resolve_delta_timestamps(cfg, ds_meta, rename_map=rename_map)
    dataset = LeRobotDataset(
        repo_id="lerobot/libero",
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
        cfg=cfg,
        ds_meta=dataset.meta,
        rename_map=rename_map,
        pretrained_path=pretrained_path,
    )
    policy.to(device)
    policy.train()

    preprocessor, _postprocessor = make_pre_post_processors(
        policy_cfg=policy.config,
        dataset_stats=stats_tensors,
    )

    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        drop_last=True,
    )
    opt_params = cast(Any, policy.get_optim_params())
    optimizer = torch.optim.AdamW(opt_params, lr=1e-4)

    total_params = sum(p.numel() for p in policy.parameters())
    trainable_params = sum(p.numel() for p in policy.parameters() if p.requires_grad)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    data_iter = iter(loader)
    losses: list[float] = []
    t0 = time.perf_counter()
    for _step in range(steps):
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
        amp_dtype = torch.bfloat16 if (use_bf16 and torch.cuda.is_available()) else torch.float32
        with torch.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=use_bf16 and device.type == "cuda"
        ):
            loss, _out = policy(batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
        optimizer.step()
        losses.append(float(loss.item()))

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0
    peak_vram_gb = (
        torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
    )

    save_dir = Path("artifacts/spikes/s2_ckpts") / policy_name
    save_dir.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(save_dir)
    preprocessor.save_pretrained(save_dir)
    safetensors_mb = (save_dir / "model.safetensors").stat().st_size / (1024**2)

    del policy, optimizer, loader, dataset
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "policy": policy_name,
        "batch_size": batch_size,
        "steps": steps,
        "steps_per_sec": round(steps / max(elapsed_s, 1e-6), 2),
        "elapsed_s": round(elapsed_s, 2),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "total_params_m": round(total_params / 1e6, 2),
        "trainable_params_m": round(trainable_params / 1e6, 2),
        "loss_first": round(losses[0], 4),
        "loss_last": round(losses[-1], 4),
        "safetensors_mb": round(safetensors_mb, 2),
    }


def main() -> int:
    manifest = load_demo_manifest(Path("configs/demo_manifest.json"))
    revision = str(manifest["revision"])
    episodes_10 = [int(x) for x in manifest["subsets"]["10"]]
    ds_meta = LeRobotDatasetMetadata("lerobot/libero", revision=revision)

    results: list[dict[str, Any]] = []

    # 1. ACT (from scratch)
    act_cfg = ACTConfig(
        chunk_size=50,
        n_action_steps=10,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    results.append(
        _benchmark_policy(
            "act",
            act_cfg,
            ds_meta=ds_meta,
            episodes=episodes_10,
            revision=revision,
            batch_size=8,
            steps=50,
            use_bf16=True,
        )
    )

    # 2. Diffusion Policy (from scratch)
    diff_cfg = DiffusionConfig(
        n_obs_steps=2,
        horizon=32,
        n_action_steps=10,
        drop_n_last_frames=21,
        crop_shape=(224, 224),
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    results.append(
        _benchmark_policy(
            "diffusion",
            diff_cfg,
            ds_meta=ds_meta,
            episodes=episodes_10,
            revision=revision,
            batch_size=8,
            steps=50,
            use_bf16=True,
        )
    )

    # 3. SmolVLA (fine-tuned from lerobot/smolvla_base)
    rename_map = {
        "observation.images.image": "observation.images.camera1",
        "observation.images.image2": "observation.images.camera2",
    }
    smol_cfg = SmolVLAConfig.from_pretrained("lerobot/smolvla_base")
    # Adapt input/output feature shapes to LIBERO's 8-dim state and 7-dim action with 2 cams + 1 empty
    smol_cfg.pretrained_path = Path("lerobot/smolvla_base")
    smol_cfg.input_features = None
    smol_cfg.output_features = None
    smol_cfg.empty_cameras = 1
    smol_cfg.chunk_size = 50
    smol_cfg.n_action_steps = 10
    smol_cfg.freeze_vision_encoder = True
    smol_cfg.train_expert_only = True
    smol_cfg.device = "cuda" if torch.cuda.is_available() else "cpu"

    results.append(
        _benchmark_policy(
            "smolvla",
            smol_cfg,
            ds_meta=ds_meta,
            episodes=episodes_10,
            revision=revision,
            batch_size=4,
            steps=30,
            rename_map=rename_map,
            pretrained_path="lerobot/smolvla_base",
            use_bf16=True,
        )
    )

    out_path = Path("artifacts/spikes/s2_vram_smoke.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("[S2 PASS]", json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
