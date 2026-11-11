"""LeRobot 0.7.0 PolicyAdapter wrappers for ACT, Diffusion Policy, and SmolVLA."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import numpy as np
import torch

from understudy.policies.base import PolicyObservation


class LeRobotPolicyAdapter:
    """Wraps any saved LeRobot 0.7.0 checkpoint behind the uniform PolicyAdapter protocol."""

    def __init__(
        self,
        policy_name: str,
        checkpoint_dir: Path,
        device: str | None = None,
        n_action_steps: int | None = None,
    ) -> None:
        from lerobot.policies.factory import make_policy, make_pre_post_processors

        self._name = policy_name
        self._checkpoint_dir = Path(checkpoint_dir)
        resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._device = torch.device(resolved_device)

        from lerobot.configs.policies import PreTrainedConfig

        cfg = PreTrainedConfig.from_pretrained(str(self._checkpoint_dir))
        cfg.device = resolved_device
        if n_action_steps is not None and hasattr(cfg, "n_action_steps"):
            cfg.n_action_steps = n_action_steps  # type: ignore[attr-defined]

        # Build preprocessor/postprocessor from saved checkpoint configs
        self._preprocessor, self._postprocessor = make_pre_post_processors(
            policy_cfg=cfg,
            pretrained_path=self._checkpoint_dir,
            preprocessor_overrides={"device_processor": {"device": resolved_device}},
        )

        # Infer env_cfg-free policy loading via saved config.json + model.safetensors
        from lerobot.policies.factory import get_policy_class

        policy_cls = get_policy_class(cfg.type)
        self._policy = policy_cls.from_pretrained(
            pretrained_name_or_path=str(self._checkpoint_dir),
            config=cfg,
        )
        self._policy.to(self._device)
        self._policy.eval()
        self._rename_map: dict[str, str] = {}
        if policy_name == "smolvla":
            self._rename_map = {
                "observation.images.image": "observation.images.camera1",
                "observation.images.image2": "observation.images.camera2",
            }
        _ = make_policy  # keep factory reference available

    @property
    def policy_name(self) -> str:
        return self._name

    def reset(self, seed: int) -> None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        self._policy.reset()
        self._preprocessor.reset()
        self._postprocessor.reset()

    def _obs_to_batch(self, obs: PolicyObservation) -> dict[str, Any]:
        def _img_to_chw_float(img: np.ndarray) -> torch.Tensor:
            t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).to(dtype=torch.float32)
            return (t / 255.0).contiguous()

        batch: dict[str, Any] = {
            "observation.state": torch.from_numpy(
                np.ascontiguousarray(obs.state, dtype=np.float32)
            ).reshape(-1),
            "observation.images.image": _img_to_chw_float(obs.image_main),
            "observation.images.image2": _img_to_chw_float(obs.image_wrist),
            "task": obs.task_instruction,
        }
        if self._rename_map:
            for src, dst in self._rename_map.items():
                if src in batch:
                    batch[dst] = batch.pop(src)
        return batch

    @torch.no_grad()
    def act(self, obs: PolicyObservation) -> np.ndarray:
        raw_batch = self._obs_to_batch(obs)
        processed = self._preprocessor(raw_batch)
        action_tensor = self._policy.select_action(processed)
        post_out = self._postprocessor(cast(torch.Tensor, action_tensor))
        arr = post_out.detach().cpu().numpy().reshape(-1).astype(np.float32)
        return np.clip(arr[:7], -1.0, 1.0).astype(np.float32)

    def close(self) -> None:
        del self._policy
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
