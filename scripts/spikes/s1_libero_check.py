"""Spike S1: Verify LeRobot 0.7.0 + hf-libero 0.1.5 + MuJoCo 3.8.1 + CUDA/EGL determinism."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import lerobot
import mujoco
import numpy as np
import torch
import yaml


def ensure_libero_config() -> Path:
    """Create non-interactive LIBERO config.yaml before importing libero if missing."""
    cfg_dir = Path(os.environ.get("LIBERO_CONFIG_PATH", "~/.libero")).expanduser()
    cfg_file = cfg_dir / "config.yaml"
    if cfg_file.exists():
        return cfg_file
    spec = importlib.util.find_spec("libero")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("Could not locate installed libero package.")
    pkg_root = Path(next(iter(spec.submodule_search_locations))) / "libero"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "benchmark_root": str(pkg_root),
        "bddl_files": str(pkg_root / "bddl_files"),
        "init_states": str(pkg_root / "init_files"),
        "datasets": str(pkg_root.parent / "datasets"),
        "assets": str(pkg_root / "assets"),
    }
    cfg_file.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return cfg_file


def main() -> int:
    ensure_libero_config()
    print(f"python={sys.version.split()[0]}")
    print(f"torch={torch.__version__}, cuda_available={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"gpu={torch.cuda.get_device_name(0)}")
    print(f"mujoco={mujoco.__version__}, lerobot={lerobot.__version__}")
    print(f"MUJOCO_GL={os.environ.get('MUJOCO_GL', '<unset>')}")

    from lerobot.envs.configs import LiberoEnvConfig
    from lerobot.envs.factory import make_env

    cfg = LiberoEnvConfig(
        task="libero_spatial",
        task_ids=[0],
        observation_height=256,
        observation_width=256,
        episode_length=280,
    )

    states_by_run: list[np.ndarray] = []
    imgs_by_run: list[np.ndarray] = []
    last_canon_keys: list[str] = []

    for run_idx in range(2):
        env_dict = make_env(cfg, n_envs=1)
        suite_name = next(iter(env_dict))
        task_id = next(iter(env_dict[suite_name]))
        vec_env = env_dict[suite_name][task_id]
        try:
            obs_batch, _info = vec_env.reset(seed=42)
            last_canon_keys = sorted(obs_batch.keys())
            if run_idx == 0:
                print("vec_env.metadata:", getattr(vec_env, "metadata", {}))
                for k in last_canon_keys:
                    val = obs_batch[k]
                    if hasattr(val, "shape"):
                        print(f"  {k}: shape={val.shape} dtype={val.dtype}")

            action = np.zeros((1, 7), dtype=np.float32)
            action[0, 2] = -0.15
            obs_next, reward, terminated, truncated, step_info = vec_env.step(action)
            _ = (reward, terminated, truncated, step_info)
            states_by_run.append(np.asarray(obs_next["observation.state"][0], dtype=np.float32))
            imgs_by_run.append(np.asarray(obs_next["observation.images.image"][0], dtype=np.uint8))
        finally:
            vec_env.close()
    state_diff = float(np.max(np.abs(states_by_run[0] - states_by_run[1])))
    img_diff = int(
        np.max(np.abs(imgs_by_run[0].astype(np.int16) - imgs_by_run[1].astype(np.int16)))
    )
    assert state_diff == 0.0, f"Same-seed trajectory state diff {state_diff} != 0"
    assert img_diff == 0, f"Same-seed trajectory image diff {img_diff} != 0"

    out_dir = Path("artifacts/spikes")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "mujoco": mujoco.__version__,
        "lerobot": lerobot.__version__,
        "mujoco_gl": os.environ.get("MUJOCO_GL", "unset"),
        "canonical_keys": last_canon_keys,
        "bit_identical_2seed_state_diff": state_diff,
        "bit_identical_2seed_img_diff": img_diff,
    }
    (out_dir / "s1_libero_check.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[S1 PASS]", json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
