# ADR 0002: Three-Policy Training and Local 12 GB Ada / Free T4 Execution

## Status
Accepted (verified by Spike S2)

## Context
Understudy trains three policies on identical `{10, 25, 50}` LIBERO demonstration prefixes across 3 seeds (`27` checkpoints total): from-scratch ACT, from-scratch Diffusion Policy, and fine-tuned SmolVLA (~450M VLA). All runs must execute within local 12 GB VRAM (`RTX 3500 Ada`) and free-tier `Kaggle 2x T4` / `Colab T4` budgets at zero out-of-pocket spend.

## Decision
1. **Model configurations and VRAM envelopes (verified in Spike S2 on `RTX 3500 Ada 12 GB`, `bf16`):**
   - **ACT (from scratch):** `ACTConfig(chunk_size=50, n_action_steps=10)`, `51.57M` trainable params, `batch_size=8` (`1.227 GB` peak VRAM, `7.83 steps/s`), `safetensors` size `196.94 MB`. Supports `batch_size=16-32` comfortably.
   - **Diffusion Policy (from scratch):** `DiffusionConfig(n_obs_steps=2, horizon=32, n_action_steps=10, crop_shape=(224, 224))`, `277.94M` trainable params, `batch_size=8` (`5.241 GB` peak VRAM, `5.25 steps/s`), `safetensors` size `1060.37 MB`.
   - **SmolVLA (fine-tuned from `lerobot/smolvla_base`):** `450.05M` total params (`99.88M` trainable action-expert params with `freeze_vision_encoder=True`, `train_expert_only=True`, `empty_cameras=1`, `chunk_size=50`, `n_action_steps=10`), `rename_map={"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}`, `batch_size=4` (`2.339 GB` peak VRAM, `3.72 steps/s`), `safetensors` size `864.71 MB`. Scales cleanly to `batch_size=8-16` on 12 GB Ada (`bf16`) and `fp16` + `GradScaler` on T4.
2. **Task conditioning boundary:**
   - Unmodified LeRobot `0.7.0` `ACTConfig` and `DiffusionConfig` consume visual observations and 8-dim proprioception without natural language tokens, whereas `SmolVLAConfig` encodes the task instruction via its VLM backbone. Keeping `ACT` and `Diffusion Policy` faithful to their standard from-scratch architectures measures the genuine sample-efficiency gap against a language-conditioned VLA across the 10-task `libero_spatial` suite.
3. **Artifact storage and git hygiene:**
   - All checkpoints (`model.safetensors`) stay in git-ignored `checkpoints/` locally and archive on Hugging Face Hub; git tracks only lightweight JSON training summaries in `results/train/*/summary.json`.

## Revisit Triggers
- If `Diffusion Policy` or `SmolVLA` batch scaling approaches `11 GB` on 16 GB T4 `fp16`, enable `gradient_checkpointing=True` / `PeftConfig(method_type="LORA", r=16, lora_alpha=32)` and log precision in `summary.json`.
