# ADR 0001: Simulation Environment, Dependency Pins, and Determinism

## Status
Accepted (verified by Spike S1)

## Context
Understudy requires deterministic closed-loop manipulation rollouts across three policy families in simulation only.

## Decision
1. Pin Python `3.12` and `mujoco==3.8.1` (`MUJOCO_GL=egl` local GPU, `osmesa` CPU/CI).
2. Auto-write `$LIBERO_CONFIG_PATH/config.yaml` before importing LIBERO to avoid interactive prompts.
3. Re-instantiate a fresh env handle per episode seed for bit-identical resets.
