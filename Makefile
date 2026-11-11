SHELL := /bin/bash
.ONESHELL:
.SHELLFLAGS := -eu -o pipefail -c

UV ?= uv
SUITE ?= headline
POLICY ?= all
BUDGET ?= all
SEED ?= all
MUJOCO_GL ?= $(shell if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then echo egl; else echo osmesa; fi)
# When running in WSL2 against /mnt/* (9P drvfs), keep the Linux venv on native ext4 for fast hardlinks
ifeq ($(findstring /mnt/,$(CURDIR)),/mnt/)
export UV_PROJECT_ENVIRONMENT ?= $(HOME)/.venvs/understudy
endif

.PHONY: setup check test data train eval demo evidence status clean

setup:
	$(UV) lock
	$(UV) sync --locked --all-groups
	@echo "Environment synced. Detected MUJOCO_GL=$(MUJOCO_GL)"

status:
	$(UV) run understudy-status

check:
	$(UV) lock --check
	$(UV) run ruff check .
	$(UV) run ruff format --check .
	$(UV) run pyrefly check
	$(UV) run understudy-check
	$(UV) run pytest -q
	@if command -v gitleaks >/dev/null 2>&1; then gitleaks detect --no-git --source . --verbose=false; fi

test:
	$(UV) run pytest -q

data:
	$(UV) run understudy-data --config configs/experiment.yaml

train:
	$(UV) run understudy-train --config configs/experiment.yaml --policy $(POLICY) --budget $(BUDGET) --seed $(SEED)

eval:
	MUJOCO_GL=$(MUJOCO_GL) $(UV) run understudy-eval --config configs/experiment.yaml --suite $(SUITE)

demo:
	$(UV) run understudy-demo

evidence:
	$(UV) run understudy-evidence --results-dir results --output evidence.json --readme README.md
