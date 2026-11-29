"""Automated repository hygiene and simulation-label CI guards."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

MAX_TRACKED_FILE_BYTES = 200 * 1024
LOCKFILES_ALLOWLIST = {"uv.lock"}
LOCAL_BOOTSTRAP_FILES = {"AGENTS.md"}

FORBIDDEN_PROSE_TOKENS = (
    "\u2014",  # em dash
    "\u2192",  # right arrow
)

FORBIDDEN_TERMS = (
    "kramak",
    "menagerie so-101",
    "ros 2 lyrical",
    "ros2 lyrical",
    "modal starter",
    "my-career",
    "contract.md",
)

IGNORED_GUARD_PREFIXES = (
    ".spec/",
    ".git/",
    ".venv",
    "artifacts/",
    "checkpoints/",
    "outputs/",
    "data/",
    "__pycache__/",
    ".pytest_cache/",
    ".ruff_cache/",
    ".pyrefly/",
)

# Files explicitly permitted to exist locally outside git tracking
LOCAL_ONLY_EXCLUDED = {"CONTRACT.md"}


def iter_project_files(root: Path) -> list[Path]:
    """Return candidate repository files via git ls-files, falling back to filesystem walk."""
    try:
        proc = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        )
        paths = [root / line.strip() for line in proc.stdout.splitlines() if line.strip()]
        return [p for p in paths if p.is_file()]
    except (subprocess.CalledProcessError, FileNotFoundError):
        results: list[Path] = []
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            rel = path.relative_to(root).as_posix()
            if any(rel.startswith(prefix) for prefix in IGNORED_GUARD_PREFIXES):
                continue
            if rel in LOCAL_ONLY_EXCLUDED:
                continue
            results.append(path)
        return results


def check_simulation_labels(root: Path) -> list[str]:
    """Ensure outward surfaces explicitly carry the 'simulation' label."""
    errors: list[str] = []
    readme = root / "README.md"
    if not readme.exists():
        errors.append("README.md is missing.")
    else:
        text = readme.read_text(encoding="utf-8")
        if "simulation" not in text.lower():
            errors.append("README.md must explicitly contain the 'simulation' scope label.")

    evidence_path = root / "evidence.json"
    if evidence_path.exists():
        payload = json.loads(evidence_path.read_text(encoding="utf-8"))
        if payload.get("simulation_only") is not True:
            errors.append("evidence.json must declare simulation_only=true.")
        for row in payload.get("rows", []):
            env = str(row.get("environment", "")).lower()
            method = str(row.get("method", "")).lower()
            if "sim" not in env and "simulation" not in method:
                errors.append(
                    f"evidence.json row {row.get('row_id')} lacks simulation environment tag."
                )

    report = root / "docs" / "report.md"
    if report.exists():
        text = report.read_text(encoding="utf-8")
        if "simulation" not in text.lower():
            errors.append("docs/report.md must explicitly contain the 'simulation' scope label.")

    return errors


def check_git_exclusions(root: Path) -> list[str]:
    """Verify private planning specs are excluded from git tracking."""
    errors: list[str] = []
    gitignore = root / ".gitignore"
    exclude = root / ".git" / "info" / "exclude"
    has_private_local = (root / ".spec").exists() or (root / "CONTRACT.md").exists()

    guard_targets: list[tuple[Path, str]] = [(gitignore, ".gitignore")]
    if has_private_local:
        guard_targets.append((exclude, ".git/info/exclude"))

    for guard_file, label in guard_targets:
        if not guard_file.exists():
            errors.append(f"{label} is missing.")
            continue
        lines = {line.strip() for line in guard_file.read_text(encoding="utf-8").splitlines()}
        if ".spec/" not in lines:
            errors.append(f"{label} must exclude .spec/.")
        if "CONTRACT.md" not in lines:
            errors.append(f"{label} must exclude CONTRACT.md.")

    try:
        proc = subprocess.run(
            ["git", "ls-files", ".spec", "CONTRACT.md"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        )
        if proc.stdout.strip():
            errors.append(f"Private files tracked in git: {proc.stdout.strip()}")
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass

    return errors


def check_hygiene_and_prose(root: Path) -> list[str]:
    """Enforce <= 200 KB file limit, forbidden dependency/prose checks, and clean docs."""
    errors: list[str] = []
    for path in iter_project_files(root):
        rel = path.relative_to(root).as_posix()
        if any(rel.startswith(prefix) for prefix in IGNORED_GUARD_PREFIXES):
            continue
        if rel in LOCAL_ONLY_EXCLUDED:
            continue

        size = path.stat().st_size
        if rel not in LOCKFILES_ALLOWLIST and size > MAX_TRACKED_FILE_BYTES:
            errors.append(f"{rel} exceeds 200 KB limit ({size} bytes).")

        if path.suffix in {".md", ".py", ".yaml", ".yml", ".toml", ".json", ".jsonl"}:
            # Allow guards.py itself and root workspace-rule AGENTS.md bootstrap
            if rel in {"src/understudy/guards.py", "tests/test_guards.py", *LOCAL_BOOTSTRAP_FILES}:
                continue
            content = path.read_text(encoding="utf-8", errors="replace")
            lower = content.lower()
            for term in FORBIDDEN_TERMS:
                if term in lower:
                    errors.append(f"{rel} contains forbidden reference: {term!r}")
            if rel in {"README.md"} or (rel.startswith("docs/") and path.suffix == ".md"):
                for token in FORBIDDEN_PROSE_TOKENS:
                    if token in content:
                        errors.append(f"{rel} contains forbidden prose character: {token!r}")
                if ".spec/" in lower:
                    errors.append(f"{rel} must not reference .spec/.")
    return errors


def run_all_guards(root: Path | None = None) -> list[str]:
    """Run all repository guards and return a list of human-readable error strings."""
    repo_root = root or Path.cwd()
    errors: list[str] = []
    errors.extend(check_git_exclusions(repo_root))
    errors.extend(check_simulation_labels(repo_root))
    errors.extend(check_hygiene_and_prose(repo_root))
    return errors


def main() -> int:
    errors = run_all_guards()
    if errors:
        for err in errors:
            print(f"[GUARD FAIL] {err}", file=sys.stderr)
        return 1
    print("[GUARD PASS] Simulation labels, git exclusions, file sizes, and hygiene checks passed.")
    return 0
