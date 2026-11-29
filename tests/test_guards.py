"""Tests for repository simulation-label, exclusion, and prose hygiene guards."""

from __future__ import annotations

from pathlib import Path

from understudy.guards import check_git_exclusions, check_simulation_labels, run_all_guards


def test_repo_guards_pass_on_workspace_root() -> None:
    root = Path(__file__).resolve().parents[1]
    errors = run_all_guards(root)
    assert errors == [], f"Unexpected guard errors: {errors}"


def test_simulation_label_missing_is_rejected(tmp_path: Path) -> None:
    (tmp_path / ".gitignore").write_text(".spec/\nCONTRACT.md\n", encoding="utf-8")
    (tmp_path / ".git" / "info").mkdir(parents=True)
    (tmp_path / ".git" / "info" / "exclude").write_text(".spec/\nCONTRACT.md\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# Demo\nReal arm benchmark.\n", encoding="utf-8")
    errors = check_simulation_labels(tmp_path)
    assert errors
    assert any("simulation" in err.lower() for err in errors)


def test_git_exclusions_require_spec_and_contract(tmp_path: Path) -> None:
    (tmp_path / ".gitignore").write_text(".venv/\n", encoding="utf-8")
    (tmp_path / ".spec").mkdir()
    (tmp_path / ".git" / "info").mkdir(parents=True)
    (tmp_path / ".git" / "info" / "exclude").write_text(".spec/\n", encoding="utf-8")
    errors = check_git_exclusions(tmp_path)
    assert len(errors) == 3


def test_git_exclusions_allow_clean_clone_without_private_files(tmp_path: Path) -> None:
    (tmp_path / ".gitignore").write_text(".spec/\nCONTRACT.md\n", encoding="utf-8")
    (tmp_path / ".git" / "info").mkdir(parents=True)
    (tmp_path / ".git" / "info" / "exclude").write_text(
        "# default empty exclude\n", encoding="utf-8"
    )
    assert check_git_exclusions(tmp_path) == []
