"""Tests for C2/C8 contract validation, evidence compilation, and offline demo."""

from __future__ import annotations

import json
from pathlib import Path

from understudy.demo import run_offline_demo
from understudy.evidence import (
    compile_evidence,
    update_readme_evidence_table,
    validate_c2_results,
    validate_c8_evidence,
)


def test_offline_demo_passes_and_validates_c2_schema() -> None:
    root = Path(__file__).resolve().parents[1]
    res = run_offline_demo(root)
    validate_c2_results(res, root)
    assert res["simulation_only"] is True
    assert len(res["bridge"]) == 3


def test_evidence_compilation_and_readme_update(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    # Prepare isolated copy of contracts and README
    (tmp_path / "contracts").mkdir()
    for name in ("c2_results.schema.json", "c8_evidence.schema.json"):
        (tmp_path / "contracts" / name).write_text(
            (root / "contracts" / name).read_text(encoding="utf-8"),
            encoding="utf-8",
        )
    readme = tmp_path / "README.md"
    readme.write_text(
        (root / "README.md").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    # Write a valid headline results file into tmp_path/results/headline/2026-11-29-abc/results.json
    demo_res = run_offline_demo(root)
    demo_res["suite"] = "headline"
    out_dir = tmp_path / "results" / "headline" / "2026-11-29-abc1234"
    out_dir.mkdir(parents=True)
    (out_dir / "results.json").write_text(json.dumps(demo_res), encoding="utf-8")

    ev = compile_evidence(tmp_path, results_dir=tmp_path / "results")
    validate_c8_evidence(ev, tmp_path)
    update_readme_evidence_table(readme, ev)
    updated_text = readme.read_text(encoding="utf-8")
    assert "understudy-eval-200" in updated_text
    assert "2026-11-29-abc1234" in updated_text
