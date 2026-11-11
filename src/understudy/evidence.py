"""C2/C8 contract validation, evidence compilation, and README evidence table rendering."""

from __future__ import annotations

import json
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import jsonschema

from understudy.guards import run_all_guards

EVIDENCE_START_MARKER = "<!-- EVIDENCE_TABLE_START -->"
EVIDENCE_END_MARKER = "<!-- EVIDENCE_TABLE_END -->"


def get_git_commit_sha(root: Path) -> str:
    """Return full HEAD commit SHA or fallback placeholder before initial commit."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        )
        sha = proc.stdout.strip()
        if len(sha) >= 7:
            return sha
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass
    return "0000000uncommitted"


def validate_c2_results(payload: dict[str, Any], root: Path) -> None:
    """Validate a C2 results dictionary against contracts/c2_results.schema.json."""
    schema_path = root / "contracts" / "c2_results.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    jsonschema.validate(instance=payload, schema=schema)


def validate_c8_evidence(payload: dict[str, Any], root: Path) -> None:
    """Validate a C8 evidence dictionary against contracts/c8_evidence.schema.json."""
    schema_path = root / "contracts" / "c8_evidence.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    jsonschema.validate(instance=payload, schema=schema)


def find_latest_result(results_dir: Path, suite: str) -> tuple[Path, dict[str, Any]] | None:
    """Return the latest committed results.json under results/<suite>/."""
    suite_dir = results_dir / suite
    if not suite_dir.exists():
        return None
    candidates = sorted(suite_dir.glob("*/results.json"), reverse=True)
    if not candidates:
        direct = suite_dir / "results.json"
        if direct.exists():
            candidates = [direct]
    for candidate in candidates:
        data = json.loads(candidate.read_text(encoding="utf-8"))
        return candidate, data
    return None


def _pending_row(
    row_id: str,
    claim: str,
    kind: str,
    metric: str,
    n: str,
    method: str,
    command: str,
    environment: str,
) -> dict[str, Any]:
    return {
        "row_id": row_id,
        "claim": claim,
        "kind": kind,
        "metric": metric,
        "value": None,
        "interval": None,
        "n": n,
        "method": method,
        "verifiability": "V1",
        "command": command,
        "reproduction_minutes": 0.0,
        "reproduction_inr": 0.0,
        "date": "-",
        "commit": "-",
        "environment": environment,
        "results_path": None,
    }


def _count_failure_codes(root: Path) -> tuple[int, dict[str, int]] | None:
    codes_path = root / "eval" / "codes.jsonl"
    if not codes_path.exists():
        return None
    counts: dict[str, int] = {}
    total = 0
    for line in codes_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        code = str(rec.get("primary_code", "unknown"))
        counts[code] = counts.get(code, 0) + 1
        total += 1
    return (total, counts) if total > 0 else None


def compile_evidence(
    root: Path,
    results_dir: Path | None = None,
    repository: str = "https://github.com/bhaskarjha-dev/understudy",
) -> dict[str, Any]:
    """Compile committed results/ files and eval/codes.jsonl into a C8 evidence payload."""
    res_dir = results_dir or (root / "results")
    commit_sha = get_git_commit_sha(root)
    rows: list[dict[str, Any]] = []

    curve_found = find_latest_result(res_dir, "curve")
    if curve_found is not None:
        c_path, c_data = curve_found
        validate_c2_results(c_data, root)
        curve_cells = c_data.get("curve", [])
        by_policy: dict[str, list[float]] = {}
        for cell in curve_cells:
            by_policy.setdefault(str(cell["policy"]), []).append(float(cell["success_rate"]))
        summary_val = "; ".join(
            f"{pol}={sum(vals) / len(vals):.3f}" for pol, vals in sorted(by_policy.items())
        )
        rows.append(
            {
                "row_id": "understudy-curve",
                "claim": "ACT, Diffusion Policy, SmolVLA data-efficiency curve (10, 25, 50 demos x 3 seeds)",
                "kind": "comparison",
                "metric": "Mean success rate across {10, 25, 50} demos",
                "value": summary_val or "0.000",
                "interval": "per-cell Wilson 95% CI in results",
                "n": f"{len(curve_cells)} cells",
                "method": "LIBERO via LeRobot 0.7.0 (simulation)",
                "verifiability": "V1",
                "command": "make eval SUITE=curve",
                "reproduction_minutes": round(float(c_data["compute"]["gpu_hours"]) * 60.0, 2),
                "reproduction_inr": float(c_data["compute"]["out_of_pocket_inr"]),
                "date": str(c_data["timestamp"])[:10],
                "commit": str(c_data["commit_sha"])[:12],
                "environment": f"MuJoCo {c_data['versions']['mujoco']} (simulation)",
                "results_path": c_path.relative_to(root).as_posix(),
            }
        )
    else:
        rows.append(
            _pending_row(
                row_id="understudy-curve",
                claim="ACT, Diffusion Policy, SmolVLA data-efficiency curve (10, 25, 50 demos x 3 seeds)",
                kind="comparison",
                metric="Success rate at 10, 25, 50 demos",
                n="3 seeds/cell",
                method="LIBERO via LeRobot 0.7.0 (simulation)",
                command="make eval SUITE=curve",
                environment="MuJoCo 3.8.1 (simulation)",
            )
        )

    headline_found = find_latest_result(res_dir, "headline")
    if headline_found is not None:
        h_path, h_data = headline_found
        validate_c2_results(h_data, root)
        metrics = h_data.get("metrics", [])
        val_str = "; ".join(
            f"{m.get('policy', m['name'])}={m['value']:.3f} [{m['ci_low']:.3f}, {m['ci_high']:.3f}]"
            for m in metrics
        )
        n_val = metrics[0]["n"] if metrics else 0
        rows.append(
            {
                "row_id": "understudy-eval-200",
                "claim": "200-500 seeded episodes/cell + paired CIs and McNemar comparisons",
                "kind": "comparison",
                "metric": "Success rate [Wilson 95% CI], paired bootstrap delta & McNemar",
                "value": val_str,
                "interval": "Wilson 95% CI + paired bootstrap",
                "n": str(n_val),
                "method": "Disjoint LIBERO seeds (simulation)",
                "verifiability": "V1",
                "command": "make eval SUITE=headline",
                "reproduction_minutes": round(float(h_data["compute"]["gpu_hours"]) * 60.0, 2),
                "reproduction_inr": float(h_data["compute"]["out_of_pocket_inr"]),
                "date": str(h_data["timestamp"])[:10],
                "commit": str(h_data["commit_sha"])[:12],
                "environment": f"MuJoCo {h_data['versions']['mujoco']} (simulation)",
                "results_path": h_path.relative_to(root).as_posix(),
            }
        )

        pwr = h_data.get("power_5pt", {})
        sprt = h_data.get("sequential_test", {})
        rows.append(
            {
                "row_id": "understudy-power-seq",
                "claim": "5-pt sample-size derivation & sequential probability ratio test (SPRT)",
                "kind": "other",
                "metric": "Worst-case N for 5-pt MDE & Wald SPRT stop",
                "value": f"N_5pt={pwr.get('required_n_worst_case')}/arm; SPRT={sprt.get('decision')} @ n={sprt.get('n_stop')}",
                "interval": f"alpha={sprt.get('alpha')}, beta={sprt.get('beta')}",
                "n": f"n_stop={sprt.get('n_stop')}",
                "method": "Exact two-proportion power + paired Wald SPRT (simulation)",
                "verifiability": "V1",
                "command": "make evidence",
                "reproduction_minutes": 1.0,
                "reproduction_inr": 0.0,
                "date": str(h_data["timestamp"])[:10],
                "commit": str(h_data["commit_sha"])[:12],
                "environment": "CPU (simulation)",
                "results_path": h_path.relative_to(root).as_posix(),
            }
        )
    else:
        rows.append(
            _pending_row(
                row_id="understudy-eval-200",
                claim="200-500 seeded episodes/cell + paired CIs and McNemar comparisons",
                kind="comparison",
                metric="Success rate [Wilson 95% CI], paired delta & McNemar",
                n="200-500",
                method="Disjoint LIBERO seeds (simulation)",
                command="make eval SUITE=headline",
                environment="MuJoCo 3.8.1 (simulation)",
            )
        )
        rows.append(
            _pending_row(
                row_id="understudy-power-seq",
                claim="5-pt sample-size derivation & sequential probability ratio test (SPRT)",
                kind="other",
                metric="Required N for 5-pt MDE + SPRT boundary",
                n="SPRT",
                method="Exact power formula + sequential run (simulation)",
                command="make evidence",
                environment="CPU (simulation)",
            )
        )

    failure_summary = _count_failure_codes(root)
    if failure_summary is not None:
        total_fail, counts = failure_summary
        top_modes = ", ".join(
            f"{k}={v}" for k, v in sorted(counts.items(), key=lambda x: -x[1])[:4]
        )
        rows.append(
            {
                "row_id": "understudy-failures",
                "claim": "Watched roll-out failure analysis across failed episodes",
                "kind": "count",
                "metric": "Failure taxonomy counts & reviewed clips",
                "value": f"{total_fail} coded ({top_modes})",
                "interval": "Double-coded kappa in docs/failure-analysis.md",
                "n": str(total_fail),
                "method": "Watched roll-outs + trace classification (simulation)",
                "verifiability": "V1",
                "command": "make evidence",
                "reproduction_minutes": 5.0,
                "reproduction_inr": 0.0,
                "date": datetime.now(UTC).strftime("%Y-%m-%d"),
                "commit": commit_sha[:12],
                "environment": "LIBERO MuJoCo (simulation)",
                "results_path": "eval/codes.jsonl",
            }
        )
    else:
        rows.append(
            _pending_row(
                row_id="understudy-failures",
                claim="Watched roll-out failure analysis across failed episodes",
                kind="count",
                metric="Failure taxonomy counts & reviewed clips",
                n="Failures",
                method="Watched roll-outs + trace classification (simulation)",
                command="make evidence",
                environment="LIBERO MuJoCo (simulation)",
            )
        )

    bridge_found = find_latest_result(res_dir, "bridge")
    if bridge_found is not None:
        b_path, b_data = bridge_found
        validate_c2_results(b_data, root)
        bridge_rows = b_data.get("bridge", [])
        val_str = "; ".join(
            f"{b['policy']}: p95={b['latency_p95_ms']:.2f}ms, jit={b['jitter_ms']:.2f}ms, {b['achieved_hz']:.2f}Hz"
            for b in bridge_rows
        )
        rows.append(
            {
                "row_id": "understudy-ros2-rate",
                "claim": "ROS 2 Jazzy node latency, jitter & achieved control Hz",
                "kind": "latency",
                "metric": "p50/p95/p99 latency (ms), jitter (ms), actual Hz, lockstep parity",
                "value": val_str,
                "interval": "p50/p95/p99 percentiles in results",
                "n": f"{len(bridge_rows)} policies",
                "method": "ROS 2 Jazzy Docker (rclpy, simulation)",
                "verifiability": "V1",
                "command": "make eval SUITE=bridge",
                "reproduction_minutes": 3.0,
                "reproduction_inr": float(b_data["compute"]["out_of_pocket_inr"]),
                "date": str(b_data["timestamp"])[:10],
                "commit": str(b_data["commit_sha"])[:12],
                "environment": "ros:jazzy-ros-base (simulation)",
                "results_path": b_path.relative_to(root).as_posix(),
            }
        )
    else:
        rows.append(
            _pending_row(
                row_id="understudy-ros2-rate",
                claim="ROS 2 Jazzy node latency, jitter & achieved control Hz",
                kind="latency",
                metric="p50/p95/p99 latency (ms), jitter (ms), actual Hz, lockstep parity",
                n="3 policies",
                method="ROS 2 Jazzy Docker (rclpy, simulation)",
                command="make eval SUITE=bridge",
                environment="ros:jazzy-ros-base (simulation)",
            )
        )

    payload: dict[str, Any] = {
        "schema_version": "1.0.0",
        "project": "understudy",
        "repository": repository,
        "simulation_only": True,
        "generated_at": datetime.now(UTC).isoformat(),
        "commit_sha": commit_sha,
        "ci_run_url": None,
        "rows": rows,
    }
    validate_c8_evidence(payload, root)
    return payload


def render_evidence_markdown_table(evidence: dict[str, Any]) -> str:
    """Render C8 evidence rows as a GitHub-flavored Markdown table."""
    lines = [
        "| Row ID | Claim | Metric | Value [95% CI] | n | Method | Command | Date | Commit | Environment | Results |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in evidence["rows"]:
        val = row["value"] if row["value"] is not None else "Pending run"
        ci = f" ({row['interval']})" if row["interval"] and row["value"] is not None else ""
        res_path = row["results_path"]
        res_link = f"[{res_path}]({res_path})" if res_path else "-"
        lines.append(
            f"| `{row['row_id']}` | {row['claim']} | {row['metric']} | {val}{ci} | {row['n']} | "
            f"{row['method']} | `{row['command']}` | {row['date']} | {row['commit']} | {row['environment']} | {res_link} |"
        )
    return "\n".join(lines)


def update_readme_evidence_table(readme_path: Path, evidence: dict[str, Any]) -> None:
    """Replace the evidence table inside README.md between markers."""
    text = readme_path.read_text(encoding="utf-8")
    table_md = render_evidence_markdown_table(evidence)
    pattern = re.compile(
        re.escape(EVIDENCE_START_MARKER) + r".*?" + re.escape(EVIDENCE_END_MARKER),
        flags=re.DOTALL,
    )
    replacement = f"{EVIDENCE_START_MARKER}\n{table_md}\n{EVIDENCE_END_MARKER}"
    if not pattern.search(text):
        raise ValueError(
            f"Could not find {EVIDENCE_START_MARKER}..{EVIDENCE_END_MARKER} in {readme_path}"
        )
    updated = pattern.sub(replacement, text, count=1)
    readme_path.write_text(updated, encoding="utf-8")


def write_evidence_and_update_readme(
    root: Path,
    results_dir: Path,
    output_path: Path,
    readme_path: Path,
) -> dict[str, Any]:
    """Compile evidence.json, update README.md, and verify repository guards."""
    evidence = compile_evidence(root=root, results_dir=results_dir)
    output_path.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    update_readme_evidence_table(readme_path=readme_path, evidence=evidence)
    errors = run_all_guards(root)
    if errors:
        raise RuntimeError("Guard check failed after generating evidence: " + "; ".join(errors))
    return evidence
