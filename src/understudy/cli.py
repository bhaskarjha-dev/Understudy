"""Command-line entrypoints for Understudy."""

from __future__ import annotations

import argparse

from understudy.guards import main as guards_main


def check_main(argv: list[str] | None = None) -> int:
    """Run repository simulation-label and hygiene guards."""
    _ = argv
    return guards_main()


def data_main(argv: list[str] | None = None) -> int:
    """Resolve pinned LIBERO dataset revision and write nested {10, 25, 50} demo manifest."""
    import json
    from pathlib import Path

    from understudy.data_pipeline import materialize_libero_manifest

    parser = argparse.ArgumentParser(prog="understudy-data")
    parser.add_argument("--config", default="configs/experiment.yaml")
    args = parser.parse_args(argv)
    manifest = materialize_libero_manifest(Path(args.config))
    print(
        f"[DATA PASS] repo={manifest['repo_id']} rev={manifest['revision'][:12]} "
        f"suite={manifest['suite']} matched={manifest['total_matched_episodes']} "
        f"budgets={sorted(int(k) for k in manifest['subsets'])}"
    )
    print(json.dumps(manifest["per_task_available_episodes"], indent=2))
    return 0


def train_main(argv: list[str] | None = None) -> int:
    """Run unified LeRobot training for ACT, Diffusion Policy, and SmolVLA."""
    from pathlib import Path

    import yaml

    from understudy.train.kaggle_runner import export_kaggle_runner
    from understudy.train.trainer import train_single_run

    parser = argparse.ArgumentParser(prog="understudy-train")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--policy", default="all")
    parser.add_argument("--budget", default="all")
    parser.add_argument("--seed", default="all")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--force", action="store_true", help="Retrain even if checkpoint exists.")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    policies = list(cfg["training"]["policies"]) if args.policy == "all" else [args.policy]
    budgets = (
        [int(b) for b in cfg["dataset"]["demo_budgets"]]
        if args.budget == "all"
        else [int(args.budget)]
    )
    seeds = [int(s) for s in cfg["training"]["seeds"]] if args.seed == "all" else [int(args.seed)]

    export_kaggle_runner()
    for pol in policies:
        for b in budgets:
            for s in seeds:
                summary = train_single_run(
                    config_path=Path(args.config),
                    policy_name=pol,
                    demo_budget=b,
                    seed=s,
                    steps_override=args.steps,
                    batch_size_override=args.batch_size,
                    skip_existing=not args.force,
                )
                print(
                    f"[TRAIN PASS] {summary['run_id']} loss={summary['training']['loss_final']} "
                    f"vram={summary['compute']['peak_vram_gb']}GB wall={summary['compute']['wall_seconds']}s",
                    flush=True,
                )
    return 0


def status_main(argv: list[str] | None = None) -> int:
    """Print live training, evaluation, and evidence status."""
    import json
    from pathlib import Path

    from understudy.status import collect_repo_status, format_status_report

    parser = argparse.ArgumentParser(prog="understudy-status")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON status.")
    args = parser.parse_args(argv)

    status = collect_repo_status(Path.cwd())
    if args.json:
        print(json.dumps(status, indent=2))
    else:
        print(format_status_report(status))
    return 0


def eval_main(argv: list[str] | None = None) -> int:
    """Run evaluation suites (curve, headline, or bridge)."""
    from pathlib import Path

    from understudy.eval.rollout import run_bridge_suite, run_curve_suite, run_headline_suite

    parser = argparse.ArgumentParser(prog="understudy-eval")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--suite", default="headline", choices=["curve", "headline", "bridge"])
    parser.add_argument("--episodes", type=int, default=None)
    args = parser.parse_args(argv)

    cfg_path = Path(args.config)
    if args.suite == "curve":
        res = run_curve_suite(cfg_path, episodes_per_cell=args.episodes)
    elif args.suite == "headline":
        res = run_headline_suite(cfg_path, episodes_per_policy=args.episodes)
    else:
        res = run_bridge_suite(cfg_path)
    print(f"[EVAL PASS] suite={args.suite} metrics={len(res.get('metrics', []))}")
    return 0


def demo_main(argv: list[str] | None = None) -> int:
    """Run offline synthetic end-to-end demo."""
    from pathlib import Path

    from understudy.demo import run_offline_demo

    _ = argv
    run_offline_demo(Path.cwd())
    return 0


def evidence_main(argv: list[str] | None = None) -> int:
    """Compile committed results into C8 evidence.json and update README.md."""
    from pathlib import Path

    from understudy.evidence import write_evidence_and_update_readme

    parser = argparse.ArgumentParser(prog="understudy-evidence")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--output", default="evidence.json")
    parser.add_argument("--readme", default="README.md")
    args = parser.parse_args(argv)
    root = Path.cwd()
    write_evidence_and_update_readme(
        root=root,
        results_dir=root / args.results_dir,
        output_path=root / args.output,
        readme_path=root / args.readme,
    )
    print(f"[EVIDENCE PASS] Wrote {args.output} and updated {args.readme}.")
    return 0
