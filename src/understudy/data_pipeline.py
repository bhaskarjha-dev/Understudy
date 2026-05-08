"""LIBERO LeRobot dataset metadata loader and pinned {10, 25, 50} demo prefix builder."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import yaml

from understudy.envs.demo_subsets import EpisodeRecord, build_nested_prefixes, save_demo_manifest
from understudy.envs.libero_env import get_libero_suite_tasks


def _normalize_task_text(text: str) -> str:
    return " ".join(text.lower().replace("_", " ").strip().split())


def materialize_libero_manifest(config_path: Path) -> dict[str, Any]:
    """Resolve pinned dataset SHA and save stratified {10, 25, 50} nested demo manifest."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, snapshot_download
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata

    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    ds_cfg = cfg["dataset"]
    env_cfg = cfg["environment"]
    repo_id = str(ds_cfg["repo_id"])
    suite = str(env_cfg["suite"])
    budgets = [int(b) for b in ds_cfg["demo_budgets"]]
    manifest_out = Path(ds_cfg["manifest_path"])

    revision = str(ds_cfg.get("revision", "main"))
    if revision == "main":
        info = HfApi().dataset_info(repo_id)
        if info.sha is not None:
            revision = info.sha

    meta = LeRobotDatasetMetadata(repo_id=repo_id, revision=revision)
    tasks_df = meta.tasks
    ep_table = meta.episodes
    if tasks_df is None or ep_table is None:
        raise RuntimeError(f"Metadata for {repo_id}@{revision} is missing tasks or episodes.")

    suite_tasks = get_libero_suite_tasks(suite)
    norm_to_suite_id = {_normalize_task_text(desc): tid for tid, desc in suite_tasks}

    # Build mapping from dataset task_index -> suite task_id (0..9)
    ds_task_to_suite_id: dict[int, int] = {}
    task_map: dict[int, str] = {}
    for task_text, row_raw in tasks_df.iterrows():
        t_idx = int(row_raw["task_index"])
        norm = _normalize_task_text(str(task_text))
        if norm in norm_to_suite_id:
            suite_tid = norm_to_suite_id[norm]
            ds_task_to_suite_id[t_idx] = suite_tid
            task_map[suite_tid] = str(task_text)

    if len(ds_task_to_suite_id) != len(suite_tasks):
        for task_text, row_raw in tasks_df.iterrows():
            t_idx = int(row_raw["task_index"])
            if t_idx in ds_task_to_suite_id:
                continue
            norm = _normalize_task_text(str(task_text))
            for suite_tid, desc in suite_tasks:
                if suite_tid not in task_map and _normalize_task_text(desc) in norm:
                    ds_task_to_suite_id[t_idx] = suite_tid
                    task_map[suite_tid] = str(task_text)

    if not ds_task_to_suite_id:
        raise RuntimeError(f"Failed to match any {suite} tasks in {repo_id} metadata.")

    # Fetch lightweight parquet state/action/index columns (skip 1.9 GB video MP4s here)
    snapshot_dir = Path(
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            revision=revision,
            allow_patterns=["meta/*", "data/*/*.parquet"],
        )
    )

    ep_to_raw_task: dict[int, int] = {}
    for pq_path in sorted((snapshot_dir / "data").glob("*/*.parquet")):
        tbl = pq.read_table(pq_path, columns=["episode_index", "task_index"])
        ep_col = tbl.column("episode_index").to_pylist()
        task_col = tbl.column("task_index").to_pylist()
        for ep_i, t_i in zip(ep_col, task_col, strict=True):
            ep_idx_int = int(ep_i)
            if ep_idx_int not in ep_to_raw_task:
                ep_to_raw_task[ep_idx_int] = int(t_i)

    episodes: list[EpisodeRecord] = []
    per_task_counts: dict[int, int] = {tid: 0 for tid, _ in suite_tasks}
    for ep_raw in ep_table:
        row = cast(dict[str, Any], ep_raw)
        ep_idx = int(row["episode_index"])
        length = int(row["length"])
        raw_tid = ep_to_raw_task.get(ep_idx)
        matched_suite_tid = ds_task_to_suite_id.get(raw_tid) if raw_tid is not None else None
        if matched_suite_tid is not None:
            per_task_counts[matched_suite_tid] += 1
            episodes.append(
                EpisodeRecord(
                    episode_index=ep_idx,
                    task_index=matched_suite_tid,
                    task_name=task_map.get(matched_suite_tid, ""),
                    length=length,
                )
            )

    if not episodes:
        raise RuntimeError(f"Matched 0 episodes for {suite!r} after scanning data parquets.")

    subsets = build_nested_prefixes(episodes=episodes, budgets=budgets)
    manifest = save_demo_manifest(
        path=manifest_out,
        repo_id=repo_id,
        revision=revision,
        suite=suite,
        subsets=subsets,
        task_map=task_map,
    )
    manifest["per_task_available_episodes"] = {
        str(k): v for k, v in sorted(per_task_counts.items())
    }
    manifest["total_matched_episodes"] = len(episodes)
    manifest_out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
