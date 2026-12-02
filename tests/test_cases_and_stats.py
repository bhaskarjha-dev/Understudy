"""Tests covering eval/cases.jsonl invariants, statistical math, and property checks."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from understudy.bridge.messages import (
    CommandWatchdog,
    clamp_action,
    image_array_to_ros,
    ros_to_image_array,
    ros_to_state_array,
    state_array_to_ros,
)
from understudy.envs.demo_subsets import (
    EpisodeRecord,
    build_nested_prefixes,
    verify_nested_prefixes,
)
from understudy.eval.failure_coder import (
    CodedFailure,
    EpisodeTrace,
    classify_failure_trace,
    cohens_kappa,
    load_failure_codes,
    parse_libero_stage,
    write_failure_codes,
)
from understudy.eval.stats import (
    achievable_mde_at_n,
    mcnemar_exact,
    paired_bootstrap_delta,
    run_bernoulli_sprt,
    run_paired_sprt,
    sample_size_two_proportion,
    wilson_ci,
)


def test_eval_cases_jsonl_has_at_least_30_passing_cases() -> None:
    cases_path = Path(__file__).resolve().parents[1] / "eval" / "cases.jsonl"
    lines = [
        line.strip() for line in cases_path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    assert len(lines) >= 30

    for line in lines:
        case = json.loads(line)
        kind = case["kind"]
        inp = case["input"]
        exp = case["expected"]

        if kind == "wilson_ci":
            lo, hi = wilson_ci(**inp)
            if "low" in exp:
                assert abs(lo - exp["low"]) < 1e-9
            if "high" in exp:
                assert abs(hi - exp["high"]) < 1e-9
            if "low_gt" in exp:
                assert lo > exp["low_gt"]
            if "high_lt" in exp:
                assert hi < exp["high_lt"]
        elif kind == "power_5pt":
            req = sample_size_two_proportion(**inp)
            assert exp["min_n"] <= req <= exp["max_n"]
        elif kind == "mde_at_n":
            mde = achievable_mde_at_n(**inp)
            assert exp["min_mde"] <= mde <= exp["max_mde"]
        elif kind == "mcnemar":
            res = mcnemar_exact(inp["a"], inp["b"])
            if "p_lt" in exp:
                assert res.p_value < exp["p_lt"]
            if "p_exact" in exp:
                assert abs(res.p_value - exp["p_exact"]) < 1e-9
            assert abs(res.delta - exp["delta"]) < 1e-9
        elif kind == "sprt_bernoulli":
            res = run_bernoulli_sprt(**inp)
            assert res.decision == exp["decision"]
        elif kind == "paired_sprt":
            res = run_paired_sprt(inp["a"], inp["b"], p0=inp["p0"], p1=inp["p1"])
            assert res.decision == exp["decision"]
            assert res.n_discordant_stop <= exp["n_discordant_max"]
        elif kind == "prefix_nesting":
            episodes = [
                EpisodeRecord(
                    episode_index=t * inp["episodes_per_task"] + k,
                    task_index=t,
                    task_name=f"task_{t}",
                    length=100,
                )
                for t in range(inp["num_tasks"])
                for k in range(inp["episodes_per_task"])
            ]
            subsets = build_nested_prefixes(episodes, budgets=inp["budgets"])
            verify_nested_prefixes(subsets)
            assert [len(subsets[b]) for b in inp["budgets"]] == exp["sizes"]
        elif kind == "seed_disjoint":
            assert set(inp["train_episodes"]).isdisjoint(set(inp["eval_seeds"])) is exp["disjoint"]
        elif kind == "stage_parser":
            stage = parse_libero_stage(
                min_eef_target_dist=inp["min_dist"],
                gripper_closed_near_target=inp["closed"],
                max_object_lift_m=inp["lift"],
                at_goal_region=inp["at_goal"],
                success=inp["success"],
            )
            assert stage == exp["stage"]
        elif kind == "failure_classify":
            trace = EpisodeTrace(
                episode_id="ep",
                policy="act",
                seed=0,
                task_id=0,
                success=False,
                steps=inp["steps"],
                max_steps=inp["max_steps"],
                min_eef_target_dist=inp["min_dist"],
                max_object_lift_m=inp["lift"],
                gripper_closed_near_target=inp["closed"],
                object_dropped_after_lift=inp["dropped"],
                saturated_action_steps=inp["sat"],
                max_consecutive_stall_steps=inp["stall"],
                final_stage=inp["stage"],
            )
            assert classify_failure_trace(trace) == exp["code"]
        elif kind == "ros_clamp":
            clipped, was_clamped = clamp_action(np.asarray(inp["action"], dtype=np.float32))
            assert was_clamped is exp["clamped"]
            assert float(np.min(clipped)) >= exp["min"]
            assert float(np.max(clipped)) <= exp["max"]
        elif kind == "ros_watchdog":
            wd = CommandWatchdog(timeout_ms=inp["timeout_ms"])
            wd.update(np.asarray(inp["action"], dtype=np.float32), stamp_ns=inp["update_ns"])
            cmd, timed_out = wd.read_command(now_ns=inp["read_ns"])
            assert timed_out is exp["timed_out"]
            assert np.allclose(cmd[:6], 0.0)
            assert float(cmd[6]) == exp["gripper_held"]
        else:
            raise AssertionError(f"Unknown case kind: {kind}")


@given(
    n=st.integers(min_value=1, max_value=1000),
    successes_frac=st.floats(min_value=0.0, max_value=1.0),
)
def test_wilson_ci_bounds_property(n: int, successes_frac: float) -> None:
    successes = round(n * successes_frac)
    lo, hi = wilson_ci(successes, n)
    p_hat = successes / n
    assert 0.0 <= lo <= p_hat + 1e-12
    assert p_hat - 1e-12 <= hi <= 1.0
    assert lo <= hi


@given(
    values=st.lists(
        st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
        min_size=7,
        max_size=7,
    )
)
def test_ros_clamp_always_bounded(values: list[float]) -> None:
    clipped, _ = clamp_action(np.asarray(values, dtype=np.float32))
    assert clipped.shape == (7,)
    assert np.all(clipped >= -1.0)
    assert np.all(clipped <= 1.0)


@settings(max_examples=25)
@given(
    state=st.lists(
        st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
        min_size=8,
        max_size=8,
    )
)
def test_ros_payload_roundtrip(state: list[float]) -> None:
    arr = np.asarray(state, dtype=np.float32)
    msg = state_array_to_ros(arr, stamp_ns=12345)
    recovered = ros_to_state_array(msg)
    assert np.allclose(arr, recovered, atol=1e-6)

    img = np.full((16, 16, 3), 127, dtype=np.uint8)
    img_msg = image_array_to_ros(img, stamp_ns=12345, frame_id="cam")
    assert np.array_equal(img, ros_to_image_array(img_msg))


def test_paired_bootstrap_and_kappa() -> None:
    delta, lo, hi = paired_bootstrap_delta([1, 1, 1, 0, 1], [0, 0, 1, 0, 0], resamples=500, seed=7)
    assert abs(delta - 0.6) < 1e-9
    assert lo <= delta <= hi
    assert abs(cohens_kappa(["a", "b", "c"], ["a", "b", "c"]) - 1.0) < 1e-9


def test_failure_codes_compact_roundtrip(tmp_path: Path) -> None:
    entries = [
        CodedFailure(
            episode_id="b-ep",
            policy="act",
            seed=1000,
            task_id=0,
            primary_code="approach_miss",
            heuristic_code="timeout_partial",
            coder_a="approach_miss",
        ),
        CodedFailure(
            episode_id="a-ep",
            policy="diffusion",
            seed=1100,
            task_id=1,
            primary_code="grasp_slip",
            heuristic_code="timeout_partial",
            coder_a="grasp_slip",
            coder_b="approach_miss",
            video_path="artifacts/failures/diffusion/a-ep.mp4",
            notes="Dropped mid-transport.",
        ),
    ]
    out_path = tmp_path / "codes.jsonl"
    write_failure_codes(out_path, entries)
    lines = out_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert '"coder_b":' not in lines[1]
    assert '"notes":' not in lines[1]
    loaded = load_failure_codes(out_path)
    assert [rec.episode_id for rec in loaded] == ["a-ep", "b-ep"]
    assert loaded[0].coder_b == "approach_miss"
    assert loaded[1].video_path is None
    assert loaded[1].notes == ""
