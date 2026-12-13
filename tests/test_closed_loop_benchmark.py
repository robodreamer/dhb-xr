"""Closed-loop simulation benchmark: harness, policies and metrics."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from dhb_xr.benchmarks.closed_loop import (
    SCENARIOS,
    ActionChunkBaselinePolicy,
    ClosedLoopConfig,
    DHBXRStackPolicy,
    EpisodeResult,
    PerceivedSphere,
    PlanRequest,
    Reference,
    SphereObstacle,
    SplineBaselinePolicy,
    arm_clearance_exact,
    default_skill_library,
    make_episode,
    run_episode,
    summarize,
    time_scale_path,
    wilson_interval,
)
from dhb_xr.optimization.arm_proxy import elbow_positions

SEED = 20261212
CFG = ClosedLoopConfig()


@pytest.fixture(scope="module")
def library():
    return default_skill_library()


@pytest.fixture(scope="module")
def stack(library):
    return DHBXRStackPolicy(library, CFG)


def _quat_angle(qa, qb):
    ra = Rotation.from_quat(np.asarray(qa)[[1, 2, 3, 0]])
    rb = Rotation.from_quat(np.asarray(qb)[[1, 2, 3, 0]])
    return float(np.linalg.norm((ra.inv() * rb).as_rotvec()))


def _request(ep, obstacles=(), t=0.0):
    return PlanRequest(
        t=t,
        reason="initial",
        position=np.asarray(ep.start_position, dtype=float),
        quaternion=np.asarray(ep.start_quaternion, dtype=float),
        velocity=np.zeros(3),
        goal_position=np.asarray(ep.goal_position, dtype=float),
        goal_quaternion=np.asarray(ep.goal_quaternion, dtype=float),
        goal_approach=np.asarray(ep.goal_approach, dtype=float),
        deadline_s=ep.duration_s,
        tempo=ep.tempo,
        obstacles=tuple(obstacles),
        cfg=CFG,
    )


def test_episodes_are_deterministic_and_reachable(library):
    arm = CFG.arm_model()
    reach = arm.upper_arm_length_m + arm.forearm_length_m
    for sc in SCENARIOS:
        a = make_episode(sc, 3, SEED, library, CFG)
        b = make_episode(sc, 3, SEED, library, CFG)
        assert json.dumps(a.to_dict()) == json.dumps(b.to_dict())
        np.testing.assert_array_equal(a.query_positions, b.query_positions)
        assert np.linalg.norm(a.goal_position - np.asarray(CFG.shoulder)) < reach
        if sc in ("static_obstacle", "dynamic_obstacle"):
            assert len(a.obstacles) >= 1
        else:
            assert a.obstacles == ()
    tempos = {make_episode("speed_shift", i, SEED, library, CFG).tempo for i in range(12)}
    assert tempos <= {0.6, 0.8, 1.25, 1.6} and len(tempos) > 1
    dyn = make_episode("dynamic_obstacle", 0, SEED, library, CFG)
    assert dyn.obstacles[0].t_appear_s > 0.0
    with pytest.raises(ValueError):
        make_episode("unknown", 0, SEED, library, CFG)


def test_wilson_interval_matches_reference_values():
    lo, hi = wilson_interval(45, 50)
    assert lo == pytest.approx(0.7864, abs=1e-4) and hi == pytest.approx(0.9565, abs=1e-4)
    assert wilson_interval(0, 10)[0] == 0.0
    assert wilson_interval(10, 10)[1] == 1.0
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_time_scaling_respects_deadline_and_speed_bound():
    p = np.c_[np.linspace(0.0, 0.4, 30), np.zeros(30), np.zeros(30)]
    q = np.tile([1.0, 0.0, 0.0, 0.0], (30, 1))
    ref = time_scale_path(p, q, 0.5, 2.5, CFG)
    assert ref.times[0] == pytest.approx(0.5) and ref.times[-1] == pytest.approx(2.5)
    np.testing.assert_allclose(ref.positions[-1], p[-1], atol=1e-12)
    speed = np.linalg.norm(np.diff(ref.positions, axis=0), axis=1) / np.diff(ref.times)
    assert speed.max() <= 0.9 * CFG.v_max + 1e-9
    # A long path in a short window is stretched instead of exceeding the bound.
    long = time_scale_path(p * 5.0, q, 0.0, 0.5, CFG)
    speed = np.linalg.norm(np.diff(long.positions, axis=0), axis=1) / np.diff(long.times)
    assert long.times[-1] > 0.5 and speed.max() <= 0.9 * CFG.v_max + 1e-6
    # Starting at the current speed: the first step moves forward immediately.
    moving = time_scale_path(p, q, 0.0, 2.0, CFG, velocity=np.array([0.3, 0.0, 0.0]))
    still = time_scale_path(p, q, 0.0, 2.0, CFG)
    assert moving.positions[1, 0] > still.positions[1, 0]
    assert np.all(np.diff(moving.positions[:, 0]) >= -1e-12)


def test_reference_sampling_holds_after_end():
    ref = Reference(
        np.array([0.0, 1.0]),
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]),
    )
    p, v, _, w = ref.sample(0.5)
    np.testing.assert_allclose(p, [0.5, 0.0, 0.0])
    np.testing.assert_allclose(v, [1.0, 0.0, 0.0])
    assert np.linalg.norm(w) == pytest.approx(np.pi)
    p, v, _, w = ref.sample(3.0)
    np.testing.assert_allclose(p, [1.0, 0.0, 0.0])
    assert not v.any() and not w.any()
    with pytest.raises(ValueError):
        Reference(np.array([0.0, 0.0]), np.zeros((2, 3)), np.tile([1.0, 0, 0, 0], (2, 1)))


def test_arm_clearance_matches_brute_force_capsule_distance():
    arm = CFG.arm_model()
    wrist = np.array([[0.35, 0.10, -0.10], [0.36, 0.08, -0.08]])
    times = np.array([0.0, 0.02])
    obs = SphereObstacle(np.array([0.30, -0.10, 0.05]), 0.04)
    clear, reach_ok, per = arm_clearance_exact(wrist, times, [obs], arm, swivel_step_deg=15.0)
    assert reach_ok and np.isfinite(clear)
    psi = np.deg2rad(np.arange(-90.0, 90.0 + 1e-9, 15.0))
    elbows, _ = elbow_positions(wrist, arm, psi)
    s = np.linspace(0.0, 1.0, 4001)[:, None]
    for k in range(2):
        dense = []
        for j in range(len(psi)):
            up = arm.shoulder + s * (elbows[k, j] - arm.shoulder)
            fo = elbows[k, j] + s * (wrist[k] - elbows[k, j])
            du = np.linalg.norm(up - obs.center, axis=1).min() - arm.upper_arm_radius_m
            df = np.linalg.norm(fo - obs.center, axis=1).min() - arm.forearm_radius_m
            dense.append(min(du, df) - obs.radius_m)
        # The exact per-sample value is one of the dense values (to sampling error).
        assert np.min(np.abs(np.array(dense) - per[k])) < 1e-4
    assert clear >= 0.0
    no_obs, _, _ = arm_clearance_exact(wrist, times, [], arm)
    assert no_obs == math.inf
    _, reach_far, _ = arm_clearance_exact(np.array([[2.0, 0.0, 0.0]]), times[:1], [], arm)
    assert not reach_far


def test_arm_resolver_prefers_a_collision_free_swivel():
    arm = CFG.arm_model()
    wrist = np.array([[0.40, 0.0, 0.0]])
    elbows, _ = elbow_positions(wrist, arm, np.array([0.0]))
    # A sphere on the nominal (elbow-down) elbow forces another swivel.
    obs = SphereObstacle(elbows[0, 0].copy(), 0.03)
    clear, _, _ = arm_clearance_exact(wrist, np.array([0.0]), [obs], arm)
    assert clear > 0.0


def test_stack_retrieves_and_retargets_with_exact_endpoints(library, stack):
    ep = make_episode("novel_pose", 2, SEED, library, CFG)
    assert stack.retrieve(ep.query_positions, ep.query_quaternions) == ep.skill
    pos, quat = stack.retarget(
        ep.skill,
        ep.start_position,
        ep.start_quaternion,
        ep.goal_position,
        ep.goal_quaternion,
        ep.goal_approach,
    )
    np.testing.assert_allclose(pos[0], ep.start_position, atol=1e-12)
    np.testing.assert_allclose(pos[-1], ep.goal_position, atol=1e-6)
    assert stack.endpoint_bend_converged
    assert _quat_angle(quat[0], ep.start_quaternion) < 1e-9
    assert _quat_angle(quat[-1], ep.goal_quaternion) < 1e-9
    d = pos[-1] - pos[-2]
    assert np.degrees(np.arccos(d @ ep.goal_approach / np.linalg.norm(d))) < 0.1


def test_stack_detours_around_a_blocking_sphere(library, stack):
    ep = make_episode("static_obstacle", 0, SEED, library, CFG)
    stack.reset(ep)
    seen = tuple(
        PerceivedSphere(o.center.copy(), o.radius_m, o.velocity.copy(), i)
        for i, o in enumerate(ep.obstacles)
    )
    req = _request(ep, seen)
    assert stack.plan(req) is not None
    assert stack.handoff_sizes and stack.handoff_sizes[0] >= 1
    phi, _ = req.hand_esdf()(stack.current_p)
    assert phi.min() >= CFG.planning_margin_m - 1e-3
    np.testing.assert_allclose(stack.current_p[-1], ep.goal_position, atol=1e-6)
    # An unchanged scene keeps the current plan.
    req.t = 0.5
    assert stack.plan(req) is None


@pytest.mark.parametrize("which", ["stack", "spline", "chunk"])
def test_every_policy_solves_an_obstacle_free_novel_pose(library, which):
    pol = {
        "stack": lambda: DHBXRStackPolicy(library, CFG),
        "spline": lambda: SplineBaselinePolicy(CFG),
        "chunk": lambda: ActionChunkBaselinePolicy(library, CFG),
    }[which]()
    ep = make_episode("novel_pose", 1, SEED, library, CFG)
    res = run_episode(pol, ep, CFG)
    assert res.success, res.to_dict()
    assert res.final_position_error_mm < 10.0 and res.final_orientation_error_deg < 5.0
    assert res.min_hand_clearance_m == math.inf
    json.dumps(res.to_dict(), allow_nan=False)


def test_popup_obstacle_triggers_replanning_and_is_deterministic(library):
    ep = make_episode("dynamic_obstacle", 6, SEED, library, CFG)
    pol = DHBXRStackPolicy(library, CFG)
    a = run_episode(pol, ep, CFG)
    b = run_episode(pol, ep, CFG)
    assert a.n_obstacle_replans >= 1 and len(a.replan_latencies_ms) == a.n_replans
    assert a.to_dict(include_timing=False) == b.to_dict(include_timing=False)
    assert a.info["retrieval_correct"]


def test_summarize_reports_rates_intervals_and_latency():
    def row(policy, scenario, success, lat):
        return EpisodeResult(
            policy=policy,
            scenario=scenario,
            index=0,
            seed=0,
            skill="pick_place",
            tempo=1.0,
            success=success,
            reached=True,
            hand_collision_free=success,
            arm_collision_free=True,
            reach_ok=True,
            min_hand_clearance_m=0.01 if success else -0.01,
            min_arm_clearance_m=math.inf,
            final_position_error_mm=1.0,
            final_orientation_error_deg=0.5,
            approach_error_deg=1.0,
            path_length_m=0.4,
            n_replans=len(lat),
            n_obstacle_replans=len(lat),
            initial_plan_ms=2.0,
            replan_latencies_ms=lat,
            info={"retrieval_correct": True},
        )

    rows = [
        row("dhb_xr_stack", "static_obstacle", True, [1.0, 3.0]),
        row("dhb_xr_stack", "static_obstacle", False, [5.0]),
        row("spline_baseline", "novel_pose", True, []),
    ]
    out = summarize(rows)
    st = out["dhb_xr_stack"]["static_obstacle"]
    assert st["successes"] == 1 and st["success_rate"] == 0.5
    assert st["success_wilson95"] == list(wilson_interval(1, 2))
    assert st["replan_latency_ms_median"] == 3.0
    assert st["min_hand_clearance_m"] == -0.01 and st["min_arm_clearance_m"] is None
    assert st["retrieval_top1"] == 1.0
    assert out["spline_baseline"]["overall"]["replan_latency_ms_median"] is None
    assert list(out) == ["dhb_xr_stack", "spline_baseline"]
    json.dumps(out, allow_nan=False)


def test_benchmark_example_writes_a_json_report(tmp_path):
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root / "src")
    report = tmp_path / "closed-loop.json"
    result = subprocess.run(
        [
            sys.executable,
            str(root / "examples" / "benchmark_closed_loop.py"),
            "--episodes",
            "1",
            "--scenarios",
            "novel_pose",
            "static_obstacle",
            "--output",
            str(report),
        ],
        cwd=root,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "| dhb_xr_stack | overall |" in result.stdout
    data = json.loads(report.read_text())
    assert set(data["summary"]) == {"dhb_xr_stack", "spline_baseline", "action_chunk_baseline"}
    assert len(data["results"]) == 6 and len(data["episodes"]) == 2
