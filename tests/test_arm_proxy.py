"""Tests for the analytical elbow-capsule / swivel-angle arm proxy."""

from __future__ import annotations

import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from dhb_xr.optimization import ArmProxyModel, SphereESDF, elbow_positions, evaluate_arm_proxy
from dhb_xr.optimization.arm_proxy import capsule_clearance, elbow_circle

MODEL = ArmProxyModel(
    shoulder=np.zeros(3),
    upper_arm_length_m=0.30,
    forearm_length_m=0.28,
    upper_arm_radius_m=0.05,
    forearm_radius_m=0.04,
)


def _wrist_path(n: int = 60) -> np.ndarray:
    s = np.linspace(0.0, 1.0, n)[:, None]
    a = np.array([0.38, -0.22, -0.12])
    b = np.array([0.38, 0.22, 0.10])
    return a + (b - a) * s + np.sin(np.pi * s) * np.array([0.02, 0.0, 0.03])


def _seg_point_dist(a, b, c):
    ab = b - a
    t = np.clip(((c - a) * ab).sum(-1) / (ab * ab).sum(-1), 0.0, 1.0)
    return np.linalg.norm(a + t[..., None] * ab - c, axis=-1)


def test_elbow_lies_on_both_links():
    p = _wrist_path()
    psi = np.deg2rad([-90.0, -30.0, 0.0, 45.0, 90.0])
    elbows, reach = elbow_positions(p, MODEL, psi)
    assert elbows.shape == (len(p), len(psi), 3) and reach.all()
    upper = np.linalg.norm(elbows - MODEL.shoulder, axis=-1)
    fore = np.linalg.norm(p[:, None, :] - elbows, axis=-1)
    assert np.abs(upper - 0.30).max() < 1e-12
    assert np.abs(fore - 0.28).max() < 1e-12
    # psi = 0 is "elbow down": the lowest elbow along gravity.
    heights = elbows[..., 2]
    assert np.all(np.argmin(heights, axis=1) == 2)


def test_reach_limits_are_flagged():
    p = np.array([[0.7, 0.0, 0.0], [0.01, 0.0, 0.0], [0.4, 0.1, 0.0]])
    _, _, _, _, reach = elbow_circle(p, MODEL)
    assert reach.tolist() == [False, False, True]
    res = evaluate_arm_proxy(np.vstack([p[2], p[0]]), SphereESDF(np.array([[5, 5, 5, 0.1]])), MODEL)
    assert not res.reach_ok and not res.collision_free
    assert np.isneginf(res.clearance_m[1])


def test_degenerate_vertical_wrist_line_stays_finite():
    p = np.array([[0.0, 0.0, -0.4], [0.0, 0.0, 0.4]])
    elbows, reach = elbow_positions(p, MODEL, np.array([0.0, 1.0]))
    assert reach.all() and np.all(np.isfinite(elbows))
    assert np.abs(np.linalg.norm(elbows - MODEL.shoulder, axis=-1) - 0.30).max() < 1e-12


def test_capsule_clearance_brackets_exact_distance():
    rng = np.random.default_rng(0)
    sph = np.c_[rng.uniform(-0.3, 0.3, (5, 3)), rng.uniform(0.02, 0.06, 5)]
    esdf = SphereESDF(sph)
    a = rng.uniform(-0.3, 0.3, (200, 3))
    b = rng.uniform(-0.3, 0.3, (200, 3))
    exact = np.min([_seg_point_dist(a, b, s[:3]) - s[3] for s in sph], axis=0) - 0.04
    raw = capsule_clearance(esdf, a, b, 0.04, samples=6)
    cons = capsule_clearance(esdf, a, b, 0.04, samples=6, conservative=True)
    dense = capsule_clearance(esdf, a, b, 0.04, samples=2001)
    assert np.all(raw >= exact - 1e-12)
    assert np.all(cons <= exact + 1e-12)
    assert np.abs(dense - exact).max() < 5e-4
    with pytest.raises(ValueError):
        capsule_clearance(esdf, a, b, 0.04, samples=1)


def test_swivel_avoids_obstacle_at_nominal_elbow():
    p = _wrist_path()
    k = 30
    e0, _ = elbow_positions(p[k : k + 1], MODEL, np.array([0.0]))
    sph = np.array([[*e0[0, 0], 0.04]])
    esdf = SphereESDF(sph)
    hand_phi, _ = esdf(p)
    assert hand_phi.min() > 0.02
    res = evaluate_arm_proxy(p, esdf, MODEL)
    assert res.nominal_min_clearance_m < 0.0
    assert res.collision_free and res.min_clearance_m >= 0.0
    assert np.abs(res.swivel_rad[k]) > 0.0
    assert res.max_swivel_step_rad <= np.deg2rad(30.0) + 1e-12
    # Verify against exact capsule distance at the selected elbows.
    e = res.elbow_positions
    upper = _seg_point_dist(np.broadcast_to(MODEL.shoulder, e.shape), e, sph[0, :3]) - 0.04 - 0.05
    fore = _seg_point_dist(e, p, sph[0, :3]) - 0.04 - 0.04
    assert np.minimum(upper, fore).min() >= 0.0


def test_free_space_keeps_nominal_swivel():
    p = _wrist_path()
    res = evaluate_arm_proxy(p, SphereESDF(np.array([[3.0, 3.0, 3.0, 0.1]])), MODEL)
    assert np.all(res.swivel_rad == 0.0)
    assert res.collision_free and res.min_clearance_m == res.nominal_min_clearance_m
    summary = res.summary()
    json.dumps(summary)
    assert summary["reach_ok"] and len(summary["swivel_rad"]) == len(p)


def test_arm_proxy_is_se3_invariant():
    p = _wrist_path()
    e0, _ = elbow_positions(p[25:26], MODEL, np.array([0.0]))
    esdf = SphereESDF(np.array([[*e0[0, 0], 0.035], [0.2, 0.3, 0.3, 0.05]]))
    ref = evaluate_arm_proxy(p, esdf, MODEL)
    rng = np.random.default_rng(5)
    for _ in range(10):
        rot = Rotation.random(random_state=rng).as_matrix()
        t = rng.uniform(-1.0, 1.0, 3)
        res = evaluate_arm_proxy(p @ rot.T + t, esdf.transformed(rot, t), MODEL.transformed(rot, t))
        assert np.array_equal(res.swivel_rad, ref.swivel_rad)
        assert np.abs(res.clearance_m - ref.clearance_m).max() < 1e-12
        assert np.abs((res.elbow_positions - t) @ rot - ref.elbow_positions).max() < 1e-12


def test_model_and_input_validation():
    with pytest.raises(ValueError):
        ArmProxyModel(shoulder=np.zeros(3), upper_arm_length_m=0.0)
    with pytest.raises(ValueError):
        ArmProxyModel(shoulder=np.zeros(3), forearm_radius_m=-0.1)
    with pytest.raises(ValueError):
        ArmProxyModel(shoulder=np.zeros(3), gravity=np.zeros(3))
    with pytest.raises(ValueError):
        ArmProxyModel(shoulder=np.zeros(3), samples_per_link=1)
    esdf = SphereESDF(np.array([[1.0, 1.0, 1.0, 0.1]]))
    with pytest.raises(ValueError):
        evaluate_arm_proxy(np.zeros((4, 2)), esdf, MODEL)
    with pytest.raises(ValueError):
        evaluate_arm_proxy(_wrist_path(), esdf, MODEL, max_swivel_step_rad=0.0)
    d = MODEL.to_dict()
    assert ArmProxyModel(**d).to_dict() == d
    assert d["upper_arm_length_m"] == 0.30
