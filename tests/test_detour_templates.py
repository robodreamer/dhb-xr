"""Tests for obstacle-relative SE(3)-invariant detour templates."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from dhb_xr.optimization import (
    DEFAULT_DETOUR_TEMPLATES,
    ArmProxyModel,
    DetourError,
    DetourTemplate,
    SphereESDF,
    collision_edge_frames,
    homotopy_signature,
    plan_detour,
    propose_detour_candidates,
    size_detour,
    splice_detour,
)
from dhb_xr.optimization.detour_templates import (
    SECTOR_LABELS,
    detour_template,
    find_blocked_runs,
    smootherstep,
    splice_weights,
)

N = 80
MARGIN = 0.02


def _path(n: int = N) -> np.ndarray:
    s = np.linspace(0.0, 1.0, n)
    return np.stack([0.6 * s, 0.05 * np.sin(np.pi * s), 0.02 * np.sin(2 * np.pi * s)], axis=1)


@pytest.fixture(scope="module")
def path():
    return _path()


@pytest.fixture(scope="module")
def esdf(path):
    k = N // 2
    return SphereESDF(np.array([[path[k, 0], path[k, 1] - 0.01, path[k, 2], 0.05]]))


def _tangents(q):
    d = np.diff(q, axis=0)
    return d / np.linalg.norm(d, axis=1)[:, None]


def test_smootherstep_has_c2_ends():
    x = np.linspace(0.0, 1.0, 10001)
    y = smootherstep(x)
    assert y[0] == 0.0 and y[-1] == 1.0
    assert np.all(np.diff(y) >= 0.0)
    assert np.allclose(y + y[::-1], 1.0)
    # Third-order contact at both ends: value, slope and curvature vanish.
    assert np.all(y[1:200] <= 10.0 * x[1:200] ** 3)
    assert smootherstep(np.array([-1.0, 2.0])).tolist() == [0.0, 1.0]


def test_splice_weights_plateau_over_blocked_run(path, esdf):
    f = collision_edge_frames(path, esdf)[0]
    w = splice_weights(path, f)
    assert w.shape == (f.window_end - f.window_start + 1,)
    assert w[0] == 0.0 and w[-1] == 0.0
    a = f.blocked_start - f.window_start
    b = f.blocked_end - f.window_start
    assert np.all(w[a : b + 1] == 1.0)
    assert np.all(np.diff(w[: a + 1]) >= 0.0) and np.all(np.diff(w[b:]) <= 0.0)


def test_no_obstacle_gives_no_frames(path):
    far = SphereESDF(np.array([[5.0, 5.0, 5.0, 0.1]]))
    assert collision_edge_frames(path, far) == []
    res = plan_detour(path, far)
    assert res.feasible and np.array_equal(res.positions, path)
    cands = propose_detour_candidates(path, far)
    assert [c.homotopy_class for c in cands] == ["nominal"]


def test_edge_frame_is_orthonormal_and_points_away(path, esdf):
    frames = collision_edge_frames(path, esdf, safety_margin_m=MARGIN)
    assert len(frames) == 1
    f = frames[0]
    assert np.allclose(f.rotation.T @ f.rotation, np.eye(3), atol=1e-12)
    assert np.linalg.det(f.rotation) == pytest.approx(1.0)
    assert 1 <= f.window_start < f.blocked_start <= f.deepest_index <= f.blocked_end
    assert f.blocked_end < f.window_end <= N - 2
    chord = path[f.window_end] - path[f.window_start]
    assert np.allclose(f.tangent, chord / np.linalg.norm(chord))
    center = esdf.spheres[0, :3]
    assert f.normal @ (path[f.deepest_index] - center) > 0.0
    assert np.allclose(f.to_world(f.to_local(path)), path, atol=1e-14)


def test_blocked_endpoint_raises(path):
    at_start = SphereESDF(np.array([[*path[1], 0.03]]))
    with pytest.raises(DetourError):
        collision_edge_frames(path, at_start)


@pytest.mark.parametrize("template", DEFAULT_DETOUR_TEMPLATES, ids=lambda t: t.name)
def test_template_clears_and_preserves_boundary(path, esdf, template):
    res = plan_detour(path, esdf, template, safety_margin_m=MARGIN)
    q = res.positions
    f = res.frames[0]
    assert res.feasible
    assert res.min_clearance_m >= MARGIN
    assert res.endpoint_error_m == 0.0
    assert res.start_tangent_error_rad == 0.0 and res.goal_tangent_error_rad == 0.0
    assert np.array_equal(q[: f.window_start + 1], path[: f.window_start + 1])
    assert np.array_equal(q[f.window_end :], path[f.window_end :])
    assert homotopy_signature(q, path, res.frames) == (template.name,)
    # Offsets live in the frame's (b, n) plane only.
    local = f.to_local(q) - f.to_local(path)
    assert np.abs(local[:, 0]).max() < 1e-12


def test_splice_is_smooth_at_window_edges(path, esdf):
    res = plan_detour(path, esdf, "over")
    f = res.frames[0]
    q = res.positions
    w = splice_weights(path, f)
    h = res.amplitudes_m[0]
    # The only change in the second difference at each window edge is the
    # first interior offset h * w_1, which is third order in the pad phase.
    for k, w1 in ((f.window_start, w[1]), (f.window_end, w[-2])):
        d2_new = q[k + 1] - 2 * q[k] + q[k - 1]
        d2_old = path[k + 1] - 2 * path[k] + path[k - 1]
        assert np.linalg.norm(d2_new - d2_old) == pytest.approx(h * w1, rel=1e-9)
        assert w1 < 0.05
    bend_new = np.arccos(np.clip(np.sum(_tangents(q)[1:] * _tangents(q)[:-1], 1), -1, 1))
    assert bend_new.max() < 0.2


def test_size_detour_is_minimal_and_feasible(path, esdf):
    f = collision_edge_frames(path, esdf)[0]
    tmpl = detour_template("left")
    h = size_detour(path, esdf, f, tmpl, safety_margin_m=MARGIN, tol_m=1e-7)
    assert h is not None and h > 0.0
    q_ok = splice_detour(path, f, tmpl, h)
    q_low = splice_detour(path, f, tmpl, h - 1e-5)
    phi_ok, _ = esdf(q_ok)
    phi_low, _ = esdf(np.vstack([q_low, 0.5 * (q_low[1:] + q_low[:-1])]))
    assert phi_ok.min() >= MARGIN
    assert phi_low.min() < MARGIN
    assert size_detour(path, esdf, f, tmpl, max_amplitude_m=0.01) is None
    res = plan_detour(path, esdf, "left", max_amplitude_m=0.01)
    assert not res.feasible and np.isnan(res.amplitudes_m[0])


def test_detour_is_se3_invariant(path, esdf):
    rng = np.random.default_rng(3)
    ref = propose_detour_candidates(path, esdf, include_nominal=False)
    ref_by_id = {c.candidate_id: c for c in ref}
    for _ in range(25):
        rot = Rotation.random(random_state=rng).as_matrix()
        t = rng.uniform(-2.0, 2.0, 3)
        moved = propose_detour_candidates(
            path @ rot.T + t, esdf.transformed(rot, t), include_nominal=False
        )
        assert {c.candidate_id for c in moved} == set(ref_by_id)
        for c in moved:
            r = ref_by_id[c.candidate_id]
            back = (c.positions - t) @ rot
            assert np.abs(back - r.positions).max() < 1e-12
            assert np.abs(_tangents(back) - _tangents(r.positions)).max() < 1e-10
            assert c.homotopy_class == r.homotopy_class
            assert c.min_hand_clearance_m == pytest.approx(r.min_hand_clearance_m, abs=1e-12)
            assert c.metadata["amplitudes_m"] == pytest.approx(r.metadata["amplitudes_m"], abs=1e-9)


def test_head_on_straight_path_needs_gauge_up():
    s = np.linspace(0.0, 1.0, 60)
    straight = np.stack([0.6 * s, 0 * s, 0 * s], axis=1)
    sphere = SphereESDF(np.array([[0.3, 0.0, 0.0, 0.04]]))
    with pytest.raises(DetourError, match="gauge_up"):
        collision_edge_frames(straight, sphere)
    up = np.array([0.0, 0.0, 1.0])
    res = plan_detour(straight, sphere, "over", gauge_up=up)
    assert res.feasible
    assert np.allclose(res.frames[0].normal, up)
    rot = Rotation.from_euler("xyz", [0.3, -0.7, 1.1]).as_matrix()
    t = np.array([0.2, -0.4, 0.9])
    moved = plan_detour(straight @ rot.T + t, sphere.transformed(rot, t), "over", gauge_up=rot @ up)
    assert np.abs((moved.positions - t) @ rot - res.positions).max() < 1e-12


def test_separate_and_merged_runs(path):
    far_apart = SphereESDF(
        np.array([[*path[22], 0.025], [*path[58], 0.025]]),
    )
    frames = collision_edge_frames(path, far_apart)
    assert len(frames) == 2
    assert frames[0].window_end <= frames[1].window_start
    close = SphereESDF(np.array([[*path[36], 0.025], [*path[44], 0.025]]))
    assert len(find_blocked_runs(path, close)) in (1, 2)
    assert len(collision_edge_frames(path, close)) == 1


def test_multi_obstacle_candidates_cover_class_products(path):
    sph = SphereESDF(np.array([[*path[22], 0.025], [*path[58], 0.025]]))
    cands = propose_detour_candidates(path, sph, templates=("over", "left", "right"))
    templ = [c for c in cands if c.source_id == "template"]
    assert len(templ) == 9
    assert len({c.homotopy_class for c in templ}) == 9
    for c in templ:
        assert c.min_hand_clearance_m >= MARGIN
        assert c.endpoint_error_m == 0.0
        assert c.homotopy_class == "|".join(c.metadata["templates"])


def test_candidates_carry_arm_proxy_and_quaternions(path, esdf):
    quats = np.tile([1.0, 0.0, 0.0, 0.0], (N, 1))
    arm = ArmProxyModel(shoulder=np.array([0.3, -0.35, 0.1]))
    cands = propose_detour_candidates(path, esdf, quaternions_wxyz=quats, arm_model=arm)
    assert len(cands) == 1 + len(DEFAULT_DETOUR_TEMPLATES)
    assert len({c.candidate_id for c in cands}) == len(cands)
    for c in cands:
        assert c.arm_proxy is not None and "swivel_rad" in c.arm_proxy
        assert len(c.arm_proxy["swivel_rad"]) == N
        assert np.array_equal(c.quaternions_wxyz, quats)
    nominal = cands[0]
    assert nominal.homotopy_class == "through" and nominal.min_hand_clearance_m < 0.0


def test_template_validation(path, esdf):
    with pytest.raises(ValueError):
        DetourTemplate("bad", np.zeros(3))
    with pytest.raises(ValueError):
        detour_template("sideways")
    with pytest.raises(ValueError):
        plan_detour(path, esdf, ["over", "left"])
    with pytest.raises(ValueError):
        collision_edge_frames(path[:3], esdf)
    assert set(t.name for t in DEFAULT_DETOUR_TEMPLATES) <= set(SECTOR_LABELS)
    d = DetourTemplate("custom", np.array([0.0, 2.0, 0.0])).direction
    assert np.allclose(d, [0.0, 1.0, 0.0])
