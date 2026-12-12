"""Tests for endpoint-nullspace bending and single-homotopy invariant shooting."""

from __future__ import annotations

import importlib.util
import warnings

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from dhb_xr.core.types import DHBMethod, EncodingMethod
from dhb_xr.decoder.dhb_dr import decode_dhb_dr
from dhb_xr.encoder.dhb_dr import encode_dhb_dr
from dhb_xr.optimization import generate_trajectory
from dhb_xr.optimization.casadi_solver import generate_trajectory as generate_trajectory_ipopt
from dhb_xr.optimization.nullspace_bender import (
    BendBasis,
    SphereESDF,
    apply_bend,
    bend_to_clearance,
    bspline_basis,
    decode_linear_positions,
    homotopy_seed,
    shoot_single_homotopy,
)

HAS_CASADI = importlib.util.find_spec("casadi") is not None
needs_casadi = pytest.mark.skipif(not HAS_CASADI, reason="CasADi not installed")

N = 60
MARGIN = 0.02


def _demo(n: int = N):
    s = np.linspace(0.0, 1.0, n)
    pos = np.stack([0.6 * s, 0.05 * np.sin(np.pi * s), 0.02 * np.sin(2 * np.pi * s)], axis=1)
    q = np.tile([1.0, 0.0, 0.0, 0.0], (n, 1))
    enc = encode_dhb_dr(
        pos,
        q,
        method=EncodingMethod.POSITION,
        use_default_initial_frames=False,
        dhb_method=DHBMethod.DOUBLE_REFLECTION,
    )
    lin = enc["linear_motion_invariants"][:-1]
    frame0 = enc["linear_frame_initial"][:3, :3]
    return lin, pos[0].copy(), frame0, pos


@pytest.fixture(scope="module")
def demo():
    return _demo()


@pytest.fixture(scope="module")
def blocked(demo):
    lin, p0, frame0, pos = demo
    k = N // 2
    esdf = SphereESDF(np.array([[pos[k, 0], pos[k, 1] - 0.01, pos[k, 2], 0.05]]))
    assert esdf(pos)[0].min() < -0.03
    return esdf


def _tangent(lin, p0, frame0, theta=None, basis=BendBasis()):
    bent = lin if theta is None else apply_bend(lin, theta, basis)
    pos, frames_end = decode_linear_positions(bent, p0, frame0)
    return pos, frames_end[:, 0]


# --------------------------------------------------------------------- basis


def test_bspline_basis_is_partition_of_unity():
    bmat = bspline_basis(79, 8, 3)
    assert bmat.shape == (79, 8)
    np.testing.assert_allclose(bmat.sum(axis=1), 1.0, atol=1e-12)
    assert np.all(bmat >= -1e-15)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"channels": ()},
        {"channels": ("log_m", "bogus")},
        {"channels": ("ry", "ry")},
        {"knots_per_channel": 3, "degree": 3},
        {"degree": 0},
    ],
)
def test_bend_basis_validation(kwargs):
    with pytest.raises(ValueError):
        BendBasis(**kwargs)


def test_apply_bend_zero_theta_is_identity_and_batches(demo):
    lin, *_ = demo
    basis = BendBasis()
    np.testing.assert_array_equal(apply_bend(lin, np.zeros(basis.num_params), basis), lin)
    thetas = np.random.default_rng(0).normal(0, 0.05, (5, basis.num_params))
    batch = apply_bend(lin, thetas, basis)
    assert batch.shape == (5,) + lin.shape
    np.testing.assert_allclose(batch[3], apply_bend(lin, thetas[3], basis))
    # twist column untouched by the default channels
    np.testing.assert_array_equal(batch[..., 1], np.broadcast_to(lin[:, 1], batch[..., 1].shape))
    with pytest.raises(ValueError):
        apply_bend(lin, np.zeros(basis.num_params + 1), basis)


def test_bend_is_smooth_along_the_path(demo):
    lin, *_ = demo
    basis = BendBasis()
    theta = np.random.default_rng(1).normal(0, 0.2, basis.num_params)
    delta = apply_bend(lin, theta, basis)[:, 2:4] - lin[:, 2:4]
    second = np.abs(np.diff(delta, n=2, axis=0)).max()
    # a cubic spline over L rows changes its slope slowly: second differences
    # are a small fraction of the bend amplitude
    assert second < 0.05 * np.abs(delta).max()


# ------------------------------------------------------------------- decoder


def test_numpy_decoder_matches_package_decoder():
    rng = np.random.default_rng(2)
    n_rows = 40
    lin = np.column_stack([rng.uniform(0.005, 0.02, n_rows), rng.normal(0, 0.05, (n_rows, 3))])
    frame0 = Rotation.random(random_state=3).as_matrix()
    p0 = rng.normal(size=3)
    pos, _ = decode_linear_positions(lin, p0, frame0)
    # the package decoder records the position before applying each row
    padded = np.vstack([lin, np.zeros((1, 4))])
    ref = decode_dhb_dr(
        padded,
        np.zeros_like(padded),
        {"position": p0, "quaternion": np.array([1.0, 0.0, 0.0, 0.0])},
        method=EncodingMethod.POSITION,
        dhb_method=DHBMethod.DOUBLE_REFLECTION,
        drop_padded=False,
        initial_linear_frame=frame0,
    )["positions"]
    np.testing.assert_allclose(pos, ref, atol=1e-12)


def test_encoder_round_trip_through_bender_decoder(demo):
    lin, p0, frame0, pos = demo
    pos_dec, _ = decode_linear_positions(lin, p0, frame0)
    np.testing.assert_allclose(pos_dec, pos, atol=1e-12)


# ---------------------------------------------------------- CasADi export


@needs_casadi
def test_bend_function_matches_numpy_and_finite_differences(demo):
    from dhb_xr.optimization.export_casadi_decode import build_bend_function

    lin, p0, frame0, _ = demo
    basis = BendBasis()
    fn = build_bend_function(N, basis)
    assert fn.name_in() == ["theta", "m0", "ang0", "p0", "R0"]
    assert fn.name_out() == ["positions", "end", "J_end", "dP_dtheta"]
    assert build_bend_function(N, basis) is fn  # cached
    args = (lin[:, 0], lin[:, 1:4].reshape(-1), p0, frame0.flatten(order="F"))
    rng = np.random.default_rng(4)
    for _ in range(3):
        theta = rng.normal(0, 0.05, basis.num_params)
        pos, end, jac, dpos = (np.asarray(x) for x in fn(theta, *args))
        pos_np, frames_end = decode_linear_positions(apply_bend(lin, theta, basis), p0, frame0)
        np.testing.assert_allclose(pos, pos_np, atol=1e-12)
        np.testing.assert_allclose(
            end.ravel(), np.r_[pos_np[-1], frames_end[:, 0], frames_end[:, 1]], atol=1e-12
        )
        h = 1e-6
        jac_fd = np.zeros((9, basis.num_params))
        dpos_fd = np.zeros((3 * N, basis.num_params))
        for j in range(basis.num_params):
            e = np.zeros(basis.num_params)
            e[j] = h
            pos_p, frame_p = decode_linear_positions(apply_bend(lin, theta + e, basis), p0, frame0)
            pos_m, frame_m = decode_linear_positions(apply_bend(lin, theta - e, basis), p0, frame0)
            jac_fd[:, j] = (
                np.r_[pos_p[-1], frame_p[:, 0], frame_p[:, 1]]
                - np.r_[pos_m[-1], frame_m[:, 0], frame_m[:, 1]]
            ) / (2 * h)
            dpos_fd[:, j] = (pos_p - pos_m).reshape(-1) / (2 * h)
        np.testing.assert_allclose(jac, jac_fd, atol=1e-7)
        np.testing.assert_allclose(dpos, dpos_fd, atol=1e-7)


@needs_casadi
def test_bend_function_rejects_short_horizon():
    from dhb_xr.optimization.export_casadi_decode import build_bend_function

    with pytest.raises(ValueError):
        build_bend_function(2)


@needs_casadi
def test_linear_decode_export_matches_numpy_reference(demo):
    from dhb_xr.optimization.export_casadi_decode import build_linear_decode_casadi

    lin, p0, frame0, _ = demo
    fn = build_linear_decode_casadi(N)
    pos = np.asarray(fn(lin.reshape(-1), p0, frame0.flatten(order="F")))
    np.testing.assert_allclose(pos, decode_linear_positions(lin, p0, frame0)[0], atol=1e-12)


# ------------------------------------------------------------------ bending


BACKENDS = ["numpy"] + (["casadi"] if HAS_CASADI else [])


@pytest.mark.parametrize("backend", BACKENDS)
def test_bend_clears_obstacle_with_exact_endpoint(demo, blocked, backend):
    lin, p0, frame0, pos = demo
    _, t_demo = _tangent(lin, p0, frame0)
    res = bend_to_clearance(lin, p0, frame0, blocked, backend=backend, safety_margin_m=MARGIN)
    assert res.backend == backend
    assert res.converged
    assert res.endpoint_rank == 5
    assert res.min_clearance_m >= MARGIN - 1e-3
    assert res.endpoint_error_m <= 1e-6
    assert res.tangent_error_rad <= 1e-4
    np.testing.assert_allclose(res.positions[-1], pos[-1], atol=1e-6)
    # start position and first segment direction are fixed by construction
    np.testing.assert_allclose(res.positions[0], p0, atol=0)
    d0 = res.positions[1] - res.positions[0]
    np.testing.assert_allclose(d0 / np.linalg.norm(d0), frame0[:, 0], atol=1e-12)
    # only the bent channels changed
    np.testing.assert_array_equal(res.linear_invariants[:, 1], lin[:, 1])
    assert res.history[0]["min_clearance_m"] < 0


@needs_casadi
def test_numpy_and_casadi_backends_agree(demo, blocked):
    lin, p0, frame0, _ = demo
    a = bend_to_clearance(lin, p0, frame0, blocked, backend="numpy")
    b = bend_to_clearance(lin, p0, frame0, blocked, backend="casadi")
    assert a.iterations == b.iterations
    np.testing.assert_allclose(a.positions, b.positions, atol=1e-6)


def test_bend_without_obstacles_reaches_shifted_goal(demo):
    lin, p0, frame0, pos = demo
    goal = pos[-1] + np.array([0.0, 0.05, -0.03])
    res = bend_to_clearance(lin, p0, frame0, None, goal_position=goal, backend="numpy")
    assert res.converged
    assert res.endpoint_error_m <= 1e-6
    assert res.tangent_error_rad <= 1e-4
    np.testing.assert_allclose(res.positions[-1], goal, atol=1e-6)


def test_clear_path_is_returned_unchanged(demo):
    lin, p0, frame0, pos = demo
    far = SphereESDF(np.array([[5.0, 5.0, 5.0, 0.1]]))
    res = bend_to_clearance(lin, p0, frame0, far, backend="numpy")
    assert res.converged
    assert res.iterations == 0
    np.testing.assert_array_equal(res.theta, 0.0)
    np.testing.assert_allclose(res.positions, pos, atol=1e-12)


def test_no_iterations_reports_not_converged(demo, blocked):
    lin, p0, frame0, _ = demo
    res = bend_to_clearance(lin, p0, frame0, blocked, max_iters=0, backend="numpy")
    assert not res.converged
    assert res.min_clearance_m < 0


def test_bend_is_se3_invariant(demo, blocked):
    lin, p0, frame0, pos = demo
    base = bend_to_clearance(lin, p0, frame0, blocked, backend="numpy")
    rot_w = Rotation.from_euler("xyz", [0.4, -1.1, 2.0]).as_matrix()
    t = np.array([0.3, -0.7, 1.2])
    moved = bend_to_clearance(
        lin,
        rot_w @ p0 + t,
        rot_w @ frame0,
        blocked.transformed(rot_w, t),
        goal_position=rot_w @ pos[-1] + t,
        goal_tangent=rot_w @ _tangent(lin, p0, frame0)[1],
        backend="numpy",
    )
    assert moved.converged
    np.testing.assert_allclose(moved.theta, base.theta, atol=1e-6)
    np.testing.assert_allclose(moved.positions, base.positions @ rot_w.T + t, atol=1e-6)
    np.testing.assert_allclose(moved.linear_invariants, base.linear_invariants, atol=1e-6)


def test_bend_input_validation(demo, blocked):
    lin, p0, frame0, _ = demo
    with pytest.raises(ValueError):
        bend_to_clearance(lin[:1], p0, frame0, blocked)
    with pytest.raises(ValueError):
        bend_to_clearance(lin[:, :3], p0, frame0, blocked)
    with pytest.raises(ValueError):
        bend_to_clearance(lin, p0, 2.0 * frame0, blocked)
    with pytest.raises(ValueError):
        bend_to_clearance(lin, p0, frame0, blocked, backend="gpu")
    with pytest.raises(ValueError):
        bend_to_clearance(lin, p0, frame0, blocked, trust_radius=0.0)
    with pytest.raises(ValueError):
        bend_to_clearance(lin, p0, frame0, blocked, goal_tangent=np.zeros(3))
    bad = lin.copy()
    bad[3, 2] = np.nan
    with pytest.raises(ValueError):
        bend_to_clearance(bad, p0, frame0, blocked)


def test_gimbal_lock_warning(demo):
    lin, p0, frame0, _ = demo
    near = lin.copy()
    near[:, 2] = 1.3
    with pytest.warns(RuntimeWarning, match="gimbal"):
        bend_to_clearance(near, p0, frame0, None, max_iters=0, corrections=0, backend="numpy")


def test_sphere_esdf_values_and_gradient():
    esdf = SphereESDF(np.array([[0.0, 0.0, 0.0, 0.1], [1.0, 0.0, 0.0, 0.2]]))
    phi, grad = esdf(np.array([[0.0, 0.3, 0.0], [1.0, 0.0, 0.5], [0.0, 0.0, 0.0]]))
    np.testing.assert_allclose(phi, [0.2, 0.3, -0.1])
    np.testing.assert_allclose(grad[:2], [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    assert np.isfinite(grad).all()
    with pytest.raises(ValueError):
        SphereESDF(np.array([[0.0, 0.0, 0.0, -1.0]]))
    with pytest.raises(ValueError):
        SphereESDF(np.zeros((2, 3)))


# ---------------------------------------------------------------- shooting


def test_shooting_converges_with_exact_endpoint(demo, blocked):
    lin, p0, frame0, pos = demo
    basis = BendBasis()
    results = [
        shoot_single_homotopy(
            lin,
            p0,
            frame0,
            blocked,
            theta_mean=homotopy_seed(basis, "ry", a),
            seed=0,
            backend="numpy",
        )
        for a in (0.1, -0.1)
    ]
    best = max(results, key=lambda r: (r.converged, r.min_clearance_m))
    assert best.converged
    assert best.min_clearance_m >= MARGIN - 1e-3
    assert best.endpoint_error_m <= 1e-6
    assert best.tangent_error_rad <= 1e-4
    np.testing.assert_allclose(best.positions[-1], pos[-1], atol=1e-6)
    assert best.polished is not None and best.polished.converged
    assert len(best.ess_history) == best.rounds == 3
    # temperature hits the requested effective sample size (10% of 256)
    np.testing.assert_allclose(best.ess_history, 25.6, rtol=0.05)


def test_shooting_is_deterministic_for_a_seed(demo, blocked):
    lin, p0, frame0, _ = demo
    a = shoot_single_homotopy(lin, p0, frame0, blocked, seed=7, num_samples=64, backend="numpy")
    b = shoot_single_homotopy(lin, p0, frame0, blocked, seed=7, num_samples=64, backend="numpy")
    np.testing.assert_array_equal(a.mean_theta, b.mean_theta)
    np.testing.assert_array_equal(a.positions, b.positions)


def test_nullspace_sampling_keeps_endpoint_first_order(demo, blocked):
    lin, p0, frame0, pos = demo
    raw = shoot_single_homotopy(
        lin, p0, frame0, blocked, seed=3, polish=False, nullspace_sampling=False, backend="numpy"
    )
    ns = shoot_single_homotopy(lin, p0, frame0, blocked, seed=3, polish=False, backend="numpy")
    assert not raw.converged and not ns.converged  # unpolished candidates never claim exactness
    # without the projection, random bends wreck the endpoint so badly that
    # the unbent (penetrating) seed scores best; nullspace samples keep the
    # endpoint close and make progress on clearance
    assert ns.best_score < raw.best_score
    assert ns.min_clearance_m > raw.min_clearance_m
    assert ns.endpoint_error_m < 0.02


def test_homotopy_classes_pass_on_opposite_sides(demo):
    lin, p0, frame0, pos = demo
    k = N // 2
    # obstacle centred on the path: either side is a valid class
    esdf = SphereESDF(np.array([[*pos[k], 0.04]]))
    basis = BendBasis()
    sides = []
    for a in (0.15, -0.15):
        r = shoot_single_homotopy(
            lin, p0, frame0, esdf, theta_mean=homotopy_seed(basis, "ry", a), seed=1, backend="numpy"
        )
        assert r.converged
        sides.append(r.positions[k] - pos[k])
    # the two detours leave the obstacle on opposite sides
    assert float(sides[0] @ sides[1]) < 0


def test_shooting_is_se3_invariant(demo, blocked):
    lin, p0, frame0, pos = demo
    rot_w = Rotation.from_euler("zyx", [1.0, 0.3, -0.5]).as_matrix()
    t = np.array([-0.2, 0.4, 0.9])
    base = shoot_single_homotopy(lin, p0, frame0, blocked, seed=5, backend="numpy")
    moved = shoot_single_homotopy(
        lin,
        rot_w @ p0 + t,
        rot_w @ frame0,
        blocked.transformed(rot_w, t),
        goal_position=rot_w @ pos[-1] + t,
        goal_tangent=rot_w @ _tangent(lin, p0, frame0)[1],
        seed=5,
        backend="numpy",
    )
    np.testing.assert_allclose(moved.positions, base.positions @ rot_w.T + t, atol=1e-6)


def test_shooting_validation(demo, blocked):
    lin, p0, frame0, _ = demo
    with pytest.raises(ValueError):
        shoot_single_homotopy(lin, p0, frame0, blocked, num_samples=1)
    with pytest.raises(ValueError):
        shoot_single_homotopy(lin, p0, frame0, blocked, rounds=0)
    with pytest.raises(ValueError):
        shoot_single_homotopy(lin, p0, frame0, blocked, ess_fraction=0.0)
    with pytest.raises(ValueError):
        shoot_single_homotopy(lin, p0, frame0, blocked, theta_mean=np.zeros(3))
    with pytest.raises(ValueError):
        homotopy_seed(BendBasis(), "log_m")


# ------------------------------------------------- collision flag guard rails


def _boundary(pos):
    q = np.array([1.0, 0.0, 0.0, 0.0])
    return {"position": pos[0], "quaternion": q}, {"position": pos[-1], "quaternion": q}


def test_ipopt_generate_trajectory_rejects_collision_flag(demo):
    _, _, _, pos = demo
    q = np.tile([1.0, 0.0, 0.0, 0.0], (len(pos), 1))
    start, goal = _boundary(pos)
    with pytest.raises(NotImplementedError, match="bend_to_clearance"):
        generate_trajectory_ipopt(pos, q, start, goal, 30, enable_collision_constraints=True)


@pytest.mark.parametrize("backend", ["auto", "fatrop", "ipopt", "cusadi", "interpolation"])
def test_facade_rejects_collision_flag_on_every_backend(demo, backend):
    _, _, _, pos = demo
    q = np.tile([1.0, 0.0, 0.0, 0.0], (len(pos), 1))
    start, goal = _boundary(pos)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(NotImplementedError, match="bend_to_clearance"):
            generate_trajectory(
                pos, q, start, goal, 30, backend=backend, enable_collision_constraints=True
            )
