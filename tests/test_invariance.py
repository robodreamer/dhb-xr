"""Tests for SE(3) invariance property of DHB invariants."""

import numpy as np
import pytest
from dhb_xr.encoder.dhb_dr import encode_dhb_dr
from dhb_xr.decoder.dhb_dr import decode_dhb_dr
from dhb_xr.core.types import DHBMethod, EncodingMethod
from dhb_xr.core import geometry as geom


def random_se3():
    """Random SE(3) transform: rotation R, translation t."""
    axis = np.random.randn(3)
    axis /= np.linalg.norm(axis)
    angle = np.random.uniform(0, np.pi)
    R = geom.axis_angle_to_rot(axis * angle)
    t = np.random.randn(3) * 0.5
    return R, t


def apply_se3_to_trajectory(positions, quaternions, R, t):
    """Apply global SE(3) to trajectory: p' = R@p + t, R' = R_global @ R_local so q' = rot_to_quat(R @ quat_to_rot(q))."""
    positions = np.asarray(positions)
    quaternions = np.asarray(quaternions)
    p_new = (R @ positions.T).T + t
    q_new = np.array([geom.rot_to_quat(R @ geom.quat_to_rot(q)) for q in quaternions])
    return p_new, q_new


def test_se3_invariance():
    """Invariant magnitudes (first column) should be SE(3) invariant; relative rotations may differ by representation."""
    n = 40
    np.random.seed(123)
    positions = np.cumsum(np.random.randn(n, 3) * 0.02, axis=0)
    quats = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (n, 1))
    out1 = encode_dhb_dr(
        positions, quats,
        method=EncodingMethod.POSITION, use_default_initial_frames=True, dhb_method=DHBMethod.DOUBLE_REFLECTION,
    )
    R, t = random_se3()
    p2, q2 = apply_se3_to_trajectory(positions, quats, R, t)
    out2 = encode_dhb_dr(
        p2, q2,
        method=EncodingMethod.POSITION, use_default_initial_frames=True, dhb_method=DHBMethod.DOUBLE_REFLECTION,
    )
    # Magnitudes (first column of each component) are inner products and should match
    np.testing.assert_allclose(
        out1["linear_motion_invariants"][:, 0],
        out2["linear_motion_invariants"][:, 0],
        atol=1e-5,
        err_msg="Linear magnitude should be SE(3) invariant",
    )
    np.testing.assert_allclose(
        out1["angular_motion_invariants"][:, 0],
        out2["angular_motion_invariants"][:, 0],
        atol=1e-5,
        err_msg="Angular magnitude should be SE(3) invariant",
    )


# --- Trajectory-relative initial frames (default) ---------------------------


def _random_rotation(rng):
    axis = rng.standard_normal(3)
    axis /= np.linalg.norm(axis)
    return geom.axis_angle_to_rot(axis * rng.uniform(0.1, np.pi))


def _curved_path(n=60):
    """Curved path whose orientation turns about a changing axis."""
    s = np.linspace(0.0, 1.0, n)
    positions = np.column_stack(
        [0.3 * np.sin(2 * np.pi * s), 0.15 * np.sin(4 * np.pi * s), 0.2 * s]
    )
    quats = np.array(
        [geom.axis_angle_to_quat([0.4 * np.sin(3 * v), -0.3 * v, 0.6 * v**2]) for v in s]
    )
    return positions, quats


def _encode(positions, quats, use_default_initial_frames):
    return encode_dhb_dr(
        positions,
        quats,
        method=EncodingMethod.POSITION,
        use_default_initial_frames=use_default_initial_frames,
        dhb_method=DHBMethod.DOUBLE_REFLECTION,
    )


def test_trajectory_relative_frames_make_every_invariant_se3_invariant():
    """With trajectory-relative frames, linear row 1 and all other rows are invariant."""
    rng = np.random.default_rng(7)
    positions, quats = _curved_path()
    reference = _encode(positions, quats, use_default_initial_frames=False)
    assert reference["linear_motion_invariants"].shape == (len(positions), 4)
    max_row1 = 0.0
    max_any = 0.0
    for _ in range(25):
        rotation = _random_rotation(rng)
        t = rng.standard_normal(3) * 0.5
        p2, q2 = apply_se3_to_trajectory(positions, quats, rotation, t)
        moved = _encode(p2, q2, use_default_initial_frames=False)
        lin_diff = np.abs(moved["linear_motion_invariants"] - reference["linear_motion_invariants"])
        ang_diff = np.abs(
            moved["angular_motion_invariants"] - reference["angular_motion_invariants"]
        )
        max_row1 = max(max_row1, lin_diff[0].max())
        max_any = max(max_any, lin_diff.max(), ang_diff.max())
    assert max_row1 < 1e-6
    assert max_any < 1e-6


def test_default_initial_frames_opt_in_keeps_legacy_world_dependent_encoding():
    """Explicit legacy opt-in still pads two rows and still leaks world orientation."""
    rng = np.random.default_rng(11)
    positions, quats = _curved_path()
    legacy = _encode(positions, quats, use_default_initial_frames=True)
    assert legacy["linear_motion_invariants"].shape == (len(positions) + 2, 4)
    np.testing.assert_allclose(legacy["linear_frame_initial"], np.eye(4))
    rotation = _random_rotation(rng)
    p2, q2 = apply_se3_to_trajectory(positions, quats, rotation, np.zeros(3))
    moved = _encode(p2, q2, use_default_initial_frames=True)
    # Identity-axis initial frames carry the world orientation into the linear channel.
    leak = np.abs(moved["linear_motion_invariants"] - legacy["linear_motion_invariants"])
    assert leak.max() > 1e-2


def test_trajectory_relative_round_trip_decode_under_random_se3():
    rng = np.random.default_rng(3)
    positions, quats = _curved_path()
    for _ in range(5):
        p2, q2 = apply_se3_to_trajectory(
            positions, quats, _random_rotation(rng), rng.standard_normal(3)
        )
        enc = _encode(p2, q2, use_default_initial_frames=False)
        dec = decode_dhb_dr(
            enc["linear_motion_invariants"],
            enc["angular_motion_invariants"],
            enc["initial_pose"],
            method=EncodingMethod.POSITION,
            dhb_method=DHBMethod.DOUBLE_REFLECTION,
            drop_padded=False,
            initial_linear_frame=enc["linear_frame_initial"][:3, :3],
            initial_angular_frame=enc["angular_frame_initial"][:3, :3],
        )
        assert np.abs(dec["positions"] - p2).max() < 1e-5


def test_constant_axis_rotation_yields_decodable_angular_initial_frame():
    """Rotation about one oblique axis must still give an orthonormal angular frame."""
    n = 40
    s = np.linspace(0.0, 1.0, n)
    positions = np.column_stack([s, 0.1 * np.sin(np.pi * s), 0.05 * s**2])
    axis = np.array([0.3, 0.8, -0.5]) / np.linalg.norm([0.3, 0.8, -0.5])
    quats = np.array([geom.axis_angle_to_quat(axis * 0.9 * v) for v in s])
    enc = _encode(positions, quats, use_default_initial_frames=False)
    frame = enc["angular_frame_initial"][:3, :3]
    np.testing.assert_allclose(frame.T @ frame, np.eye(3), atol=1e-9)
    assert np.isclose(np.linalg.det(frame), 1.0)
    dec = decode_dhb_dr(
        enc["linear_motion_invariants"],
        enc["angular_motion_invariants"],
        enc["initial_pose"],
        method=EncodingMethod.POSITION,
        dhb_method=DHBMethod.DOUBLE_REFLECTION,
        drop_padded=False,
        initial_linear_frame=enc["linear_frame_initial"][:3, :3],
        initial_angular_frame=frame,
    )
    assert np.abs(dec["positions"] - positions).max() < 1e-5
    quat_err = [
        min(np.linalg.norm(a - b), np.linalg.norm(a + b)) for a, b in zip(dec["quaternions"], quats)
    ]
    assert max(quat_err) < 1e-6
