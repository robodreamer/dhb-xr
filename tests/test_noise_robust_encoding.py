"""Noise-robust preprocessing: Savitzky-Golay arc-length smoothing and SVD initial frames."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Rot

from dhb_xr.core import geometry as geom
from dhb_xr.core.types import DHBMethod, EncodingMethod
from dhb_xr.decoder.dhb_dr import decode_dhb_dr
from dhb_xr.encoder.dhb_dr import encode_dhb_dr
from dhb_xr.encoder.dhb_ti import encode_dhb_dr_ti, encode_dhb_qr_ti
from dhb_xr.preprocessing import (
    TrajectoryPreprocessor,
    estimate_noise_sigma,
    savgol_smooth_trajectory,
    smooth_and_resample_by_arclength,
)


def _quat(rotation: Rot) -> np.ndarray:
    """scipy rotation -> wxyz quaternion."""
    return rotation.as_quat()[[3, 0, 1, 2]]


def _identity_quats(n: int) -> np.ndarray:
    return np.tile([1.0, 0.0, 0.0, 0.0], (n, 1))


def _transform(positions, quats, rotation, translation):
    moved_p = positions @ rotation.T + translation
    moved_q = np.array([geom.rot_to_quat(rotation @ geom.quat_to_rot(q)) for q in quats])
    return moved_p, moved_q


def _straight_start_path(n: int = 60):
    """Exactly straight for the first 20% of the path, then bends in 3D."""
    s = np.linspace(0.0, 1.0, n)
    positions = np.stack(
        [
            s,
            np.where(s > 0.2, (s - 0.2) ** 2, 0.0),
            np.where(s > 0.3, 0.3 * (s - 0.3) ** 3, 0.0),
        ],
        axis=1,
    )
    quats = np.array(
        [_quat(Rot.from_rotvec([0.3 * np.sin(3 * x), 0.2 * x, 0.5 * x**2])) for x in s]
    )
    return positions, quats


def _wavy_path(n: int = 300):
    s = np.linspace(0.0, 1.0, n)
    return np.stack([0.4 * s, 0.1 * np.sin(2 * np.pi * s), 0.05 * np.sin(4 * np.pi * s)], axis=1)


def _angle_deg(a, b):
    c = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def _max_invariant_diff(a, b):
    return max(
        np.abs(a["linear_motion_invariants"] - b["linear_motion_invariants"]).max(),
        np.abs(a["angular_motion_invariants"] - b["angular_motion_invariants"]).max(),
    )


# --------------------------------------------------------------------------- SVD frame


def test_svd_frame_is_rotation_and_rigid_equivariant():
    rng = np.random.default_rng(0)
    positions = np.cumsum(rng.normal(0.0, 0.01, (40, 3)), axis=0)
    frame = geom.estimate_initial_frame_svd(positions)
    np.testing.assert_allclose(frame.T @ frame, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(frame), 1.0)
    for _ in range(10):
        rotation = Rot.random(random_state=rng).as_matrix()
        moved = positions @ rotation.T + rng.normal(size=3)
        np.testing.assert_allclose(
            geom.estimate_initial_frame_svd(moved), rotation @ frame, atol=1e-10
        )


def test_svd_tangent_beats_two_sample_tangent_on_noisy_gentle_curve():
    rng = np.random.default_rng(1)
    n, ds, radius, sigma = 120, 0.005, 0.5, 0.001
    s = np.arange(n) * ds
    clean = np.stack(
        [radius * np.sin(s / radius), radius * (1 - np.cos(s / radius)), 0 * s], axis=1
    )
    true_tangent = np.array([1.0, 0.0, 0.0])
    two_sample, svd = [], []
    for _ in range(100):
        noisy = clean + rng.normal(0.0, sigma, clean.shape)
        two_sample.append(_angle_deg(noisy[1] - noisy[0], true_tangent))
        frame = geom.estimate_initial_frame_svd(noisy, 8)
        svd.append(_angle_deg(frame[:, 0], true_tangent))
    assert np.mean(svd) <= 3.0
    assert np.mean(two_sample) >= 3.0 * np.mean(svd)


def test_svd_frame_grows_window_over_straight_start():
    positions, _ = _straight_start_path()
    frame, info = geom.estimate_initial_frame_svd(positions, 8, return_info=True)
    assert info["frame_gauge"] == "svd"
    assert info["window_used"] > 8
    assert info["singular_ratio"] >= 0.05
    np.testing.assert_allclose(frame[:, 0], [1.0, 0.0, 0.0], atol=1e-12)


@pytest.mark.parametrize(
    "positions",
    [
        np.stack([np.linspace(0, 1, 30), np.zeros(30), np.zeros(30)], axis=1),
        np.zeros((12, 3)),
    ],
    ids=["straight", "stationary"],
)
def test_svd_frame_degenerate_inputs_fall_back_without_nan(positions):
    frame, info = geom.estimate_initial_frame_svd(positions, return_info=True)
    assert np.all(np.isfinite(frame))
    assert info["frame_gauge"] == "fallback"
    np.testing.assert_allclose(frame.T @ frame, np.eye(3), atol=1e-12)


def test_svd_frame_keeps_given_tangent():
    rng = np.random.default_rng(2)
    positions = np.cumsum(rng.normal(0.0, 0.01, (20, 3)), axis=0)
    tangent = positions[1] - positions[0]
    frame = geom.estimate_initial_frame_svd(positions, tangent=tangent)
    np.testing.assert_allclose(frame[:, 0], tangent / np.linalg.norm(tangent), atol=1e-12)


def test_svd_frame_rejects_bad_arguments():
    with pytest.raises(ValueError):
        geom.estimate_initial_frame_svd(np.zeros((1, 3)))
    with pytest.raises(ValueError):
        geom.estimate_initial_frame_svd(np.zeros((10, 3)), window=2)
    with pytest.raises(ValueError):
        geom.estimate_initial_frame_svd(np.ones((10, 3)), tangent=np.zeros(3))


# --------------------------------------------------------------------------- encoder


def _encode(positions, quats, **kw):
    return encode_dhb_dr(
        positions,
        quats,
        method=EncodingMethod.POSITION,
        use_default_initial_frames=False,
        dhb_method=DHBMethod.DOUBLE_REFLECTION,
        **kw,
    )


def _invariance_gap(positions, quats, encode, trials=20, seed=3):
    rng = np.random.default_rng(seed)
    reference = encode(positions, quats)
    worst = 0.0
    for _ in range(trials):
        rotation = Rot.random(random_state=rng).as_matrix()
        moved = encode(*_transform(positions, quats, rotation, rng.normal(size=3)))
        worst = max(worst, _max_invariant_diff(reference, moved))
    return worst


def test_svd_initial_frame_closes_straight_start_invariance_gap():
    positions, quats = _straight_start_path()
    legacy_gap = _invariance_gap(positions, quats, lambda p, q: _encode(p, q))
    svd_gap = _invariance_gap(
        positions, quats, lambda p, q: _encode(p, q, initial_frame_method="svd")
    )
    # The difference-based gauge depends on world axes when the first two
    # displacements are parallel; the SVD gauge does not.
    assert legacy_gap > 1e-2
    assert svd_gap < 1e-9


def test_svd_initial_frame_invariant_on_noisy_trajectory():
    rng = np.random.default_rng(4)
    positions, quats = _straight_start_path()
    noisy = positions + rng.normal(0.0, 0.001, positions.shape)
    gap = _invariance_gap(noisy, quats, lambda p, q: _encode(p, q, initial_frame_method="svd"))
    assert gap < 1e-9


@pytest.mark.parametrize("single_axis", [False, True])
def test_svd_initial_frame_round_trip_is_exact(single_axis):
    positions, quats = _straight_start_path()
    if single_axis:
        # Regression: a constant rotation axis not orthogonal to world y must still
        # give an orthonormal, decodable angular initial frame.
        s = np.linspace(0.0, 1.0, len(positions))
        quats = np.array([_quat(Rot.from_rotvec([0.4 * x, 0.4 * x, 0.2 * x])) for x in s])
    enc = _encode(positions, quats, initial_frame_method="svd")
    angular = enc["angular_frame_initial"][:3, :3]
    linear = enc["linear_frame_initial"][:3, :3]
    for frame in (angular, linear):
        np.testing.assert_allclose(frame.T @ frame, np.eye(3), atol=1e-9)
        assert np.isclose(np.linalg.det(frame), 1.0)
    dec = decode_dhb_dr(
        enc["linear_motion_invariants"],
        enc["angular_motion_invariants"],
        enc["initial_pose"],
        method=EncodingMethod.POSITION,
        dhb_method=DHBMethod.DOUBLE_REFLECTION,
        drop_padded=False,
        initial_linear_frame=linear,
        initial_angular_frame=angular,
    )
    np.testing.assert_allclose(dec["positions"], positions, atol=1e-10)
    alignment = np.abs(np.sum(dec["quaternions"] * quats, axis=1))
    assert float(2.0 * np.arccos(np.clip(alignment, 0.0, 1.0)).max()) < 1e-6


def test_svd_initial_frame_reports_info_and_keeps_tangent():
    positions, quats = _straight_start_path()
    enc = _encode(positions, quats, initial_frame_method="svd")
    info = enc["initial_frame_info"]
    assert info["method"] == "svd" and info["frame_gauge"] == "svd"
    first = positions[1] - positions[0]
    np.testing.assert_allclose(
        enc["linear_frame_initial"][:3, 0], first / np.linalg.norm(first), atol=1e-12
    )


def test_injected_initial_linear_frame_sets_the_gauge():
    positions, quats = _straight_start_path()
    svd = _encode(positions, quats, initial_frame_method="svd")
    injected = _encode(positions, quats, initial_linear_frame=svd["linear_frame_initial"])
    assert injected["initial_frame_info"]["method"] == "injected"
    assert _max_invariant_diff(svd, injected) < 1e-12


def test_default_encoding_is_unchanged():
    positions, quats = _straight_start_path()
    default = _encode(positions, quats)
    explicit = _encode(positions, quats, initial_frame_method="difference")
    assert "initial_frame_info" not in default
    assert _max_invariant_diff(default, explicit) == 0.0
    legacy = encode_dhb_dr(positions, quats, method=EncodingMethod.POSITION)
    assert legacy["linear_motion_invariants"].shape == (len(positions) + 2, 4)
    assert "initial_frame_info" not in legacy


@pytest.mark.parametrize(
    "kwargs",
    [
        {"use_default_initial_frames": True, "initial_frame_method": "svd"},
        {"use_default_initial_frames": True, "initial_linear_frame": np.eye(3)},
        {"use_default_initial_frames": False, "initial_frame_method": "pca"},
        {
            "use_default_initial_frames": False,
            "initial_frame_method": "svd",
            "initial_linear_frame": np.eye(3),
        },
        {"use_default_initial_frames": False, "initial_linear_frame": 2.0 * np.eye(3)},
        {"use_default_initial_frames": False, "initial_linear_frame": np.eye(2)},
    ],
)
def test_initial_frame_options_reject_invalid_combinations(kwargs):
    positions, quats = _straight_start_path(20)
    with pytest.raises(ValueError):
        encode_dhb_dr(positions, quats, method=EncodingMethod.POSITION, **kwargs)


def test_svd_initial_frame_works_with_original_method():
    positions, quats = _straight_start_path()
    gap = _invariance_gap(
        positions,
        quats,
        lambda p, q: encode_dhb_dr(
            p, q, method=EncodingMethod.POSITION, use_default_initial_frames=False,
            dhb_method=DHBMethod.ORIGINAL, initial_frame_method="svd",
        ),
        trials=5,
    )
    assert gap < 1e-8


# --------------------------------------------------------------------------- smoothing


def test_estimate_noise_sigma_recovers_white_noise_level():
    rng = np.random.default_rng(5)
    clean = _wavy_path()
    for sigma in (0.0005, 0.002):
        noisy = clean + rng.normal(0.0, sigma, clean.shape)
        assert abs(estimate_noise_sigma(noisy) - sigma) < 0.2 * sigma
    assert estimate_noise_sigma(clean) < 1e-4
    assert estimate_noise_sigma(clean[:2]) == 0.0


def test_savgol_smoothing_is_rigid_equivariant():
    rng = np.random.default_rng(6)
    positions = _wavy_path(120) + rng.normal(0.0, 0.001, (120, 3))
    quats = np.array(
        [
            _quat(Rot.from_rotvec(rng.normal(0, 0.01, 3)) * Rot.from_rotvec([0, 0, 0.02 * i]))
            for i in range(120)
        ]
    )
    pos_s, quat_s = savgol_smooth_trajectory(positions, quats, 21, 3)
    rotation = Rot.random(random_state=rng).as_matrix()
    translation = rng.normal(size=3)
    moved_p, moved_q = _transform(positions, quats, rotation, translation)
    pos_m, quat_m = savgol_smooth_trajectory(moved_p, moved_q, 21, 3)
    expected_p, expected_q = _transform(pos_s, quat_s, rotation, translation)
    np.testing.assert_allclose(pos_m, expected_p, atol=1e-10)
    np.testing.assert_allclose(np.abs(np.sum(quat_m * expected_q, axis=1)), 1.0, atol=1e-10)


def test_so3_smoothing_handles_rotation_through_pi():
    rng = np.random.default_rng(7)
    n = 200
    angles = np.linspace(2.6, 3.7, n)
    clean = np.array([_quat(Rot.from_rotvec([0, 0, a])) for a in angles])
    noisy = np.array(
        [
            _quat(Rot.from_rotvec(rng.normal(0, np.radians(0.5), 3)) * Rot.from_rotvec([0, 0, a]))
            for a in angles
        ]
    )
    positions = np.arange(n)[:, None] * np.array([1e-3, 0.0, 0.0])
    _, smoothed = savgol_smooth_trajectory(positions, noisy, 31, 3)

    def geodesic_deg(a, b):
        return np.degrees(2 * np.arccos(np.clip(np.abs(np.sum(a * b, axis=1)), 0, 1)))

    assert geodesic_deg(smoothed, clean).max() < 1.0
    assert geodesic_deg(smoothed, clean).mean() < 0.5 * geodesic_deg(noisy, clean).mean()
    np.testing.assert_allclose(np.linalg.norm(smoothed, axis=1), 1.0, atol=1e-12)


def test_arclength_measured_after_smoothing_removes_noise_bias():
    rng = np.random.default_rng(8)
    clean = _wavy_path()
    true_length = np.linalg.norm(np.diff(clean, axis=0), axis=1).sum()
    noisy = clean + rng.normal(0.0, 0.002, clean.shape)
    pos_m, quat_m, info = smooth_and_resample_by_arclength(
        noisy, _identity_quats(len(noisy)), num_samples=60, window=31
    )
    assert pos_m.shape == (60, 3) and quat_m.shape == (60, 4)
    assert info["arc_length_raw"] > 1.5 * true_length
    assert abs(info["arc_length_smoothed"] / true_length - 1.0) < 0.02
    steps = np.linalg.norm(np.diff(pos_m, axis=0), axis=1)
    assert steps.std() / steps.mean() < 0.02
    assert info["smoothing_applied"] and info["window"] == 31
    assert abs(info["noise_sigma"] - 0.002) < 0.0005


def _bend_angles(positions):
    enc = _encode(positions, _identity_quats(len(positions)))
    linear = enc["linear_motion_invariants"]
    return np.linalg.norm(linear[:, 2:4], axis=1)[2:-4]


def _raw_arclength_resample(positions, m):
    d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(positions, axis=0), axis=1))]
    u = np.linspace(0.0, d[-1], m)
    return np.stack([np.interp(u, d, positions[:, j]) for j in range(3)], axis=1)


@pytest.mark.parametrize("sigma", [0.0005, 0.002])
def test_smoothing_cuts_bend_angle_error_at_least_fivefold(sigma):
    rng = np.random.default_rng(9)
    clean = _wavy_path()
    reference = _bend_angles(_raw_arclength_resample(clean, 60))
    raw_err, smooth_err = [], []
    for _ in range(5):
        noisy = clean + rng.normal(0.0, sigma, clean.shape)
        raw_bend = _bend_angles(_raw_arclength_resample(noisy, 60))
        raw_err.append(np.sqrt(np.mean((raw_bend - reference) ** 2)))
        pos_m, _, _ = smooth_and_resample_by_arclength(
            noisy, _identity_quats(len(noisy)), num_samples=60
        )
        smooth_err.append(np.sqrt(np.mean((_bend_angles(pos_m) - reference) ** 2)))
    assert np.mean(raw_err) >= 5.0 * np.mean(smooth_err)


def test_smoothing_clean_path_stays_close_to_raw():
    clean = _wavy_path()
    pos_m, _, info = smooth_and_resample_by_arclength(clean, _identity_quats(len(clean)))
    raw = _raw_arclength_resample(clean, len(clean))
    assert np.abs(pos_m - raw).max() < 1e-3
    assert abs(info["arc_length_change_pct"]) < 0.1


def test_smoothing_short_inputs_shrink_or_skip_window():
    positions = np.cumsum(np.full((9, 3), 0.01), axis=0)
    pos_s, _ = savgol_smooth_trajectory(positions, _identity_quats(9), 31, 3)
    np.testing.assert_allclose(pos_s, positions, atol=1e-12)  # linear data is preserved
    _, _, info = smooth_and_resample_by_arclength(positions, _identity_quats(9), window=31)
    assert info["window"] == 9
    tiny = positions[:3]
    pos_t, quat_t, info_t = smooth_and_resample_by_arclength(tiny, _identity_quats(3), window=31)
    assert not info_t["smoothing_applied"] and info_t["window"] == 0
    assert np.all(np.isfinite(pos_t)) and np.all(np.isfinite(quat_t))


@pytest.mark.parametrize("window, order", [(30, 3), (1, 0), (5, 5), (5, -1)])
def test_smoothing_rejects_invalid_window(window, order):
    positions = _wavy_path(40)
    with pytest.raises(ValueError):
        savgol_smooth_trajectory(positions, _identity_quats(40), window, order)


# --------------------------------------------------------------------------- integration


def test_preprocessor_defaults_unchanged_and_savgol_opt_in():
    rng = np.random.default_rng(10)
    positions = _wavy_path(120) + rng.normal(0.0, 0.001, (120, 3))
    quats = _identity_quats(120)
    default = TrajectoryPreprocessor().process(positions, quats)
    assert default.savgol_window == 0 and default.arc_length_info is None
    assert len(default.positions) == 120
    smoothed = TrajectoryPreprocessor(
        align_to_x=False, savgol_window=21, arclength_samples=50
    ).process(positions, quats)
    assert smoothed.positions.shape == (50, 3)
    assert smoothed.was_smoothed and smoothed.savgol_window == 21
    assert smoothed.arc_length_info["num_samples"] == 50
    with pytest.raises(ValueError):
        TrajectoryPreprocessor(arclength_samples=50)
    with pytest.raises(ValueError):
        TrajectoryPreprocessor(savgol_window=20)


def test_dhb_ti_savgol_is_opt_in_and_reduces_noise_sensitivity():
    rng = np.random.default_rng(11)
    clean = _wavy_path()
    quats = _identity_quats(len(clean))
    noisy = clean + rng.normal(0.0, 0.001, clean.shape)
    kw = dict(M=60, progress_kind="translation", use_default_initial_frames=False)
    base_default = encode_dhb_dr_ti(noisy, quats, **kw)
    base_none = encode_dhb_dr_ti(noisy, quats, savgol_window=None, **kw)
    assert _max_invariant_diff(base_default, base_none) == 0.0
    reference = encode_dhb_dr_ti(clean, quats, **kw)["linear_motion_invariants"]
    raw = base_default["linear_motion_invariants"]
    smooth = encode_dhb_dr_ti(
        noisy, quats, savgol_window=31, initial_frame_method="svd", **kw
    )["linear_motion_invariants"]

    def bend(linear):  # gauge-independent per-step bend angle
        return np.linalg.norm(linear[2:-4, 2:4], axis=1)

    raw_err = np.sqrt(np.mean((bend(raw) - bend(reference)) ** 2))
    smooth_err = np.sqrt(np.mean((bend(smooth) - bend(reference)) ** 2))
    assert smooth_err * 3.0 < raw_err
    qr = encode_dhb_qr_ti(noisy, quats, M=60, progress_kind="translation", savgol_window=31)
    assert np.all(np.isfinite(qr["linear_motion_invariants"]))
