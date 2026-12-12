"""Bimanual relative-pose coupling: raw T_L^-1 T_R on an arc-length phase."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from dhb_xr.primitives import (
    ActionTiming,
    AnalyticPrimitiveSource,
    BimanualAnchor,
    BimanualCandidatePair,
    BimanualCoupledSource,
    BimanualCoupling,
    BimanualMotionPath,
    BimanualSkillCapsule,
    EndEffectorCommand,
    EndEffectorCommandType,
    EvidenceLevel,
    MotionPath,
    ObjectCentricSkillCapsule,
    PrimitiveContractError,
    PrimitiveEvidence,
    PrimitiveFamily,
    PrimitiveRequest,
    ScheduledEndEffectorAction,
    coupled_arc_length,
    decode_bimanual,
    encode_bimanual,
    minimum_jerk_path,
    object_relative_motion,
    pose_errors,
    relative_pose_motion,
    retarget_bimanual,
)
from dhb_xr.primitives.skill_capsule import (
    build_multiscale_dhb_descriptor,
    motion_in_initial_frame,
)

PROVENANCE = {
    "source_uri": "synthetic://bimanual",
    "source_revision": "test",
    "action_convention": "absolute_tcp",
    "license_id": "MIT",
}
EVIDENCE = PrimitiveEvidence(EvidenceLevel.PLANNED, "synthetic bimanual fixture")


def _quat(rotation: Rotation) -> np.ndarray:
    return rotation.as_quat()[..., [3, 0, 1, 2]]


def _path(positions, rotation, timestamps, frame_id="world") -> MotionPath:
    return MotionPath(positions, _quat(rotation), timestamps, frame_id=frame_id)


def _compose_with(base_p, base_r, offset_p, offset_r):
    return base_p + base_r.apply(offset_p), base_r * offset_r


def _carry(samples: int = 80, warp=None) -> BimanualMotionPath:
    """Both hands hold a 30 cm box carried along a helix (rigid carry)."""

    tau = np.linspace(0.0, 1.0, samples)
    u = tau if warp is None else warp(tau)
    box_p = np.column_stack(
        [
            0.5 + 0.3 * np.cos(1.5 * np.pi * u),
            0.3 * np.sin(1.5 * np.pi * u),
            0.4 + 0.25 * u,
        ]
    )
    box_r = Rotation.from_rotvec(np.outer(u, [0.2, 0.4, 0.9]))
    left_p, left_r = _compose_with(
        box_p, box_r, np.array([0.0, -0.15, 0.0]), Rotation.from_rotvec([np.pi / 2, 0.0, 0.0])
    )
    right_p, right_r = _compose_with(
        box_p, box_r, np.array([0.0, 0.15, 0.0]), Rotation.from_rotvec([-np.pi / 2, 0.0, 0.0])
    )
    timestamps = 3.0 * tau
    return BimanualMotionPath(
        _path(left_p, left_r, timestamps), _path(right_p, right_r, timestamps)
    )


def _handover(samples: int = 80, warp=None, midpoint_drift: float = 0.0) -> BimanualMotionPath:
    """Hands approach each other; the right hand turns 90 degrees to meet."""

    tau = np.linspace(0.0, 1.0, samples)
    u = tau if warp is None else warp(tau)
    center = np.array([0.6, 0.0, 0.9]) + np.outer(u, [0.0, 0.0, midpoint_drift])
    gap = 0.5 - 0.44 * (3 * u**2 - 2 * u**3)
    left_p = center - np.outer(gap / 2.0, [1.0, 0.0, 0.0])
    right_p = center + np.outer(gap / 2.0, [1.0, 0.0, 0.0])
    left_r = Rotation.from_rotvec(np.outer(u, [0.0, 0.0, 0.3]))
    right_r = Rotation.from_rotvec(np.outer(u, [np.pi / 2, 0.0, -0.3]))
    timestamps = 2.0 * tau
    return BimanualMotionPath(
        _path(left_p, left_r, timestamps), _path(right_p, right_r, timestamps)
    )


def _generic(samples: int = 60, warp=None) -> BimanualMotionPath:
    tau = np.linspace(0.0, 1.0, samples)
    u = tau if warp is None else warp(tau)
    left_p = np.column_stack([0.3 * np.cos(2 * u), 0.3 * np.sin(2 * u), 0.2 * u])
    left_r = Rotation.from_rotvec(np.outer(u, [0.3, 0.5, -0.2]))
    right_p = left_p + np.column_stack([0.1 + 0.2 * u, 0.3 * np.ones_like(u), 0.05 * u])
    right_r = Rotation.from_rotvec(np.outer(u, [-0.4, 1.2, 0.6])) * Rotation.from_rotvec(
        [0.2, 0.1, 2.0]
    )
    timestamps = 2.0 * tau
    return BimanualMotionPath(
        _path(left_p, left_r, timestamps), _path(right_p, right_r, timestamps)
    )


def _transformed(path: MotionPath, rotation: Rotation, translation: np.ndarray) -> MotionPath:
    orientation = Rotation.from_quat(path.quaternions_wxyz[:, [1, 2, 3, 0]])
    return _path(
        rotation.apply(path.positions) + translation,
        rotation * orientation,
        path.timestamps_s,
        path.frame_id,
    )


def _transformed_pair(pair: BimanualMotionPath, rotation, translation) -> BimanualMotionPath:
    return BimanualMotionPath(
        _transformed(pair.left, rotation, translation),
        _transformed(pair.right, rotation, translation),
    )


def _max_errors(expected: MotionPath, actual: MotionPath) -> tuple[float, float]:
    position, rotation = pose_errors(expected, actual)
    return float(np.max(position)), float(np.max(rotation))


def _object_offset() -> np.ndarray:
    offset = np.eye(4)
    offset[:3, :3] = Rotation.from_rotvec([0.3, -1.0, 2.0]).as_matrix()
    offset[:3, 3] = [0.1, 0.2, 0.15]
    return offset


# --- relative pose and world invariance ---------------------------------------


def test_relative_pose_matches_object_relative_motion():
    pair = _generic()
    relative = relative_pose_motion(pair.left, pair.right)
    reference = object_relative_motion(pair.right, pair.left)
    assert relative.frame_id == "left_tcp"
    assert max(_max_errors(reference, relative)) <= 1e-12


def test_relative_pose_is_invariant_to_100_random_world_transforms():
    pair = _generic()
    reference = relative_pose_motion(pair.left, pair.right)
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(100):
        rotation = Rotation.random(random_state=rng)
        translation = rng.uniform(-2.0, 2.0, 3)
        moved = _transformed_pair(pair, rotation, translation)
        worst = max(worst, *_max_errors(reference, relative_pose_motion(moved.left, moved.right)))
    assert worst <= 1e-12


@pytest.mark.parametrize("anchor", ["midpoint", "left", "right", "object"])
def test_coupling_is_world_invariant_and_anchor_is_equivariant(anchor):
    pair = _generic()
    offset = _object_offset() if anchor == "object" else None
    base = encode_bimanual(pair.left, pair.right, anchor=anchor, object_offset=offset, samples=50)
    rng = np.random.default_rng(1)
    for _ in range(20):
        rotation = Rotation.random(random_state=rng)
        translation = rng.uniform(-2.0, 2.0, 3)
        moved = _transformed_pair(pair, rotation, translation)
        coupling = encode_bimanual(
            moved.left, moved.right, anchor=anchor, object_offset=offset, samples=50
        )
        assert max(_max_errors(base.relative_motion, coupling.relative_motion)) <= 1e-12
        assert np.max(np.abs(base.phases - coupling.phases)) <= 1e-12
        assert (
            np.max(np.abs(base.anchor_motion.timestamps_s - coupling.anchor_motion.timestamps_s))
            <= 1e-12
        )
        expected_anchor = _transformed(base.anchor_motion, rotation, translation)
        assert max(_max_errors(expected_anchor, coupling.anchor_motion)) <= 1e-12


def test_canonical_anchor_path_is_world_invariant():
    """The anchor handed to the DHB descriptor is identical in every world pose.

    The capsule descriptor encodes the anchor in its initial pose, so its input
    must not depend on where the bimanual task happened.
    """

    pair = _carry()
    base = encode_bimanual(pair.left, pair.right, samples=60)
    canonical = motion_in_initial_frame(base.anchor_motion)
    descriptor = build_multiscale_dhb_descriptor(canonical)
    rng = np.random.default_rng(2)
    for _ in range(20):
        moved = _transformed_pair(
            pair, Rotation.random(random_state=rng), rng.uniform(-2.0, 2.0, 3)
        )
        coupling = encode_bimanual(moved.left, moved.right, samples=60)
        moved_canonical = motion_in_initial_frame(coupling.anchor_motion)
        assert max(_max_errors(canonical, moved_canonical)) <= 1e-12
        moved_descriptor = build_multiscale_dhb_descriptor(moved_canonical)
        for first, second in zip(descriptor.windows, moved_descriptor.windows, strict=True):
            assert np.max(np.abs(first.invariants - second.invariants)) <= 1e-9


def test_midpoint_of_opposed_grasp_is_equivariant_at_a_half_turn():
    pair = _carry()
    base = encode_bimanual(pair.left, pair.right, samples=40)
    assert base.relative_drift[1] <= 1e-12
    rng = np.random.default_rng(3)
    for _ in range(100):
        rotation = Rotation.random(random_state=rng)
        translation = rng.uniform(-2.0, 2.0, 3)
        moved = _transformed_pair(pair, rotation, translation)
        coupling = encode_bimanual(moved.left, moved.right, samples=40)
        expected = _transformed(base.anchor_motion, rotation, translation)
        assert max(_max_errors(expected, coupling.anchor_motion)) <= 1e-12


# --- reconstruction ------------------------------------------------------------


@pytest.mark.parametrize("anchor", ["midpoint", "left", "right", "object"])
def test_encode_decode_round_trip_is_exact(anchor):
    pair = _generic()
    offset = _object_offset() if anchor == "object" else None
    coupling = encode_bimanual(pair.left, pair.right, anchor=anchor, object_offset=offset)
    decoded = decode_bimanual(coupling)
    assert coupling.anchor == BimanualAnchor(anchor)
    assert coupling.samples == pair.samples
    assert np.allclose(coupling.anchor_motion.timestamps_s, pair.timestamps_s)
    assert max(_max_errors(pair.left, decoded.left)) <= 1e-9
    assert max(_max_errors(pair.right, decoded.right)) <= 1e-9


def test_midpoint_anchor_splits_the_relative_twist_in_half():
    pair = _generic()
    coupling = encode_bimanual(pair.left, pair.right)
    left_to_mid = relative_pose_motion(pair.left, coupling.anchor_motion)
    mid_to_right = relative_pose_motion(coupling.anchor_motion, pair.right)
    assert max(_max_errors(left_to_mid, mid_to_right)) <= 1e-12


def test_phases_follow_coupled_arc_length():
    pair = _generic()
    coupling = encode_bimanual(pair.left, pair.right)
    arc = coupled_arc_length(coupling.anchor_motion, coupling.relative_motion)
    assert np.allclose(coupling.phases, arc / arc[-1], rtol=0.0, atol=1e-12)
    assert coupling.phases[0] == 0.0 and coupling.phases[-1] == 1.0


@pytest.mark.parametrize("kind", ["carry", "handover", "generic"])
def test_time_warped_demonstrations_align_on_arc_length(kind):
    builder = {"carry": _carry, "handover": _handover, "generic": _generic}[kind]
    synchronized = builder(400)
    warped = builder(400, warp=lambda tau: 0.5 * (1.0 - np.cos(np.pi * tau)))
    first = encode_bimanual(synchronized.left, synchronized.right, samples=100)
    second = encode_bimanual(warped.left, warped.right, samples=100)
    position, rotation = _max_errors(first.relative_motion, second.relative_motion)
    assert position <= 1e-4 and rotation <= 1e-4
    position, rotation = _max_errors(first.anchor_motion, second.anchor_motion)
    assert position <= 1e-4 and rotation <= 1e-4
    assert not np.allclose(first.anchor_motion.timestamps_s, second.anchor_motion.timestamps_s)


def test_stationary_samples_need_resampling():
    pair = _generic(40)
    hold = np.r_[np.arange(40), [39, 39, 39]]
    timestamps = np.r_[pair.timestamps_s, pair.timestamps_s[-1] + [0.1, 0.2, 0.3]]
    left = MotionPath(pair.left.positions[hold], pair.left.quaternions_wxyz[hold], timestamps)
    right = MotionPath(pair.right.positions[hold], pair.right.quaternions_wxyz[hold], timestamps)
    with pytest.raises(PrimitiveContractError, match="stationary samples"):
        encode_bimanual(left, right)
    coupling = encode_bimanual(left, right, samples=40)
    decoded = decode_bimanual(coupling)
    assert max(_max_errors(pair.left, decoded.left)) <= 1e-2
    assert coupling.anchor_motion.timestamps_s[-1] == pytest.approx(pair.timestamps_s[-1])


# --- retargeting ----------------------------------------------------------------


def test_rigid_carry_retarget_keeps_relative_pose_exact():
    pair = _carry()
    coupling = encode_bimanual(pair.left, pair.right, samples=64)
    assert coupling.closed_chain
    drift_m, drift_rad = coupling.relative_drift
    assert drift_m <= 1e-12 and drift_rad <= 1e-12
    new_anchor = minimum_jerk_path(
        np.array([0.1, -0.4, 0.8]),
        _quat(Rotation.from_rotvec([0.0, 0.0, 0.5])),
        np.array([0.7, 0.3, 1.1]),
        _quat(Rotation.from_rotvec([0.4, -0.2, 1.4])),
        samples=64,
    )
    arms = retarget_bimanual(coupling, new_anchor)
    relative = relative_pose_motion(arms.left, arms.right)
    assert max(_max_errors(coupling.relative_motion, relative)) <= 1e-9
    assert np.allclose(arms.left.timestamps_s, new_anchor.timestamps_s)


def test_handover_retarget_moves_meeting_point_and_keeps_relative_trajectory():
    pair = _handover(midpoint_drift=0.05)
    coupling = encode_bimanual(pair.left, pair.right, samples=80)
    assert not coupling.closed_chain
    rotation = Rotation.from_rotvec([0.0, 0.0, np.pi / 2])
    for shift in ([0.2, 0.0, 0.0], [-0.2, 0.0, 0.0], [0.0, 0.2, -0.2]):
        moved_anchor = _transformed(coupling.anchor_motion, rotation, np.asarray(shift))
        arms = retarget_bimanual(coupling, moved_anchor)
        relative = relative_pose_motion(arms.left, arms.right)
        assert max(_max_errors(coupling.relative_motion, relative)) <= 1e-9
        meeting_gap = np.linalg.norm(arms.right.positions[-1] - arms.left.positions[-1])
        demo_gap = np.linalg.norm(pair.right.positions[-1] - pair.left.positions[-1])
        assert abs(meeting_gap - demo_gap) <= 1e-3


def test_retarget_resamples_relative_pose_to_new_sample_count():
    pair = _generic()
    coupling = encode_bimanual(pair.left, pair.right, samples=50)
    new_anchor = _transformed(
        decode_bimanual(encode_bimanual(pair.left, pair.right, samples=120)).left,
        Rotation.identity(),
        np.zeros(3),
    )
    midpoint = encode_bimanual(pair.left, pair.right, samples=120).anchor_motion
    arms = retarget_bimanual(coupling, midpoint)
    assert arms.samples == 120 == new_anchor.samples
    expected = encode_bimanual(pair.left, pair.right, samples=120).relative_motion
    position, rotation = _max_errors(expected, relative_pose_motion(arms.left, arms.right))
    assert position <= 1e-3 and rotation <= 1e-3


def test_retarget_requires_phases_for_non_uniform_coupling():
    pair = _generic()
    coupling = encode_bimanual(pair.left, pair.right)
    shorter = minimum_jerk_path(
        np.zeros(3), np.array([1.0, 0, 0, 0]), np.ones(3), np.array([1.0, 0, 0, 0]), samples=10
    )
    with pytest.raises(PrimitiveContractError, match="pass phases"):
        retarget_bimanual(coupling, shorter)
    arms = retarget_bimanual(coupling, shorter, phases=np.linspace(0.0, 1.0, 10))
    assert arms.samples == 10
    with pytest.raises(PrimitiveContractError, match="one entry per anchor sample"):
        retarget_bimanual(coupling, shorter, phases=np.linspace(0.0, 1.0, 9))
    with pytest.raises(PrimitiveContractError, match=r"\[0, 1\]"):
        retarget_bimanual(coupling, shorter, phases=np.linspace(0.0, 1.5, 10))
    with pytest.raises(PrimitiveContractError, match="non-decreasing"):
        retarget_bimanual(coupling, shorter, phases=np.linspace(1.0, 0.0, 10))


# --- contracts ------------------------------------------------------------------


def test_bimanual_motion_path_validates_synchronization():
    pair = _generic()
    other_times = MotionPath(
        pair.right.positions, pair.right.quaternions_wxyz, pair.timestamps_s * 1.1
    )
    with pytest.raises(PrimitiveContractError, match="share timestamps"):
        BimanualMotionPath(pair.left, other_times)
    shorter = MotionPath(
        pair.right.positions[:-1], pair.right.quaternions_wxyz[:-1], pair.timestamps_s[:-1]
    )
    with pytest.raises(PrimitiveContractError, match="sample count"):
        BimanualMotionPath(pair.left, shorter)
    other_frame = MotionPath(
        pair.right.positions, pair.right.quaternions_wxyz, pair.timestamps_s, frame_id="table"
    )
    with pytest.raises(PrimitiveContractError, match="same frame_id"):
        BimanualMotionPath(pair.left, other_frame)
    with pytest.raises(PrimitiveContractError, match="MotionPath"):
        BimanualMotionPath(pair.left, None)
    restored = BimanualMotionPath.from_dict(json.loads(json.dumps(pair.to_dict())))
    assert max(_max_errors(pair.left, restored.left)) <= 1e-15


def test_encode_rejects_invalid_anchor_configuration():
    pair = _generic()
    with pytest.raises(PrimitiveContractError, match="requires object_offset"):
        encode_bimanual(pair.left, pair.right, anchor="object")
    with pytest.raises(PrimitiveContractError, match="only valid for the object anchor"):
        encode_bimanual(pair.left, pair.right, object_offset=np.eye(4))
    sheared = np.eye(4)
    sheared[0, 1] = 0.2
    with pytest.raises(PrimitiveContractError, match="rigid SE"):
        encode_bimanual(pair.left, pair.right, anchor="object", object_offset=sheared)
    with pytest.raises(PrimitiveContractError, match="unsupported bimanual anchor"):
        encode_bimanual(pair.left, pair.right, anchor="torso")
    with pytest.raises(PrimitiveContractError, match="rotation_length_m"):
        encode_bimanual(pair.left, pair.right, rotation_length_m=0.0)
    with pytest.raises(PrimitiveContractError, match="at least two"):
        encode_bimanual(pair.left, pair.right, samples=1)


def test_midpoint_stays_continuous_through_a_half_turn():
    samples = 41
    timestamps = np.linspace(0.0, 1.0, samples)
    left_p = np.column_stack([np.linspace(0.0, 0.3, samples), np.zeros((samples, 2))])
    left = _path(left_p, Rotation.identity(samples), timestamps)
    angles = np.linspace(0.8 * np.pi, 1.2 * np.pi, samples)
    right = _path(
        left_p + [0.0, 0.3, 0.0],
        Rotation.from_rotvec(np.outer(angles, [0.0, 0.0, 1.0])),
        timestamps,
    )
    coupling = encode_bimanual(left, right)
    anchor = coupling.anchor_motion
    steps = pose_errors(
        MotionPath(anchor.positions[:-1], anchor.quaternions_wxyz[:-1], timestamps[:-1]),
        MotionPath(anchor.positions[1:], anchor.quaternions_wxyz[1:], timestamps[:-1]),
    )
    assert np.max(steps[1]) <= 1.01 * (0.4 * np.pi / (samples - 1)) / 2.0
    assert np.max(steps[0]) <= 0.02
    decoded = decode_bimanual(coupling)
    assert max(_max_errors(left, decoded.left)) <= 1e-12
    assert max(_max_errors(right, decoded.right)) <= 1e-12
    arms = retarget_bimanual(coupling, anchor, phases=coupling.phases)
    assert max(_max_errors(right, arms.right)) <= 1e-12


def test_midpoint_rejects_a_full_relative_turn():
    samples = 50
    timestamps = np.linspace(0.0, 1.0, samples)
    left_p = np.column_stack([np.linspace(0.0, 0.3, samples), np.zeros((samples, 2))])
    left = _path(left_p, Rotation.identity(samples), timestamps)
    angles = np.linspace(0.0, 2.2 * np.pi, samples)
    right = _path(
        left_p + [0.0, 0.3, 0.0],
        Rotation.from_rotvec(np.outer(angles, [0.0, 0.0, 1.0])),
        timestamps,
    )
    with pytest.raises(PrimitiveContractError, match="full turn"):
        encode_bimanual(left, right)
    coupling = encode_bimanual(left, right, anchor="left")
    assert max(_max_errors(right, decode_bimanual(coupling).right)) <= 1e-12


def test_stationary_motion_is_rejected():
    timestamps = np.linspace(0.0, 1.0, 5)
    left = MotionPath(np.zeros((5, 3)), np.tile([1.0, 0, 0, 0], (5, 1)), timestamps)
    right = MotionPath(np.ones((5, 3)), np.tile([1.0, 0, 0, 0], (5, 1)), timestamps)
    with pytest.raises(PrimitiveContractError, match="no arc length"):
        encode_bimanual(left, right, samples=5)


def test_coupling_contract_validation_and_serialization():
    pair = _generic()
    coupling = encode_bimanual(
        pair.left, pair.right, anchor="object", object_offset=_object_offset(), samples=30
    )
    restored = BimanualCoupling.from_dict(json.loads(json.dumps(coupling.to_dict())))
    assert restored.anchor == BimanualAnchor.OBJECT
    assert np.array_equal(restored.phases, coupling.phases)
    assert np.array_equal(restored.object_offset, coupling.object_offset)
    assert max(_max_errors(coupling.relative_motion, restored.relative_motion)) <= 1e-15
    assert not coupling.phases.flags.writeable
    bad_phases = coupling.phases.copy()
    bad_phases[[3, 4]] = bad_phases[[4, 3]]
    with pytest.raises(PrimitiveContractError, match="strictly increasing"):
        BimanualCoupling(
            BimanualAnchor.LEFT, coupling.anchor_motion, coupling.relative_motion, bad_phases
        )
    with pytest.raises(PrimitiveContractError, match="start at 0"):
        BimanualCoupling(
            BimanualAnchor.LEFT,
            coupling.anchor_motion,
            coupling.relative_motion,
            coupling.phases * 0.5,
        )
    with pytest.raises(PrimitiveContractError, match=r"shape \(N,\)"):
        BimanualCoupling(
            BimanualAnchor.LEFT, coupling.anchor_motion, coupling.relative_motion, [0.0, 1.0]
        )
    with pytest.raises(PrimitiveContractError, match="rigid_tol_m"):
        BimanualCoupling(
            BimanualAnchor.LEFT,
            coupling.anchor_motion,
            coupling.relative_motion,
            coupling.phases,
            rigid_tol_m=-1.0,
        )


# --- skill capsule -----------------------------------------------------------------


def _action(phase: float) -> ScheduledEndEffectorAction:
    return ScheduledEndEffectorAction(
        EndEffectorCommand(EndEffectorCommandType.CLOSE_TO_WIDTH, target_width_m=0.02),
        ActionTiming.BEFORE_MOTION,
        phase,
        phase,
    )


def _assert_payload_close(first, second, path="payload"):
    if isinstance(first, dict):
        assert isinstance(second, dict) and first.keys() == second.keys(), path
        for key in first:
            _assert_payload_close(first[key], second[key], f"{path}.{key}")
    elif isinstance(first, list):
        assert isinstance(second, list) and len(first) == len(second), path
        for index, (a, b) in enumerate(zip(first, second)):
            _assert_payload_close(a, b, f"{path}[{index}]")
    elif isinstance(first, float) and not isinstance(first, bool):
        assert second == pytest.approx(first, rel=0.0, abs=1e-15), path
    else:
        assert first == second, path


def test_bimanual_capsule_round_trip(tmp_path: Path):
    pair = _carry()
    capsule = BimanualSkillCapsule.capture(
        capsule_id="carry-box",
        semantic_label="carry box with both hands",
        left_world=pair.left,
        right_world=pair.right,
        evidence=EVIDENCE,
        provenance=PROVENANCE,
        samples=64,
        left_end_effector_actions=(_action(0.0),),
        right_end_effector_actions=(_action(0.0),),
        metadata={"task": "carry"},
    )
    assert capsule.closed_chain
    assert capsule.descriptor is not None
    assert capsule.descriptor.frame_id.endswith("relative_to_initial_object_pose")
    expected_descriptor = build_multiscale_dhb_descriptor(
        motion_in_initial_frame(capsule.coupling.anchor_motion)
    )
    assert capsule.descriptor.to_dict() == expected_descriptor.to_dict()
    destination = tmp_path / "capsules" / "carry.json"
    capsule.save(destination)
    loaded = BimanualSkillCapsule.load(destination)
    _assert_payload_close(loaded.to_dict(), capsule.to_dict())
    assert json.loads(destination.read_text())["capsule_kind"] == "bimanual"
    original = decode_bimanual(capsule.coupling)
    restored = decode_bimanual(loaded.coupling)
    assert max(_max_errors(original.left, restored.left)) <= 1e-12
    assert max(_max_errors(original.right, restored.right)) <= 1e-12


def test_bimanual_capsule_omits_descriptor_for_stationary_anchor():
    pair = _handover()
    still_left = MotionPath(
        np.repeat(pair.left.positions[:1], pair.samples, axis=0),
        np.repeat(pair.left.quaternions_wxyz[:1], pair.samples, axis=0),
        pair.timestamps_s,
    )
    capsule = BimanualSkillCapsule.capture(
        capsule_id="handover",
        semantic_label="hand over to a still left hand",
        left_world=still_left,
        right_world=pair.right,
        evidence=EVIDENCE,
        provenance=PROVENANCE,
        anchor="left",
        samples=40,
    )
    assert capsule.descriptor is None
    assert not capsule.closed_chain
    loaded = BimanualSkillCapsule.from_dict(json.loads(json.dumps(capsule.to_dict())))
    assert loaded.descriptor is None


def test_bimanual_capsule_validation_and_kind_separation():
    pair = _carry()
    with pytest.raises(PrimitiveContractError, match="license_id"):
        BimanualSkillCapsule.capture(
            capsule_id="carry",
            semantic_label="carry",
            left_world=pair.left,
            right_world=pair.right,
            evidence=EVIDENCE,
            provenance={key: value for key, value in PROVENANCE.items() if key != "license_id"},
            samples=32,
        )
    capsule = BimanualSkillCapsule.capture(
        capsule_id="carry",
        semantic_label="carry",
        left_world=pair.left,
        right_world=pair.right,
        evidence=EVIDENCE,
        provenance=PROVENANCE,
        samples=32,
    )
    payload = capsule.to_dict()
    with pytest.raises(PrimitiveContractError, match="bimanual"):
        ObjectCentricSkillCapsule.from_dict(payload)
    single = ObjectCentricSkillCapsule.capture(
        capsule_id="single",
        semantic_label="single arm",
        tcp_world=pair.left,
        object_world=pair.right,
        relation_events={},
        end_effector_actions=(),
        evidence=EVIDENCE,
        provenance=PROVENANCE,
    )
    single_payload = json.loads(json.dumps(single.to_dict()))
    assert "capsule_kind" not in single_payload
    _assert_payload_close(
        ObjectCentricSkillCapsule.from_dict(single_payload).to_dict(), single_payload
    )
    with pytest.raises(PrimitiveContractError, match="not a bimanual capsule"):
        BimanualSkillCapsule.from_dict(single_payload)
    with pytest.raises(PrimitiveContractError, match="schema"):
        BimanualSkillCapsule.from_dict({**payload, "schema_version": 99})


# --- adapter ------------------------------------------------------------------------


def _anchor_request(coupling: BimanualCoupling, samples: int) -> PrimitiveRequest:
    anchor = coupling.anchor_motion
    return PrimitiveRequest(
        primitive_id="carry",
        start_position=anchor.positions[0] + [0.1, -0.2, 0.0],
        start_quaternion_wxyz=anchor.quaternions_wxyz[0],
        goal_position=anchor.positions[-1] + [0.0, 0.1, 0.05],
        goal_quaternion_wxyz=anchor.quaternions_wxyz[-1],
        samples=samples,
        observation_epoch=3,
        metadata={"task": "carry"},
    )


@pytest.mark.parametrize("samples", [64, 33])
def test_coupled_source_returns_pairs_with_exact_relative_pose(samples):
    pair = _carry()
    coupling = encode_bimanual(pair.left, pair.right, samples=64)
    source = BimanualCoupledSource(
        AnalyticPrimitiveSource(PrimitiveFamily.MINIMUM_JERK, EVIDENCE),
        coupling,
        left_end_effector_actions=(_action(0.0),),
    )
    assert source.source_id == "bimanual-midpoint:analytic:minimum_jerk"
    request = _anchor_request(coupling, samples)
    (result,) = source.propose_pairs(request)
    assert isinstance(result, BimanualCandidatePair)
    assert result.pair_id == "carry"
    assert result.left.primitive_id == "carry:left"
    assert result.right.primitive_id == "carry:right"
    assert result.left.end_effector_actions == (_action(0.0),)
    assert result.right.end_effector_actions == ()
    assert result.left.observation_epoch == result.right.observation_epoch == 3
    assert result.metadata["closed_chain"] is True
    assert result.metadata["max_relative_position_error_m"] <= 1e-9
    assert result.metadata["max_relative_rotation_error_rad"] <= 1e-9
    assert result.left.metadata["bimanual"]["arm"] == "left"
    assert result.left.metadata["task"] == "carry"
    relative = relative_pose_motion(result.left.motion, result.right.motion)
    drift = np.linalg.norm(relative.positions - coupling.relative_motion.positions[0], axis=1)
    assert np.max(drift) <= 1e-9
    assert result.anchor is not None
    assert np.allclose(result.anchor.motion.positions[0], request.start_position)
    restored = BimanualCandidatePair.from_dict(json.loads(json.dumps(result.to_dict())))
    _assert_payload_close(restored.to_dict(), result.to_dict())
    assert restored.motion.samples == samples


def test_candidate_pair_and_source_validation():
    pair = _carry()
    coupling = encode_bimanual(pair.left, pair.right, samples=32)
    with pytest.raises(PrimitiveContractError, match="source_id and propose"):
        BimanualCoupledSource(object(), coupling)
    with pytest.raises(PrimitiveContractError, match="BimanualCoupling"):
        BimanualCoupledSource(
            AnalyticPrimitiveSource(PrimitiveFamily.MINIMUM_JERK, EVIDENCE), coupling.to_dict()
        )
    source = BimanualCoupledSource(
        AnalyticPrimitiveSource(PrimitiveFamily.MINIMUM_JERK, EVIDENCE), coupling
    )
    (result,) = source.propose_pairs(_anchor_request(coupling, 32))
    from dataclasses import replace

    with pytest.raises(PrimitiveContractError, match="observation epoch"):
        BimanualCandidatePair("carry", result.left, replace(result.right, observation_epoch=4))
    shifted = replace(
        result.right,
        motion=MotionPath(
            result.right.motion.positions,
            result.right.motion.quaternions_wxyz,
            result.right.motion.timestamps_s + 0.5,
        ),
    )
    with pytest.raises(PrimitiveContractError, match="share timestamps"):
        BimanualCandidatePair("carry", result.left, shifted)
    with pytest.raises(PrimitiveContractError, match="non-empty"):
        BimanualCandidatePair(" ", result.left, result.right)


def test_bimanual_api_is_importable_without_scipy():
    code = (
        "import sys; "
        "import dhb_xr.primitives as p; "
        "p.encode_bimanual; p.BimanualMotionPath; p.BimanualCandidatePair; "
        "assert 'scipy' not in sys.modules, 'scipy imported'"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        text=True,
        capture_output=True,
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join(
                [
                    str(Path(__file__).resolve().parents[1] / "src"),
                    os.environ.get("PYTHONPATH", ""),
                ]
            ),
        },
        check=False,
    )
    assert result.returncode == 0, result.stderr
