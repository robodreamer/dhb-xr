"""Bimanual relative-pose coupling for SE(3) primitives.

A two-hand motion is split into two channels:

* the raw inter-hand relative pose ``T_rel(s) = T_L(s)^-1 T_R(s)``; and
* one shared anchor path (the SE(3) geodesic midpoint, either hand, or an
  object frame held by the left hand).

The relative pose is world invariant on its own, because
``(G T_L)^-1 (G T_R) = T_L^-1 T_R`` for every rigid transform ``G``. It is
therefore stored raw and never DHB-encoded: for a rigid carry it is constant,
DHB of a constant path is degenerate, and DHB would discard the constant grasp
offset that is the geometry that matters. Only the anchor path goes through
the single-path DHB tools (encoding, retrieval, retargeting).

Both channels are indexed by one coupled arc-length phase ``s`` in ``[0, 1]``
(anchor plus relative translation, plus ``rotation_length_m`` metres per
radian of rotation), so demonstrations of the same motion recorded at
different speeds align sample by sample. Decoding reconstructs both hands
exactly from the anchor and the stored relative pose.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional

import numpy as np

from dhb_xr.primitives.contracts import (
    BimanualAnchor,
    BimanualMotionPath,
    MotionPath,
    PrimitiveContractError,
)

RELATIVE_FRAME_ID = "left_tcp"
_STATIONARY_EPS = 1e-12
_MIDPOINT_MAX_ANGLE = 2.0 * np.pi - 1e-6
_HALF_TURN_TOL = 1e-6


@dataclass(frozen=True)
class BimanualCoupling:
    """Anchor path plus raw relative pose on a shared arc-length phase grid.

    ``anchor_motion`` is expressed in the arms' world frame. ``relative_motion``
    holds ``T_L^-1 T_R`` sample by sample, expressed in the left TCP frame.
    ``phases`` is the normalized coupled arc length of each sample: it starts
    at 0, ends at 1 and is strictly increasing. ``object_offset`` is the
    left-TCP-to-object transform ``T_LO`` and is required only for the
    ``object`` anchor.
    """

    anchor: BimanualAnchor
    anchor_motion: MotionPath
    relative_motion: MotionPath
    phases: np.ndarray
    object_offset: Optional[np.ndarray] = None
    rotation_length_m: float = 0.1
    rigid_tol_m: float = 1e-3
    rigid_tol_rad: float = 1e-3

    def __post_init__(self) -> None:
        try:
            anchor = BimanualAnchor(self.anchor)
        except ValueError as error:
            raise PrimitiveContractError(f"unsupported bimanual anchor {self.anchor!r}") from error
        for name in ("anchor_motion", "relative_motion"):
            if not isinstance(getattr(self, name), MotionPath):
                raise PrimitiveContractError(f"{name} must be MotionPath")
        if self.anchor_motion.samples != self.relative_motion.samples:
            raise PrimitiveContractError("anchor and relative channels must have the same samples")
        if not np.allclose(
            self.anchor_motion.timestamps_s,
            self.relative_motion.timestamps_s,
            rtol=0.0,
            atol=1e-9,
        ):
            raise PrimitiveContractError("anchor and relative channels must share timestamps")
        phases = np.array(self.phases, dtype=np.float64, copy=True)
        if phases.shape != (self.anchor_motion.samples,) or not np.all(np.isfinite(phases)):
            raise PrimitiveContractError("phases must be finite with shape (N,)")
        if abs(phases[0]) > 1e-9 or abs(phases[-1] - 1.0) > 1e-9:
            raise PrimitiveContractError("phases must start at 0 and end at 1")
        phases[0], phases[-1] = 0.0, 1.0
        if np.any(np.diff(phases) <= 0.0):
            raise PrimitiveContractError("phases must be strictly increasing")
        phases.setflags(write=False)
        offset = None
        if anchor == BimanualAnchor.OBJECT:
            if self.object_offset is None:
                raise PrimitiveContractError("the object anchor requires object_offset (4, 4)")
            offset = _validated_transform(self.object_offset, "object_offset")
        elif self.object_offset is not None:
            raise PrimitiveContractError("object_offset is only valid for the object anchor")
        scalars = {}
        for name in ("rotation_length_m", "rigid_tol_m", "rigid_tol_rad"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0.0:
                raise PrimitiveContractError(f"{name} must be finite and positive")
            scalars[name] = value
        if anchor == BimanualAnchor.MIDPOINT:
            _check_midpoint_angle(self.relative_motion.quaternions_wxyz)
        object.__setattr__(self, "anchor", anchor)
        object.__setattr__(self, "phases", phases)
        object.__setattr__(self, "object_offset", offset)
        for name, value in scalars.items():
            object.__setattr__(self, name, value)

    @property
    def samples(self) -> int:
        return self.anchor_motion.samples

    @property
    def frame_id(self) -> str:
        return self.anchor_motion.frame_id

    @property
    def relative_drift(self) -> tuple[float, float]:
        """Largest change of ``T_rel`` from its first sample: (metres, radians)."""

        positions = self.relative_motion.positions
        quaternions = self.relative_motion.quaternions_wxyz
        drift_m = float(np.max(np.linalg.norm(positions - positions[0], axis=1)))
        drift_rad = float(np.max(_quat_angle(quaternions[0], quaternions)))
        return drift_m, drift_rad

    @property
    def closed_chain(self) -> bool:
        """True when ``T_rel`` stays within the rigid tolerances (rigid carry).

        Tracking errors on a closed chain become internal forces. Object-level
        impedance and internal-wrench regulation belong to the downstream
        controller; this flag only reports the nominal geometry.
        """

        drift_m, drift_rad = self.relative_drift
        return drift_m <= self.rigid_tol_m and drift_rad <= self.rigid_tol_rad

    def relative_at(self, phases: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Interpolate the raw relative pose at arc-length phases in ``[0, 1]``."""

        query = _validated_query_phases(phases)
        return _resample(
            self.relative_motion.positions,
            self.relative_motion.quaternions_wxyz,
            self.phases,
            query,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "anchor": self.anchor.value,
            "anchor_motion": self.anchor_motion.to_dict(),
            "relative_motion": self.relative_motion.to_dict(),
            "phases": self.phases.tolist(),
            "object_offset": None if self.object_offset is None else self.object_offset.tolist(),
            "rotation_length_m": self.rotation_length_m,
            "rigid_tol_m": self.rigid_tol_m,
            "rigid_tol_rad": self.rigid_tol_rad,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> BimanualCoupling:
        offset = payload.get("object_offset")
        return cls(
            anchor=BimanualAnchor(payload["anchor"]),
            anchor_motion=MotionPath.from_dict(payload["anchor_motion"]),
            relative_motion=MotionPath.from_dict(payload["relative_motion"]),
            phases=np.asarray(payload["phases"], dtype=np.float64),
            object_offset=None if offset is None else np.asarray(offset, dtype=np.float64),
            rotation_length_m=float(payload.get("rotation_length_m", 0.1)),
            rigid_tol_m=float(payload.get("rigid_tol_m", 1e-3)),
            rigid_tol_rad=float(payload.get("rigid_tol_rad", 1e-3)),
        )


def relative_pose_motion(left: MotionPath, right: MotionPath) -> MotionPath:
    """Return the raw relative pose ``T_L^-1 T_R`` of two synchronized hands.

    The result is expressed in the left TCP frame and is unchanged when the
    same rigid transform is applied to both hands.
    """

    pair = BimanualMotionPath(left, right)
    positions, quaternions = _relative(
        pair.left.positions,
        pair.left.quaternions_wxyz,
        pair.right.positions,
        pair.right.quaternions_wxyz,
    )
    return MotionPath(positions, quaternions, pair.timestamps_s, frame_id=RELATIVE_FRAME_ID)


def coupled_arc_length(
    anchor_motion: MotionPath,
    relative_motion: MotionPath,
    *,
    rotation_length_m: float = 0.1,
) -> np.ndarray:
    """Cumulative coupled arc length (metres) of an anchor and relative channel.

    Each step adds the anchor and relative translation lengths plus
    ``rotation_length_m`` times their rotation angles. Every term is invariant
    to a rigid world transform and to how the path was timed.
    """

    scale = _positive(rotation_length_m, "rotation_length_m")
    if anchor_motion.samples != relative_motion.samples:
        raise PrimitiveContractError("anchor and relative channels must have the same samples")
    steps = _step_lengths(
        anchor_motion.positions, anchor_motion.quaternions_wxyz, scale
    ) + _step_lengths(relative_motion.positions, relative_motion.quaternions_wxyz, scale)
    return np.concatenate([[0.0], np.cumsum(steps)])


def encode_bimanual(
    left: MotionPath,
    right: MotionPath,
    *,
    anchor: BimanualAnchor | str = BimanualAnchor.MIDPOINT,
    object_offset: Optional[np.ndarray] = None,
    samples: Optional[int] = None,
    rotation_length_m: float = 0.1,
    rigid_tol_m: float = 1e-3,
    rigid_tol_rad: float = 1e-3,
) -> BimanualCoupling:
    """Split two synchronized hand paths into an anchor and a raw relative pose.

    With ``samples=None`` the input samples are kept and each gets its coupled
    arc-length phase; stationary samples are then rejected. With an integer
    ``samples`` both channels are resampled to a uniform arc-length phase grid
    (positions linearly, orientations by slerp), which drops pauses and makes
    time-warped demonstrations of the same motion line up. The returned
    timestamps map each phase back to demonstration time.
    """

    pair = BimanualMotionPath(left, right)
    try:
        anchor_kind = BimanualAnchor(anchor)
    except ValueError as error:
        raise PrimitiveContractError(f"unsupported bimanual anchor {anchor!r}") from error
    offset = None
    if anchor_kind == BimanualAnchor.OBJECT:
        if object_offset is None:
            raise PrimitiveContractError("the object anchor requires object_offset (4, 4)")
        offset = _validated_transform(object_offset, "object_offset")
    elif object_offset is not None:
        raise PrimitiveContractError("object_offset is only valid for the object anchor")
    scale = _positive(rotation_length_m, "rotation_length_m")
    rel_p, rel_q = _relative(
        pair.left.positions,
        pair.left.quaternions_wxyz,
        pair.right.positions,
        pair.right.quaternions_wxyz,
    )
    if anchor_kind == BimanualAnchor.MIDPOINT:
        _check_midpoint_angle(rel_q)
    anchor_p, anchor_q = _anchor_from_arms(
        anchor_kind,
        pair.left.positions,
        pair.left.quaternions_wxyz,
        pair.right.positions,
        pair.right.quaternions_wxyz,
        rel_p,
        rel_q,
        offset,
    )
    steps = _step_lengths(anchor_p, anchor_q, scale) + _step_lengths(rel_p, rel_q, scale)
    total = float(np.sum(steps))
    if not np.isfinite(total) or total <= _STATIONARY_EPS:
        raise PrimitiveContractError("bimanual motion is stationary; there is no arc length")
    moving = steps > _STATIONARY_EPS
    timestamps = pair.timestamps_s
    if samples is None:
        if not np.all(moving):
            raise PrimitiveContractError(
                "bimanual motion has stationary samples; pass samples=... to resample "
                "it on a uniform arc-length grid"
            )
        phases = np.concatenate([[0.0], np.cumsum(steps)]) / total
        out_ap, out_aq, out_rp, out_rq, out_t = anchor_p, anchor_q, rel_p, rel_q, timestamps
    else:
        count = int(samples)
        if count < 2:
            raise PrimitiveContractError("samples must be at least two")
        keep = np.concatenate([[True], moving])
        source = np.concatenate([[0.0], np.cumsum(steps[moving])]) / total
        phases = np.linspace(0.0, 1.0, count)
        out_ap, out_aq = _resample(anchor_p[keep], anchor_q[keep], source, phases)
        out_rp, out_rq = _resample(rel_p[keep], rel_q[keep], source, phases)
        out_t = np.interp(phases, source, timestamps[keep])
    return BimanualCoupling(
        anchor=anchor_kind,
        anchor_motion=MotionPath(out_ap, out_aq, out_t, frame_id=pair.frame_id),
        relative_motion=MotionPath(out_rp, out_rq, out_t, frame_id=RELATIVE_FRAME_ID),
        phases=phases,
        object_offset=offset,
        rotation_length_m=scale,
        rigid_tol_m=rigid_tol_m,
        rigid_tol_rad=rigid_tol_rad,
    )


def decode_bimanual(coupling: BimanualCoupling) -> BimanualMotionPath:
    """Reconstruct both hands from a coupling on its own phase grid."""

    if not isinstance(coupling, BimanualCoupling):
        raise PrimitiveContractError("coupling must be BimanualCoupling")
    return _compose_arms(
        coupling,
        coupling.anchor_motion,
        coupling.relative_motion.positions,
        coupling.relative_motion.quaternions_wxyz,
    )


def retarget_bimanual(
    coupling: BimanualCoupling,
    anchor_motion: MotionPath,
    *,
    phases: Optional[np.ndarray] = None,
) -> BimanualMotionPath:
    """Carry the demonstrated relative pose along a new anchor path.

    ``anchor_motion`` is the retargeted anchor (for example from any
    single-path source). Sample ``k`` of it is paired with arc-length phase
    ``phases[k]``. When ``phases`` is omitted, the coupling's own phases are
    used if the sample counts match; otherwise a uniform grid is used, which
    requires the coupling itself to be on a uniform grid. The relative pose is
    reproduced exactly at every sample; it is not re-solved or regularized.
    """

    if not isinstance(coupling, BimanualCoupling):
        raise PrimitiveContractError("coupling must be BimanualCoupling")
    if not isinstance(anchor_motion, MotionPath):
        raise PrimitiveContractError("anchor_motion must be MotionPath")
    if phases is None:
        if anchor_motion.samples == coupling.samples:
            query = coupling.phases
        elif np.allclose(
            coupling.phases, np.linspace(0.0, 1.0, coupling.samples), rtol=0.0, atol=1e-12
        ):
            query = np.linspace(0.0, 1.0, anchor_motion.samples)
        else:
            raise PrimitiveContractError(
                "anchor_motion has a different sample count than a non-uniform coupling; "
                "pass phases explicitly"
            )
    else:
        query = _validated_query_phases(phases)
        if query.shape != (anchor_motion.samples,):
            raise PrimitiveContractError("phases must have one entry per anchor sample")
    rel_p, rel_q = coupling.relative_at(query)
    return _compose_arms(coupling, anchor_motion, rel_p, rel_q)


def pose_errors(expected: MotionPath, actual: MotionPath) -> tuple[np.ndarray, np.ndarray]:
    """Per-sample position (metres) and rotation (radians) error of two paths."""

    if not isinstance(expected, MotionPath) or not isinstance(actual, MotionPath):
        raise PrimitiveContractError("pose_errors expects MotionPath values")
    if expected.samples != actual.samples:
        raise PrimitiveContractError("paths must have the same sample count")
    position = np.linalg.norm(actual.positions - expected.positions, axis=1)
    rotation = _quat_angle(expected.quaternions_wxyz, actual.quaternions_wxyz)
    return position, rotation


def _positive(value: float, name: str) -> float:
    number = float(value)
    if not np.isfinite(number) or number <= 0.0:
        raise PrimitiveContractError(f"{name} must be finite and positive")
    return number


def _compose_arms(
    coupling: BimanualCoupling,
    anchor_motion: MotionPath,
    rel_p: np.ndarray,
    rel_q: np.ndarray,
) -> BimanualMotionPath:
    left_p, left_q, right_p, right_q = _arms_from_anchor(
        coupling.anchor,
        anchor_motion.positions,
        anchor_motion.quaternions_wxyz,
        rel_p,
        rel_q,
        coupling.object_offset,
    )
    timestamps = anchor_motion.timestamps_s
    frame = anchor_motion.frame_id
    return BimanualMotionPath(
        MotionPath(left_p, left_q, timestamps, frame_id=frame),
        MotionPath(right_p, right_q, timestamps, frame_id=frame),
    )


def _anchor_from_arms(
    anchor: BimanualAnchor,
    left_p: np.ndarray,
    left_q: np.ndarray,
    right_p: np.ndarray,
    right_q: np.ndarray,
    rel_p: np.ndarray,
    rel_q: np.ndarray,
    offset: Optional[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    if anchor == BimanualAnchor.LEFT:
        return left_p.copy(), left_q.copy()
    if anchor == BimanualAnchor.RIGHT:
        return right_p.copy(), right_q.copy()
    if anchor == BimanualAnchor.OBJECT:
        assert offset is not None
        off_p, off_q = _transform_to_pose(offset)
        return _compose(left_p, left_q, off_p, off_q)
    half_p, half_q = _se3_half(rel_p, rel_q)
    return _compose(left_p, left_q, half_p, half_q)


def _arms_from_anchor(
    anchor: BimanualAnchor,
    anchor_p: np.ndarray,
    anchor_q: np.ndarray,
    rel_p: np.ndarray,
    rel_q: np.ndarray,
    offset: Optional[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if anchor == BimanualAnchor.LEFT:
        right_p, right_q = _compose(anchor_p, anchor_q, rel_p, rel_q)
        return anchor_p, anchor_q, right_p, right_q
    if anchor == BimanualAnchor.RIGHT:
        inv_p, inv_q = _inverse(rel_p, rel_q)
        left_p, left_q = _compose(anchor_p, anchor_q, inv_p, inv_q)
        return left_p, left_q, anchor_p, anchor_q
    if anchor == BimanualAnchor.OBJECT:
        assert offset is not None
        off_p, off_q = _transform_to_pose(offset)
        inv_p, inv_q = _inverse(off_p, off_q)
        left_p, left_q = _compose(anchor_p, anchor_q, inv_p, inv_q)
        right_p, right_q = _compose(left_p, left_q, rel_p, rel_q)
        return left_p, left_q, right_p, right_q
    _check_midpoint_angle(rel_q)
    half_p, half_q = _se3_half(rel_p, rel_q)
    inv_p, inv_q = _inverse(half_p, half_q)
    left_p, left_q = _compose(anchor_p, anchor_q, inv_p, inv_q)
    right_p, right_q = _compose(anchor_p, anchor_q, half_p, half_q)
    return left_p, left_q, right_p, right_q


def _validated_query_phases(phases: np.ndarray) -> np.ndarray:
    query = np.asarray(phases, dtype=np.float64)
    if query.ndim != 1 or len(query) < 1 or not np.all(np.isfinite(query)):
        raise PrimitiveContractError("query phases must be a finite 1-D array")
    if np.any(query < -1e-12) or np.any(query > 1.0 + 1e-12):
        raise PrimitiveContractError("query phases must lie in [0, 1]")
    if np.any(np.diff(query) < 0.0):
        raise PrimitiveContractError("query phases must be non-decreasing")
    return np.clip(query, 0.0, 1.0)


def _validated_transform(value: np.ndarray, name: str) -> np.ndarray:
    matrix = np.array(value, dtype=np.float64, copy=True)
    if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
        raise PrimitiveContractError(f"{name} must be a finite (4, 4) transform")
    rotation = matrix[:3, :3]
    if (
        not np.allclose(matrix[3], [0.0, 0.0, 0.0, 1.0], atol=1e-9)
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-9)
        or np.linalg.det(rotation) <= 0.0
    ):
        raise PrimitiveContractError(f"{name} must be a rigid SE(3) transform")
    matrix.setflags(write=False)
    return matrix


def _check_midpoint_angle(rel_q: np.ndarray) -> None:
    angles = np.linalg.norm(_continuous_rotvec(rel_q), axis=-1)
    if np.any(angles > _MIDPOINT_MAX_ANGLE):
        raise PrimitiveContractError(
            "the midpoint anchor is undefined once the relative rotation winds a full turn; "
            "use the left, right, or object anchor"
        )


# --- batched SO(3) / SE(3) helpers, scalar-first quaternions -----------------


def _quat_to_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = (q[..., i] for i in range(4))
    rotation = np.empty(q.shape[:-1] + (3, 3))
    rotation[..., 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    rotation[..., 0, 1] = 2.0 * (x * y - w * z)
    rotation[..., 0, 2] = 2.0 * (x * z + w * y)
    rotation[..., 1, 0] = 2.0 * (x * y + w * z)
    rotation[..., 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    rotation[..., 1, 2] = 2.0 * (y * z - w * x)
    rotation[..., 2, 0] = 2.0 * (x * z - w * y)
    rotation[..., 2, 1] = 2.0 * (y * z + w * x)
    rotation[..., 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return rotation


def _quat_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = np.broadcast_arrays(a, b)
    w1, x1, y1, z1 = (a[..., i] for i in range(4))
    w2, x2, y2, z2 = (b[..., i] for i in range(4))
    out = np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=-1,
    )
    return out / np.linalg.norm(out, axis=-1, keepdims=True)


def _quat_conjugate(q: np.ndarray) -> np.ndarray:
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def _quat_angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    delta = _quat_multiply(_quat_conjugate(np.asarray(a, dtype=np.float64)), b)
    return 2.0 * np.arctan2(np.linalg.norm(delta[..., 1:], axis=-1), np.abs(delta[..., 0]))


def _rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.einsum("...ij,...j->...i", _quat_to_matrix(q), v)


def _compose(
    a_p: np.ndarray, a_q: np.ndarray, b_p: np.ndarray, b_q: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    return _rotate(a_q, b_p) + a_p, _quat_multiply(a_q, b_q)


def _inverse(p: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    conjugate = _quat_conjugate(q)
    return -_rotate(conjugate, p), conjugate


def _relative(
    left_p: np.ndarray, left_q: np.ndarray, right_p: np.ndarray, right_q: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    conjugate = _quat_conjugate(left_q)
    return _rotate(conjugate, right_p - left_p), _quat_multiply(conjugate, right_q)


def _transform_to_pose(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rotation = matrix[:3, :3]
    trace = float(np.trace(rotation))
    if trace > 0.0:
        s = 2.0 * np.sqrt(trace + 1.0)
        values = [
            0.25 * s,
            (rotation[2, 1] - rotation[1, 2]) / s,
            (rotation[0, 2] - rotation[2, 0]) / s,
            (rotation[1, 0] - rotation[0, 1]) / s,
        ]
    else:
        i = int(np.argmax(np.diag(rotation)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * np.sqrt(1.0 + rotation[i, i] - rotation[j, j] - rotation[k, k])
        values = [0.0, 0.0, 0.0, 0.0]
        values[0] = (rotation[k, j] - rotation[j, k]) / s
        values[1 + i] = 0.25 * s
        values[1 + j] = (rotation[j, i] + rotation[i, j]) / s
        values[1 + k] = (rotation[k, i] + rotation[i, k]) / s
    quaternion = np.asarray(values, dtype=np.float64)
    return matrix[:3, 3].copy(), quaternion / np.linalg.norm(quaternion)


def _quat_log(q: np.ndarray) -> np.ndarray:
    q = np.where(q[..., :1] < 0.0, -q, q)
    vector = q[..., 1:]
    norm = np.linalg.norm(vector, axis=-1, keepdims=True)
    angle = 2.0 * np.arctan2(norm, q[..., :1])
    safe = np.where(norm > 1e-12, norm, 1.0)
    w = q[..., :1]
    safe_w = np.where(np.abs(w) > 1e-12, w, 1.0)
    scale = np.where(norm > 1e-12, angle / safe, 2.0 / safe_w)
    return vector * scale


def _quat_exp(rotvec: np.ndarray) -> np.ndarray:
    angle = np.linalg.norm(rotvec, axis=-1, keepdims=True)
    safe = np.where(angle > 1e-8, angle, 1.0)
    sinc_half = np.where(angle > 1e-8, np.sin(0.5 * angle) / safe, 0.5 - angle**2 / 48.0)
    return np.concatenate([np.cos(0.5 * angle), rotvec * sinc_half], axis=-1)


def _left_jacobian_apply(omega: np.ndarray, v: np.ndarray) -> np.ndarray:
    """``V(omega) v`` for the SE(3) exponential."""

    angle = np.linalg.norm(omega, axis=-1, keepdims=True)
    small = angle < 1e-6
    safe = np.where(small, 1.0, angle)
    b = np.where(small, 0.5 - angle**2 / 24.0, (1.0 - np.cos(safe)) / safe**2)
    c = np.where(small, 1.0 / 6.0 - angle**2 / 120.0, (safe - np.sin(safe)) / safe**3)
    first = np.cross(omega, v)
    return v + b * first + c * np.cross(omega, first)


def _left_jacobian_inverse_apply(omega: np.ndarray, v: np.ndarray) -> np.ndarray:
    """``V(omega)^-1 v`` for the SE(3) logarithm."""

    angle = np.linalg.norm(omega, axis=-1, keepdims=True)
    small = angle < 1e-6
    safe = np.where(small, 1.0, angle)
    d = np.where(
        small,
        1.0 / 12.0 + angle**2 / 720.0,
        (1.0 - safe * np.sin(safe) / (2.0 * (1.0 - np.cos(safe)))) / safe**2,
    )
    first = np.cross(omega, v)
    return v - 0.5 * first + d * np.cross(omega, first)


def _continuous_rotvec(q: np.ndarray) -> np.ndarray:
    """Rotation vectors of a quaternion sequence, unwrapped along the sequence.

    The principal logarithm flips its axis when the angle crosses pi. A first
    sample at a half turn takes the axis sign whose largest component is
    positive. Each
    sample instead takes whichever of ``omega`` and ``omega - 2 pi omega_hat``
    (the same rotation) is closer to the previous sample, so the square root
    ``exp(omega / 2)`` and hence the midpoint anchor stay continuous. The
    result depends only on the sequence, so it is world invariant.
    """

    omega = _quat_log(q)
    if len(omega) and np.linalg.norm(omega[0]) > np.pi - _HALF_TURN_TOL:
        # At a half turn the principal axis sign is set by rounding noise in
        # the scalar part. Fix it from the axis itself (largest component
        # positive) so the branch depends only on the relative pose.
        angle = float(np.linalg.norm(omega[0]))
        axis = omega[0] / angle
        if axis[int(np.argmax(np.abs(axis)))] < 0.0:
            omega[0] = omega[0] - 2.0 * np.pi * axis
    for index in range(1, len(omega)):
        angle = float(np.linalg.norm(omega[index]))
        if angle < 1e-12:
            continue
        axis = omega[index] / angle
        candidates = (
            omega[index],
            omega[index] - 2.0 * np.pi * axis,
            omega[index] + 2.0 * np.pi * axis,
        )
        omega[index] = min(
            candidates, key=lambda value: float(np.linalg.norm(value - omega[index - 1]))
        )
    return omega


def _se3_half(p: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``exp(0.5 * log(T))`` per sample: the transform ``H`` with ``H H = T``."""

    omega = _continuous_rotvec(q)
    twist = _left_jacobian_inverse_apply(omega, p)
    half_omega = 0.5 * omega
    return _left_jacobian_apply(half_omega, 0.5 * twist), _quat_exp(half_omega)


def _step_lengths(p: np.ndarray, q: np.ndarray, rotation_length_m: float) -> np.ndarray:
    translation = np.linalg.norm(np.diff(p, axis=0), axis=1)
    rotation = _quat_angle(q[:-1], q[1:])
    return translation + rotation_length_m * rotation


def _resample(
    positions: np.ndarray,
    quaternions: np.ndarray,
    source: np.ndarray,
    target: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    index = np.clip(np.searchsorted(source, target, side="right") - 1, 0, len(source) - 2)
    span = source[index + 1] - source[index]
    local = np.clip((target - source[index]) / span, 0.0, 1.0)[:, None]
    out_p = (1.0 - local) * positions[index] + local * positions[index + 1]
    first = quaternions[index]
    second = quaternions[index + 1]
    dot = np.sum(first * second, axis=1, keepdims=True)
    second = np.where(dot < 0.0, -second, second)
    dot = np.clip(np.abs(dot), 0.0, 1.0)
    angle = np.arccos(dot)
    sin_angle = np.sin(angle)
    near = sin_angle < 1e-9
    safe = np.where(near, 1.0, sin_angle)
    w_first = np.where(near, 1.0 - local, np.sin((1.0 - local) * angle) / safe)
    w_second = np.where(near, local, np.sin(local * angle) / safe)
    out_q = w_first * first + w_second * second
    return out_p, out_q / np.linalg.norm(out_q, axis=1, keepdims=True)
