"""
SO(3) / SE(3) geometry utilities.
Quaternion convention: wxyz (scalar-first).
"""

from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.spatial.transform import Rotation

_EPS = 1e-10


def _wxyz_to_xyzw(q: np.ndarray) -> np.ndarray:
    """wxyz (scalar first) -> xyzw (scipy convention)."""
    q = np.asarray(q).reshape(4)
    return np.array([q[1], q[2], q[3], q[0]], dtype=q.dtype)


def _xyzw_to_wxyz(q: np.ndarray) -> np.ndarray:
    """xyzw (scipy) -> wxyz (scalar first)."""
    q = np.asarray(q).reshape(4)
    return np.array([q[3], q[0], q[1], q[2]], dtype=q.dtype)


def quat_to_rot(quat: np.ndarray) -> np.ndarray:
    """
    Quaternion to rotation matrix (SO3).
    quat: (4,) wxyz.
    Returns: (3,3) rotation matrix.
    """
    q = np.asarray(quat).reshape(4)
    r = Rotation.from_quat(_wxyz_to_xyzw(q))
    return r.as_matrix()


def rot_to_quat(rot: np.ndarray) -> np.ndarray:
    """
    Rotation matrix to quaternion (wxyz).
    rot: (3,3).
    Returns: (4,) wxyz.
    """
    R = np.asarray(rot).reshape(3, 3)
    r = Rotation.from_matrix(R)
    return _xyzw_to_wxyz(r.as_quat())


def x_rot(angle: float) -> np.ndarray:
    """Rotation matrix about x-axis."""
    return Rotation.from_euler("x", angle).as_matrix()


def y_rot(angle: float) -> np.ndarray:
    """Rotation matrix about y-axis."""
    return Rotation.from_euler("y", angle).as_matrix()


def z_rot(angle: float) -> np.ndarray:
    """Rotation matrix about z-axis."""
    return Rotation.from_euler("z", angle).as_matrix()


def euler_to_rot(angles: np.ndarray) -> np.ndarray:
    """Euler XYZ (extrinsic) to rotation matrix. angles: (3,) [rx, ry, rz]."""
    a = np.asarray(angles).reshape(3)
    return Rotation.from_euler("xyz", a).as_matrix()


def rot_to_euler(rot: np.ndarray) -> np.ndarray:
    """Rotation matrix to Euler XYZ. Returns (3,) [rx, ry, rz]."""
    R = np.asarray(rot).reshape(3, 3)
    return Rotation.from_matrix(R).as_euler("xyz")


def rot_to_axis_angle(rot: np.ndarray) -> np.ndarray:
    """Rotation matrix to axis-angle (rotation vector). (3,) in rad."""
    R = np.asarray(rot).reshape(3, 3)
    r = Rotation.from_matrix(R)
    return r.as_rotvec()


def axis_angle_to_rot(axis_angle: np.ndarray) -> np.ndarray:
    """Axis-angle to rotation matrix."""
    v = np.asarray(axis_angle).reshape(3)
    return Rotation.from_rotvec(v).as_matrix()


def axis_angle_to_quat(rotvec: np.ndarray) -> np.ndarray:
    """Axis-angle to quaternion (wxyz)."""
    v = np.asarray(rotvec).reshape(3)
    n = np.linalg.norm(v)
    if n < _EPS:
        return np.array([1.0, 0.0, 0.0, 0.0])
    r = Rotation.from_rotvec(v)
    return _xyzw_to_wxyz(r.as_quat())


def quat_to_axis_angle(quat: np.ndarray) -> np.ndarray:
    """Quaternion (wxyz) to axis-angle. Single (4,) or batch (N,4) -> (3,) or (N,3)."""
    q = np.asarray(quat)
    if q.ndim == 1:
        q = q.reshape(1, 4)
        single = True
    else:
        single = False
    r = Rotation.from_quat(_wxyz_to_xyzw(q))
    out = r.as_rotvec()
    return out.reshape(-1)[:3] if single else out


def quat_inv(quat: np.ndarray) -> np.ndarray:
    """Inverse of unit quaternion (wxyz). q^{-1} = (w, -x, -y, -z)."""
    q = np.asarray(quat).reshape(4)
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=q.dtype)


def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Multiply quaternions (wxyz): q1 * q2."""
    w1, x1, y1, z1 = np.asarray(q1).reshape(4)
    w2, x2, y2, z2 = np.asarray(q2).reshape(4)
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    return np.array([w, x, y, z])


def quat_slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    """
    Spherical linear interpolation between two unit quaternions (wxyz).
    t in [0, 1]. Returns (4,) wxyz.
    """
    from scipy.spatial.transform import Slerp
    q0 = np.asarray(q0).reshape(4)
    q1 = np.asarray(q1).reshape(4)
    q1 = quat_ensure_continuous(q1, q0)
    key_times = np.array([0.0, 1.0])
    rots = Rotation.from_quat(np.stack([_wxyz_to_xyzw(q0), _wxyz_to_xyzw(q1)]))
    slerp = Slerp(key_times, rots)
    r = slerp(float(t))
    return _xyzw_to_wxyz(r.as_quat())


def quat_relative_axis_angle(q_from: np.ndarray, q_to: np.ndarray) -> np.ndarray:
    """
    Axis-angle (3,) of the relative rotation from q_from to q_to:
    R_to @ R_from^T, i.e. q_to * q_from^{-1}. Magnitude is geodesic distance in rad.
    """
    q_rel = quat_multiply(q_to, quat_inv(q_from))
    return quat_to_axis_angle(q_rel)


def quat_ensure_continuous(q_current: np.ndarray, q_prev: np.ndarray) -> np.ndarray:
    """Flip sign of q_current so q_current · q_prev >= 0 (same hemisphere)."""
    qc = np.asarray(q_current).reshape(4)
    qp = np.asarray(q_prev).reshape(4)
    if np.dot(qc, qp) < 0:
        return -qc
    return qc


def bound_angle(angle: float) -> float:
    """Wrap angle to (-pi, pi]."""
    a = float(angle)
    if a > np.pi:
        a -= 2 * np.pi
    elif a <= -np.pi:
        a += 2 * np.pi
    return a


def _unit_orthogonal_to(axis: np.ndarray, candidates: Sequence[np.ndarray]) -> np.ndarray:
    """Return the first candidate projected onto the plane normal to ``axis``."""
    for candidate in candidates:
        c = np.asarray(candidate, dtype=np.float64).reshape(3)
        y = c - np.dot(c, axis) * axis
        n = np.linalg.norm(y)
        if n > 1e-6:
            return y / n
    return np.array([0.0, 1.0, 0.0])


def estimate_initial_frame_svd(
    positions: np.ndarray,
    window: int = 8,
    *,
    tangent: Optional[np.ndarray] = None,
    collinear_ratio_tol: float = 0.05,
    max_window: Optional[int] = None,
    gauge_up: Sequence[float] = (0.0, 0.0, 1.0),
    return_info: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, Any]]]:
    """
    Estimate a trajectory-relative initial frame from a window of samples by SVD.

    The first ``window`` positions are centered and decomposed as
    ``X = U S V^T``. The x axis is the principal direction ``v1`` of this first
    window, signed toward its net displacement. The z axis is the plane normal
    ``v3`` signed by the turning direction ``d_a x d_b``, where ``d_a`` and
    ``d_b`` are the chords of the first and second half of the window, and
    ``y = z x x``.

    If the window is nearly collinear (``s2 / s1 < collinear_ratio_tol``), it is
    doubled until it is not or until ``max_window`` samples (default: all) are
    used. Growing only affects the plane; the x axis always comes from the
    first window, so curvature does not bias it. The plane from the largest
    window is used as long as it is numerically defined. Only an exactly
    straight (or stationary) trajectory falls back to a declared gauge,
    ``y = normalize(g - (g . x) x)`` with ``g = gauge_up``, reported as
    ``frame_gauge = "fallback"``. On a straight
    path the double-reflection transport never turns the frame, so the gauge
    choice does not change the invariants.

    Every step uses only differences of positions and signs fixed by the data,
    so the frame rotates with the trajectory: for a rigid transform
    ``p -> R p + t`` the returned frame becomes ``R F``.

    Args:
        positions: (N, 3) positions, N >= 2.
        window: number of leading samples in the first SVD window (>= 3).
        tangent: optional (3,) x axis to keep (for example the first
            displacement, so the encoder stays exactly decodable). The SVD
            plane then only sets the roll about this axis.
        collinear_ratio_tol: s2/s1 ratio below which the window is grown.
        max_window: cap on the grown window, in samples (default: N).
        gauge_up: (3,) gauge direction used only for straight trajectories.
        return_info: if True, also return a diagnostics dict.

    Returns:
        (3, 3) rotation matrix whose columns are the x, y and z axes, and the
        diagnostics dict (``window_used``, ``singular_ratio``, ``frame_gauge``,
        ``tangent_svd``) when ``return_info`` is True.
    """
    pts = np.asarray(positions, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] < 2:
        raise ValueError("positions must have shape (N, 3) with N >= 2")
    if int(window) != window or window < 3:
        raise ValueError("window must be an integer >= 3")
    if collinear_ratio_tol < 0:
        raise ValueError("collinear_ratio_tol must be non-negative")
    n = pts.shape[0]
    cap = n if max_window is None else int(min(max(max_window, 3), n))
    k = int(min(window, cap))

    def _svd(count: int) -> Tuple[np.ndarray, np.ndarray]:
        block = pts[:count] - pts[:count].mean(axis=0)
        _, sv, vt = np.linalg.svd(block, full_matrices=True)
        sv = np.concatenate([sv, np.zeros(3 - sv.shape[0])])
        return sv, vt

    def _signed_principal(count: int, sv_: np.ndarray, vt_: np.ndarray) -> Optional[np.ndarray]:
        if sv_[0] <= _EPS:
            return None
        v1 = vt_[0]
        return -v1 if np.dot(v1, pts[count - 1] - pts[0]) < 0 else v1

    sv, vt = _svd(k)
    # The tangent comes from the first window only: growing it would let
    # curvature bias the direction. The window grows only to define the plane.
    tangent_svd = _signed_principal(k, sv, vt)
    while k < cap and (sv[0] <= _EPS or sv[1] < collinear_ratio_tol * sv[0]):
        k = int(min(2 * k, cap))
        sv, vt = _svd(k)
        if tangent_svd is None:
            tangent_svd = _signed_principal(k, sv, vt)

    scale = float(sv[0])
    ratio = float(sv[1] / scale) if scale > _EPS else 0.0

    if tangent is not None:
        x = np.asarray(tangent, dtype=np.float64).reshape(3)
        nx = np.linalg.norm(x)
        if nx <= _EPS:
            raise ValueError("tangent must be a non-zero vector")
        x = x / nx
    elif tangent_svd is not None:
        x = tangent_svd.copy()
    else:
        x = np.array([1.0, 0.0, 0.0])

    gauge = "svd"
    y = None
    if scale > _EPS and sv[1] > 1e-9 * scale:
        h = k // 2
        d_a = pts[h] - pts[0]
        d_b = pts[k - 1] - pts[h]
        z = vt[2]
        if float(np.dot(z, np.cross(d_a, d_b))) < 0:
            z = -z
        z = z - np.dot(z, x) * x
        nz = np.linalg.norm(z)
        if nz > 1e-9:
            y = np.cross(z / nz, x)
    if y is None:
        gauge = "fallback"
        y = _unit_orthogonal_to(
            x,
            (
                np.asarray(gauge_up, dtype=np.float64),
                np.array([1.0, 0.0, 0.0]),
                np.array([0.0, 1.0, 0.0]),
            ),
        )
    y = y / np.linalg.norm(y)
    frame = np.column_stack((x, y, np.cross(x, y)))
    if not return_info:
        return frame
    info: Dict[str, Any] = {
        "window_used": k,
        "singular_ratio": ratio,
        "frame_gauge": gauge,
        "tangent_svd": None if tangent_svd is None else tangent_svd.copy(),
    }
    return frame, info

