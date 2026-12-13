"""Similarity and distance measures for invariant sequences."""

import numpy as np
from typing import Optional

from dhb_xr.core import geometry as geom


def quaternion_geodesic_distance(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Quaternion geodesic distance (rad). q1, q2: (..., 4) wxyz. Returns scalar or array."""
    q1 = np.asarray(q1).reshape(-1, 4)
    q2 = np.asarray(q2).reshape(-1, 4)
    dot = np.abs(np.sum(q1 * q2, axis=-1))
    dot = np.clip(dot, 0, 1)
    return 2 * np.arccos(dot)


def _interpolate_sequence(seq: np.ndarray, target_len: int) -> np.ndarray:
    """Linearly interpolate a (N, k) sequence to (target_len, k)."""
    n, k = seq.shape
    old_t = np.linspace(0, 1, n)
    new_t = np.linspace(0, 1, target_len)
    result = np.empty((target_len, k), dtype=seq.dtype)
    for col in range(k):
        result[:, col] = np.interp(new_t, old_t, seq[:, col])
    return result


def invariant_distance(
    U: np.ndarray,
    V: np.ndarray,
    weights: Optional[np.ndarray] = None,
    use_quat_geodesic: bool = False,
    quat_start_idx: int = 1,
    quat_len: int = 4,
) -> float:
    """
    Aligned L2 distance between invariant sequences.
    U, V: (N, 2*k) or (N, k_lin + k_ang). If use_quat_geodesic, angular quaternion part uses geodesic.
    """
    U = np.asarray(U, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)
    if U.ndim != 2 or V.ndim != 2:
        raise ValueError("U and V must be 2-D arrays (N, k)")
    if U.shape[1] != V.shape[1]:
        raise ValueError(f"Feature dimension mismatch: {U.shape[1]} vs {V.shape[1]}")
    # Interpolate shorter sequence to match the longer one
    if U.shape[0] != V.shape[0]:
        target_len = max(U.shape[0], V.shape[0])
        if U.shape[0] != target_len:
            U = _interpolate_sequence(U, target_len)
        if V.shape[0] != target_len:
            V = _interpolate_sequence(V, target_len)
    if weights is None:
        weights = np.ones(U.shape[1])
    weights = np.asarray(weights).reshape(-1)
    diff = U - V
    if use_quat_geodesic:
        # Assume linear then angular; each component [m, ...]. Angular has quat at [quat_start_idx:quat_start_idx+quat_len]
        half = U.shape[1] // 2
        for i in range(U.shape[0]):
            for j in [0, 1]:
                base = j * half
                if base + quat_start_idx + quat_len <= U.shape[1]:
                    q1 = U[i, base + quat_start_idx : base + quat_start_idx + quat_len]
                    q2 = V[i, base + quat_start_idx : base + quat_start_idx + quat_len]
                    d = quaternion_geodesic_distance(q1, q2)
                    diff[i, base + quat_start_idx] = d
        dist = np.sqrt(np.sum(weights * (diff ** 2)))
    else:
        dist = np.sqrt(np.sum(weights * (diff ** 2)))
    return float(dist)



ROLL_INVARIANT_BLOCK = 4
"""Columns per DHB-DR block: [m, rx, ry, rz] (step, then relative-rotation Euler XYZ)."""


def _roll_ready_pair(u: np.ndarray, v: np.ndarray) -> tuple:
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    if u.ndim != 2 or v.ndim != 2:
        raise ValueError("u and v must be 2-D arrays (N, k)")
    if u.shape[1] != v.shape[1]:
        raise ValueError(f"Feature dimension mismatch: {u.shape[1]} vs {v.shape[1]}")
    if u.shape[1] == 0 or u.shape[1] % ROLL_INVARIANT_BLOCK != 0:
        raise ValueError(
            "roll-invariant distance needs DHB-DR invariants with 4 columns per "
            f"block ([m, rx, ry, rz]); got {u.shape[1]} columns"
        )
    if u.shape[0] != v.shape[0]:
        target_len = max(u.shape[0], v.shape[0])
        if u.shape[0] != target_len:
            u = _interpolate_sequence(u, target_len)
        if v.shape[0] != target_len:
            v = _interpolate_sequence(v, target_len)
    return u, v


def _euler_xyz_to_rotvec(angles: np.ndarray) -> np.ndarray:
    """Vectorized extrinsic Euler XYZ (as in ``geometry.rot_to_euler``) to rotation vectors."""
    half = 0.5 * np.asarray(angles, dtype=np.float64)
    cx, sx = np.cos(half[..., 0]), np.sin(half[..., 0])
    cy, sy = np.cos(half[..., 1]), np.sin(half[..., 1])
    cz, sz = np.cos(half[..., 2]), np.sin(half[..., 2])
    # q = qz * qy * qx (Hamilton, w first): extrinsic x, then y, then z.
    w = cz * cy * cx + sz * sy * sx
    x = cz * cy * sx - sz * sy * cx
    y = cz * sy * cx + sz * cy * sx
    z = sz * cy * cx - cz * sy * sx
    vec = np.stack([x, y, z], axis=-1)
    sign = np.where(w < 0.0, -1.0, 1.0)
    w = w * sign
    vec = vec * sign[..., None]
    norm = np.linalg.norm(vec, axis=-1)
    angle = 2.0 * np.arctan2(norm, w)
    small = norm < 1e-12
    scale = np.where(small, 2.0 / np.where(small, w, 1.0), angle / np.where(small, 1.0, norm))
    return vec * scale[..., None]


def _roll_features(u: np.ndarray) -> tuple:
    """Per-block roll-free columns ([m, rx] pairs) and complex bends ry + i rz (rotvec)."""
    n, k = u.shape
    blocks = u.reshape(n, k // ROLL_INVARIANT_BLOCK, ROLL_INVARIANT_BLOCK)
    r = _euler_xyz_to_rotvec(blocks[:, :, 1:4])
    fixed = np.stack([blocks[:, :, 0], r[:, :, 0]], axis=2).reshape(n, -1)
    return fixed, r[:, :, 1] + 1j * r[:, :, 2]


def _roll_distance_from_features(fu: tuple, fv: tuple) -> float:
    """Roll-aligned distance from two same-length ``_roll_features`` results."""
    fixed_u, zu = fu
    fixed_v, zv = fv
    cross = np.sum(np.conj(zv) * zu, axis=0)
    magnitude = np.abs(cross)
    # Optimal per-block phase e^{i phi} = cross / |cross|; evaluating the aligned
    # residual directly avoids the cancellation of |zu|^2 + |zv|^2 - 2|cross|.
    phase = np.where(magnitude > 0.0, cross / np.where(magnitude > 0.0, magnitude, 1.0), 1.0)
    total = float(np.sum((fixed_u - fixed_v) ** 2))
    total += float(np.sum(np.abs(zu - zv * phase) ** 2))
    return float(np.sqrt(total))


def roll_alignment(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """
    Optimal constant roll offset (rad) per DHB-DR block that maps ``v`` onto ``u``.

    Returns one angle per 4-column block (linear, then angular for an ``(N, 8)``
    encoding). Turning ``v``'s ``(ry, rz)`` rotation-vector components by the
    returned angle minimizes the distance of :func:`roll_invariant_distance`.
    The angle is 0 when either block has no bend.
    """
    u, v = _roll_ready_pair(u, v)
    _, zu = _roll_features(u)
    _, zv = _roll_features(v)
    cross = np.sum(np.conj(zv) * zu, axis=0)
    return np.where(np.abs(cross) > 0.0, np.angle(cross), 0.0).astype(np.float64)


def roll_invariant_distance(u: np.ndarray, v: np.ndarray) -> float:
    """
    L2 distance between DHB-DR invariant sequences, minimized over a constant roll gauge.

    Each DHB-DR block ``[m, rx, ry, rz]`` stores a step (length or angle) and the
    Euler XYZ angles of the frame-to-frame rotation ``R_rel``. The x axis of the
    transported frame follows the motion; the y axis (the roll gauge) is fixed
    only by the first few samples. Rotating the initial y axis by ``phi`` about x
    rotates every transported frame by ``phi`` (double-reflection transport is
    linear in the frame), so ``R_rel`` becomes ``Rx(-phi) R_rel Rx(phi)``: in
    rotation-vector form ``r = (rx, ry, rz)`` keeps ``rx`` and turns ``(ry, rz)``
    by ``phi``. On nearly straight starts, or with position noise, that initial
    roll is poorly determined and can differ between a query and a stored entry
    of the same shape, which inflates the plain L2 distance.

    This distance converts each block to rotation vectors and minimizes the L2
    distance over one roll angle per block in closed form (2-D Procrustes on
    the complex numbers ``z = ry + i rz``)::

        d^2 = sum |dm|^2 + |drx|^2 + |z_U - e^{i phi*} z_V|^2,
        e^{i phi*} = <z_V, z_U> / |<z_V, z_U>|

    It is symmetric, non-negative, zero for identical sequences, and unchanged
    when either sequence's roll gauge is rotated by a constant. Step lengths,
    bend magnitudes and the relative directions of successive bends (torsion)
    all still count; only the single global roll per block is factored out.
    Sequences of different lengths are linearly interpolated to the longer
    length first, as in :func:`invariant_distance`.

    Args:
        u, v: ``(N, 4 * b)`` DHB-DR invariants, e.g. the ``(N, 8)`` linear and
            angular blocks stored by ``MotionDatabase`` and ``PrimitiveMemory``.

    Returns:
        The roll-aligned distance (rotation-vector units for the angle columns).
    """
    u, v = _roll_ready_pair(u, v)
    return _roll_distance_from_features(_roll_features(u), _roll_features(v))


def _roll_invariant_distances(query: np.ndarray, stored: list, cache: dict, keys: list) -> list:
    """``roll_invariant_distance(query, s)`` for every ``s`` in ``stored``.

    Roll features of stored arrays are cached in ``cache[key] = (array, features)``
    and reused while the same array object is stored under that key. Pairs of
    different lengths fall back to :func:`roll_invariant_distance` (which
    interpolates the raw invariants first), so results are identical.
    """
    q = np.asarray(query, dtype=np.float64)
    _roll_ready_pair(q, q)
    fq = _roll_features(q)
    out = []
    for key, arr in zip(keys, stored):
        if arr.shape != q.shape:
            out.append(roll_invariant_distance(q, arr))
            continue
        hit = cache.get(key)
        if hit is None or hit[0] is not arr:
            hit = (arr, _roll_features(np.asarray(arr, dtype=np.float64)))
            cache[key] = hit
        out.append(_roll_distance_from_features(fq, hit[1]))
    return out


def _soft_min(a: float, b: float, c: float, gamma: float) -> float:
    """Soft minimum: -gamma * log(exp(-a/gamma) + exp(-b/gamma) + exp(-c/gamma)).

    Uses the log-sum-exp trick for numerical stability.
    """
    vals = np.array([a, b, c])
    min_val = np.min(vals)
    return min_val - gamma * np.log(np.sum(np.exp(-(vals - min_val) / gamma)))


def soft_dtw_distance(
    U: np.ndarray,
    V: np.ndarray,
    gamma: float = 1.0,
) -> float:
    """Soft-DTW (differentiable) between two sequences.

    Uses dtaidistance if available, otherwise a pure-numpy soft-DTW
    implementation with the gamma smoothing parameter.  As gamma -> 0
    this converges to hard DTW.
    """
    U = np.asarray(U, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)
    n, m = len(U), len(V)
    D = np.full((n + 1, m + 1), np.inf, dtype=np.float64)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d_ij = float(np.sum((U[i - 1] - V[j - 1]) ** 2))
            D[i, j] = d_ij + _soft_min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1], gamma)
    return float(D[n, m])
