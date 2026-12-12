"""Endpoint-nullspace bending and single-homotopy shooting of DHB-DR linear invariants.

A demonstration's linear DHB-DR invariants ``lin_inv`` (shape ``(L, 4)``, rows
``[m, rx, ry, rz]``) decode to ``L + 1`` positions from a start position ``p0``
and an initial linear frame ``initial_frame`` (``R[0]``)::

    p[i + 1] = p[i] + m[i] * R[i][:, 0]
    R[i + 1] = R[i] @ EulerXYZ(rx[i], ry[i], rz[i])

This module bends that path with a low-dimensional parameter ``theta`` applied
to the invariants, never to Cartesian points::

    m[i]  = m0[i] * exp(B[i] @ theta_log_m)
    ry[i] = ry0[i] + B[i] @ theta_ry
    rz[i] = rz0[i] + B[i] @ theta_rz

``B`` is a clamped B-spline basis with ``K`` functions per channel, so the
bend is smooth along the path. The twist channel ``rx`` and every angular
(orientation) invariant stay untouched.

Two solvers share that parameterization:

* :func:`bend_to_clearance` takes Gauss-Newton steps on a clearance residual
  inside the nullspace of the endpoint Jacobian. The endpoint residual pins the
  final position and the final travel direction (rank 5). Each step is followed
  by Gauss-Newton endpoint corrections because a nullspace step is only
  first-order exact.
* :func:`shoot_single_homotopy` samples ``theta`` around one mean (one
  homotopy class), decodes the batch, and updates the mean with
  exponentially weighted scores (MPPI-style). It never averages across
  classes: call it once per class seed. It finishes with a
  :func:`bend_to_clearance` polish so endpoints are exact.

Because ``theta`` acts on invariants, a rigid transform of the start pose,
goal and obstacle field transforms the bent path and leaves ``theta``
unchanged.

The final "tangent" used here is the direction of the last decoded segment,
``R[L - 1][:, 0]``: the frame that places the final position. The last row's
rotation does not move any position, so it is not part of the endpoint.

CasADi is optional. With ``backend="auto"`` the exact Jacobians come from the
graph built by
:func:`dhb_xr.optimization.export_casadi_decode.build_bend_function`; without
CasADi a batched NumPy decoder with central differences is used.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable, Optional, Sequence

import numpy as np

ESDF = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]
"""``esdf(points (M, 3)) -> (phi (M,), grad (M, 3))``: signed distance and its gradient."""

_CHANNEL_COLUMNS = {"log_m": 0, "rx": 1, "ry": 2, "rz": 3}
_GIMBAL_WARN_RAD = 1.2


# ---------------------------------------------------------------------------
# basis and parameterization


@dataclass(frozen=True)
class BendBasis:
    """Clamped B-spline basis applied per invariant channel.

    Attributes:
        knots_per_channel: Number of basis functions ``K`` per channel.
        channels: Channels to bend. ``"log_m"`` scales step lengths and is
            needed for first-order control of the along-chord endpoint;
            ``"ry"`` and ``"rz"`` bend the path. ``"rx"`` (twist) is allowed but
            not recommended.
        degree: Spline degree.
    """

    knots_per_channel: int = 8
    channels: tuple[str, ...] = ("log_m", "ry", "rz")
    degree: int = 3

    def __post_init__(self) -> None:
        if not self.channels:
            raise ValueError("channels must be non-empty")
        unknown = [c for c in self.channels if c not in _CHANNEL_COLUMNS]
        if unknown:
            raise ValueError(f"unknown bend channels {unknown}; use {sorted(_CHANNEL_COLUMNS)}")
        if len(set(self.channels)) != len(self.channels):
            raise ValueError("channels must be unique")
        if self.degree < 1:
            raise ValueError("degree must be >= 1")
        if self.knots_per_channel < self.degree + 1:
            raise ValueError("knots_per_channel must be >= degree + 1")

    @property
    def num_params(self) -> int:
        """Total parameter count ``p = K * len(channels)``."""
        return self.knots_per_channel * len(self.channels)


def bspline_basis(rows: int, knots_per_channel: int = 8, degree: int = 3) -> np.ndarray:
    """Return the clamped B-spline design matrix ``(rows, K)``.

    Row ``i`` is evaluated at ``u = (i + 0.5) / rows`` so every row sees a
    partition of unity.
    """
    from scipy.interpolate import BSpline

    if rows < 1:
        raise ValueError("rows must be >= 1")
    k = int(degree)
    n_knots = int(knots_per_channel)
    if n_knots < k + 1:
        raise ValueError("knots_per_channel must be >= degree + 1")
    t = np.r_[[0.0] * k, np.linspace(0.0, 1.0, n_knots - k + 1), [1.0] * k]
    u = (np.arange(rows) + 0.5) / rows
    bmat = np.zeros((rows, n_knots))
    for j in range(n_knots):
        c = np.zeros(n_knots)
        c[j] = 1.0
        bmat[:, j] = BSpline(t, c, k, extrapolate=False)(u)
    return np.nan_to_num(bmat)


@lru_cache(maxsize=32)
def _cached_basis(rows: int, n_knots: int, degree: int) -> np.ndarray:
    bmat = bspline_basis(rows, n_knots, degree)
    bmat.setflags(write=False)
    return bmat


def apply_bend(
    lin_inv: np.ndarray, theta: np.ndarray, basis: BendBasis = BendBasis()
) -> np.ndarray:
    """Apply ``theta`` to linear invariants.

    Args:
        lin_inv: ``(L, 4)`` or batched ``(B, L, 4)`` rows ``[m, rx, ry, rz]``.
        theta: ``(p,)`` or ``(B, p)`` with ``p = basis.num_params``; channel
            blocks follow ``basis.channels``.

    Returns:
        Bent invariants with the shape of the broadcast batch.
    """
    lin = np.asarray(lin_inv, dtype=np.float64)
    th = np.asarray(theta, dtype=np.float64)
    if lin.shape[-1] != 4:
        raise ValueError("lin_inv must have 4 columns [m, rx, ry, rz]")
    if th.shape[-1] != basis.num_params:
        raise ValueError(f"theta must have {basis.num_params} entries, got {th.shape[-1]}")
    n_rows = lin.shape[-2]
    bmat = _cached_basis(n_rows, basis.knots_per_channel, basis.degree)
    n_knots = basis.knots_per_channel
    batch_shape = np.broadcast_shapes(lin.shape[:-2], th.shape[:-1])
    out = np.array(np.broadcast_to(lin, batch_shape + (n_rows, 4)), dtype=np.float64)
    for c, name in enumerate(basis.channels):
        delta = th[..., c * n_knots : (c + 1) * n_knots] @ bmat.T  # (..., L)
        col = _CHANNEL_COLUMNS[name]
        if name == "log_m":
            out[..., col] = out[..., col] * np.exp(delta)
        else:
            out[..., col] = out[..., col] + delta
    return out


# ---------------------------------------------------------------------------
# NumPy reference decoder


def _euler_xyz_batch(angles: np.ndarray) -> np.ndarray:
    """Extrinsic xyz Euler angles ``(..., 3)`` to ``(..., 3, 3)`` (``Rz @ Ry @ Rx``)."""
    rx, ry, rz = angles[..., 0], angles[..., 1], angles[..., 2]
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    frame = np.empty(angles.shape[:-1] + (3, 3))
    frame[..., 0, 0] = cz * cy
    frame[..., 0, 1] = cz * sy * sx - sz * cx
    frame[..., 0, 2] = cz * sy * cx + sz * sx
    frame[..., 1, 0] = sz * cy
    frame[..., 1, 1] = sz * sy * sx + cz * cx
    frame[..., 1, 2] = sz * sy * cx - cz * sx
    frame[..., 2, 0] = -sy
    frame[..., 2, 1] = cy * sx
    frame[..., 2, 2] = cy * cx
    return frame


def decode_linear_positions(
    lin_inv: np.ndarray, p0: np.ndarray, initial_frame: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Decode linear DHB-DR invariants to positions.

    Args:
        lin_inv: ``(L, 4)`` or ``(B, L, 4)``.
        p0: ``(3,)`` start position.
        initial_frame: ``(3, 3)`` initial linear frame (columns x, y, z).

    Returns:
        ``positions`` ``(..., L + 1, 3)`` and ``arrival_frame`` ``(..., 3, 3)``,
        the frame that placed the final position (``R[L - 1]``).
    """
    lin = np.asarray(lin_inv, dtype=np.float64)
    squeeze = lin.ndim == 2
    if squeeze:
        lin = lin[None]
    n_batch, n_rows, _ = lin.shape
    if n_rows < 1:
        raise ValueError("lin_inv must have at least one row")
    rots = _euler_xyz_batch(lin[..., 1:4])
    pos = np.empty((n_batch, n_rows + 1, 3))
    pos[:, 0] = np.asarray(p0, dtype=np.float64).reshape(3)
    frame = np.broadcast_to(
        np.asarray(initial_frame, dtype=np.float64).reshape(3, 3), (n_batch, 3, 3)
    ).copy()
    arrival = frame
    for i in range(n_rows):
        pos[:, i + 1] = pos[:, i] + lin[:, i, 0:1] * frame[:, :, 0]
        arrival = frame
        frame = frame @ rots[:, i]
    if squeeze:
        return pos[0], arrival[0]
    return pos, arrival


# ---------------------------------------------------------------------------
# obstacle fields


@dataclass(frozen=True)
class SphereESDF:
    """Exact signed distance to a union of spheres.

    Args:
        spheres: ``(J, 4)`` rows ``[cx, cy, cz, r]``.
    """

    spheres: np.ndarray

    def __post_init__(self) -> None:
        s = np.atleast_2d(np.asarray(self.spheres, dtype=np.float64))
        if s.ndim != 2 or s.shape[1] != 4 or s.shape[0] < 1:
            raise ValueError("spheres must have shape (J, 4)")
        if np.any(s[:, 3] < 0) or not np.all(np.isfinite(s)):
            raise ValueError("sphere radii must be non-negative and finite")
        object.__setattr__(self, "spheres", s)

    def __call__(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        diff = pts[:, None, :] - self.spheres[None, :, :3]
        dist = np.linalg.norm(diff, axis=-1)
        sd = dist - self.spheres[None, :, 3]
        j = np.argmin(sd, axis=1)
        idx = np.arange(len(pts))
        phi = sd[idx, j]
        d = dist[idx, j]
        grad = diff[idx, j] / np.maximum(d, 1e-12)[:, None]
        grad[d < 1e-12] = np.array([0.0, 0.0, 1.0])
        return phi, grad

    def transformed(self, rotation: np.ndarray, translation: np.ndarray) -> "SphereESDF":
        """Return the field after the rigid transform ``x -> R x + t``."""
        rot = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
        t = np.asarray(translation, dtype=np.float64).reshape(3)
        s = self.spheres.copy()
        s[:, :3] = s[:, :3] @ rot.T + t
        return SphereESDF(s)


# ---------------------------------------------------------------------------
# evaluation backends


def _check_frame(initial_frame: np.ndarray) -> np.ndarray:
    frame = np.asarray(initial_frame, dtype=np.float64).reshape(3, 3)
    if not np.all(np.isfinite(frame)):
        raise ValueError("initial_frame must be finite")
    if np.abs(frame.T @ frame - np.eye(3)).max() > 1e-6 or np.linalg.det(frame) < 0.0:
        raise ValueError("initial_frame must be a proper rotation matrix")
    return frame


class _Evaluator:
    """Positions, endpoint and their Jacobians with respect to theta."""

    def __init__(self, lin_inv, p0, initial_frame, basis: BendBasis, backend: str, fd_step: float):
        self.lin = np.asarray(lin_inv, dtype=np.float64)
        self.p0 = np.asarray(p0, dtype=np.float64).reshape(3)
        self.initial_frame = initial_frame
        self.basis = basis
        self.fd_step = float(fd_step)
        self.n_rows = self.lin.shape[0]
        self.p = basis.num_params
        self.backend = backend
        if backend == "casadi":
            from dhb_xr.optimization.export_casadi_decode import build_bend_function

            self._fn = build_bend_function(self.n_rows + 1, basis)
            self._args = (
                self.lin[:, 0],
                self.lin[:, 1:4].reshape(-1),
                self.p0,
                self.initial_frame.flatten(order="F"),
            )

    def full(self, theta: np.ndarray):
        """Return ``P (N,3)``, ``end (9,)``, ``J_end (9,p)``, ``dP (N,3,p)``."""
        n_pos = self.n_rows + 1
        if self.backend == "casadi":
            pos, end, jac_end, dpos = self._fn(theta, *self._args)
            pos = np.asarray(pos).reshape(n_pos, 3)
            end = np.asarray(end).reshape(9)
            jac_end = np.asarray(jac_end).reshape(9, self.p)
            dpos = np.asarray(dpos).reshape(n_pos, 3, self.p)
            return pos, end, jac_end, dpos
        h = self.fd_step
        eye = np.eye(self.p)
        thetas = np.concatenate([theta[None], theta + h * eye, theta - h * eye], axis=0)
        bent = apply_bend(self.lin, thetas, self.basis)
        pos_batch, frames_end = decode_linear_positions(bent, self.p0, self.initial_frame)
        ends = np.concatenate([pos_batch[:, -1], frames_end[:, :, 0], frames_end[:, :, 1]], axis=1)
        pos = pos_batch[0]
        end = ends[0]
        dpos = (pos_batch[1 : 1 + self.p] - pos_batch[1 + self.p :]) / (2 * h)  # (p, N, 3)
        jac_end = ((ends[1 : 1 + self.p] - ends[1 + self.p :]) / (2 * h)).T
        return pos, end, jac_end, np.moveaxis(dpos, 0, -1)


def _resolve_backend(backend: str) -> str:
    backend = backend.lower()
    if backend not in {"auto", "casadi", "numpy"}:
        raise ValueError("backend must be 'auto', 'casadi', or 'numpy'")
    if backend == "numpy":
        return backend
    try:
        import casadi  # noqa: F401
    except ImportError:
        if backend == "casadi":
            raise ImportError("backend='casadi' requires casadi: pip install dhb_xr[optimization]")
        return "numpy"
    return "casadi"


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def _unit(v, name: str) -> np.ndarray:
    a = np.asarray(v, dtype=np.float64).reshape(3)
    n = np.linalg.norm(a)
    if not np.isfinite(n) or n < 1e-12:
        raise ValueError(f"{name} must be a finite non-zero 3-vector")
    return a / n


def _pinv_svd(jac: np.ndarray, rcond: float = 1e-6) -> tuple[np.ndarray, np.ndarray, int]:
    """Pseudo-inverse and nullspace basis with a relative singular-value cutoff."""
    u_mat, svals, vt = np.linalg.svd(jac, full_matrices=True)
    smax = svals[0] if svals.size else 0.0
    rank = int(np.sum(svals > rcond * max(smax, 1e-300)))
    svals_inv = np.zeros_like(svals)
    svals_inv[:rank] = 1.0 / svals[:rank]
    pinv = (vt[: len(svals)].T * svals_inv) @ u_mat[:, : len(svals)].T
    null_basis = vt[rank:].T
    return pinv, null_basis, rank


# ---------------------------------------------------------------------------
# endpoint-nullspace bending


@dataclass
class BendResult:
    """Outcome of :func:`bend_to_clearance`.

    ``endpoint_error_m`` is ``||p_N - goal_position||``; ``tangent_error_rad``
    is the angle between the final segment direction and ``goal_tangent``.
    ``converged`` means clearance reached ``safety_margin_m - clearance_tol_m``
    with endpoint and tangent errors under their tolerances.
    """

    theta: np.ndarray
    linear_invariants: np.ndarray
    positions: np.ndarray
    min_clearance_m: float
    endpoint_error_m: float
    tangent_error_rad: float
    iterations: int
    converged: bool
    backend: str
    endpoint_rank: int = 0
    max_abs_ry_rad: float = 0.0
    solve_time_s: float = 0.0
    history: list = field(default_factory=list)


def _endpoint_terms(end, jac_end, goal_position, goal_tangent, tangent_weight):
    p_end, t_end = end[0:3], end[3:6]
    cross_t = _skew(goal_tangent)
    e = np.concatenate([p_end - goal_position, tangent_weight * (cross_t @ t_end)])
    jac_e = np.vstack([jac_end[0:3], tangent_weight * (cross_t @ jac_end[3:6])])
    return e, jac_e


def _tangent_angle(t_end: np.ndarray, goal_tangent: np.ndarray) -> float:
    t = t_end / max(np.linalg.norm(t_end), 1e-300)
    return float(np.arctan2(np.linalg.norm(np.cross(t, goal_tangent)), float(t @ goal_tangent)))


def bend_to_clearance(
    lin_inv: np.ndarray,
    p0: np.ndarray,
    initial_frame: np.ndarray,
    esdf: Optional[ESDF] = None,
    goal_position: Optional[np.ndarray] = None,
    goal_tangent: Optional[np.ndarray] = None,
    *,
    basis: BendBasis = BendBasis(),
    safety_margin_m: float = 0.02,
    max_iters: int = 10,
    corrections: int = 3,
    trust_radius: float = 0.3,
    regularization: float = 1e-5,
    damping: float = 1e-4,
    tangent_weight: float = 0.3,
    endpoint_tol_m: float = 1e-6,
    tangent_tol_rad: float = 1e-4,
    clearance_tol_m: float = 1e-3,
    merit_endpoint_weight: float = 1e4,
    max_backtracks: int = 6,
    theta0: Optional[np.ndarray] = None,
    backend: str = "auto",
    fd_step: float = 1e-6,
) -> BendResult:
    """Bend a demonstrated path away from obstacles with exact endpoints.

    Each iteration solves the trust-region KKT step::

        min_d  1/2 ||r + J_r d||^2 + 1/2 lambda ||theta + d||^2 + 1/2 mu ||d||^2
        s.t.   J_e d = -e,  ||d|| <= trust_radius

    where ``r_k = max(0, safety_margin_m - phi(p_k))`` is the clearance
    residual and ``e = [p_N - goal_position; w_t (goal_tangent x t_N)]`` the
    endpoint residual. ``lambda`` (``regularization``) keeps the bend close
    to the demo and ``mu`` (``damping``) is Levenberg-Marquardt step damping.
    The step is the minimum-norm endpoint fix plus a step
    in the SVD nullspace of ``J_e`` (cutoff ``1e-6 * sigma_max``). After each
    step, ``corrections`` Gauss-Newton projections ``theta -= pinv(J_e) e``
    remove the second-order endpoint drift, and the step is halved while the
    merit ``||r||^2 + lambda ||theta||^2 + rho ||e||^2`` gets worse.

    Args:
        lin_inv: ``(L, 4)`` demo linear invariants (``L + 1`` positions).
        p0: ``(3,)`` start position.
        initial_frame: ``(3, 3)`` initial linear frame.
        esdf: ``esdf(points (M,3)) -> (phi (M,), grad (M,3))``. ``None`` only
            projects the endpoint (no clearance term).
        goal_position: ``(3,)``; defaults to the demo's decoded endpoint.
        goal_tangent: ``(3,)`` final travel direction; defaults to the demo's.
        basis: Bend basis (``p = K * channels``).
        theta0: Optional warm start ``(p,)``.
        backend: ``"auto"`` (CasADi if importable), ``"casadi"``, or ``"numpy"``.

    Returns:
        :class:`BendResult`. The start position and the first segment
        direction are preserved exactly by construction.
    """
    t_start = time.perf_counter()
    lin = np.asarray(lin_inv, dtype=np.float64)
    if lin.ndim != 2 or lin.shape[1] != 4 or lin.shape[0] < 2:
        raise ValueError("lin_inv must have shape (L, 4) with L >= 2")
    if not np.all(np.isfinite(lin)):
        raise ValueError("lin_inv must be finite")
    if max_iters < 0 or corrections < 0:
        raise ValueError("max_iters and corrections must be non-negative")
    if trust_radius <= 0 or regularization < 0 or damping < 0 or safety_margin_m < 0:
        raise ValueError(
            "trust_radius must be > 0; regularization, damping and safety_margin_m >= 0"
        )
    frame0 = _check_frame(initial_frame)
    p0v = np.asarray(p0, dtype=np.float64).reshape(3)
    resolved = _resolve_backend(backend)
    ev = _Evaluator(lin, p0v, frame0, basis, resolved, fd_step)
    pos_demo, frames_demo = decode_linear_positions(lin, p0v, frame0)
    if goal_position is None:
        goal_p = pos_demo[-1].copy()
    else:
        goal_p = np.asarray(goal_position, dtype=np.float64).reshape(3)
    goal_t = _unit(frames_demo[:, 0] if goal_tangent is None else goal_tangent, "goal_tangent")

    if theta0 is None:
        theta = np.zeros(ev.p)
    else:
        theta = np.asarray(theta0, dtype=np.float64).reshape(ev.p).copy()
    lam = float(regularization)

    def clearance_terms(pos, dpos):
        if esdf is None:
            return np.zeros(0), np.zeros((0, ev.p)), np.inf
        phi, grad = esdf(pos)
        phi = np.asarray(phi, dtype=np.float64).reshape(-1)
        grad = np.asarray(grad, dtype=np.float64).reshape(-1, 3)
        r = np.maximum(0.0, safety_margin_m - phi)
        active = r > 0.0
        jac_r = -np.einsum("kj,kjp->kp", grad[active], dpos[active])
        return r[active], jac_r, float(phi.min())

    def merit(theta_c):
        pos, end, jac_end, dpos = ev.full(theta_c)
        r, _, _ = clearance_terms(pos, dpos)
        e, _ = _endpoint_terms(end, jac_end, goal_p, goal_t, tangent_weight)
        return float(r @ r + lam * theta_c @ theta_c + merit_endpoint_weight * e @ e)

    def correct(theta_c):
        rank = 0
        for _ in range(corrections):
            _, end, jac_end, _ = ev.full(theta_c)
            e, jac_e = _endpoint_terms(end, jac_end, goal_p, goal_t, tangent_weight)
            pinv, _, rank = _pinv_svd(jac_e)
            theta_c = theta_c - pinv @ e
        return theta_c, rank

    history: list = []
    rank = 0
    if esdf is None or max_iters == 0:
        theta, rank = correct(theta)
    iterations = 0
    for it in range(max_iters if esdf is not None else 0):
        pos, end, jac_end, dpos = ev.full(theta)
        r, jac_r, min_phi = clearance_terms(pos, dpos)
        e, jac_e = _endpoint_terms(end, jac_end, goal_p, goal_t, tangent_weight)
        ep_err = float(np.linalg.norm(end[0:3] - goal_p))
        tg_err = _tangent_angle(end[3:6], goal_t)
        history.append(
            {
                "iteration": it,
                "min_clearance_m": min_phi,
                "endpoint_error_m": ep_err,
                "tangent_error_rad": tg_err,
            }
        )
        if (
            min_phi >= safety_margin_m - clearance_tol_m
            and ep_err <= endpoint_tol_m
            and tg_err <= tangent_tol_rad
        ):
            break
        pinv, null_basis, rank = _pinv_svd(jac_e)
        d_p = -pinv @ e
        if null_basis.shape[1] > 0:
            hess = null_basis.T @ (jac_r.T @ jac_r + (lam + damping) * np.eye(ev.p)) @ null_basis
            g = null_basis.T @ (jac_r.T @ (r + jac_r @ d_p) + lam * (theta + d_p))
            hess += 1e-12 * np.eye(hess.shape[0])
            z = -np.linalg.solve(hess, g)
            d_n = null_basis @ z
        else:
            d_n = np.zeros(ev.p)
        n_p = np.linalg.norm(d_p)
        if n_p > trust_radius:
            d_p *= trust_radius / n_p
            d_n[:] = 0.0
        elif np.linalg.norm(d_p + d_n) > trust_radius:
            # shrink the nullspace part until the full step fits the trust radius
            lo, hi = 0.0, 1.0
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                if np.linalg.norm(d_p + mid * d_n) <= trust_radius:
                    lo = mid
                else:
                    hi = mid
            d_n *= lo
        m0 = merit(theta)
        alpha = 1.0
        accepted = False
        for _ in range(max_backtracks + 1):
            cand, rank = correct(theta + alpha * (d_p + d_n))
            if merit(cand) <= m0 * (1.0 + 1e-12) + 1e-18:
                theta = cand
                accepted = True
                break
            alpha *= 0.5
        iterations = it + 1
        if not accepted:
            break
    bent = apply_bend(lin, theta, basis)
    pos, frames_end = decode_linear_positions(bent, p0v, frame0)
    min_phi = float(np.asarray(esdf(pos)[0]).min()) if esdf is not None else float("inf")
    ep_err = float(np.linalg.norm(pos[-1] - goal_p))
    tg_err = _tangent_angle(frames_end[:, 0], goal_t)
    if rank == 0:
        _, end, jac_end, _ = ev.full(theta)
        _, jac_e = _endpoint_terms(end, jac_end, goal_p, goal_t, tangent_weight)
        rank = _pinv_svd(jac_e)[2]
    converged = (
        (esdf is None or min_phi >= safety_margin_m - clearance_tol_m)
        and ep_err <= endpoint_tol_m
        and tg_err <= tangent_tol_rad
    )
    max_ry = float(np.abs(bent[:, 2]).max())
    if max_ry > _GIMBAL_WARN_RAD:
        warnings.warn(
            f"bent |ry| reaches {max_ry:.2f} rad; the xyz Euler step is near gimbal lock",
            RuntimeWarning,
            stacklevel=2,
        )
    return BendResult(
        theta=theta,
        linear_invariants=bent,
        positions=pos,
        min_clearance_m=min_phi,
        endpoint_error_m=ep_err,
        tangent_error_rad=tg_err,
        iterations=iterations,
        converged=bool(converged),
        backend=resolved,
        endpoint_rank=int(rank),
        max_abs_ry_rad=max_ry,
        solve_time_s=time.perf_counter() - t_start,
        history=history,
    )


# ---------------------------------------------------------------------------
# single-homotopy invariant shooting


@dataclass
class ShootResult:
    """Outcome of :func:`shoot_single_homotopy`.

    ``mean_theta`` is the final sampling mean of the class; ``polished`` is the
    :class:`BendResult` started from the best sample (``None`` when
    ``polish=False``). Top-level path fields describe the returned candidate.
    """

    theta: np.ndarray
    mean_theta: np.ndarray
    linear_invariants: np.ndarray
    positions: np.ndarray
    min_clearance_m: float
    endpoint_error_m: float
    tangent_error_rad: float
    rounds: int
    converged: bool
    homotopy_class: str
    best_score: float
    ess_history: list = field(default_factory=list)
    score_history: list = field(default_factory=list)
    polished: Optional[BendResult] = None
    solve_time_s: float = 0.0


def _softplus(x: np.ndarray, sharpness: float) -> np.ndarray:
    z = sharpness * x
    return np.where(z > 30.0, x, np.log1p(np.exp(np.minimum(z, 30.0))) / sharpness)


def _temperature_for_ess(scores: np.ndarray, target_ess: float) -> tuple[float, np.ndarray, float]:
    """Bisection on log-temperature so the effective sample size hits ``target_ess``."""
    s = scores - scores.min()
    if not np.any(s > 0):
        w = np.full(len(s), 1.0 / len(s))
        return 1.0, w, float(len(s))
    lo, hi = np.log(1e-12), np.log(max(float(s.max()), 1e-12) * 1e3)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        w = np.exp(-s / np.exp(mid))
        w /= w.sum()
        ess = 1.0 / float(np.sum(w * w))
        if ess < target_ess:
            lo = mid
        else:
            hi = mid
    lam = float(np.exp(hi))
    w = np.exp(-s / lam)
    w /= w.sum()
    return lam, w, 1.0 / float(np.sum(w * w))


def shoot_single_homotopy(
    lin_inv: np.ndarray,
    p0: np.ndarray,
    initial_frame: np.ndarray,
    esdf: ESDF,
    goal_position: Optional[np.ndarray] = None,
    goal_tangent: Optional[np.ndarray] = None,
    *,
    basis: BendBasis = BendBasis(),
    theta_mean: Optional[np.ndarray] = None,
    homotopy_class: str = "seed",
    num_samples: int = 256,
    rounds: int = 3,
    sigma_log_m: float = 0.1,
    sigma_bend: float = 0.15,
    safety_margin_m: float = 0.02,
    softplus_sharpness: float = 200.0,
    w_clearance: float = 100.0,
    w_endpoint: float = 100.0,
    w_deviation: float = 1e-4,
    ess_fraction: float = 0.1,
    nullspace_sampling: bool = True,
    endpoint_projections: int = 3,
    polish: bool = True,
    polish_iters: int = 10,
    tangent_weight: float = 0.3,
    seed: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
    backend: str = "auto",
    **polish_kwargs,
) -> ShootResult:
    """Sample bends around one homotopy-class mean, then polish the best one.

    Each round first projects the mean onto the endpoint manifold
    (``endpoint_projections`` Gauss-Newton steps), then draws
    ``theta_k = theta_mean + eps_k`` with ``eps ~ N(0, diag(sigma))``
    (``sigma_log_m`` on the step-length channel, ``sigma_bend`` on angle
    channels). With ``nullspace_sampling=True`` each ``eps`` is projected onto
    the nullspace of the endpoint Jacobian at the mean, so samples keep the
    endpoint to first order. One sample keeps ``eps = 0``. The batch is decoded
    at once and scored::

        S_k = w_c sum_i softplus(d_safe - phi(p_ik))^2 + w_e ||e_k||^2
              + w_d ||theta_k||^2_{Sigma^-1}

    Weights are ``exp(-(S_k - min S) / lambda)`` with ``lambda`` set so the
    effective sample size is ``ess_fraction * num_samples``. The mean moves to
    the weighted average of this class's samples only. Seed different classes
    (for example an ``ry`` bump of either sign, see :func:`homotopy_seed`)
    with separate calls: averaging a left and a right detour runs through the
    obstacle.

    With ``polish=True`` the best sample seeds :func:`bend_to_clearance`
    (``max_iters=polish_iters``), which makes the endpoint and final tangent
    exact.
    """
    t_start = time.perf_counter()
    lin = np.asarray(lin_inv, dtype=np.float64)
    if lin.ndim != 2 or lin.shape[1] != 4 or lin.shape[0] < 2:
        raise ValueError("lin_inv must have shape (L, 4) with L >= 2")
    if num_samples < 2 or rounds < 1:
        raise ValueError("num_samples must be >= 2 and rounds >= 1")
    if not 0.0 < ess_fraction <= 1.0:
        raise ValueError("ess_fraction must be in (0, 1]")
    frame0 = _check_frame(initial_frame)
    p0v = np.asarray(p0, dtype=np.float64).reshape(3)
    if rng is None:
        rng = np.random.default_rng(seed)
    pos_demo, frames_demo = decode_linear_positions(lin, p0v, frame0)
    if goal_position is None:
        goal_p = pos_demo[-1].copy()
    else:
        goal_p = np.asarray(goal_position, dtype=np.float64).reshape(3)
    goal_t = _unit(frames_demo[:, 0] if goal_tangent is None else goal_tangent, "goal_tangent")
    n_knots = basis.knots_per_channel
    sig = np.concatenate(
        [np.full(n_knots, sigma_log_m if c == "log_m" else sigma_bend) for c in basis.channels]
    )
    if theta_mean is None:
        mean = np.zeros(basis.num_params)
    else:
        mean = np.asarray(theta_mean, dtype=np.float64).reshape(-1).copy()
    if mean.shape[0] != basis.num_params:
        raise ValueError(f"theta_mean must have {basis.num_params} entries")

    resolved = _resolve_backend(backend)
    ev = _Evaluator(lin, p0v, frame0, basis, resolved, 1e-6)

    def project(theta_c):
        # Gauss-Newton endpoint projection; returns the projected theta and
        # the endpoint-Jacobian nullspace basis at that point.
        null_basis = np.eye(basis.num_params)
        for _ in range(endpoint_projections + 1):
            _, end, jac_end, _ = ev.full(theta_c)
            e, jac_e = _endpoint_terms(end, jac_end, goal_p, goal_t, tangent_weight)
            pinv, null_basis, _ = _pinv_svd(jac_e)
            if _ < endpoint_projections:
                step = pinv @ e
                n = np.linalg.norm(step)
                if n > 0.3:
                    step *= 0.3 / n
                theta_c = theta_c - step
        return theta_c, null_basis

    best_theta = mean.copy()
    best_score = np.inf
    ess_hist: list = []
    score_hist: list = []
    for _ in range(rounds):
        mean, null_basis = project(mean)
        eps = rng.standard_normal((num_samples, basis.num_params)) * sig
        if nullspace_sampling and null_basis.shape[1] > 0:
            # keep samples on the endpoint manifold to first order
            eps = (eps @ null_basis) @ null_basis.T
        eps[0] = 0.0
        thetas = mean + eps
        bent = apply_bend(lin, thetas, basis)
        pos_batch, frames_end = decode_linear_positions(bent, p0v, frame0)
        phi = np.asarray(esdf(pos_batch.reshape(-1, 3))[0], dtype=np.float64).reshape(
            num_samples, -1
        )
        clear = np.sum(_softplus(safety_margin_m - phi, softplus_sharpness) ** 2, axis=1)
        e_pos = pos_batch[:, -1] - goal_p
        e_tan = tangent_weight * np.cross(goal_t[None], frames_end[:, :, 0])
        e2 = np.sum(e_pos**2, axis=1) + np.sum(e_tan**2, axis=1)
        dev = np.sum((thetas / sig) ** 2, axis=1)
        scores = w_clearance * clear + w_endpoint * e2 + w_deviation * dev
        k = int(np.argmin(scores))
        if scores[k] < best_score:
            best_score = float(scores[k])
            best_theta = thetas[k].copy()
        _, w, ess = _temperature_for_ess(scores, ess_fraction * num_samples)
        mean = w @ thetas
        ess_hist.append(ess)
        score_hist.append(float(scores.min()))

    polished = None
    if polish:
        polished = bend_to_clearance(
            lin,
            p0v,
            frame0,
            esdf,
            goal_p,
            goal_t,
            basis=basis,
            safety_margin_m=safety_margin_m,
            max_iters=polish_iters,
            tangent_weight=tangent_weight,
            theta0=best_theta,
            backend=backend,
            **polish_kwargs,
        )
        theta_out = polished.theta
        bent = polished.linear_invariants
        pos = polished.positions
        converged = polished.converged
        min_phi = polished.min_clearance_m
        ep_err = polished.endpoint_error_m
        tg_err = polished.tangent_error_rad
    else:
        theta_out = best_theta
        bent = apply_bend(lin, theta_out, basis)
        pos, frame_end = decode_linear_positions(bent, p0v, frame0)
        min_phi = float(np.asarray(esdf(pos)[0]).min())
        ep_err = float(np.linalg.norm(pos[-1] - goal_p))
        tg_err = _tangent_angle(frame_end[:, 0], goal_t)
        converged = False
    return ShootResult(
        theta=theta_out,
        mean_theta=mean,
        linear_invariants=bent,
        positions=pos,
        min_clearance_m=min_phi,
        endpoint_error_m=ep_err,
        tangent_error_rad=tg_err,
        rounds=rounds,
        converged=bool(converged),
        homotopy_class=str(homotopy_class),
        best_score=best_score,
        ess_history=ess_hist,
        score_history=score_hist,
        polished=polished,
        solve_time_s=time.perf_counter() - t_start,
    )


def homotopy_seed(
    basis: BendBasis,
    channel: str = "ry",
    amplitude: float = 0.1,
    center: float = 0.5,
    width: float = 0.25,
) -> np.ndarray:
    """Return a ``theta`` that bumps one angle channel near ``center`` (0..1 along the path).

    The bump is zero-mean, so the path turns one way and then back. The sign of
    ``amplitude`` picks the side in the demo's local moving frame (not a
    world direction). Use one seed per homotopy class with
    :func:`shoot_single_homotopy`.
    """
    if channel not in basis.channels or channel == "log_m":
        raise ValueError(f"channel must be an angle channel in basis.channels {basis.channels}")
    n_knots = basis.knots_per_channel
    centers = np.linspace(0.0, 1.0, n_knots)
    bump = np.exp(-0.5 * ((centers - center) / max(width, 1e-6)) ** 2)
    bump = bump - bump.mean()
    theta = np.zeros(basis.num_params)
    c = basis.channels.index(channel)
    theta[c * n_knots : (c + 1) * n_knots] = amplitude * bump / max(np.abs(bump).max(), 1e-12)
    return theta


__all__: Sequence[str] = [
    "BendBasis",
    "BendResult",
    "ShootResult",
    "SphereESDF",
    "apply_bend",
    "bend_to_clearance",
    "bspline_basis",
    "decode_linear_positions",
    "homotopy_seed",
    "shoot_single_homotopy",
]
