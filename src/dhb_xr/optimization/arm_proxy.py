"""Analytical elbow-capsule arm proxy with a swivel-angle sweep.

For a shoulder centre ``S``, link lengths ``L1`` (upper arm) and ``L2``
(forearm) and a wrist sample ``p``, the elbow of a 2-link arm lies on a circle::

    d = ||p - S||,  u = (p - S) / d
    a = (L1^2 - L2^2 + d^2) / (2 d),  rho = sqrt(L1^2 - a^2)
    E(psi) = S + a u + rho (cos(psi) v + sin(psi) w)
    v = normalize(g - (g . u) u),  w = u x v

``g`` is the gravity direction, so ``psi = 0`` is "elbow down". A sample is out
of reach when ``d > L1 + L2`` or ``d < |L1 - L2|``.

The upper arm ``S -> E`` and forearm ``E -> p`` are capsules with radii ``r1``
and ``r2``. Their clearance is the minimum signed distance at a few points per
segment minus the capsule radius. With ``conservative=True`` (the default in
:func:`evaluate_arm_proxy`) half the sample spacing is also subtracted; for
any 1-Lipschitz signed distance (an exact ESDF) that makes the reported
clearance a lower bound of the true capsule clearance.

:func:`evaluate_arm_proxy` sweeps a fixed set of swivel angles at every wrist
sample with one batched ESDF call, then picks one swivel per sample with a
Viterbi pass that first minimizes the number of samples below the margin, then
penalizes the clearance deficit, distance from the
nominal swivel, and swivel jumps (jumps above ``max_swivel_step_rad`` are not
allowed). No inverse kinematics, joint limits, self-collision or balance are
modelled: this is a fast filter in front of a whole-body certifier.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np

ESDF = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]


def _unit(v: np.ndarray, name: str) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).reshape(3)
    n = float(np.linalg.norm(v))
    if not np.isfinite(n) or n < 1e-12:
        raise ValueError(f"{name} must be a finite non-zero 3-vector")
    return v / n


@dataclass(frozen=True, eq=False)
class ArmProxyModel:
    """Two-link arm geometry used by :func:`evaluate_arm_proxy`.

    Args:
        shoulder: ``(3,)`` shoulder centre in the same frame as the hand path.
        upper_arm_length_m: ``L1``, shoulder to elbow.
        forearm_length_m: ``L2``, elbow to wrist (the hand path point).
        upper_arm_radius_m: Capsule radius of the upper arm.
        forearm_radius_m: Capsule radius of the forearm.
        gravity: ``(3,)`` "elbow down" direction; ``psi = 0`` points the elbow
            along its component orthogonal to the shoulder-wrist line.
        samples_per_link: ESDF query points per capsule axis (endpoints included).
    """

    shoulder: np.ndarray
    upper_arm_length_m: float = 0.30
    forearm_length_m: float = 0.28
    upper_arm_radius_m: float = 0.05
    forearm_radius_m: float = 0.04
    gravity: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, -1.0]))
    samples_per_link: int = 6

    def __post_init__(self) -> None:
        s = np.asarray(self.shoulder, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(s)):
            raise ValueError("shoulder must be finite")
        object.__setattr__(self, "shoulder", s)
        object.__setattr__(self, "gravity", _unit(self.gravity, "gravity"))
        for name in ("upper_arm_length_m", "forearm_length_m"):
            val = float(getattr(self, name))
            if not np.isfinite(val) or val <= 0.0:
                raise ValueError(f"{name} must be positive")
            object.__setattr__(self, name, val)
        for name in ("upper_arm_radius_m", "forearm_radius_m"):
            val = float(getattr(self, name))
            if not np.isfinite(val) or val < 0.0:
                raise ValueError(f"{name} must be non-negative")
            object.__setattr__(self, name, val)
        if int(self.samples_per_link) < 2:
            raise ValueError("samples_per_link must be >= 2")
        object.__setattr__(self, "samples_per_link", int(self.samples_per_link))

    def transformed(self, rotation: np.ndarray, translation: np.ndarray) -> "ArmProxyModel":
        """Return the model after the rigid transform ``x -> R x + t``."""
        rot = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
        t = np.asarray(translation, dtype=np.float64).reshape(3)
        return ArmProxyModel(
            shoulder=rot @ self.shoulder + t,
            upper_arm_length_m=self.upper_arm_length_m,
            forearm_length_m=self.forearm_length_m,
            upper_arm_radius_m=self.upper_arm_radius_m,
            forearm_radius_m=self.forearm_radius_m,
            gravity=rot @ self.gravity,
            samples_per_link=self.samples_per_link,
        )

    def to_dict(self) -> dict:
        """JSON-safe description of the model."""
        return {
            "shoulder": self.shoulder.tolist(),
            "upper_arm_length_m": self.upper_arm_length_m,
            "forearm_length_m": self.forearm_length_m,
            "upper_arm_radius_m": self.upper_arm_radius_m,
            "forearm_radius_m": self.forearm_radius_m,
            "gravity": self.gravity.tolist(),
            "samples_per_link": self.samples_per_link,
        }


def elbow_circle(
    wrist_positions: np.ndarray, model: ArmProxyModel
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the elbow circle for each wrist sample.

    Returns:
        ``center (N, 3)``, ``radius (N,)``, ``v (N, 3)``, ``w (N, 3)`` and
        ``reach_ok (N,)``. Out-of-reach samples are clamped to the nearest
        reachable distance along the same direction, so the geometry stays
        finite; callers must honour ``reach_ok``.
    """
    p = np.asarray(wrist_positions, dtype=np.float64).reshape(-1, 3)
    l1, l2 = model.upper_arm_length_m, model.forearm_length_m
    delta = p - model.shoulder
    d_raw = np.linalg.norm(delta, axis=1)
    d_min, d_max = abs(l1 - l2), l1 + l2
    reach_ok = (d_raw <= d_max + 1e-12) & (d_raw >= d_min - 1e-12) & (d_raw > 1e-9)
    u = delta / np.maximum(d_raw, 1e-12)[:, None]
    d = np.clip(d_raw, max(d_min, 1e-9), d_max)
    a = (l1 * l1 - l2 * l2 + d * d) / (2.0 * d)
    rho = np.sqrt(np.maximum(l1 * l1 - a * a, 0.0))
    g = model.gravity
    v = g[None, :] - (u @ g)[:, None] * u
    vn = np.linalg.norm(v, axis=1)
    # Shoulder-wrist line parallel to gravity: fall back to an axis orthogonal
    # to gravity (it still rotates with the model).
    degenerate = vn < 1e-9
    if np.any(degenerate):
        alt = np.cross(g, np.array([1.0, 0.0, 0.0]))
        if np.linalg.norm(alt) < 1e-6:
            alt = np.cross(g, np.array([0.0, 1.0, 0.0]))
        alt = alt / np.linalg.norm(alt)
        v[degenerate] = alt - (u[degenerate] @ alt)[:, None] * u[degenerate]
        vn = np.linalg.norm(v, axis=1)
    v = v / np.maximum(vn, 1e-12)[:, None]
    w = np.cross(u, v)
    center = model.shoulder[None, :] + a[:, None] * u
    return center, rho, v, w, reach_ok


def elbow_positions(
    wrist_positions: np.ndarray, model: ArmProxyModel, swivel_rad: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Elbow positions ``(N, S, 3)`` for swivel angles ``(S,)`` and ``reach_ok (N,)``."""
    center, rho, v, w, reach_ok = elbow_circle(wrist_positions, model)
    psi = np.atleast_1d(np.asarray(swivel_rad, dtype=np.float64))
    c, s = np.cos(psi), np.sin(psi)
    elbows = center[:, None, :] + rho[:, None, None] * (
        c[None, :, None] * v[:, None, :] + s[None, :, None] * w[:, None, :]
    )
    return elbows, reach_ok


def capsule_clearance(
    esdf: ESDF,
    start: np.ndarray,
    end: np.ndarray,
    radius: float,
    samples: int = 6,
    conservative: bool = False,
) -> np.ndarray:
    """Clearance ``min phi - radius`` of capsules ``start -> end`` (broadcast ``(..., 3)``)."""
    if int(samples) < 2:
        raise ValueError("samples must be >= 2")
    a = np.asarray(start, dtype=np.float64)
    b = np.asarray(end, dtype=np.float64)
    a, b = np.broadcast_arrays(a, b)
    s = np.linspace(0.0, 1.0, int(samples))
    pts = a[..., None, :] + s[:, None] * (b - a)[..., None, :]
    phi, _ = esdf(pts.reshape(-1, 3))
    clear = np.asarray(phi).reshape(pts.shape[:-1]).min(axis=-1) - float(radius)
    if conservative:
        clear = clear - 0.5 * np.linalg.norm(b - a, axis=-1) / (int(samples) - 1)
    return clear


@dataclass
class ArmProxyResult:
    """Output of :func:`evaluate_arm_proxy`.

    ``clearance_m`` is per wrist sample at the selected swivel: the minimum of
    the upper-arm and forearm capsule clearances (``-inf`` where out of
    reach). ``nominal_*`` fields use the fixed ``nominal_swivel_rad``.
    """

    swivel_rad: np.ndarray
    elbow_positions: np.ndarray
    clearance_m: np.ndarray
    min_clearance_m: float
    reach_ok: bool
    reach_mask: np.ndarray
    collision_free: bool
    nominal_clearance_m: np.ndarray
    nominal_min_clearance_m: float
    max_swivel_step_rad: float
    clearance_table_m: np.ndarray
    swivel_candidates_rad: np.ndarray
    runtime_s: float = 0.0

    def summary(self) -> dict:
        """JSON-safe metadata for ``HandPathCandidate.arm_proxy``."""
        return {
            "swivel_rad": [float(x) for x in self.swivel_rad],
            "min_clearance_m": float(self.min_clearance_m),
            "nominal_min_clearance_m": float(self.nominal_min_clearance_m),
            "reach_ok": bool(self.reach_ok),
            "collision_free": bool(self.collision_free),
            "max_swivel_step_rad": float(self.max_swivel_step_rad),
        }


DEFAULT_SWIVEL_CANDIDATES_RAD = np.deg2rad(np.arange(-90.0, 90.0 + 1e-9, 15.0))


def evaluate_arm_proxy(
    wrist_positions: np.ndarray,
    esdf: ESDF,
    model: ArmProxyModel,
    *,
    swivel_candidates_rad: Optional[Sequence[float]] = None,
    nominal_swivel_rad: float = 0.0,
    safety_margin_m: float = 0.0,
    max_swivel_step_rad: float = float(np.deg2rad(30.0)),
    collision_penalty: float = 1e6,
    clearance_weight: float = 1e4,
    swivel_weight: float = 1e-2,
    jump_weight: float = 1e-1,
    conservative: bool = True,
) -> ArmProxyResult:
    """Sweep swivel angles and pick a collision-avoiding elbow sequence.

    Args:
        wrist_positions: ``(N, 3)`` hand-path points treated as wrist centres.
        esdf: ``esdf(points (M, 3)) -> (phi (M,), grad (M, 3))``.
        model: :class:`ArmProxyModel`.
        swivel_candidates_rad: Swivel angles to try; default -90..90 deg in
            15 deg steps. ``nominal_swivel_rad`` is always added.
        safety_margin_m: Capsule clearance below this is penalized.
        max_swivel_step_rad: Largest swivel change allowed between neighbours.
        collision_penalty: Viterbi cost per sample below the margin, so the
            number of blocked samples is minimized first.
        clearance_weight, swivel_weight, jump_weight: Viterbi cost weights on
            ``max(0, margin - clearance)^2``, ``(psi - nominal)^2`` and
            ``(psi_k - psi_{k-1})^2``.
        conservative: Subtract half the query spacing from each capsule
            clearance (default). For an exact, 1-Lipschitz ESDF the reported
            clearance is then a lower bound, so the proxy never reports a
            colliding arm as clear. ``False`` reports the raw sampled minimum.

    Returns:
        :class:`ArmProxyResult`.
    """
    t0 = time.perf_counter()
    p = np.asarray(wrist_positions, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3 or p.shape[0] < 1 or not np.all(np.isfinite(p)):
        raise ValueError("wrist_positions must be a finite (N, 3) array")
    if not max_swivel_step_rad > 0.0:
        raise ValueError("max_swivel_step_rad must be positive")
    cand = DEFAULT_SWIVEL_CANDIDATES_RAD if swivel_candidates_rad is None else swivel_candidates_rad
    psi = np.unique(np.r_[np.asarray(cand, dtype=np.float64).ravel(), float(nominal_swivel_rad)])
    if not np.all(np.isfinite(psi)):
        raise ValueError("swivel candidates must be finite")
    nominal_idx = int(np.argmin(np.abs(psi - nominal_swivel_rad)))

    elbows, reach = elbow_positions(p, model, psi)  # (N, S, 3)
    m = model.samples_per_link
    upper = capsule_clearance(
        esdf, model.shoulder, elbows, model.upper_arm_radius_m, m, conservative
    )
    fore = capsule_clearance(esdf, elbows, p[:, None, :], model.forearm_radius_m, m, conservative)
    table = np.minimum(upper, fore)
    table[~reach] = -np.inf

    # Viterbi over swivel states.
    finite_table = np.where(np.isfinite(table), table, -1e3)
    deficit = np.maximum(0.0, safety_margin_m - finite_table)
    unary = (
        collision_penalty * (deficit > 0.0)
        + clearance_weight * deficit**2
        + swivel_weight * (psi - nominal_swivel_rad)[None, :] ** 2
    )
    diff = psi[None, :] - psi[:, None]  # [prev, cur]
    trans = jump_weight * diff**2
    trans[np.abs(diff) > max_swivel_step_rad + 1e-12] = np.inf
    n, s = table.shape
    cost = unary[0].copy()
    back = np.zeros((n, s), dtype=np.int64)
    cols = np.arange(s)
    for k in range(1, n):
        total = cost[:, None] + trans
        back[k] = np.argmin(total, axis=0)
        cost = total[back[k], cols] + unary[k]
    idx = np.empty(n, dtype=np.int64)
    ties = np.flatnonzero(cost <= cost.min() + 1e-12)
    idx[-1] = ties[np.argmin(np.abs(psi[ties] - nominal_swivel_rad))]
    for k in range(n - 1, 0, -1):
        idx[k - 1] = back[k, idx[k]]

    rows = np.arange(n)
    clear = table[rows, idx]
    min_clear = float(clear.min())
    nominal_clear = table[:, nominal_idx]
    reach_all = bool(reach.all())
    return ArmProxyResult(
        swivel_rad=psi[idx],
        elbow_positions=elbows[rows, idx],
        clearance_m=clear,
        min_clearance_m=min_clear,
        reach_ok=reach_all,
        reach_mask=reach,
        collision_free=bool(reach_all and min_clear >= safety_margin_m),
        nominal_clearance_m=nominal_clear,
        nominal_min_clearance_m=float(nominal_clear.min()),
        max_swivel_step_rad=float(np.abs(np.diff(psi[idx])).max()) if n > 1 else 0.0,
        clearance_table_m=table,
        swivel_candidates_rad=psi,
        runtime_s=time.perf_counter() - t0,
    )


__all__: Sequence[str] = [
    "ArmProxyModel",
    "ArmProxyResult",
    "DEFAULT_SWIVEL_CANDIDATES_RAD",
    "capsule_clearance",
    "elbow_circle",
    "elbow_positions",
    "evaluate_arm_proxy",
]
