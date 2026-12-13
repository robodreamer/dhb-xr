"""Obstacle-relative, SE(3)-invariant detour templates for hand paths.

A seed hand path (for example a decoded DHB path) that enters an obstacle's
safety margin gets a local *collision-edge frame* for each blocked run:

* the run is the set of consecutive samples (and segment midpoints) with
  ``phi < safety_margin_m``; it is padded on both sides into a splice window
  ``[w0, w1]`` that never includes the first or last path segment;
* ``t`` is the entry-to-exit chord of the window, ``t = normalize(p[w1] - p[w0])``;
* ``n`` is the ESDF gradient at the deepest sample, made orthogonal to ``t``
  (it points away from the obstacle);
* ``b = n x t``, and the frame is ``E = [t b n]`` with origin ``p[w0]``.

Every quantity is built from the path and the field, so the frame moves with
any rigid transform of ``(path, obstacle)``. A head-on approach through the
obstacle centre has no usable gradient direction; then ``n`` comes from
``gauge_up`` (when given, transform it with the scene) or from the window's
own principal bending direction.

A :class:`DetourTemplate` is a direction in that frame. Splicing adds::

    p'[k] = p[k] + h * w_k * E @ d

for window samples. The weight ``w`` is a plateau: it rises from 0 to 1 over
the entry pad with the C2 smootherstep ``6x^5 - 15x^4 + 10x^3`` (``x`` is the
seed's arc length across the pad), stays at 1 over the blocked run, and falls
back to 0 over the exit pad. Its first two derivatives vanish at both window
ends, so the spliced path is C2 at the window edges, every sample outside the
window is untouched, and the start and goal positions and tangents are
preserved exactly. The plateau keeps the full offset over the whole blocked
run, so one detour can pass several obstacles that share a window. Because
``w_k``, ``h`` and ``d`` are invariant and ``E`` is equivariant, the relative
detour is identical (to floating point) for any rigid transform of the scene.
:func:`size_detour` finds the smallest amplitude ``h`` whose window clears the
margin.

:func:`propose_detour_candidates` tries every combination of templates across
the blocked runs, labels each result with a measured
:func:`homotopy_signature` (the side it passes each obstacle on, one of eight
sectors in the run's ``(b, n)`` plane), scores it with
:func:`dhb_xr.optimization.certifier_handoff.score_hand_path` (optionally with
the analytical arm proxy) and returns
:class:`~dhb_xr.optimization.certifier_handoff.HandPathCandidate` objects ready
for :func:`select_homotopy_diverse_top_k`.

The sector label is a geometric proxy for the homotopy class relative to each
blocked obstacle, not a topological invariant of the full scene.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Union

import numpy as np

from dhb_xr.optimization.arm_proxy import ArmProxyModel
from dhb_xr.optimization.certifier_handoff import (
    HandPathCandidate,
    path_clearance,
    score_hand_path,
)

ESDF = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]

SECTOR_LABELS = (
    "left",
    "over_left",
    "over",
    "over_right",
    "right",
    "under_right",
    "under",
    "under_left",
)
"""Sector labels by angle ``atan2(d . n, d . b)`` in 45 degree steps from ``+b``."""


class DetourError(ValueError):
    """Raised when a detour cannot be spliced (for example a blocked endpoint)."""


def smootherstep(x: np.ndarray) -> np.ndarray:
    """``6x^5 - 15x^4 + 10x^3`` clipped to ``[0, 1]`` (C2: zero slope and curvature at ends)."""
    x = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    return x**3 * (x * (6.0 * x - 15.0) + 10.0)


@dataclass(frozen=True)
class CollisionEdgeFrame:
    """Local frame of one blocked run (see module docstring).

    Attributes:
        origin: ``(3,)`` window entry point ``p[window_start]``.
        rotation: ``(3, 3)`` columns ``[t, b, n]``.
        window_start, window_end: Splice window sample indices (inclusive).
        blocked_start, blocked_end: Blocked sample indices (inclusive).
        deepest_index: Sample with the smallest ESDF value in the run.
        min_clearance_m: ESDF value at ``deepest_index``.
    """

    origin: np.ndarray
    rotation: np.ndarray
    window_start: int
    window_end: int
    blocked_start: int
    blocked_end: int
    deepest_index: int
    min_clearance_m: float

    @property
    def tangent(self) -> np.ndarray:
        return self.rotation[:, 0]

    @property
    def binormal(self) -> np.ndarray:
        return self.rotation[:, 1]

    @property
    def normal(self) -> np.ndarray:
        return self.rotation[:, 2]

    def to_local(self, points: np.ndarray) -> np.ndarray:
        """World points ``(..., 3)`` to frame coordinates."""
        return (np.asarray(points, dtype=np.float64) - self.origin) @ self.rotation

    def to_world(self, points: np.ndarray) -> np.ndarray:
        """Frame coordinates ``(..., 3)`` to world points."""
        return np.asarray(points, dtype=np.float64) @ self.rotation.T + self.origin


@dataclass(frozen=True)
class DetourTemplate:
    """A detour direction in the collision-edge frame ``[t, b, n]``.

    Attributes:
        name: Template name; the default bank uses :data:`SECTOR_LABELS` names.
        direction: ``(3,)`` local direction (normalized). A non-zero ``t``
            component shifts the path along the edge as well (retract-like).
    """

    name: str
    direction: np.ndarray

    def __post_init__(self) -> None:
        d = np.asarray(self.direction, dtype=np.float64).reshape(3)
        nrm = float(np.linalg.norm(d))
        if not self.name or not np.isfinite(nrm) or nrm < 1e-12:
            raise ValueError("a template needs a name and a finite non-zero direction")
        d = d / nrm
        d.setflags(write=False)
        object.__setattr__(self, "direction", d)


def _sector_template(name: str) -> DetourTemplate:
    ang = SECTOR_LABELS.index(name) * math.pi / 4.0
    return DetourTemplate(name, np.array([0.0, math.cos(ang), math.sin(ang)]))


DEFAULT_DETOUR_TEMPLATES: tuple[DetourTemplate, ...] = tuple(
    _sector_template(n) for n in ("over", "left", "right", "over_left", "over_right", "under")
)
"""Lift-over (``+n``), side-steps (``+-b``), diagonal lifts, and pass-under (``-n``)."""


def detour_template(name: str) -> DetourTemplate:
    """Return the template for a sector name in :data:`SECTOR_LABELS`."""
    if name not in SECTOR_LABELS:
        raise ValueError(f"unknown template {name!r}; use one of {SECTOR_LABELS}")
    return _sector_template(name)


def _check_path(positions: np.ndarray) -> np.ndarray:
    p = np.asarray(positions, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3 or p.shape[0] < 4 or not np.all(np.isfinite(p)):
        raise ValueError("positions must be a finite (N, 3) array with N >= 4")
    return p


def _blocked_mask(p: np.ndarray, esdf: ESDF, margin: float) -> tuple[np.ndarray, np.ndarray]:
    n = p.shape[0]
    pts = np.vstack([p, 0.5 * (p[1:] + p[:-1])])
    phi, grad = esdf(pts)
    phi = np.asarray(phi, dtype=np.float64)
    grad = np.asarray(grad, dtype=np.float64).reshape(-1, 3)
    blocked = phi[:n] < margin
    mid = phi[n:] < margin
    blocked[:-1] |= mid
    blocked[1:] |= mid
    return blocked, np.c_[phi[:n], grad[:n]]


def find_blocked_runs(
    positions: np.ndarray, esdf: ESDF, safety_margin_m: float = 0.02
) -> list[tuple[int, int]]:
    """Inclusive ``(start, end)`` sample ranges whose samples or midpoints are blocked."""
    p = _check_path(positions)
    blocked, _ = _blocked_mask(p, esdf, safety_margin_m)
    runs: list[tuple[int, int]] = []
    k = 0
    n = len(blocked)
    while k < n:
        if blocked[k]:
            j = k
            while j + 1 < n and blocked[j + 1]:
                j += 1
            runs.append((k, j))
            k = j + 1
        else:
            k += 1
    return runs


def _principal_offset(points: np.ndarray, t: np.ndarray) -> Optional[np.ndarray]:
    rel = points - points[0]
    rel = rel - np.outer(rel @ t, t)
    if np.abs(rel).max() < 1e-9:
        return None
    _, _, vt = np.linalg.svd(rel, full_matrices=False)
    d = vt[0] - (vt[0] @ t) * t
    if np.linalg.norm(d) < 1e-9:
        return None
    # Fix the SVD sign from the data so the choice is equivariant.
    k = int(np.argmax(np.abs(rel @ d)))
    if rel[k] @ d < 0.0:
        d = -d
    return d / np.linalg.norm(d)


def collision_edge_frames(
    positions: np.ndarray,
    esdf: ESDF,
    *,
    safety_margin_m: float = 0.02,
    pad_fraction: float = 1.0,
    min_pad: int = 3,
    gauge_up: Optional[np.ndarray] = None,
) -> list[CollisionEdgeFrame]:
    """Build one :class:`CollisionEdgeFrame` per blocked run.

    Runs are padded by ``max(min_pad, ceil(pad_fraction * run_length))``
    samples on each side and clipped to ``[1, N - 2]``. When two padded
    windows overlap but their blocked runs are at least ``2 * min_pad``
    samples apart, the windows meet at the sample midway between the runs;
    otherwise the runs are merged into one window (one detour passes both).

    Raises:
        DetourError: A blocked run touches the first or last path segment, so
            no detour can keep the start and goal tangents.
    """
    p = _check_path(positions)
    n = p.shape[0]
    runs = find_blocked_runs(p, esdf, safety_margin_m)
    if not runs:
        return []
    windows = []
    for a, b in runs:
        if a <= 1 or b >= n - 2:
            raise DetourError(
                "a blocked run touches the first or last path segment; start and goal "
                "must be outside the safety margin"
            )
        pad = max(int(min_pad), int(math.ceil(pad_fraction * (b - a + 1))))
        windows.append([max(1, a - pad), min(n - 2, b + pad), a, b])
    merged = [windows[0]]
    for w in windows[1:]:
        last = merged[-1]
        if w[0] >= last[1]:
            merged.append(w)
        elif w[2] - last[3] >= 2 * max(int(min_pad), 1):
            # Padded windows overlap but the blocked runs are far enough apart:
            # split at the sample midway between them (both offsets vanish there).
            mid = (last[3] + w[2]) // 2
            last[1] = mid
            w[0] = mid
            merged.append(w)
        else:
            last[1] = max(last[1], w[1])
            last[3] = max(last[3], w[3])
    _, phigrad = _blocked_mask(p, esdf, safety_margin_m)
    phi, grad = phigrad[:, 0], phigrad[:, 1:]
    up = None if gauge_up is None else np.asarray(gauge_up, dtype=np.float64).reshape(3)
    frames = []
    for w0, w1, a, b in merged:
        chord = p[w1] - p[w0]
        if np.linalg.norm(chord) < 1e-9:
            raise DetourError("splice window has a zero-length chord")
        t = chord / np.linalg.norm(chord)
        k = a + int(np.argmin(phi[a : b + 1]))
        g = grad[k]
        nvec = g - (g @ t) * t
        if np.linalg.norm(nvec) < 1e-6 * max(np.linalg.norm(g), 1e-12) or np.linalg.norm(g) < 1e-9:
            nvec = None
            if up is not None:
                cand = up - (up @ t) * t
                nvec = cand if np.linalg.norm(cand) > 1e-9 else None
            if nvec is None:
                nvec = _principal_offset(p[w0 : w1 + 1], t)
            if nvec is None:
                raise DetourError(
                    "head-on approach on a straight window: pass gauge_up to fix the frame"
                )
        nvec = nvec / np.linalg.norm(nvec)
        bvec = np.cross(nvec, t)
        rot = np.column_stack([t, bvec, nvec])
        rot.setflags(write=False)
        origin = p[w0].copy()
        origin.setflags(write=False)
        frames.append(
            CollisionEdgeFrame(
                origin=origin,
                rotation=rot,
                window_start=int(w0),
                window_end=int(w1),
                blocked_start=int(a),
                blocked_end=int(b),
                deepest_index=int(k),
                min_clearance_m=float(phi[k]),
            )
        )
    return frames


def splice_weights(positions: np.ndarray, frame: CollisionEdgeFrame) -> np.ndarray:
    """Plateau weights for the window samples of ``frame`` (see module docstring).

    Arc lengths are measured on ``positions`` (the seed), so the weights are
    invariant under rigid transforms.
    """
    p = np.asarray(positions, dtype=np.float64)
    seg = p[frame.window_start : frame.window_end + 1]
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(seg, axis=0), axis=1))]
    s_a = s[frame.blocked_start - frame.window_start]
    s_b = s[frame.blocked_end - frame.window_start]
    total = s[-1]
    w = np.ones_like(s)
    up = s < s_a
    down = s > s_b
    w[up] = smootherstep(s[up] / max(s_a, 1e-300))
    w[down] = smootherstep((total - s[down]) / max(total - s_b, 1e-300))
    w[0] = 0.0
    w[-1] = 0.0
    return w


def splice_detour(
    positions: np.ndarray,
    frame: CollisionEdgeFrame,
    template: DetourTemplate,
    amplitude_m: float,
) -> np.ndarray:
    """Return a copy of ``positions`` with one template spliced into ``frame``'s window."""
    p = _check_path(positions)
    out = p.copy()
    w0, w1 = frame.window_start, frame.window_end
    weights = splice_weights(p, frame)
    offset_dir = frame.rotation @ template.direction
    out[w0 : w1 + 1] += float(amplitude_m) * weights[:, None] * offset_dir[None, :]
    return out


def _window_clearance(p: np.ndarray, esdf: ESDF, frame: CollisionEdgeFrame) -> float:
    lo = max(0, frame.window_start - 1)
    hi = min(p.shape[0], frame.window_end + 2)
    return path_clearance(p[lo:hi], esdf)


def size_detour(
    positions: np.ndarray,
    esdf: ESDF,
    frame: CollisionEdgeFrame,
    template: DetourTemplate,
    *,
    safety_margin_m: float = 0.02,
    max_amplitude_m: float = 0.5,
    grid: int = 40,
    tol_m: float = 1e-6,
) -> Optional[float]:
    """Smallest amplitude whose window clears ``safety_margin_m``, or ``None``.

    A coarse grid finds the first feasible amplitude (clearance need not be
    monotonic, for example when passing under an obstacle), then bisection
    refines it to ``tol_m``. The returned amplitude is feasible.
    """
    p = _check_path(positions)
    if not max_amplitude_m > 0.0:
        raise ValueError("max_amplitude_m must be positive")

    def ok(h: float) -> bool:
        q = splice_detour(p, frame, template, h)
        return _window_clearance(q, esdf, frame) >= safety_margin_m

    levels = np.linspace(0.0, float(max_amplitude_m), int(grid) + 1)
    if ok(0.0):
        return 0.0
    lo = 0.0
    hi = None
    for h in levels[1:]:
        if ok(float(h)):
            hi = float(h)
            break
        lo = float(h)
    if hi is None:
        return None
    while hi - lo > tol_m:
        mid = 0.5 * (lo + hi)
        if ok(mid):
            hi = mid
        else:
            lo = mid
    return hi


def _tangent_error(a: np.ndarray, b: np.ndarray) -> float:
    a = a / max(np.linalg.norm(a), 1e-300)
    b = b / max(np.linalg.norm(b), 1e-300)
    return float(np.arctan2(np.linalg.norm(np.cross(a, b)), float(a @ b)))


@dataclass
class DetourResult:
    """Output of :func:`plan_detour`."""

    positions: np.ndarray
    template_names: tuple[str, ...]
    amplitudes_m: tuple[float, ...]
    frames: tuple[CollisionEdgeFrame, ...]
    min_clearance_m: float
    feasible: bool
    endpoint_error_m: float
    start_tangent_error_rad: float
    goal_tangent_error_rad: float


TemplateSpec = Union[str, DetourTemplate]


def _as_template(t: TemplateSpec) -> DetourTemplate:
    return t if isinstance(t, DetourTemplate) else detour_template(t)


def plan_detour(
    positions: np.ndarray,
    esdf: ESDF,
    templates: Union[TemplateSpec, Sequence[TemplateSpec]] = "over",
    *,
    frames: Optional[Sequence[CollisionEdgeFrame]] = None,
    safety_margin_m: float = 0.02,
    max_amplitude_m: float = 0.5,
    amplitudes_m: Optional[Sequence[float]] = None,
    **frame_kwargs,
) -> DetourResult:
    """Splice one template per blocked run and size each amplitude.

    Args:
        positions: ``(N, 3)`` seed path.
        esdf: Signed-distance callable.
        templates: One template for every run, or one per run.
        frames: Precomputed frames (from :func:`collision_edge_frames`).
        amplitudes_m: Fixed amplitudes (one per run) instead of sizing.
        **frame_kwargs: Passed to :func:`collision_edge_frames`.

    Returns:
        :class:`DetourResult`. ``feasible`` is false when some run could not be
        cleared within ``max_amplitude_m`` (that run is then left unspliced).
    """
    p = _check_path(positions)
    if frames is None:
        frames = collision_edge_frames(p, esdf, safety_margin_m=safety_margin_m, **frame_kwargs)
    frames = tuple(frames)
    if isinstance(templates, (str, DetourTemplate)):
        tlist = [_as_template(templates)] * len(frames)
    else:
        tlist = [_as_template(t) for t in templates]
        if len(tlist) != len(frames):
            raise ValueError(f"need {len(frames)} templates (one per blocked run)")
    if amplitudes_m is not None and len(amplitudes_m) != len(frames):
        raise ValueError("amplitudes_m needs one value per blocked run")
    out = p.copy()
    amps = []
    feasible = True
    for i, (frame, tmpl) in enumerate(zip(frames, tlist)):
        if amplitudes_m is not None:
            h: Optional[float] = float(amplitudes_m[i])
        else:
            h = size_detour(
                p,
                esdf,
                frame,
                tmpl,
                safety_margin_m=safety_margin_m,
                max_amplitude_m=max_amplitude_m,
            )
        if h is None:
            feasible = False
            amps.append(float("nan"))
            continue
        amps.append(h)
        out = splice_detour(out, frame, tmpl, h)
    clearance = path_clearance(out, esdf)
    feasible = bool(feasible and clearance >= safety_margin_m - 1e-12)
    return DetourResult(
        positions=out,
        template_names=tuple(t.name for t in tlist),
        amplitudes_m=tuple(amps),
        frames=frames,
        min_clearance_m=clearance,
        feasible=feasible,
        endpoint_error_m=float(np.linalg.norm(out[-1] - p[-1])),
        start_tangent_error_rad=_tangent_error(out[1] - out[0], p[1] - p[0]),
        goal_tangent_error_rad=_tangent_error(out[-1] - out[-2], p[-1] - p[-2]),
    )


def homotopy_signature(
    positions: np.ndarray,
    nominal_positions: np.ndarray,
    frames: Sequence[CollisionEdgeFrame],
    *,
    through_tol_m: float = 1e-6,
) -> tuple[str, ...]:
    """Side each blocked run is passed on, as a sector label per frame.

    For each frame the displacement ``d = p[k*] - p_nominal[k*]`` at the
    deepest nominal sample ``k*`` is binned by ``atan2(d . n, d . b)`` into
    one of :data:`SECTOR_LABELS` (45 degree sectors centred on the default
    template directions). ``"through"`` means ``||d|| < through_tol_m``.
    """
    p = np.asarray(positions, dtype=np.float64)
    q = np.asarray(nominal_positions, dtype=np.float64)
    if p.shape != q.shape:
        raise ValueError("positions and nominal_positions must have the same shape")
    labels = []
    for f in frames:
        d = p[f.deepest_index] - q[f.deepest_index]
        if np.linalg.norm(d) < through_tol_m:
            labels.append("through")
            continue
        ang = math.atan2(float(d @ f.normal), float(d @ f.binormal))
        sector = int(round(ang / (math.pi / 4.0))) % 8
        labels.append(SECTOR_LABELS[sector])
    return tuple(labels)


def propose_detour_candidates(
    positions: np.ndarray,
    esdf: ESDF,
    *,
    templates: Sequence[TemplateSpec] = DEFAULT_DETOUR_TEMPLATES,
    quaternions_wxyz: Optional[np.ndarray] = None,
    goal_position: Optional[np.ndarray] = None,
    arm_model: Optional[ArmProxyModel] = None,
    arm_margin_m: float = 0.0,
    safety_margin_m: float = 0.02,
    max_amplitude_m: float = 0.5,
    include_nominal: bool = True,
    max_combinations: int = 256,
    id_prefix: str = "detour",
    frame_id: str = "world",
    score_kwargs: Optional[dict] = None,
    **frame_kwargs,
) -> list[HandPathCandidate]:
    """Template detours for every blocked run, as handoff candidates.

    Each combination of templates over the blocked runs (at most
    ``max_combinations``, in a fixed order) is sized with :func:`size_detour`;
    combinations that cannot clear the margin are dropped. The nominal path is
    included (class ``"nominal"`` or ``"through|..."``) when
    ``include_nominal``. Quaternions, when given, are carried over unchanged
    (detours only move positions).
    """
    p = _check_path(positions)
    goal = p[-1] if goal_position is None else np.asarray(goal_position, dtype=np.float64)
    frames = collision_edge_frames(p, esdf, safety_margin_m=safety_margin_m, **frame_kwargs)
    tlist = [_as_template(t) for t in templates]
    ref_len = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
    skw = dict(score_kwargs or {})

    sized: list[list[tuple[DetourTemplate, Optional[float]]]] = []
    for frame in frames:
        row = []
        for tmpl in tlist:
            h = size_detour(
                p,
                esdf,
                frame,
                tmpl,
                safety_margin_m=safety_margin_m,
                max_amplitude_m=max_amplitude_m,
            )
            row.append((tmpl, h))
        sized.append(row)

    def make(
        cid: str, q: np.ndarray, source: str, names: tuple[str, ...], amps
    ) -> HandPathCandidate:
        sc = score_hand_path(
            q,
            esdf,
            safety_margin_m=safety_margin_m,
            arm_model=arm_model,
            arm_margin_m=arm_margin_m,
            reference_length_m=ref_len,
            **skw,
        )
        sig = homotopy_signature(q, p, frames)
        cls = "|".join(sig) if sig else "nominal"
        return HandPathCandidate(
            candidate_id=cid,
            positions=q,
            homotopy_class=cls,
            homotopy_signature=sig,
            min_hand_clearance_m=sc.hand_clearance_m,
            endpoint_error_m=float(np.linalg.norm(q[-1] - goal)),
            score=sc.score,
            source_id=source,
            quaternions_wxyz=quaternions_wxyz,
            tangent_error_rad=_tangent_error(q[-1] - q[-2], p[-1] - p[-2]),
            arm_proxy=None if sc.arm is None else sc.arm.summary(),
            frame_id=frame_id,
            metadata={
                "templates": list(names),
                "amplitudes_m": [float(a) for a in amps],
                "length_ratio": sc.length_ratio,
            },
        )

    out: list[HandPathCandidate] = []
    if include_nominal:
        out.append(make(f"{id_prefix}:nominal", p, "nominal", (), ()))
    if not frames:
        return out
    count = 0
    for combo in itertools.product(*sized):
        if count >= max_combinations:
            break
        count += 1
        if any(h is None for _, h in combo):
            continue
        q = p
        for frame, (tmpl, h) in zip(frames, combo):
            q = splice_detour(q, frame, tmpl, float(h))
        names = tuple(t.name for t, _ in combo)
        cid = f"{id_prefix}:" + "+".join(names)
        out.append(make(cid, q, "template", names, [h for _, h in combo]))
    return out


__all__: Sequence[str] = [
    "DEFAULT_DETOUR_TEMPLATES",
    "SECTOR_LABELS",
    "CollisionEdgeFrame",
    "DetourError",
    "DetourResult",
    "DetourTemplate",
    "smootherstep",
    "splice_weights",
    "collision_edge_frames",
    "detour_template",
    "find_blocked_runs",
    "homotopy_signature",
    "plan_detour",
    "propose_detour_candidates",
    "size_detour",
    "splice_detour",
]
