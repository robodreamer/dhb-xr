"""Typed handoff of top-K homotopy-diverse hand paths to a whole-body certifier.

DHB-XR proposes hand (tool-point) paths that clear an ESDF and pass a cheap
arm proxy. It never claims whole-body feasibility. A downstream certifier
(for example parallel whole-body rollouts) checks exact link collision, joint
limits and balance, and answers with one :class:`CertifierVerdict` per
candidate.

* :class:`HandPathCandidate` is the per-candidate payload (DHB-XR -> certifier).
* :class:`CertifierHandoff` bundles the selected candidates with the request
  settings and a schema version.
* :class:`CertifierVerdict` is the per-candidate answer (certifier -> harness).
* :class:`WholeBodyCertifier` is the protocol a certifier implements.
* :func:`select_homotopy_diverse_top_k` takes the best candidate of each
  homotopy class first, then fills the remaining slots by score. It is
  deterministic: ties break on ``candidate_id``.
* :func:`score_hand_path` is the shared ESDF scorer (hand clearance, optional
  arm-proxy clearance and path-length deviation); lower is better.

All payloads round-trip through ``to_dict`` / ``from_dict`` and JSON.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Protocol, Sequence, runtime_checkable

import numpy as np

from dhb_xr.optimization.arm_proxy import ArmProxyModel, ArmProxyResult, evaluate_arm_proxy

ESDF = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]

HANDOFF_SCHEMA_VERSION = "dhb_xr.certifier_handoff/1"
VIOLATION_KINDS = ("collision", "limit", "balance")


class HandoffContractError(ValueError):
    """Raised when a handoff payload breaks the contract."""


def _array(value: Any, shape_tail: tuple[int, ...], name: str) -> np.ndarray:
    arr = np.array(value, dtype=np.float64, copy=True)
    if arr.ndim != 1 + len(shape_tail) or tuple(arr.shape[1:]) != shape_tail:
        raise HandoffContractError(f"{name} must have shape (N, {', '.join(map(str, shape_tail))})")
    if not np.all(np.isfinite(arr)):
        raise HandoffContractError(f"{name} must be finite")
    arr.setflags(write=False)
    return arr


def arc_length_progress(positions: np.ndarray) -> np.ndarray:
    """Normalized arc-length phase in ``[0, 1]`` (uniform if the path does not move)."""
    p = np.asarray(positions, dtype=np.float64)
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    total = float(seg.sum())
    if p.shape[0] < 2:
        return np.zeros(p.shape[0])
    if total <= 1e-15:
        return np.linspace(0.0, 1.0, p.shape[0])
    s = np.r_[0.0, np.cumsum(seg)] / total
    s[-1] = 1.0
    return s


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        return obj.item()
    if isinstance(obj, Mapping):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    return obj


@dataclass(frozen=True)
class HandPathCandidate:
    """One hand path offered to a whole-body certifier.

    Attributes:
        candidate_id: Unique id within a handoff.
        positions: ``(N, 3)`` tool point in ``frame_id``.
        homotopy_class: Class label, for example ``"over"`` or
            ``"left|over"`` (one label per blocked obstacle run).
        homotopy_signature: Per-obstacle labels behind ``homotopy_class``.
        min_hand_clearance_m: Minimum ESDF clearance of the hand path.
        endpoint_error_m: Distance from the final position to the requested goal.
        score: Lower is better (see :func:`score_hand_path`).
        source_id: Producer, for example ``"template"``, ``"bending"``,
            ``"mppi"`` or ``"nominal"``.
        quaternions_wxyz: Optional ``(N, 4)`` unit quaternions.
        progress: ``(N,)`` arc-length phase in ``[0, 1]``; computed when omitted.
        linear_invariants: Optional ``(N - 1, 4)`` DHB-DR linear invariants.
        tangent_error_rad: Final travel-direction error, if a goal tangent was given.
        arm_proxy: Optional arm-proxy summary with at least ``min_clearance_m``
            and ``reach_ok`` (see :meth:`ArmProxyResult.summary`).
        frame_id: Frame of ``positions``.
        metadata: Free-form JSON-safe metadata.
    """

    candidate_id: str
    positions: np.ndarray
    homotopy_class: str
    homotopy_signature: tuple[str, ...] = ()
    min_hand_clearance_m: float = math.inf
    endpoint_error_m: float = 0.0
    score: float = 0.0
    source_id: str = "unknown"
    quaternions_wxyz: Optional[np.ndarray] = None
    progress: Optional[np.ndarray] = None
    linear_invariants: Optional[np.ndarray] = None
    tangent_error_rad: Optional[float] = None
    arm_proxy: Optional[Mapping[str, Any]] = None
    frame_id: str = "world"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.candidate_id, str) or not self.candidate_id:
            raise HandoffContractError("candidate_id must be a non-empty string")
        if not isinstance(self.homotopy_class, str) or not self.homotopy_class:
            raise HandoffContractError("homotopy_class must be a non-empty string")
        pos = _array(self.positions, (3,), "positions")
        n = pos.shape[0]
        if n < 2:
            raise HandoffContractError("positions must have at least 2 samples")
        object.__setattr__(self, "positions", pos)
        object.__setattr__(
            self, "homotopy_signature", tuple(str(s) for s in self.homotopy_signature)
        )
        if self.quaternions_wxyz is not None:
            q = _array(self.quaternions_wxyz, (4,), "quaternions_wxyz")
            if q.shape[0] != n:
                raise HandoffContractError("quaternions_wxyz must match positions length")
            if np.abs(np.linalg.norm(q, axis=1) - 1.0).max() > 1e-6:
                raise HandoffContractError("quaternions_wxyz must be unit quaternions")
            object.__setattr__(self, "quaternions_wxyz", q)
        prog = arc_length_progress(pos) if self.progress is None else self.progress
        prog = np.array(prog, dtype=np.float64, copy=True).reshape(-1)
        if prog.shape[0] != n or not np.all(np.isfinite(prog)):
            raise HandoffContractError("progress must be finite with one value per sample")
        if np.any(np.diff(prog) < -1e-12) or prog[0] < -1e-12 or prog[-1] > 1.0 + 1e-12:
            raise HandoffContractError("progress must be non-decreasing within [0, 1]")
        prog.setflags(write=False)
        object.__setattr__(self, "progress", prog)
        if self.linear_invariants is not None:
            lin = _array(self.linear_invariants, (4,), "linear_invariants")
            if lin.shape[0] != n - 1:
                raise HandoffContractError("linear_invariants must have N - 1 rows")
            object.__setattr__(self, "linear_invariants", lin)
        for name in ("min_hand_clearance_m", "endpoint_error_m", "score"):
            val = float(getattr(self, name))
            if math.isnan(val):
                raise HandoffContractError(f"{name} must not be NaN")
            object.__setattr__(self, name, val)
        if self.endpoint_error_m < 0.0:
            raise HandoffContractError("endpoint_error_m must be non-negative")
        if self.tangent_error_rad is not None:
            object.__setattr__(self, "tangent_error_rad", float(self.tangent_error_rad))
        if self.arm_proxy is not None:
            arm = dict(self.arm_proxy)
            missing = {"min_clearance_m", "reach_ok"} - set(arm)
            if missing:
                raise HandoffContractError(f"arm_proxy is missing {sorted(missing)}")
            object.__setattr__(self, "arm_proxy", arm)
        object.__setattr__(self, "metadata", dict(self.metadata))

    @property
    def arm_min_clearance_m(self) -> Optional[float]:
        """Arm-proxy minimum clearance, or ``None`` when no proxy ran."""
        if self.arm_proxy is None:
            return None
        return float(self.arm_proxy["min_clearance_m"])

    def is_hand_clear(self, margin_m: float = 0.0) -> bool:
        """Hand clearance at least ``margin_m``."""
        return self.min_hand_clearance_m >= margin_m

    def to_dict(self) -> dict:
        """JSON-safe dictionary (non-finite floats are written as strings)."""

        def num(x: Optional[float]) -> Any:
            if x is None:
                return None
            return float(x) if math.isfinite(x) else repr(float(x))

        return {
            "candidate_id": self.candidate_id,
            "positions": self.positions.tolist(),
            "homotopy_class": self.homotopy_class,
            "homotopy_signature": list(self.homotopy_signature),
            "min_hand_clearance_m": num(self.min_hand_clearance_m),
            "endpoint_error_m": num(self.endpoint_error_m),
            "score": num(self.score),
            "source_id": self.source_id,
            "quaternions_wxyz": None
            if self.quaternions_wxyz is None
            else self.quaternions_wxyz.tolist(),
            "progress": None if self.progress is None else self.progress.tolist(),
            "linear_invariants": None
            if self.linear_invariants is None
            else self.linear_invariants.tolist(),
            "tangent_error_rad": num(self.tangent_error_rad),
            "arm_proxy": None if self.arm_proxy is None else _jsonable(self.arm_proxy),
            "frame_id": self.frame_id,
            "metadata": _jsonable(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "HandPathCandidate":
        """Inverse of :meth:`to_dict`."""

        def num(x: Any) -> Optional[float]:
            return None if x is None else float(x)

        try:
            return cls(
                candidate_id=data["candidate_id"],
                positions=np.asarray(data["positions"], dtype=np.float64),
                homotopy_class=data["homotopy_class"],
                homotopy_signature=tuple(data.get("homotopy_signature", ())),
                min_hand_clearance_m=float(data.get("min_hand_clearance_m", math.inf)),
                endpoint_error_m=float(data.get("endpoint_error_m", 0.0)),
                score=float(data.get("score", 0.0)),
                source_id=data.get("source_id", "unknown"),
                quaternions_wxyz=None
                if data.get("quaternions_wxyz") is None
                else np.asarray(data["quaternions_wxyz"], dtype=np.float64),
                progress=None
                if data.get("progress") is None
                else np.asarray(data["progress"], dtype=np.float64),
                linear_invariants=None
                if data.get("linear_invariants") is None
                else np.asarray(data["linear_invariants"], dtype=np.float64),
                tangent_error_rad=num(data.get("tangent_error_rad")),
                arm_proxy=data.get("arm_proxy"),
                frame_id=data.get("frame_id", "world"),
                metadata=data.get("metadata", {}),
            )
        except KeyError as exc:
            raise HandoffContractError(f"missing field {exc.args[0]!r}") from exc


@dataclass(frozen=True)
class CertifierVerdict:
    """Answer from a whole-body certifier for one candidate.

    Attributes:
        candidate_id: The candidate this verdict is about.
        certified: The certifier found a feasible whole-body execution.
        joint_trajectory: Optional ``(N, dof)`` joint trajectory when certified.
        first_violation: When not certified, optionally the first violation as
            ``{"phase": float in [0, 1], "link": str, "kind": "collision" |
            "limit" | "balance"}``.
        metadata: Free-form JSON-safe metadata.
    """

    candidate_id: str
    certified: bool
    joint_trajectory: Optional[np.ndarray] = None
    first_violation: Optional[Mapping[str, Any]] = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.candidate_id, str) or not self.candidate_id:
            raise HandoffContractError("candidate_id must be a non-empty string")
        object.__setattr__(self, "certified", bool(self.certified))
        if self.joint_trajectory is not None:
            jt = np.array(self.joint_trajectory, dtype=np.float64, copy=True)
            if jt.ndim != 2 or not np.all(np.isfinite(jt)):
                raise HandoffContractError("joint_trajectory must be a finite (N, dof) array")
            jt.setflags(write=False)
            object.__setattr__(self, "joint_trajectory", jt)
        if self.first_violation is not None:
            if self.certified:
                raise HandoffContractError("a certified verdict cannot carry a violation")
            fv = dict(self.first_violation)
            if fv.get("kind") not in VIOLATION_KINDS:
                raise HandoffContractError(f"first_violation.kind must be one of {VIOLATION_KINDS}")
            phase = float(fv.get("phase", 0.0))
            if not 0.0 <= phase <= 1.0:
                raise HandoffContractError("first_violation.phase must be in [0, 1]")
            fv["phase"] = phase
            fv["link"] = str(fv.get("link", ""))
            object.__setattr__(self, "first_violation", fv)
        object.__setattr__(self, "metadata", dict(self.metadata))

    def to_dict(self) -> dict:
        """JSON-safe dictionary."""
        return {
            "candidate_id": self.candidate_id,
            "certified": self.certified,
            "joint_trajectory": None
            if self.joint_trajectory is None
            else self.joint_trajectory.tolist(),
            "first_violation": None
            if self.first_violation is None
            else _jsonable(self.first_violation),
            "metadata": _jsonable(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CertifierVerdict":
        """Inverse of :meth:`to_dict`."""
        try:
            jt = data.get("joint_trajectory")
            return cls(
                candidate_id=data["candidate_id"],
                certified=data["certified"],
                joint_trajectory=None if jt is None else np.asarray(jt, dtype=np.float64),
                first_violation=data.get("first_violation"),
                metadata=data.get("metadata", {}),
            )
        except KeyError as exc:
            raise HandoffContractError(f"missing field {exc.args[0]!r}") from exc


@runtime_checkable
class WholeBodyCertifier(Protocol):
    """Downstream whole-body safety certifier (implemented outside DHB-XR)."""

    def certify(self, handoff: "CertifierHandoff") -> Sequence[CertifierVerdict]:
        """Return one verdict per candidate in ``handoff.candidates``."""
        ...


@dataclass(frozen=True)
class CertifierHandoff:
    """Selected candidates plus the settings used to pick them.

    Attributes:
        candidates: Ordered, best first; ids must be unique and share one frame.
        k: Requested number of candidates.
        safety_margin_m: Hand clearance margin used when scoring.
        schema_version: Contract version string.
        metadata: Free-form JSON-safe metadata (scene id, request id, ...).
    """

    candidates: tuple[HandPathCandidate, ...]
    k: int
    safety_margin_m: float = 0.0
    schema_version: str = HANDOFF_SCHEMA_VERSION
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        cands = tuple(self.candidates)
        if not all(isinstance(c, HandPathCandidate) for c in cands):
            raise HandoffContractError("candidates must be HandPathCandidate instances")
        ids = [c.candidate_id for c in cands]
        if len(set(ids)) != len(ids):
            raise HandoffContractError("candidate ids must be unique")
        if len({c.frame_id for c in cands}) > 1:
            raise HandoffContractError("all candidates must share one frame_id")
        if int(self.k) < 1:
            raise HandoffContractError("k must be >= 1")
        if len(cands) > int(self.k):
            raise HandoffContractError("more candidates than k")
        if self.schema_version != HANDOFF_SCHEMA_VERSION:
            raise HandoffContractError(f"unsupported schema_version {self.schema_version!r}")
        object.__setattr__(self, "candidates", cands)
        object.__setattr__(self, "k", int(self.k))
        object.__setattr__(self, "safety_margin_m", float(self.safety_margin_m))
        object.__setattr__(self, "metadata", dict(self.metadata))

    @property
    def homotopy_classes(self) -> tuple[str, ...]:
        """Distinct classes in candidate order."""
        return tuple(dict.fromkeys(c.homotopy_class for c in self.candidates))

    def match_verdicts(
        self, verdicts: Sequence[CertifierVerdict]
    ) -> list[tuple[HandPathCandidate, CertifierVerdict]]:
        """Pair verdicts with candidates; every candidate needs exactly one verdict."""
        by_id: dict[str, CertifierVerdict] = {}
        for v in verdicts:
            if v.candidate_id in by_id:
                raise HandoffContractError(f"duplicate verdict for {v.candidate_id!r}")
            by_id[v.candidate_id] = v
        known = {c.candidate_id for c in self.candidates}
        extra = set(by_id) - known
        if extra:
            raise HandoffContractError(f"verdicts for unknown candidates {sorted(extra)}")
        missing = known - set(by_id)
        if missing:
            raise HandoffContractError(f"missing verdicts for {sorted(missing)}")
        return [(c, by_id[c.candidate_id]) for c in self.candidates]

    def first_certified(
        self, verdicts: Sequence[CertifierVerdict]
    ) -> Optional[tuple[HandPathCandidate, CertifierVerdict]]:
        """Best-ranked certified candidate, or ``None``."""
        for cand, verdict in self.match_verdicts(verdicts):
            if verdict.certified:
                return cand, verdict
        return None

    def to_dict(self) -> dict:
        """JSON-safe dictionary."""
        return {
            "schema_version": self.schema_version,
            "k": self.k,
            "safety_margin_m": self.safety_margin_m,
            "candidates": [c.to_dict() for c in self.candidates],
            "metadata": _jsonable(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CertifierHandoff":
        """Inverse of :meth:`to_dict`."""
        try:
            return cls(
                candidates=tuple(HandPathCandidate.from_dict(c) for c in data["candidates"]),
                k=data["k"],
                safety_margin_m=data.get("safety_margin_m", 0.0),
                schema_version=data.get("schema_version", ""),
                metadata=data.get("metadata", {}),
            )
        except KeyError as exc:
            raise HandoffContractError(f"missing field {exc.args[0]!r}") from exc

    def to_json(self) -> str:
        """Serialize to a JSON string."""
        return json.dumps(self.to_dict())

    @classmethod
    def from_json(cls, text: str) -> "CertifierHandoff":
        """Inverse of :meth:`to_json`."""
        return cls.from_dict(json.loads(text))


def _rank_key(c: HandPathCandidate) -> tuple[float, str]:
    score = c.score if math.isfinite(c.score) else math.inf
    return (score, c.candidate_id)


def select_homotopy_diverse_top_k(
    candidates: Sequence[HandPathCandidate],
    k: int = 8,
    *,
    min_hand_clearance_m: Optional[float] = None,
    min_arm_clearance_m: Optional[float] = None,
    require_reach: bool = False,
) -> list[HandPathCandidate]:
    """Pick up to ``k`` candidates: best per homotopy class, then fill by score.

    Candidates are ranked by ``(score, candidate_id)`` (lower score first).
    Optional filters drop candidates whose hand clearance or arm-proxy
    clearance is below a threshold, or whose arm proxy reports an unreachable
    sample. Classes are visited in the order of their best candidate, so when
    there are more classes than ``k`` the best-scoring classes win. The result
    is ordered best class representatives first, then fill candidates by rank.
    """
    if int(k) < 1:
        raise ValueError("k must be >= 1")
    ids = [c.candidate_id for c in candidates]
    if len(set(ids)) != len(ids):
        raise HandoffContractError("candidate ids must be unique")
    pool = []
    for c in candidates:
        if min_hand_clearance_m is not None and c.min_hand_clearance_m < min_hand_clearance_m:
            continue
        arm = c.arm_min_clearance_m
        if min_arm_clearance_m is not None and (arm is None or arm < min_arm_clearance_m):
            continue
        if require_reach and (c.arm_proxy is None or not bool(c.arm_proxy["reach_ok"])):
            continue
        pool.append(c)
    pool.sort(key=_rank_key)
    chosen: list[HandPathCandidate] = []
    seen: set[str] = set()
    for c in pool:
        if c.homotopy_class not in seen:
            seen.add(c.homotopy_class)
            chosen.append(c)
            if len(chosen) == k:
                return chosen
    picked = {c.candidate_id for c in chosen}
    for c in pool:
        if len(chosen) == k:
            break
        if c.candidate_id not in picked:
            chosen.append(c)
    return chosen


def path_clearance(positions: np.ndarray, esdf: ESDF) -> float:
    """Minimum ESDF value over samples and segment midpoints."""
    p = np.asarray(positions, dtype=np.float64)
    pts = np.vstack([p, 0.5 * (p[1:] + p[:-1])])
    phi, _ = esdf(pts)
    return float(np.min(phi))


@dataclass
class PathScore:
    """Result of :func:`score_hand_path` (lower ``score`` is better)."""

    score: float
    hand_clearance_m: float
    arm: Optional[ArmProxyResult]
    length_ratio: float

    @property
    def arm_clearance_m(self) -> Optional[float]:
        return None if self.arm is None else self.arm.min_clearance_m


def score_hand_path(
    positions: np.ndarray,
    esdf: ESDF,
    *,
    safety_margin_m: float = 0.02,
    arm_model: Optional[ArmProxyModel] = None,
    arm_margin_m: float = 0.0,
    reference_length_m: Optional[float] = None,
    hand_weight: float = 100.0,
    arm_weight: float = 100.0,
    length_weight: float = 1.0,
    arm_kwargs: Optional[Mapping[str, Any]] = None,
) -> PathScore:
    """ESDF scorer shared by candidate generators (lower is better).

    ``score = hand_weight * max(0, margin - hand_clearance) / margin``
    ``+ arm_weight * max(0, arm_margin - arm_clearance) / margin`` (when an arm
    model is given; ``+inf`` if a sample is out of reach)
    ``+ length_weight * (length / reference_length - 1)``.
    """
    p = np.asarray(positions, dtype=np.float64)
    hand = path_clearance(p, esdf)
    scale = max(float(safety_margin_m), 1e-3)
    score = hand_weight * max(0.0, safety_margin_m - hand) / scale
    arm = None
    if arm_model is not None:
        arm = evaluate_arm_proxy(
            p, esdf, arm_model, safety_margin_m=arm_margin_m, **dict(arm_kwargs or {})
        )
        if not arm.reach_ok:
            score = math.inf
        else:
            score += arm_weight * max(0.0, arm_margin_m - arm.min_clearance_m) / scale
    length = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
    ref = length if reference_length_m is None else float(reference_length_m)
    ratio = length / ref if ref > 1e-12 else 1.0
    if math.isfinite(score):
        score += length_weight * (ratio - 1.0)
    return PathScore(score=float(score), hand_clearance_m=hand, arm=arm, length_ratio=ratio)


__all__: Sequence[str] = [
    "HANDOFF_SCHEMA_VERSION",
    "CertifierHandoff",
    "CertifierVerdict",
    "HandPathCandidate",
    "HandoffContractError",
    "PathScore",
    "WholeBodyCertifier",
    "arc_length_progress",
    "path_clearance",
    "score_hand_path",
    "select_homotopy_diverse_top_k",
]
