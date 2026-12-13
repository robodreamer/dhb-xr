"""Closed-loop simulation benchmark: DHB-XR stack vs spline and action-chunk baselines.

This module measures task success for the whole loop (plan, track, re-plan),
not representation error alone. It is NumPy/SciPy only and runs in the default
environment.

Simulation
    A point end effector with an orientation is driven by one shared reactive
    tracker: a velocity-bounded PD law with velocity feedforward, an
    acceleration limit and a first-order actuator lag, stepped at ``dt``. A
    two-link analytical arm (``ArmProxyModel``) hangs from a fixed shoulder;
    its elbow swivel is chosen after the fact by the same redundancy resolver
    for every policy, using exact capsule-sphere distances.

Scenarios (identical episodes and seeds for every policy)
    * ``novel_pose``: random start pose (yaw over the full circle, tilt up to
      20 deg, position anywhere in a reachable shell) and a perturbed goal
      (object moved up to 6 cm and turned up to +/-30 deg about vertical).
    * ``speed_shift``: the same, executed at tempo 0.6x, 0.8x, 1.25x or 1.6x.
    * ``static_obstacle``: one or two sphere obstacles known at t = 0.
    * ``dynamic_obstacle``: a sphere that pops up mid-episode; half of them
      then drift at 4-10 cm/s.

    Obstacles are centred between the demonstrated shape and the straight
    start-goal line at the same progress, sized to block both, so neither the
    demonstration replay nor the direct line is clear by construction.

Policies
    * :class:`DHBXRStackPolicy`: roll-invariant :class:`MotionDatabase`
      retrieval from a noisy, speed-shifted observation of the skill, DHB-DR
      decode at the new start pose, endpoint-nullspace retargeting to the new
      goal (:func:`bend_to_clearance`), obstacle-relative detour templates
      (:func:`propose_detour_candidates`) scored with the analytical arm proxy,
      :func:`select_homotopy_diverse_top_k`, and re-planning from the current
      state when the perceived obstacles change.
    * :class:`SplineBaselinePolicy`: clamped cubic spline from the current pose
      through a pre-goal approach point to the goal, with clearance via points
      inserted around blocking spheres (several push directions tried, the
      shortest clear path kept), and the same re-planning trigger.
    * :class:`ActionChunkBaselinePolicy`: nearest-neighbour relative action
      chunks from the true skill's demonstration (it is given the oracle skill,
      while the DHB-XR stack must retrieve it), expressed in the goal (object)
      frame, regenerated every ``chunk_period_s`` with a feedback correction
      toward the demonstration and a potential-field obstacle layer applied at
      chunk boundaries.

All three share the tracker, the time-scaling rule (quintic minimum-jerk
progress, stretched only when a velocity bound would be exceeded), the
perception stream and the success predicate, which is fixed before running:
final position error <= ``pos_tol_m``, orientation error <= ``ori_tol_deg``,
no hand or arm-proxy collision and every sample within arm reach.

Re-planning latency is wall-clock time of policy calls; the simulation pauses
while a policy plans, so latency is reported but not injected as delay.
Everything else is deterministic for a given seed.
"""

from __future__ import annotations

import dataclasses
import math
import time
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, Slerp

from dhb_xr.core.types import DHBMethod, EncodingMethod
from dhb_xr.database.motion_db import MotionDatabase
from dhb_xr.decoder.dhb_dr import decode_dhb_dr
from dhb_xr.encoder.dhb_dr import encode_dhb_dr
from dhb_xr.optimization.arm_proxy import ArmProxyModel, elbow_positions, evaluate_arm_proxy
from dhb_xr.optimization.certifier_handoff import (
    path_clearance,
    select_homotopy_diverse_top_k,
)
from dhb_xr.optimization.detour_templates import DetourError, propose_detour_candidates
from dhb_xr.optimization.nullspace_bender import SphereESDF, bend_to_clearance
from dhb_xr.preprocessing import smooth_and_resample_by_arclength

SCENARIOS: tuple[str, ...] = ("novel_pose", "speed_shift", "static_obstacle", "dynamic_obstacle")
POLICY_NAMES: tuple[str, ...] = ("dhb_xr_stack", "spline_baseline", "action_chunk_baseline")
ABLATION_NAMES: tuple[str, ...] = ("spline_arm_proxy",)
SPEED_TEMPOS: tuple[float, ...] = (0.6, 0.8, 1.25, 1.6)


# ---------------------------------------------------------------------------
# configuration


@dataclass(frozen=True)
class ClosedLoopConfig:
    """Simulation, perception, tracker and success settings shared by all policies."""

    dt: float = 0.01
    settle_s: float = 0.6
    perception_period_s: float = 0.05
    perception_noise_m: float = 0.002
    query_noise_m: float = 0.002
    query_noise_rad: float = math.radians(1.0)
    v_max: float = 0.8
    a_max: float = 4.0
    w_max: float = 3.0
    kp: float = 8.0
    kr: float = 6.0
    actuator_tau_s: float = 0.03
    hand_radius_m: float = 0.045
    planning_margin_m: float = 0.015
    velocity_lookahead_s: float = 0.4
    replan_shift_m: float = 0.01
    pos_tol_m: float = 0.01
    ori_tol_deg: float = 5.0
    path_samples: int = 60
    retrieval_samples: int = 24
    retrieval_window: int = 31
    shoulder: tuple[float, float, float] = (0.0, 0.0, 0.0)
    arm_eval_stride: int = 2
    arm_swivel_step_deg: float = 15.0

    def arm_model(self) -> ArmProxyModel:
        return ArmProxyModel(shoulder=np.asarray(self.shoulder, dtype=np.float64))


# ---------------------------------------------------------------------------
# rotations (quaternions are wxyz, as everywhere in dhb_xr)


def _rot_from_wxyz(q: np.ndarray) -> Rotation:
    q = np.asarray(q, dtype=np.float64)
    return Rotation.from_quat(q[..., [1, 2, 3, 0]])


def _wxyz(rot: Rotation) -> np.ndarray:
    q = rot.as_quat()
    return np.asarray(q[..., [3, 0, 1, 2]], dtype=np.float64)


def _angle_deg(qa: np.ndarray, qb: np.ndarray) -> float:
    rel = _rot_from_wxyz(qa).inv() * _rot_from_wxyz(qb)
    return float(np.degrees(np.linalg.norm(rel.as_rotvec())))


def smootherstep(x: np.ndarray) -> np.ndarray:
    """C2 ramp ``6x^5 - 15x^4 + 10x^3`` on ``[0, 1]`` (clipped outside)."""
    x = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    return x * x * x * (x * (6.0 * x - 15.0) + 10.0)


def arc_progress(positions: np.ndarray) -> np.ndarray:
    """Normalized cumulative arc length in ``[0, 1]``."""
    p = np.asarray(positions, dtype=np.float64)
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    return s / s[-1] if s[-1] > 1e-12 else np.linspace(0.0, 1.0, len(p))


def resample_pose_path(
    positions: np.ndarray, quaternions: np.ndarray, n: int
) -> tuple[np.ndarray, np.ndarray]:
    """Resample a pose path to ``n`` samples evenly spaced in arc length."""
    p = np.asarray(positions, dtype=np.float64)
    q = np.asarray(quaternions, dtype=np.float64)
    u = arc_progress(p)
    keep = np.r_[True, np.diff(u) > 1e-12]
    p, u, q = p[keep], u[keep], q[keep]
    if len(u) < 2:
        return np.repeat(p[:1], n, axis=0), np.repeat(q[:1], n, axis=0)
    target = np.linspace(0.0, 1.0, n)
    out = np.stack([np.interp(target, u, p[:, j]) for j in range(3)], axis=1)
    qo = _wxyz(Slerp(u, _rot_from_wxyz(q))(target))
    return out, qo


# ---------------------------------------------------------------------------
# skill library


@dataclass(frozen=True, eq=False)
class SkillDemo:
    """One demonstration in its canonical frame (start at the origin, identity start rotation)."""

    name: str
    positions: np.ndarray
    quaternions: np.ndarray
    times: np.ndarray

    @property
    def duration_s(self) -> float:
        return float(self.times[-1] - self.times[0])

    @property
    def goal_tangent(self) -> np.ndarray:
        """Final approach direction (unit), over the last 2 cm of path."""
        return _approach_direction(self.positions, 0.02)


def _approach_direction(positions: np.ndarray, length_m: float) -> np.ndarray:
    p = np.asarray(positions, dtype=np.float64)
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    back = np.cumsum(seg[::-1])
    k = int(np.searchsorted(back, length_m))
    i0 = max(0, len(p) - 2 - k)
    d = p[-1] - p[i0]
    n = float(np.linalg.norm(d))
    return d / n if n > 1e-9 else np.array([1.0, 0.0, 0.0])


def _bezier(ctrl: Sequence[Sequence[float]], u: np.ndarray) -> np.ndarray:
    c = np.asarray(ctrl, dtype=np.float64)
    m = len(c) - 1
    out = np.zeros((len(u), 3))
    for i in range(m + 1):
        coef = math.comb(m, i) * u**i * (1.0 - u) ** (m - i)
        out += coef[:, None] * c[i]
    return out


def default_skill_library(samples: int = 200, duration_s: float = 2.5) -> list[SkillDemo]:
    """Six synthetic manipulation demonstrations with distinct shapes and wrist motion.

    Each demo is sampled in time with a minimum-jerk phase, so samples are not
    evenly spaced in arc length.
    """
    t = np.linspace(0.0, duration_s, samples)
    u = smootherstep(t / duration_s)
    z = 0.0 * u
    pi = math.pi
    shapes: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "pick_place": (
            np.c_[0.36 * u, z, 0.14 * np.sin(pi * u)],
            np.c_[z, z, math.radians(60.0) * u],
        ),
        "pour": (
            np.c_[0.18 * (1.0 - np.cos(pi * u)), 0.18 * np.sin(pi * u), 0.04 * u],
            np.c_[math.radians(100.0) * smootherstep((u - 0.4) / 0.6), z, z],
        ),
        "shelf_insert": (
            _bezier([[0, 0, 0], [0.0, 0.0, 0.16], [0.14, 0.0, 0.14], [0.40, 0.0, 0.12]], u),
            np.c_[math.radians(20.0) * np.sin(pi * u), z, z],
        ),
        "side_sweep": (
            np.c_[0.35 * u, 0.08 * np.sin(2 * pi * u), 0.03 * u],
            np.c_[z, z, math.radians(40.0) * np.sin(pi * u)],
        ),
        "hook_place": (
            np.c_[0.40 * u - 0.20 * u**3, 0.25 * u**2, 0.06 * np.sin(pi * u)],
            np.c_[z, math.radians(45.0) * u, z],
        ),
        "lift_turn": (
            np.c_[0.22 * np.sin(0.5 * pi * u), 0.22 * (1.0 - np.cos(0.5 * pi * u)), 0.15 * u],
            np.c_[z, z, math.radians(90.0) * u],
        ),
    }
    out = []
    for name, (pos, rotvec) in shapes.items():
        q = _wxyz(Rotation.from_rotvec(rotvec))
        out.append(SkillDemo(name, pos - pos[0], q, t.copy()))
    return out


# ---------------------------------------------------------------------------
# episodes


@dataclass(frozen=True, eq=False)
class SphereObstacle:
    """Sphere that exists from ``t_appear_s`` and moves at constant ``velocity``."""

    center: np.ndarray
    radius_m: float
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    t_appear_s: float = 0.0

    def center_at(self, t: float) -> np.ndarray:
        return self.center + self.velocity * max(0.0, t - self.t_appear_s)

    def active(self, t: float) -> bool:
        return t >= self.t_appear_s - 1e-12

    def to_dict(self) -> dict:
        return {
            "center": self.center.tolist(),
            "radius_m": float(self.radius_m),
            "velocity": self.velocity.tolist(),
            "t_appear_s": float(self.t_appear_s),
        }


@dataclass(frozen=True, eq=False)
class EpisodeSpec:
    """Everything that defines one episode; identical for every policy."""

    scenario: str
    index: int
    seed: int
    skill: str
    tempo: float
    duration_s: float
    start_position: np.ndarray
    start_quaternion: np.ndarray
    goal_position: np.ndarray
    goal_quaternion: np.ndarray
    goal_approach: np.ndarray
    query_positions: np.ndarray
    query_quaternions: np.ndarray
    obstacles: tuple[SphereObstacle, ...] = ()

    def to_dict(self) -> dict:
        return {
            "scenario": self.scenario,
            "index": self.index,
            "seed": self.seed,
            "skill": self.skill,
            "tempo": self.tempo,
            "duration_s": self.duration_s,
            "start_position": self.start_position.tolist(),
            "start_quaternion": self.start_quaternion.tolist(),
            "goal_position": self.goal_position.tolist(),
            "goal_quaternion": self.goal_quaternion.tolist(),
            "goal_approach": self.goal_approach.tolist(),
            "obstacles": [o.to_dict() for o in self.obstacles],
        }


def _skill_goal(demo: SkillDemo) -> tuple[np.ndarray, Rotation]:
    return demo.positions[-1].copy(), _rot_from_wxyz(demo.quaternions[-1])


def _random_tilt(rng: np.random.Generator, max_deg: float) -> Rotation:
    a = rng.uniform(0.0, 2.0 * math.pi)
    axis = np.array([math.cos(a), math.sin(a), 0.0])
    return Rotation.from_rotvec(axis * math.radians(rng.uniform(0.0, max_deg)))


def _warped_query(
    demo: SkillDemo, rng: np.random.Generator, cfg: ClosedLoopConfig
) -> tuple[np.ndarray, np.ndarray]:
    """The skill as a perception system sees it: elsewhere, at another speed, noisy."""
    speed = rng.uniform(0.5, 2.0)
    n = max(60, int(round(len(demo.times) / speed)))
    tau = np.linspace(0.0, 1.0, n)
    warp = rng.uniform(-0.25, 0.25)
    phase = np.clip(tau + warp * tau * (1.0 - tau), 0.0, 1.0)
    base = np.linspace(0.0, 1.0, len(demo.times))
    pos = np.stack([np.interp(phase, base, demo.positions[:, j]) for j in range(3)], axis=1)
    quat = _rot_from_wxyz(demo.quaternions)
    rot_q = Slerp(base, quat)(phase)
    rot = Rotation.random(random_state=int(rng.integers(0, 2**31 - 1)))
    shift = rng.uniform(-0.5, 0.5, size=3)
    pos = pos @ rot.as_matrix().T + shift + rng.normal(0.0, cfg.query_noise_m, size=pos.shape)
    noise = Rotation.from_rotvec(rng.normal(0.0, cfg.query_noise_rad, size=(n, 3)))
    return pos, _wxyz(rot * rot_q * noise)


def _place_blocking_sphere(
    rng: np.random.Generator,
    ref: np.ndarray,
    start: np.ndarray,
    goal: np.ndarray,
    u_range: tuple[float, float],
    hand_radius: float,
) -> Optional[tuple[np.ndarray, float]]:
    """Sphere centred between the reference shape and the straight line at equal progress."""
    u_ref = arc_progress(ref)
    for _ in range(40):
        u = rng.uniform(*u_range)
        pr = np.array([np.interp(u, u_ref, ref[:, j]) for j in range(3)])
        pl = start + u * (goal - start)
        gap = float(np.linalg.norm(pr - pl))
        center = 0.5 * (pr + pl) + rng.normal(0.0, 0.01, size=3)
        radius = float(np.clip(0.5 * gap + rng.uniform(0.02, 0.04), 0.03, 0.08))
        keep_out = radius + hand_radius + 0.03
        if np.linalg.norm(center - start) > keep_out and np.linalg.norm(center - goal) > keep_out:
            return center, radius
    return None


def make_episode(
    scenario: str,
    index: int,
    seed: int,
    library: Sequence[SkillDemo],
    cfg: ClosedLoopConfig = ClosedLoopConfig(),
) -> EpisodeSpec:
    """Deterministic episode ``index`` of ``scenario`` for ``seed``."""
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}; expected one of {SCENARIOS}")
    rng = np.random.default_rng([int(seed), SCENARIOS.index(scenario), int(index)])
    demo = library[int(index) % len(library)]
    arm = cfg.arm_model()
    reach_max = arm.upper_arm_length_m + arm.forearm_length_m
    shoulder = np.asarray(cfg.shoulder, dtype=np.float64)
    g_demo, rg_demo = _skill_goal(demo)
    mid_demo = 0.5 * (demo.positions.min(axis=0) + demo.positions.max(axis=0))
    for _attempt in range(500):
        obstacles: list[SphereObstacle] = []
        yaw0 = rng.uniform(-math.pi, math.pi)
        r_world = Rotation.from_euler("z", yaw0) * _random_tilt(rng, 20.0)
        az = math.radians(rng.uniform(-60.0, 60.0))
        el = math.radians(rng.uniform(-30.0, 10.0))
        rad = rng.uniform(0.30, 0.38)
        mid = shoulder + rad * np.array(
            [math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)]
        )
        start = mid - r_world.apply(mid_demo)
        ref = start + r_world.apply(demo.positions)
        d_goal = rng.normal(size=3)
        d_goal *= rng.uniform(0.0, 0.06) / max(float(np.linalg.norm(d_goal)), 1e-9)
        yaw = Rotation.from_euler("z", math.radians(rng.uniform(-30.0, 30.0)))
        goal = start + r_world.apply(g_demo) + d_goal
        dist = np.linalg.norm(np.vstack([ref, goal]) - shoulder, axis=1)
        if dist.max() > reach_max - 0.05 or dist.min() < 0.15:
            continue
        tempo = float(rng.choice(SPEED_TEMPOS)) if scenario == "speed_shift" else 1.0
        duration = demo.duration_s / tempo
        obstacles = _sample_obstacles(scenario, rng, ref, start, goal, duration, cfg)
        if scenario in ("static_obstacle", "dynamic_obstacle") and not obstacles:
            continue
        break
    else:  # pragma: no cover - the sampler above succeeds in practice
        raise RuntimeError("could not sample a valid episode")
    goal_rot = yaw * r_world * rg_demo
    approach = (yaw * r_world).apply(demo.goal_tangent)
    q_pos, q_quat = _warped_query(demo, rng, cfg)
    return EpisodeSpec(
        scenario=scenario,
        index=int(index),
        seed=int(seed),
        skill=demo.name,
        tempo=tempo,
        duration_s=float(duration),
        start_position=start,
        start_quaternion=_wxyz(r_world),
        goal_position=goal,
        goal_quaternion=_wxyz(goal_rot),
        goal_approach=approach,
        query_positions=q_pos,
        query_quaternions=q_quat,
        obstacles=tuple(obstacles),
    )


def _sample_obstacles(
    scenario: str,
    rng: np.random.Generator,
    ref: np.ndarray,
    start: np.ndarray,
    goal: np.ndarray,
    duration: float,
    cfg: ClosedLoopConfig,
) -> list[SphereObstacle]:
    obstacles: list[SphereObstacle] = []
    if scenario == "static_obstacle":
        n_obs = 1 if rng.uniform() < 0.6 else 2
        ranges = [(0.35, 0.65)] if n_obs == 1 else [(0.25, 0.42), (0.58, 0.75)]
        for ur in ranges:
            placed = _place_blocking_sphere(rng, ref, start, goal, ur, cfg.hand_radius_m)
            if placed is not None:
                obstacles.append(SphereObstacle(placed[0], placed[1]))
    elif scenario == "dynamic_obstacle":
        for _ in range(40):
            placed = _place_blocking_sphere(rng, ref, start, goal, (0.55, 0.75), cfg.hand_radius_m)
            if placed is None:
                continue
            t_app = float(rng.uniform(0.25, 0.40) * duration)
            vel = np.zeros(3)
            if rng.uniform() < 0.5:
                line = (goal - start) / max(float(np.linalg.norm(goal - start)), 1e-9)
                d = rng.normal(size=3)
                d -= (d @ line) * line
                vel = d / max(float(np.linalg.norm(d)), 1e-9) * rng.uniform(0.04, 0.10)
            obs = SphereObstacle(placed[0], placed[1], vel, t_app)
            ts = np.linspace(t_app, duration + cfg.settle_s, 20)
            gd = min(float(np.linalg.norm(obs.center_at(tt) - goal)) for tt in ts)
            if gd > placed[1] + cfg.hand_radius_m + 0.03:
                obstacles.append(obs)
                break
    return obstacles


# ---------------------------------------------------------------------------
# references, perception and requests


@dataclass(frozen=True, eq=False)
class Reference:
    """Time-stamped pose reference that the tracker follows (held after the last sample)."""

    times: np.ndarray
    positions: np.ndarray
    quaternions: np.ndarray

    def __post_init__(self) -> None:
        t = np.asarray(self.times, dtype=np.float64)
        if t.ndim != 1 or len(t) < 2 or np.any(np.diff(t) <= 0):
            raise ValueError("times must be strictly increasing with at least 2 samples")
        object.__setattr__(self, "times", t)
        object.__setattr__(self, "positions", np.asarray(self.positions, dtype=np.float64))
        object.__setattr__(self, "_slerp", Slerp(t, _rot_from_wxyz(self.quaternions)))

    def sample(self, t: float) -> tuple[np.ndarray, np.ndarray, Rotation, np.ndarray]:
        """Position, linear velocity, rotation and angular velocity at ``t``."""
        ts = self.times
        tc = float(np.clip(t, ts[0], ts[-1]))
        p = np.array([np.interp(tc, ts, self.positions[:, j]) for j in range(3)])
        rot = self._slerp([tc])[0]
        if t >= ts[-1] or t < ts[0]:
            return p, np.zeros(3), rot, np.zeros(3)
        i = int(np.clip(np.searchsorted(ts, tc, side="right") - 1, 0, len(ts) - 2))
        h = ts[i + 1] - ts[i]
        v = (self.positions[i + 1] - self.positions[i]) / h
        r01 = self._slerp([ts[i], ts[i + 1]])
        w = (r01[1] * r01[0].inv()).as_rotvec() / h
        return p, v, rot, w


@dataclass(frozen=True, eq=False)
class PerceivedSphere:
    """One perceived obstacle (``key`` identifies it across perception updates)."""

    center: np.ndarray
    radius_m: float
    velocity: np.ndarray
    key: int


@dataclass(eq=False)
class PlanRequest:
    """What a policy sees when it is asked for a (new) reference."""

    t: float
    reason: str
    position: np.ndarray
    quaternion: np.ndarray
    velocity: np.ndarray
    goal_position: np.ndarray
    goal_quaternion: np.ndarray
    goal_approach: np.ndarray
    deadline_s: float
    tempo: float
    obstacles: tuple[PerceivedSphere, ...]
    cfg: ClosedLoopConfig

    def hand_spheres(self, predictive: bool = True) -> Optional[np.ndarray]:
        """Obstacles grown by the hand radius, ``(J, 4)`` rows ``[cx, cy, cz, r]``.

        With ``predictive`` (default) each sphere also covers its motion over
        the next ``velocity_lookahead_s``: the centre moves half-way along the
        predicted displacement and the radius grows by the other half.
        """
        if not self.obstacles:
            return None
        c = self.cfg
        tau = c.velocity_lookahead_s if predictive else 0.0
        rows = []
        for o in self.obstacles:
            half = 0.5 * tau * np.asarray(o.velocity, dtype=np.float64)
            grow = c.hand_radius_m + float(np.linalg.norm(half))
            rows.append([*(o.center + half), o.radius_m + grow])
        return np.array(rows)

    def hand_esdf(self, predictive: bool = True) -> Optional[SphereESDF]:
        s = self.hand_spheres(predictive)
        return None if s is None else SphereESDF(s)

    def arm_esdf(self, predictive: bool = True) -> Optional[SphereESDF]:
        """Field for arm-proxy checks: the same spheres without the hand radius."""
        s = self.hand_spheres(predictive)
        if s is None:
            return None
        s = s.copy()
        s[:, 3] -= self.cfg.hand_radius_m
        return SphereESDF(s)


def perceive(
    obstacles: Sequence[SphereObstacle], t: float, rng: np.random.Generator, noise_m: float
) -> tuple[PerceivedSphere, ...]:
    """Noisy centre estimates of active obstacles (radius and velocity exact)."""
    out = []
    for key, o in enumerate(obstacles):
        if o.active(t):
            c = o.center_at(t) + rng.normal(0.0, noise_m, size=3)
            out.append(PerceivedSphere(c, float(o.radius_m), o.velocity.copy(), key))
    return tuple(out)


def _quintic_progress(tau: np.ndarray, sd0: float) -> tuple[np.ndarray, np.ndarray]:
    """Quintic ``s(tau)`` with ``s(0)=0, s'(0)=sd0, s''(0)=0`` and rest at ``s(1)=1``.

    ``sd0`` is reduced until the profile is monotone (no backward motion).
    """
    sd = float(max(0.0, sd0))
    a = np.array([[1.0, 1.0, 1.0], [3.0, 4.0, 5.0], [6.0, 12.0, 20.0]])
    while True:
        c3, c4, c5 = np.linalg.solve(a, np.array([1.0 - sd, -sd, 0.0]))
        ds = sd + 3 * c3 * tau**2 + 4 * c4 * tau**3 + 5 * c5 * tau**4
        if ds.min() >= -1e-9 or sd <= 1e-6:
            break
        sd *= 0.8
    s = sd * tau + c3 * tau**3 + c4 * tau**4 + c5 * tau**5
    return np.clip(s, 0.0, 1.0), np.maximum(ds, 0.0)


def time_scale_path(
    positions: np.ndarray,
    quaternions: np.ndarray,
    t0: float,
    deadline_s: float,
    cfg: ClosedLoopConfig,
    *,
    velocity: Optional[np.ndarray] = None,
    min_duration_s: float = 0.25,
) -> Reference:
    """Shared quintic (minimum-jerk) time scaling of a geometric pose path.

    The progress profile starts at the current speed along the path
    (``velocity`` projected on the first segment, so a re-plan does not
    restart from rest) and ends at rest. The duration is the time left until
    ``deadline_s``, stretched only when the peak speed (or angular speed)
    would exceed 90% of the tracker bounds. Every policy that emits a
    geometric path uses this rule.
    """
    p = np.asarray(positions, dtype=np.float64)
    q = np.asarray(quaternions, dtype=np.float64)
    length = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
    rots = _rot_from_wxyz(q)
    ang = float(np.linalg.norm((rots[1:] * rots[:-1].inv()).as_rotvec(), axis=1).sum())
    v0 = 0.0
    if velocity is not None and length > 1e-9:
        k = min(len(p) - 1, max(1, int(np.searchsorted(arc_progress(p) * length, 0.01))))
        d0 = p[k] - p[0]
        nd = float(np.linalg.norm(d0))
        if nd > 1e-12:
            v0 = max(0.0, float(np.asarray(velocity, dtype=np.float64) @ d0) / nd)
    dur = max(deadline_s - t0, min_duration_s, 1.875 * ang / (0.9 * cfg.w_max))
    tau = np.linspace(0.0, 1.0, 201)
    for _ in range(40):
        sd0 = min(v0 * dur / length, 2.0) if length > 1e-9 else 0.0
        s_fine, ds_fine = _quintic_progress(tau, sd0)
        if length * float(ds_fine.max()) / dur <= 0.9 * cfg.v_max:
            break
        dur *= 1.1
    n = max(8, int(math.ceil(dur / 0.02)) + 1)
    tau = np.linspace(0.0, 1.0, n)
    s, _ = _quintic_progress(tau, sd0)
    u = arc_progress(p) if length > 1e-9 else np.linspace(0.0, 1.0, len(p))
    keep = np.r_[True, np.diff(u) > 1e-12]
    pk, uk, rk = p[keep], u[keep], rots[keep]
    if len(uk) >= 2:
        pos = np.stack([np.interp(s, uk, pk[:, j]) for j in range(3)], axis=1)
        quat = _wxyz(Slerp(uk, rk)(s))
    else:
        pos = np.repeat(p[:1], n, axis=0)
        quat = np.repeat(q[:1], n, axis=0)
    return Reference(t0 + tau * dur, pos, quat)


# ---------------------------------------------------------------------------
# policies


class Policy:
    """Interface of a closed-loop policy."""

    name = "policy"

    def reset(self, episode: EpisodeSpec) -> None:
        raise NotImplementedError

    def plan(self, request: PlanRequest) -> Optional[Reference]:
        """Return a new reference, or ``None`` to keep the current one."""
        raise NotImplementedError

    def wants_replan(self, t: float) -> bool:
        return False

    def info(self) -> dict:
        return {}


def _remaining_from(
    path: np.ndarray, quats: np.ndarray, position: np.ndarray, last_index: int
) -> tuple[np.ndarray, np.ndarray, int]:
    """Current position followed by the part of ``path`` ahead of its projection."""
    lo = max(0, min(last_index, len(path) - 1))
    d = np.linalg.norm(path[lo:] - position, axis=1)
    k = lo + int(np.argmin(d))
    rest_p, rest_q = path[k + 1 :], quats[k + 1 :]
    if len(rest_p) == 0:
        rest_p, rest_q = path[-1:], quats[-1:]
    return np.vstack([position, rest_p]), np.vstack([quats[k : k + 1], rest_q]), k


def _path_is_clear(path: np.ndarray, request: PlanRequest) -> bool:
    esdf = request.hand_esdf()
    if esdf is None:
        return True
    return path_clearance(path, esdf) >= request.cfg.planning_margin_m - 1e-3


def _identity_quats(n: int) -> np.ndarray:
    return np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (int(n), 1))


DEFAULT_BENCHMARK_TEMPLATES: tuple[str, ...] = (
    "over",
    "left",
    "right",
    "under",
    "over_left",
    "over_right",
)


class DHBXRStackPolicy(Policy):
    """Retrieve, retarget, detour, arm-proxy screen, top-K select, re-plan.

    Args:
        library: Skill demonstrations stored in the motion database.
        cfg: Shared configuration.
        top_k: Size of the homotopy-diverse handoff.
        detour_templates: Template names for :func:`propose_detour_candidates`.
    """

    name = "dhb_xr_stack"

    def __init__(
        self,
        library: Sequence[SkillDemo],
        cfg: ClosedLoopConfig = ClosedLoopConfig(),
        *,
        top_k: int = 4,
        detour_templates: Sequence[str] = DEFAULT_BENCHMARK_TEMPLATES,
    ):
        self.cfg = cfg
        self.top_k = int(top_k)
        self.templates = tuple(detour_templates)
        self.arm = cfg.arm_model()
        # Retrieval key: linear (path-shape) DHB-DR invariants at a coarse
        # arc-length spacing, ranked with the roll-invariant metric. The
        # angular channel is left out of the key (constant orientation) because
        # stretches with zero angular rate leave its frame gauge undefined.
        self.db = MotionDatabase(retrieval_metric="roll_invariant")
        self._skills: dict[str, dict[str, Any]] = {}
        m = cfg.path_samples
        mr = cfg.retrieval_samples
        for demo in library:
            key_p, _, _ = smooth_and_resample_by_arclength(
                demo.positions, demo.quaternions, num_samples=mr, window=cfg.retrieval_window
            )
            self.db.add(key_p, _identity_quats(mr), metadata={"skill": demo.name})
            pos_m, quat_m = resample_pose_path(demo.positions, demo.quaternions, m)
            enc = encode_dhb_dr(
                pos_m,
                quat_m,
                method=EncodingMethod.POSITION,
                use_default_initial_frames=False,
                dhb_method=DHBMethod.DOUBLE_REFLECTION,
            )
            r0 = _rot_from_wxyz(quat_m[0]).as_matrix()
            self._skills[demo.name] = {
                "lin": enc["linear_motion_invariants"],
                "ang": enc["angular_motion_invariants"],
                # Linear frame in the start-pose frame, so decoding at a new
                # start pose is a rigid move of the demo.
                "lin_frame_local": r0.T @ enc["linear_frame_initial"][:3, :3],
                # The angular frame is body-relative and is reused as is.
                "ang_frame": enc["angular_frame_initial"][:3, :3],
            }
        self.reset_state()

    def reset_state(self) -> None:
        self.episode: Optional[EpisodeSpec] = None
        self.retrieved: Optional[str] = None
        self.nominal_p: Optional[np.ndarray] = None
        self.nominal_q: Optional[np.ndarray] = None
        self.current_p: Optional[np.ndarray] = None
        self.current_q: Optional[np.ndarray] = None
        self.progress_index = 0
        self.handoff_sizes: list[int] = []
        self.fallbacks = 0
        self.escapes = 0
        self.endpoint_bend_converged: Optional[bool] = None

    def reset(self, episode: EpisodeSpec) -> None:
        self.reset_state()
        self.episode = episode

    def retrieve(self, query_positions: np.ndarray, query_quaternions: np.ndarray) -> str:
        """Top-1 skill for a raw observed trajectory (any speed, pose and sampling)."""
        mr = self.cfg.retrieval_samples
        qp, _, _ = smooth_and_resample_by_arclength(
            query_positions, query_quaternions, num_samples=mr, window=self.cfg.retrieval_window
        )
        best = self.db.retrieve(qp, _identity_quats(mr), k=1)[0]
        return str(best[1]["skill"])

    def retarget(
        self,
        skill: str,
        start_position: np.ndarray,
        start_quaternion: np.ndarray,
        goal_position: np.ndarray,
        goal_quaternion: np.ndarray,
        goal_approach: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Decode ``skill`` at the start pose and retarget it to the goal pose.

        Positions: DHB-DR decode, then :func:`bend_to_clearance` (no obstacle
        term) pins the goal position and approach direction in the endpoint
        nullspace of the linear invariants. Orientation: the decoded angular
        profile with its residual to the goal rotation blended in along
        progress.
        """
        data = self._skills[skill]
        p0 = np.asarray(start_position, dtype=np.float64)
        q0 = np.asarray(start_quaternion, dtype=np.float64)
        lin_frame = _rot_from_wxyz(q0).as_matrix() @ data["lin_frame_local"]
        dec = decode_dhb_dr(
            data["lin"],
            data["ang"],
            {"position": p0, "quaternion": q0},
            method=EncodingMethod.POSITION,
            dhb_method=DHBMethod.DOUBLE_REFLECTION,
            drop_padded=False,
            initial_linear_frame=lin_frame,
            initial_angular_frame=data["ang_frame"],
        )
        bend = bend_to_clearance(
            data["lin"][:-1],
            p0,
            lin_frame,
            esdf=None,
            goal_position=goal_position,
            goal_tangent=goal_approach,
            backend="numpy",
        )
        pos = bend.positions
        self.endpoint_bend_converged = bool(bend.endpoint_error_m < 1e-3)
        u = smootherstep(arc_progress(pos))
        if not self.endpoint_bend_converged:
            pos = pos + u[:, None] * (np.asarray(goal_position) - pos[-1])
        rots = _rot_from_wxyz(np.asarray(dec["quaternions"])[: len(pos)])
        err = (_rot_from_wxyz(goal_quaternion) * rots[-1].inv()).as_rotvec()
        corr = Rotation.from_rotvec(u[:, None] * err[None, :])
        return pos, _wxyz(corr * rots)

    def avoid(self, path: np.ndarray, quats: np.ndarray, request: PlanRequest) -> np.ndarray:
        """Detour templates + arm proxy + homotopy-diverse top-K; first ranked is executed.

        Detour templates need a clear start sample. When the hand is already
        inside the inflated margin (a pop-up or approaching obstacle), the path
        first steps out along the field gradient and the detour is planned
        from there.
        """
        esdf = request.hand_esdf()
        margin = self.cfg.planning_margin_m
        if esdf is None or path_clearance(path, esdf) >= margin - 1e-3:
            return path
        phi, grad = esdf(path)
        if phi[0] >= margin and phi[1] >= margin:
            return self._detour(path, quats, request)
        self.escapes += 1
        later = np.flatnonzero(phi[1:] >= margin) + 1
        j = int(later[0]) if len(later) else len(path) - 1
        escape = path[0] + grad[0] * max(0.02, margin + 0.01 - phi[0])
        sub_p, sub_q = resample_pose_path(
            np.vstack([escape, path[j:]]), np.vstack([quats[:1], quats[j:]]), len(path)
        )
        return np.vstack([path[:1], self._detour(sub_p, sub_q, request)])

    def _detour(self, path: np.ndarray, quats: np.ndarray, request: PlanRequest) -> np.ndarray:
        # Predictive spheres first; if they swallow the goal (no candidate),
        # fall back to the current obstacle positions.
        for predictive in (True, False):
            out = self._detour_once(path, quats, request, predictive)
            if out is not None:
                return out
        self.fallbacks += 1
        return path

    def _detour_once(
        self, path: np.ndarray, quats: np.ndarray, request: PlanRequest, predictive: bool
    ) -> Optional[np.ndarray]:
        esdf = request.hand_esdf(predictive)
        assert esdf is not None
        margin = self.cfg.planning_margin_m
        if path_clearance(path, esdf) >= margin - 1e-3:
            return path
        try:
            cands = propose_detour_candidates(
                path,
                esdf,
                templates=self.templates,
                quaternions_wxyz=quats,
                goal_position=request.goal_position,
                safety_margin_m=margin,
                max_amplitude_m=0.35,
                id_prefix="d",
            )
        except DetourError:
            cands = []
        arm_esdf = request.arm_esdf(predictive)
        assert arm_esdf is not None
        cands = [self._with_arm(c, arm_esdf, margin) for c in cands]
        top = []
        if cands:
            top = select_homotopy_diverse_top_k(
                cands,
                k=self.top_k,
                min_hand_clearance_m=margin - 1e-3,
                min_arm_clearance_m=0.0,
                require_reach=True,
            )
            if not top:
                top = select_homotopy_diverse_top_k(
                    cands, k=self.top_k, min_hand_clearance_m=margin - 1e-3
                )
        self.handoff_sizes.append(len(top))
        if top:
            # Stand-in for the downstream certifier: execute the best-ranked candidate.
            return top[0].positions
        return None

    def _with_arm(self, cand: Any, arm_esdf: SphereESDF, margin: float) -> Any:
        """Attach the arm-proxy summary and add its term to the candidate score.

        Same weighting as :func:`score_hand_path` (arm margin 0); the arm is
        checked against the obstacles without the hand radius.
        """
        res = evaluate_arm_proxy(cand.positions, arm_esdf, self.arm)
        score = cand.score
        if not res.reach_ok:
            score = math.inf
        elif math.isfinite(score):
            score += 100.0 * max(0.0, -res.min_clearance_m) / max(margin, 1e-3)
        return dataclasses.replace(cand, arm_proxy=res.summary(), score=float(score))

    def plan(self, request: PlanRequest) -> Optional[Reference]:
        cfg = self.cfg
        if self.nominal_p is None or self.nominal_q is None:
            ep = self.episode
            assert ep is not None, "reset() must be called first"
            self.retrieved = self.retrieve(ep.query_positions, ep.query_quaternions)
            self.nominal_p, self.nominal_q = self.retarget(
                self.retrieved,
                request.position,
                request.quaternion,
                request.goal_position,
                request.goal_quaternion,
                request.goal_approach,
            )
            base_p, base_q = self.nominal_p, self.nominal_q
        else:
            assert self.current_p is not None and self.current_q is not None
            rest, _, _ = _remaining_from(
                self.current_p, self.current_q, request.position, self.progress_index
            )
            if _path_is_clear(rest, request):
                return None
            base_p, base_q, k = _remaining_from(
                self.nominal_p, self.nominal_q, request.position, self.progress_index
            )
            self.progress_index = k
            base_q[0] = request.quaternion
            if len(base_p) < 4:
                base_p = np.vstack([request.position, request.goal_position])
                base_q = np.vstack([request.quaternion, request.goal_quaternion])
            base_p, base_q = resample_pose_path(base_p, base_q, cfg.path_samples)
        path = self.avoid(base_p, base_q, request)
        if len(path) != len(base_q):
            base_q = np.vstack([base_q[:1], resample_pose_path(base_p, base_q, len(path) - 1)[1]])
        self.current_p, self.current_q = path, base_q
        return time_scale_path(
            path, base_q, request.t, request.deadline_s, cfg, velocity=request.velocity
        )

    def info(self) -> dict:
        ep = self.episode
        return {
            "retrieved_skill": self.retrieved,
            "retrieval_correct": None if ep is None else self.retrieved == ep.skill,
            "handoff_sizes": list(self.handoff_sizes),
            "avoid_fallbacks": int(self.fallbacks),
            "escapes": int(self.escapes),
            "endpoint_bend_converged": self.endpoint_bend_converged,
        }


class SplineBaselinePolicy(Policy):
    """Clamped cubic spline through a pre-goal approach point, with clearance via points.

    The spline starts at the current position with the current velocity
    direction (when moving), passes ``approach_m`` before the goal along the
    task's approach axis and arrives along it. Orientation is a SLERP from the
    current to the goal rotation. For each blocking sphere a via point is
    placed at ``radius + margin + extra`` from the centre (each ``extra`` in
    ``via_extra_m``) in one of several push directions (away from the path,
    the path's local normal and binormal, world up and down); the shortest
    clear spline wins, and up to ``max_via_points`` via points are added.

    ``arm_aware=True`` is an ablation (``spline_arm_proxy``): via-point
    directions whose spline fails the same analytical arm proxy the DHB-XR
    stack uses are ranked after those that pass it.
    """

    name = "spline_baseline"

    def __init__(
        self,
        cfg: ClosedLoopConfig = ClosedLoopConfig(),
        *,
        approach_m: float = 0.06,
        via_extra_m: Sequence[float] = (0.015, 0.04, 0.08),
        max_via_points: int = 6,
        arm_aware: bool = False,
    ):
        self.cfg = cfg
        self.arm_aware = bool(arm_aware)
        self.arm = cfg.arm_model()
        if self.arm_aware:
            self.name = "spline_arm_proxy"
        self.approach_m = float(approach_m)
        self.via_extra_m = tuple(float(x) for x in via_extra_m)
        self.max_via_points = int(max_via_points)
        self.reset_state()

    def reset_state(self) -> None:
        self.current_p: Optional[np.ndarray] = None
        self.current_q: Optional[np.ndarray] = None
        self.via_failures = 0

    def reset(self, episode: EpisodeSpec) -> None:
        self.reset_state()

    def _spline(
        self, pts: np.ndarray, v0: np.ndarray, approach: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        seg = np.maximum(np.linalg.norm(np.diff(pts, axis=0), axis=1), 1e-6)
        knots = np.r_[0.0, np.cumsum(seg)]
        total = knots[-1]
        speed = float(np.linalg.norm(v0))
        scale = min(total, 0.3)
        d0: Any = (1, v0 / speed * scale) if speed > 0.05 else (2, np.zeros(3))
        cs = CubicSpline(knots, pts, bc_type=(d0, (1, approach * scale)))
        s = np.linspace(0.0, total, self.cfg.path_samples)
        out = cs(s)
        out[0], out[-1] = pts[0], pts[-1]
        return out, knots / total

    def plan_path(self, request: PlanRequest) -> np.ndarray:
        """Geometric hand path for ``request`` (spline plus clearance via points)."""
        margin = self.cfg.planning_margin_m
        start = np.asarray(request.position, dtype=np.float64)
        goal = np.asarray(request.goal_position, dtype=np.float64)
        appr = np.asarray(request.goal_approach, dtype=np.float64)
        pre = goal - self.approach_m * appr
        if np.linalg.norm(start - goal) < 1.2 * self.approach_m or (pre - start) @ appr <= 0:
            pts = np.vstack([start, goal])
        else:
            pts = np.vstack([start, pre, goal])
        path, kfrac = self._spline(pts, request.velocity, appr)
        spheres = request.hand_spheres()
        if spheres is None:
            return path
        esdf = SphereESDF(spheres)
        arm_esdf = request.arm_esdf() if self.arm_aware else None
        phi0, grad0 = esdf(start[None, :])
        if phi0[0] < margin:
            # Same escape rule as the DHB-XR stack: step out along the field
            # gradient first, then plan from there.
            escape = start + grad0[0] * max(0.02, margin + 0.01 - float(phi0[0]))
            pts = np.vstack([start, escape, pts[1:]])
            path, kfrac = self._spline(pts, request.velocity, appr)
        up = np.array([0.0, 0.0, 1.0])
        for _ in range(self.max_via_points):
            phi, _ = esdf(path)
            if phi.min() >= margin - 1e-3:
                return path
            k = int(np.argmin(phi))
            j = int(np.argmin(np.linalg.norm(path[k] - spheres[:, :3], axis=1) - spheres[:, 3]))
            c, r = spheres[j, :3], spheres[j, 3]
            t = path[min(k + 1, len(path) - 1)] - path[max(k - 1, 0)]
            t = t / max(float(np.linalg.norm(t)), 1e-9)
            away = path[k] - c
            away = away - (away @ t) * t
            dirs = []
            if np.linalg.norm(away) > 1e-6:
                dirs.append(away / np.linalg.norm(away))
            b = np.cross(t, up)
            if np.linalg.norm(b) < 1e-6:
                b = np.cross(t, np.array([1.0, 0.0, 0.0]))
            b = b / np.linalg.norm(b)
            n = np.cross(b, t)
            dirs += [up, -up, b, -b, n, -n]
            u_k = k / (len(path) - 1)
            lo_ins = 2 if phi0[0] < margin else 1
            ins = int(np.clip(np.searchsorted(kfrac, u_k), lo_ins, len(pts) - 1))
            best = None
            for d, extra in ((d, e) for d in dirs for e in self.via_extra_m):
                via = c + d * (r + margin + extra)
                trial_pts = np.vstack([pts[:ins], via, pts[ins:]])
                trial, tk = self._spline(trial_pts, request.velocity, appr)
                clear = float(esdf(trial)[0].min())
                length = float(np.linalg.norm(np.diff(trial, axis=0), axis=1).sum())
                arm_bad = False
                if arm_esdf is not None:
                    arm_bad = not evaluate_arm_proxy(trial, arm_esdf, self.arm).collision_free
                key = (clear < margin - 1e-3, arm_bad, -min(clear, margin), length)
                if best is None or key < best[0]:
                    best = (key, trial_pts, trial, tk)
            assert best is not None
            pts, path, kfrac = best[1], best[2], best[3]
        if float(esdf(path)[0].min()) < margin - 1e-3:
            self.via_failures += 1
        return path

    def plan(self, request: PlanRequest) -> Optional[Reference]:
        if self.current_p is not None and self.current_q is not None:
            rest, _, _ = _remaining_from(self.current_p, self.current_q, request.position, 0)
            if _path_is_clear(rest, request):
                return None
        path = self.plan_path(request)
        r_ends = _rot_from_wxyz(np.vstack([request.quaternion, request.goal_quaternion]))
        quats = _wxyz(Slerp([0.0, 1.0], r_ends)(arc_progress(path)))
        self.current_p, self.current_q = path, quats
        return time_scale_path(
            path, quats, request.t, request.deadline_s, self.cfg, velocity=request.velocity
        )

    def info(self) -> dict:
        return {"via_failures": int(self.via_failures)}


class ActionChunkBaselinePolicy(Policy):
    """Nearest-neighbour relative action chunks from the true skill's demonstration.

    The demo is expressed in its goal (object) frame. At every chunk boundary
    the current hand pose, mapped into the task's goal frame, is matched to
    the nearest demo sample (the phase never moves back more than
    ``phase_backtrack`` samples). The chunk is the demo's next
    ``chunk_horizon_s`` (scaled by tempo) as relative pose deltas applied to
    the current pose, plus a linearly ramped correction toward the matched
    demo state so the chunk sequence converges to the goal. A potential-field
    layer pushes chunk waypoints out of the inflated obstacles. The chunk is
    regenerated every ``chunk_period_s`` and immediately on an obstacle change.
    """

    name = "action_chunk_baseline"

    def __init__(
        self,
        library: Sequence[SkillDemo],
        cfg: ClosedLoopConfig = ClosedLoopConfig(),
        *,
        chunk_period_s: float = 0.2,
        chunk_horizon_s: float = 0.32,
        phase_backtrack: int = 5,
        repulsion_range_m: float = 0.06,
        repulsion_gain: float = 1.0,
        slide_gain: float = 1.0,
    ):
        self.cfg = cfg
        self.slide_gain = float(slide_gain)
        self.demos = {d.name: d for d in library}
        self.chunk_period_s = float(chunk_period_s)
        self.chunk_horizon_s = float(chunk_horizon_s)
        self.phase_backtrack = int(phase_backtrack)
        self.repulsion_range_m = float(repulsion_range_m)
        self.repulsion_gain = float(repulsion_gain)

    def reset(self, episode: EpisodeSpec) -> None:
        demo = self.demos[episode.skill]  # oracle skill identity
        g, rg = _skill_goal(demo)
        self.rel_p = rg.inv().apply(demo.positions - g)
        self.rel_r = rg.inv() * _rot_from_wxyz(demo.quaternions)
        self.rel_slerp = Slerp(np.arange(len(self.rel_p), dtype=np.float64), self.rel_r)
        self.demo_dt = float(demo.times[1] - demo.times[0])
        self.phase = 0
        self.next_boundary = 0.0
        self.goal_rot = _rot_from_wxyz(episode.goal_quaternion)
        self.goal_p = np.asarray(episode.goal_position, dtype=np.float64)

    def wants_replan(self, t: float) -> bool:
        return t >= self.next_boundary - 1e-9

    def _repel(self, pts: np.ndarray, request: PlanRequest) -> np.ndarray:
        esdf = request.hand_esdf()
        if esdf is None:
            return pts
        reach = self.cfg.planning_margin_m + self.repulsion_range_m
        out = pts.copy()
        for _ in range(3):
            phi, grad = esdf(out)
            push = np.clip(reach - phi, 0.0, None) * self.repulsion_gain
            # Slide around the obstacle: the goal direction projected on the
            # obstacle's tangent plane, so the field does not stall head-on.
            to_goal = self.goal_p - out
            tang = to_goal - np.sum(to_goal * grad, axis=1)[:, None] * grad
            tang /= np.maximum(np.linalg.norm(tang, axis=1), 1e-9)[:, None]
            out = out + push[:, None] * (grad + self.slide_gain * tang)
        return out

    def plan(self, request: PlanRequest) -> Optional[Reference]:
        cfg = self.cfg
        x = self.goal_rot.inv().apply(request.position - self.goal_p)
        rx = self.goal_rot.inv() * _rot_from_wxyz(request.quaternion)
        lo = max(0, self.phase - self.phase_backtrack)
        dp = np.linalg.norm(self.rel_p[lo:] - x, axis=1)
        da = np.linalg.norm((self.rel_r[lo:].inv() * rx).as_rotvec(), axis=1)
        k = lo + int(np.argmin(dp + 0.05 * da))
        self.phase = k
        n_steps = max(2, int(round(self.chunk_horizon_s / cfg.dt)))
        last = len(self.rel_p) - 1
        idx_f = np.minimum(
            k + np.arange(1, n_steps + 1) * cfg.dt * request.tempo / self.demo_dt, last
        )
        grid = np.arange(len(self.rel_p))
        rel_p = np.stack([np.interp(idx_f, grid, self.rel_p[:, i]) for i in range(3)], axis=1)
        rel_r = self.rel_slerp(idx_f)
        ramp = np.arange(1, n_steps + 1) / n_steps
        # Relative deltas in the goal frame plus a ramped correction toward the demo.
        target_rel = x + (rel_p - self.rel_p[k]) + ramp[:, None] * (self.rel_p[k] - x)
        pts = self._repel(self.goal_p + self.goal_rot.apply(target_rel), request)
        r_cur = rx * (self.rel_r[k].inv() * rel_r)
        rot_err = (rel_r * r_cur.inv()).as_rotvec()
        r_tgt = Rotation.from_rotvec(ramp[:, None] * rot_err) * r_cur
        times = request.t + np.arange(0, n_steps + 1) * cfg.dt
        pos = np.vstack([request.position, pts])
        quat = np.vstack([request.quaternion, _wxyz(self.goal_rot * r_tgt)])
        self.next_boundary = request.t + self.chunk_period_s
        return Reference(times, pos, quat)

    def info(self) -> dict:
        return {"final_phase": int(self.phase)}


# ---------------------------------------------------------------------------
# evaluation


def _segment_point_distance(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Distance from points ``c`` to segments ``a -> b`` (all broadcast, ``(..., 3)``)."""
    a, b, c = np.broadcast_arrays(a, b, c)
    ab = b - a
    denom = np.maximum(np.sum(ab * ab, axis=-1), 1e-18)
    s = np.clip(np.sum((c - a) * ab, axis=-1) / denom, 0.0, 1.0)
    return np.linalg.norm(a + s[..., None] * ab - c, axis=-1)


def arm_clearance_exact(
    wrist: np.ndarray,
    times: np.ndarray,
    obstacles: Sequence[SphereObstacle],
    model: ArmProxyModel,
    *,
    swivel_step_deg: float = 15.0,
) -> tuple[float, bool, np.ndarray]:
    """Best swivel sequence and its exact capsule-sphere clearance over time.

    The same redundancy resolver is applied to every policy: a dynamic program
    over swivel angles (-90..90 deg on a ``swivel_step_deg`` grid, at most one
    grid step between evaluated samples) that minimizes the number of
    colliding samples first, then the clearance deficit below 2 cm, then the
    swivel offset. Distances are exact for spheres (no sampling).

    Returns:
        ``(min_clearance_m, reach_ok, clearance_per_sample)``; clearance is
        ``+inf`` while no obstacle is active.
    """
    p = np.asarray(wrist, dtype=np.float64).reshape(-1, 3)
    ts = np.asarray(times, dtype=np.float64).reshape(-1)
    psi = np.deg2rad(np.arange(-90.0, 90.0 + 1e-9, swivel_step_deg))
    elbows, reach = elbow_positions(p, model, psi)  # (N, S, 3)
    n, s = elbows.shape[:2]
    table = np.full((n, s), np.inf)
    sh = model.shoulder[None, None, :]
    for o in obstacles:
        act = ts >= o.t_appear_s - 1e-12
        if not np.any(act):
            continue
        cen = (o.center + np.outer(np.maximum(0.0, ts - o.t_appear_s), o.velocity))[:, None, :]
        upper = _segment_point_distance(sh, elbows, cen) - model.upper_arm_radius_m
        fore = _segment_point_distance(elbows, p[:, None, :], cen) - model.forearm_radius_m
        clear = np.minimum(upper, fore) - o.radius_m
        clear[~act] = np.inf
        table = np.minimum(table, clear)
    finite = np.where(np.isfinite(table), table, 1.0)
    unary = 1e6 * (finite < 0.0) + 1e4 * np.maximum(0.0, 0.02 - finite) ** 2
    unary = unary + 1e-2 * psi[None, :] ** 2
    diff = np.abs(psi[None, :] - psi[:, None])
    trans = 0.1 * diff**2
    trans[diff > math.radians(swivel_step_deg) + 1e-9] = np.inf
    cost = unary[0].copy()
    back = np.zeros((n, s), dtype=np.int64)
    cols = np.arange(s)
    for k in range(1, n):
        tot = cost[:, None] + trans
        back[k] = np.argmin(tot, axis=0)
        cost = tot[back[k], cols] + unary[k]
    idx = np.empty(n, dtype=np.int64)
    idx[-1] = int(np.argmin(cost))
    for k in range(n - 1, 0, -1):
        idx[k - 1] = back[k, idx[k]]
    per = table[np.arange(n), idx]
    return float(per.min()), bool(reach.all()), per


def wilson_interval(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (95% by default)."""
    if n <= 0:
        return (0.0, 1.0)
    p = successes / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    lo = 0.0 if successes <= 0 else max(0.0, centre - half)
    hi = 1.0 if successes >= n else min(1.0, centre + half)
    return (lo, hi)


@dataclass
class EpisodeResult:
    """Metrics of one policy on one episode (JSON-safe via :meth:`to_dict`)."""

    policy: str
    scenario: str
    index: int
    seed: int
    skill: str
    tempo: float
    success: bool
    reached: bool
    hand_collision_free: bool
    arm_collision_free: bool
    reach_ok: bool
    min_hand_clearance_m: float
    min_arm_clearance_m: float
    final_position_error_mm: float
    final_orientation_error_deg: float
    approach_error_deg: float
    path_length_m: float
    n_replans: int
    n_obstacle_replans: int
    initial_plan_ms: float
    replan_latencies_ms: list = field(default_factory=list)
    info: dict = field(default_factory=dict)

    def to_dict(self, include_timing: bool = True) -> dict:
        """JSON-safe dict (infinite clearances become ``None``).

        ``include_timing=False`` drops the wall-clock fields, leaving only
        values that are deterministic for a given seed.
        """
        d = {k: getattr(self, k) for k in self.__dataclass_fields__}
        for k in ("min_hand_clearance_m", "min_arm_clearance_m"):
            if not math.isfinite(d[k]):
                d[k] = None
        if not include_timing:
            d.pop("initial_plan_ms")
            d.pop("replan_latencies_ms")
        return d


def run_episode(
    policy: Policy, episode: EpisodeSpec, cfg: ClosedLoopConfig = ClosedLoopConfig()
) -> EpisodeResult:
    """Simulate ``policy`` on ``episode`` in closed loop and score it."""
    rng = np.random.default_rng([episode.seed, SCENARIOS.index(episode.scenario), episode.index, 7])
    policy.reset(episode)
    p = np.asarray(episode.start_position, dtype=np.float64).copy()
    rot = _rot_from_wxyz(episode.start_quaternion)
    v = np.zeros(3)
    w = np.zeros(3)
    n_steps = int(round((episode.duration_s + cfg.settle_s) / cfg.dt))
    per_every = max(1, int(round(cfg.perception_period_s / cfg.dt)))
    seen = perceive(episode.obstacles, 0.0, rng, cfg.perception_noise_m)
    snapshot = {o.key: o.center.copy() for o in seen}

    def request(t: float, reason: str) -> PlanRequest:
        return PlanRequest(
            t=t,
            reason=reason,
            position=p.copy(),
            quaternion=_wxyz(rot),
            velocity=v.copy(),
            goal_position=np.asarray(episode.goal_position, dtype=np.float64),
            goal_quaternion=np.asarray(episode.goal_quaternion, dtype=np.float64),
            goal_approach=np.asarray(episode.goal_approach, dtype=np.float64),
            deadline_s=episode.duration_s,
            tempo=episode.tempo,
            obstacles=seen,
            cfg=cfg,
        )

    t0 = time.perf_counter()
    ref = policy.plan(request(0.0, "initial"))
    initial_ms = (time.perf_counter() - t0) * 1e3
    if ref is None:
        raise RuntimeError(f"{policy.name} returned no initial plan")
    n_replans = 0
    n_obstacle_replans = 0
    latencies: list[float] = []
    ts = np.arange(n_steps + 1) * cfg.dt
    ps = np.empty((n_steps + 1, 3))
    qs = np.empty((n_steps + 1, 4))
    ps[0], qs[0] = p, _wxyz(rot)
    alpha = cfg.dt / max(cfg.actuator_tau_s, cfg.dt)
    for k in range(n_steps):
        t = float(ts[k])
        reason = None
        if k > 0 and k % per_every == 0:
            seen = perceive(episode.obstacles, t, rng, cfg.perception_noise_m)
            now = {o.key: o.center for o in seen}
            if set(now) != set(snapshot) or any(
                np.linalg.norm(now[i] - snapshot[i]) > cfg.replan_shift_m for i in now
            ):
                reason = "obstacle"
        if reason is None and k > 0 and policy.wants_replan(t):
            reason = "chunk"
        if reason is not None:
            t0 = time.perf_counter()
            new = policy.plan(request(t, reason))
            elapsed_ms = (time.perf_counter() - t0) * 1e3
            if reason == "obstacle":
                snapshot = {o.key: o.center.copy() for o in seen}
            if new is not None:
                ref = new
                n_replans += 1
                n_obstacle_replans += int(reason == "obstacle")
                latencies.append(elapsed_ms)
        # Shared reactive tracker: PD + feedforward, speed and acceleration
        # bounds, first-order actuator lag.
        pr, vr, rr, wr = ref.sample(t + cfg.dt)
        v_cmd = vr + cfg.kp * (pr - p)
        sp = float(np.linalg.norm(v_cmd))
        if sp > cfg.v_max:
            v_cmd = v_cmd * (cfg.v_max / sp)
        dv = alpha * (v_cmd - v)
        dvn = float(np.linalg.norm(dv))
        if dvn > cfg.a_max * cfg.dt:
            dv = dv * (cfg.a_max * cfg.dt / dvn)
        v = v + dv
        p = p + v * cfg.dt
        w_cmd = wr + cfg.kr * (rr * rot.inv()).as_rotvec()
        wn = float(np.linalg.norm(w_cmd))
        if wn > cfg.w_max:
            w_cmd = w_cmd * (cfg.w_max / wn)
        w = w + alpha * (w_cmd - w)
        rot = Rotation.from_rotvec(w * cfg.dt) * rot
        ps[k + 1], qs[k + 1] = p, _wxyz(rot)

    hand_clear = math.inf
    for o in episode.obstacles:
        act = ts >= o.t_appear_s - 1e-12
        if not np.any(act):
            continue
        cen = o.center + np.outer(np.maximum(0.0, ts - o.t_appear_s), o.velocity)
        d = np.linalg.norm(ps - cen, axis=1) - o.radius_m - cfg.hand_radius_m
        hand_clear = min(hand_clear, float(d[act].min()))
    sl = slice(0, None, max(1, int(cfg.arm_eval_stride)))
    arm_clear, reach_ok, _ = arm_clearance_exact(
        ps[sl], ts[sl], episode.obstacles, cfg.arm_model(), swivel_step_deg=cfg.arm_swivel_step_deg
    )
    pos_err = float(np.linalg.norm(ps[-1] - episode.goal_position))
    ori_err = _angle_deg(qs[-1], episode.goal_quaternion)
    appr = _approach_direction(ps, 0.02)
    appr_err = float(np.degrees(np.arccos(np.clip(appr @ episode.goal_approach, -1.0, 1.0))))
    reached = pos_err <= cfg.pos_tol_m and ori_err <= cfg.ori_tol_deg
    return EpisodeResult(
        policy=policy.name,
        scenario=episode.scenario,
        index=episode.index,
        seed=episode.seed,
        skill=episode.skill,
        tempo=episode.tempo,
        success=bool(reached and hand_clear >= 0.0 and arm_clear >= 0.0 and reach_ok),
        reached=bool(reached),
        hand_collision_free=bool(hand_clear >= 0.0),
        arm_collision_free=bool(arm_clear >= 0.0),
        reach_ok=bool(reach_ok),
        min_hand_clearance_m=float(hand_clear),
        min_arm_clearance_m=float(arm_clear),
        final_position_error_mm=pos_err * 1e3,
        final_orientation_error_deg=ori_err,
        approach_error_deg=appr_err,
        path_length_m=float(np.linalg.norm(np.diff(ps, axis=0), axis=1).sum()),
        n_replans=int(n_replans),
        n_obstacle_replans=int(n_obstacle_replans),
        initial_plan_ms=float(initial_ms),
        replan_latencies_ms=[float(x) for x in latencies],
        info=policy.info(),
    )


def make_policies(
    library: Sequence[SkillDemo],
    cfg: ClosedLoopConfig = ClosedLoopConfig(),
    *,
    include_ablations: bool = False,
) -> list[Policy]:
    """The three compared policies (plus ablations), all sharing ``cfg``."""
    pols: list[Policy] = [
        DHBXRStackPolicy(library, cfg),
        SplineBaselinePolicy(cfg),
        ActionChunkBaselinePolicy(library, cfg),
    ]
    if include_ablations:
        pols.append(SplineBaselinePolicy(cfg, arm_aware=True))
    return pols


def _quantile(values: Sequence[float], q: float) -> Optional[float]:
    return float(np.quantile(np.asarray(values, dtype=np.float64), q)) if len(values) else None


def _policy_order(name: str) -> int:
    order = POLICY_NAMES + ABLATION_NAMES
    return order.index(name) if name in order else len(order)


def summarize(results: Sequence[EpisodeResult]) -> dict:
    """Per-policy metrics, overall and per scenario (JSON-safe)."""
    out: dict = {}
    for pol in sorted({r.policy for r in results}, key=_policy_order):
        rows = [r for r in results if r.policy == pol]
        groups = {"overall": rows}
        for sc in SCENARIOS:
            sub = [r for r in rows if r.scenario == sc]
            if sub:
                groups[sc] = sub
        out[pol] = {}
        for name, rs in groups.items():
            n = len(rs)
            k = sum(r.success for r in rs)
            hand = [r.min_hand_clearance_m for r in rs if math.isfinite(r.min_hand_clearance_m)]
            arm = [r.min_arm_clearance_m for r in rs if math.isfinite(r.min_arm_clearance_m)]
            lat = [x for r in rs for x in r.replan_latencies_ms]
            pos = [r.final_position_error_mm for r in rs]
            ori = [r.final_orientation_error_deg for r in rs]
            entry = {
                "episodes": n,
                "successes": k,
                "success_rate": k / n,
                "success_wilson95": list(wilson_interval(k, n)),
                "reached_rate": sum(r.reached for r in rs) / n,
                "hand_collision_free_rate": sum(r.hand_collision_free for r in rs) / n,
                "arm_collision_free_rate": sum(r.arm_collision_free for r in rs) / n,
                "reach_ok_rate": sum(r.reach_ok for r in rs) / n,
                "min_hand_clearance_m": min(hand) if hand else None,
                "median_min_hand_clearance_m": _quantile(hand, 0.5),
                "min_arm_clearance_m": min(arm) if arm else None,
                "median_min_arm_clearance_m": _quantile(arm, 0.5),
                "final_position_error_mm_median": _quantile(pos, 0.5),
                "final_position_error_mm_p95": _quantile(pos, 0.95),
                "final_orientation_error_deg_median": _quantile(ori, 0.5),
                "final_orientation_error_deg_p95": _quantile(ori, 0.95),
                "approach_error_deg_median": _quantile([r.approach_error_deg for r in rs], 0.5),
                "path_length_m_median": _quantile([r.path_length_m for r in rs], 0.5),
                "replans_per_episode": sum(r.n_replans for r in rs) / n,
                "obstacle_replans_per_episode": sum(r.n_obstacle_replans for r in rs) / n,
                "replan_latency_ms_median": _quantile(lat, 0.5),
                "replan_latency_ms_p95": _quantile(lat, 0.95),
                "initial_plan_ms_median": _quantile([r.initial_plan_ms for r in rs], 0.5),
                "initial_plan_ms_p95": _quantile([r.initial_plan_ms for r in rs], 0.95),
            }
            if pol == DHBXRStackPolicy.name:
                entry["retrieval_top1"] = sum(bool(r.info.get("retrieval_correct")) for r in rs) / n
            out[pol][name] = entry
    return out


def run_benchmark(
    episodes_per_scenario: int = 40,
    seed: int = 20261212,
    scenarios: Sequence[str] = SCENARIOS,
    cfg: ClosedLoopConfig = ClosedLoopConfig(),
    library: Optional[Sequence[SkillDemo]] = None,
    policies: Optional[Sequence[Policy]] = None,
    include_ablations: bool = False,
) -> tuple[list[EpisodeSpec], list[EpisodeResult]]:
    """Run every policy on the same episodes; return the specs and per-episode results."""
    lib = list(default_skill_library() if library is None else library)
    if policies is None:
        pols = make_policies(lib, cfg, include_ablations=include_ablations)
    else:
        pols = list(policies)
    specs = [
        make_episode(sc, i, seed, lib, cfg)
        for sc in scenarios
        for i in range(int(episodes_per_scenario))
    ]
    results = [run_episode(pol, ep, cfg) for ep in specs for pol in pols]
    return specs, results


__all__: Sequence[str] = [
    "ABLATION_NAMES",
    "DEFAULT_BENCHMARK_TEMPLATES",
    "POLICY_NAMES",
    "SCENARIOS",
    "SPEED_TEMPOS",
    "ActionChunkBaselinePolicy",
    "ClosedLoopConfig",
    "DHBXRStackPolicy",
    "EpisodeResult",
    "EpisodeSpec",
    "PerceivedSphere",
    "PlanRequest",
    "Policy",
    "Reference",
    "SkillDemo",
    "SphereObstacle",
    "SplineBaselinePolicy",
    "arc_progress",
    "arm_clearance_exact",
    "default_skill_library",
    "make_episode",
    "make_policies",
    "perceive",
    "resample_pose_path",
    "run_benchmark",
    "run_episode",
    "smootherstep",
    "summarize",
    "time_scale_path",
    "wilson_interval",
]
