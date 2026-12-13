"""Persistent matched FATROP retargeters with relational pose anchors.

This module isolates the representation question.  The ``dhb`` and
``cartesian`` variants share the same state, dynamics, anchor penalties,
boundary constraints, initialization, solver, and output contract.  They
differ only in whether the reusable OCP regularizes DHB invariants or sampled
Cartesian positions.  Intermediate orientation anchors currently use one
shared deterministic quaternion correction; the comparative claim is therefore
limited to linear-path representation until angular-state dynamics are added.

Optional persistent sphere obstacle slots (``max_obstacles``), primal warm
starts, and a capped-iteration real-time mode (``rti_iterations``) reuse the
same transcribed graph: moving, adding, or removing obstacles between requests
never rebuilds the OCP.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any, Literal, Optional, Sequence

import numpy as np

from dhb_xr.core import geometry as geom
from dhb_xr.core.types import DHBMethod, EncodingMethod
from dhb_xr.encoder.dhb_dr import encode_dhb_dr
from dhb_xr.optimization.fatrop_solver import (
    FatropTrajectoryGenerator,
    _boundary_adjusted_position_reference,
    _boundary_adjusted_quaternion_reference,
    _rollout_linear_frames,
)
from dhb_xr.primitives.sources import RelationalPoseAnchor

RegularizationMode = Literal["dhb", "cartesian"]

# Initial barrier parameter for warm-started solves, per regularization mode.
# Chosen on one CPU FATROP tracking scenario (see docs/release_validation.md);
# the Cartesian mode's large path weight needs a larger value.
DEFAULT_WARM_START_MU_INIT = {"dhb": 1.0e-6, "cartesian": 1.0e-2}


@dataclass(frozen=True)
class SphereObstacle:
    """A sphere the interior path samples must stay outside of.

    Attributes:
        center: Sphere center (3,) in the request's world frame.
        radius: Sphere radius in meters, finite and positive.
    """

    center: np.ndarray
    radius: float

    def __post_init__(self) -> None:
        center = np.asarray(self.center, dtype=np.float64).reshape(-1)
        if center.shape != (3,) or not np.all(np.isfinite(center)):
            raise ValueError("SphereObstacle.center must be a finite 3-vector")
        radius = float(self.radius)
        if not np.isfinite(radius) or radius <= 0.0:
            raise ValueError("SphereObstacle.radius must be finite and positive")
        center.setflags(write=False)
        object.__setattr__(self, "center", center)
        object.__setattr__(self, "radius", radius)


class PersistentRelationalFatropRetargeter:
    """Reuse one parameterized FATROP graph across relational retarget requests.

    The graph is built once with ``enable_relational_anchors=True`` and
    ``compile_repeated_solve=True``. The relational anchor parameters are what
    the compiled solve function exposes, so ``compile_repeated_solve=True``
    cannot be used without anchors (``FatropTrajectoryGenerator`` raises
    ``ValueError``).

    By default every ``generate`` call is a cold interior-point solve seeded
    with the boundary-adjusted reference (positions, frame columns, and
    controls). ``generate(warm_start=True)`` seeds the solve with the previous
    solution and a small initial barrier parameter instead, and
    ``rti_iterations`` additionally caps the iteration count for
    real-time-iteration style tracking updates. With FATROP the warm start is
    primal only in effect: the previous multipliers are passed but CasADi's
    FATROP interface does not consume them.

    With ``max_obstacles > 0`` the graph carries that many sphere obstacle
    slots whose centers, radii, and active flags are OCP parameters, so
    obstacles change between requests without a rebuild. Unused slots are
    parked as constant inactive constraints. A cold request with active
    obstacles first solves the obstacle-free problem on the same graph and
    warm starts the obstacle solve from it (initial barrier parameters from
    ``obstacle_seed_mu_inits``, tried in order), then falls back to a plain
    cold solve; ``solve_attempts`` in the result lists what ran. While any
    obstacle is active, step lengths are bounded and every interior sample
    clears the radius plus half the bound, which keeps the whole
    piecewise-linear path outside each sphere. The result reports the sample
    clearance and the exact piecewise-linear clearance, both measured to the
    obstacle's own radius (without ``obstacle_margin``).

    The angular invariants are not part of the OCP dynamics, so only the
    linear-path representation is solved, and the internal ``dt`` parameter
    is unused (paths carry no timing).
    """

    def __init__(
        self,
        reference_positions: np.ndarray,
        reference_quaternions_wxyz: np.ndarray,
        *,
        samples: int,
        regularization: RegularizationMode,
        use_fatrop: bool = True,
        invariant_weight: float = 1.0,
        cartesian_weight: float = 1.0e6,
        anchor_weight: float = 1.0e8,
        max_iters: int = 300,
        verbose: bool = False,
        max_obstacles: int = 0,
        obstacle_margin: float = 0.0,
        warm_start_mu_init: Optional[float] = None,
        obstacle_seed_mu_inits: Sequence[float] = (1.0e-3, 1.0e-1),
    ) -> None:
        positions = np.asarray(reference_positions, dtype=np.float64)
        quaternions = np.asarray(reference_quaternions_wxyz, dtype=np.float64)
        if positions.ndim != 2 or positions.shape[1:] != (3,) or len(positions) < 3:
            raise ValueError("reference_positions must have shape (N, 3), N >= 3")
        if quaternions.shape != (len(positions), 4):
            raise ValueError("reference_quaternions_wxyz must have shape (N, 4)")
        if regularization not in {"dhb", "cartesian"}:
            raise ValueError("regularization must be 'dhb' or 'cartesian'")
        if samples < 8:
            raise ValueError("samples must be at least eight")
        obstacle_margin = float(obstacle_margin)
        if not np.isfinite(obstacle_margin) or obstacle_margin < 0.0:
            raise ValueError("obstacle_margin must be finite and non-negative")
        self.obstacle_margin = obstacle_margin
        seeds = tuple(float(value) for value in obstacle_seed_mu_inits)
        if any(not np.isfinite(value) or value <= 0.0 for value in seeds):
            raise ValueError("obstacle_seed_mu_inits must be finite and positive")
        self.obstacle_seed_mu_inits = seeds
        self.reference_positions = positions.copy()
        self.reference_quaternions_wxyz = _continuous_quaternions(quaternions)
        self.samples = int(samples)
        self.regularization = regularization
        self.solve_count = 0
        started = perf_counter()
        self.generator = FatropTrajectoryGenerator(
            N=self.samples,
            use_fatrop=use_fatrop,
            w_invariants=invariant_weight if regularization == "dhb" else 0.0,
            w_path=cartesian_weight if regularization == "cartesian" else 0.0,
            w_anchor_position=anchor_weight,
            enable_relational_anchors=True,
            compile_repeated_solve=True,
            max_iters=max_iters,
            verbose=verbose,
            max_obstacles=max_obstacles,
            warm_start_mu_init=(
                DEFAULT_WARM_START_MU_INIT[regularization]
                if warm_start_mu_init is None
                else warm_start_mu_init
            ),
        )
        self.max_obstacles = self.generator.max_obstacles
        self.build_ms = (perf_counter() - started) * 1_000.0

    @property
    def source_id(self) -> str:
        solver = "fatrop" if self.generator.use_fatrop else "ipopt"
        return f"{self.regularization}-regularized:{solver}_relational"

    def generate(
        self,
        *,
        start_position: np.ndarray,
        start_quaternion_wxyz: np.ndarray,
        goal_position: np.ndarray,
        goal_quaternion_wxyz: np.ndarray,
        relational_anchors: Sequence[RelationalPoseAnchor],
        obstacles: Sequence[SphereObstacle] = (),
        warm_start: bool = False,
        rti_iterations: Optional[int] = None,
    ) -> dict[str, Any]:
        """Solve one request without rebuilding the OCP graph.

        Args:
            start_position, start_quaternion_wxyz: Start pose.
            goal_position, goal_quaternion_wxyz: Goal pose.
            relational_anchors: Ordered intermediate pose anchors.
            obstacles: Up to ``max_obstacles`` spheres. Each radius is inflated
                by ``obstacle_margin`` in the constraint. Unused slots are
                parked.
            warm_start: Seed the solve with the previous solution of this
                retargeter. Runs the cold strategy instead on the first call,
                and after it when the warm solve fails.
            rti_iterations: Cap the solver at this many iterations and warm
                start from the previous solution. Requires a previous solve.
                The result can be unconverged; check ``success``,
                ``solver_iterations``, and ``raw_endpoint_error_m``.

        Raises:
            ValueError: For more obstacles than slots, a start, goal, or
                relational anchor inside an inflated obstacle, a non-positive
                ``rti_iterations``, or ``rti_iterations`` without a previous
                solve.
        """

        start_position = np.asarray(start_position, dtype=np.float64)
        goal_position = np.asarray(goal_position, dtype=np.float64)
        start_quaternion = _unit_quaternion(start_quaternion_wxyz)
        goal_quaternion = _unit_quaternion(goal_quaternion_wxyz)
        anchors = tuple(relational_anchors)
        obstacles = tuple(obstacles)
        for obstacle in obstacles:
            if not isinstance(obstacle, SphereObstacle):
                raise TypeError("obstacles must be SphereObstacle instances")
        if len(obstacles) > self.max_obstacles:
            raise ValueError(
                f"{len(obstacles)} obstacles exceed the {self.max_obstacles} persistent "
                "slots; construct the retargeter with a larger max_obstacles"
            )
        inflated = [obstacle.radius + self.obstacle_margin for obstacle in obstacles]
        for obstacle, radius in zip(obstacles, inflated):
            for label, point in (("start", start_position), ("goal", goal_position)):
                if np.linalg.norm(point - obstacle.center) <= radius:
                    raise ValueError(
                        f"{label} position lies inside an obstacle inflated by the margin"
                    )
        for anchor in anchors:
            for obstacle, radius in zip(obstacles, inflated):
                if np.linalg.norm(anchor.position - obstacle.center) <= radius:
                    raise ValueError(
                        f"relational anchor '{anchor.relation_id}' lies inside an obstacle "
                        "inflated by the margin"
                    )
        if rti_iterations is not None:
            if (
                isinstance(rti_iterations, bool)
                or int(rti_iterations) != rti_iterations
                or int(rti_iterations) < 1
            ):
                raise ValueError("rti_iterations must be a positive integer")
            if self.generator._last_solution is None:
                raise ValueError("rti_iterations needs a previous solve to warm start from")
            rti_iterations = int(rti_iterations)
            warm_start = True
        phases = [anchor.phase for anchor in anchors]
        if phases != sorted(phases) or len(phases) != len(set(phases)):
            raise ValueError("relational anchor phases must be unique and increasing")

        start_pose = {"position": start_position, "quaternion": start_quaternion}
        goal_pose = {"position": goal_position, "quaternion": goal_quaternion}
        position_reference = _boundary_adjusted_position_reference(
            self.reference_positions,
            start_pose,
            goal_pose,
            self.samples,
        )
        quaternion_reference = _boundary_adjusted_quaternion_reference(
            self.reference_quaternions_wxyz,
            start_pose,
            goal_pose,
            self.samples,
        )
        position_initial = _push_out_of_obstacles(
            _anchored_position_guess(position_reference, anchors),
            obstacles,
            inflated,
            self.generator.obstacle_step_limit_scale if obstacles else 1.0,
        )
        quaternion_output = _anchored_quaternion_reference(quaternion_reference, anchors)
        anchor_positions, anchor_mask, anchor_indices = _anchor_grid(
            position_reference,
            anchors,
        )

        encoding = encode_dhb_dr(
            position_reference,
            quaternion_reference,
            init_pose=start_pose,
            method=EncodingMethod.POSITION,
            use_default_initial_frames=False,
            dhb_method=DHBMethod.DOUBLE_REFLECTION,
        )
        demo_lin = _resample_rows(encoding["linear_motion_invariants"], self.samples)
        demo_ang = _resample_rows(encoding["angular_motion_invariants"], self.samples)
        start_rot = encoding["linear_frame_initial"][:3, :3]
        frame_rollout = _rollout_linear_frames(encoding["linear_frame_initial"], demo_lin)
        rotation_initial = (
            np.concatenate([start_rot[None, :, :], frame_rollout[:-1]], axis=0)
            if len(frame_rollout)
            else np.repeat(start_rot[None, :, :], self.samples, axis=0)
        )
        if len(rotation_initial) < self.samples:
            rotation_initial = np.concatenate(
                [
                    rotation_initial,
                    np.repeat(
                        rotation_initial[-1][None, :, :],
                        self.samples - len(rotation_initial),
                        axis=0,
                    ),
                ],
                axis=0,
            )

        common = {
            "demo_lin_invariants": demo_lin,
            "demo_ang_invariants": demo_ang,
            "start_pos": start_position,
            "start_rot": start_rot,
            "goal_pos": goal_position,
            "goal_rot": rotation_initial[-1],
            "init_positions": position_initial,
            "init_rotations": rotation_initial,
            "position_reference": position_reference,
            "anchor_positions": anchor_positions,
            "anchor_mask": anchor_mask,
        }
        active_centers = np.array([obstacle.center for obstacle in obstacles]).reshape(-1, 3)
        active_radii = np.array(inflated, dtype=np.float64)
        empty = {"obstacle_centers": np.zeros((0, 3)), "obstacle_radii": np.zeros(0)}
        with_obstacles = {"obstacle_centers": active_centers, "obstacle_radii": active_radii}
        if not self.max_obstacles:
            empty = with_obstacles = {}

        attempts = []
        result = None
        cold = not warm_start or self.generator._last_solution is None
        if not cold:
            result = self.generator.generate(
                **common,
                **with_obstacles,
                warm_start=True,
                max_iter=rti_iterations,
            )
            label = "warm" if rti_iterations is None else f"rti({rti_iterations})"
            attempts.append(_attempt(label, None, result))
            # A failed full warm solve falls back to the cold strategy below.
            # Iteration-capped updates are returned as they are.
            cold = rti_iterations is None and not result["success"]
        if cold and obstacles:
            # A cold interior-point solve that starts with the reference path
            # cutting through an obstacle often stalls. Seed it instead with
            # the obstacle-free solution on the same graph, then switch the
            # obstacle slots on and warm start. Fall back to a plain cold solve.
            result = None
            for mu_init in self.obstacle_seed_mu_inits:
                seed = self.generator.generate(**common, **empty)
                result = self.generator.generate(
                    **common,
                    **with_obstacles,
                    warm_start=True,
                    warm_start_mu_init=mu_init,
                )
                attempts.append(_attempt(f"obstacle_free_seed(mu_init={mu_init:g})", seed, result))
                if result["success"]:
                    break
            if result is None or not result["success"]:
                result = self.generator.generate(**common, **with_obstacles)
                attempts.append(_attempt("cold", None, result))
        elif cold:
            result = self.generator.generate(**common, **with_obstacles)
            attempts.append(_attempt("cold", None, result))
        self.solve_count += 1
        raw_positions = np.asarray(result["positions"], dtype=np.float64)
        raw_endpoint_error = max(
            float(np.linalg.norm(raw_positions[0] - start_position)),
            float(np.linalg.norm(raw_positions[-1] - goal_position)),
        )
        positions = raw_positions.copy()
        positions[0] = start_position
        positions[-1] = goal_position
        quaternion_output[0] = start_quaternion
        quaternion_output[-1] = goal_quaternion
        anchor_errors = [
            float(np.linalg.norm(positions[index] - anchor.position))
            for index, anchor in zip(anchor_indices, anchors)
        ]
        return {
            "positions": positions,
            "quaternions": quaternion_output,
            "linear_invariants": result["linear_invariants"],
            "angular_invariants": result["angular_invariants"],
            "success": bool(result["success"]),
            "solver": "fatrop" if self.generator.use_fatrop else "ipopt",
            "regularization": self.regularization,
            "solve_time": float(sum(attempt["solve_time"] for attempt in attempts)),
            "final_solve_time": float(result["solve_time"]),
            "ocp_build_ms": self.build_ms,
            "ocp_build_count": 1,
            "ocp_solve_count": self.solve_count,
            "anchor_indices": anchor_indices,
            "anchor_position_errors_m": anchor_errors,
            "max_anchor_position_error_m": max(anchor_errors, default=0.0),
            "raw_endpoint_error_m": raw_endpoint_error,
            "solver_iterations": int(sum(attempt["iterations"] for attempt in attempts)),
            "final_solver_iterations": int(result["iterations"]),
            "solve_strategy": attempts[-1]["strategy"],
            "solve_attempts": attempts,
            "solver_status": result["solver_status"],
            "warm_started": bool(result["warm_started"]),
            "iteration_cap_reached": bool(result["iteration_cap_reached"]),
            "solver_converged": bool(result["solver_converged"]),
            "max_constraint_violation": float(result["max_constraint_violation"]),
            "objective": float(result["objective"]),
            "rti_iterations": rti_iterations,
            "obstacle_slot_count": self.max_obstacles,
            "active_obstacle_count": len(obstacles),
            "min_obstacle_clearance_m": _sample_clearance(raw_positions, obstacles),
            "min_segment_clearance_m": _segment_clearance(raw_positions, obstacles),
            "orientation_anchor_policy": "shared_piecewise_quaternion_residual",
            "comparison_scope": "linear_representation_only",
        }


def _attempt(strategy: str, seed: Optional[dict], result: dict) -> dict[str, Any]:
    """Summarize one solve strategy, including its obstacle-free seed solve."""

    seed_time = 0.0 if seed is None else float(seed["solve_time"])
    seed_iterations = 0 if seed is None else int(seed["iterations"])
    return {
        "strategy": strategy,
        "success": bool(result["success"]),
        "iterations": seed_iterations + int(result["iterations"]),
        "solve_time": seed_time + float(result["solve_time"]),
    }


def _push_out_of_obstacles(
    positions: np.ndarray,
    obstacles: Sequence[SphereObstacle],
    radii: Sequence[float],
    step_limit_scale: float = 1.0,
) -> np.ndarray:
    """Project interior initial-guess samples radially out of inflated spheres.

    The target distance adds half the step limit (``step_limit_scale`` times
    the longest guess step), matching the conservative step constraint. Only
    the cold initial guess changes; the OCP constraints decide the final path.
    A sample at a sphere center moves perpendicular to the local path tangent
    so the guess stays on one side of the obstacle.
    """

    output = np.asarray(positions, dtype=np.float64).copy()
    steps = np.linalg.norm(np.diff(output, axis=0), axis=1)
    half_step = 0.5 * step_limit_scale * float(np.max(steps, initial=0.0))
    for _ in range(2):
        for obstacle, radius in zip(obstacles, radii):
            target = 1.05 * radius + half_step
            for index in range(1, len(output) - 1):
                offset = output[index] - obstacle.center
                distance = float(np.linalg.norm(offset))
                if distance >= target:
                    continue
                tangent = output[index + 1] - output[index - 1]
                tangent_norm = float(np.linalg.norm(tangent))
                tangent = tangent / tangent_norm if tangent_norm > 1.0e-12 else np.zeros(3)
                offset = offset - np.dot(offset, tangent) * tangent
                distance = float(np.linalg.norm(offset))
                if distance <= 1.0e-9:
                    axis = np.eye(3)[int(np.argmin(np.abs(tangent)))]
                    offset = axis - np.dot(axis, tangent) * tangent
                    distance = float(np.linalg.norm(offset))
                output[index] = obstacle.center + offset / distance * target
    return output


def _sample_clearance(
    positions: np.ndarray,
    obstacles: Sequence[SphereObstacle],
) -> Optional[float]:
    """Minimum signed distance from interior samples to obstacle surfaces."""

    if not obstacles:
        return None
    interior = np.asarray(positions, dtype=np.float64)[1:-1]
    return float(
        min(
            np.min(np.linalg.norm(interior - obstacle.center, axis=1)) - obstacle.radius
            for obstacle in obstacles
        )
    )


def _segment_clearance(
    positions: np.ndarray,
    obstacles: Sequence[SphereObstacle],
) -> Optional[float]:
    """Minimum signed distance from the piecewise-linear path to obstacle surfaces."""

    if not obstacles:
        return None
    points = np.asarray(positions, dtype=np.float64)
    starts = points[:-1]
    deltas = points[1:] - starts
    lengths_sq = np.maximum(np.sum(deltas**2, axis=1), 1.0e-300)
    clearances = []
    for obstacle in obstacles:
        local = np.clip(np.sum((obstacle.center - starts) * deltas, axis=1) / lengths_sq, 0.0, 1.0)
        nearest = starts + local[:, None] * deltas
        distance = np.linalg.norm(nearest - obstacle.center, axis=1)
        clearances.append(float(np.min(distance)) - obstacle.radius)
    return min(clearances)


def _resample_rows(values: np.ndarray, samples: int) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if len(values) == samples:
        return values.copy()
    source = np.linspace(0.0, 1.0, len(values))
    target = np.linspace(0.0, 1.0, samples)
    return np.column_stack(
        [np.interp(target, source, values[:, axis]) for axis in range(values.shape[1])]
    )


def _anchor_grid(
    reference: np.ndarray,
    anchors: Sequence[RelationalPoseAnchor],
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    positions = np.asarray(reference, dtype=np.float64).copy()
    mask = np.zeros(len(reference), dtype=np.float64)
    indices = []
    for anchor in anchors:
        index = int(round(anchor.phase * (len(reference) - 1)))
        index = min(max(index, 1), len(reference) - 2)
        positions[index] = anchor.position
        mask[index] = 1.0
        indices.append(index)
    if len(indices) != len(set(indices)):
        raise ValueError("relational anchors map to duplicate solver indices")
    return positions, mask, indices


def _anchored_position_guess(
    reference: np.ndarray,
    anchors: Sequence[RelationalPoseAnchor],
) -> np.ndarray:
    phases = np.linspace(0.0, 1.0, len(reference))
    key_phases = np.array([0.0, *[anchor.phase for anchor in anchors], 1.0])
    key_targets = np.vstack([reference[0], *[anchor.position for anchor in anchors], reference[-1]])
    reference_at_keys = np.column_stack(
        [np.interp(key_phases, phases, reference[:, axis]) for axis in range(3)]
    )
    residuals = key_targets - reference_at_keys
    output = reference.copy()
    for segment in range(len(key_phases) - 1):
        lo, hi = key_phases[segment : segment + 2]
        selected = (phases >= lo) & (phases <= hi)
        local = np.clip((phases[selected] - lo) / max(hi - lo, 1.0e-12), 0.0, 1.0)
        blend = 10.0 * local**3 - 15.0 * local**4 + 6.0 * local**5
        correction = (1.0 - blend[:, None]) * residuals[segment] + blend[:, None] * residuals[
            segment + 1
        ]
        output[selected] = reference[selected] + correction
    _, _, anchor_indices = _anchor_grid(reference, anchors)
    for index, anchor in zip(anchor_indices, anchors):
        output[index] = anchor.position
    return output


def _anchored_quaternion_reference(
    reference: np.ndarray,
    anchors: Sequence[RelationalPoseAnchor],
) -> np.ndarray:
    output = _continuous_quaternions(reference)
    phases = np.linspace(0.0, 1.0, len(output))
    key_phases = [0.0, *[anchor.phase for anchor in anchors], 1.0]
    key_targets = [output[0], *[anchor.quaternion_wxyz for anchor in anchors], output[-1]]
    key_reference = [_quaternion_at_phase(output, phase) for phase in key_phases]
    residuals = [
        geom.quat_multiply(target, geom.quat_inv(base))
        for target, base in zip(key_targets, key_reference)
    ]
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    del identity
    for segment, (lo, hi) in enumerate(zip(key_phases[:-1], key_phases[1:])):
        selected = np.flatnonzero((phases >= lo) & (phases <= hi))
        for index in selected:
            local = np.clip((phases[index] - lo) / max(hi - lo, 1.0e-12), 0.0, 1.0)
            blend = 10.0 * local**3 - 15.0 * local**4 + 6.0 * local**5
            correction = geom.quat_slerp(residuals[segment], residuals[segment + 1], float(blend))
            output[index] = geom.quat_multiply(correction, reference[index])
            output[index] = _unit_quaternion(output[index])
    for anchor in anchors:
        index = int(round(anchor.phase * (len(output) - 1)))
        output[index] = anchor.quaternion_wxyz
    return _continuous_quaternions(output)


def _quaternion_at_phase(quaternions: np.ndarray, phase: float) -> np.ndarray:
    scaled = phase * (len(quaternions) - 1)
    lower = int(np.floor(scaled))
    upper = min(lower + 1, len(quaternions) - 1)
    return geom.quat_slerp(quaternions[lower], quaternions[upper], scaled - lower)


def _continuous_quaternions(quaternions: np.ndarray) -> np.ndarray:
    output = np.asarray(quaternions, dtype=np.float64).copy()
    output[0] = _unit_quaternion(output[0])
    for index in range(1, len(output)):
        output[index] = geom.quat_ensure_continuous(
            _unit_quaternion(output[index]), output[index - 1]
        )
    return output


def _unit_quaternion(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(value))
    if not np.isfinite(norm) or norm <= 1.0e-12:
        raise ValueError("quaternion must be finite and nonzero")
    return value / norm
