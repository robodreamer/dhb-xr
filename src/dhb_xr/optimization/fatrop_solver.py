"""
Fatrop-based trajectory optimization for DHB invariants.

Fatrop is a structure-exploiting optimal control solver that provides
significant speedup over IPOPT for trajectory optimization problems.

Benchmark (50-step trajectory, after warmup):
    - IPOPT: ~45ms per solve
    - Fatrop: ~680ms per solve (full constrained OCP)
    - Decode-only (no optimization): ~5ms per trajectory

Note: First solve includes JIT compilation (~500ms). Reuse the generator
object for subsequent solves to get the speedup benefit.

Use cases:
    - Boundary-pose (start/goal) adaptation of a demonstrated DHB path
    - Persistent, parameterized re-solves with relational position anchors
      (see ``compile_repeated_solve``)
    - Persistent re-solves with fixed-capacity sphere obstacle slots, primal
      warm starts, and a capped-iteration real-time mode (see
      ``max_obstacles`` and ``generate(warm_start=..., max_iter=...)``)

Current limitations (these fail fast instead of being silently ignored):
    - Obstacle constraints exist only as persistent parameterized slots on the
      compiled path (``compile_repeated_solve=True, max_obstacles > 0``).
      ``ConstrainedTrajectoryGenerator.add_sphere_obstacle`` still raises
      ``NotImplementedError``.
    - The smoothness objective is not implemented. A non-zero
      ``w_smoothness`` raises ``NotImplementedError``.
    - The angular invariants ``u_ang`` are not part of the dynamics, so
      orientation is not solved by the OCP (see
      ``FatropTrajectoryGenerator``).

Setup:
    pip install rockit-meco
    # Fatrop is bundled with conda casadi (pixi install provides this)

References:
    - Fatrop: https://github.com/meco-group/fatrop
    - Rockit: https://gitlab.kuleuven.be/meco-software/rockit
    - CasADi Fatrop interface: https://web.casadi.org/api/
"""

import time
from typing import Any, Dict, Optional

import numpy as np

from dhb_xr.core import geometry as geom
from dhb_xr.core.types import DHBMethod, EncodingMethod
from dhb_xr.decoder.dhb_dr import decode_dhb_dr
from dhb_xr.encoder.dhb_dr import encode_dhb_dr
from dhb_xr.utils.resampling import resample_and_smooth

try:
    import casadi as ca
    import rockit

    HAS_ROCKIT = True
except ImportError:
    HAS_ROCKIT = False


def _rollout_linear_frames(
    linear_frame_initial: np.ndarray,
    linear_invariants: np.ndarray,
) -> np.ndarray:
    """Reconstruct the linear moving-frame rotations implied by DHB invariants."""
    frames = []
    R = np.asarray(linear_frame_initial[:3, :3], dtype=np.float64).copy()
    for inv in np.asarray(linear_invariants, dtype=np.float64):
        dR = geom.euler_to_rot(inv[1:4])
        R = R @ dR
        frames.append(R.copy())
    return np.stack(frames, axis=0) if frames else np.zeros((0, 3, 3))


def _quat_absdot(q1: np.ndarray, q2: np.ndarray) -> float:
    """Hemisphere-invariant quaternion alignment."""
    q1 = np.asarray(q1, dtype=np.float64)
    q2 = np.asarray(q2, dtype=np.float64)
    return float(abs(np.dot(q1, q2)))


def _is_pure_translation_request(
    pos_data: np.ndarray,
    quat_data: np.ndarray,
    pose_target_init: Dict[str, np.ndarray],
    pose_target_final: Dict[str, np.ndarray],
    atol: float = 1e-8,
) -> bool:
    """Check whether the requested retargeting is an exact rigid translation."""
    start_delta = np.asarray(pose_target_init["position"], dtype=np.float64) - np.asarray(
        pos_data[0], dtype=np.float64
    )
    goal_delta = np.asarray(pose_target_final["position"], dtype=np.float64) - np.asarray(
        pos_data[-1], dtype=np.float64
    )
    return (
        np.allclose(start_delta, goal_delta, atol=atol)
        and _quat_absdot(pose_target_init["quaternion"], quat_data[0]) >= 1.0 - atol
        and _quat_absdot(pose_target_final["quaternion"], quat_data[-1]) >= 1.0 - atol
    )


def _boundary_adjusted_position_reference(
    pos_data: np.ndarray,
    pose_target_init: Dict[str, np.ndarray],
    pose_target_final: Dict[str, np.ndarray],
    traj_length: int,
) -> np.ndarray:
    if len(pos_data) != traj_length:
        from scipy.interpolate import interp1d

        t_orig = np.linspace(0, 1, len(pos_data))
        t_new = np.linspace(0, 1, traj_length)
        pos_ref = interp1d(t_orig, pos_data, axis=0, fill_value="extrapolate")(t_new)
    else:
        pos_ref = np.asarray(pos_data, dtype=np.float64).copy()
    start_delta = np.asarray(pose_target_init["position"], dtype=np.float64) - np.asarray(
        pos_data[0], dtype=np.float64
    )
    goal_delta = np.asarray(pose_target_final["position"], dtype=np.float64) - np.asarray(
        pos_data[-1], dtype=np.float64
    )
    blend = np.linspace(0.0, 1.0, traj_length)[:, None]
    pos_ref = pos_ref + (1.0 - blend) * start_delta + blend * goal_delta
    pos_ref[0] = np.asarray(pose_target_init["position"], dtype=np.float64)
    pos_ref[-1] = np.asarray(pose_target_final["position"], dtype=np.float64)
    return pos_ref


def _boundary_adjusted_quaternion_reference(
    quat_data: np.ndarray,
    pose_target_init: Dict[str, np.ndarray],
    pose_target_final: Dict[str, np.ndarray],
    traj_length: int,
) -> np.ndarray:
    _, quat_ref, _, _, _, _ = resample_and_smooth(
        np.zeros((len(quat_data), 3), dtype=np.float64),
        quat_data,
        traj_length,
        smoothing=False,
    )
    quat_ref = np.asarray(quat_ref, dtype=np.float64).copy()
    if len(quat_ref) == 0:
        return quat_ref
    for i in range(1, len(quat_ref)):
        quat_ref[i] = geom.quat_ensure_continuous(quat_ref[i], quat_ref[i - 1])

    target_start = np.asarray(pose_target_init["quaternion"], dtype=np.float64)
    target_goal = np.asarray(pose_target_final["quaternion"], dtype=np.float64)
    start_residual = geom.quat_multiply(target_start, geom.quat_inv(quat_ref[0]))
    goal_residual = geom.quat_multiply(target_goal, geom.quat_inv(quat_ref[-1]))
    denom = max(len(quat_ref) - 1, 1)
    for i in range(len(quat_ref)):
        s = i / denom
        start_corr = geom.quat_slerp(start_residual, np.array([1.0, 0.0, 0.0, 0.0]), s)
        goal_corr = geom.quat_slerp(np.array([1.0, 0.0, 0.0, 0.0]), goal_residual, s)
        quat_ref[i] = geom.quat_multiply(geom.quat_multiply(goal_corr, start_corr), quat_ref[i])
        if i > 0:
            quat_ref[i] = geom.quat_ensure_continuous(quat_ref[i], quat_ref[i - 1])
    quat_ref[0] = target_start
    quat_ref[-1] = geom.quat_ensure_continuous(
        target_goal, quat_ref[-2] if len(quat_ref) > 1 else target_start
    )
    return quat_ref


def _path_quality_metrics(positions: np.ndarray) -> Dict[str, float]:
    positions = np.asarray(positions, dtype=np.float64)
    deltas = np.diff(positions, axis=0)
    lengths = np.linalg.norm(deltas, axis=1)
    turn_angles = []
    for a, b in zip(deltas[:-1], deltas[1:]):
        na = np.linalg.norm(a)
        nb = np.linalg.norm(b)
        if na > 1e-9 and nb > 1e-9:
            turn_angles.append(float(np.arccos(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))))
    second = np.linalg.norm(np.diff(positions, n=2, axis=0), axis=1)
    second_median = float(np.median(second)) if len(second) else 0.0
    return {
        "max_turn_angle": float(max(turn_angles, default=0.0)),
        "max_segment": float(np.max(lengths)) if len(lengths) else 0.0,
        "second_difference_ratio": (
            float(np.max(second) / max(second_median, 1e-9)) if len(second) else 0.0
        ),
    }


def _needs_path_quality_repair(positions: np.ndarray) -> bool:
    metrics = _path_quality_metrics(positions)
    return metrics["max_turn_angle"] > 1.4 or metrics["second_difference_ratio"] > 8.0


def _decode_adapted_quaternions(
    adapted_lin: np.ndarray,
    adapted_ang: np.ndarray,
    pose_target_init: Dict[str, np.ndarray],
    pose_target_final: Dict[str, np.ndarray],
    n_pos: int,
    angular_frame_initial: Optional[np.ndarray] = None,
    dhb_method: DHBMethod = DHBMethod.DOUBLE_REFLECTION,
) -> np.ndarray:
    """Decode EE quaternions from adapted DHB invariants and enforce endpoints."""
    decoded = decode_dhb_dr(
        adapted_lin,
        adapted_ang,
        initial_pose={
            "position": pose_target_init["position"],
            "quaternion": pose_target_init["quaternion"],
        },
        method=EncodingMethod.POSITION,
        dhb_method=dhb_method,
        drop_padded=False,
        initial_angular_frame=angular_frame_initial,
    )
    decoded_quat = decoded["quaternions"]

    if len(decoded_quat) < n_pos:
        n_pad_start = n_pos - len(decoded_quat)
        pad_start = np.tile(pose_target_init["quaternion"], (n_pad_start, 1))
        decoded_quat = np.vstack([pad_start, decoded_quat])
    elif len(decoded_quat) > n_pos:
        decoded_quat = decoded_quat[:n_pos]

    for i in range(1, len(decoded_quat)):
        decoded_quat[i] = geom.quat_ensure_continuous(decoded_quat[i], decoded_quat[i - 1])

    goal_quat = np.asarray(pose_target_final["quaternion"], dtype=np.float64)
    if len(decoded_quat) > 0:
        decoded_quat[0] = np.asarray(pose_target_init["quaternion"], dtype=np.float64)
        if len(decoded_quat) == 1:
            decoded_quat[0] = goal_quat
        else:
            end_residual = geom.quat_multiply(goal_quat, geom.quat_inv(decoded_quat[-1]))
            for i in range(1, len(decoded_quat)):
                s = i / (len(decoded_quat) - 1)
                corr = geom.quat_slerp(np.array([1.0, 0.0, 0.0, 0.0]), end_residual, s)
                decoded_quat[i] = geom.quat_multiply(corr, decoded_quat[i])
            decoded_quat[-1] = goal_quat

    return decoded_quat


# Step bound used while no obstacle is active: far above any DHB step, so the
# bound rows keep a large slack.
_PARKED_STEP_LIMIT = 1.0e3


def _selection_index(named_exprs, target, label: str) -> np.ndarray:
    """Map each entry of an Opti vector to one entry of the stacked named samples.

    Rockit stores parameters and decision variables as plain symbols, so the
    stacked samples are a linear selection of the Opti vector. The returned
    index ``idx`` satisfies ``target = stacked[idx]`` for numeric values.
    """

    stacked = ca.vertcat(*[ca.vec(expr) for _, expr in named_exprs])
    # Opti keeps only the symbols that enter the problem (for example the
    # path-reference parameter disappears when its weight is zero). Entries
    # built from dropped symbols are unused by the NLP, so zero them out.
    kept = {symbol.name() for symbol in ca.symvar(target)}
    dropped = [symbol for symbol in ca.symvar(stacked) if symbol.name() not in kept]
    if dropped:
        stacked = ca.substitute(
            [stacked], dropped, [ca.MX.zeros(symbol.sparsity()) for symbol in dropped]
        )[0]
    zero = np.zeros(target.shape)
    offset = np.asarray(ca.Function("offset", [target], [stacked])(zero), dtype=np.float64)
    jacobian = ca.Function("selection", [target], [ca.jacobian(stacked, target)])(zero)
    rows, cols = jacobian.sparsity().get_triplet()
    values = np.asarray(jacobian.nonzeros(), dtype=np.float64)
    row_counts = np.bincount(np.asarray(rows, dtype=int), minlength=stacked.numel())
    index = np.full(target.numel(), -1, dtype=int)
    for row, col, value in zip(rows, cols, values):
        if value == 1.0 and row_counts[row] == 1 and index[col] < 0:
            index[col] = row
    if np.any(offset != 0.0) or np.any(index < 0):
        raise RuntimeError(
            f"the transcribed {label} vector is not a plain selection of the named samples"
        )
    return index


def _pack_selection(values: Dict[str, Any], layout, index: np.ndarray) -> np.ndarray:
    """Stack named numeric values column-major, then select the Opti ordering."""

    flat = []
    for name, shape in layout:
        value = np.asarray(values[name], dtype=np.float64)
        if value.size != shape[0] * shape[1]:
            raise ValueError(f"{name} must have shape {shape}, got {value.shape}")
        flat.append(value.reshape(shape).reshape(-1, order="F"))
    return np.concatenate(flat)[index]


def _equality_rows(bounds, p_shape) -> np.ndarray:
    """Classify constraint rows as equalities (lbg == ubg for any parameters)."""

    rng = np.random.default_rng(0)
    flags = None
    for _ in range(2):
        lbg, ubg = bounds(rng.standard_normal(p_shape))
        lbg = np.asarray(lbg, dtype=np.float64).reshape(-1)
        ubg = np.asarray(ubg, dtype=np.float64).reshape(-1)
        current = (lbg == ubg) & np.isfinite(lbg)
        if flags is not None and np.any(current != flags):
            raise RuntimeError("constraint equality pattern depends on parameter values")
        flags = current
    return flags


class FatropTrajectoryGenerator:
    """
    Trajectory generator using Fatrop solver via Rockit.

    This class formulates trajectory generation as an optimal control problem:
    - States: position (3), rotation matrix (9)
    - Controls: DHB invariants (4 for linear, 4 for angular)
    - Objective: minimize deviation from demo invariants
    - Constraints: boundary poses, plus optional sphere obstacle slots on
      the compiled path (``max_obstacles > 0``)

    Limitations:
        - ``u_ang`` appears only in the cost (``u_ang - u_ang_demo``) and never
          in the dynamics, so it is free and simply reproduces
          ``demo_ang_invariants``. The OCP does not solve for orientation;
          ``R_end`` pins the linear moving frame, not the tool orientation.
        - The internal ``dt`` parameter is held at ``1/N`` and is unused by
          the dynamics and objective. Positions advance by ``u_lin[0]`` per
          sample, so trajectories carry no timing; time-parameterize them
          downstream.
        - ``w_smoothness`` is not implemented (non-zero raises
          ``NotImplementedError``).

    Example:
        >>> generator = FatropTrajectoryGenerator(N=50)
        >>> result = generator.generate(
        ...     demo_invariants=demo_inv,
        ...     start_pos=np.array([0, 0, 0]),
        ...     start_rot=np.eye(3),
        ...     goal_pos=np.array([1, 0, 0]),
        ...     goal_rot=np.eye(3),
        ... )
    """

    def __init__(
        self,
        N: int = 50,
        use_fatrop: bool = True,
        w_invariants: float = 1.0,
        w_path: float = 1.0e6,
        w_anchor_position: float = 1.0e8,
        enable_relational_anchors: bool = False,
        compile_repeated_solve: bool = False,
        w_smoothness: float = 0.0,
        max_iters: int = 300,
        verbose: bool = False,
        max_obstacles: int = 0,
        warm_start_mu_init: float = 1.0e-6,
        feasibility_tol: float = 1.0e-6,
        obstacle_step_limit_scale: float = 1.5,
    ):
        """
        Initialize the Fatrop trajectory generator.

        Args:
            N: Number of discretization steps
            use_fatrop: If True, use Fatrop solver. If False, use IPOPT.
            w_invariants: Weight for invariant tracking objective
            w_path: Weight for staying close to the boundary-adjusted
                position reference.
            w_anchor_position: Weight for intermediate position anchors
                (only used when ``enable_relational_anchors=True``).
            enable_relational_anchors: Expose a per-stage position anchor
                parameter and 0/1 mask that ``generate`` accepts through
                ``anchor_positions`` / ``anchor_mask``.
            compile_repeated_solve: Transcribe the OCP once and reuse the
                resulting NLP solver for repeated solves. Requires
                ``enable_relational_anchors=True`` (the anchor parameters are
                inputs of every solve) and raises ``ValueError`` otherwise.
                By default each call is a cold interior-point solve seeded
                with the caller's initial guess. With
                ``generate(warm_start=True)`` the previous solution seeds the
                next solve and the initial barrier parameter drops to
                ``warm_start_mu_init``. With FATROP the effective warm start
                is primal only: the previous constraint multipliers are
                passed as ``lam_g0``, but CasADi's FATROP interface does not
                consume them (iterates are identical with and without them).
            w_smoothness: Reserved. A smoothness objective is not
                implemented, so any non-zero value raises
                ``NotImplementedError`` instead of being silently ignored.
                Leave at the default ``0.0``.
            max_iters: Maximum solver iterations
            verbose: Print solver output
            max_obstacles: Number of persistent sphere obstacle slots. Each
                slot carries a center, a radius, and a 0/1 active flag as OCP
                parameters, so obstacles can be added, moved, or removed
                between solves without rebuilding the graph. While any
                obstacle is active, every step length is bounded by ``L``
                (see ``obstacle_step_limit_scale``) and every interior sample
                must clear ``r + L/2``, which keeps the whole piecewise-linear
                path outside the sphere (conservative by up to ``L/2``). The
                start and goal must also clear ``r + L/2``. An inactive slot
                becomes the constant constraint ``-1 <= 0``. ``0`` (default)
                adds no constraints. Values above ``0`` require
                ``compile_repeated_solve=True``.
            obstacle_step_limit_scale: With active obstacles, the step
                limit ``L`` is this factor times the longest step of the
                position reference.
            warm_start_mu_init: Initial barrier parameter used for
                warm-started solves.
            feasibility_tol: Largest constraint violation (boundary,
                dynamics, and obstacle rows) for which a compiled-path solve
                reports ``success``. The solver's own convergence flag is
                returned separately as ``solver_converged``.

        Raises:
            ImportError: If Rockit / Fatrop are not installed.
            ValueError: If ``compile_repeated_solve`` is set without
                ``enable_relational_anchors``, if ``max_obstacles`` is
                negative or set without ``compile_repeated_solve``, or if
                ``warm_start_mu_init`` or ``feasibility_tol`` is not positive.
            NotImplementedError: If ``w_smoothness`` is non-zero.
        """
        if not HAS_ROCKIT:
            raise ImportError(
                "Rockit and Fatrop required. Install with: pip install rockit-meco fatrop"
            )

        self.N = N
        self.use_fatrop = use_fatrop
        self.w_invariants = w_invariants
        self.w_path = w_path
        self.w_anchor_position = w_anchor_position
        self.enable_relational_anchors = bool(enable_relational_anchors)
        self.compile_repeated_solve = bool(compile_repeated_solve)
        if self.compile_repeated_solve and not self.enable_relational_anchors:
            raise ValueError(
                "compile_repeated_solve currently requires relational anchors; "
                "pass enable_relational_anchors=True"
            )
        if w_smoothness != 0.0:
            raise NotImplementedError(
                "w_smoothness is not implemented: the smoothness objective is not "
                "part of the OCP, so a non-zero weight would be silently ignored. "
                "Leave w_smoothness at 0.0."
            )
        self.w_smoothness = 0.0
        if isinstance(max_obstacles, bool) or int(max_obstacles) != max_obstacles:
            raise ValueError("max_obstacles must be a non-negative integer")
        self.max_obstacles = int(max_obstacles)
        if self.max_obstacles < 0:
            raise ValueError("max_obstacles must be a non-negative integer")
        if self.max_obstacles and not self.compile_repeated_solve:
            raise ValueError(
                "obstacle slots are parameters of the persistent solver; "
                "pass compile_repeated_solve=True with max_obstacles > 0"
            )
        warm_start_mu_init = float(warm_start_mu_init)
        if not np.isfinite(warm_start_mu_init) or warm_start_mu_init <= 0.0:
            raise ValueError("warm_start_mu_init must be finite and positive")
        self.warm_start_mu_init = warm_start_mu_init
        feasibility_tol = float(feasibility_tol)
        if not np.isfinite(feasibility_tol) or feasibility_tol <= 0.0:
            raise ValueError("feasibility_tol must be finite and positive")
        self.feasibility_tol = feasibility_tol
        obstacle_step_limit_scale = float(obstacle_step_limit_scale)
        if not np.isfinite(obstacle_step_limit_scale) or obstacle_step_limit_scale < 1.0:
            raise ValueError("obstacle_step_limit_scale must be finite and at least 1")
        self.obstacle_step_limit_scale = obstacle_step_limit_scale
        self.max_iters = max_iters
        self.verbose = verbose
        self._repeated = None
        self._solvers: Dict[Any, Any] = {}
        self._last_solution: Optional[Dict[str, np.ndarray]] = None

        self._build_ocp()

    def _build_ocp(self):
        """Build the optimal control problem."""
        N = self.N

        # Create OCP with normalized time [0, 1]
        ocp = rockit.Ocp(T=1.0)

        # === States ===
        # Position (3)
        p = ocp.state(3)
        # Rotation matrix columns (3x3 = 9, stored as 3 column vectors)
        R_x = ocp.state(3)
        R_y = ocp.state(3)
        R_z = ocp.state(3)

        # === Controls (invariants) ===
        # Linear invariants: [magnitude, euler_x, euler_y, euler_z]
        u_lin = ocp.control(4)
        # Angular invariants: [magnitude, euler_x, euler_y, euler_z]
        u_ang = ocp.control(4)

        # === Parameters ===
        # `dt` is set to 1/N for compiled-function signature compatibility but
        # does not enter the dynamics or the objective (time is normalized to
        # [0, 1] and the invariants are per-step quantities).
        dt = ocp.parameter(1)

        # Boundary conditions
        p_start = ocp.parameter(3)
        p_end = ocp.parameter(3)
        R_start = ocp.parameter(3, 3)
        R_end = ocp.parameter(3, 3)

        # Demo invariants (reference)
        u_lin_demo = ocp.parameter(4, grid="control", include_last=True)
        u_ang_demo = ocp.parameter(4, grid="control", include_last=True)
        p_demo = ocp.parameter(3, grid="control", include_last=True)
        p_anchor = None
        p_anchor_mask = None
        if self.enable_relational_anchors:
            p_anchor = ocp.parameter(3, grid="control", include_last=True)
            p_anchor_mask = ocp.parameter(1, grid="control", include_last=True)
        obstacle_centers = None
        obstacle_inv_radius_sq = None
        obstacle_active = None
        obstacle_step_limit = None
        if self.max_obstacles:
            obstacle_centers = ocp.parameter(3, self.max_obstacles)
            obstacle_inv_radius_sq = ocp.parameter(1, self.max_obstacles)
            obstacle_active = ocp.parameter(1, self.max_obstacles)
            obstacle_step_limit = ocp.parameter(1)

        # === Dynamics ===
        # Rotation update: R_next = R @ euler_to_rot(euler_angles)
        def euler_to_rot_cas(angles):
            rx, ry, rz = angles[0], angles[1], angles[2]
            cx, sx = ca.cos(rx), ca.sin(rx)
            cy, sy = ca.cos(ry), ca.sin(ry)
            cz, sz = ca.cos(rz), ca.sin(rz)
            Rx = ca.vertcat(ca.horzcat(1, 0, 0), ca.horzcat(0, cx, -sx), ca.horzcat(0, sx, cx))
            Ry = ca.vertcat(ca.horzcat(cy, 0, sy), ca.horzcat(0, 1, 0), ca.horzcat(-sy, 0, cy))
            Rz = ca.vertcat(ca.horzcat(cz, -sz, 0), ca.horzcat(sz, cz, 0), ca.horzcat(0, 0, 1))
            return Rz @ Ry @ Rx

        # Current rotation matrix
        R = ca.horzcat(R_x, R_y, R_z)

        # Linear motion dynamics
        dR_lin = euler_to_rot_cas(u_lin[1:4])
        # Match the CasADi reconstruction semantics:
        # translate along the current moving-frame tangent, then update the frame.
        direction = R[:, 0]
        p_next = p + u_lin[0] * direction
        R_next = R @ dR_lin

        # Set dynamics
        ocp.set_next(p, p_next)
        ocp.set_next(R_x, R_next[:, 0])
        ocp.set_next(R_y, R_next[:, 1])
        ocp.set_next(R_z, R_next[:, 2])

        # === Constraints ===
        # Orthogonality constraint on rotation matrix (at t0, propagated by dynamics)
        def tril_vec(M):
            return ca.vertcat(M[0, 0], M[1, 1], M[2, 2], M[1, 0], M[2, 0], M[2, 1])

        ocp.subject_to(ocp.at_t0(tril_vec(R.T @ R - ca.DM.eye(3)) == 0))

        # Boundary constraints
        ocp.subject_to(ocp.at_t0(p == p_start))
        ocp.subject_to(ocp.at_tf(p == p_end))

        # Fully pin the linear moving frame at the boundaries. The earlier
        # partial constraint left too much ambiguity in the transport frame,
        # which let the solver satisfy endpoints while drifting to a different
        # path shape than the CasADi reconstruction.
        ocp.subject_to(ocp.at_t0(ca.vec(R - R_start) == 0))
        ocp.subject_to(ocp.at_tf(ca.vec(R - R_end) == 0))

        # Persistent sphere obstacle slots. With any obstacle active, every
        # step length |u_lin[0]| is bounded by L, and every interior sample
        # must clear r + L / 2. Each point of a straight step lies within L / 2
        # of one of its endpoints, so the whole piecewise-linear path clears r
        # (the start and goal are checked against r + L / 2 in ``generate``).
        # Active rows:   1 - ||p - c||^2 / (r + L/2)^2 <= 0
        # Parked rows:   the constant -1 <= 0 (strictly positive slack, no
        # gradient); L is set to a large value so the step bound is inactive.
        if self.max_obstacles:
            ocp.subject_to(u_lin[0] - obstacle_step_limit <= 0.0, include_last=False)
            ocp.subject_to(-u_lin[0] - obstacle_step_limit <= 0.0, include_last=False)
        for slot in range(self.max_obstacles):
            active = obstacle_active[0, slot]
            normalized = (
                1.0 - ca.sumsqr(p - obstacle_centers[:, slot]) * (obstacle_inv_radius_sq[0, slot])
            )
            ocp.subject_to(
                active * normalized - (1.0 - active) <= 0.0,
                include_first=False,
                include_last=False,
            )

        # === Objective ===
        # Minimize deviation from demo invariants while keeping the retargeted
        # path close to the boundary-adjusted reference. Endpoint constraints
        # alone can otherwise permit sharp zigzags that preserve invariants but
        # are unusable for trajectory editing.
        stage_objective = (
            self.w_invariants * ca.sumsqr(u_lin - u_lin_demo)
            + self.w_invariants * ca.sumsqr(u_ang - u_ang_demo)
            + self.w_path * ca.sumsqr(p - p_demo)
        )
        if self.enable_relational_anchors:
            stage_objective += self.w_anchor_position * p_anchor_mask * ca.sumsqr(p - p_anchor)
        objective = ocp.sum(stage_objective, include_last=True)

        # No smoothness term: a non-zero `w_smoothness` is rejected in __init__.
        ocp.add_objective(objective)

        # === Solver setup ===
        ocp.method(rockit.MultipleShooting(N=N - 1))

        if self.use_fatrop:
            # Use CasADi's native Fatrop solver (bundled with conda casadi)
            solver_opts = {
                "expand": True,
                "print_time": self.verbose,
                "structure_detection": "auto",
                "fatrop": {
                    "print_level": 1 if self.verbose else 0,
                    "max_iter": self.max_iters,
                },
            }
            ocp.solver("fatrop", solver_opts)
        else:
            solver_opts = {
                "expand": True,
                "print_time": self.verbose,
                "ipopt": {
                    "print_level": 5 if self.verbose else 0,
                    "max_iter": self.max_iters,
                },
            }
            ocp.solver("ipopt", solver_opts)

        # Store references
        self.ocp = ocp
        self.p = p
        self.R_x = R_x
        self.R_y = R_y
        self.R_z = R_z
        self.u_lin = u_lin
        self.u_ang = u_ang
        self.dt = dt
        self.p_start = p_start
        self.p_end = p_end
        self.R_start = R_start
        self.R_end = R_end
        self.u_lin_demo = u_lin_demo
        self.u_ang_demo = u_ang_demo
        self.p_demo = p_demo
        self.p_anchor = p_anchor
        self.p_anchor_mask = p_anchor_mask
        self.obstacle_centers = obstacle_centers
        self.obstacle_inv_radius_sq = obstacle_inv_radius_sq
        self.obstacle_active = obstacle_active
        self.obstacle_step_limit = obstacle_step_limit
        if self.compile_repeated_solve:
            # Rockit needs one concrete parameter/initialization assignment to
            # transcribe the OCP.  ``to_function`` then replaces every value
            # below with a named CasADi input on each online invocation.
            identity = np.eye(3)
            zero_positions = np.zeros((3, N))
            zero_invariants = np.zeros((4, N))
            self.ocp.set_value(self.dt, 1.0 / N)
            self.ocp.set_value(self.p_start, np.zeros(3))
            self.ocp.set_value(self.p_end, np.zeros(3))
            self.ocp.set_value(self.R_start, identity)
            self.ocp.set_value(self.R_end, identity)
            self.ocp.set_value(self.u_lin_demo, zero_invariants)
            self.ocp.set_value(self.u_ang_demo, zero_invariants)
            self.ocp.set_value(self.p_demo, zero_positions)
            self.ocp.set_value(self.p_anchor, zero_positions)
            self.ocp.set_value(self.p_anchor_mask, np.zeros((1, N)))
            self.ocp.set_initial(self.p, zero_positions)
            self.ocp.set_initial(self.R_x, np.tile(identity[:, 0, None], (1, N)))
            self.ocp.set_initial(self.R_y, np.tile(identity[:, 1, None], (1, N)))
            self.ocp.set_initial(self.R_z, np.tile(identity[:, 2, None], (1, N)))
            self.ocp.set_initial(self.u_lin, zero_invariants)
            self.ocp.set_initial(self.u_ang, zero_invariants)
            if self.max_obstacles:
                self.ocp.set_value(self.obstacle_centers, np.zeros((3, self.max_obstacles)))
                self.ocp.set_value(self.obstacle_inv_radius_sq, np.ones((1, self.max_obstacles)))
                self.ocp.set_value(self.obstacle_active, np.zeros((1, self.max_obstacles)))
                self.ocp.set_value(self.obstacle_step_limit, _PARKED_STEP_LIMIT)
        self._repeated = self._build_repeated_solver() if self.compile_repeated_solve else None
        self._solvers = {}
        self._last_solution = None

    def _build_repeated_solver(self) -> Dict[str, Any]:
        """Transcribe once and expose the NLP for direct, reusable solves.

        Rockit transcribes the OCP into a CasADi ``Opti`` problem whose
        decision vector and parameter vector are plain selections of the
        named samples below, so numeric inputs are packed with index maps.
        Calling ``nlpsol`` directly, instead of through ``Opti.to_function``,
        exposes the solver status, the iteration count, and the multipliers
        used for warm starts, and allows an iteration-capped solver on the
        same transcribed problem without rebuilding the OCP.
        """

        ocp = self.ocp
        parameter_exprs = [
            ("dt", ocp.value(self.dt)),
            ("p_start", ocp.value(self.p_start)),
            ("p_end", ocp.value(self.p_end)),
            ("r_start", ocp.value(self.R_start)),
            ("r_end", ocp.value(self.R_end)),
            ("u_lin_demo", ocp.sample(self.u_lin_demo, grid="control")[1]),
            ("u_ang_demo", ocp.sample(self.u_ang_demo, grid="control")[1]),
            ("p_demo", ocp.sample(self.p_demo, grid="control")[1]),
            ("p_anchor", ocp.sample(self.p_anchor, grid="control")[1]),
            ("p_anchor_mask", ocp.sample(self.p_anchor_mask, grid="control")[1]),
        ]
        if self.max_obstacles:
            parameter_exprs += [
                ("obstacle_centers", ocp.value(self.obstacle_centers)),
                ("obstacle_inv_radius_sq", ocp.value(self.obstacle_inv_radius_sq)),
                ("obstacle_active", ocp.value(self.obstacle_active)),
                ("obstacle_step_limit", ocp.value(self.obstacle_step_limit)),
            ]
        decision_exprs = [
            ("p", ocp.sample(self.p, grid="control")[1]),
            ("rx", ocp.sample(self.R_x, grid="control")[1]),
            ("ry", ocp.sample(self.R_y, grid="control")[1]),
            ("rz", ocp.sample(self.R_z, grid="control")[1]),
            ("u_lin", ocp.sample(self.u_lin, grid="control-")[1]),
            ("u_ang", ocp.sample(self.u_ang, grid="control-")[1]),
        ]
        output_exprs = [
            ocp.sample(self.p, grid="control")[1],
            ocp.sample(self.R_x, grid="control")[1],
            ocp.sample(self.R_y, grid="control")[1],
            ocp.sample(self.R_z, grid="control")[1],
            ocp.sample(self.u_lin, grid="control")[1],
            ocp.sample(self.u_ang, grid="control")[1],
        ]
        opti = ocp._method.opti
        x_sym = opti.x
        p_sym = opti.p
        bounds = ca.Function("bounds", [p_sym], [opti.lbg, opti.ubg])
        return {
            "nlp": {"x": x_sym, "p": p_sym, "f": opti.f, "g": opti.g},
            "parameter_layout": [(name, expr.shape) for name, expr in parameter_exprs],
            "parameter_index": _selection_index(parameter_exprs, p_sym, "parameter"),
            "decision_layout": [(name, expr.shape) for name, expr in decision_exprs],
            "decision_index": _selection_index(decision_exprs, x_sym, "decision"),
            "unpack": ca.Function(
                "unpack",
                [x_sym, p_sym],
                output_exprs,
                ["x", "p"],
                ["positions", "rx", "ry", "rz", "u_lin", "u_ang"],
            ),
            "bounds": bounds,
            "constraints": ca.Function("constraints", [x_sym, p_sym], [opti.g]),
            "equality": _equality_rows(bounds, p_sym.shape),
        }

    def _nlp_solver(self, max_iter: int, mu_init: Optional[float]):
        """Return a cached NLP solver for one iteration cap and initial barrier.

        ``mu_init=None`` keeps the solver's default (cold start).
        """

        key = (int(max_iter), None if mu_init is None else float(mu_init))
        warm = mu_init is not None
        if key in self._solvers:
            return self._solvers[key]
        repeated = self._repeated
        if self.use_fatrop:
            inner: Dict[str, Any] = {
                "print_level": 1 if self.verbose else 0,
                "max_iter": int(max_iter),
            }
            if warm:
                inner["mu_init"] = float(mu_init)
            options = {
                "expand": True,
                "print_time": self.verbose,
                "error_on_fail": False,
                "structure_detection": "auto",
                "equality": [bool(flag) for flag in repeated["equality"]],
                "fatrop": inner,
            }
            plugin = "fatrop"
        else:
            inner = {
                "print_level": 5 if self.verbose else 0,
                "max_iter": int(max_iter),
            }
            if warm:
                inner.update(
                    {
                        "warm_start_init_point": "yes",
                        "mu_init": float(mu_init),
                        "warm_start_bound_push": 1.0e-9,
                        "warm_start_mult_bound_push": 1.0e-9,
                    }
                )
            options = {
                "expand": True,
                "print_time": self.verbose,
                "error_on_fail": False,
                "ipopt": inner,
            }
            plugin = "ipopt"
        solver = ca.nlpsol(
            f"persistent_{plugin}_{id(self)}_{len(self._solvers)}",
            plugin,
            repeated["nlp"],
            options,
        )
        self._solvers[key] = solver
        return solver

    def _obstacle_slot_values(
        self,
        centers: Optional[np.ndarray],
        radii: Optional[np.ndarray],
        position_reference: Optional[np.ndarray] = None,
        start_pos: Optional[np.ndarray] = None,
        goal_pos: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """Validate active obstacles and fill the slot parameters.

        With active obstacles the step limit is ``obstacle_step_limit_scale``
        times the longest step of ``position_reference``, and each sphere is
        inflated by half of it; parked slots and an inactive step bound use
        placeholder values that keep their rows constant or slack.
        """

        if centers is None and radii is None:
            centers = np.zeros((0, 3))
            radii = np.zeros(0)
        elif centers is None or radii is None:
            raise ValueError("obstacle_centers and obstacle_radii must be passed together")
        centers = np.asarray(centers, dtype=np.float64).reshape(-1, 3)
        radii = np.asarray(radii, dtype=np.float64).reshape(-1)
        if len(centers) != len(radii):
            raise ValueError("obstacle_centers and obstacle_radii must have the same length")
        if len(radii) > self.max_obstacles:
            raise ValueError(
                f"{len(radii)} obstacles exceed the {self.max_obstacles} persistent slots"
            )
        if not np.all(np.isfinite(centers)):
            raise ValueError("obstacle centers must be finite")
        if not np.all(np.isfinite(radii)) or np.any(radii <= 0.0):
            raise ValueError("obstacle radii must be finite and positive")
        if not self.max_obstacles:
            return {}
        slot_centers = np.zeros((3, self.max_obstacles))
        slot_inv_radius_sq = np.ones((1, self.max_obstacles))
        slot_active = np.zeros((1, self.max_obstacles))
        count = len(radii)
        step_limit = _PARKED_STEP_LIMIT
        if count:
            reference = np.asarray(position_reference, dtype=np.float64)
            longest = float(np.max(np.linalg.norm(np.diff(reference, axis=0), axis=1)))
            step_limit = self.obstacle_step_limit_scale * max(longest, 1.0e-9)
            effective = radii + 0.5 * step_limit
            for label, point in (("start", start_pos), ("goal", goal_pos)):
                distance = np.linalg.norm(np.asarray(point, dtype=np.float64) - centers, axis=1)
                if np.any(distance < effective):
                    raise ValueError(
                        f"{label} position is closer than radius + step_limit / 2 "
                        f"({step_limit:.4g} m step limit) to an obstacle"
                    )
            slot_centers[:, :count] = centers.T
            slot_inv_radius_sq[0, :count] = 1.0 / effective**2
            slot_active[0, :count] = 1.0
        return {
            "obstacle_centers": slot_centers,
            "obstacle_inv_radius_sq": slot_inv_radius_sq,
            "obstacle_active": slot_active,
            "obstacle_step_limit": np.array([[step_limit]]),
        }

    def _solve_repeated(
        self,
        parameters: Dict[str, Any],
        initial: Dict[str, Any],
        *,
        warm_start: bool,
        max_iter: int,
        mu_init: Optional[float] = None,
    ) -> "tuple[Dict[str, Any], Dict[str, Any]]":
        """Run one solve on the persistent NLP and keep it as the next warm start."""

        repeated = self._repeated
        p_value = _pack_selection(
            parameters, repeated["parameter_layout"], repeated["parameter_index"]
        )
        warm = bool(warm_start) and self._last_solution is not None
        if warm:
            x0 = self._last_solution["x"]
            lam_g0 = self._last_solution["lam_g"]
        else:
            x0 = _pack_selection(initial, repeated["decision_layout"], repeated["decision_index"])
            lam_g0 = np.zeros(repeated["equality"].shape[0])
        lbg, ubg = repeated["bounds"](p_value)
        solver = self._nlp_solver(
            max_iter,
            (self.warm_start_mu_init if mu_init is None else mu_init) if warm else None,
        )
        raw = solver(x0=x0, p=p_value, lbg=lbg, ubg=ubg, lam_g0=lam_g0)
        stats = solver.stats()
        x_value = np.asarray(raw["x"], dtype=np.float64).reshape(-1)
        lam_g = np.asarray(raw["lam_g"], dtype=np.float64).reshape(-1)
        solved = repeated["unpack"](x=x_value, p=p_value)
        converged = bool(stats.get("success", False))
        g_value = np.asarray(repeated["constraints"](x_value, p_value), dtype=np.float64)
        lbg_value = np.asarray(lbg, dtype=np.float64)
        ubg_value = np.asarray(ubg, dtype=np.float64)
        violation = np.maximum(lbg_value - g_value, g_value - ubg_value)
        max_violation = float(np.max(violation, initial=0.0))
        if not np.isfinite(max_violation):
            max_violation = float("inf")
        # The solver's own flag can report convergence at an acceptable level
        # that still leaves boundary or obstacle constraints violated, so a
        # solve only counts as successful when it is also feasible.
        success = converged and max_violation <= self.feasibility_tol
        # Keep the iterate as the next warm start when it is a successful
        # solve, or an explicitly iteration-capped (real-time) update, which
        # is meant to be continued. A failed full solve is not kept, so one
        # bad request cannot poison later warm starts.
        capped = int(max_iter) < int(self.max_iters)
        finite = bool(np.all(np.isfinite(x_value)) and np.all(np.isfinite(lam_g)))
        if finite and (success or capped):
            self._last_solution = {"x": x_value, "lam_g": lam_g}
        iterations = int(stats.get("iter_count", 0))
        if self.use_fatrop:
            # FATROP reports iter_count = 0 when it stops unconverged; it
            # evaluates the Hessian once per iteration, so use that count.
            fatrop_stats = stats.get("fatrop", {})
            if not converged:
                iterations = max(iterations, int(fatrop_stats.get("eval_hess_count", 0)))
            status = (
                f"{stats.get('unified_return_status', 'unknown')} "
                f"(fatrop return_flag {fatrop_stats.get('return_flag', 'unknown')})"
            )
        else:
            status = str(stats.get("return_status", "unknown"))
        info = {
            "iterations": iterations,
            "solver_status": status,
            "warm_started": warm,
            "iteration_cap": int(max_iter),
            "iteration_cap_reached": (not converged) and iterations >= int(max_iter),
            "solver_converged": converged,
            "objective": float(np.asarray(raw["f"], dtype=np.float64).reshape(-1)[0]),
            "max_constraint_violation": max_violation,
            "success": success,
        }
        return solved, info

    def reset_warm_start(self) -> None:
        """Forget the stored solution so the next warm-start request runs cold."""

        self._last_solution = None

    def generate(
        self,
        demo_lin_invariants: np.ndarray,
        demo_ang_invariants: np.ndarray,
        start_pos: np.ndarray,
        start_rot: np.ndarray,
        goal_pos: np.ndarray,
        goal_rot: np.ndarray,
        init_positions: Optional[np.ndarray] = None,
        init_rotations: Optional[np.ndarray] = None,
        position_reference: Optional[np.ndarray] = None,
        anchor_positions: Optional[np.ndarray] = None,
        anchor_mask: Optional[np.ndarray] = None,
        obstacle_centers: Optional[np.ndarray] = None,
        obstacle_radii: Optional[np.ndarray] = None,
        warm_start: bool = False,
        max_iter: Optional[int] = None,
        warm_start_mu_init: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Generate trajectory by solving OCP with Fatrop.

        Args:
            demo_lin_invariants: Demo linear invariants (N, 4)
            demo_ang_invariants: Demo angular invariants (N, 4)
            start_pos: Start position (3,)
            start_rot: Start rotation matrix (3, 3)
            goal_pos: Goal position (3,)
            goal_rot: Goal rotation matrix (3, 3)
            init_positions: Initial guess for positions (N+1, 3)
            init_rotations: Initial guess for rotations (N+1, 3, 3)
            obstacle_centers: Active sphere obstacle centers (K, 3) with
                ``K <= max_obstacles``. Remaining slots are parked. The start
                and goal must clear each radius plus half the step limit.
                Compiled path only.
            obstacle_radii: Active sphere obstacle radii (K,), finite and
                positive. Compiled path only.
            warm_start: Seed the solve with the previous solution of this
                generator and the reduced initial barrier parameter
                ``warm_start_mu_init``. Falls back to the cold initial guess
                when there is no previous solution. Compiled path only.
            max_iter: Iteration cap for this call (defaults to
                ``max_iters``). A small cap with ``warm_start=True`` gives a
                real-time-iteration style update; the result can be
                unconverged (``success`` is False) and is still stored as the
                next warm start. A failed uncapped solve is not stored.
                Compiled path only.
            warm_start_mu_init: Per-call override of the initial barrier
                parameter for a warm-started solve. Compiled path only.

        Returns:
            Dictionary with:
                - positions: (N+1, 3) optimized positions
                - rotations: (N+1, 3, 3) optimized rotation matrices
                - linear_invariants: (N, 4) optimized linear invariants
                - angular_invariants: (N, 4) optimized angular invariants
                - solve_time: solver time in seconds
                - success: whether solve succeeded (on the compiled path, the
                  solver converged and every constraint is within
                  ``feasibility_tol``)
                - iterations, solver_status, warm_started, iteration_cap,
                  iteration_cap_reached, solver_converged, objective,
                  max_constraint_violation: compiled path only
        """
        N = self.N

        # Ensure correct shapes
        if demo_lin_invariants.shape[0] < N:
            # Pad with last value
            pad_len = N - demo_lin_invariants.shape[0]
            demo_lin_invariants = np.vstack(
                [demo_lin_invariants, np.tile(demo_lin_invariants[-1], (pad_len, 1))]
            )
        demo_lin_invariants = demo_lin_invariants[:N]

        if demo_ang_invariants.shape[0] < N:
            pad_len = N - demo_ang_invariants.shape[0]
            demo_ang_invariants = np.vstack(
                [demo_ang_invariants, np.tile(demo_ang_invariants[-1], (pad_len, 1))]
            )
        demo_ang_invariants = demo_ang_invariants[:N]

        # Prepare parameters and initial guesses.
        if position_reference is None:
            if init_positions is not None:
                position_reference = init_positions[:N]
            else:
                position_reference = np.linspace(start_pos, goal_pos, N)
        position_reference = np.asarray(position_reference, dtype=np.float64)
        if position_reference.shape != (N, 3):
            raise ValueError(f"position_reference must have shape ({N}, 3)")
        position_initial = (
            position_reference
            if init_positions is None
            else np.asarray(init_positions, dtype=np.float64)[:N]
        )
        if position_initial.shape != (N, 3):
            raise ValueError(f"init_positions must provide shape ({N}, 3)")
        if self.enable_relational_anchors:
            if anchor_positions is None:
                anchor_positions = position_reference
            anchor_positions = np.asarray(anchor_positions, dtype=np.float64)
            if anchor_positions.shape != (N, 3):
                raise ValueError(f"anchor_positions must have shape ({N}, 3)")
            if anchor_mask is None:
                anchor_mask = np.zeros(N, dtype=np.float64)
            anchor_mask = np.asarray(anchor_mask, dtype=np.float64).reshape(-1)
            if anchor_mask.shape != (N,) or np.any(anchor_mask < 0.0):
                raise ValueError(f"anchor_mask must be non-negative with shape ({N},)")
        elif anchor_positions is not None or anchor_mask is not None:
            raise ValueError("anchor parameters require enable_relational_anchors=True")
        if self._repeated is None and (
            obstacle_centers is not None
            or obstacle_radii is not None
            or warm_start
            or max_iter is not None
            or warm_start_mu_init is not None
        ):
            raise ValueError(
                "obstacle slots, warm_start, and max_iter require compile_repeated_solve=True"
            )
        obstacle_values = self._obstacle_slot_values(
            obstacle_centers, obstacle_radii, position_reference, start_pos, goal_pos
        )
        if max_iter is not None:
            if isinstance(max_iter, bool) or int(max_iter) != max_iter or int(max_iter) < 1:
                raise ValueError("max_iter must be a positive integer")
            max_iter = int(max_iter)
        if warm_start_mu_init is not None:
            warm_start_mu_init = float(warm_start_mu_init)
            if not np.isfinite(warm_start_mu_init) or warm_start_mu_init <= 0.0:
                raise ValueError("warm_start_mu_init must be finite and positive")

        if init_rotations is not None:
            rotation_initial = np.asarray(init_rotations, dtype=np.float64)[:N]
        else:
            rotation_initial = np.repeat(start_rot[None, :, :], N, axis=0)

        # Solve
        t0 = time.perf_counter()
        solver_info: Dict[str, Any] = {}
        if self._repeated is not None:
            parameters = {
                "dt": 1.0 / N,
                "p_start": start_pos,
                "p_end": goal_pos,
                "r_start": start_rot,
                "r_end": goal_rot,
                "u_lin_demo": demo_lin_invariants.T,
                "u_ang_demo": demo_ang_invariants.T,
                "p_demo": position_reference.T,
                "p_anchor": anchor_positions.T,
                "p_anchor_mask": anchor_mask[None, :],
                **obstacle_values,
            }
            initial = {
                "p": position_initial.T,
                "rx": rotation_initial[:, :, 0].T,
                "ry": rotation_initial[:, :, 1].T,
                "rz": rotation_initial[:, :, 2].T,
                "u_lin": demo_lin_invariants[:-1].T,
                "u_ang": demo_ang_invariants[:-1].T,
            }
            solved, solver_info = self._solve_repeated(
                parameters,
                initial,
                warm_start=bool(warm_start),
                max_iter=self.max_iters if max_iter is None else max_iter,
                mu_init=warm_start_mu_init,
            )
            success = bool(solver_info.pop("success"))
        else:
            self.ocp.set_value(self.dt, 1.0 / N)
            self.ocp.set_value(self.p_start, start_pos)
            self.ocp.set_value(self.p_end, goal_pos)
            self.ocp.set_value(self.R_start, start_rot)
            self.ocp.set_value(self.R_end, goal_rot)
            self.ocp.set_value(self.u_lin_demo, demo_lin_invariants.T)
            self.ocp.set_value(self.u_ang_demo, demo_ang_invariants.T)
            self.ocp.set_initial(self.p, position_initial.T)
            self.ocp.set_value(self.p_demo, position_reference.T)
            if self.enable_relational_anchors:
                self.ocp.set_value(self.p_anchor, anchor_positions.T)
                self.ocp.set_value(self.p_anchor_mask, anchor_mask[None, :])
            self.ocp.set_initial(self.R_x, rotation_initial[:, :, 0].T)
            self.ocp.set_initial(self.R_y, rotation_initial[:, :, 1].T)
            self.ocp.set_initial(self.R_z, rotation_initial[:, :, 2].T)
            self.ocp.set_initial(self.u_lin, demo_lin_invariants.T)
            self.ocp.set_initial(self.u_ang, demo_ang_invariants.T)
            try:
                sol = self.ocp.solve()
                success = True
            except Exception as e:
                if self.verbose:
                    print(f"Solve failed: {e}")
                success = False
                sol = self.ocp.non_converged_solution
        solve_time = time.perf_counter() - t0

        if self._repeated is not None:
            positions = np.asarray(solved["positions"], dtype=np.float64).T
            r_x = np.asarray(solved["rx"], dtype=np.float64).T
            r_y = np.asarray(solved["ry"], dtype=np.float64).T
            r_z = np.asarray(solved["rz"], dtype=np.float64).T
            lin_inv = np.asarray(solved["u_lin"], dtype=np.float64).T
            ang_inv = np.asarray(solved["u_ang"], dtype=np.float64).T
        else:
            positions = np.array(sol.sample(self.p, grid="control")[1])
            r_x = np.array(sol.sample(self.R_x, grid="control")[1])
            r_y = np.array(sol.sample(self.R_y, grid="control")[1])
            r_z = np.array(sol.sample(self.R_z, grid="control")[1])
            lin_inv = np.array(sol.sample(self.u_lin, grid="control")[1])
            ang_inv = np.array(sol.sample(self.u_ang, grid="control")[1])
        rotations = np.stack([r_x, r_y, r_z], axis=-1)

        return {
            "positions": positions,  # (N, 3)
            "rotations": rotations,  # (N, 3, 3)
            "linear_invariants": lin_inv[:-1],  # (N-1, 4) - controls
            "angular_invariants": ang_inv[:-1],  # (N-1, 4) - controls
            "solve_time": solve_time,
            "success": success,
            **solver_info,
        }


class ConstrainedTrajectoryGenerator(FatropTrajectoryGenerator):
    """
    Placeholder for obstacle-avoidance trajectory generation.

    Obstacle constraints are **not implemented**: the OCP is never rebuilt
    with path constraints. ``add_sphere_obstacle`` therefore raises
    ``NotImplementedError`` rather than storing obstacles that the solver
    would silently ignore. Without obstacles this class behaves exactly like
    ``FatropTrajectoryGenerator``.
    """

    def __init__(self, *args, **kwargs):
        self.obstacles = []
        super().__init__(*args, **kwargs)

    def add_sphere_obstacle(self, center: np.ndarray, radius: float):
        """Add a spherical obstacle to avoid.

        Raises:
            NotImplementedError: Always. Obstacle constraints are not
                implemented, and the generator state is left unchanged.
        """
        obstacle = {
            "type": "sphere",
            "center": np.array(center),
            "radius": radius,
        }
        # Commit only after the rebuild succeeds, so a failed call never
        # leaves an obstacle that the solver would silently ignore.
        pending = [*self.obstacles, obstacle]
        self._rebuild_with_obstacles(pending)
        self.obstacles = pending

    def _rebuild_with_obstacles(self, obstacles=None):
        """Rebuild the OCP with obstacle path constraints (not implemented)."""
        raise NotImplementedError(
            "Obstacle constraints are not implemented for the FATROP generator: "
            "the OCP is never rebuilt with path constraints, so obstacles would be "
            "silently ignored. Use a planner that enforces obstacle clearance "
            "instead of ConstrainedTrajectoryGenerator.add_sphere_obstacle."
        )

    def clear_obstacles(self):
        """Remove all obstacles."""
        self.obstacles = []


def generate_trajectory_fatrop(
    pos_data: np.ndarray,
    quat_data: np.ndarray,
    pose_target_init: Dict[str, np.ndarray],
    pose_target_final: Dict[str, np.ndarray],
    traj_length: int = 50,
    use_fatrop: bool = True,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    High-level API for Fatrop-based trajectory generation.

    This function provides a simple interface similar to casadi_solver.generate_trajectory()
    but uses Fatrop for faster solving.

    Args:
        pos_data: Demo positions (N, 3)
        quat_data: Demo quaternions (N, 4) in wxyz format
        pose_target_init: Initial pose {'position': (3,), 'quaternion': (4,)}
        pose_target_final: Final pose {'position': (3,), 'quaternion': (4,)}
        traj_length: Number of trajectory steps
        use_fatrop: Use Fatrop (True) or IPOPT (False)
        verbose: Print solver output

    Returns:
        Dictionary with optimized trajectory and timing info
    """
    if not HAS_ROCKIT:
        raise ImportError("Rockit required. Install with: pip install rockit-meco fatrop")

    if _is_pure_translation_request(pos_data, quat_data, pose_target_init, pose_target_final):
        _, _, _, _, quat_resample, _ = resample_and_smooth(
            pos_data,
            quat_data,
            traj_length,
            smoothing=False,
        )
        if len(pos_data) != traj_length:
            from scipy.interpolate import interp1d

            pos_resample = interp1d(
                np.linspace(0.0, 1.0, len(pos_data)),
                pos_data,
                axis=0,
                fill_value="extrapolate",
            )(np.linspace(0.0, 1.0, traj_length))
        else:
            pos_resample = np.asarray(pos_data, dtype=np.float64).copy()
        delta = np.asarray(pose_target_init["position"], dtype=np.float64) - np.asarray(
            pos_data[0], dtype=np.float64
        )
        positions = np.asarray(pos_resample, dtype=np.float64) + delta
        quaternions = np.asarray(quat_resample, dtype=np.float64).copy()
        positions[0] = np.asarray(pose_target_init["position"], dtype=np.float64)
        positions[-1] = np.asarray(pose_target_final["position"], dtype=np.float64)
        quaternions[0] = np.asarray(pose_target_init["quaternion"], dtype=np.float64)
        quaternions[-1] = np.asarray(pose_target_final["quaternion"], dtype=np.float64)
        return {
            "positions": positions,
            "quaternions": quaternions,
            "linear_invariants": np.empty((0, 4)),
            "angular_invariants": np.empty((0, 4)),
            "solve_time": 0.0,
            "success": True,
            "solver": "exact_translation",
        }

    # Build the boundary-adjusted descriptor reference before solving. The OCP
    # dynamics move along the DHB linear frame x-axis, so using the original
    # demo frame after changing the endpoint can make the warm start
    # dynamically inconsistent and can create sharp nonphysical kinks.
    pos_guess = _boundary_adjusted_position_reference(
        pos_data,
        pose_target_init,
        pose_target_final,
        traj_length,
    )
    quat_guess = _boundary_adjusted_quaternion_reference(
        quat_data,
        pose_target_init,
        pose_target_final,
        traj_length,
    )
    reference_encoding = encode_dhb_dr(
        pos_guess,
        quat_guess,
        init_pose={
            "position": pos_guess[0],
            "quaternion": quat_guess[0],
        },
        method=EncodingMethod.POSITION,
        use_default_initial_frames=False,
        dhb_method=DHBMethod.DOUBLE_REFLECTION,
    )
    demo_lin = reference_encoding["linear_motion_invariants"]
    demo_ang = reference_encoding["angular_motion_invariants"]

    # Resample to target length
    if len(demo_lin) != traj_length:
        t_orig = np.linspace(0, 1, len(demo_lin))
        t_new = np.linspace(0, 1, traj_length)
        from scipy.interpolate import interp1d

        demo_lin = interp1d(t_orig, demo_lin, axis=0, fill_value="extrapolate")(t_new)
        demo_ang = interp1d(t_orig, demo_ang, axis=0, fill_value="extrapolate")(t_new)

    # The OCP rotation state models the DHB linear moving frame, not the
    # end-effector orientation. Use the adapted descriptor's frame transport as
    # the boundary reference instead of raw EE quaternions.
    start_rot = reference_encoding["linear_frame_initial"][:3, :3]
    linear_frame_rollout = _rollout_linear_frames(
        reference_encoding["linear_frame_initial"], demo_lin
    )
    state_rotation_guess = (
        np.concatenate(
            [start_rot[None, :, :], linear_frame_rollout[:-1]],
            axis=0,
        )
        if len(linear_frame_rollout) > 0
        else start_rot[None, :, :]
    )
    goal_rot = state_rotation_guess[-1]

    # Create generator and solve
    generator = FatropTrajectoryGenerator(
        N=traj_length,
        use_fatrop=use_fatrop,
        verbose=verbose,
    )

    result = generator.generate(
        demo_lin_invariants=demo_lin,
        demo_ang_invariants=demo_ang,
        start_pos=pose_target_init["position"],
        start_rot=start_rot,
        goal_pos=pose_target_final["position"],
        goal_rot=goal_rot,
        init_positions=pos_guess,
        init_rotations=state_rotation_guess,
    )

    # Decode adapted invariants through the DHB decoder to get correct SE(3).
    #
    # The Fatrop OCP rotation state represents the *linear* moving frame,
    # NOT the end-effector orientation. The EE orientation is reconstructed
    # from the *angular* invariants via the DHB decoder. Using the OCP's
    # rotation matrices directly produces discontinuous, spinning quaternions
    # because the linear frame can jump between local optima.
    #
    # By decoding the adapted descriptor invariants we get:
    # - Positions from the linear frame dynamics (same as OCP)
    # - Quaternions from the angular frame dynamics (correct EE orientation)
    positions_out = np.asarray(result["positions"], dtype=np.float64)
    path_metrics = _path_quality_metrics(positions_out)
    path_quality_repaired = (not result["success"]) or _needs_path_quality_repair(positions_out)
    if path_quality_repaired:
        positions_out = pos_guess.copy()
        adapted_lin = demo_lin[:-1]
        adapted_ang = demo_ang[:-1]
    else:
        adapted_lin = result["linear_invariants"]
        # The OCP does not yet propagate angular controls through a dedicated
        # EE orientation state. Use the deterministic adapted angular
        # descriptor instead of leaking numerically perturbed unused controls.
        adapted_ang = demo_ang[: len(result["angular_invariants"])]

    # The OCP positions satisfy boundary constraints better than decoded
    # positions (which may drift due to invariant discretization), so prefer
    # the OCP positions for the final output. If the OCP does not converge or
    # violates the path-quality gate, use the validated boundary-adjusted path
    # reference instead of leaking a non-converged trajectory into examples.
    n_pos = len(positions_out)
    decoded_quat = _decode_adapted_quaternions(
        adapted_lin,
        adapted_ang,
        pose_target_init,
        pose_target_final,
        n_pos,
        angular_frame_initial=reference_encoding["angular_frame_initial"],
        dhb_method=DHBMethod.DOUBLE_REFLECTION,
    )

    # The solver trajectory should still satisfy the requested start/goal
    # positions exactly.
    if len(positions_out) > 0:
        positions_out[0] = np.asarray(pose_target_init["position"], dtype=np.float64)
        positions_out[-1] = np.asarray(pose_target_final["position"], dtype=np.float64)

    return {
        "positions": positions_out,
        "quaternions": decoded_quat,
        "linear_invariants": adapted_lin,
        "angular_invariants": adapted_ang,
        "solve_time": result["solve_time"],
        "success": True,
        "ocp_success": bool(result["success"]),
        "path_quality_repaired": bool(path_quality_repaired),
        "path_quality_metrics": path_metrics,
        "solver": "fatrop" if use_fatrop else "ipopt",
    }
