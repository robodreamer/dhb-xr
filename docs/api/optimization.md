# Trajectory Optimization

The main entry point is `generate_trajectory`. It adapts a demonstration
trajectory to a requested start and goal pose, then reports which backend was
requested and which solver path actually ran.

## Backend Selection

Use `backend="auto"` for normal single-trajectory generation. It prefers FATROP
when the optional Rockit/FATROP stack is importable. Fallback to slower IPOPT or
interpolation is disabled by default; set `allow_fallback=True` only when an
exploratory run should continue after a preferred backend is unavailable.

| Backend | Use when | Notes |
| --- | --- | --- |
| `auto` | Production default | Uses FATROP when available. |
| `fatrop` | Require the structured OCP solver | Raises unless FATROP succeeds or `allow_fallback=True`. |
| `cusadi` | Boundary adaptation plus fixed-horizon CusADi decode | Exact GPU decode is optional and falls back to CPU by default. |
| `ipopt` | Legacy CasADi/IPOPT behavior | Useful for comparisons and fallback studies. |
| `interpolation` | Deterministic resample/decode baseline | No nonlinear solver dependency. |

```python
from dhb_xr.optimization import generate_trajectory

result = generate_trajectory(
    demo_positions,
    demo_quaternions,
    pose_target_init={"position": start_pos, "quaternion": start_quat},
    pose_target_final={"position": goal_pos, "quaternion": goal_quat},
    traj_length=100,
    backend="auto",
)

print(result["requested_backend"], result["solver"])
```

## CusADi Decode Policy

CusADi decode is fixed-horizon by design. DHB-XR ships artifacts and generated
CUDA source for sample horizons `50`, `80`, `100`, `150`, and `200`. Build
compiled libraries only when the machine needs GPU decode:

```bash
python -m dhb_xr.optimization.build_cusadi_decode --horizons 50 80 100 150 200
```

Runtime controls:

- `cusadi_decode="auto"`: use GPU decode when all assets are available,
  otherwise use CPU fallback.
- `cusadi_decode="gpu_required"`: require a matching compiled library and CUDA
  execution.
- `cusadi_decode_horizon="auto"`: select the exact sample horizon from
  `traj_length`.
- `cusadi_decode_horizon=100`: require a specific fixed sample horizon.
- `cusadi_decode_fallback="cpu"`: default CPU fallback.
- `cusadi_decode_fallback="error"`: raise instead of falling back.
- `cusadi_decode_library_dir=...`: load prebuilt libraries from a custom
  directory instead of the default dhb_xr cache.

```python
result = generate_trajectory(
    demo_positions,
    demo_quaternions,
    pose_target_init={"position": start_pos, "quaternion": start_quat},
    pose_target_final={"position": goal_pos, "quaternion": goal_quat},
    traj_length=100,
    backend="cusadi",
    cusadi_decode="gpu_required",
    cusadi_decode_horizon=100,
)

print(result["cusadi_decode"])
print(result["cusadi_decode_library_path"])
```

The result metadata includes `requested_backend`, `solver`, `optimizer_solver`,
`cusadi_decode`, `cusadi_decode_requested_horizon`,
`cusadi_decode_artifact_horizon`, `cusadi_decode_artifact_path`,
`cusadi_decode_library_path`, and `cusadi_decode_fallback_reason` when that path
runs.

See [GPU Decode](../gpu_decode.md) for install, build, cache, and troubleshooting
details.

## Endpoint-Nullspace Bending and Single-Homotopy Shooting

`dhb_xr.optimization.nullspace_bender` bends a demonstrated path away from
obstacles by changing its linear DHB-DR invariants, not its Cartesian points.
A clamped cubic B-spline basis (default `K = 8` functions per channel) acts
on the log step length and on the `ry` and `rz` bend angles, so a
bend is smooth, keeps the twist channel and every orientation invariant, and
is unchanged by a rigid transform of the scene.

- `bend_to_clearance(lin_inv, p0, initial_frame, esdf, goal_position,
  goal_tangent)` takes trust-region Gauss-Newton steps on a clearance
  residual inside the nullspace of the endpoint Jacobian. The endpoint
  residual pins the final position and the final travel direction (rank 5);
  the start position and first segment direction are fixed by construction.
  Each step is followed by Gauss-Newton endpoint corrections, because a
  nullspace step is only first-order exact.
- `shoot_single_homotopy(...)` samples bend parameters around one mean in
  the endpoint nullspace, scores the decoded batch (clearance, endpoint and
  deviation terms), and updates the mean with exponential weights whose
  temperature targets an effective sample size. It averages within one
  homotopy class only; seed each class (for example
  `homotopy_seed(basis, "ry", +0.1)` and `-0.1`) with a separate call.
  The best sample is then polished with `bend_to_clearance`, so endpoints
  are exact.
- `SphereESDF(spheres)` is a reference signed-distance field. Any callable
  `esdf(points) -> (phi, grad)` works.

```python
import numpy as np
from dhb_xr.encoder.dhb_dr import encode_dhb_dr
from dhb_xr.core.types import EncodingMethod
from dhb_xr.optimization import SphereESDF, bend_to_clearance

enc = encode_dhb_dr(positions, quaternions, method=EncodingMethod.POSITION,
                    use_default_initial_frames=False)
lin = enc["linear_motion_invariants"][:-1]          # L rows -> L + 1 positions
frame0 = enc["linear_frame_initial"][:3, :3]
esdf = SphereESDF(np.array([[0.3, 0.04, 0.0, 0.05]]))  # rows [cx, cy, cz, r]

res = bend_to_clearance(lin, positions[0], frame0, esdf, safety_margin_m=0.02)
print(res.converged, res.min_clearance_m, res.endpoint_error_m)
```

With `backend="auto"` the exact Jacobians come from a CasADi graph built by
`export_casadi_decode.build_bend_function(samples, basis)`, which maps
`theta` to positions, the endpoint `[p_N, t_N, y_N]`, its Jacobian and
the position Jacobian. Without CasADi a batched NumPy decoder with central
differences is used. These solvers are local: they find a clearance-feasible
path near the demo or near a class seed, and they do not check robot links,
joint limits or reachability.

`generate_trajectory(..., enable_collision_constraints=True)` raises
`NotImplementedError`: no trajectory backend enforces obstacles. Generate the
trajectory first, then bend it with the functions above.

## API Surface

Public facade:

- `dhb_xr.optimization.generate_trajectory`
- `dhb_xr.optimization.get_optimizer`

FATROP path:

- `dhb_xr.optimization.fatrop_solver.generate_trajectory_fatrop`
- `dhb_xr.optimization.fatrop_solver.FatropTrajectoryGenerator`
- `dhb_xr.optimization.fatrop_solver.ConstrainedTrajectoryGenerator`
- `dhb_xr.optimization.PersistentRelationalFatropRetargeter`

`PersistentRelationalFatropRetargeter` builds one parameterized graph for a
fixed reference and horizon, then accepts new endpoints and ordered
`RelationalPoseAnchor` values through `generate(...)`. Its `dhb` and
`cartesian` modes are matched experimental regularizers. The current shared
quaternion correction means comparisons support a linear-path representation
claim only.

Persistent obstacle slots and warm starts (development preview):

- `dhb_xr.optimization.SphereObstacle`
- `PersistentRelationalFatropRetargeter(..., max_obstacles=K, obstacle_margin=0.0)`
- `generate(..., obstacles=(...), warm_start=False, rti_iterations=None)`

`max_obstacles` pre-allocates sphere slots whose centers, radii, and active
flags are OCP parameters, so obstacles change between requests with no graph
rebuild; unused slots are parked. With obstacles active, step lengths are
bounded and samples clear the radius plus half the step bound, so the whole
piecewise-linear path clears each sphere. `warm_start=True` seeds the solve
with the previous primal solution (FATROP does not consume the passed
multipliers). `rti_iterations` caps the solver at a few iterations for
bounded-latency, usually unconverged updates. Results add `success` (converged
and feasible), `solver_converged`, `solver_iterations`, `solve_attempts`,
`max_constraint_violation`, `raw_endpoint_error_m`, and sample and
piecewise-linear obstacle clearance. See
[Experimental validation](../release_validation.md) for CPU FATROP numbers and
limits.

CusADi path:

- `dhb_xr.optimization.cusadi_solver.CusadiDecodeSpec`
- `dhb_xr.optimization.cusadi_solver.CusadiTrajectoryOptimizer`
- `dhb_xr.optimization.cusadi_solver.batched_decode_dhb_dr`
- `dhb_xr.optimization.build_cusadi_decode.build_cusadi_decode_libraries`

Bending and shooting:

- `dhb_xr.optimization.bend_to_clearance`
- `dhb_xr.optimization.shoot_single_homotopy`
- `dhb_xr.optimization.homotopy_seed`
- `dhb_xr.optimization.BendBasis`, `BendResult`, `ShootResult`, `SphereESDF`
- `dhb_xr.optimization.export_casadi_decode.build_bend_function`
