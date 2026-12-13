# Experimental feature validation notes

!!! warning "Not release-facing evidence"

    This page tracks development-preview primitives and representation
    experiments. Its unit tests and isolated fixtures do not establish simulator
    or robot task performance and are intentionally excluded from the validated
    release highlights.

This page separates software correctness, component behavior, representation
value, and physical-task evidence. Passing a lower layer is required but does
not imply a higher one.

## What the branch adds

| Change | User/research value | Evidence now | Release implication |
| --- | --- | --- | --- |
| Typed primitive contracts and executor with explicit checks and recovery | Makes geometry, gripper semantics, evidence, epochs, and recovery explicit and serializable. | Unit tests plus deterministic end-to-end state-machine example. | Meaningful reusable infrastructure; downstream robot adapters remain responsible for command realization and safety. |
| Analytic sources and common portfolio gates | Gives cheap baselines and forces matched evaluation across proposal sources. | Deterministic direct-path negative control and detour positive control. | Strong experimental hygiene; not evidence that DHB is better. |
| Demonstration ingestion, segmentation, and memory | Keeps source dataset, license, action convention, and test history without silently treating every change point as a named skill. | Contract, round-trip, retrieval, and segmentation tests. | Useful foundation, but dataset-scale retrieval quality and curation cost are still unmeasured. |
| Raw-SE(3) endpoint and relational controls | Prevents comparisons against weak replay baselines. | Included in isolated synthetic screens. | Increases scientific credibility even when the control wins; should remain in future evaluations. |
| Persistent matched relational FATROP | Reuses one parameterized solve surface and compares DHB versus Cartesian regularization under matched structure. | Solver tests and exploratory oracle-anchor benchmark. | Potential runtime and representation value; current orientation policy limits the scientific claim to linear path geometry. |
| Persistent FATROP obstacle slots, warm starts, and capped updates | Moves sphere obstacles between requests with no OCP rebuild, and cuts repeated-request latency with primal warm starts. | Unit and real CPU FATROP tests plus an exploratory tracking screen (below). | Path-level sphere clearance only; capped 1-3 iteration updates are unconverged previews, not certified motions. |
| Obstacle-relative detour templates, analytical arm proxy, and certifier handoff | Proposes several hand paths in different homotopy classes around obstacles, filters them with a cheap elbow-capsule model, and hands the best few to a downstream whole-body certifier through a typed, serializable contract. | Unit tests plus synthetic sphere-scene screens (below). | Hand-path and arm-proxy clearance only; whole-body collision, joint limits, and balance stay with the downstream certifier. |
| Closed-loop simulation benchmark | Measures task success for the whole loop (retrieve, retarget, detour, track, re-plan) against spline and relative-action-chunk baselines on identical episodes. | Kinematic closed-loop simulation with an analytical arm proxy, 600 episodes per policy (below). | Simulation evidence for the obstacle-avoidance layer; not a physics simulator, robot, or learned-policy result. |
| VLA relative-action positioning | Treats initial-frame relative SE(3) chunks as a strong invariant baseline and states what DHB-XR adds around them. | Algebraic invariance argument, runnable frame-transform fixture, and package capability matrix. | Supports a systems-integration claim only; a matched learned-policy study is still required before claiming better VLA success or data efficiency. |
| Lazy package exports | Keeps contract/executor imports free of plotting and solver stacks. | Import-isolation tests. | Clear integration value for lightweight consumers and deployment processes. |
| Dense oriented-payload gate | Screens orientation-dependent payload/fixture interference. | Scalar/vector parity and benchmark coverage. | Better than TCP-only clearance, but still excludes robot links, swept continuous time, and dynamics. |

These items remain development previews until the evidence required by their
claim level is available. Package metadata validation is independent of their
promotion status.

## Evidence ladder

```mermaid
flowchart LR
    A[Contract and unit tests] --> B[Deterministic component examples]
    B --> C[Matched isolated benchmarks]
    C --> D[Robot-feasibility simulation]
    D --> E[Estimated-perception task trials]
    E --> F[Real-robot verification]

    A -. proves .-> A1[software behavior]
    C -. can support .-> C1[bounded representation claim]
    F -. can support .-> F1[deployment evidence]
```

## Reproducible local checks

Run the dependency-light layer first:

```bash
pixi run pytest -q
pixi run mkdocs build --strict
pixi run primitive-example
pixi run primitive-benchmark \
  --output artifacts/primitive-portfolio.json \
  --figure artifacts/primitive-portfolio.svg
```

The JSON is the auditable result; the SVG is a review aid showing representative
path geometry, all-gate acceptance, and request latency. Regenerate a figure
from a saved report without rerunning a solver:

```bash
PYTHONPATH=src pixi run python examples/plot_primitive_benchmark.py \
  artifacts/primitive-portfolio.json \
  --output artifacts/primitive-portfolio.png
```

Run the closed-loop simulation benchmark (NumPy/SciPy only, default
environment; about 4 minutes for the full protocol below on one CPU core):

```bash
PYTHONPATH=src pixi run python examples/benchmark_closed_loop.py \
  --episodes 50 --seeds 20261212 20261213 20261214 --ablations \
  --output artifacts/closed-loop.json
```

Run the optional solver layers in their declared environments:

```bash
pixi run -e cuda retarget-isolation \
  --trials 20 \
  --output artifacts/retarget-isolation.json \
  --figure artifacts/retarget-isolation.svg

pixi run -e fatrop relational-retarget \
  --hard-trials 60 \
  --easy-trials 20 \
  --output artifacts/relational-retarget.json \
  --figure artifacts/relational-retarget.svg
```

Record the Git commit, dependency lock hash, OS/CPU/GPU, solver, warm-up policy,
seed, sample horizon, and raw JSON alongside published numbers. Treat build
latency separately from steady-state request latency.

## FATROP solver guard rails

The FATROP generators fail fast, rather than silently ignoring unsupported
inputs. These are API-level guards covered by CPU-only tests; they do not add
solver capability.

| Input | Behavior | Why |
| --- | --- | --- |
| `ConstrainedTrajectoryGenerator.add_sphere_obstacle(...)` | Raises `NotImplementedError`; no obstacle is stored. | The OCP is never rebuilt with path constraints, so obstacles used to be stored and ignored. |
| `FatropTrajectoryGenerator(w_smoothness=...)` | Default is now `0.0`; any non-zero value raises `NotImplementedError`. | No smoothness term exists in the objective, so the previous default of `0.01` had no effect. |
| `compile_repeated_solve=True` without `enable_relational_anchors=True` | Raises `ValueError`. | The compiled solve function takes the relational-anchor parameters as inputs. |
| `max_obstacles > 0` without `compile_repeated_solve=True`, or obstacle, `warm_start`, or `max_iter` arguments on the non-compiled path | Raises `ValueError`. | Obstacle slots and warm starts live on the persistent solver only. |
| `dt` parameter | Internal only; held at `1/N` and unused by the dynamics and objective. Paths carry no timing. | Kept so the transcribed parameter layout is stable. |
| `u_ang` (angular invariants) | Cost-only; reproduces the demo angular invariants. | It is not part of the dynamics, so orientation is not solved. `R_end` pins the linear moving frame, not the tool. |

Persistent solves (`compile_repeated_solve=True`, used by
`PersistentRelationalFatropRetargeter`) build the graph once and then reuse it.
By default every request is still a cold interior-point solve seeded with the
boundary-adjusted reference. Warm starts are opt-in and are covered in the next
section. Report build time and steady-state request latency separately, as in
the claim matrix below.

## Persistent obstacle slots, warm starts, and capped updates

`PersistentRelationalFatropRetargeter(max_obstacles=K)` adds `K` sphere
obstacle slots to the one transcribed graph. Centers, radii, and 0/1 active
flags are OCP parameters, so adding, moving, or removing obstacles between
requests never rebuilds the OCP (`ocp_build_count` stays 1). Unused slots are
parked as the constant row `-1 <= 0`.

| Behavior | What is enforced or reported |
| --- | --- |
| Clearance | While any obstacle is active, each step length is bounded by `L` (1.5 times the longest reference step by default) and every interior sample clears `r + L/2`, so the whole piecewise-linear path clears `r`. This is conservative by up to `L/2`. The start and goal must also clear `r + L/2`, and relational anchors must lie outside the obstacles (`ValueError` otherwise). |
| Cold requests with obstacles | Solve the obstacle-free problem on the same graph, then warm start with the slots active (`obstacle_seed_mu_inits`, tried in order), then fall back to a plain cold solve. `solve_attempts` lists every attempt; `solve_time` and `solver_iterations` sum them. |
| `warm_start=True` | Seeds the solve with the previous primal solution and a small initial barrier parameter (1e-6 for `dhb`, 1e-2 for `cartesian`). A failed warm solve falls back to the cold strategy. |
| Dual warm start | The previous multipliers are passed as `lam_g0`, but CasADi's FATROP plugin does not consume them: iterates are bit-identical with and without them. The effective FATROP warm start is primal only. IPOPT (`use_fatrop=False`) does consume them. |
| `rti_iterations=k` | Caps the solver at `k` interior-point iterations from the previous solution. This is a real-time-iteration style update, not a single-QP SQP-RTI step, and it is usually unconverged (`success` is False). The iterate is kept as the next warm start. The first call with a new iteration cap or barrier value builds one more CasADi solver on the same transcribed problem (about 78 ms in the setup below); the OCP is not rebuilt. |
| `success` | Requires solver convergence and every constraint row within `feasibility_tol` (1e-6). The solver flag alone is `solver_converged`, because FATROP can report convergence with boundary rows still violated. |

The compiled path now calls `nlpsol` directly on the transcribed problem
instead of going through `Opti.to_function`, which exposes the status, the
iteration count, and the multipliers. On 20 seeded requests without obstacles,
positions are bit-identical to the previous implementation in both modes.

### CPU FATROP measurements

Exploratory screen, not a confirmatory benchmark. Setup: 40 samples, a 0.6 m
arc-shaped reference, one mid-path relational anchor, CasADi 3.7.2 FATROP and
Rockit 0.6.7 on an 8-vCPU Intel Xeon. The warm-start barrier defaults and the
seed order were picked on tracking scenario A and obstacle seed 7. Scenario B
and obstacle seed 11 were not used for tuning.

| Check | `dhb` | `cartesian` |
| --- | --- | --- |
| Build time, 0 slots / 4 slots | 0.98 s / 1.29 s | 0.97 s / 1.31 s |
| Parked 3- or 4-slot graph vs `max_obstacles=0`, max position difference | 1.1e-11 m | 5.9e-12 m |
| One 4 cm sphere on the path: clearance before, then sample / piecewise-linear clearance after | -31.4 mm, then +13.6 / +11.9 mm | -40.0 mm, then +13.6 / +11.9 mm |
| 40 random 1-2 sphere scenes (seed 11): successful solves | 39/40 | 40/40 |
| Same scenes: minimum piecewise-linear clearance of the successful solves | +11.1 mm | +11.1 mm |
| Same scenes: request time median / p95, including seed solves | 34.6 / 75.6 ms | 45.4 / 225.9 ms |
| Same scenes: largest anchor error / raw endpoint error | 3.3 mm / 6.4e-14 m | 4.4 mm / 3.2e-12 m |

Tracking: 30 requests, each solved after the previous one. In scenario A the
goal drifts 2.2 mm and one 4 cm sphere drifts 1 mm per request. In scenario B
the goal drifts 1.8 mm per request, one 3.5 cm sphere drifts 1.5 mm, and a
second 2 cm sphere is fixed. Cold and warm cells list median latency, median
iterations, and successful requests. Capped (RTI) cells list median latency,
successful requests, the worst raw endpoint error, and the minimum
piecewise-linear clearance.

| Scenario, mode | Cold | Warm | RTI k = 1 | RTI k = 3 |
| --- | --- | --- | --- | --- |
| A, `dhb` | 27.7 ms, 49 it, 30/30 | 8.2 ms, 13 it, 30/30 | 2.4 ms, 0/30; 2.8e-5 m; +14 mm | 3.7 ms, 0/30; 7.2e-8 m; +14 mm |
| A, `cartesian` | 33.7 ms, 52.5 it, 30/30 | 14.4 ms, 23 it, 30/30 | 3.0 ms, 0/30; 6.2 cm; -15 mm | 3.9 ms, 0/30; 3.2 cm; +1.0 mm |
| B, `dhb` | 37.1 ms, 72 it, 30/30 | 9.8 ms, 18 it, 30/30 | 2.5 ms, 0/30; 2.0 mm; +12 mm | 3.6 ms, 0/30; 0.9 mm; +13 mm |
| B, `cartesian` | 37.9 ms, 63 it, 30/30 | 14.6 ms, 25 it, 30/30 | 2.6 ms, 0/30; 3.6 cm; -33 mm | 4.0 ms, 0/30; 9.8 mm; -33 mm |

Reading the results:

- Warm starts are 2.3 to 3.8 times faster than cold solves at the same success
  rate. In `cartesian` mode the warm solution matches the cold optimum to
  about 1e-12 m. In `dhb` mode a warm start can settle in a different local
  solution with nearly the same objective: in scenario A the median position
  difference from the cold solve is 2.3 cm.
- Capped updates of 1 to 3 iterations run in 2.4 to 4.0 ms but are not
  converged. In `dhb` mode they kept positive clearance in both scenarios;
  they differ from the converged solution by 4 to 14 cm, and in scenario B the
  raw endpoint error reaches 2 mm. In `cartesian` mode they violated
  obstacle and endpoint constraints by centimeters. Treat capped updates as
  bounded-latency previews that must be followed by a converged solve or an
  external safety check, and do not use them in `cartesian` mode.
- These are TCP-path spheres only: no robot links, swept volumes, or dynamics.

## Detour templates, arm proxy, and certifier handoff

Synthetic sphere scenes on CPU (NumPy only), 80-sample hand paths, 2 cm hand
safety margin. These are isolated component checks, not task evidence.

| Check | Setup | Result |
| --- | --- | --- |
| Detour SE(3) invariance | 1, 2 and 3 spheres (6, 36 and 216 template candidates), 100 random rigid transforms each | max relative position error 3.2e-15 m, max segment-tangent error 8.8e-14, clearance difference 4.8e-16 m; same candidate ids and homotopy labels |
| Detour boundary | all candidates above | endpoint error 0.0 m; start and goal segment directions unchanged (0.0); every candidate clears the 2 cm margin |
| Arm-proxy accuracy | 200 random scenes, 13 swivel angles, 6 query points per link, vs exact capsule-sphere distance | median error 0.42 mm, p99 10.4 mm, max 27.6 mm (sampling can only overestimate); dense 201-point sampling agrees with the exact distance |
| Arm-proxy false negatives | same pairs (83,851 of 208,000 colliding) | raw sampling 1.85%; default conservative mode 0 (it underestimates by at most 30 mm) |
| Swivel avoidance | 500 scenes where the hand clears 2 cm but the nominal elbow-down arm collides | 500 of 500 collision-free after the swivel sweep, all confirmed with exact distances |
| Arm-proxy runtime | 80 samples, 13 swivel angles | 3.4 ms median per path |
| Top-K diversity | 50 scenes with 2 to 3 spheres, 4 templates, arm proxy on, K = 8 | median 8 distinct classes (minimum 4, mean 7.4); every scene got min(8, feasible classes) distinct classes; median 55 ms per scene including all candidates |
| Handoff round trip | every selected handoff | JSON round trip is exact |

Limits: the sector label is a geometric proxy for the homotopy class around
each blocked run, not a topological invariant of the scene. Templates move
positions only (orientations are carried over), windows never include the
first or last segment, and a blocked start or goal raises `DetourError`. The
arm proxy has no IK, joint limits, self-collision, or balance model and treats
the hand point as the wrist centre.

## Closed-loop simulation benchmark

`dhb_xr.benchmarks.closed_loop` measures task success for the whole loop
rather than representation error alone. Every policy runs on the same
episodes and seeds, with one shared reactive tracker, perception stream,
time-scaling rule and success predicate. It needs NumPy and SciPy only.

**Protocol (fixed before the reported run).**

- Simulation: a point end effector with orientation, tracked at 100 Hz by a
  velocity-bounded PD law with feedforward (0.8 m/s, 3 rad/s, 4 m/s²) and a
  30 ms first-order actuator lag. Perception updates at 20 Hz with 2 mm
  centre noise. A two-link arm proxy (0.30 m and 0.28 m links, 5 cm and 4 cm
  capsules) hangs from a fixed shoulder. Its elbow swivel is chosen after the
  run by the same resolver for every policy, using exact capsule-sphere
  distances.
- Six synthetic skills (pick-place, pour, shelf insert, side sweep, hook
  place, lift-turn), each a 2.5 s demonstration with its own wrist motion.
- Scenarios, 50 episodes per scenario and seed, seeds 20261212 (also used
  while developing the policies), 20261213 and 20261214:
    - `novel_pose`: random start pose (yaw over the full circle, tilt up to
      20°, anywhere in a reachable shell), with the goal object moved up to
      6 cm and turned up to ±30°.
    - `speed_shift`: the same at tempo 0.6×, 0.8×, 1.25× or 1.6×.
    - `static_obstacle`: one or two spheres known at t = 0.
    - `dynamic_obstacle`: a sphere that appears at 25–40% of the episode.
      Half of them then drift at 4–10 cm/s.
- Obstacles are centred between the demonstrated shape and the straight
  start-goal line at the same progress, sized to block both.
- Success: final position error ≤ 10 mm and orientation error ≤ 5° at the
  end of the time budget (duration / tempo + 0.6 s), no hand collision
  (hand radius 4.5 cm), no arm-proxy collision, and every sample within
  reach.

**Policies.**

- **`dhb_xr_stack`**:
    - Retrieves the skill from a noisy observation (2 mm, 1°) of it at
      another pose, speed and sampling. The retrieval key is the roll-invariant
      `MotionDatabase` ranking of linear DHB-DR invariants at 24 arc-length
      knots.
    - Decodes the skill's DHB-DR invariants at the start pose, then pins the
      new goal position and approach direction with `bend_to_clearance` in the
      endpoint nullspace. The orientation residual to the goal is blended in.
    - Avoids obstacles with `propose_detour_candidates` (six templates), the
      analytical arm proxy and `select_homotopy_diverse_top_k` (K = 4), and
      executes the first ranked candidate.
    - Re-plans from the current state when perceived obstacles change. If the
      hand is already inside the margin, it first steps out along the field
      gradient.
- **`spline_baseline`**:
    - A clamped cubic spline from the current position (and velocity
      direction) through a 6 cm pre-goal point on the task's approach axis.
    - Up to six clearance via points around blocking spheres, trying 7 push
      directions × 3 offsets and keeping the shortest clear spline.
    - The same escape step and re-planning trigger as the stack, and a SLERP
      for orientation.
- **`action_chunk_baseline`**:
    - Nearest-neighbour relative action chunks from the *true* skill's
      demonstration. It is given the oracle skill identity, while the stack
      must retrieve it.
    - Chunks are expressed in the goal (object) frame, 0.32 s long,
      regenerated every 0.2 s and on every obstacle change, with a ramped
      correction toward the demonstration.
    - A potential-field layer with tangential sliding acts at chunk
      boundaries.
- **`spline_arm_proxy`** (ablation): the spline baseline, but via-point
  directions that fail the same arm proxy are ranked last.

All planners see spheres grown by the hand radius and swept over a 0.4 s
look-ahead, and keep a 1.5 cm planning margin.

**Results** (3 seeds × 50 episodes per scenario; Wilson 95% intervals):

| Scenario (n) | `dhb_xr_stack` | `spline_baseline` | `action_chunk_baseline` | `spline_arm_proxy` (ablation) |
| --- | --- | --- | --- | --- |
| novel_pose (150) | 100.0% (97.5–100) | 100.0% (97.5–100) | 100.0% (97.5–100) | 100.0% (97.5–100) |
| speed_shift (150) | 100.0% (97.5–100) | 100.0% (97.5–100) | 100.0% (97.5–100) | 100.0% (97.5–100) |
| static_obstacle (150) | **90.7%** (84.9–94.4) | 46.0% (38.2–54.0) | 9.3% (5.6–15.1) | 50.0% (42.1–57.9) |
| dynamic_obstacle (150) | **71.3%** (63.6–78.0) | 26.7% (20.2–34.3) | 16.7% (11.6–23.4) | 28.0% (21.4–35.7) |
| overall (600) | **90.5%** (87.9–92.6) | 68.2% (64.3–71.8) | 56.5% (52.5–60.4) | 69.5% (65.7–73.1) |

On the two seeds not used during development (400 episodes per policy), the
overall success rates are: `dhb_xr_stack` 90.2%, `spline_baseline` 67.5%,
`action_chunk_baseline` 54.5% and `spline_arm_proxy` 68.8%. Per obstacle
scenario they are:

- static: 91.0%, 43.0%, 5.0% and 46.0%.
- dynamic: 70.0%, 27.0%, 13.0% and 29.0%.

| Metric | `dhb_xr_stack` | `spline_baseline` | `action_chunk_baseline` |
| --- | --- | --- | --- |
| Hand / arm collision-free, static | 100% / 90.7% | 84.0% / 47.3% | 100% / 71.3% |
| Hand / arm collision-free, dynamic | 80.7% / 76.7% | 59.3% / 42.7% | 58.7% / 40.0% |
| Reached goal within tolerance, static / dynamic | 100% / 94.0% | 92.7% / 66.0% | 18.7% / 46.0% |
| Median min hand / arm clearance, static (mm) | 17.5 / 19.6 | 18.5 / -4.1 | 47.5 / 20.6 |
| Median min hand / arm clearance, dynamic (mm) | 17.4 / 19.4 | 6.7 / -7.3 | 23.2 / -15.8 |
| Worst min hand / arm clearance, all (mm) | -55.0 / -55.3 | -62.6 / -94.9 | -107.3 / -114.2 |
| Final position error median / p95, all (mm) | 0.00 / 0.1 | 0.00 / 64.5 | 0.11 / 365.6 |
| Final orientation error p95, all (deg) | 0.02 | 4.02 | 59.65 |
| Re-plan latency p50 / p95 (ms) | 26.3 / 28.7 | 24.0 / 26.4 | 0.5 / 0.7 per chunk |
| Initial plan p50 / p95 (ms) | 33.9 / 61.8 | 1.1 / 24.6 | 0.6 / 0.8 |

The `spline_arm_proxy` ablation re-plans in 190 / 208 ms (p50 / p95).

Skill retrieval was top-1 in 599 of 600 episodes; the one miss
(`hook_place` retrieved as `pick_place`) still succeeded. Latencies are
wall-clock time on one CPU core, measured while the simulation pauses; they
are not injected as delay. Every other number is deterministic for a given
seed.

**Where each method shines and where it does not.**

- Without obstacles, all three policies succeed in every episode,
  including at 1.6× tempo. That holds even though the chunk policy is
  open-loop between chunks and the spline knows nothing about the skill's
  shape. The spline plans fastest (1.1 ms) and the chunk policy is the
  cheapest per cycle (0.5 ms). DHB-XR's initial plan costs about 34 ms
  (retrieval plus the endpoint bend). This benchmark's success predicate
  does not reward reproducing the demonstrated shape, so these scenarios do
  not separate the methods.
- With obstacles, DHB-XR's advantage comes mainly from the arm:
    - 49 of the spline baseline's 81 static failures are arm-proxy
      collisions with a clear hand path. Ranking its via points with the
      same arm proxy recovers only 6 of them, because a single via point
      leaves few homotopy choices. Six detour templates and an arm-scored
      top-K give the stack more choices.
    - The chunk policy keeps the hand clear of static spheres (100%), but
      its potential field stalls in front of them: 122 of its 136 static
      failures never reach the goal (93 of them without any collision).
- DHB-XR's own limits:
    - Moving obstacles remain hard. 29 of its 43 dynamic failures include a
      hand collision. The simulation has no reactive layer below the 20 Hz
      re-planner, for any policy.
    - All 14 of its static failures are arm-proxy collisions on executed
      detours that had passed arm screening. Selection only requires
      non-negative arm clearance on the planned path, with no arm margin, so
      tracking deviation and the evaluator's elbow-swivel resolver leave
      violations of 2–39 mm. An arm margin, or a real certifier, is the
      obvious next step.
    - The executed candidate is the first ranked one. A real whole-body
      certifier would pick the first certified candidate.
- Retrieval uses the linear (path-shape) invariants only. Including the
  angular channel gave 74% top-1 on rotated, time-warped, noise-free
  queries. The likely cause is that these skills have stretches of zero
  angular rate, where the angular-frame gauge is undefined. With 2 mm noise,
  coarser knots were more robust (100% at 24 knots versus 81% at 60 knots,
  300 queries).

**Not covered.** This is a kinematic simulation with an analytical arm
proxy, not a physics simulator or a robot:

- no contacts, grasping, joint limits, IK, self-collision or dynamics beyond
  the tracker bounds;
- spheres only;
- perception is noisy obstacle centres with exact radii and velocities;
- the skills are synthetic.

The chunk baseline is nearest-neighbour replay, not a learned VLA policy.
The page's optional method D (a chunk policy conditioned on the DHB path),
bimanual tasks and scale shifts are not implemented.

## Claim-to-benchmark matrix

| Claim | Required comparison | Primary metric | Necessary control |
| --- | --- | --- | --- |
| Contracts are integration-ready | Serialize/restore and execute the same program | Exact round trip and terminal trace | Dependency-light import process |
| Portfolio accounting is fair | Every source receives the same request and gates | Per-source errors, acceptance, gate reasons, latency | Direct minimum-jerk negative control |
| DHB reuse adds geometric value | Matched information and compute across reuse methods | Paired all-gate acceptance with confidence interval | Endpoint-corrected and relational raw-SE(3) replay |
| Persistence improves deployment latency | Build once, solve repeated requests | Build time and warm steady-state p50/p95 separately | Rebuild-per-request solver |
| Motion is robot-feasible | Same embodiment/controller and collision model | IK success, link clearance, constraint violations | Fresh planner and raw-Cartesian constrained OCP |
| Motion improves manipulation | Frozen tasks and estimated observations | Task success, grasp retention, forbidden contact, retries | Rigid replay, analytic portfolio, learned source |

## Release gates

- All tests and strict docs build pass in a clean checkout.
- Wheel and sdist install into clean environments; base import does not pull
  optional solver/plotting stacks.
- Every public primitive symbol is listed in the API reference.
- Example commands write versioned JSON with explicit maturity and claim
  boundaries; visualizations are derived from those reports.
- Confirmatory results use a protocol frozen before trials and do not reuse
  exploratory seeds for tuning.
- `planned`, `sim_verified`, and `real_verified` evidence remain separate in
  reports, memory, docs, and release claims.
