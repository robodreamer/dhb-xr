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
