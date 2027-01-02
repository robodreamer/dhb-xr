# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.6.2] - 2027-01-02

### Fixed
- Restored broken f-strings and unterminated string literals in
  `examples/trajectory_adaptation.py` and `examples/gpu_batch_optimization.py`
  that raised `SyntaxError` on import (including the v0.6.1 PyPI examples).

### Changed
- Pin CasADi to `>=3.5,<3.8` across optional extras and pixi environments.
  FATROP tests pass on CasADi 3.7.2, but CasADi 3.8.2 can fail or hang in the
  FATROP path.

### Development
- CI now runs `python -m compileall` on every file under `examples/` and a fast
  CPU smoke run of `trajectory_adaptation`, `gpu_batch_optimization`,
  `basic_encoding`, and `frame_invariance`.
- Add `pytest-timeout` with a 120s per-test timeout so FATROP/CasADi hangs fail
  instead of blocking the runner.

## [0.6.1] - 2026-12-28

### Changed
- Relicensed the project from MIT to Apache-2.0 going forward. Prior published
  releases through `v0.6.0` remain MIT.

### Documentation
- Added `CITATION.cff` and a README citation section so DHB-XR can be cited
  from the repository metadata.
- Linked the project page from the README and the documentation home.
- Replaced expired LIBERO Box download URLs with the official LIBERO Hugging
  Face dataset download path.
- Documented that roll-invariant retrieval is the default for the motion
  database.
- Updated the project page with v0.6.0 formulation notes, an interactive
  explainer, and the technical manuscript.

### Development
- Adopted factory-core CI gates for evidence bundles, shadow review, and
  commit identity.
- Re-pinned factory-core to v0.5.0 and added the CI parity table, delegated
  merge rules, and the pull request Evidence Bundle template.

## [0.6.0] - 2026-12-12

### Migration / Behavior Changes
- **Trajectory-relative initial frames by default.** `MotionDatabase`,
  `PrimitiveMemory`, capsule descriptors
  (`build_multiscale_dhb_descriptor`), and `BatchedTrajectoryOptimizer` now
  encode with trajectory-relative initial frames, so each trajectory has `N`
  invariant rows instead of `N + 2`. Artifacts saved in the legacy mode still
  load and stay queryable; pass `use_default_initial_frames=True` to restore
  the legacy identity-axis encoding.
- **Retrieval ranks by roll-invariant distance by default** for
  `MotionDatabase` (without FAISS) and `PrimitiveMemory`; pass
  `retrieval_metric="l2"` to keep the previous ranking. Files saved without a
  recorded metric load with `"l2"`.
- **Silent no-ops now fail fast.** `add_sphere_obstacle`, a non-zero
  `w_smoothness`, `compile_repeated_solve` without relational anchors, and
  `generate_trajectory(enable_collision_constraints=True)` now raise explicit
  errors instead of being silently ignored.

### Added
- Roll-invariant retrieval for DHB-DR invariants:
  `dhb_xr.database.roll_invariant_distance` is the L2 distance minimized over
  one constant roll angle per linear and angular block (closed-form 2-D
  Procrustes on the `(ry, rz)` rotation-vector components), and
  `roll_alignment` returns the optimal angles. The roll gauge of
  trajectory-relative frames is set by the first few samples and is poorly
  determined under position noise or a nearly straight start; turning it by a
  constant only rotates every `(ry, rz)` pair, so this distance removes it
  exactly while keeping step lengths, bend magnitudes, and torsion. On 12 path
  classes under random SE(3) moves with Savitzky-Golay smoothing, rotated top-1
  retrieval at sigma = 2 mm rises from 87.3% to 100% (600 queries; 93.3% to
  100% on the 60-query reference seed), and clean retrieval stays at 100%.
- `MotionDatabase(retrieval_metric=...)` and
  `PrimitiveMemory(retrieval_metric=...)` select `"roll_invariant"` or the
  previous flat `"l2"` distance; `MotionDatabase.load` and
  `PrimitiveMemory.load` accept a `retrieval_metric` override.
  `MotionDatabase(initial_frame_method="svd")` forwards the SVD initial-frame
  gauge to `encode_dhb_dr`.
- Opt-in noise-robust preprocessing for DHB and DHB-TI encoding:
  `estimate_noise_sigma`, `savgol_smooth_trajectory` and
  `smooth_and_resample_by_arclength` in `dhb_xr.preprocessing` smooth
  positions with Savitzky-Golay and orientations on SO(3), then measure arc
  length on the smoothed curve before resampling, so the progress variable is
  no longer inflated by noise. Also available as
  `TrajectoryPreprocessor(savgol_window=..., arclength_samples=...)` and as
  `savgol_window` / `savgol_order` on `encode_dhb_dr_ti` and
  `encode_dhb_qr_ti`. All default to off.
- `dhb_xr.core.geometry.estimate_initial_frame_svd` and
  `encode_dhb_dr(..., initial_frame_method="svd")`: the initial roll gauge
  comes from an SVD line and plane fit over the first 8 samples (window grown
  over straight starts) instead of the cross product of the first two
  displacements. This keeps trajectory-relative encodings rigid-transform
  invariant when the path starts straight and is less sensitive to noise. The
  x axis still follows the first displacement, so decoding stays exact.
  `encode_dhb_dr` also accepts a caller-provided `initial_linear_frame` gauge.
  Both options require `use_default_initial_frames=False` and raise
  `ValueError` otherwise; the default `initial_frame_method="difference"` is
  unchanged.
- `dhb_xr.optimization.nullspace_bender`: endpoint-nullspace bending of
  linear DHB-DR invariants. `bend_to_clearance` bends a demo path away from
  obstacles through a smooth B-spline basis on log step length and the `ry`
  and `rz` angles, keeps the final position and travel direction exact with
  Gauss-Newton endpoint corrections, and leaves the start pose, first segment,
  twist and orientation invariants unchanged. `shoot_single_homotopy`
  samples bends around one homotopy-class seed in the endpoint nullspace,
  updates the class mean with effective-sample-size-controlled weights, and
  polishes the best sample to an exact endpoint. Also adds `BendBasis`,
  `SphereESDF`, `homotopy_seed`, and a batched NumPy decoder
  (`decode_linear_positions`).
- `export_casadi_decode.build_bend_function` builds a cached CasADi graph from
  the bend parameters to positions, the endpoint, the endpoint Jacobian, and
  the position Jacobian.
- Bimanual relative-pose coupling in `dhb_xr.primitives`:
  `encode_bimanual` splits two synchronized hand paths into one anchor path
  (SE(3) midpoint, either hand, or a held object frame) and the raw
  inter-hand relative pose `T_L^-1 T_R`, both on a coupled arc-length phase
  so time-warped recordings align. The relative pose is world invariant on its
  own and is stored raw, never DHB-encoded. `decode_bimanual` reconstructs
  both hands exactly, `retarget_bimanual` carries the relative pose along a
  new anchor path, and `closed_chain` flags rigid carries. Also adds
  `BimanualMotionPath`, `BimanualCandidatePair`, `BimanualCoupledSource`
  (single-path source to coupled pairs), `BimanualSkillCapsule`,
  `relative_pose_motion`, `coupled_arc_length` and `pose_errors`.
- Obstacle-relative detour templates, an analytical arm proxy, and a typed
  handoff to a downstream whole-body certifier in `dhb_xr.optimization`.
  `collision_edge_frames` builds a local frame per blocked run from the
  entry-to-exit chord and the ESDF normal, and `splice_detour` /
  `size_detour` / `plan_detour` add a C2 plateau offset along a template
  direction (`over`, `left`, `right`, `over_left`, `over_right`, `under`)
  inside a padded window, so endpoints and tangents are exact and the relative detour
  is identical under rigid transforms of the path and obstacles.
  `evaluate_arm_proxy` places the elbow on its analytic swivel circle, checks
  upper-arm and forearm capsules against the ESDF, and picks a smooth swivel
  sequence (conservative clearance by default). `HandPathCandidate`,
  `CertifierHandoff`, `CertifierVerdict` and the `WholeBodyCertifier`
  protocol define the handoff, with JSON round trips;
  `select_homotopy_diverse_top_k` takes the best candidate per homotopy class
  and fills by score; `propose_detour_candidates` and `score_hand_path` tie
  the pieces together. NumPy only.
- Persistent sphere obstacle slots, warm starts, and capped real-time updates
  for `PersistentRelationalFatropRetargeter` (development preview).
  `max_obstacles=K` (default `0`, no change) pre-allocates `K` slots whose
  centers, radii, and active flags are OCP parameters, so
  `generate(..., obstacles=(SphereObstacle(center, radius), ...))` adds,
  moves, or removes obstacles with no graph rebuild; unused slots are parked
  as constant inactive rows. With obstacles active, step lengths are bounded
  and samples clear the radius plus half the bound, so the whole
  piecewise-linear path clears each sphere. Cold requests with obstacles seed
  from the obstacle-free solution on the same graph and record every attempt
  in `solve_attempts`. `warm_start=True` seeds from the previous primal
  solution and falls back to the cold strategy on failure; CasADi's FATROP
  plugin does not consume the passed multipliers, so the effective FATROP warm
  start is primal only. `rti_iterations` caps the solver at a few iterations
  for bounded-latency updates that are usually unconverged. On CPU FATROP,
  warm starts were 2.3 to 3.8 times faster than cold solves; capped updates
  took 2.4 to 4.0 ms but were not converged and, in `cartesian` mode,
  violated constraints.
  `FatropTrajectoryGenerator` gains `max_obstacles`, `warm_start_mu_init`,
  `feasibility_tol`, and `obstacle_step_limit_scale`, plus
  `generate(obstacle_centers=..., obstacle_radii=..., warm_start=...,
  max_iter=..., warm_start_mu_init=...)` and `reset_warm_start()` on the
  compiled path.
- Closed-loop simulation benchmark `dhb_xr.benchmarks.closed_loop` and
  `examples/benchmark_closed_loop.py` (NumPy/SciPy only). Three policies run on
  identical seeded episodes with one shared tracker, 20 Hz noisy perception,
  time-scaling rule, and success predicate (10 mm, 5 deg, no hand or arm-proxy
  collision):
  - `dhb_xr_stack`: retrieval, DHB-DR retargeting with an exact endpoint, and
    detour templates with arm-proxy top-K selection.
  - `spline_baseline`: a clamped cubic spline with clearance via points.
  - `action_chunk_baseline`: nearest-neighbour relative action chunks from
    the oracle skill with a potential field.

  Scenarios cover novel SE(3) poses, 0.6-1.6x speed shifts, static spheres, and
  pop-up or moving spheres. Over 3 seeds x 50 episodes per scenario, all
  policies succeed in every obstacle-free episode. With obstacles, the success
  rates for the stack, spline, and chunk policies are:
  - static: 90.7%, 46.0%, and 9.3%.
  - dynamic: 71.3%, 26.7%, and 16.7%.

  The stack's median re-plan latency is 26 ms. The runner writes a JSON report
  with Wilson 95% intervals, clearances, endpoint errors, and latencies.

### Changed
- `MotionDatabase` (double-reflection, without FAISS) and `PrimitiveMemory`
  now rank by `retrieval_metric="roll_invariant"` by default. Stored
  invariants are unchanged. `MotionDatabase(use_faiss=True)` and
  `dhb_method="original"` keep `"l2"` (FAISS ranks by flat L2 only), and the
  FAISS index is only queried with `"l2"`. Saved databases and memories record
  the metric; files saved without it load with `"l2"` so their rankings are
  reproduced exactly. Pass `retrieval_metric="l2"` to keep the previous
  ranking for new databases and memories.
- `ObjectCentricSkillCapsule.from_dict` now rejects payloads that carry a
  `capsule_kind` field (for example a saved `BimanualSkillCapsule`) with
  `PrimitiveContractError` instead of failing on a missing key. Existing
  single-arm capsule files have no such field and load unchanged.
- `MotionDatabase`, `PrimitiveMemory`, `build_multiscale_dhb_descriptor`
  (and so `ObjectCentricSkillCapsule` descriptors), and
  `BatchedTrajectoryOptimizer` now encode with trajectory-relative initial
  frames (`use_default_initial_frames=False`) by default, so every DHB-DR
  invariant, including the first linear row, is unchanged by a rigid world
  transform and retrieval rank no longer depends on world orientation. Each
  accepts `use_default_initial_frames=True` to restore the legacy
  identity-axis encoding. Saved databases and memories record the mode; files
  saved without it load in legacy mode so queries stay consistent with stored
  invariants. Descriptors carry a new `method` label
  (`double_reflection_position_trajectory_frame`); the legacy label is kept
  for opt-in and unlabeled payloads. Invariant rows per trajectory drop from
  N + 2 to N in the default mode.
- `FatropTrajectoryGenerator` now defaults `w_smoothness` to `0.0`. The
  smoothness objective was never implemented, so the previous default of
  `0.01` had no effect; behavior for default callers is unchanged.
- `FatropTrajectoryGenerator(compile_repeated_solve=True)` now calls
  CasADi's `nlpsol` directly on the transcribed problem instead of
  `Opti.to_function`; positions are bit-identical on seeded requests. Its
  result `success` now means the solver converged and every constraint row is
  within `feasibility_tol` (previously always `True`), and it adds
  `iterations`, `solver_status`, `solver_converged`, `objective`, and
  `max_constraint_violation`. `PersistentRelationalFatropRetargeter.generate`
  reports the same fields plus `raw_endpoint_error_m` (measured before the
  endpoints are overwritten), `solve_strategy`, and `solve_attempts`.

### Fixed
- `generate_trajectory(..., enable_collision_constraints=True)` (both the
  `dhb_xr.optimization` facade and the CasADi/IPOPT path) now raises
  `NotImplementedError` instead of silently ignoring the flag; no backend
  enforced obstacles.
- The trajectory-relative initial angular frame is now orthonormal when the
  first two rotation increments share an axis that is not orthogonal to the
  world y axis; previously such frames could not be passed back to the decoder.
- `ConstrainedTrajectoryGenerator.add_sphere_obstacle` now raises
  `NotImplementedError` instead of storing obstacles that the solver silently
  ignored. The generator state is unchanged when it raises.
- A non-zero `w_smoothness` on the FATROP generator now raises
  `NotImplementedError` instead of being silently ignored.

### Documentation
- Documented the FATROP guard rails, the primal-only warm start for
  `compile_repeated_solve=True`, the relational-anchor requirement, and the
  unused `dt` parameter and cost-only angular invariants (`u_ang`) in the
  solver docstrings and the experimental validation notes.
- Documented persistent obstacle slots, warm starts, capped updates, the
  dual warm-start limit, and exploratory CPU FATROP measurements in the
  experimental validation notes and the optimization API page.
- Documented the closed-loop simulation benchmark protocol, results, where
  each method wins and loses, and its limits in the experimental validation
  notes, and added a Benchmarks API page.

## [0.5.0] - 2026-08-12

### Added
- A responsive DHB-XR identity system with separate display, compact,
  navigation, and 24 px masters for light and dark documentation surfaces. The
  production mark keeps the frame brackets, reusable motion path, and wordmark
  separate so the identity remains clear at documentation and favicon sizes.
- A package-style overview plus a minimal frame-invariance example whose
  technical figure shows changed world coordinates, overlapping initial-frame
  geometry, and DHB residuals below a declared numerical tolerance.
- VLA guidance that positions initial-frame relative actions as the strong
  baseline, then distinguishes DHB-XR through reusable motion geometry,
  retargeting, retrieval, time normalization, and action-token interfaces.
- Merge-triggered, trusted PyPI publishing with synchronized release-metadata
  validation, immutable tag checks, separately retained build artifacts, and a
  GitHub release created only after publication succeeds.

### Development preview

The following additions have software or isolated component coverage but are
not validated simulator or robot capabilities. They are documented separately
from the release highlights.

- Object-centric, source-traceable skill capsules that retain raw world motion,
  TCP-in-object motion, sparse relations, end-effector actions, source dataset,
  revision, license, and reproducible multiscale DHB descriptor indexes.
- Typed intermediate relational-pose anchors, a common anchor gate, persistent
  matched FATROP regularizers, and a strong piecewise raw-SE(3) anchor control
  for representation-isolation experiments.
- A strong endpoint-corrected raw-SE(3) reuse control, an orientation-aware
  payload/fixture clearance gate, and an exploratory matched retarget-isolation
  benchmark for identifying where DHB-XR geometry is actually distinctive.
- Typed manipulation primitive contracts spanning SE(3) motion, portable
  end-effector commands, observation checks, evidence, and program graphs with
  explicit recovery paths.
- Minimum-jerk, affordance-normal, arc, screw, and shared-waypoint analytic paths.
- Deterministic primitive-program execution with bounded retries, reobservation,
  stale-epoch cancellation, and concise typed commands.
- Evidence-preserving primitive memory, sample-exact and hysteretic gripper
  segmentation, shared transition-waypoint utilities, and adapters for DHB/OCP
  and learned candidate sources.
- Canonical demonstration-trace ingestion that preserves dataset, license,
  action convention, raw-signal source details, and requires explicit semantics
  before candidate promotion.
- A matched primitive portfolio with common epoch, endpoint, and sampled-TCP
  clearance gates plus a reproducible 20-trial component benchmark.
- A runnable architecture example and primitive-program/API documentation.
- A release-value and evidence matrix, complete primitive public API inventory,
  and JSON-derived PNG/SVG dashboards for isolated primitive benchmarks.

### Changed
- CuSADi batch decoding now keeps the translational DHB frame independent from
  tool orientation and accepts explicit per-trajectory initial linear frames.

### Development-preview changes

- Persistent relational FATROP now transcribes a reusable CasADi solve
  function once, so steady-state requests avoid repeated Rockit value,
  initialization, and solve-surface setup. The dense oriented-payload SAT gate
  is vectorized across path samples and fixtures with scalar parity coverage.
- Package and primitive exports are lazy, so contract/executor integrations do
  not import SciPy, plotting, or native solver dependencies at startup.
- Backend results that explicitly report `success=False` now fail closed
  instead of being promoted into gateable primitive candidates.

### Fixed
- Restored missing type imports in the Torch decoder and DHB-TI annotations,
  and made hierarchical residual initialization explicit.

### Development-preview fixes

- During-motion end-effector actions now honor both ends of their inclusive
  phase window and fail closed with a motion-stop command if feedback skips
  past an unissued action.
- Isolated retarget benchmark reports now serialize NumPy-valued nested gate
  metrics instead of failing after all trials have completed.

## [0.4.1] - 2026-05-27

### Added
- Fixed-horizon CusADi decode artifacts and generated CUDA source for `50`, `80`, `100`, `150`, and `200` sample trajectories.
- `dhb_xr-build-cusadi-decode` for compiling supported CusADi decode libraries into a dhb_xr-owned cache.
- GPU decode documentation covering install paths, cache behavior, runtime fallback policy, and deployment troubleshooting.

### Changed
- `generate_trajectory(..., backend="auto")` documentation now presents FATROP as the preferred single-trajectory backend with explicit fallback policy.
- The `cusadi` optional extra now depends on CasADi and PyTorch rather than an external editable CusADi checkout.

## [0.4.0] - 2026-05-14

### Added
- Torch DHB-QR decoder path.
- VLA action-head, chunk rollout, SmolVLA adapter, and waypoint controller utilities.
- Focused tests for action-head behavior, chunk rollout continuity, VLA pipeline stages, LIBERO orientation handling, Torch DHB-QR decoding, OAT tokenizer diagnostics, waypoint control, and solver retargeting.

### Changed
- Improved VLA pipeline token streaming and OAT prefix decoding behavior.
- Updated CasADi/Fatrop retargeting paths and timing documentation.
- Standardized VLA dataset adapter outputs on DHB-XR's public `wxyz` quaternion convention.
- Removed unused `dtaidistance` from database extras and included `einops` in the `all` extra.

### Fixed
- LIBERO quaternion/action semantics and rollout orientation handling.
- Fatrop boundary handling and trajectory-derived initial frame usage in retargeting.

## [0.3.0] - 2026-01-30

### Added
- **FAST Tokenizer**: Frequency-space action tokenizer using DCT + BPE compression, no training required (~28x compression on invariant sequences)
- **OAT-style Tokenizer**: Ordered Action Tokenization with Register Encoder, Finite Scalar Quantization (FSQ), and Masked Nested Dropout for anytime prefix decoding
- **FSQ Module**: Finite Scalar Quantization with deterministic rounding -- eliminates VQ codebook collapse by construction
- **Register Encoder**: Transformer-based temporal compression using learnable register tokens with causal-last attention
- **Nested Dropout**: Masked nested dropout module for inducing coarse-to-fine token ordering (Matryoshka-style)
- **OAT Decoder**: Cross-attention Transformer decoder for reconstructing sequences from register token latents
- **Benchmark Suite**: Three benchmark scripts comparing all 7 tokenization methods on rate-distortion, SE(3) stability, and prefix decoding
- **Interactive Notebook**: Comprehensive tutorial notebook (`tutorial_action_tokenization.ipynb`) with head-to-head comparisons and visualizations
- **Manuscript Updates**: Expanded Section 7 with FAST/OAT descriptions, new Appendix with empirical comparison tables

### Fixed
- **SE(3) Invariance**: Fixed invariant token stability under SE(3) transforms by using trajectory-relative initial frames (`init_pose` from trajectory start) instead of fixed global axes. This achieves exact invariance (0% token change, MSE = O(1e-13)) versus the previous approximate invariance
- **BPE Token Comparison**: Improved token stability reporting to account for different-length BPE sequences and separate pre-BPE (DCT integer) from post-BPE token differences

### Changed
- **`einops` dependency**: Added to `[tokenization]` optional dependencies for FSQ implementation

## [0.2.0] - 2026-02-05

### Added
- **VLA Integration**: Comprehensive LIBERO and RoboCASA support for Vision-Language-Action benchmarks
- **LIBERO-PRO Support**: Full integration with LIBERO-PRO perturbation robustness testing
- **Trajectory Adaptation**: Fatrop and CasADi solvers for trajectory retargeting (decode ~5-10ms, Fatrop NLP <1s)
- **Swap Demo**: Compelling demonstration showing DHB-XR vs naive replay under spatial perturbations (6.5cm improvement)
- **Simulation Integration**: Real-time LIBERO environment execution with OpenCV visualization and video recording
- **VLA Documentation**: Extensive documentation explaining how DHB-XR addresses VLA spatial generalization challenges

### Changed
- **Repository URLs**: Updated all links to point to robodreamer organization
- **Documentation Updates**: Added VLA context throughout README and documentation

### Fixed
- **Solver Integration**: Proper Fatrop/CasADi solver selection in trajectory adaptation functions

## [0.1.2] - 2026-02-04

### Added
- **MkDocs Documentation**: Migrated from Sphinx to MkDocs with Material theme
- **GitHub Actions CI/CD**: Automated documentation builds and deployment
- **Encoding Method Enum**: Replaced string literals with type-safe `EncodingMethod` enum
- **GitHub Pages**: Documentation hosting setup

### Changed
- **Project Metadata**: Updated author email and added scikit-learn dependency
- **Copyright Year**: Updated to 2026
- **Pixi Configuration**: Renamed project workspace

## [0.1.1] - 2026-02-03

### Added
- **Trajectory Preprocessing**: Robustness modules for handling reversals and zero-motion segments
- **DHB-Token**: VQ-VAE tokenization pipeline for discrete action representations
- **Generative Models**: Variational Flow Matching (VFM) for multi-modal trajectory generation
- **Motion Database**: Similarity search and retrieval with DTW support

## [0.1.0] - 2026-01-31

### Added
- **Core DHB-XR Implementation**: DHB-DR (Double-Reflection) and DHB-QR (Quaternion-Relative) invariant encoding
- **Time-Invariant Reparameterization**: DHB-TI for speed-independent trajectory representations
- **GPU Acceleration**: PyTorch-based batched operations and CusADi for large-scale optimization
- **Fatrop Integration**: Fast structured OCP solver for trajectory optimization
- **CasADi Support**: General nonlinear optimization for trajectory adaptation
- **Visualization**: Enhanced SE(3) trajectory plotting with matplotlib
- **Jupyter Notebooks**: Comprehensive demo notebook with interactive examples

### Changed
- **Dependencies**: Added CUDA support with PyTorch 2.0+ and optional GPU features
- **Documentation**: Enhanced README with performance benchmarks and usage examples

## [0.0.1] - 2026-01-30

### Added
- **Initial Project Structure**: Basic DHB encoding/decoding functionality
- **Project Configuration**: Pixi environment, GitHub Actions, and development tooling
- **Basic Testing**: Initial test suite setup
- **Documentation**: Sphinx-based documentation framework
