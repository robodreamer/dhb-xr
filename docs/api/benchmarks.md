# Benchmarks

`dhb_xr.benchmarks.closed_loop` is a closed-loop simulation benchmark that
compares the DHB-XR stack with spline and relative-action-chunk baselines. It
needs only NumPy and SciPy and is not imported by `import dhb_xr`. The
protocol, results and limitations are in
[Experimental validation](../release_validation.md#closed-loop-simulation-benchmark).

!!! warning "Simulation evidence"

    This is a kinematic simulation with an analytical arm proxy and synthetic
    skills. It is not a physics simulator, a robot result, or a learned-policy
    comparison.

## Running it

```bash
PYTHONPATH=src pixi run python examples/benchmark_closed_loop.py \
  --episodes 50 --seeds 20261212 20261213 20261214 --ablations \
  --output artifacts/closed-loop.json
```

The script prints a markdown summary table and writes a JSON report with the
configuration, environment, per-policy summaries and every episode.

```python
from dhb_xr.benchmarks.closed_loop import run_benchmark, summarize

specs, results = run_benchmark(
    episodes_per_scenario=5,
    seed=0,
    scenarios=("novel_pose", "static_obstacle"),
)
print(summarize(results)["dhb_xr_stack"]["overall"]["success_rate"])
```

## API

| API | Purpose |
| --- | --- |
| `ClosedLoopConfig` | Frozen simulation, tracker, perception, planning-margin, tolerance and arm-proxy settings. |
| `default_skill_library` | Six synthetic 2.5 s skills with distinct path shapes and wrist motion. |
| `make_episode`, `EpisodeSpec`, `SphereObstacle` | Deterministic episodes: start pose, goal, tempo, observed query and obstacles per seed, scenario and index. |
| `DHBXRStackPolicy` | Retrieval, DHB-DR retargeting with an exact endpoint, and detour proposal with arm-proxy top-K selection. |
| `SplineBaselinePolicy` | Clamped cubic spline with clearance via points; `arm_aware=True` is the arm-proxy ablation. |
| `ActionChunkBaselinePolicy` | Nearest-neighbour relative action chunks from the oracle skill with a potential-field layer. |
| `Policy`, `PlanRequest`, `PerceivedSphere`, `Reference` | Interface for adding a policy: it receives the current state, goal, query and perceived spheres and returns a timed reference. |
| `run_episode`, `EpisodeResult` | Run one policy on one episode with the shared tracker, perception and success predicate. |
| `make_policies`, `run_benchmark`, `summarize` | Run the full protocol and aggregate success (Wilson 95%), clearances, errors and latencies. |
| `time_scale_path`, `perceive`, `arm_clearance_exact`, `wilson_interval` | Shared harness pieces used identically for every policy. |

Every result other than wall-clock latency is deterministic for a given seed.
