#!/usr/bin/env python3
"""Closed-loop simulation benchmark: DHB-XR stack vs spline and action-chunk baselines.

Every policy runs on the same episodes and seeds (novel SE(3) poses, speed
shifts, static obstacles, pop-up and moving obstacles) with one shared
reactive tracker, perception stream and success predicate. NumPy/SciPy only.

This is a kinematic simulation with an analytical two-link arm proxy, not a
physics simulator or a robot. Re-planning latency is wall-clock time and is
the only metric that varies between runs.

Example:
    PYTHONPATH=src python examples/benchmark_closed_loop.py \
        --episodes 50 --seeds 20261212 20261213 20261214 --ablations \
        --output closed-loop.json
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np

from dhb_xr.benchmarks.closed_loop import (
    SCENARIOS,
    ClosedLoopConfig,
    EpisodeResult,
    run_benchmark,
    summarize,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=50, help="Episodes per scenario and seed")
    parser.add_argument("--seeds", type=int, nargs="+", default=[20261212])
    parser.add_argument("--scenarios", nargs="+", default=list(SCENARIOS), choices=SCENARIOS)
    parser.add_argument(
        "--ablations", action="store_true", help="Also run the arm-aware spline ablation"
    )
    parser.add_argument("--output", type=Path, help="Write the JSON report here")
    return parser.parse_args()


def _fmt(value, spec: str) -> str:
    return "n/a" if value is None else format(value, spec)


def markdown_table(summary: dict) -> str:
    """One row per policy and scenario with the headline metrics."""
    lines = [
        "| Policy | Scenario | Success (Wilson 95%) | Hand / arm collision-free | "
        "Min hand / arm clearance (mm) | Final pos. err. median / p95 (mm) | "
        "Final ori. err. p95 (deg) | Re-plan latency p50 / p95 (ms) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for pol, groups in summary.items():
        for name, e in groups.items():
            lo, hi = e["success_wilson95"]
            hand = e["min_hand_clearance_m"]
            arm = e["min_arm_clearance_m"]
            lines.append(
                f"| {pol} | {name} | {e['successes']}/{e['episodes']} = "
                f"{100 * e['success_rate']:.1f}% ({100 * lo:.1f}-{100 * hi:.1f}) | "
                f"{100 * e['hand_collision_free_rate']:.1f}% / "
                f"{100 * e['arm_collision_free_rate']:.1f}% | "
                f"{_fmt(None if hand is None else 1e3 * hand, '.1f')} / "
                f"{_fmt(None if arm is None else 1e3 * arm, '.1f')} | "
                f"{_fmt(e['final_position_error_mm_median'], '.2f')} / "
                f"{_fmt(e['final_position_error_mm_p95'], '.1f')} | "
                f"{_fmt(e['final_orientation_error_deg_p95'], '.2f')} | "
                f"{_fmt(e['replan_latency_ms_median'], '.1f')} / "
                f"{_fmt(e['replan_latency_ms_p95'], '.1f')} |"
            )
    return "\n".join(lines)


def run(
    episodes: int = 50,
    seeds: tuple[int, ...] = (20261212,),
    scenarios: tuple[str, ...] = SCENARIOS,
    ablations: bool = False,
    output: Path | None = None,
) -> dict:
    """Run the benchmark for every seed and return (and optionally write) the report."""
    cfg = ClosedLoopConfig()
    t0 = time.perf_counter()
    results: list[EpisodeResult] = []
    specs = []
    for seed in seeds:
        sp, rs = run_benchmark(
            episodes_per_scenario=episodes,
            seed=seed,
            scenarios=scenarios,
            cfg=cfg,
            include_ablations=ablations,
        )
        specs.extend(sp)
        results.extend(rs)
    summary = summarize(results)
    report = {
        "benchmark": "dhb_xr.benchmarks.closed_loop",
        "episodes_per_scenario_per_seed": episodes,
        "seeds": list(seeds),
        "scenarios": list(scenarios),
        "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.__dict__.items()},
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "machine": platform.machine(),
        },
        "wall_time_s": time.perf_counter() - t0,
        "summary": summary,
        "episodes": [s.to_dict() for s in specs],
        "results": [r.to_dict() for r in results],
    }
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


def main() -> None:
    args = parse_args()
    report = run(
        episodes=args.episodes,
        seeds=tuple(args.seeds),
        scenarios=tuple(args.scenarios),
        ablations=args.ablations,
        output=args.output,
    )
    print(markdown_table(report["summary"]))
    if "dhb_xr_stack" in report["summary"]:
        top1 = report["summary"]["dhb_xr_stack"]["overall"]["retrieval_top1"]
        print(f"\nDHB-XR retrieval top-1 from noisy, speed-shifted observations: {100 * top1:.1f}%")
    print(f"wall time: {report['wall_time_s']:.1f} s")


if __name__ == "__main__":
    main()
