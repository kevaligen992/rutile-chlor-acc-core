"""Command-line interface for demo, benchmark, fault-replay, and HTTP server."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Optional, Sequence

from .conv_bench.service import (
    generate_synthetic_charges,
    run_fault_replay_suite,
    run_throughput_benchmark,
)
from .http_api import serve_forever
from .pipeline import ChlorinatorPipeline, PipelineConfig


def _charge_to_dict(charge: Any) -> dict[str, Any]:
    return {
        "furnace_id": charge.furnace_id,
        "campaign_id": charge.campaign_id,
        "cycle_ts_ms": charge.cycle_ts_ms,
        "charge_seq": charge.charge_seq,
        "ore_kg": charge.ore_kg,
        "coke_kg": charge.coke_kg,
        "cl2_gauge_kpa": charge.cl2_gauge_kpa,
        "bed_temp_c": charge.bed_temp_c,
        "o2_cl2_ratio": charge.o2_cl2_ratio,
        "tio2_grade_pct": charge.tio2_grade_pct,
        "chlorine_vel_mps": charge.chlorine_vel_mps,
        "sparger_dp_kpa": charge.sparger_dp_kpa,
        "ticl4_conversion": charge.ticl4_conversion,
        "recipe_version": charge.recipe_version,
        "is_padded": charge.is_padded,
        "prev_bed_temp_c": charge.prev_bed_temp_c,
    }


def run_demo_command(count: int = 32, slice_size: int = 7) -> dict[str, Any]:
    """Run an in-memory end-to-end chlorinator alignment demo with five-mode parity check."""
    pipeline = ChlorinatorPipeline(PipelineConfig(db_path=":memory:"))
    try:
        charges = generate_synthetic_charges(count=count, seed=1408, include_edge_cases=True)
        payload = [_charge_to_dict(item) for item in charges]
        result = pipeline.align_charge_dicts(
            raw_charges=payload,
            idempotency_key="demo-campaign-01",
            shard_id="demo-shard-01",
            slice_size=slice_size,
            verify_parity=True,
        )
        return {
            "command": "demo",
            "checkpoint": result["checkpoint"],
            "clip_summary": result["clip_summary"],
            "scale_audit": result["scale_audit"],
            "sparger_health": result["sparger_health"],
            "residuals": result["residuals"],
            "five_mode_parity": result["five_mode_parity"],
        }
    finally:
        pipeline.close()


def run_bench_command(charges: int = 600, slice_size: int = 16) -> dict[str, Any]:
    """Execute the O(N) throughput, P95 latency, and tracemalloc memory benchmark."""
    pipeline = ChlorinatorPipeline(PipelineConfig(db_path=":memory:"))
    try:
        report = run_throughput_benchmark(
            num_charges=charges,
            slice_size=slice_size,
            schema=pipeline.schema,
            rule=pipeline.safety_rule,
        )
        return {"command": "bench", **report.as_dict()}
    finally:
        pipeline.close()


def run_fault_replay_command() -> dict[str, Any]:
    """Execute all deterministic fault-replay scenarios and verify every check passes."""
    pipeline = ChlorinatorPipeline(PipelineConfig(db_path=":memory:"))
    try:
        outcomes = run_fault_replay_suite(schema=pipeline.schema, rule=pipeline.safety_rule)
        all_passed = all(item.passed for item in outcomes)
        return {
            "command": "fault-replay",
            "all_passed": all_passed,
            "scenario_count": len(outcomes),
            "scenarios": [item.as_dict() for item in outcomes],
        }
    finally:
        pipeline.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rutile_chlor_acc",
        description="Rutile fluidized-bed chlorinator batch-invariant gradient accumulation CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run end-to-end alignment and five-mode parity demo")
    p_demo.add_argument("--charges", type=int, default=32, help="Number of synthetic charges")
    p_demo.add_argument("--slice-size", type=int, default=7, help="Micro-batch slice size")

    p_bench = sub.add_parser("bench", help="Run O(N) throughput, P95 latency, and memory benchmark")
    p_bench.add_argument("--charges", type=int, default=600, help="Number of charges to benchmark")
    p_bench.add_argument("--slice-size", type=int, default=16, help="Micro-batch slice size")

    sub.add_parser("fault-replay", help="Replay numerical, safety, and WAL transaction fault scenarios")

    p_serve = sub.add_parser("serve", help="Start the stdlib ThreadingHTTPServer API")
    p_serve.add_argument("--host", default="0.0.0.0", help="Bind host address")
    p_serve.add_argument("--port", type=int, default=8080, help="Bind port number")
    p_serve.add_argument("--db", default=":memory:", help="SQLite database path")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        output = run_demo_command(count=args.charges, slice_size=args.slice_size)
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0 if output["five_mode_parity"]["parity_passed"] else 1

    if args.command == "bench":
        output = run_bench_command(charges=args.charges, slice_size=args.slice_size)
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0 if output["parity_passed"] else 1

    if args.command == "fault-replay":
        output = run_fault_replay_command()
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0 if output["all_passed"] else 1

    if args.command == "serve":
        serve_forever(host=args.host, port=args.port, db_path=args.db)
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
