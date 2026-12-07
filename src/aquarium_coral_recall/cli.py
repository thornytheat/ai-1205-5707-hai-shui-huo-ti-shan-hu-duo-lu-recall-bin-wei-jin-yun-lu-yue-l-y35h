"""Command-line interface for marine coral multi-lane recall and embargo verification."""

from __future__ import annotations

import argparse
import json
from typing import Sequence

from aquarium_coral_recall.live_freight_policy.contracts import PolicyRolloutRequest
from aquarium_coral_recall.pipeline import CoralRecallPipeline


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser with demo, degraded, query, rollout, and journal commands."""
    parser = argparse.ArgumentParser(
        prog="aquarium-coral-recall",
        description="Marine live coral multi-lane recall and CITES/thermal embargo CLI.",
    )
    parser.add_argument("--data-dir", default=None, help="Path to sample_data directory")
    parser.add_argument("--config", default=None, help="Path to reef_policy.json")
    parser.add_argument("--db-path", default=None, help="Path to SQLite WAL state file")

    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="Run standard live coral recall and embargo scenarios")
    sub.add_parser("degraded", help="Run degraded freshwater/empty-relevant and cache-invalidation check")

    q_cmd = sub.add_parser("query", help="Execute a single ad-hoc coral recall and embargo check")
    q_cmd.add_argument("--q", required=True, help="Hobbyist search query (Chinese/English/Latin)")
    q_cmd.add_argument("--corridor", default="SZ-SH", help="Shipping route corridor (e.g. SZ-SH, QD-HRB)")
    q_cmd.add_argument("--ship-ts", default="2026-12-05T14:00:00Z", help="UTC ISO-8601 shipment timestamp")
    q_cmd.add_argument("--par", type=float, default=260.0, help="Reef tank PAR (umol/m2/s)")
    q_cmd.add_argument("--flow", type=float, default=0.72, help="Normalized flow index (0..1)")
    q_cmd.add_argument("--alk", type=float, default=8.0, help="Alkalinity in dKH")
    q_cmd.add_argument("--salinity", type=float, default=35.0, help="Salinity in ppt")
    q_cmd.add_argument("--temp", type=float, default=25.3, help="Tank temperature in Celsius")

    r_cmd = sub.add_parser("policy-rollout", help="Commit an optimistic-locked live freight policy update")
    r_cmd.add_argument("--expected-version", type=int, required=True, help="Current WAL version lock")
    r_cmd.add_argument("--edition", required=True, help="New policy edition label")
    r_cmd.add_argument("--cold-floor", type=float, default=None, help="New cold embargo threshold (C)")
    r_cmd.add_argument("--heat-ceiling", type=float, default=None, help="New heat embargo threshold (C)")
    r_cmd.add_argument("--reason", default="CLI operator update", help="Audit reason")

    j_cmd = sub.add_parser("journal", help="Inspect recent embargo and policy rollout journal rows")
    j_cmd.add_argument("--limit", type=int, default=10, help="Maximum entries to inspect")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    pipeline = CoralRecallPipeline(
        data_dir=args.data_dir,
        config_path=args.config,
        db_path=args.db_path,
    )

    if args.command == "demo":
        output = pipeline.run_demo_suite()
    elif args.command == "degraded":
        output = pipeline.run_degraded_suite()
    elif args.command == "query":
        tank = {
            "par_umol": args.par,
            "flow_index": args.flow,
            "alk_dkh": args.alk,
            "salinity_ppt": args.salinity,
            "calcium_ppm": 425.0,
            "magnesium_ppm": 1330.0,
            "nitrate_ppm": 6.0,
            "temp_c": args.temp,
            "experience_tier": 3.5,
        }
        output = pipeline.run_query(
            query=args.q,
            tank=tank,
            route_corridor=args.corridor,
            ship_ts=args.ship_ts,
        )
    elif args.command == "policy-rollout":
        thermal_patch = {}
        if args.cold_floor is not None:
            thermal_patch["cold_floor_c"] = args.cold_floor
        if args.heat_ceiling is not None:
            thermal_patch["heat_ceiling_c"] = args.heat_ceiling
        receipt = pipeline.policy_manager.rollout_policy(
            PolicyRolloutRequest(
                expected_version=args.expected_version,
                edition=args.edition,
                updated_by="cli",
                reason=args.reason,
                thermal_embargo_patch=thermal_patch,
            )
        )
        output = receipt.to_dict()
    else:
        output = pipeline.journal.get_audit_summary(limit=args.limit).to_dict()

    try:
        print(json.dumps(output, ensure_ascii=False, indent=2), flush=True)
    except BrokenPipeError:
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
