"""Command-line interface for marine coral multi-lane recall and embargo verification."""

from __future__ import annotations

import argparse
import json
from typing import Sequence

from aquarium_coral_recall.live_freight_policy.contracts import PolicyRolloutRequest
from aquarium_coral_recall.pipeline import CoralRecallPipeline
from aquarium_coral_recall.shipping_quota_hold import HoldRequest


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

    hold_cmd = sub.add_parser("hold", help="Reserve two-phase shipping quota for one coral SKU")
    hold_cmd.add_argument("--sku", required=True, help="Coral SKU id to reserve (e.g. CORAL-ACRO-001)")
    hold_cmd.add_argument("--qty", type=int, required=True, help="Reservation quantity (positive integer)")
    hold_cmd.add_argument("--idempotency-key", required=True, help="Client idempotency key for safe retries")
    hold_cmd.add_argument("--corridor", default="SZ-SH", help="Shipping route corridor")
    hold_cmd.add_argument("--ship-ts", default="2026-12-05T14:00:00Z", help="UTC ISO-8601 shipment timestamp")
    hold_cmd.add_argument("--ttl", type=int, default=None, help="Hold TTL in seconds before auto-return")

    confirm_cmd = sub.add_parser("confirm-hold", help="Confirm dispatch against a reservation voucher")
    confirm_cmd.add_argument("--hold-id", required=True, help="System hold id returned by the hold command")
    confirm_cmd.add_argument("--voucher", required=True, help="HMAC voucher credential returned by the hold command")

    release_cmd = sub.add_parser("release-hold", help="Release an active hold and refund quota")
    release_cmd.add_argument("--hold-id", required=True, help="System hold id to release")
    release_cmd.add_argument("--voucher", required=True, help="HMAC voucher credential of the hold")
    release_cmd.add_argument("--reason", default="CLIENT_CANCEL", help="Release reason recorded in the ledger")

    sub.add_parser("sweep-holds", help="Expire overdue holds and return their reserved quota")

    pools_cmd = sub.add_parser("quota-pools", help="List SKU harvest and shared CITES permit pool balances")
    pools_cmd.add_argument("--state", default=None, help="Optional hold state filter when listing holds")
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
    elif args.command == "hold":
        output = pipeline.reserve_hold(
            HoldRequest(
                idempotency_key=args.idempotency_key,
                sku_id=args.sku,
                quantity=args.qty,
                corridor=args.corridor,
                ship_ts=args.ship_ts,
                ttl_seconds=args.ttl,
            )
        )
    elif args.command == "confirm-hold":
        output = pipeline.confirm_hold(hold_id=args.hold_id, voucher=args.voucher)
    elif args.command == "release-hold":
        output = pipeline.release_hold(hold_id=args.hold_id, voucher=args.voucher, reason=args.reason)
    elif args.command == "sweep-holds":
        output = pipeline.sweep_expired_holds()
    elif args.command == "quota-pools":
        output = pipeline.get_quota_pools()
    else:
        output = pipeline.journal.get_audit_summary(limit=args.limit).to_dict()

    try:
        print(json.dumps(output, ensure_ascii=False, indent=2), flush=True)
    except BrokenPipeError:
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
