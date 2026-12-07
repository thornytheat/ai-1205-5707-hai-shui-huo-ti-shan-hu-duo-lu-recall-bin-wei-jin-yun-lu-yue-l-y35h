"""Reconciliation ledger builder, conservation assertions, and atomic docket export."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from aquarium_coral_recall.cites_embargo_gate.contracts import GateBatchReport
from aquarium_coral_recall.coral_rrf_calibrator.contracts import CalibratedPoolResult
from aquarium_coral_recall.core.reef_sqlite import atomic_write_json, resolve_state_dir
from aquarium_coral_recall.reef_recall_journal.contracts import (
    JournalAuditSummary,
    JournalEntryRecord,
    ReconciliationReceipt,
)


def utc_now_iso() -> str:
    """Return current UTC ISO-8601 timestamp string."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def build_reconciliation_receipt(
    scenario_id: str,
    policy_version: int,
    gate_report: GateBatchReport,
    calibrated: CalibratedPoolResult,
) -> ReconciliationReceipt:
    """Construct a reconciled ledger receipt and verify pass+embargo conservation."""
    histogram: Counter[str] = Counter()
    for dec in gate_report.decisions:
        histogram[dec.primary_reason] += 1

    total_eval = len(gate_report.decisions)
    pass_cnt = len(gate_report.passable_sku_ids)
    embargo_cnt = len(gate_report.embargoed_sku_ids)
    overlap_free = len(set(gate_report.passable_sku_ids) & set(gate_report.embargoed_sku_ids)) == 0
    conservation_ok = (total_eval == pass_cnt + embargo_cnt) and overlap_free

    eval_status = calibrated.metrics.status if calibrated.metrics is not None else "UNSCORED"
    return ReconciliationReceipt(
        scenario_id=scenario_id,
        policy_version=policy_version,
        policy_hash=calibrated.policy_hash,
        total_evaluated=total_eval,
        pass_count=pass_cnt,
        embargo_count=embargo_cnt,
        conservation_ok=conservation_ok,
        reason_histogram=dict(sorted(histogram.items())),
        shippable_sku_ids=tuple(c.sku_id for c in calibrated.shippable_pool),
        embargoed_sku_ids=gate_report.embargoed_sku_ids,
        eval_status=eval_status,
    )


def summarize_journal_rows(rows: list[dict[str, Any]]) -> JournalAuditSummary:
    """Aggregate WAL journal rows into an audit summary."""
    records: list[JournalEntryRecord] = []
    hashes: list[str] = []
    seen_hashes: set[str] = set()
    total_pass = 0
    total_embargo = 0

    for row in rows:
        rec = JournalEntryRecord(
            entry_id=int(row["entry_id"]),
            event_type=str(row["event_type"]),
            scenario_id=str(row["scenario_id"]),
            policy_version=int(row["policy_version"]),
            policy_hash=str(row["policy_hash"]),
            pass_count=int(row["pass_count"]),
            embargo_count=int(row["embargo_count"]),
            created_at=str(row["created_at"]),
            summary=dict(row.get("summary", {})),
        )
        records.append(rec)
        total_pass += rec.pass_count
        total_embargo += rec.embargo_count
        if rec.policy_hash not in seen_hashes:
            seen_hashes.add(rec.policy_hash)
            hashes.append(rec.policy_hash)

    return JournalAuditSummary(
        total_entries=len(records),
        total_pass_decisions=total_pass,
        total_embargo_decisions=total_embargo,
        distinct_policy_hashes=tuple(hashes),
        recent_entries=tuple(records),
    )


def export_docket_snapshot(
    receipt: ReconciliationReceipt,
    calibrated: CalibratedPoolResult,
    export_dir: Path | None = None,
) -> Path:
    """Atomically write the latest embargo docket and shippable coral pool snapshot."""
    target_dir = resolve_state_dir(export_dir)
    target_file = target_dir / f"docket_{receipt.scenario_id}.json"
    payload = {
        "receipt": receipt.to_dict(),
        "calibrated_result": calibrated.to_dict(),
        "exported_at": utc_now_iso(),
    }
    return atomic_write_json(target_file, payload)
