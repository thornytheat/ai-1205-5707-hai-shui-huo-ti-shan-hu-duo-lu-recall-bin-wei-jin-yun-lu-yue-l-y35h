"""Facade service for recording and querying coral embargo dockets and rollout audits."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from aquarium_coral_recall.cites_embargo_gate.contracts import GateBatchReport
from aquarium_coral_recall.coral_rrf_calibrator.contracts import CalibratedPoolResult
from aquarium_coral_recall.core.reef_sqlite import ReefSqliteStore
from aquarium_coral_recall.reef_recall_journal.contracts import (
    JournalAuditSummary,
    ReconciliationReceipt,
)
from aquarium_coral_recall.reef_recall_journal.embargo_journal import (
    build_reconciliation_receipt,
    export_docket_snapshot,
    summarize_journal_rows,
    utc_now_iso,
)


class ReefRecallJournalService:
    """Records immutable recall/embargo dockets and policy rollout events in SQLite WAL."""

    def __init__(self, store: ReefSqliteStore, snapshot_dir: Path | None = None) -> None:
        self._store = store
        self._snapshot_dir = snapshot_dir

    def record_recall_run(
        self,
        scenario_id: str,
        policy_version: int,
        gate_report: GateBatchReport,
        calibrated: CalibratedPoolResult,
        export_snapshot: bool = True,
    ) -> tuple[int, ReconciliationReceipt, Path | None]:
        """Reconcile a recall pass, append to SQLite WAL, and optionally export atomic JSON."""
        receipt = build_reconciliation_receipt(
            scenario_id=scenario_id,
            policy_version=policy_version,
            gate_report=gate_report,
            calibrated=calibrated,
        )
        summary_payload: dict[str, Any] = {
            "receipt": receipt.to_dict(),
            "metrics": calibrated.metrics.to_dict() if calibrated.metrics else None,
            "overlap_warnings": list(gate_report.overlap_warnings),
        }
        entry_id = self._store.append_journal_entry(
            event_type="RECALL_AND_GATE",
            scenario_id=scenario_id,
            policy_version=policy_version,
            policy_hash=calibrated.policy_hash,
            pass_count=receipt.pass_count,
            embargo_count=receipt.embargo_count,
            summary=summary_payload,
            created_at=utc_now_iso(),
        )
        snapshot_path = (
            export_docket_snapshot(receipt, calibrated, export_dir=self._snapshot_dir)
            if export_snapshot
            else None
        )
        return entry_id, receipt, snapshot_path

    def record_policy_rollout(
        self,
        edition: str,
        from_version: int,
        to_version: int,
        policy_hash: str,
        invalidated_modules: list[str],
        reason: str,
    ) -> int:
        """Record a policy version transition and cache invalidation in the audit journal."""
        now_ts = utc_now_iso()
        self._store.record_invalidation(
            from_version=from_version,
            to_version=to_version,
            new_policy_hash=policy_hash,
            invalidated_modules=invalidated_modules,
            reason=reason,
            created_at=now_ts,
        )
        return self._store.append_journal_entry(
            event_type="POLICY_ROLLOUT",
            scenario_id=f"POLICY-V{to_version}",
            policy_version=to_version,
            policy_hash=policy_hash,
            pass_count=0,
            embargo_count=0,
            summary={
                "edition": edition,
                "from_version": from_version,
                "to_version": to_version,
                "invalidated_modules": invalidated_modules,
                "reason": reason,
            },
            created_at=now_ts,
        )

    def get_audit_summary(self, limit: int = 20) -> JournalAuditSummary:
        """Fetch and summarize recent journal entries from SQLite WAL."""
        rows = self._store.list_journal_entries(limit=limit)
        return summarize_journal_rows(rows)
