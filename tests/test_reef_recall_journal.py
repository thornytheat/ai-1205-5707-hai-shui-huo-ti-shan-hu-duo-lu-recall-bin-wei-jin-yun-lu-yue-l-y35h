"""Unit tests for reef_recall_journal subpackage."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from aquarium_coral_recall.cites_embargo_gate.contracts import GateBatchReport, GateDecision
from aquarium_coral_recall.coral_rrf_calibrator.contracts import (
    CalibratedCoralCandidate,
    CalibratedPoolResult,
    RecallEvaluationMetrics,
)
from aquarium_coral_recall.core.reef_sqlite import ReasonCode, ReefSqliteStore
from aquarium_coral_recall.reef_recall_journal import ReefRecallJournalService
from aquarium_coral_recall.reef_recall_journal.embargo_journal import build_reconciliation_receipt


def _sample_gate_and_cal(policy_hash: str = "h1") -> tuple[GateBatchReport, CalibratedPoolResult]:
    decisions = (
        GateDecision("CORAL-ACRO-001", "Acropora tenuis", True, ReasonCode.PASS_LIVE_SHIP.value, "PASS_LIVE_SHIP", (), None),
        GateDecision("CORAL-RICO-016", "Ricordea florida", False, ReasonCode.CITES_PERMIT_REVOKED.value, "DO_NOT_SHIP", (), None),
    )
    gate = GateBatchReport(
        decisions=decisions,
        passable_sku_ids=("CORAL-ACRO-001",),
        embargoed_sku_ids=("CORAL-RICO-016",),
        policy_hash=policy_hash,
        cache_hits=0,
        cache_misses=2,
        overlap_warnings=(),
    )
    cal = CalibratedPoolResult(
        shippable_pool=(
            CalibratedCoralCandidate("CORAL-ACRO-001", "Acropora tenuis", "SPS", 1, 1, 1, 0.85, 0.016, 1.0, "PASS_LIVE_SHIP"),
        ),
        embargoed_skus=({"sku_id": "CORAL-RICO-016", "primary_reason": "CITES_PERMIT_REVOKED"},),
        metrics=RecallEvaluationMetrics(5, 1.0, 1.0, 1.0, 1, 1, "OK"),
        policy_hash=policy_hash,
        cache_hit=False,
        logsumexp_partition=1.9,
    )
    return gate, cal


class TestReefRecallJournal(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.store = ReefSqliteStore(self.tmp_dir / "journal.sqlite")
        self.journal = ReefRecallJournalService(self.store, snapshot_dir=self.tmp_dir)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_conservation_receipt_checks_pass_plus_embargo_equals_total(self) -> None:
        gate, cal = _sample_gate_and_cal()
        receipt = build_reconciliation_receipt("SCN-TEST", 1, gate, cal)
        self.assertTrue(receipt.conservation_ok)
        self.assertEqual(receipt.total_evaluated, 2)
        self.assertEqual(receipt.pass_count, 1)
        self.assertEqual(receipt.embargo_count, 1)
        self.assertEqual(receipt.reason_histogram["CITES_PERMIT_REVOKED"], 1)

    def test_record_recall_run_persists_wal_and_atomic_json_snapshot(self) -> None:
        gate, cal = _sample_gate_and_cal("hash_abc")
        entry_id, receipt, snap_path = self.journal.record_recall_run(
            scenario_id="SCN-SNAP",
            policy_version=1,
            gate_report=gate,
            calibrated=cal,
            export_snapshot=True,
        )
        self.assertGreaterEqual(entry_id, 1)
        self.assertIsNotNone(snap_path)
        assert snap_path is not None
        self.assertTrue(snap_path.exists())
        loaded = json.loads(snap_path.read_text(encoding="utf-8"))
        self.assertEqual(loaded["receipt"]["scenario_id"], "SCN-SNAP")
        self.assertEqual(loaded["receipt"]["policy_hash"], "hash_abc")

    def test_record_policy_rollout_creates_audit_and_invalidation_entries(self) -> None:
        entry_id = self.journal.record_policy_rollout(
            edition="2026.12.02-r2",
            from_version=1,
            to_version=2,
            policy_hash="hash_v2",
            invalidated_modules=["cites_embargo_gate", "coral_rrf_calibrator"],
            reason="Cold wave alert",
        )
        self.assertGreaterEqual(entry_id, 1)
        summary = self.journal.get_audit_summary(limit=10)
        self.assertEqual(summary.total_entries, 1)
        self.assertEqual(summary.recent_entries[0].event_type, "POLICY_ROLLOUT")
        invs = self.store.list_invalidations(limit=5)
        self.assertEqual(invs[0]["to_version"], 2)

    def test_audit_summary_aggregates_multiple_runs_and_distinct_hashes(self) -> None:
        g1, c1 = _sample_gate_and_cal("hash_1")
        g2, c2 = _sample_gate_and_cal("hash_2")
        self.journal.record_recall_run("SCN-1", 1, g1, c1, export_snapshot=False)
        self.journal.record_recall_run("SCN-2", 2, g2, c2, export_snapshot=False)
        summary = self.journal.get_audit_summary(limit=10)
        self.assertEqual(summary.total_entries, 2)
        self.assertEqual(summary.total_pass_decisions, 2)
        self.assertEqual(summary.total_embargo_decisions, 2)
        self.assertEqual(set(summary.distinct_policy_hashes), {"hash_1", "hash_2"})

    def test_descending_entry_order_preserved(self) -> None:
        g1, c1 = _sample_gate_and_cal("h_a")
        g2, c2 = _sample_gate_and_cal("h_b")
        id1, _, _ = self.journal.record_recall_run("FIRST", 1, g1, c1, export_snapshot=False)
        id2, _, _ = self.journal.record_recall_run("SECOND", 1, g2, c2, export_snapshot=False)
        summary = self.journal.get_audit_summary(limit=5)
        self.assertEqual(summary.recent_entries[0].entry_id, id2)
        self.assertEqual(summary.recent_entries[1].entry_id, id1)

    def test_empty_journal_returns_zero_summary(self) -> None:
        summary = self.journal.get_audit_summary(limit=5)
        self.assertEqual(summary.total_entries, 0)
        self.assertEqual(summary.distinct_policy_hashes, ())


if __name__ == "__main__":
    unittest.main()
