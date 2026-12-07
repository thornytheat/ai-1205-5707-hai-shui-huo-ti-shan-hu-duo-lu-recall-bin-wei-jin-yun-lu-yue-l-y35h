"""Public contracts for embargo dockets, recall receipts, and journal summaries."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ReconciliationReceipt:
    """Conservation and reason-code breakdown for a single recall-and-embargo pass."""

    scenario_id: str
    policy_version: int
    policy_hash: str
    total_evaluated: int
    pass_count: int
    embargo_count: int
    conservation_ok: bool
    reason_histogram: dict[str, int]
    shippable_sku_ids: tuple[str, ...]
    embargoed_sku_ids: tuple[str, ...]
    eval_status: str = "UNSCORED"

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "policy_version": self.policy_version,
            "policy_hash": self.policy_hash,
            "total_evaluated": self.total_evaluated,
            "pass_count": self.pass_count,
            "embargo_count": self.embargo_count,
            "conservation_ok": self.conservation_ok,
            "reason_histogram": dict(self.reason_histogram),
            "shippable_sku_ids": list(self.shippable_sku_ids),
            "embargoed_sku_ids": list(self.embargoed_sku_ids),
            "eval_status": self.eval_status,
        }


@dataclass(frozen=True)
class JournalEntryRecord:
    """Persisted journal entry read back from SQLite WAL."""

    entry_id: int
    event_type: str
    scenario_id: str
    policy_version: int
    policy_hash: str
    pass_count: int
    embargo_count: int
    created_at: str
    summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "event_type": self.event_type,
            "scenario_id": self.scenario_id,
            "policy_version": self.policy_version,
            "policy_hash": self.policy_hash,
            "pass_count": self.pass_count,
            "embargo_count": self.embargo_count,
            "created_at": self.created_at,
            "summary": self.summary,
        }


@dataclass(frozen=True)
class JournalAuditSummary:
    """Aggregated audit ledger across recent recall runs and policy rollouts."""

    total_entries: int
    total_pass_decisions: int
    total_embargo_decisions: int
    distinct_policy_hashes: tuple[str, ...]
    recent_entries: tuple[JournalEntryRecord, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_entries": self.total_entries,
            "total_pass_decisions": self.total_pass_decisions,
            "total_embargo_decisions": self.total_embargo_decisions,
            "distinct_policy_hashes": list(self.distinct_policy_hashes),
            "recent_entries": [e.to_dict() for e in self.recent_entries],
        }
