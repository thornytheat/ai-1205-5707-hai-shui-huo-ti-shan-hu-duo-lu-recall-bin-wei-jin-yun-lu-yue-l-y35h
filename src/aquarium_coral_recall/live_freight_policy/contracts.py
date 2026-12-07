"""Public data contracts for WAL policy rollouts and cross-module cache invalidation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class PolicyEditionSnapshot:
    """Committed policy edition stored in SQLite WAL."""

    version: int
    edition: str
    policy_hash: str
    payload: dict[str, Any]
    updated_by: str
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "edition": self.edition,
            "policy_hash": self.policy_hash,
            "payload": self.payload,
            "updated_by": self.updated_by,
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True)
class PolicyRolloutRequest:
    """Optimistic-locked update request for thermal embargo, CITES, or ranking weights."""

    expected_version: int
    edition: str
    updated_by: str
    reason: str
    thermal_embargo_patch: dict[str, Any] = field(default_factory=dict)
    cites_gate_patch: dict[str, Any] = field(default_factory=dict)
    bm25_patch: dict[str, Any] = field(default_factory=dict)
    rrf_calibrator_patch: dict[str, Any] = field(default_factory=dict)
    weather_corridors: list[dict[str, Any]] | None = None
    cites_permits: list[dict[str, Any]] | None = None


@dataclass(frozen=True)
class PolicyRolloutReceipt:
    """Audit receipt returned after WAL commit and downstream cache invalidation."""

    from_version: int
    to_version: int
    edition: str
    policy_hash: str
    evicted_counts: dict[str, int]
    invalidated_modules: tuple[str, ...]
    journal_entry_id: int | None
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "from_version": self.from_version,
            "to_version": self.to_version,
            "edition": self.edition,
            "policy_hash": self.policy_hash,
            "evicted_counts": dict(self.evicted_counts),
            "invalidated_modules": list(self.invalidated_modules),
            "journal_entry_id": self.journal_entry_id,
            "updated_at": self.updated_at,
        }
