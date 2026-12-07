"""Shared infrastructure primitives for SQLite WAL persistence, atomic snapshots, and error codes."""

from __future__ import annotations

from aquarium_coral_recall.core.reef_sqlite import (
    InvalidCoralInputError,
    PolicyWindowOverlapError,
    ReasonCode,
    ReefSqliteStore,
    StalePolicyVersionError,
    atomic_write_json,
    compute_policy_hash,
    parse_utc_epoch,
    resolve_state_dir,
)

__all__ = [
    "InvalidCoralInputError",
    "PolicyWindowOverlapError",
    "ReasonCode",
    "ReefSqliteStore",
    "StalePolicyVersionError",
    "atomic_write_json",
    "compute_policy_hash",
    "parse_utc_epoch",
    "resolve_state_dir",
]
