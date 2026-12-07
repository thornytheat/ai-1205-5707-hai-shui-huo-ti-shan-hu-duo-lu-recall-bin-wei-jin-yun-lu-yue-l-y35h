"""Public data contracts for CITES permit validation and thermal embargo filtering."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class CitesPermitRecord:
    """CITES Appendix II export/re-export permit with half-open validity [valid_from, valid_until)."""

    permit_id: str
    origin_region: str
    appendix: str
    status: str
    valid_from: str
    valid_until: str
    quota_cap: int

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "CitesPermitRecord":
        return cls(
            permit_id=str(raw["permit_id"]),
            origin_region=str(raw["origin_region"]),
            appendix=str(raw.get("appendix", "II")),
            status=str(raw.get("status", "ACTIVE")),
            valid_from=str(raw["valid_from"]),
            valid_until=str(raw["valid_until"]),
            quota_cap=int(raw.get("quota_cap", 0)),
        )


@dataclass(frozen=True)
class WeatherCorridorWindow:
    """Shipping route thermal forecast over a half-open interval [start_ts, end_ts)."""

    window_id: str
    corridor: str
    start_ts: str
    end_ts: str
    min_route_temp_c: float
    max_route_temp_c: float
    advisory: str = "CLEAR"

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "WeatherCorridorWindow":
        return cls(
            window_id=str(raw["window_id"]),
            corridor=str(raw["corridor"]),
            start_ts=str(raw["start_ts"]),
            end_ts=str(raw["end_ts"]),
            min_route_temp_c=float(raw["min_route_temp_c"]),
            max_route_temp_c=float(raw["max_route_temp_c"]),
            advisory=str(raw.get("advisory", "CLEAR")),
        )


@dataclass(frozen=True)
class EmbargoFilterConfig:
    """Compliance thresholds and explicit rule priority ranks."""

    cold_floor_c: float = 2.0
    heat_ceiling_c: float = 36.0
    require_insulated_pack_below_c: float = 12.0
    require_cold_pack_above_c: float = 28.5
    require_appendix_ii_permit: bool = True
    min_quota_remaining: int = 1
    quarantined_origins: tuple[str, ...] = ("RedSea-Wild",)
    priority_ranks: dict[str, int] = field(
        default_factory=lambda: {
            "CITES_PERMIT_REVOKED": 10,
            "CITES_PERMIT_MISSING": 12,
            "CITES_WINDOW_INACTIVE": 20,
            "THERMAL_COLD_SNAP": 30,
            "THERMAL_HEAT_WAVE": 32,
            "HARVEST_QUOTA_EXHAUSTED": 40,
            "ORIGIN_QUARANTINE_HOLD": 50,
            "TANK_COMPAT_WARNING": 60,
        }
    )

    @classmethod
    def from_policy_dict(cls, policy_payload: dict[str, Any]) -> "EmbargoFilterConfig":
        thermal = policy_payload.get("thermal_embargo", {})
        cites = policy_payload.get("cites_gate", {})
        default_ranks = cls().priority_ranks
        ranks = dict(default_ranks)
        for key, val in cites.get("priority_ranks", {}).items():
            ranks[str(key)] = int(val)
        return cls(
            cold_floor_c=float(thermal.get("cold_floor_c", 2.0)),
            heat_ceiling_c=float(thermal.get("heat_ceiling_c", 36.0)),
            require_insulated_pack_below_c=float(thermal.get("require_insulated_pack_below_c", 12.0)),
            require_cold_pack_above_c=float(thermal.get("require_cold_pack_above_c", 28.5)),
            require_appendix_ii_permit=bool(cites.get("require_appendix_ii_permit", True)),
            min_quota_remaining=int(cites.get("min_quota_remaining", 1)),
            quarantined_origins=tuple(str(x) for x in cites.get("quarantined_origins", ("RedSea-Wild",))),
            priority_ranks=ranks,
        )


@dataclass(frozen=True)
class TriggeredRule:
    """Single compliance or weather rule that matched a coral SKU."""

    rule_code: str
    priority_rank: int
    blocking: bool
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_code": self.rule_code,
            "priority_rank": self.priority_rank,
            "blocking": self.blocking,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class RuleConflictReport:
    """Audit explanation when multiple rules fire simultaneously on the same SKU."""

    winning_rule: str
    winning_priority: int
    superseded_rules: tuple[str, ...]
    resolution_note: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "winning_rule": self.winning_rule,
            "winning_priority": self.winning_priority,
            "superseded_rules": list(self.superseded_rules),
            "resolution_note": self.resolution_note,
        }


@dataclass(frozen=True)
class GateDecision:
    """Per-SKU compliance decision separating passable live pool from embargo docket."""

    sku_id: str
    species_binomial: str
    allowed: bool
    primary_reason: str
    packing_advisory: str
    triggered_rules: tuple[TriggeredRule, ...]
    conflict_report: RuleConflictReport | None
    matched_window_id: str | None = None
    overlap_flags: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sku_id": self.sku_id,
            "species_binomial": self.species_binomial,
            "allowed": self.allowed,
            "primary_reason": self.primary_reason,
            "packing_advisory": self.packing_advisory,
            "triggered_rules": [r.to_dict() for r in self.triggered_rules],
            "conflict_report": self.conflict_report.to_dict() if self.conflict_report else None,
            "matched_window_id": self.matched_window_id,
            "overlap_flags": list(self.overlap_flags),
        }


@dataclass(frozen=True)
class GateBatchReport:
    """Batch compliance output with passable SKU IDs, embargo docket, and cache telemetry."""

    decisions: tuple[GateDecision, ...]
    passable_sku_ids: tuple[str, ...]
    embargoed_sku_ids: tuple[str, ...]
    policy_hash: str
    cache_hits: int
    cache_misses: int
    overlap_warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passable_sku_ids": list(self.passable_sku_ids),
            "embargoed_sku_ids": list(self.embargoed_sku_ids),
            "policy_hash": self.policy_hash,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "overlap_warnings": list(self.overlap_warnings),
            "decisions": [d.to_dict() for d in self.decisions],
        }
