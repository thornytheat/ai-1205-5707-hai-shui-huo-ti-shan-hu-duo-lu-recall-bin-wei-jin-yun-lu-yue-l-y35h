"""Public data contracts for reef query intent parsing and tank telemetry validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class CoralGroupHint(str, Enum):
    """Coral morphological category inferred from hobbyist query."""

    SPS = "SPS"
    LPS = "LPS"
    SOFT = "SOFT"
    ANY = "ANY"


@dataclass(frozen=True)
class TokenSpan:
    """Lexed token linked back to exact character offsets in the raw query."""

    surface: str
    normalized: str
    start: int
    end: int
    kind: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "surface": self.surface,
            "normalized": self.normalized,
            "start": self.start,
            "end": self.end,
            "kind": self.kind,
        }


@dataclass(frozen=True)
class TankTelemetry:
    """Reef aquarium water chemistry, lighting, and logistics context."""

    par_umol: float
    flow_index: float
    alk_dkh: float
    salinity_ppt: float
    calcium_ppm: float
    magnesium_ppm: float
    nitrate_ppm: float
    temp_c: float
    experience_tier: float = 3.0
    route_corridor: str = "SZ-SH"
    ship_ts: str = "2026-12-05T12:00:00Z"

    @classmethod
    def from_dict(
        cls,
        raw: dict[str, Any],
        route_corridor: str = "SZ-SH",
        ship_ts: str = "2026-12-05T12:00:00Z",
    ) -> "TankTelemetry":
        return cls(
            par_umol=float(raw.get("par_umol", 150.0)),
            flow_index=float(raw.get("flow_index", 0.5)),
            alk_dkh=float(raw.get("alk_dkh", 8.2)),
            salinity_ppt=float(raw.get("salinity_ppt", 35.0)),
            calcium_ppm=float(raw.get("calcium_ppm", 420.0)),
            magnesium_ppm=float(raw.get("magnesium_ppm", 1320.0)),
            nitrate_ppm=float(raw.get("nitrate_ppm", 8.0)),
            temp_c=float(raw.get("temp_c", 25.3)),
            experience_tier=float(raw.get("experience_tier", 3.0)),
            route_corridor=str(raw.get("route_corridor", route_corridor)),
            ship_ts=str(raw.get("ship_ts", ship_ts)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "par_umol": self.par_umol,
            "flow_index": self.flow_index,
            "alk_dkh": self.alk_dkh,
            "salinity_ppt": self.salinity_ppt,
            "calcium_ppm": self.calcium_ppm,
            "magnesium_ppm": self.magnesium_ppm,
            "nitrate_ppm": self.nitrate_ppm,
            "temp_c": self.temp_c,
            "experience_tier": self.experience_tier,
            "route_corridor": self.route_corridor,
            "ship_ts": self.ship_ts,
        }


@dataclass(frozen=True)
class ReefQueryIntent:
    """Structured parse output shared with BM25 lexical lane and dense compatibility lane."""

    raw_query: str
    normalized_query: str
    tokens: tuple[TokenSpan, ...]
    expanded_terms: tuple[str, ...]
    genus_hints: tuple[str, ...]
    coral_group_hint: CoralGroupHint
    tank: TankTelemetry
    is_marine_viable: bool
    diagnostic_flags: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_query": self.raw_query,
            "normalized_query": self.normalized_query,
            "tokens": [t.to_dict() for t in self.tokens],
            "expanded_terms": list(self.expanded_terms),
            "genus_hints": list(self.genus_hints),
            "coral_group_hint": self.coral_group_hint.value,
            "tank": self.tank.to_dict(),
            "is_marine_viable": self.is_marine_viable,
            "diagnostic_flags": list(self.diagnostic_flags),
        }
