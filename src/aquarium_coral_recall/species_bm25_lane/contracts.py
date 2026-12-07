"""Public data contracts for the BM25+ coral species retrieval lane."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class CoralSkuRecord:
    """Normalized catalog entry for a live marine coral SKU."""

    sku_id: str
    species_binomial: str
    genus: str
    coral_group: str
    common_names_zh: tuple[str, ...]
    common_names_en: tuple[str, ...]
    aliases: tuple[str, ...]
    morph_tags: tuple[str, ...]
    origin_region: str
    cites_appendix: str
    permit_id: str
    mariculture_certified: bool
    harvest_quota_remaining: int
    par_min: float
    par_max: float
    par_ideal: float
    flow_ideal: float
    alk_ideal_dkh: float
    salinity_ideal_ppt: float
    calcium_ideal_ppm: float
    magnesium_ideal_ppm: float
    nitrate_ideal_ppm: float
    temp_ideal_c: float
    aggression_cm: float
    care_difficulty: float
    historical_exposure_pos: int
    historical_ctr: float
    base_popularity: float
    thermal_tolerance_min_c: float
    thermal_tolerance_max_c: float

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "CoralSkuRecord":
        return cls(
            sku_id=str(raw["sku_id"]),
            species_binomial=str(raw["species_binomial"]),
            genus=str(raw["genus"]),
            coral_group=str(raw["coral_group"]),
            common_names_zh=tuple(str(x) for x in raw.get("common_names_zh", ())),
            common_names_en=tuple(str(x) for x in raw.get("common_names_en", ())),
            aliases=tuple(str(x) for x in raw.get("aliases", ())),
            morph_tags=tuple(str(x) for x in raw.get("morph_tags", ())),
            origin_region=str(raw["origin_region"]),
            cites_appendix=str(raw.get("cites_appendix", "NONE")),
            permit_id=str(raw.get("permit_id", "")),
            mariculture_certified=bool(raw.get("mariculture_certified", False)),
            harvest_quota_remaining=int(raw.get("harvest_quota_remaining", 0)),
            par_min=float(raw["par_min"]),
            par_max=float(raw["par_max"]),
            par_ideal=float(raw["par_ideal"]),
            flow_ideal=float(raw["flow_ideal"]),
            alk_ideal_dkh=float(raw["alk_ideal_dkh"]),
            salinity_ideal_ppt=float(raw["salinity_ideal_ppt"]),
            calcium_ideal_ppm=float(raw["calcium_ideal_ppm"]),
            magnesium_ideal_ppm=float(raw["magnesium_ideal_ppm"]),
            nitrate_ideal_ppm=float(raw["nitrate_ideal_ppm"]),
            temp_ideal_c=float(raw["temp_ideal_c"]),
            aggression_cm=float(raw["aggression_cm"]),
            care_difficulty=float(raw["care_difficulty"]),
            historical_exposure_pos=int(raw.get("historical_exposure_pos", 1)),
            historical_ctr=float(raw.get("historical_ctr", 0.2)),
            base_popularity=float(raw.get("base_popularity", 0.5)),
            thermal_tolerance_min_c=float(raw.get("thermal_tolerance_min_c", 2.0)),
            thermal_tolerance_max_c=float(raw.get("thermal_tolerance_max_c", 36.0)),
        )


@dataclass(frozen=True)
class Bm25Config:
    """Hyperparameters governing BM25+ scoring and field boosts."""

    k1: float = 1.4
    b: float = 0.72
    delta: float = 1.0
    binomial_boost: float = 2.2
    alias_boost: float = 1.35
    top_k: int = 12

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Bm25Config":
        return cls(
            k1=float(raw.get("k1", 1.4)),
            b=float(raw.get("b", 0.72)),
            delta=float(raw.get("delta", 1.0)),
            binomial_boost=float(raw.get("binomial_boost", 2.2)),
            alias_boost=float(raw.get("alias_boost", 1.35)),
            top_k=int(raw.get("top_k", 12)),
        )


@dataclass(frozen=True)
class Bm25LaneHit:
    """Single scored coral candidate from the BM25+ lexical lane."""

    sku_id: str
    species_binomial: str
    coral_group: str
    raw_bm25: float
    rank: int
    matched_terms: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sku_id": self.sku_id,
            "species_binomial": self.species_binomial,
            "coral_group": self.coral_group,
            "raw_bm25": round(self.raw_bm25, 6),
            "rank": self.rank,
            "matched_terms": list(self.matched_terms),
        }


@dataclass(frozen=True)
class Bm25LaneResult:
    """Output bundle from the BM25+ lane including policy-hash cache metadata."""

    hits: tuple[Bm25LaneHit, ...]
    policy_hash: str
    cache_hit: bool
    cache_evictions: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "hits": [h.to_dict() for h in self.hits],
            "policy_hash": self.policy_hash,
            "cache_hit": self.cache_hit,
            "cache_evictions": self.cache_evictions,
        }
