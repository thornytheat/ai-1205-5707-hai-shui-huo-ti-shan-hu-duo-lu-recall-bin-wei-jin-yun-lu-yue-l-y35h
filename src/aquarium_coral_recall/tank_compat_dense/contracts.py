"""Public contracts for dense tank water-chemistry and lighting compatibility ANN retrieval."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class CoralHabitatProfile:
    """Coral physiological target vector and safe environmental envelope."""

    sku_id: str
    species_binomial: str
    coral_group: str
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
    care_difficulty: float
    aggression_cm: float

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "CoralHabitatProfile":
        return cls(
            sku_id=str(raw["sku_id"]),
            species_binomial=str(raw["species_binomial"]),
            coral_group=str(raw["coral_group"]),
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
            care_difficulty=float(raw["care_difficulty"]),
            aggression_cm=float(raw["aggression_cm"]),
        )


@dataclass(frozen=True)
class DenseAnnConfig:
    """Hyperparameters for bucketed LSH/cosine tank parameter ANN matching."""

    num_buckets: int = 8
    probe_buckets: int = 3
    softmax_temperature: float = 0.35
    top_k: int = 12

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "DenseAnnConfig":
        return cls(
            num_buckets=max(1, int(raw.get("num_buckets", 8))),
            probe_buckets=max(1, int(raw.get("probe_buckets", 3))),
            softmax_temperature=max(1e-4, float(raw.get("softmax_temperature", 0.35))),
            top_k=max(1, int(raw.get("top_k", 12))),
        )


@dataclass(frozen=True)
class DenseCompatHit:
    """Ranked coral candidate from the dense reef-tank parameter ANN lane."""

    sku_id: str
    species_binomial: str
    coral_group: str
    cosine_sim: float
    habitat_logit: float
    calibrated_affinity: float
    rank: int
    mismatch_notes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sku_id": self.sku_id,
            "species_binomial": self.species_binomial,
            "coral_group": self.coral_group,
            "cosine_sim": round(self.cosine_sim, 6),
            "habitat_logit": round(self.habitat_logit, 6),
            "calibrated_affinity": round(self.calibrated_affinity, 6),
            "rank": self.rank,
            "mismatch_notes": list(self.mismatch_notes),
        }


@dataclass(frozen=True)
class DenseCompatResult:
    """Output bundle from dense tank compatibility lane."""

    hits: tuple[DenseCompatHit, ...]
    probed_buckets: tuple[int, ...]
    candidate_pool_size: int
    is_marine_viable: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "hits": [h.to_dict() for h in self.hits],
            "probed_buckets": list(self.probed_buckets),
            "candidate_pool_size": self.candidate_pool_size,
            "is_marine_viable": self.is_marine_viable,
        }
