"""Public data contracts for multi-lane coral score calibration and evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class RrfCalibratorConfig:
    """Hyperparameters for RRF fusion, IPS position debiasing, and softmax calibration."""

    rrf_k: float = 60.0
    bm25_weight: float = 0.42
    dense_weight: float = 0.38
    ips_weight: float = 0.20
    ips_decay_alpha: float = 0.55
    ips_clip_min: float = 0.15
    top_n_output: int = 8
    logit_scale: float = 12.0

    @classmethod
    def from_policy_dict(cls, policy_payload: dict[str, Any]) -> "RrfCalibratorConfig":
        cfg = policy_payload.get("rrf_calibrator", {})
        return cls(
            rrf_k=max(1.0, float(cfg.get("rrf_k", 60.0))),
            bm25_weight=float(cfg.get("bm25_weight", 0.42)),
            dense_weight=float(cfg.get("dense_weight", 0.38)),
            ips_weight=float(cfg.get("ips_weight", 0.20)),
            ips_decay_alpha=float(cfg.get("ips_decay_alpha", 0.55)),
            ips_clip_min=max(0.05, float(cfg.get("ips_clip_min", 0.15))),
            top_n_output=max(1, int(cfg.get("top_n_output", 8))),
            logit_scale=float(cfg.get("logit_scale", 12.0)),
        )


@dataclass(frozen=True)
class CalibratedCoralCandidate:
    """Single passable coral candidate after scale-invariant RRF, IPS debiasing, and calibration."""

    sku_id: str
    species_binomial: str
    coral_group: str
    final_rank: int
    bm25_rank: int | None
    dense_rank: int | None
    ips_debiased_ctr: float
    rrf_fused_score: float
    calibrated_prob: float
    packing_advisory: str
    matched_terms: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sku_id": self.sku_id,
            "species_binomial": self.species_binomial,
            "coral_group": self.coral_group,
            "final_rank": self.final_rank,
            "bm25_rank": self.bm25_rank,
            "dense_rank": self.dense_rank,
            "ips_debiased_ctr": round(self.ips_debiased_ctr, 6),
            "rrf_fused_score": round(self.rrf_fused_score, 6),
            "calibrated_prob": round(self.calibrated_prob, 6),
            "packing_advisory": self.packing_advisory,
            "matched_terms": list(self.matched_terms),
        }


@dataclass(frozen=True)
class RecallEvaluationMetrics:
    """Ranking quality metrics with explicit empty-relevant and all-embargoed states."""

    k: int
    ndcg_at_k: float
    recall_at_k: float
    mrr: float
    relevant_count: int
    retrieved_relevant_count: int
    status: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "k": self.k,
            "ndcg_at_k": round(self.ndcg_at_k, 6),
            "recall_at_k": round(self.recall_at_k, 6),
            "mrr": round(self.mrr, 6),
            "relevant_count": self.relevant_count,
            "retrieved_relevant_count": self.retrieved_relevant_count,
            "status": self.status,
        }


@dataclass(frozen=True)
class CalibratedPoolResult:
    """Final calibrated shippable coral pool alongside embargoed docket summary."""

    shippable_pool: tuple[CalibratedCoralCandidate, ...]
    embargoed_skus: tuple[dict[str, Any], ...]
    metrics: RecallEvaluationMetrics | None
    policy_hash: str
    cache_hit: bool
    logsumexp_partition: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "shippable_pool": [c.to_dict() for c in self.shippable_pool],
            "embargoed_skus": list(self.embargoed_skus),
            "metrics": self.metrics.to_dict() if self.metrics else None,
            "policy_hash": self.policy_hash,
            "cache_hit": self.cache_hit,
            "logsumexp_partition": (
                round(self.logsumexp_partition, 6) if abs(self.logsumexp_partition) < 1e9 else "-inf"
            ),
        }
