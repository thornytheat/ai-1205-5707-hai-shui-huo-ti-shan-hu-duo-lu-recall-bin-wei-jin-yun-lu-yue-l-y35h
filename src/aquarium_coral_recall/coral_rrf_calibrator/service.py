"""Facade service for multi-lane coral fusion, probability calibration, and IR evaluation."""

from __future__ import annotations

import hashlib

from aquarium_coral_recall.cites_embargo_gate.contracts import GateBatchReport
from aquarium_coral_recall.coral_rrf_calibrator.contracts import (
    CalibratedPoolResult,
    RecallEvaluationMetrics,
    RrfCalibratorConfig,
)
from aquarium_coral_recall.coral_rrf_calibrator.rrf_calibrator import (
    PolicyScopedCalibratorCache,
    evaluate_ranking_metrics,
    fuse_and_calibrate_candidates,
)
from aquarium_coral_recall.species_bm25_lane.contracts import Bm25LaneResult, CoralSkuRecord
from aquarium_coral_recall.tank_compat_dense.contracts import DenseCompatResult


class CoralRrfCalibratorService:
    """Calibrates BM25, dense tank compatibility, and IPS signals over gate-approved corals."""

    def __init__(
        self,
        catalog: list[CoralSkuRecord],
        config: RrfCalibratorConfig | None = None,
        policy_hash: str = "init",
    ) -> None:
        self._catalog_by_sku = {item.sku_id: item for item in catalog}
        self._config = config or RrfCalibratorConfig()
        self._policy_hash = policy_hash
        self._cache = PolicyScopedCalibratorCache()
        self._cache.active_policy_hash = policy_hash

    @property
    def policy_hash(self) -> str:
        return self._policy_hash

    @property
    def cache_size(self) -> int:
        return self._cache.size()

    def apply_policy_update(self, new_config: RrfCalibratorConfig, new_policy_hash: str) -> int:
        """Update calibration hyperparameters and invalidate cached fused rankings."""
        self._config = new_config
        if new_policy_hash != self._policy_hash:
            self._policy_hash = new_policy_hash
            return self._cache.invalidate_for_policy(new_policy_hash)
        return 0

    def calibrate_and_fuse(
        self,
        bm25_result: Bm25LaneResult,
        dense_result: DenseCompatResult,
        gate_report: GateBatchReport,
        relevant_skus: dict[str, int | float] | None = None,
        eval_k: int = 5,
        policy_hash: str | None = None,
    ) -> CalibratedPoolResult:
        """Fuse multi-lane results, filter embargoed SKUs, calibrate probabilities, and score metrics."""
        effective_hash = policy_hash or self._policy_hash
        if effective_hash != self._policy_hash:
            self._policy_hash = effective_hash
            self._cache.invalidate_for_policy(effective_hash)

        sig_parts = [
            ",".join(f"{h.sku_id}:{h.rank}" for h in bm25_result.hits),
            ",".join(f"{h.sku_id}:{h.rank}" for h in dense_result.hits),
            ",".join(gate_report.passable_sku_ids),
            ",".join(gate_report.embargoed_sku_ids),
        ]
        request_sig = hashlib.sha256("|".join(sig_parts).encode("utf-8")).hexdigest()[:16]

        cached = self._cache.get(request_sig, effective_hash)
        cache_hit = cached is not None
        if cached is not None:
            pool, partition = cached
        else:
            pool, partition = fuse_and_calibrate_candidates(
                bm25_hits=bm25_result.hits,
                dense_hits=dense_result.hits,
                gate_report=gate_report,
                catalog_by_sku=self._catalog_by_sku,
                config=self._config,
            )
            self._cache.put(request_sig, effective_hash, pool, partition)

        embargoed_docket = [
            {
                "sku_id": d.sku_id,
                "species_binomial": d.species_binomial,
                "primary_reason": d.primary_reason,
                "conflict_report": d.conflict_report.to_dict() if d.conflict_report else None,
                "matched_window_id": d.matched_window_id,
            }
            for d in gate_report.decisions
            if not d.allowed
        ]

        metrics: RecallEvaluationMetrics | None = None
        if relevant_skus is not None:
            ranked_ids = [c.sku_id for c in pool]
            metrics = evaluate_ranking_metrics(ranked_ids, relevant_skus, k=eval_k)

        return CalibratedPoolResult(
            shippable_pool=tuple(pool),
            embargoed_skus=tuple(embargoed_docket),
            metrics=metrics,
            policy_hash=effective_hash,
            cache_hit=cache_hit,
            logsumexp_partition=partition,
        )
