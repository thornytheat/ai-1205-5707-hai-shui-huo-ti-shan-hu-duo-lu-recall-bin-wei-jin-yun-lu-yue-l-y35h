"""Scale-invariant RRF fusion, IPS debiasing, stabilized logsumexp, and safe NDCG/Recall."""

from __future__ import annotations

import math

from aquarium_coral_recall.cites_embargo_gate.contracts import GateBatchReport, GateDecision
from aquarium_coral_recall.coral_rrf_calibrator.contracts import (
    CalibratedCoralCandidate,
    RecallEvaluationMetrics,
    RrfCalibratorConfig,
)
from aquarium_coral_recall.core.reef_sqlite import ReasonCode
from aquarium_coral_recall.species_bm25_lane.contracts import Bm25LaneHit, CoralSkuRecord
from aquarium_coral_recall.tank_compat_dense.contracts import DenseCompatHit


def stabilized_logsumexp(logits: list[float]) -> float:
    """Compute log(sum(exp(x))) safely under +/-500 logits or all -inf masks."""
    finite_vals = [x for x in logits if math.isfinite(x)]
    if not finite_vals:
        return float("-inf")
    max_val = max(finite_vals)
    sum_exp = sum(math.exp(x - max_val) for x in finite_vals)
    return max_val + math.log(sum_exp)


def stabilized_softmax(logits: list[float]) -> list[float]:
    """Compute numerically stable softmax probabilities without overflow or NaN."""
    if not logits:
        return []
    lse = stabilized_logsumexp(logits)
    if not math.isfinite(lse):
        return [0.0 for _ in logits]
    probs: list[float] = []
    for x in logits:
        if math.isfinite(x):
            probs.append(math.exp(x - lse))
        else:
            probs.append(0.0)
    return probs


def compute_ips_debiased_ctr(
    exposure_pos: int,
    raw_ctr: float,
    decay_alpha: float,
    clip_min: float,
) -> float:
    """Debias historical CTR against top-slot exposure bias via clipped IPS."""
    pos = max(1, exposure_pos)
    propensity = max(clip_min, 1.0 / (pos ** decay_alpha))
    debiased = max(0.0, raw_ctr) / propensity
    return min(2.0, debiased)


def zscore_normalize_map(raw_scores: dict[str, float]) -> dict[str, float]:
    """Scale-invariant z-score normalization across candidate scores."""
    if not raw_scores:
        return {}
    vals = list(raw_scores.values())
    mean = sum(vals) / len(vals)
    var = sum((v - mean) ** 2 for v in vals) / len(vals)
    std = math.sqrt(var)
    if std <= 1e-12:
        return {k: 0.0 for k in raw_scores}
    return {k: (v - mean) / std for k, v in raw_scores.items()}


def fuse_and_calibrate_candidates(
    bm25_hits: tuple[Bm25LaneHit, ...],
    dense_hits: tuple[DenseCompatHit, ...],
    gate_report: GateBatchReport,
    catalog_by_sku: dict[str, CoralSkuRecord],
    config: RrfCalibratorConfig,
) -> tuple[list[CalibratedCoralCandidate], float]:
    """Fuse BM25, dense habitat ANN, and IPS-debiased CTR via scale-invariant RRF + softmax."""
    decision_by_sku: dict[str, GateDecision] = {d.sku_id: d for d in gate_report.decisions}
    bm25_by_sku: dict[str, Bm25LaneHit] = {h.sku_id: h for h in bm25_hits}
    dense_by_sku: dict[str, DenseCompatHit] = {h.sku_id: h for h in dense_hits}

    # Re-rank strictly from raw scores so caller-scaled raw scores preserve exact ranks
    bm25_ordered = sorted(bm25_hits, key=lambda h: (-h.raw_bm25, h.sku_id))
    dense_ordered = sorted(dense_hits, key=lambda h: (-h.habitat_logit, h.sku_id))
    bm25_rank_map = {h.sku_id: idx for idx, h in enumerate(bm25_ordered, start=1)}
    dense_rank_map = {h.sku_id: idx for idx, h in enumerate(dense_ordered, start=1)}

    candidate_ids: list[str] = []
    seen: set[str] = set()
    for sku_id in [h.sku_id for h in bm25_ordered] + [h.sku_id for h in dense_ordered]:
        if sku_id not in seen:
            seen.add(sku_id)
            candidate_ids.append(sku_id)

    passable_ids = [
        sku_id
        for sku_id in candidate_ids
        if sku_id in decision_by_sku and decision_by_sku[sku_id].allowed
    ]
    if not passable_ids:
        return [], float("-inf")

    ips_map: dict[str, float] = {}
    for sku_id in passable_ids:
        sku = catalog_by_sku.get(sku_id)
        if sku is None:
            ips_map[sku_id] = 0.0
        else:
            ips_map[sku_id] = compute_ips_debiased_ctr(
                exposure_pos=sku.historical_exposure_pos,
                raw_ctr=sku.historical_ctr,
                decay_alpha=config.ips_decay_alpha,
                clip_min=config.ips_clip_min,
            )

    ips_ordered = sorted(passable_ids, key=lambda sid: (-ips_map[sid], sid))
    ips_rank_map = {sid: idx for idx, sid in enumerate(ips_ordered, start=1)}

    fused_rows: list[tuple[float, str, int | None, int | None, float]] = []
    for sku_id in passable_ids:
        b_rank = bm25_rank_map.get(sku_id)
        d_rank = dense_rank_map.get(sku_id)
        i_rank = ips_rank_map[sku_id]

        b_rrf = (1.0 / (config.rrf_k + b_rank)) if b_rank is not None else 0.0
        d_rrf = (1.0 / (config.rrf_k + d_rank)) if d_rank is not None else 0.0
        i_rrf = 1.0 / (config.rrf_k + i_rank)

        fused = (
            config.bm25_weight * b_rrf
            + config.dense_weight * d_rrf
            + config.ips_weight * i_rrf
        )
        fused_rows.append((fused, sku_id, b_rank, d_rank, ips_map[sku_id]))

    fused_rows.sort(key=lambda item: (-item[0], item[1]))
    top_rows = fused_rows[: config.top_n_output]

    logits = [row[0] * config.logit_scale * 100.0 for row in top_rows]
    partition = stabilized_logsumexp(logits)
    probs = stabilized_softmax(logits)

    results: list[CalibratedCoralCandidate] = []
    for final_rank, ((fused, sku_id, b_rank, d_rank, ips_val), prob) in enumerate(
        zip(top_rows, probs), start=1
    ):
        sku = catalog_by_sku.get(sku_id)
        decision = decision_by_sku[sku_id]
        b_hit = bm25_by_sku.get(sku_id)
        d_hit = dense_by_sku.get(sku_id)
        species_name = (
            sku.species_binomial
            if sku is not None
            else (b_hit.species_binomial if b_hit else (d_hit.species_binomial if d_hit else sku_id))
        )
        group_name = (
            sku.coral_group
            if sku is not None
            else (b_hit.coral_group if b_hit else (d_hit.coral_group if d_hit else "UNKNOWN"))
        )
        results.append(
            CalibratedCoralCandidate(
                sku_id=sku_id,
                species_binomial=species_name,
                coral_group=group_name,
                final_rank=final_rank,
                bm25_rank=b_rank,
                dense_rank=d_rank,
                ips_debiased_ctr=ips_val,
                rrf_fused_score=fused,
                calibrated_prob=prob,
                packing_advisory=decision.packing_advisory,
                matched_terms=b_hit.matched_terms if b_hit else (),
            )
        )
    return results, partition


def evaluate_ranking_metrics(
    ranked_sku_ids: list[str],
    relevant_skus: dict[str, int | float],
    k: int = 5,
) -> RecallEvaluationMetrics:
    """Compute NDCG@k, Recall@k, and MRR with safe handling of empty relevant sets."""
    k = max(1, k)
    positive_rel = {sku_id: float(grade) for sku_id, grade in relevant_skus.items() if float(grade) > 0.0}
    if not positive_rel:
        return RecallEvaluationMetrics(
            k=k,
            ndcg_at_k=0.0,
            recall_at_k=0.0,
            mrr=0.0,
            relevant_count=0,
            retrieved_relevant_count=0,
            status=ReasonCode.EMPTY_RELEVANT_SET.value,
        )

    if not ranked_sku_ids:
        return RecallEvaluationMetrics(
            k=k,
            ndcg_at_k=0.0,
            recall_at_k=0.0,
            mrr=0.0,
            relevant_count=len(positive_rel),
            retrieved_relevant_count=0,
            status=ReasonCode.ALL_EMBARGOED_EMPTY_POOL.value,
        )

    top_k_ids = ranked_sku_ids[:k]
    dcg = 0.0
    hits = 0
    mrr = 0.0
    for idx, sku_id in enumerate(top_k_ids, start=1):
        rel = positive_rel.get(sku_id, 0.0)
        if rel > 0.0:
            dcg += ((2.0 ** rel) - 1.0) / math.log2(idx + 1.0)
            hits += 1
            if mrr == 0.0:
                mrr = 1.0 / idx

    ideal_grades = sorted(positive_rel.values(), reverse=True)[:k]
    idcg = sum(((2.0 ** g) - 1.0) / math.log2(idx + 1.0) for idx, g in enumerate(ideal_grades, start=1))
    ndcg = (dcg / idcg) if idcg > 0.0 else 0.0
    recall = hits / len(positive_rel)

    return RecallEvaluationMetrics(
        k=k,
        ndcg_at_k=ndcg,
        recall_at_k=recall,
        mrr=mrr,
        relevant_count=len(positive_rel),
        retrieved_relevant_count=hits,
        status="OK",
    )


class PolicyScopedCalibratorCache:
    """Cache fused calibrated pool results keyed by upstream signatures and policy_hash."""

    def __init__(self) -> None:
        self._entries: dict[tuple[str, str], tuple[list[CalibratedCoralCandidate], float]] = {}
        self.active_policy_hash: str = ""
        self.eviction_count: int = 0

    def get(self, request_sig: str, policy_hash: str) -> tuple[list[CalibratedCoralCandidate], float] | None:
        if self.active_policy_hash and self.active_policy_hash != policy_hash:
            self.invalidate_for_policy(policy_hash)
            return None
        return self._entries.get((request_sig, policy_hash))

    def put(
        self,
        request_sig: str,
        policy_hash: str,
        pool: list[CalibratedCoralCandidate],
        partition: float,
    ) -> None:
        if self.active_policy_hash != policy_hash:
            self.invalidate_for_policy(policy_hash)
        self.active_policy_hash = policy_hash
        self._entries[(request_sig, policy_hash)] = (list(pool), partition)

    def invalidate_for_policy(self, new_policy_hash: str) -> int:
        removed = len(self._entries)
        self._entries.clear()
        self.active_policy_hash = new_policy_hash
        self.eviction_count += removed
        return removed

    def size(self) -> int:
        return len(self._entries)
