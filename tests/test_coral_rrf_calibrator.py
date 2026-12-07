"""Unit tests for coral_rrf_calibrator subpackage."""

from __future__ import annotations

from decimal import Decimal
import json
import math
from pathlib import Path
import unittest

from aquarium_coral_recall.cites_embargo_gate.contracts import GateBatchReport, GateDecision
from aquarium_coral_recall.coral_rrf_calibrator import (
    CoralRrfCalibratorService,
    RrfCalibratorConfig,
)
from aquarium_coral_recall.coral_rrf_calibrator.rrf_calibrator import (
    compute_ips_debiased_ctr,
    evaluate_ranking_metrics,
    stabilized_logsumexp,
    stabilized_softmax,
)
from aquarium_coral_recall.core.reef_sqlite import ReasonCode
from aquarium_coral_recall.species_bm25_lane.contracts import Bm25LaneHit, Bm25LaneResult, CoralSkuRecord
from aquarium_coral_recall.tank_compat_dense.contracts import DenseCompatHit, DenseCompatResult

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_catalog() -> list[CoralSkuRecord]:
    raw = json.loads((PROJECT_ROOT / "sample_data" / "coral_catalog.json").read_text(encoding="utf-8"))
    return [CoralSkuRecord.from_dict(item) for item in raw["corals"]]


def _all_pass_gate(skus: list[CoralSkuRecord], policy_hash: str = "cal_v1") -> GateBatchReport:
    decisions = tuple(
        GateDecision(
            sku_id=s.sku_id,
            species_binomial=s.species_binomial,
            allowed=True,
            primary_reason=ReasonCode.PASS_LIVE_SHIP.value,
            packing_advisory=ReasonCode.PASS_LIVE_SHIP.value,
            triggered_rules=(),
            conflict_report=None,
        )
        for s in skus
    )
    return GateBatchReport(
        decisions=decisions,
        passable_sku_ids=tuple(s.sku_id for s in skus),
        embargoed_sku_ids=(),
        policy_hash=policy_hash,
        cache_hits=0,
        cache_misses=len(skus),
        overlap_warnings=(),
    )


class TestCoralRrfCalibrator(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = _load_catalog()
        self.svc = CoralRrfCalibratorService(self.catalog, policy_hash="cal_v1")

    def test_extreme_logits_logsumexp_softmax_stability(self) -> None:
        """Logits of +/-500 and -inf masks avoid overflow/NaN and match Decimal reference <1e-6."""
        logits = [500.0, 498.5, -500.0, float("-inf")]
        lse = stabilized_logsumexp(logits)
        probs = stabilized_softmax(logits)
        self.assertTrue(math.isfinite(lse))
        self.assertTrue(all(math.isfinite(p) for p in probs))
        self.assertEqual(probs[3], 0.0)
        self.assertAlmostEqual(sum(probs), 1.0, places=9)

        # High-precision Decimal reference check via shifted exponents
        ref_lse = Decimal(500) + (Decimal(0).exp() + Decimal("-1.5").exp() + Decimal("-1000").exp()).ln()
        self.assertLess(abs(lse - float(ref_lse)), 1e-6)

        # All masked -inf inputs return safe fallback without NaN
        self.assertEqual(stabilized_softmax([float("-inf"), float("-inf")]), [0.0, 0.0])
        self.assertEqual(stabilized_logsumexp([float("-inf")]), float("-inf"))

    def test_scale_invariant_fusion_and_ips_debiasing(self) -> None:
        """Scaling one lane's raw scores 1000x preserves ranking; IPS lifts tail high-CTR coral."""
        bm25_base = Bm25LaneResult(
            hits=(
                Bm25LaneHit("CORAL-MONTI-004", "Montipora capricornis", "SPS", 14.0, 1, ("sps",)),
                Bm25LaneHit("CORAL-ACRO-002", "Acropora millepora", "SPS", 13.5, 2, ("acropora", "sps")),
                Bm25LaneHit("CORAL-GONI-009", "Goniopora stokesi", "LPS", 9.0, 3, ("lps",)),
            ),
            policy_hash="cal_v1",
            cache_hit=False,
            cache_evictions=0,
        )
        dense_base = DenseCompatResult(
            hits=(
                DenseCompatHit("CORAL-ACRO-002", "Acropora millepora", "SPS", 0.94, 2.8, 0.5, 1),
                DenseCompatHit("CORAL-MONTI-004", "Montipora capricornis", "SPS", 0.93, 2.7, 0.4, 2),
                DenseCompatHit("CORAL-GONI-009", "Goniopora stokesi", "LPS", 0.45, 1.1, 0.1, 3),
            ),
            probed_buckets=(0, 1),
            candidate_pool_size=3,
            is_marine_viable=True,
        )
        gate = _all_pass_gate(self.catalog)
        res_base = self.svc.calibrate_and_fuse(bm25_base, dense_base, gate)

        # Anti-naive check: scale BM25 raw scores by 1000x (naive additive fusion would change order)
        bm25_scaled = Bm25LaneResult(
            hits=tuple(
                Bm25LaneHit(h.sku_id, h.species_binomial, h.coral_group, h.raw_bm25 * 1000.0, h.rank, h.matched_terms)
                for h in bm25_base.hits
            ),
            policy_hash="cal_v1",
            cache_hit=False,
            cache_evictions=0,
        )
        res_scaled = self.svc.calibrate_and_fuse(bm25_scaled, dense_base, gate)
        self.assertEqual(
            [c.sku_id for c in res_base.shippable_pool],
            [c.sku_id for c in res_scaled.shippable_pool],
        )
        self.assertEqual(
            [c.rrf_fused_score for c in res_base.shippable_pool],
            [c.rrf_fused_score for c in res_scaled.shippable_pool],
        )

        # CORAL-ACRO-002 (pos=11, ctr=0.34) beats CORAL-MONTI-004 (pos=1, ctr=0.14) via IPS debiasing
        self.assertEqual(res_base.shippable_pool[0].sku_id, "CORAL-ACRO-002")
        ips_tail = compute_ips_debiased_ctr(exposure_pos=11, raw_ctr=0.34, decay_alpha=0.55, clip_min=0.15)
        ips_head = compute_ips_debiased_ctr(exposure_pos=1, raw_ctr=0.14, decay_alpha=0.55, clip_min=0.15)
        self.assertGreater(ips_tail, ips_head)

    def test_empty_relevant_and_embargoed_metrics_safe(self) -> None:
        """Empty relevant set and all-embargoed empty pool avoid ZeroDivisionError with explicit status."""
        empty_rel = evaluate_ranking_metrics(["CORAL-ACRO-001", "CORAL-MONTI-004"], {}, k=5)
        self.assertEqual(empty_rel.ndcg_at_k, 0.0)
        self.assertEqual(empty_rel.recall_at_k, 0.0)
        self.assertEqual(empty_rel.status, ReasonCode.EMPTY_RELEVANT_SET.value)

        all_blocked = evaluate_ranking_metrics([], {"CORAL-ACRO-001": 3, "CORAL-ACRO-002": 2}, k=5)
        self.assertEqual(all_blocked.ndcg_at_k, 0.0)
        self.assertEqual(all_blocked.recall_at_k, 0.0)
        self.assertEqual(all_blocked.status, ReasonCode.ALL_EMBARGOED_EMPTY_POOL.value)

    def test_perfect_ranking_yields_ndcg_and_recall_one(self) -> None:
        metrics = evaluate_ranking_metrics(
            ["CORAL-ACRO-001", "CORAL-ACRO-002", "CORAL-MONTI-004"],
            {"CORAL-ACRO-001": 3, "CORAL-ACRO-002": 3, "CORAL-MONTI-004": 2},
            k=3,
        )
        self.assertEqual(metrics.status, "OK")
        self.assertAlmostEqual(metrics.ndcg_at_k, 1.0, places=6)
        self.assertAlmostEqual(metrics.recall_at_k, 1.0, places=6)
        self.assertAlmostEqual(metrics.mrr, 1.0, places=6)

    def test_embargoed_skus_excluded_from_shippable_pool_and_moved_to_docket(self) -> None:
        bm25 = Bm25LaneResult(
            hits=(
                Bm25LaneHit("CORAL-RICO-016", "Ricordea florida", "SOFT", 12.0, 1),
                Bm25LaneHit("CORAL-ZOAN-013", "Zoanthus sociatus", "SOFT", 10.0, 2),
            ),
            policy_hash="cal_v1",
            cache_hit=False,
            cache_evictions=0,
        )
        dense = DenseCompatResult(
            hits=(
                DenseCompatHit("CORAL-ZOAN-013", "Zoanthus sociatus", "SOFT", 0.9, 2.5, 0.6, 1),
                DenseCompatHit("CORAL-RICO-016", "Ricordea florida", "SOFT", 0.8, 2.0, 0.4, 2),
            ),
            probed_buckets=(0,),
            candidate_pool_size=2,
            is_marine_viable=True,
        )
        gate = GateBatchReport(
            decisions=(
                GateDecision("CORAL-RICO-016", "Ricordea florida", False, "CITES_PERMIT_REVOKED", "DO_NOT_SHIP", (), None),
                GateDecision("CORAL-ZOAN-013", "Zoanthus sociatus", True, "PASS_LIVE_SHIP", "PASS_LIVE_SHIP", (), None),
            ),
            passable_sku_ids=("CORAL-ZOAN-013",),
            embargoed_sku_ids=("CORAL-RICO-016",),
            policy_hash="cal_v1",
            cache_hits=0,
            cache_misses=2,
            overlap_warnings=(),
        )
        res = self.svc.calibrate_and_fuse(bm25, dense, gate)
        self.assertEqual([c.sku_id for c in res.shippable_pool], ["CORAL-ZOAN-013"])
        self.assertEqual(len(res.embargoed_skus), 1)
        self.assertEqual(res.embargoed_skus[0]["sku_id"], "CORAL-RICO-016")

    def test_calibrator_cache_invalidates_on_policy_hash_change(self) -> None:
        """Updating RRF calibrator weights & policy_hash evicts stale fused results."""
        bm25 = Bm25LaneResult(
            hits=(Bm25LaneHit("CORAL-ACRO-001", "Acropora tenuis", "SPS", 12.0, 1),),
            policy_hash="cal_v1",
            cache_hit=False,
            cache_evictions=0,
        )
        dense = DenseCompatResult(
            hits=(DenseCompatHit("CORAL-ACRO-001", "Acropora tenuis", "SPS", 0.95, 2.8, 1.0, 1),),
            probed_buckets=(0,),
            candidate_pool_size=1,
            is_marine_viable=True,
        )
        gate = _all_pass_gate(self.catalog, policy_hash="cal_v1")
        first = self.svc.calibrate_and_fuse(bm25, dense, gate, policy_hash="cal_v1")
        second = self.svc.calibrate_and_fuse(bm25, dense, gate, policy_hash="cal_v1")
        self.assertFalse(first.cache_hit)
        self.assertTrue(second.cache_hit)

        evicted = self.svc.apply_policy_update(RrfCalibratorConfig(rrf_k=20.0), new_policy_hash="cal_v2")
        self.assertEqual(evicted, 1)
        third = self.svc.calibrate_and_fuse(bm25, dense, gate, policy_hash="cal_v2")
        self.assertFalse(third.cache_hit)
        self.assertGreater(third.shippable_pool[0].rrf_fused_score, first.shippable_pool[0].rrf_fused_score)


if __name__ == "__main__":
    unittest.main()
