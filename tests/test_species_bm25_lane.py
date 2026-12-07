"""Unit tests for species_bm25_lane subpackage."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

from aquarium_coral_recall.reef_intent_parser import ReefIntentParserService
from aquarium_coral_recall.species_bm25_lane import (
    Bm25Config,
    CoralSkuRecord,
    SpeciesBm25LaneService,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_sample_catalog() -> list[CoralSkuRecord]:
    raw = json.loads((PROJECT_ROOT / "sample_data" / "coral_catalog.json").read_text(encoding="utf-8"))
    return [CoralSkuRecord.from_dict(item) for item in raw["corals"]]


class TestSpeciesBm25Lane(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = _load_sample_catalog()
        self.parser = ReefIntentParserService()
        self.tank = {
            "par_umol": 260.0,
            "flow_index": 0.7,
            "alk_dkh": 8.0,
            "salinity_ppt": 35.0,
            "calcium_ppm": 425.0,
            "magnesium_ppm": 1330.0,
            "nitrate_ppm": 5.0,
            "temp_c": 25.3,
        }

    def test_binomial_match_ranks_exact_acropora_first(self) -> None:
        svc = SpeciesBm25LaneService(self.catalog, policy_hash="p1")
        intent = self.parser.parse("Acropora tenuis 长枝", self.tank)
        res = svc.retrieve(intent, top_k=5)
        self.assertGreater(len(res.hits), 0)
        self.assertEqual(res.hits[0].sku_id, "CORAL-ACRO-001")
        self.assertFalse(res.cache_hit)

    def test_chinese_slang_retrieves_goniopora_and_torch(self) -> None:
        svc = SpeciesBm25LaneService(self.catalog, policy_hash="p1")
        intent = self.parser.parse("红单胞 24K金火柴头", self.tank)
        res = svc.retrieve(intent, top_k=5)
        top_ids = {h.sku_id for h in res.hits[:3]}
        self.assertIn("CORAL-GONI-009", top_ids)
        self.assertIn("CORAL-EUPH-007", top_ids)

    def test_cache_hit_on_identical_policy_hash(self) -> None:
        svc = SpeciesBm25LaneService(self.catalog, policy_hash="hash_v1")
        intent = self.parser.parse("草莓蛋糕 Acropora", self.tank)
        first = svc.retrieve(intent)
        second = svc.retrieve(intent)
        self.assertFalse(first.cache_hit)
        self.assertTrue(second.cache_hit)
        self.assertEqual(first.hits, second.hits)

    def test_policy_hash_change_invalidates_bm25_cache(self) -> None:
        """Changing BM25 boost hyperparameters & policy_hash evicts stale cache."""
        svc = SpeciesBm25LaneService(self.catalog, policy_hash="hash_v1")
        intent = self.parser.parse("Acropora tenuis", self.tank)
        first = svc.retrieve(intent)
        self.assertEqual(svc.cache_size, 1)

        evicted = svc.apply_policy_update(Bm25Config(binomial_boost=5.0), new_policy_hash="hash_v2")
        self.assertEqual(evicted, 1)
        self.assertEqual(svc.cache_size, 0)

        second = svc.retrieve(intent)
        self.assertFalse(second.cache_hit)
        self.assertEqual(second.policy_hash, "hash_v2")
        self.assertGreater(second.hits[0].raw_bm25, first.hits[0].raw_bm25)

    def test_unmatched_freshwater_terms_return_empty_hits(self) -> None:
        svc = SpeciesBm25LaneService(self.catalog, policy_hash="p1")
        intent = self.parser.parse("淡水草缸莫斯水草泥", self.tank)
        res = svc.retrieve(intent)
        self.assertEqual(res.hits, ())

    def test_empty_catalog_safe_scoring(self) -> None:
        svc = SpeciesBm25LaneService([], policy_hash="p1")
        hits = svc.score_raw_terms(("acropora", "tenuis"))
        self.assertEqual(hits, [])


if __name__ == "__main__":
    unittest.main()
