"""Unit tests for tank_compat_dense subpackage."""

from __future__ import annotations

import json
import math
from pathlib import Path
import unittest

from aquarium_coral_recall.reef_intent_parser import CoralGroupHint, ReefIntentParserService, TankTelemetry
from aquarium_coral_recall.tank_compat_dense import DenseAnnConfig, TankCompatDenseService
from aquarium_coral_recall.tank_compat_dense.parameter_ann import stabilized_softmax_weights

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_dense_service(config: DenseAnnConfig | None = None) -> TankCompatDenseService:
    raw = json.loads((PROJECT_ROOT / "sample_data" / "coral_catalog.json").read_text(encoding="utf-8"))
    return TankCompatDenseService.from_catalog_dicts(raw["corals"], config=config)


class TestTankCompatDense(unittest.TestCase):
    def setUp(self) -> None:
        self.parser = ReefIntentParserService()
        self.dense = _load_dense_service()

    def test_high_par_sps_tank_matches_acropora_above_mushrooms(self) -> None:
        tank = {
            "par_umol": 365.0,
            "flow_index": 0.88,
            "alk_dkh": 7.8,
            "salinity_ppt": 35.0,
            "calcium_ppm": 430.0,
            "magnesium_ppm": 1340.0,
            "nitrate_ppm": 3.0,
            "temp_c": 25.2,
            "experience_tier": 4.5,
        }
        intent = self.parser.parse("SPS 长枝", tank)
        res = self.dense.retrieve_for_intent(intent, top_k=6)
        self.assertTrue(res.is_marine_viable)
        top_groups = [h.coral_group for h in res.hits[:3]]
        self.assertIn("SPS", top_groups)
        self.assertNotIn("SOFT", top_groups[:2])

    def test_low_par_nano_tank_favors_soft_and_lps(self) -> None:
        tank = {
            "par_umol": 85.0,
            "flow_index": 0.24,
            "alk_dkh": 8.5,
            "salinity_ppt": 34.5,
            "calcium_ppm": 405.0,
            "magnesium_ppm": 1300.0,
            "nitrate_ppm": 15.0,
            "temp_c": 25.4,
            "experience_tier": 1.5,
        }
        intent = self.parser.parse("新手 菇 纽扣", tank)
        res = self.dense.retrieve_for_intent(intent, top_k=5)
        self.assertEqual(res.hits[0].coral_group, "SOFT")
        prob_sum = sum(h.calibrated_affinity for h in res.hits)
        self.assertAlmostEqual(prob_sum, 1.0, places=6)

    def test_non_marine_salinity_triggers_mismatch_notes(self) -> None:
        tank = {
            "par_umol": 35.0,
            "flow_index": 0.05,
            "alk_dkh": 4.2,
            "salinity_ppt": 0.5,
            "calcium_ppm": 60.0,
            "magnesium_ppm": 120.0,
            "nitrate_ppm": 45.0,
            "temp_c": 22.0,
            "experience_tier": 1.0,
        }
        intent = self.parser.parse("水草", tank)
        res = self.dense.retrieve_for_intent(intent, top_k=4)
        self.assertFalse(res.is_marine_viable)
        for hit in res.hits:
            self.assertIn("NON_MARINE_TANK", hit.mismatch_notes)
            self.assertTrue(any(n.startswith("SALINITY_CRITICAL") for n in hit.mismatch_notes))

    def test_multi_probe_buckets_return_valid_indices(self) -> None:
        tank_obj = TankTelemetry(
            par_umol=140.0,
            flow_index=0.4,
            alk_dkh=8.4,
            salinity_ppt=34.7,
            calcium_ppm=425.0,
            magnesium_ppm=1330.0,
            nitrate_ppm=11.0,
            temp_c=25.5,
        )
        res = self.dense.retrieve_for_tank(tank_obj, group_hint=CoralGroupHint.LPS)
        self.assertGreaterEqual(len(res.probed_buckets), 1)
        self.assertGreaterEqual(res.candidate_pool_size, 4)

    def test_stabilized_softmax_weights_handles_extreme_logits(self) -> None:
        """Dense affinity softmax handles +/-500 logits and -inf masks without NaN."""
        weights = stabilized_softmax_weights([500.0, 498.0, float("-inf")], temperature=1.0)
        self.assertTrue(all(math.isfinite(w) for w in weights))
        self.assertEqual(weights[2], 0.0)
        self.assertAlmostEqual(sum(weights), 1.0, places=6)

        all_masked = stabilized_softmax_weights([float("-inf"), float("-inf")], temperature=0.5)
        self.assertEqual(all_masked, [0.0, 0.0])

    def test_empty_catalog_returns_empty_result(self) -> None:
        empty_svc = TankCompatDenseService([])
        tank_obj = TankTelemetry(200.0, 0.5, 8.0, 35.0, 420.0, 1320.0, 5.0, 25.0)
        res = empty_svc.retrieve_for_tank(tank_obj)
        self.assertEqual(res.hits, ())
        self.assertEqual(res.candidate_pool_size, 0)


if __name__ == "__main__":
    unittest.main()
