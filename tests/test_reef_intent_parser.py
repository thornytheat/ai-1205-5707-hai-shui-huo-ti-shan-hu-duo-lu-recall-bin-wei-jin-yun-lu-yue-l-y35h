"""Unit tests for reef_intent_parser subpackage."""

from __future__ import annotations

import unittest

from aquarium_coral_recall.reef_intent_parser import (
    CoralGroupHint,
    ReefIntentParserService,
    TankTelemetry,
)


class TestReefIntentParser(unittest.TestCase):
    def setUp(self) -> None:
        self.parser = ReefIntentParserService()
        self.sps_tank = {
            "par_umol": 350.0,
            "flow_index": 0.85,
            "alk_dkh": 7.8,
            "salinity_ppt": 35.0,
            "calcium_ppm": 430.0,
            "magnesium_ppm": 1340.0,
            "nitrate_ppm": 3.5,
            "temp_c": 25.2,
            "experience_tier": 4.5,
        }

    def test_bilingual_token_spans_match_raw_offsets(self) -> None:
        raw = "高光 Acropora tenuis 长枝 SPS"
        intent = self.parser.parse(raw, self.sps_tank)
        for tok in intent.tokens:
            self.assertEqual(raw[tok.start : tok.end], tok.surface)
        self.assertIn("Acropora", intent.genus_hints)
        self.assertEqual(intent.coral_group_hint, CoralGroupHint.SPS)

    def test_nfkc_fullwidth_normalization(self) -> None:
        raw = "Ａｃｒｏｐｏｒａ　ｍｉｌｌｅｐｏｒａ　草莓蛋糕"
        intent = self.parser.parse(raw, self.sps_tank)
        self.assertIn("acropora", intent.expanded_terms)
        self.assertIn("millepora", intent.expanded_terms)
        self.assertIn("shortcake", intent.expanded_terms)
        self.assertIn("Acropora", intent.genus_hints)

    def test_lps_slang_expansion_for_torch_and_goniopora(self) -> None:
        raw = "24K金火柴头 和 红单胞"
        intent = self.parser.parse(raw, self.sps_tank)
        self.assertEqual(intent.coral_group_hint, CoralGroupHint.LPS)
        self.assertIn("Euphyllia", intent.genus_hints)
        self.assertIn("Goniopora", intent.genus_hints)
        self.assertIn("glabrescens", intent.expanded_terms)
        self.assertIn("stokesi", intent.expanded_terms)

    def test_soft_coral_group_inference(self) -> None:
        raw = "新手 纽扣 气泡菇 皮革"
        intent = self.parser.parse(raw, self.sps_tank)
        self.assertEqual(intent.coral_group_hint, CoralGroupHint.SOFT)
        self.assertIn("Zoanthus", intent.genus_hints)
        self.assertIn("Discosoma", intent.genus_hints)
        self.assertIn("Sarcophyton", intent.genus_hints)

    def test_freshwater_tank_flagged_non_marine_viable(self) -> None:
        freshwater_tank = dict(self.sps_tank, salinity_ppt=0.5, par_umol=35.0, alk_dkh=4.0)
        intent = self.parser.parse("淡水草缸", freshwater_tank)
        self.assertFalse(intent.is_marine_viable)
        self.assertIn("NON_MARINE_SALINITY", intent.diagnostic_flags)
        self.assertIn("ALKALINITY_OUT_OF_RANGE", intent.diagnostic_flags)

    def test_empty_query_preserves_tank_telemetry_without_crashing(self) -> None:
        tank_obj = TankTelemetry.from_dict(self.sps_tank, route_corridor="HK-SH", ship_ts="2026-12-05T10:00:00Z")
        intent = self.parser.parse("", tank_obj)
        self.assertEqual(intent.tokens, ())
        self.assertEqual(intent.coral_group_hint, CoralGroupHint.ANY)
        self.assertTrue(intent.is_marine_viable)
        self.assertEqual(intent.tank.route_corridor, "HK-SH")


if __name__ == "__main__":
    unittest.main()
