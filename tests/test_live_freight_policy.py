"""Unit tests for live_freight_policy subpackage."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from aquarium_coral_recall.cites_embargo_gate import (
    CitesEmbargoGateService,
    CitesPermitRecord,
    EmbargoFilterConfig,
    WeatherCorridorWindow,
)
from aquarium_coral_recall.coral_rrf_calibrator import CoralRrfCalibratorService, RrfCalibratorConfig
from aquarium_coral_recall.core.reef_sqlite import (
    InvalidCoralInputError,
    PolicyWindowOverlapError,
    ReefSqliteStore,
    StalePolicyVersionError,
)
from aquarium_coral_recall.live_freight_policy import (
    LiveFreightPolicyService,
    PolicyRolloutRequest,
)
from aquarium_coral_recall.reef_intent_parser import ReefIntentParserService
from aquarium_coral_recall.reef_recall_journal import ReefRecallJournalService
from aquarium_coral_recall.species_bm25_lane import Bm25Config, CoralSkuRecord, SpeciesBm25LaneService
from aquarium_coral_recall.tank_compat_dense import CoralHabitatProfile, TankCompatDenseService

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TestLiveFreightPolicy(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "policy_test.sqlite"
        self.policy_cfg = json.loads((PROJECT_ROOT / "configs" / "reef_policy.json").read_text(encoding="utf-8"))
        cat_raw = json.loads((PROJECT_ROOT / "sample_data" / "coral_catalog.json").read_text(encoding="utf-8"))
        win_raw = json.loads((PROJECT_ROOT / "sample_data" / "cites_and_weather_windows.json").read_text(encoding="utf-8"))

        self.catalog = [CoralSkuRecord.from_dict(x) for x in cat_raw["corals"]]
        self.permits = [CitesPermitRecord.from_dict(x) for x in win_raw["cites_permits"]]
        self.windows = [WeatherCorridorWindow.from_dict(x) for x in win_raw["weather_corridors"]]

        self.store = ReefSqliteStore(self.db_path)
        self.bm25 = SpeciesBm25LaneService(self.catalog, Bm25Config.from_dict(self.policy_cfg["bm25"]))
        self.dense = TankCompatDenseService([CoralHabitatProfile.from_dict(x) for x in cat_raw["corals"]])
        self.gate = CitesEmbargoGateService(
            self.permits, self.windows, EmbargoFilterConfig.from_policy_dict(self.policy_cfg)
        )
        self.calibrator = CoralRrfCalibratorService(
            self.catalog, RrfCalibratorConfig.from_policy_dict(self.policy_cfg)
        )
        self.journal = ReefRecallJournalService(self.store, snapshot_dir=Path(self._tmp.name))
        self.policy_svc = LiveFreightPolicyService(
            store=self.store,
            initial_policy=self.policy_cfg,
            bm25_service=self.bm25,
            gate_service=self.gate,
            calibrator_service=self.calibrator,
            journal_service=self.journal,
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_bootstrap_initializes_version_one_in_sqlite_wal(self) -> None:
        snap = self.policy_svc.current_policy()
        self.assertEqual(snap.version, 1)
        self.assertEqual(snap.edition, "2026.12.01-r1")
        self.assertEqual(self.bm25.policy_hash, snap.policy_hash)
        self.assertEqual(self.gate.policy_hash, snap.policy_hash)
        self.assertEqual(self.calibrator.policy_hash, snap.policy_hash)

    def test_optimistic_lock_rejects_stale_rollout(self) -> None:
        """Stale expected_version rollout raises StalePolicyVersionError without overwriting WAL."""
        v1 = self.policy_svc.current_policy()
        receipt = self.policy_svc.rollout_policy(
            PolicyRolloutRequest(
                expected_version=v1.version,
                edition="2026.12.02-r2",
                updated_by="ops-lead",
                reason="Tighten winter cold floor",
                thermal_embargo_patch={"cold_floor_c": 3.5},
            )
        )
        self.assertEqual(receipt.to_version, 2)

        with self.assertRaises(StalePolicyVersionError) as ctx:
            self.policy_svc.rollout_policy(
                PolicyRolloutRequest(
                    expected_version=1,  # stale!
                    edition="2026.12.02-stale",
                    updated_by="rogue-worker",
                    reason="Stale overwrite attempt",
                    thermal_embargo_patch={"cold_floor_c": 0.5},
                )
            )
        self.assertEqual(ctx.exception.expected_version, 1)
        self.assertEqual(ctx.exception.actual_version, 2)
        self.assertEqual(self.policy_svc.current_policy().payload["thermal_embargo"]["cold_floor_c"], 3.5)

    def test_overlapping_policy_windows_detected(self) -> None:
        """Overlapping half-open weather/permit windows are rejected while touching windows pass."""
        v1 = self.policy_svc.current_policy()
        overlapping_windows = [
            {
                "window_id": "WX-SZ-SH-A",
                "corridor": "SZ-SH",
                "start_ts": "2026-12-05T00:00:00Z",
                "end_ts": "2026-12-05T14:00:00Z",
                "min_route_temp_c": 12.0,
                "max_route_temp_c": 22.0,
            },
            {
                "window_id": "WX-SZ-SH-B",
                "corridor": "SZ-SH",
                "start_ts": "2026-12-05T12:00:00Z",
                "end_ts": "2026-12-06T00:00:00Z",
                "min_route_temp_c": 1.0,
                "max_route_temp_c": 10.0,
            },
        ]
        with self.assertRaises(PolicyWindowOverlapError):
            self.policy_svc.rollout_policy(
                PolicyRolloutRequest(
                    expected_version=v1.version,
                    edition="2026.12.02-overlap",
                    updated_by="ops",
                    reason="Bad overlapping corridor schedule",
                    weather_corridors=overlapping_windows,
                )
            )

        # Touching intervals [00:00, 12:00) and [12:00, 24:00) must succeed!
        touching_windows = [
            {**overlapping_windows[0], "end_ts": "2026-12-05T12:00:00Z"},
            overlapping_windows[1],
        ]
        receipt = self.policy_svc.rollout_policy(
            PolicyRolloutRequest(
                expected_version=v1.version,
                edition="2026.12.02-touching",
                updated_by="ops",
                reason="Valid adjacent corridor segments",
                weather_corridors=touching_windows,
            )
        )
        self.assertEqual(receipt.to_version, 2)

    def test_policy_hash_cache_invalidation_propagation(self) -> None:
        """Rollout invalidates caches across bm25, gate, and calibrator and writes journal audit."""
        parser = ReefIntentParserService()
        tank = {
            "par_umol": 350.0,
            "flow_index": 0.85,
            "alk_dkh": 7.8,
            "salinity_ppt": 35.0,
            "calcium_ppm": 430.0,
            "magnesium_ppm": 1340.0,
            "nitrate_ppm": 3.5,
            "temp_c": 25.2,
        }
        intent = parser.parse("Acropora tenuis", tank, route_corridor="QD-HRB", ship_ts="2026-12-05T14:00:00Z")
        snap1 = self.policy_svc.current_policy()

        # Populate caches in all 3 downstream modules
        bm25_1 = self.bm25.retrieve(intent, policy_hash=snap1.policy_hash)
        dense_1 = self.dense.retrieve_for_intent(intent)
        gate_1 = self.gate.evaluate_batch(self.catalog[:4], "QD-HRB", "2026-12-05T14:00:00Z", policy_hash=snap1.policy_hash)
        cal_1 = self.calibrator.calibrate_and_fuse(bm25_1, dense_1, gate_1, policy_hash=snap1.policy_hash)
        self.assertFalse(cal_1.cache_hit)
        self.assertEqual(self.bm25.cache_size, 1)
        self.assertEqual(self.gate.cache_size, 4)
        self.assertEqual(self.calibrator.cache_size, 1)

        # Rollout policy tightening cold floor from 2.0C to 5.0C and changing BM25 boost
        receipt = self.policy_svc.rollout_policy(
            PolicyRolloutRequest(
                expected_version=snap1.version,
                edition="2026.12.05-freeze",
                updated_by="ops",
                reason="Cold front arrival on QD-HRB",
                thermal_embargo_patch={"cold_floor_c": 5.0},
                bm25_patch={"binomial_boost": 3.2},
            )
        )
        self.assertEqual(receipt.evicted_counts["species_bm25_lane"], 1)
        self.assertEqual(receipt.evicted_counts["cites_embargo_gate"], 4)
        self.assertEqual(receipt.evicted_counts["coral_rrf_calibrator"], 1)
        self.assertEqual(self.bm25.cache_size, 0)
        self.assertEqual(self.gate.cache_size, 0)
        self.assertEqual(self.calibrator.cache_size, 0)

        # Next query must recompute with new policy hash and updated embargo outcome
        bm25_2 = self.bm25.retrieve(intent, policy_hash=receipt.policy_hash)
        gate_2 = self.gate.evaluate_batch(self.catalog[:4], "QD-HRB", "2026-12-05T14:00:00Z", policy_hash=receipt.policy_hash)
        self.assertFalse(bm25_2.cache_hit)
        self.assertEqual(gate_2.cache_hits, 0)
        self.assertEqual(len(gate_2.embargoed_sku_ids), 4)
        invalidations = self.store.list_invalidations(limit=5)
        self.assertEqual(invalidations[0]["new_policy_hash"], receipt.policy_hash)

    def test_invalid_thermal_thresholds_rejected(self) -> None:
        v1 = self.policy_svc.current_policy()
        with self.assertRaises(InvalidCoralInputError):
            self.policy_svc.rollout_policy(
                PolicyRolloutRequest(
                    expected_version=v1.version,
                    edition="bad-thermal",
                    updated_by="ops",
                    reason="Cold floor >= heat ceiling",
                    thermal_embargo_patch={"cold_floor_c": 38.0, "heat_ceiling_c": 36.0},
                )
            )

    def test_wal_persists_across_store_reopen(self) -> None:
        v1 = self.policy_svc.current_policy()
        self.policy_svc.rollout_policy(
            PolicyRolloutRequest(
                expected_version=v1.version,
                edition="2026.12.09-persisted",
                updated_by="ops",
                reason="Verify durability",
                thermal_embargo_patch={"cold_floor_c": 2.5},
            )
        )
        reopened_store = ReefSqliteStore(self.db_path)
        reopened_svc = LiveFreightPolicyService(reopened_store, self.policy_cfg)
        snap = reopened_svc.current_policy()
        self.assertEqual(snap.version, 2)
        self.assertEqual(snap.edition, "2026.12.09-persisted")


if __name__ == "__main__":
    unittest.main()
