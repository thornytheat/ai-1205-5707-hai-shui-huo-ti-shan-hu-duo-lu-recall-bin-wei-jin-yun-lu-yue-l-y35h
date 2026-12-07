"""Top-level orchestrator wiring all 7 independent coral recall and embargo subpackages."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from aquarium_coral_recall.cites_embargo_gate.contracts import (
    CitesPermitRecord,
    EmbargoFilterConfig,
    WeatherCorridorWindow,
)
from aquarium_coral_recall.cites_embargo_gate.service import CitesEmbargoGateService
from aquarium_coral_recall.coral_rrf_calibrator.contracts import RrfCalibratorConfig
from aquarium_coral_recall.coral_rrf_calibrator.service import CoralRrfCalibratorService
from aquarium_coral_recall.core.reef_sqlite import ReefSqliteStore, resolve_state_dir
from aquarium_coral_recall.live_freight_policy.contracts import PolicyRolloutRequest
from aquarium_coral_recall.live_freight_policy.service import LiveFreightPolicyService
from aquarium_coral_recall.reef_intent_parser.service import ReefIntentParserService
from aquarium_coral_recall.reef_recall_journal.service import ReefRecallJournalService
from aquarium_coral_recall.shipping_quota_hold import (
    HoldRequest,
    HoldServiceConfig,
    ShippingQuotaHoldService,
)
from aquarium_coral_recall.species_bm25_lane.contracts import Bm25Config, CoralSkuRecord
from aquarium_coral_recall.species_bm25_lane.service import SpeciesBm25LaneService
from aquarium_coral_recall.tank_compat_dense.contracts import CoralHabitatProfile, DenseAnnConfig
from aquarium_coral_recall.tank_compat_dense.service import TankCompatDenseService


def _default_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _resolve_data_dir(data_dir: str | Path | None = None) -> Path:
    if data_dir is not None:
        return Path(data_dir)
    env_val = os.environ.get("REEF_DATA_DIR")
    if env_val:
        return Path(env_val)
    return _default_project_root() / "sample_data"


def _resolve_config_path(config_path: str | Path | None = None) -> Path:
    if config_path is not None:
        return Path(config_path)
    env_val = os.environ.get("REEF_CONFIG_PATH")
    if env_val:
        return Path(env_val)
    return _default_project_root() / "configs" / "reef_policy.json"


class CoralRecallPipeline:
    """End-to-end orchestrator linking parser, dual recall lanes, CITES/thermal gate, calibrator, policy WAL, and journal."""

    def __init__(
        self,
        data_dir: str | Path | None = None,
        config_path: str | Path | None = None,
        db_path: str | Path | None = None,
        snapshot_dir: str | Path | None = None,
    ) -> None:
        self.data_dir = _resolve_data_dir(data_dir)
        self.config_path = _resolve_config_path(config_path)

        policy_payload = json.loads(self.config_path.read_text(encoding="utf-8"))
        catalog_raw = json.loads((self.data_dir / "coral_catalog.json").read_text(encoding="utf-8"))
        windows_raw = json.loads((self.data_dir / "cites_and_weather_windows.json").read_text(encoding="utf-8"))
        scenarios_raw = json.loads((self.data_dir / "reef_queries_and_tanks.json").read_text(encoding="utf-8"))

        self.catalog: list[CoralSkuRecord] = [
            CoralSkuRecord.from_dict(item) for item in catalog_raw.get("corals", [])
        ]
        self.catalog_by_sku: dict[str, CoralSkuRecord] = {item.sku_id: item for item in self.catalog}
        self.permits: list[CitesPermitRecord] = [
            CitesPermitRecord.from_dict(item) for item in windows_raw.get("cites_permits", [])
        ]
        self.weather_windows: list[WeatherCorridorWindow] = [
            WeatherCorridorWindow.from_dict(item) for item in windows_raw.get("weather_corridors", [])
        ]
        self.scenarios: list[dict[str, Any]] = list(scenarios_raw.get("scenarios", []))

        state_root = resolve_state_dir(snapshot_dir)
        self.store = ReefSqliteStore(db_path=db_path or (state_root / "reef_state.sqlite"))
        self.intent_parser = ReefIntentParserService()
        self.bm25_lane = SpeciesBm25LaneService(
            catalog=self.catalog,
            config=Bm25Config.from_dict(policy_payload.get("bm25", {})),
        )
        self.dense_lane = TankCompatDenseService(
            profiles=[CoralHabitatProfile.from_dict(item) for item in catalog_raw.get("corals", [])],
            config=DenseAnnConfig.from_dict(policy_payload.get("dense_ann", {})),
        )
        self.embargo_gate = CitesEmbargoGateService(
            permits=self.permits,
            weather_windows=self.weather_windows,
            config=EmbargoFilterConfig.from_policy_dict(policy_payload),
        )
        self.calibrator = CoralRrfCalibratorService(
            catalog=self.catalog,
            config=RrfCalibratorConfig.from_policy_dict(policy_payload),
        )
        self.journal = ReefRecallJournalService(store=self.store, snapshot_dir=state_root)
        self.hold_service = ShippingQuotaHoldService(
            store=self.store,
            catalog=self.catalog,
            config=HoldServiceConfig.from_policy_dict(policy_payload),
            embargo_gate=self.embargo_gate,
            permits=self.permits,
        )
        self.policy_manager = LiveFreightPolicyService(
            store=self.store,
            initial_policy=policy_payload,
            bm25_service=self.bm25_lane,
            gate_service=self.embargo_gate,
            calibrator_service=self.calibrator,
            journal_service=self.journal,
        )

    def run_query(
        self,
        query: str,
        tank: dict[str, Any],
        route_corridor: str = "SZ-SH",
        ship_ts: str = "2026-12-05T12:00:00Z",
        scenario_id: str = "ADHOC-QUERY",
        relevant_skus: dict[str, int | float] | None = None,
        eval_k: int = 5,
        record_journal: bool = True,
    ) -> dict[str, Any]:
        """Run multi-lane recall, CITES/thermal compliance gate, calibration, and journal logging."""
        policy_snap = self.policy_manager.current_policy()
        intent = self.intent_parser.parse(
            raw_query=query,
            tank=tank,
            route_corridor=route_corridor,
            ship_ts=ship_ts,
        )
        bm25_res = self.bm25_lane.retrieve(intent, policy_hash=policy_snap.policy_hash)
        dense_res = self.dense_lane.retrieve_for_intent(intent)

        union_ids: list[str] = []
        seen: set[str] = set()
        for hit_id in [h.sku_id for h in bm25_res.hits] + [h.sku_id for h in dense_res.hits]:
            if hit_id not in seen and hit_id in self.catalog_by_sku:
                seen.add(hit_id)
                union_ids.append(hit_id)

        candidate_skus = [self.catalog_by_sku[sid] for sid in union_ids]
        gate_report = self.embargo_gate.evaluate_batch(
            skus=candidate_skus,
            corridor=intent.tank.route_corridor,
            ship_ts=intent.tank.ship_ts,
            policy_hash=policy_snap.policy_hash,
        )
        calibrated = self.calibrator.calibrate_and_fuse(
            bm25_result=bm25_res,
            dense_result=dense_res,
            gate_report=gate_report,
            relevant_skus=relevant_skus,
            eval_k=eval_k,
            policy_hash=policy_snap.policy_hash,
        )

        journal_entry_id = None
        receipt_dict = None
        snapshot_path = None
        if record_journal:
            entry_id, receipt, snap_file = self.journal.record_recall_run(
                scenario_id=scenario_id,
                policy_version=policy_snap.version,
                gate_report=gate_report,
                calibrated=calibrated,
                export_snapshot=True,
            )
            journal_entry_id = entry_id
            receipt_dict = receipt.to_dict()
            snapshot_path = str(snap_file) if snap_file else None

        return {
            "scenario_id": scenario_id,
            "policy_version": policy_snap.version,
            "policy_hash": policy_snap.policy_hash,
            "intent": intent.to_dict(),
            "bm25_lane": bm25_res.to_dict(),
            "dense_lane": dense_res.to_dict(),
            "gate_report": gate_report.to_dict(),
            "calibrated_result": calibrated.to_dict(),
            "journal_entry_id": journal_entry_id,
            "reconciliation": receipt_dict,
            "snapshot_path": snapshot_path,
        }

    def run_scenario(self, scenario: dict[str, Any], record_journal: bool = True) -> dict[str, Any]:
        """Execute a structured scenario fixture from sample_data."""
        return self.run_query(
            query=str(scenario["query"]),
            tank=dict(scenario["tank"]),
            route_corridor=str(scenario.get("route_corridor", "SZ-SH")),
            ship_ts=str(scenario.get("ship_ts", "2026-12-05T12:00:00Z")),
            scenario_id=str(scenario.get("scenario_id", "SCENARIO")),
            relevant_skus=scenario.get("relevant_skus"),
            record_journal=record_journal,
        )

    def reserve_hold(self, request: HoldRequest) -> dict[str, Any]:
        """Phase 1: reserve SKU harvest quota and shared CITES permit quota without confirming dispatch."""
        policy_snap = self.policy_manager.current_policy()
        receipt = self.hold_service.reserve(request, policy_hash=policy_snap.policy_hash)
        return receipt.to_dict()

    def confirm_hold(self, hold_id: str, voucher: str) -> dict[str, Any]:
        """Phase 2a: confirm shipment; held units convert into confirmed quota consumption."""
        return self.hold_service.confirm(hold_id=hold_id, voucher=voucher).to_dict()

    def release_hold(self, hold_id: str, voucher: str, reason: str = "CLIENT_CANCEL") -> dict[str, Any]:
        """Phase 2b: cancel an active hold and refund both quota pools."""
        return self.hold_service.release(hold_id=hold_id, voucher=voucher, reason=reason).to_dict()

    def get_hold_status(self, hold_id: str) -> dict[str, Any]:
        """Read a hold receipt with current remaining quota without mutating ledger counters."""
        return self.hold_service.get_hold_status(hold_id).to_dict()

    def list_holds(self, state: str | None = None, limit: int = 50) -> dict[str, Any]:
        """List hold records optionally filtered by lifecycle state."""
        return {"holds": self.hold_service.list_holds(state=state, limit=limit)}

    def get_quota_pools(self) -> dict[str, Any]:
        """Return remaining-quota views for every SKU harvest pool and shared CITES permit pool."""
        return self.hold_service.list_pools()

    def sweep_expired_holds(self) -> dict[str, Any]:
        """Expire overdue holds and return their reserved units to the available quota pools."""
        return self.hold_service.sweep_expired().to_dict()

    def run_demo_suite(self) -> dict[str, Any]:
        """Run standard reef recall and embargo scenarios from sample_data."""
        results = [
            self.run_scenario(sc)
            for sc in self.scenarios
            if not str(sc.get("scenario_id", "")).startswith("SCN-DEGRADED")
        ]
        return {
            "mode": "demo",
            "policy": self.policy_manager.current_policy().to_dict(),
            "scenario_count": len(results),
            "results": results,
            "journal_summary": self.journal.get_audit_summary(limit=10).to_dict(),
        }

    def run_degraded_suite(self) -> dict[str, Any]:
        """Run degraded empty-relevant / non-marine tank scenarios plus policy rollout check."""
        degraded_scenarios = [
            sc for sc in self.scenarios if str(sc.get("scenario_id", "")).startswith("SCN-DEGRADED")
        ]
        if not degraded_scenarios and self.scenarios:
            degraded_scenarios = [self.scenarios[-1]]

        degraded_runs = [self.run_scenario(sc) for sc in degraded_scenarios]

        # Also test extreme-cold fallback + cross-module cache invalidation propagation
        snap = self.policy_manager.current_policy()
        rollout_receipt = self.policy_manager.rollout_policy(
            PolicyRolloutRequest(
                expected_version=snap.version,
                edition=f"{snap.edition}-tight-cold",
                updated_by="degraded_cli_check",
                reason="Tighten cold floor to 4.0C and confirm downstream cache invalidation",
                thermal_embargo_patch={"cold_floor_c": 4.0},
            )
        )
        rerun = self.run_scenario(self.scenarios[2]) if len(self.scenarios) > 2 else degraded_runs[0]
        return {
            "mode": "degraded",
            "degraded_runs": degraded_runs,
            "rollout_receipt": rollout_receipt.to_dict(),
            "post_rollout_probe": {
                "scenario_id": rerun["scenario_id"],
                "policy_hash": rerun["policy_hash"],
                "bm25_cache_hit": rerun["bm25_lane"]["cache_hit"],
                "gate_cache_misses": rerun["gate_report"]["cache_misses"],
                "embargoed_count": len(rerun["gate_report"]["embargoed_sku_ids"]),
            },
            "journal_summary": self.journal.get_audit_summary(limit=10).to_dict(),
        }
