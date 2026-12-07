"""Priority-arbitrated compliance engine with half-open windows and policy-hash caching."""

from __future__ import annotations

from typing import Callable

from aquarium_coral_recall.cites_embargo_gate.contracts import (
    CitesPermitRecord,
    EmbargoFilterConfig,
    GateDecision,
    RuleConflictReport,
    TriggeredRule,
    WeatherCorridorWindow,
)
from aquarium_coral_recall.core.reef_sqlite import ReasonCode, parse_utc_epoch
from aquarium_coral_recall.species_bm25_lane.contracts import CoralSkuRecord

RuleEvaluator = Callable[
    [CoralSkuRecord, dict[str, CitesPermitRecord], list[WeatherCorridorWindow], float, EmbargoFilterConfig],
    list[TriggeredRule],
]


def in_half_open_window(ship_epoch: float, start_ts: str, end_ts: str) -> bool:
    """Evaluate strict half-open membership: start <= ship_epoch < end."""
    start_epoch = parse_utc_epoch(start_ts)
    end_epoch = parse_utc_epoch(end_ts)
    return start_epoch <= ship_epoch < end_epoch


def find_corridor_windows(
    windows: list[WeatherCorridorWindow],
    corridor: str,
    ship_epoch: float,
) -> tuple[list[WeatherCorridorWindow], tuple[str, ...]]:
    """Find active half-open weather windows for a corridor and detect overlaps."""
    matching: list[WeatherCorridorWindow] = []
    for win in windows:
        if win.corridor == corridor and in_half_open_window(ship_epoch, win.start_ts, win.end_ts):
            matching.append(win)

    overlap_flags: list[str] = []
    if len(matching) > 1:
        ids = ",".join(sorted(w.window_id for w in matching))
        overlap_flags.append(f"OVERLAPPING_WEATHER_WINDOWS({corridor}:{ids})")
    return matching, tuple(overlap_flags)


def _eval_cites_permit_rule(
    sku: CoralSkuRecord,
    permits: dict[str, CitesPermitRecord],
    _windows: list[WeatherCorridorWindow],
    ship_epoch: float,
    config: EmbargoFilterConfig,
) -> list[TriggeredRule]:
    if sku.cites_appendix == "NONE" or not config.require_appendix_ii_permit:
        return []

    ranks = config.priority_ranks
    if not sku.permit_id or sku.permit_id not in permits:
        code = ReasonCode.CITES_PERMIT_MISSING.value
        return [
            TriggeredRule(
                rule_code=code,
                priority_rank=ranks.get(code, 12),
                blocking=True,
                detail=f"Appendix {sku.cites_appendix} SKU missing valid permit '{sku.permit_id}'",
            )
        ]

    permit = permits[sku.permit_id]
    triggered: list[TriggeredRule] = []
    if permit.status.upper() != "ACTIVE":
        code = ReasonCode.CITES_PERMIT_REVOKED.value
        triggered.append(
            TriggeredRule(
                rule_code=code,
                priority_rank=ranks.get(code, 10),
                blocking=True,
                detail=f"Permit {permit.permit_id} status is {permit.status}",
            )
        )

    if not in_half_open_window(ship_epoch, permit.valid_from, permit.valid_until):
        code = ReasonCode.CITES_WINDOW_INACTIVE.value
        triggered.append(
            TriggeredRule(
                rule_code=code,
                priority_rank=ranks.get(code, 20),
                blocking=True,
                detail=f"Ship epoch outside half-open [{permit.valid_from}, {permit.valid_until})",
            )
        )
    return triggered


def _eval_quota_and_origin_rule(
    sku: CoralSkuRecord,
    _permits: dict[str, CitesPermitRecord],
    _windows: list[WeatherCorridorWindow],
    _ship_epoch: float,
    config: EmbargoFilterConfig,
) -> list[TriggeredRule]:
    ranks = config.priority_ranks
    triggered: list[TriggeredRule] = []
    if sku.harvest_quota_remaining < config.min_quota_remaining:
        code = ReasonCode.HARVEST_QUOTA_EXHAUSTED.value
        triggered.append(
            TriggeredRule(
                rule_code=code,
                priority_rank=ranks.get(code, 40),
                blocking=True,
                detail=f"Remaining harvest quota {sku.harvest_quota_remaining} < {config.min_quota_remaining}",
            )
        )
    if sku.origin_region in config.quarantined_origins:
        code = ReasonCode.ORIGIN_QUARANTINE_HOLD.value
        triggered.append(
            TriggeredRule(
                rule_code=code,
                priority_rank=ranks.get(code, 50),
                blocking=True,
                detail=f"Origin region {sku.origin_region} is under quarantine hold",
            )
        )
    return triggered


def _eval_thermal_embargo_rule(
    sku: CoralSkuRecord,
    _permits: dict[str, CitesPermitRecord],
    matched_windows: list[WeatherCorridorWindow],
    _ship_epoch: float,
    config: EmbargoFilterConfig,
) -> list[TriggeredRule]:
    if not matched_windows:
        return []
    ranks = config.priority_ranks
    # Conservative envelope across matching windows when overlap occurs
    route_min = min(w.min_route_temp_c for w in matched_windows)
    route_max = max(w.max_route_temp_c for w in matched_windows)
    effective_cold_floor = max(config.cold_floor_c, sku.thermal_tolerance_min_c)
    effective_heat_ceil = min(config.heat_ceiling_c, sku.thermal_tolerance_max_c)

    triggered: list[TriggeredRule] = []
    if route_min < config.cold_floor_c or route_min < effective_cold_floor:
        code = ReasonCode.THERMAL_COLD_SNAP.value
        triggered.append(
            TriggeredRule(
                rule_code=code,
                priority_rank=ranks.get(code, 30),
                blocking=True,
                detail=f"Route min {route_min:.1f}C < cold floor {effective_cold_floor:.1f}C",
            )
        )
    if route_max > config.heat_ceiling_c or route_max > effective_heat_ceil:
        code = ReasonCode.THERMAL_HEAT_WAVE.value
        triggered.append(
            TriggeredRule(
                rule_code=code,
                priority_rank=ranks.get(code, 32),
                blocking=True,
                detail=f"Route max {route_max:.1f}C > heat ceiling {effective_heat_ceil:.1f}C",
            )
        )
    return triggered


DEFAULT_RULE_EVALUATORS: tuple[RuleEvaluator, ...] = (
    _eval_cites_permit_rule,
    _eval_quota_and_origin_rule,
    _eval_thermal_embargo_rule,
)


def arbitrate_triggered_rules(
    sku: CoralSkuRecord,
    rules: list[TriggeredRule],
    matched_windows: list[WeatherCorridorWindow],
    overlap_flags: tuple[str, ...],
    config: EmbargoFilterConfig,
) -> GateDecision:
    """Resolve multiple simultaneous rules by explicit numeric priority rank (order-invariant)."""
    sorted_rules = sorted(rules, key=lambda r: (r.priority_rank, r.rule_code, r.detail))
    blocking_rules = [r for r in sorted_rules if r.blocking]

    packing = ReasonCode.PASS_LIVE_SHIP.value
    if matched_windows:
        route_min = min(w.min_route_temp_c for w in matched_windows)
        route_max = max(w.max_route_temp_c for w in matched_windows)
        if route_min < config.require_insulated_pack_below_c:
            packing = ReasonCode.PASS_WITH_INSULATED_PACK.value
        elif route_max > config.require_cold_pack_above_c:
            packing = ReasonCode.PASS_WITH_COLD_PACK.value

    win_id = matched_windows[0].window_id if len(matched_windows) == 1 else (
        "+".join(sorted(w.window_id for w in matched_windows)) if matched_windows else None
    )

    if not blocking_rules:
        return GateDecision(
            sku_id=sku.sku_id,
            species_binomial=sku.species_binomial,
            allowed=True,
            primary_reason=packing,
            packing_advisory=packing,
            triggered_rules=tuple(sorted_rules),
            conflict_report=None,
            matched_window_id=win_id,
            overlap_flags=overlap_flags,
        )

    winner = blocking_rules[0]
    conflict: RuleConflictReport | None = None
    if len(blocking_rules) > 1:
        superseded = tuple(r.rule_code for r in blocking_rules[1:])
        conflict = RuleConflictReport(
            winning_rule=winner.rule_code,
            winning_priority=winner.priority_rank,
            superseded_rules=superseded,
            resolution_note=(
                f"{winner.rule_code}(P{winner.priority_rank}) supersedes "
                + ", ".join(f"{r.rule_code}(P{r.priority_rank})" for r in blocking_rules[1:])
            ),
        )

    return GateDecision(
        sku_id=sku.sku_id,
        species_binomial=sku.species_binomial,
        allowed=False,
        primary_reason=winner.rule_code,
        packing_advisory="DO_NOT_SHIP",
        triggered_rules=tuple(sorted_rules),
        conflict_report=conflict,
        matched_window_id=win_id,
        overlap_flags=overlap_flags,
    )


class PolicyScopedGateCache:
    """Decision cache keyed by (sku_id, corridor, ship_ts, policy_hash)."""

    def __init__(self) -> None:
        self._decisions: dict[tuple[str, str, str, str], GateDecision] = {}
        self.active_policy_hash: str = ""
        self.eviction_count: int = 0

    def get(self, sku_id: str, corridor: str, ship_ts: str, policy_hash: str) -> GateDecision | None:
        if self.active_policy_hash and self.active_policy_hash != policy_hash:
            self.invalidate_for_policy(policy_hash)
            return None
        return self._decisions.get((sku_id, corridor, ship_ts, policy_hash))

    def put(self, sku_id: str, corridor: str, ship_ts: str, policy_hash: str, decision: GateDecision) -> None:
        if self.active_policy_hash != policy_hash:
            self.invalidate_for_policy(policy_hash)
        self.active_policy_hash = policy_hash
        self._decisions[(sku_id, corridor, ship_ts, policy_hash)] = decision

    def invalidate_for_policy(self, new_policy_hash: str) -> int:
        removed = len(self._decisions)
        self._decisions.clear()
        self.active_policy_hash = new_policy_hash
        self.eviction_count += removed
        return removed

    def size(self) -> int:
        return len(self._decisions)
