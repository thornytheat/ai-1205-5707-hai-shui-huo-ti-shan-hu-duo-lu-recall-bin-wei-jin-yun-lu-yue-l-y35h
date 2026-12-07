"""Facade service for CITES Appendix II permit validation and thermal embargo checks."""

from __future__ import annotations

from typing import Sequence

from aquarium_coral_recall.cites_embargo_gate.contracts import (
    CitesPermitRecord,
    EmbargoFilterConfig,
    GateBatchReport,
    GateDecision,
    WeatherCorridorWindow,
)
from aquarium_coral_recall.cites_embargo_gate.embargo_filter import (
    DEFAULT_RULE_EVALUATORS,
    PolicyScopedGateCache,
    RuleEvaluator,
    arbitrate_triggered_rules,
    find_corridor_windows,
)
from aquarium_coral_recall.core.reef_sqlite import parse_utc_epoch
from aquarium_coral_recall.species_bm25_lane.contracts import CoralSkuRecord


class CitesEmbargoGateService:
    """Evaluates CITES permits, harvest quotas, and route thermal windows with priority arbitration."""

    def __init__(
        self,
        permits: list[CitesPermitRecord],
        weather_windows: list[WeatherCorridorWindow],
        config: EmbargoFilterConfig | None = None,
        policy_hash: str = "init",
        evaluators: Sequence[RuleEvaluator] = DEFAULT_RULE_EVALUATORS,
    ) -> None:
        self._permits = {p.permit_id: p for p in permits}
        self._windows = list(weather_windows)
        self._config = config or EmbargoFilterConfig()
        self._policy_hash = policy_hash
        self._evaluators = tuple(evaluators)
        self._cache = PolicyScopedGateCache()
        self._cache.active_policy_hash = policy_hash

    @property
    def policy_hash(self) -> str:
        return self._policy_hash

    @property
    def cache_size(self) -> int:
        return self._cache.size()

    def apply_policy_update(
        self,
        new_config: EmbargoFilterConfig,
        new_policy_hash: str,
        permits: list[CitesPermitRecord] | None = None,
        weather_windows: list[WeatherCorridorWindow] | None = None,
    ) -> int:
        """Apply updated compliance thresholds/windows and invalidate cached gate decisions."""
        self._config = new_config
        if permits is not None:
            self._permits = {p.permit_id: p for p in permits}
        if weather_windows is not None:
            self._windows = list(weather_windows)
        if new_policy_hash != self._policy_hash:
            self._policy_hash = new_policy_hash
            return self._cache.invalidate_for_policy(new_policy_hash)
        return 0

    def evaluate_sku(
        self,
        sku: CoralSkuRecord,
        corridor: str,
        ship_ts: str,
        policy_hash: str | None = None,
        evaluators_override: Sequence[RuleEvaluator] | None = None,
    ) -> tuple[GateDecision, bool]:
        """Evaluate a single coral SKU under current compliance rules and route forecast."""
        effective_hash = policy_hash or self._policy_hash
        if effective_hash != self._policy_hash:
            self._policy_hash = effective_hash
            self._cache.invalidate_for_policy(effective_hash)

        if evaluators_override is None:
            cached = self._cache.get(sku.sku_id, corridor, ship_ts, effective_hash)
            if cached is not None:
                return cached, True

        ship_epoch = parse_utc_epoch(ship_ts)
        matched_windows, overlap_flags = find_corridor_windows(self._windows, corridor, ship_epoch)
        rules_pool = []
        active_evals = evaluators_override if evaluators_override is not None else self._evaluators
        for fn in active_evals:
            rules_pool.extend(fn(sku, self._permits, matched_windows, ship_epoch, self._config))

        decision = arbitrate_triggered_rules(
            sku=sku,
            rules=rules_pool,
            matched_windows=matched_windows,
            overlap_flags=overlap_flags,
            config=self._config,
        )
        if evaluators_override is None:
            self._cache.put(sku.sku_id, corridor, ship_ts, effective_hash, decision)
        return decision, False

    def evaluate_batch(
        self,
        skus: list[CoralSkuRecord],
        corridor: str,
        ship_ts: str,
        policy_hash: str | None = None,
    ) -> GateBatchReport:
        """Evaluate a candidate coral list and split passable pool vs embargo docket."""
        effective_hash = policy_hash or self._policy_hash
        decisions: list[GateDecision] = []
        passable: list[str] = []
        embargoed: list[str] = []
        overlap_warnings: list[str] = []
        hits = 0
        misses = 0

        for sku in skus:
            decision, is_hit = self.evaluate_sku(sku, corridor, ship_ts, policy_hash=effective_hash)
            decisions.append(decision)
            if is_hit:
                hits += 1
            else:
                misses += 1
            if decision.allowed:
                passable.append(sku.sku_id)
            else:
                embargoed.append(sku.sku_id)
            for flag in decision.overlap_flags:
                if flag not in overlap_warnings:
                    overlap_warnings.append(flag)

        return GateBatchReport(
            decisions=tuple(decisions),
            passable_sku_ids=tuple(passable),
            embargoed_sku_ids=tuple(embargoed),
            policy_hash=effective_hash,
            cache_hits=hits,
            cache_misses=misses,
            overlap_warnings=tuple(overlap_warnings),
        )
