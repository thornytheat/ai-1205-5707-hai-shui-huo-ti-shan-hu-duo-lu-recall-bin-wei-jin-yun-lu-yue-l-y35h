"""Facade service for parsing aquarium hobbyist queries and tank telemetry."""

from __future__ import annotations

from aquarium_coral_recall.reef_intent_parser.contracts import ReefQueryIntent, TankTelemetry
from aquarium_coral_recall.reef_intent_parser.species_lexer import (
    evaluate_tank_viability,
    infer_genus_and_group,
    lex_coral_query,
    normalize_nfkc_lower,
)


class ReefIntentParserService:
    """Stateless parser turning bilingual coral queries and tank telemetry into ReefQueryIntent."""

    def parse(
        self,
        raw_query: str,
        tank: TankTelemetry | dict[str, float | str],
        route_corridor: str = "SZ-SH",
        ship_ts: str = "2026-12-05T12:00:00Z",
    ) -> ReefQueryIntent:
        """Parse raw query text and tank telemetry into structured retrieval intent."""
        if isinstance(tank, dict):
            tank_obj = TankTelemetry.from_dict(tank, route_corridor=route_corridor, ship_ts=ship_ts)
        else:
            tank_obj = tank

        normalized = normalize_nfkc_lower(raw_query)
        tokens = lex_coral_query(raw_query)
        genus_hints, group_hint, expanded_terms = infer_genus_and_group(tokens, raw_query)
        is_viable, flags = evaluate_tank_viability(tank_obj)

        return ReefQueryIntent(
            raw_query=raw_query,
            normalized_query=normalized,
            tokens=tuple(tokens),
            expanded_terms=expanded_terms,
            genus_hints=genus_hints,
            coral_group_hint=group_hint,
            tank=tank_obj,
            is_marine_viable=is_viable,
            diagnostic_flags=flags,
        )
