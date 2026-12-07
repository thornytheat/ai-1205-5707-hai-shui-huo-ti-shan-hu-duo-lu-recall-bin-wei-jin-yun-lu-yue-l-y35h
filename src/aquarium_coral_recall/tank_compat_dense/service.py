"""Facade service for dense reef tank parameter compatibility ANN retrieval."""

from __future__ import annotations

from typing import Any

from aquarium_coral_recall.reef_intent_parser.contracts import CoralGroupHint, ReefQueryIntent, TankTelemetry
from aquarium_coral_recall.tank_compat_dense.contracts import (
    CoralHabitatProfile,
    DenseAnnConfig,
    DenseCompatResult,
)
from aquarium_coral_recall.tank_compat_dense.parameter_ann import BucketedTankAnnIndex


class TankCompatDenseService:
    """Dense vector ANN service matching coral species habitat profiles to tank telemetry."""

    def __init__(
        self,
        profiles: list[CoralHabitatProfile],
        config: DenseAnnConfig | None = None,
    ) -> None:
        self._config = config or DenseAnnConfig()
        self._index = BucketedTankAnnIndex(profiles, num_buckets=self._config.num_buckets)

    @classmethod
    def from_catalog_dicts(
        cls,
        raw_corals: list[dict[str, Any]],
        config: DenseAnnConfig | None = None,
    ) -> "TankCompatDenseService":
        profiles = [CoralHabitatProfile.from_dict(item) for item in raw_corals]
        return cls(profiles=profiles, config=config)

    def retrieve_for_intent(self, intent: ReefQueryIntent, top_k: int | None = None) -> DenseCompatResult:
        """Retrieve dense habitat compatibility hits for a parsed ReefQueryIntent."""
        effective_cfg = (
            DenseAnnConfig(
                num_buckets=self._config.num_buckets,
                probe_buckets=self._config.probe_buckets,
                softmax_temperature=self._config.softmax_temperature,
                top_k=top_k,
            )
            if top_k is not None
            else self._config
        )
        hits, probed, pool_size = self._index.query(
            tank=intent.tank,
            group_hint=intent.coral_group_hint,
            config=effective_cfg,
            is_marine_viable=intent.is_marine_viable,
        )
        return DenseCompatResult(
            hits=tuple(hits),
            probed_buckets=probed,
            candidate_pool_size=pool_size,
            is_marine_viable=intent.is_marine_viable,
        )

    def retrieve_for_tank(
        self,
        tank: TankTelemetry,
        group_hint: CoralGroupHint = CoralGroupHint.ANY,
        is_marine_viable: bool = True,
    ) -> DenseCompatResult:
        """Direct tank-only compatibility retrieval without lexical intent."""
        hits, probed, pool_size = self._index.query(
            tank=tank,
            group_hint=group_hint,
            config=self._config,
            is_marine_viable=is_marine_viable,
        )
        return DenseCompatResult(
            hits=tuple(hits),
            probed_buckets=probed,
            candidate_pool_size=pool_size,
            is_marine_viable=is_marine_viable,
        )
