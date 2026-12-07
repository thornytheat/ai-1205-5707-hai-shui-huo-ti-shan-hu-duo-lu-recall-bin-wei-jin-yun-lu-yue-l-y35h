"""Facade service for BM25+ coral species retrieval with policy-aware caching."""

from __future__ import annotations

from aquarium_coral_recall.reef_intent_parser.contracts import ReefQueryIntent
from aquarium_coral_recall.species_bm25_lane.contracts import (
    Bm25Config,
    Bm25LaneHit,
    Bm25LaneResult,
    CoralSkuRecord,
)
from aquarium_coral_recall.species_bm25_lane.coral_bm25 import (
    CoralBm25Index,
    PolicyScopedBm25Cache,
)


class SpeciesBm25LaneService:
    """BM25+ lexical retrieval service enforcing policy-hash cache invalidation."""

    def __init__(
        self,
        catalog: list[CoralSkuRecord],
        config: Bm25Config | None = None,
        policy_hash: str = "init",
    ) -> None:
        self._index = CoralBm25Index(catalog)
        self._config = config or Bm25Config()
        self._policy_hash = policy_hash
        self._cache = PolicyScopedBm25Cache()
        self._cache.active_policy_hash = policy_hash

    @property
    def policy_hash(self) -> str:
        return self._policy_hash

    @property
    def cache_size(self) -> int:
        return self._cache.size()

    def apply_policy_update(self, new_config: Bm25Config, new_policy_hash: str) -> int:
        """Update BM25 weights and invalidate stale cached query hits on policy hash change."""
        self._config = new_config
        if new_policy_hash != self._policy_hash:
            self._policy_hash = new_policy_hash
            return self._cache.invalidate_for_policy(new_policy_hash)
        return 0

    def retrieve(
        self,
        intent: ReefQueryIntent,
        top_k: int | None = None,
        policy_hash: str | None = None,
    ) -> Bm25LaneResult:
        """Retrieve top-k coral SKUs for parsed query intent."""
        effective_hash = policy_hash or self._policy_hash
        if effective_hash != self._policy_hash:
            self._policy_hash = effective_hash
            self._cache.invalidate_for_policy(effective_hash)

        limit = top_k if top_k is not None else self._config.top_k
        terms = intent.expanded_terms
        if not terms and intent.normalized_query:
            terms = (intent.normalized_query,)
        query_key = "|".join(terms) + "::" + "|".join(intent.genus_hints)

        cached = self._cache.get(query_key, limit, effective_hash, self._index.catalog_digest)
        if cached is not None:
            return Bm25LaneResult(
                hits=cached,
                policy_hash=effective_hash,
                cache_hit=True,
                cache_evictions=self._cache.eviction_count,
            )

        hits = self._index.score_terms(
            query_terms=terms,
            genus_hints=intent.genus_hints,
            config=self._config,
            top_k=limit,
        )
        self._cache.put(query_key, limit, effective_hash, self._index.catalog_digest, hits)
        return Bm25LaneResult(
            hits=tuple(hits),
            policy_hash=effective_hash,
            cache_hit=False,
            cache_evictions=self._cache.eviction_count,
        )

    def score_raw_terms(self, terms: tuple[str, ...], top_k: int = 8) -> list[Bm25LaneHit]:
        """Direct term-scoring entry point for standalone module evaluation."""
        return self._index.score_terms(
            query_terms=terms,
            genus_hints=(),
            config=self._config,
            top_k=top_k,
        )
