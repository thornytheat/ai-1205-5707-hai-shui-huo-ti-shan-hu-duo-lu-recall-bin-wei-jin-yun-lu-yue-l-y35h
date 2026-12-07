"""BM25+ inverted index and policy-hash invalidated cache for coral species retrieval."""

from __future__ import annotations

from collections import Counter
import hashlib
import math
import re
import unicodedata

from aquarium_coral_recall.species_bm25_lane.contracts import (
    Bm25Config,
    Bm25LaneHit,
    CoralSkuRecord,
)

TOKEN_RE = re.compile(r"[a-z0-9\-_.]+|[\u4e00-\u9fff]{2,}")


def tokenize_coral_text(text: str) -> list[str]:
    """Tokenize bilingual coral names into lowercase Latin tokens and CJK terms/bigrams."""
    norm = unicodedata.normalize("NFKC", text).lower()
    tokens: list[str] = []
    for match in TOKEN_RE.finditer(norm):
        chunk = match.group(0)
        if chunk.isascii():
            tokens.append(chunk)
            if "-" in chunk:
                tokens.extend(part for part in chunk.split("-") if part)
        else:
            tokens.append(chunk)
            if len(chunk) > 2:
                for i in range(len(chunk) - 1):
                    tokens.append(chunk[i : i + 2])
    return tokens


class CoralBm25Index:
    """BM25+ inverted index over coral taxonomy, Chinese aliases, and morph tags."""

    def __init__(self, catalog: list[CoralSkuRecord]) -> None:
        self._catalog: list[CoralSkuRecord] = list(catalog)
        self._doc_term_weights: dict[str, dict[str, float]] = {}
        self._doc_lengths: dict[str, float] = {}
        self._binomial_tokens: dict[str, set[str]] = {}
        self._alias_tokens: dict[str, set[str]] = {}
        self._df: Counter[str] = Counter()
        self._avgdl: float = 1.0
        self.catalog_digest: str = self._build_index()

    def _build_index(self) -> str:
        total_len = 0.0
        sku_sigs: list[str] = []
        for sku in self._catalog:
            sku_sigs.append(f"{sku.sku_id}:{sku.species_binomial}:{','.join(sku.aliases)}")
            weighted_tf: Counter[str] = Counter()

            binomial_toks = tokenize_coral_text(f"{sku.species_binomial} {sku.genus} {sku.coral_group}")
            self._binomial_tokens[sku.sku_id] = set(binomial_toks)
            for tok in binomial_toks:
                weighted_tf[tok] += 2.0

            alias_text = " ".join((*sku.common_names_zh, *sku.common_names_en, *sku.aliases))
            alias_toks = tokenize_coral_text(alias_text)
            self._alias_tokens[sku.sku_id] = set(alias_toks)
            for tok in alias_toks:
                weighted_tf[tok] += 1.5

            for tok in tokenize_coral_text(" ".join(sku.morph_tags)):
                weighted_tf[tok] += 1.0

            doc_len = sum(weighted_tf.values())
            self._doc_term_weights[sku.sku_id] = dict(weighted_tf)
            self._doc_lengths[sku.sku_id] = max(1.0, doc_len)
            total_len += self._doc_lengths[sku.sku_id]

            for term in weighted_tf.keys():
                self._df[term] += 1

        if self._catalog:
            self._avgdl = max(1.0, total_len / len(self._catalog))
        digest_src = "|".join(sorted(sku_sigs))
        return hashlib.sha256(digest_src.encode("utf-8")).hexdigest()[:12]

    def score_terms(
        self,
        query_terms: tuple[str, ...],
        genus_hints: tuple[str, ...],
        config: Bm25Config,
        top_k: int | None = None,
    ) -> list[Bm25LaneHit]:
        """Compute BM25+ relevance scores for query terms with field-level boosts."""
        if not self._catalog or not query_terms:
            return []

        n_docs = len(self._catalog)
        normalized_query: list[str] = []
        seen_q: set[str] = set()
        for raw in query_terms:
            for tok in tokenize_coral_text(raw):
                if tok not in seen_q:
                    seen_q.add(tok)
                    normalized_query.append(tok)

        if not normalized_query:
            return []

        hint_set = {g.lower() for g in genus_hints}
        scored: list[tuple[float, str, tuple[str, ...], CoralSkuRecord]] = []

        for sku in self._catalog:
            tf_map = self._doc_term_weights[sku.sku_id]
            doc_len = self._doc_lengths[sku.sku_id]
            norm_len = 1.0 - config.b + config.b * (doc_len / self._avgdl)
            binomial_set = self._binomial_tokens[sku.sku_id]
            alias_set = self._alias_tokens[sku.sku_id]

            total_score = 0.0
            matched: list[str] = []
            for term in normalized_query:
                tf = tf_map.get(term, 0.0)
                if tf <= 0.0:
                    continue
                df = self._df.get(term, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                tf_part = ((tf * (config.k1 + 1.0)) / (tf + config.k1 * norm_len)) + config.delta
                boost = 1.0
                if term in binomial_set:
                    boost = max(boost, config.binomial_boost)
                elif term in alias_set:
                    boost = max(boost, config.alias_boost)
                total_score += idf * tf_part * boost
                matched.append(term)

            if sku.genus.lower() in hint_set and total_score > 0.0:
                total_score *= 1.15

            if total_score > 0.0:
                scored.append((total_score, sku.sku_id, tuple(matched), sku))

        scored.sort(key=lambda item: (-item[0], item[1]))
        limit = top_k if top_k is not None else config.top_k
        hits: list[Bm25LaneHit] = []
        for idx, (val, sku_id, matched_terms, sku) in enumerate(scored[: max(0, limit)], start=1):
            hits.append(
                Bm25LaneHit(
                    sku_id=sku_id,
                    species_binomial=sku.species_binomial,
                    coral_group=sku.coral_group,
                    raw_bm25=val,
                    rank=idx,
                    matched_terms=matched_terms,
                )
            )
        return hits


class PolicyScopedBm25Cache:
    """In-memory query cache keyed by (terms, top_k, policy_hash, catalog_digest)."""

    def __init__(self) -> None:
        self._entries: dict[tuple[str, int, str, str], tuple[Bm25LaneHit, ...]] = {}
        self.active_policy_hash: str = ""
        self.eviction_count: int = 0

    def get(
        self,
        query_key: str,
        top_k: int,
        policy_hash: str,
        catalog_digest: str,
    ) -> tuple[Bm25LaneHit, ...] | None:
        if self.active_policy_hash and self.active_policy_hash != policy_hash:
            self.invalidate_for_policy(policy_hash)
            return None
        return self._entries.get((query_key, top_k, policy_hash, catalog_digest))

    def put(
        self,
        query_key: str,
        top_k: int,
        policy_hash: str,
        catalog_digest: str,
        hits: list[Bm25LaneHit],
    ) -> None:
        if self.active_policy_hash != policy_hash:
            self.invalidate_for_policy(policy_hash)
        self.active_policy_hash = policy_hash
        self._entries[(query_key, top_k, policy_hash, catalog_digest)] = tuple(hits)

    def invalidate_for_policy(self, new_policy_hash: str) -> int:
        """Evict all cached entries when upstream policy hash changes."""
        removed = len(self._entries)
        self._entries.clear()
        self.active_policy_hash = new_policy_hash
        self.eviction_count += removed
        return removed

    def size(self) -> int:
        return len(self._entries)
