"""Deterministic 11-D reef habitat encoder, multi-probe bucket ANN, and stabilized affinity."""

from __future__ import annotations

import math

from aquarium_coral_recall.reef_intent_parser.contracts import CoralGroupHint, TankTelemetry
from aquarium_coral_recall.tank_compat_dense.contracts import (
    CoralHabitatProfile,
    DenseAnnConfig,
    DenseCompatHit,
)

# Deterministic projection hyperplanes (3 orthogonal-ish axes over 11D habitat space)
PROJECTION_PLANES: tuple[tuple[float, ...], ...] = (
    (1.0, 0.9, -0.4, 0.2, 0.3, 0.2, -0.8, 0.1, 0.7, 0.6, -0.5),
    (0.4, -0.5, 0.9, 0.5, 0.6, 0.4, 0.3, -0.2, -0.6, 0.8, 0.2),
    (-0.7, 0.6, 0.2, 0.8, -0.3, 0.5, 0.6, 0.4, 0.3, -0.4, 0.7),
)


def _l2_normalize(vec: list[float]) -> tuple[float, ...]:
    norm_sq = sum(x * x for x in vec)
    if norm_sq <= 1e-12:
        return tuple(0.0 for _ in vec)
    inv = 1.0 / math.sqrt(norm_sq)
    return tuple(x * inv for x in vec)


def encode_coral_habitat(profile: CoralHabitatProfile) -> tuple[float, ...]:
    """Encode coral physiological parameters into an L2-normalized 11-D vector."""
    sps_flag = 1.0 if profile.coral_group == "SPS" else 0.0
    lps_flag = 1.0 if profile.coral_group == "LPS" else 0.0
    raw = [
        (profile.par_ideal - 200.0) / 140.0,
        (profile.flow_ideal - 0.5) / 0.35,
        (profile.alk_ideal_dkh - 8.2) / 1.2,
        (profile.salinity_ideal_ppt - 34.8) / 1.0,
        (profile.calcium_ideal_ppm - 420.0) / 30.0,
        (profile.magnesium_ideal_ppm - 1320.0) / 50.0,
        (profile.nitrate_ideal_ppm - 8.0) / 8.0,
        (profile.temp_ideal_c - 25.3) / 1.5,
        (profile.care_difficulty - 3.0) / 1.5,
        sps_flag - 0.5 * lps_flag,
        1.0 if profile.coral_group == "SOFT" else -0.3,
    ]
    return _l2_normalize(raw)


def encode_tank_vector(tank: TankTelemetry, group_hint: CoralGroupHint) -> tuple[float, ...]:
    """Encode aquarium telemetry and group preference into aligned 11-D unit vector."""
    sps_pref = 1.0 if group_hint == CoralGroupHint.SPS else (0.2 if group_hint == CoralGroupHint.ANY else -0.4)
    soft_pref = 1.0 if group_hint == CoralGroupHint.SOFT else (-0.3 if group_hint == CoralGroupHint.SPS else 0.1)
    raw = [
        (tank.par_umol - 200.0) / 140.0,
        (tank.flow_index - 0.5) / 0.35,
        (tank.alk_dkh - 8.2) / 1.2,
        (tank.salinity_ppt - 34.8) / 1.0,
        (tank.calcium_ppm - 420.0) / 30.0,
        (tank.magnesium_ppm - 1320.0) / 50.0,
        (tank.nitrate_ppm - 8.0) / 8.0,
        (tank.temp_c - 25.3) / 1.5,
        (tank.experience_tier - 3.0) / 1.5,
        sps_pref,
        soft_pref,
    ]
    return _l2_normalize(raw)


def dot_product(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    """Compute dot product of two equal-length vectors."""
    return sum(x * y for x, y in zip(a, b))


def stabilized_softmax_weights(logits: list[float], temperature: float) -> list[float]:
    """Compute numerically stable softmax over scaled logits without overflow/NaN."""
    if not logits:
        return []
    inv_t = 1.0 / max(1e-6, temperature)
    scaled = [x * inv_t for x in logits]
    finite_vals = [v for v in scaled if math.isfinite(v)]
    if not finite_vals:
        return [0.0 for _ in logits]
    max_val = max(finite_vals)
    exps = [math.exp(v - max_val) if math.isfinite(v) else 0.0 for v in scaled]
    denom = sum(exps)
    if denom <= 0.0 or not math.isfinite(denom):
        return [0.0 for _ in logits]
    return [e / denom for e in exps]


def compute_habitat_mismatch_penalty(
    profile: CoralHabitatProfile,
    tank: TankTelemetry,
) -> tuple[float, tuple[str, ...]]:
    """Compute physiological mismatch penalty and diagnostic notes."""
    penalty = 0.0
    notes: list[str] = []
    if tank.par_umol < profile.par_min:
        gap = (profile.par_min - tank.par_umol) / max(50.0, profile.par_min)
        penalty += min(1.5, 0.8 * gap)
        notes.append(f"PAR_LOW({tank.par_umol:.0f}<{profile.par_min:.0f})")
    elif tank.par_umol > profile.par_max:
        gap = (tank.par_umol - profile.par_max) / max(50.0, profile.par_max)
        penalty += min(1.5, 0.8 * gap)
        notes.append(f"PAR_HIGH({tank.par_umol:.0f}>{profile.par_max:.0f})")

    if abs(tank.salinity_ppt - profile.salinity_ideal_ppt) > 3.0:
        penalty += 2.5
        notes.append(f"SALINITY_CRITICAL({tank.salinity_ppt:.1f}ppt)")
    elif abs(tank.salinity_ppt - profile.salinity_ideal_ppt) > 1.2:
        penalty += 0.45
        notes.append(f"SALINITY_DRIFT({tank.salinity_ppt:.1f}ppt)")

    if abs(tank.alk_dkh - profile.alk_ideal_dkh) > 1.8:
        penalty += 0.55
        notes.append(f"ALK_DRIFT({tank.alk_dkh:.1f}dKH)")

    if profile.care_difficulty - tank.experience_tier > 1.5:
        penalty += 0.4
        notes.append("DIFFICULTY_EXCEEDS_TIER")

    return penalty, tuple(notes)


class BucketedTankAnnIndex:
    """Multi-probe LSH bucketed cosine ANN index over coral habitat vectors."""

    def __init__(self, profiles: list[CoralHabitatProfile], num_buckets: int = 8) -> None:
        self._profiles = {p.sku_id: p for p in profiles}
        self._vectors: dict[str, tuple[float, ...]] = {p.sku_id: encode_coral_habitat(p) for p in profiles}
        self._num_buckets = max(1, num_buckets)
        self._buckets: dict[int, list[str]] = {idx: [] for idx in range(self._num_buckets)}
        for sku_id, vec in self._vectors.items():
            bucket_id = self._hash_bucket(vec)
            self._buckets[bucket_id].append(sku_id)

    def _hash_bucket(self, vec: tuple[float, ...]) -> int:
        bits = 0
        for idx, plane in enumerate(PROJECTION_PLANES):
            if dot_product(vec, plane) >= 0.0:
                bits |= 1 << idx
        return bits % self._num_buckets

    def _select_probe_buckets(self, query_vec: tuple[float, ...], probe_count: int) -> tuple[int, ...]:
        primary = self._hash_bucket(query_vec)
        margins = [
            (abs(dot_product(query_vec, plane)), idx)
            for idx, plane in enumerate(PROJECTION_PLANES)
        ]
        margins.sort(key=lambda item: item[0])
        ordered: list[int] = [primary]
        for _, bit_idx in margins:
            flipped = (primary ^ (1 << bit_idx)) % self._num_buckets
            if flipped not in ordered:
                ordered.append(flipped)
        for bucket_id in range(self._num_buckets):
            if len(ordered) >= probe_count:
                break
            if bucket_id not in ordered:
                ordered.append(bucket_id)
        return tuple(ordered[:probe_count])

    def query(
        self,
        tank: TankTelemetry,
        group_hint: CoralGroupHint,
        config: DenseAnnConfig,
        is_marine_viable: bool,
    ) -> tuple[list[DenseCompatHit], tuple[int, ...], int]:
        """Probe nearest buckets and rank coral habitats with stabilized softmax affinities."""
        if not self._profiles:
            return [], (), 0

        q_vec = encode_tank_vector(tank, group_hint)
        probed = self._select_probe_buckets(q_vec, min(config.probe_buckets, self._num_buckets))
        candidate_ids: list[str] = []
        seen: set[str] = set()
        for b_id in probed:
            for sku_id in self._buckets.get(b_id, ()):
                if sku_id not in seen:
                    seen.add(sku_id)
                    candidate_ids.append(sku_id)

        # Fallback to full scan if bucket probing yields fewer than 4 candidates
        if len(candidate_ids) < min(4, len(self._profiles)):
            for sku_id in sorted(self._profiles.keys()):
                if sku_id not in seen:
                    seen.add(sku_id)
                    candidate_ids.append(sku_id)

        scored_raw: list[tuple[float, float, str, tuple[str, ...], CoralHabitatProfile]] = []
        for sku_id in candidate_ids:
            profile = self._profiles[sku_id]
            cos_sim = dot_product(q_vec, self._vectors[sku_id])
            penalty, notes = compute_habitat_mismatch_penalty(profile, tank)
            if not is_marine_viable:
                penalty += 2.0
                notes = (*notes, "NON_MARINE_TANK")
            logit = 3.0 * cos_sim - penalty
            scored_raw.append((logit, cos_sim, sku_id, notes, profile))

        scored_raw.sort(key=lambda item: (-item[0], item[2]))
        top_slice = scored_raw[: config.top_k]
        affinities = stabilized_softmax_weights(
            [item[0] for item in top_slice],
            temperature=config.softmax_temperature,
        )

        hits: list[DenseCompatHit] = []
        for rank_idx, ((logit, cos_sim, sku_id, notes, profile), aff) in enumerate(
            zip(top_slice, affinities), start=1
        ):
            hits.append(
                DenseCompatHit(
                    sku_id=sku_id,
                    species_binomial=profile.species_binomial,
                    coral_group=profile.coral_group,
                    cosine_sim=cos_sim,
                    habitat_logit=logit,
                    calibrated_affinity=aff,
                    rank=rank_idx,
                    mismatch_notes=notes,
                )
            )
        return hits, probed, len(candidate_ids)
