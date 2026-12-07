"""Half-open interval overlap validation, deep policy merge, and WAL version commits."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from typing import Any

from aquarium_coral_recall.core.reef_sqlite import (
    InvalidCoralInputError,
    PolicyWindowOverlapError,
    parse_utc_epoch,
)


def now_utc_iso() -> str:
    """Return current UTC ISO-8601 timestamp string."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def validate_half_open_windows(
    records: list[dict[str, Any]],
    group_key: str,
    start_field: str,
    end_field: str,
    id_field: str,
) -> None:
    """Validate start < end and detect overlapping half-open intervals [s, e) per group key."""
    grouped: dict[str, list[tuple[float, float, str]]] = {}
    for rec in records:
        key_val = str(rec.get(group_key, ""))
        rec_id = str(rec.get(id_field, "unknown"))
        start_ep = parse_utc_epoch(str(rec[start_field]))
        end_ep = parse_utc_epoch(str(rec[end_field]))
        if end_ep <= start_ep:
            raise InvalidCoralInputError(
                f"Invalid half-open interval for {rec_id}: {start_field} >= {end_field}"
            )
        grouped.setdefault(key_val, []).append((start_ep, end_ep, rec_id))

    for key_val, intervals in grouped.items():
        ordered = sorted(intervals, key=lambda item: (item[0], item[1], item[2]))
        for idx in range(len(ordered) - 1):
            s1, e1, id1 = ordered[idx]
            s2, e2, id2 = ordered[idx + 1]
            # Half-open [s1, e1) and [s2, e2) overlap iff max(s1, s2) < min(e1, e2).
            # Touching boundaries (e1 == s2) do NOT overlap.
            if max(s1, s2) < min(e1, e2):
                raise PolicyWindowOverlapError(key=key_val, existing_id=id1, incoming_id=id2)


def merge_policy_payload(
    base_payload: dict[str, Any],
    thermal_patch: dict[str, Any],
    cites_patch: dict[str, Any],
    bm25_patch: dict[str, Any],
    rrf_patch: dict[str, Any],
    weather_corridors: list[dict[str, Any]] | None = None,
    cites_permits: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Produce a validated deep-merged policy dictionary ready for hashing and WAL commit."""
    merged = deepcopy(base_payload)
    for section_name, patch in (
        ("thermal_embargo", thermal_patch),
        ("cites_gate", cites_patch),
        ("bm25", bm25_patch),
        ("rrf_calibrator", rrf_patch),
    ):
        if patch:
            section = dict(merged.get(section_name, {}))
            section.update(patch)
            merged[section_name] = section

    thermal = merged.get("thermal_embargo", {})
    cold_c = float(thermal.get("cold_floor_c", 2.0))
    heat_c = float(thermal.get("heat_ceiling_c", 36.0))
    if cold_c >= heat_c:
        raise InvalidCoralInputError(
            f"thermal_embargo cold_floor_c ({cold_c}) must be < heat_ceiling_c ({heat_c})"
        )

    if weather_corridors is not None:
        validate_half_open_windows(
            weather_corridors,
            group_key="corridor",
            start_field="start_ts",
            end_field="end_ts",
            id_field="window_id",
        )
        merged["weather_corridors"] = deepcopy(weather_corridors)

    if cites_permits is not None:
        validate_half_open_windows(
            cites_permits,
            group_key="permit_id",
            start_field="valid_from",
            end_field="valid_until",
            id_field="permit_id",
        )
        merged["cites_permits"] = deepcopy(cites_permits)

    return merged
