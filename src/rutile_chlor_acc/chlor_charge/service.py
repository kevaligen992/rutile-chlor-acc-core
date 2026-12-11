"""Service routines for charge canonicalization, window clipping, masking, and slicing."""

from __future__ import annotations

import hashlib
import math
from typing import Any, Iterable, Optional, Sequence

from .contracts import ChargeSlice, ChlorinatorCharge, FeedSlot, WindowClipSummary, WindowPolicy


def _is_finite_positive(value: Optional[float], threshold: float) -> bool:
    return value is not None and math.isfinite(value) and value >= threshold


def _is_valid_target(value: Optional[float]) -> bool:
    return value is not None and math.isfinite(value) and (-0.5 <= value <= 1.5)


def build_canonical_key(charge: ChlorinatorCharge) -> tuple[str, tuple[str, str, int, int]]:
    """Build a deterministic canonical key and sort tuple for a reactor charge."""
    furnace = charge.furnace_id.strip().upper()
    campaign = charge.campaign_id.strip()
    ts_ms, seq = int(charge.cycle_ts_ms), int(charge.charge_seq)
    return f"{furnace}|{campaign}|{ts_ms:015d}|{seq:08d}", (furnace, campaign, ts_ms, seq)


def classify_slot(charge: ChlorinatorCharge, policy: WindowPolicy) -> FeedSlot:
    """Evaluate reaction window membership and empty-hopper / padded-slot masking."""
    key, sort_tuple = build_canonical_key(charge)
    ts_ms = charge.cycle_ts_ms
    if policy.window_start_ms <= ts_ms < policy.window_end_ms:
        window_status = "in_window"
    elif (policy.window_start_ms - policy.late_grace_ms) <= ts_ms < policy.window_start_ms:
        window_status = "late_grace"
    elif ts_ms < policy.window_start_ms:
        window_status = "expired_early"
    else:
        window_status = "future_outside"

    if charge.is_padded:
        return FeedSlot(key, sort_tuple, charge, False, "padded_slot", window_status)
    if not _is_finite_positive(charge.ore_kg, policy.min_ore_kg):
        return FeedSlot(key, sort_tuple, charge, False, "empty_ore_hopper", window_status)
    if not _is_finite_positive(charge.coke_kg, policy.min_coke_kg):
        return FeedSlot(key, sort_tuple, charge, False, "empty_coke_hopper", window_status)
    if not _is_valid_target(charge.ticl4_conversion):
        return FeedSlot(key, sort_tuple, charge, False, "missing_conversion_target", window_status)

    in_scope = window_status == "in_window" or (
        window_status == "late_grace" and policy.allow_late_in_window
    )
    reason = "active" if in_scope else f"window_{window_status}"
    return FeedSlot(key, sort_tuple, charge, in_scope, reason, window_status)


def ingest_charge_batch(
    charges: Iterable[ChlorinatorCharge],
    policy: WindowPolicy,
) -> tuple[list[FeedSlot], WindowClipSummary]:
    """Clip charges to the reaction window, mask empty/padded slots, and sort canonically."""
    policy.validate()
    raw_list = list(charges)
    dedup_map: dict[str, FeedSlot] = {}
    duplicates_dropped = outside_dropped = late_flagged = 0

    for charge in raw_list:
        slot = classify_slot(charge, policy)
        if slot.canonical_key in dedup_map:
            duplicates_dropped += 1
            continue
        if slot.window_status == "late_grace":
            late_flagged += 1
            if not policy.allow_late_in_window:
                outside_dropped += 1
                continue
        elif slot.window_status in {"expired_early", "future_outside"} and not charge.is_padded:
            outside_dropped += 1
            continue
        dedup_map[slot.canonical_key] = slot

    ordered = sorted(dedup_map.values(), key=lambda item: item.sort_tuple)
    active_kept = sum(1 for slot in ordered if slot.active_mask)
    padded_masked = len(ordered) - active_kept
    summary = WindowClipSummary(
        total_received=len(raw_list),
        active_kept=active_kept,
        padded_masked=padded_masked,
        outside_window_dropped=outside_dropped,
        late_arrivals_flagged=late_flagged,
        duplicates_dropped=duplicates_dropped,
        kept_keys=tuple(slot.canonical_key for slot in ordered if slot.active_mask),
    )
    return ordered, summary


def slice_canonical_microbatches(
    slots: Sequence[FeedSlot],
    slice_size: int,
    shard_id: str = "furnace-all",
) -> list[ChargeSlice]:
    """Partition slots into canonical micro-batches while preserving masked slot accounting."""
    if slice_size <= 0:
        raise ValueError("slice_size must be positive")
    ordered = sorted(slots, key=lambda item: item.sort_tuple)
    slices: list[ChargeSlice] = []
    for idx in range(0, len(ordered), slice_size):
        chunk = tuple(ordered[idx : idx + slice_size])
        active_cnt = sum(1 for slot in chunk if slot.active_mask)
        slices.append(
            ChargeSlice(f"{shard_id}:s{idx // slice_size:04d}", shard_id, chunk, active_cnt, len(chunk) - active_cnt)
        )
    return slices


def partition_furnace_shards(
    slots: Sequence[FeedSlot],
    shard_count: int = 3,
) -> dict[str, list[FeedSlot]]:
    """Deterministically assign slots to furnace shards using shard hint or canonical key digest."""
    if shard_count <= 0:
        raise ValueError("shard_count must be positive")
    buckets: dict[str, list[FeedSlot]] = {}
    for slot in sorted(slots, key=lambda item: item.sort_tuple):
        if slot.charge.shard_hint:
            shard_id = slot.charge.shard_hint.strip()
        else:
            digest = hashlib.sha256(slot.canonical_key.encode("utf-8")).digest()
            shard_id = f"shard-{int.from_bytes(digest[:4], 'big') % shard_count:02d}"
        buckets.setdefault(shard_id, []).append(slot)
    return {k: buckets[k] for k in sorted(buckets)}


def _opt_float(raw: Any) -> Optional[float]:
    if raw is None or raw == "":
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def parse_charge_dict(
    payload: dict[str, Any],
    default_version: str = "rcp-2026.04-v1",
) -> ChlorinatorCharge:
    """Convert an untrusted JSON payload into a typed ChlorinatorCharge."""
    hint = payload.get("shard_hint")
    return ChlorinatorCharge(
        furnace_id=str(payload.get("furnace_id", "CLF-01")),
        campaign_id=str(payload.get("campaign_id", "CMP-DEFAULT")),
        cycle_ts_ms=int(payload.get("cycle_ts_ms", 0)),
        charge_seq=int(payload.get("charge_seq", 0)),
        ore_kg=_opt_float(payload.get("ore_kg")),
        coke_kg=_opt_float(payload.get("coke_kg")),
        cl2_gauge_kpa=_opt_float(payload.get("cl2_gauge_kpa")),
        bed_temp_c=_opt_float(payload.get("bed_temp_c")),
        o2_cl2_ratio=_opt_float(payload.get("o2_cl2_ratio")),
        tio2_grade_pct=_opt_float(payload.get("tio2_grade_pct")),
        chlorine_vel_mps=_opt_float(payload.get("chlorine_vel_mps")),
        sparger_dp_kpa=_opt_float(payload.get("sparger_dp_kpa")),
        ticl4_conversion=_opt_float(payload.get("ticl4_conversion")),
        recipe_version=str(payload.get("recipe_version", default_version)),
        is_padded=bool(payload.get("is_padded", False)),
        shard_hint=str(hint) if hint is not None else None,
        prev_bed_temp_c=_opt_float(payload.get("prev_bed_temp_c")),
    )
