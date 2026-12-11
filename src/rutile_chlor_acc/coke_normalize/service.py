"""Service logic for versioned feature normalization, sentinel isolation, and scale safety."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional, Sequence

from rutile_chlor_acc.chlor_charge.contracts import FeedSlot

from .contracts import FEATURE_ORDER, FeatureAxisProfile, NormalizationSchema, NormalizedCharge, ScaleAudit


def load_schema_from_file(path: str | Path) -> NormalizationSchema:
    """Load a versioned feedstock normalization schema from JSON configuration."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    order = tuple(payload.get("feature_order", FEATURE_ORDER))
    sentinels = tuple(float(v) for v in payload.get("sentinels", (-999.0, -9999.0, 999999.0)))
    eps = float(payload.get("zero_variance_eps", 1e-12))
    axes: dict[str, FeatureAxisProfile] = {}
    profiles = payload.get("profiles", {})
    for name in order:
        spec = profiles[name]
        std_val = float(spec["std"])
        is_zero_var = (not math.isfinite(std_val)) or abs(std_val) <= eps
        axes[name] = FeatureAxisProfile(
            name=name,
            mean=float(spec["mean"]),
            std=1.0 if is_zero_var else abs(std_val),
            clip_z=float(spec.get("clip_z", 6.0)),
            unit=str(spec.get("unit", "")),
            zero_variance=is_zero_var,
        )
    return NormalizationSchema(
        recipe_version=str(payload.get("recipe_version", "rcp-2026.04-v1")),
        feature_order=order,
        axes=axes,
        sentinels=sentinels,
        extreme_abs_ceiling=float(payload.get("extreme_abs_ceiling", 1e30)),
        extreme_abs_floor=float(payload.get("extreme_abs_floor", 1e-30)),
        zero_variance_eps=eps,
    )


def _is_sentinel_or_missing(value: Optional[float], sentinels: tuple[float, ...]) -> bool:
    if value is None or not math.isfinite(value):
        return True
    return any(math.isclose(value, sentinel, rel_tol=0.0, abs_tol=1e-9) for sentinel in sentinels)


def safe_l2_norm(values: Sequence[float]) -> float:
    """Compute Euclidean norm without overflow on 1e120 or underflow on 1e-120 via dyadic scaling."""
    finite_abs = [abs(v) for v in values if math.isfinite(v) and v != 0.0]
    if not finite_abs:
        return 0.0
    _, exp = math.frexp(max(finite_abs))
    shift = -exp
    sum_sq = sum(math.ldexp(val, shift) ** 2 for val in finite_abs)
    return math.ldexp(math.sqrt(sum_sq), exp)


def safe_scale_deviation(
    value: float,
    axis: FeatureAxisProfile,
    extreme_ceiling: float = 1e30,
    extreme_floor: float = 1e-30,
    zero_var_eps: float = 1e-12,
) -> tuple[float, bool]:
    """Scale a single valid observation relative to an axis with overflow/underflow/zero-var guards."""
    if axis.zero_variance or abs(axis.std) <= zero_var_eps:
        return 0.0, False
    abs_v = abs(value)
    if abs_v >= extreme_ceiling:
        sign = 1.0 if value >= 0.0 else -1.0
        _, exp = math.frexp(abs_v)
        return sign * min(axis.clip_z, 1.0 + math.log2(max(2.0, float(exp))) * 0.5), True

    _, v_exp = math.frexp(max(abs_v, abs(axis.mean), 1e-300))
    _, d_exp = math.frexp(max(axis.std, 1e-300))
    in_tiny = 0.0 < abs_v <= extreme_floor and abs(axis.mean) <= extreme_floor
    if in_tiny or abs(v_exp - d_exp) > 120:
        shift = -max(v_exp, d_exp)
        num = math.ldexp(value, shift) - math.ldexp(axis.mean, shift)
        den = math.ldexp(axis.std, shift)
        z_val = (1.0 if num >= 0.0 else -1.0) * axis.clip_z if abs(den) <= 1e-300 else num / den
        return max(-axis.clip_z, min(axis.clip_z, z_val)), True

    z_val = (value - axis.mean) / axis.std
    if not math.isfinite(z_val):
        return (1.0 if (value - axis.mean) >= 0.0 else -1.0) * axis.clip_z, True
    return max(-axis.clip_z, min(axis.clip_z, z_val)), False


def fit_versioned_schema(
    slots: Sequence[FeedSlot],
    recipe_version: str,
    sentinels: tuple[float, ...] = (-999.0, -9999.0, 999999.0),
    feature_order: tuple[str, ...] = FEATURE_ORDER,
    clip_z: float = 6.0,
    zero_variance_eps: float = 1e-12,
) -> NormalizationSchema:
    """Fit a versioned normalization schema strictly from active non-sentinel observations."""
    axes: dict[str, FeatureAxisProfile] = {}
    for name in feature_order:
        vals = [
            float(raw_val)
            for slot in slots
            if slot.active_mask
            for raw_val in (slot.charge.to_feature_map().get(name),)
            if not _is_sentinel_or_missing(raw_val, sentinels)
        ]
        max_abs = max((abs(v) for v in vals), default=0.0)
        if not vals or max_abs == 0.0:
            axes[name] = FeatureAxisProfile(name=name, mean=0.0, std=1.0, clip_z=clip_z, zero_variance=True)
            continue

        _, exp = math.frexp(max_abs)
        scaled = [math.ldexp(v, -exp) for v in vals]
        mean_s = sum(scaled) / len(scaled)
        std_s = math.sqrt(max(0.0, sum((x - mean_s) ** 2 for x in scaled) / len(scaled)))
        mean_val, std_val = math.ldexp(mean_s, exp), math.ldexp(std_s, exp)
        is_zero_var = (std_val <= zero_variance_eps) or (std_s <= zero_variance_eps)
        axes[name] = FeatureAxisProfile(
            name=name, mean=mean_val, std=1.0 if is_zero_var else std_val, clip_z=clip_z, zero_variance=is_zero_var
        )

    return NormalizationSchema(
        recipe_version=recipe_version,
        feature_order=feature_order,
        axes=axes,
        sentinels=sentinels,
        zero_variance_eps=zero_variance_eps,
    )


def _fallback_raw(value: Optional[float], default: float, sentinels: tuple[float, ...]) -> float:
    return default if _is_sentinel_or_missing(value, sentinels) else float(value)  # type: ignore[arg-type]


def normalize_charge_slot(slot: FeedSlot, schema: NormalizationSchema) -> NormalizedCharge:
    """Normalize one canonical feed slot with sentinel masking and scale guarding."""
    fmap = slot.charge.to_feature_map()
    feats: list[float] = []
    missing_flags: list[bool] = []
    extreme_flags: list[bool] = []

    for name in schema.feature_order:
        raw_val = fmap.get(name)
        if _is_sentinel_or_missing(raw_val, schema.sentinels):
            feats.append(0.0)
            missing_flags.append(True)
            extreme_flags.append(False)
        else:
            z_val, was_ext = safe_scale_deviation(
                float(raw_val),  # type: ignore[arg-type]
                schema.axis(name),
                schema.extreme_abs_ceiling,
                schema.extreme_abs_floor,
                schema.zero_variance_eps,
            )
            feats.append(z_val)
            missing_flags.append(False)
            extreme_flags.append(was_ext)

    target = slot.charge.ticl4_conversion
    safe_target = 0.0 if (target is None or not math.isfinite(target)) else float(target)
    prev_temp = slot.charge.prev_bed_temp_c
    return NormalizedCharge(
        canonical_key=slot.canonical_key,
        sort_tuple=slot.sort_tuple,
        furnace_id=slot.charge.furnace_id,
        recipe_version=slot.charge.recipe_version,
        active_mask=slot.active_mask,
        features=tuple(feats),
        missing_flags=tuple(missing_flags),
        extreme_flags=tuple(extreme_flags),
        target_conversion=safe_target,
        raw_tio2_grade_pct=_fallback_raw(slot.charge.tio2_grade_pct, 92.4, schema.sentinels),
        raw_coke_ratio=_fallback_raw(slot.charge.coke_rutile_ratio(), 0.245, schema.sentinels),
        raw_bed_temp_c=_fallback_raw(slot.charge.bed_temp_c, 965.0, schema.sentinels),
        raw_sparger_dp_kpa=_fallback_raw(slot.charge.sparger_dp_kpa, 24.0, schema.sentinels),
        raw_cl2_gauge_kpa=_fallback_raw(slot.charge.cl2_gauge_kpa, 118.0, schema.sentinels),
        raw_cl2_vel_mps=_fallback_raw(slot.charge.chlorine_vel_mps, 0.34, schema.sentinels),
        prev_bed_temp_c=None if _is_sentinel_or_missing(prev_temp, schema.sentinels) else prev_temp,
    )


def normalize_slot_batch(
    slots: Sequence[FeedSlot],
    schema: NormalizationSchema,
) -> tuple[list[NormalizedCharge], ScaleAudit]:
    """Normalize a sequence of slots and emit a sentinel/extreme-scale audit summary."""
    normalized = [normalize_charge_slot(slot, schema) for slot in slots]
    active = [item for item in normalized if item.active_mask]
    audit = ScaleAudit(
        recipe_version=schema.recipe_version,
        total_slots=len(normalized),
        active_slots=len(active),
        sentinel_channels_isolated=sum(item.missing_count() for item in active),
        extreme_channels_rescaled=sum(item.extreme_count() for item in active),
        zero_variance_axes=tuple(n for n in schema.feature_order if schema.axis(n).zero_variance),
    )
    return normalized, audit
