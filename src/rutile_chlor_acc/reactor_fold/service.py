"""Service implementation for order-invariant fixed-point and anchor-shifted shard folding."""

from __future__ import annotations

import hashlib
import math
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from typing import Mapping, Optional, Sequence

from rutile_chlor_acc.coke_normalize.contracts import NormalizedCharge

from .contracts import (
    FIXED_POINT_SCALE, WEIGHT_SCALE, AnchorMomentChannel, FoldEnvelope, MomentStats, ShardMomentState,
)

_DEC_FP_SCALE = Decimal(FIXED_POINT_SCALE)
_DEC_W_SCALE = Decimal(WEIGHT_SCALE)


def to_fixed_point(value: float, scale: int = FIXED_POINT_SCALE) -> int:
    """Quantize a finite float into an exact scaled integer using half-even rounding."""
    if not math.isfinite(value):
        raise ValueError(f"Non-finite value cannot enter fixed-point accumulator: {value!r}")
    scale_dec = _DEC_FP_SCALE if scale == FIXED_POINT_SCALE else Decimal(scale)
    with localcontext() as ctx:
        ctx.prec = 64
        return int((Decimal.from_float(value) * scale_dec).to_integral_value(rounding=ROUND_HALF_EVEN))


def from_fixed_point(value_fp: int, scale: int = FIXED_POINT_SCALE) -> float:
    """Decode an exact scaled integer back to IEEE-754 float with high-precision division."""
    scale_dec = _DEC_FP_SCALE if scale == FIXED_POINT_SCALE else Decimal(scale)
    with localcontext() as ctx:
        ctx.prec = 64
        return float(Decimal(value_fp) / scale_dec)


def to_weight_fixed(weight: float) -> int:
    """Quantize a non-negative shard weight into an exact integer weight unit."""
    if not math.isfinite(weight) or weight < 0.0:
        raise ValueError(f"Invalid shard weight: {weight!r}")
    with localcontext() as ctx:
        ctx.prec = 40
        return int((Decimal.from_float(weight) * _DEC_W_SCALE).to_integral_value(rounding=ROUND_HALF_EVEN))


def shift_moment_channel(channel: AnchorMomentChannel, new_anchor_fp: int) -> AnchorMomentChannel:
    """Losslessly re-anchor an integer moment channel to a new anchor point."""
    if channel.is_empty() or channel.anchor_fp == new_anchor_fp:
        return channel
    delta = channel.anchor_fp - new_anchor_fp
    new_s1 = channel.sum_dx_fp + channel.weight_fp * delta
    new_s2 = channel.sum_dx2_fp + 2 * delta * channel.sum_dx_fp + channel.weight_fp * delta * delta
    return AnchorMomentChannel(channel.count, channel.weight_fp, new_anchor_fp, new_s1, new_s2)


def accumulate_channel_scalar(
    channel: AnchorMomentChannel,
    value: float,
    weight: float = 1.0,
) -> AnchorMomentChannel:
    """Insert one weighted scalar into an anchor-shifted integer moment channel."""
    w_fp = to_weight_fixed(weight)
    if w_fp == 0:
        return channel
    x_fp = to_fixed_point(value)
    if channel.is_empty():
        return AnchorMomentChannel(1, w_fp, x_fp, 0, 0)
    target_anchor = min(channel.anchor_fp, x_fp)
    shifted = shift_moment_channel(channel, target_anchor)
    dx = x_fp - target_anchor
    return AnchorMomentChannel(
        shifted.count + 1,
        shifted.weight_fp + w_fp,
        target_anchor,
        shifted.sum_dx_fp + w_fp * dx,
        shifted.sum_dx2_fp + w_fp * dx * dx,
    )


def merge_moment_channels(left: AnchorMomentChannel, right: AnchorMomentChannel) -> AnchorMomentChannel:
    """Associative, commutative exact merge of two anchor-shifted integer moment channels."""
    if left.is_empty():
        return right
    if right.is_empty():
        return left
    anchor = min(left.anchor_fp, right.anchor_fp)
    ls = shift_moment_channel(left, anchor)
    rs = shift_moment_channel(right, anchor)
    return AnchorMomentChannel(
        ls.count + rs.count, ls.weight_fp + rs.weight_fp, anchor, ls.sum_dx_fp + rs.sum_dx_fp, ls.sum_dx2_fp + rs.sum_dx2_fp
    )


def finalize_channel_stats(channel: AnchorMomentChannel) -> MomentStats:
    """Decode exact mean, variance, and std without catastrophic cancellation."""
    if channel.is_empty():
        return MomentStats(0, 0.0, 0.0, 0.0, 0.0)
    with localcontext() as ctx:
        ctx.prec = 80
        w_dec = Decimal(channel.weight_fp)
        mean_val = float((Decimal(channel.anchor_fp) + Decimal(channel.sum_dx_fp) / w_dec) / _DEC_FP_SCALE)
        var_num = channel.weight_fp * channel.sum_dx2_fp - channel.sum_dx_fp * channel.sum_dx_fp
        var_val = 0.0 if var_num <= 0 else float(Decimal(var_num) / (w_dec * w_dec * _DEC_FP_SCALE * _DEC_FP_SCALE))
        total_w = float(w_dec / _DEC_W_SCALE)
    return MomentStats(channel.count, total_w, mean_val, var_val, math.sqrt(max(0.0, var_val)))


def channel_digest(channels: Sequence[AnchorMomentChannel], target: AnchorMomentChannel) -> str:
    """Compute a deterministic SHA-256 fingerprint over exact integer moment channels."""
    hasher = hashlib.sha256()
    for ch in (*channels, target):
        hasher.update(f"{ch.count}:{ch.weight_fp}:{ch.anchor_fp}:{ch.sum_dx_fp}:{ch.sum_dx2_fp}|".encode("ascii"))
    return hasher.hexdigest()[:24]


def build_empty_shard_state(shard_id: str, recipe_version: str, feature_dim: int = 6) -> ShardMomentState:
    """Create an identity element for shard folding."""
    feats = tuple(AnchorMomentChannel() for _ in range(feature_dim))
    target = AnchorMomentChannel()
    return ShardMomentState(
        shard_id, recipe_version, feature_dim, 0, 0, 0, feats, target, "", "", channel_digest(feats, target)
    )


def fold_scalar_series(
    values: Sequence[float],
    weights: Optional[Sequence[float]] = None,
) -> tuple[AnchorMomentChannel, MomentStats]:
    """Fold a scalar series (including large-offset 1e9+delta series) with zero cancellation."""
    if weights is not None and len(weights) != len(values):
        raise ValueError("weights length must match values length")
    channel = AnchorMomentChannel()
    for idx, val in enumerate(values):
        channel = accumulate_channel_scalar(channel, val, 1.0 if weights is None else weights[idx])
    return channel, finalize_channel_stats(channel)


def fold_normalized_charges(
    charges: Sequence[NormalizedCharge],
    shard_id: str = "shard-00",
    recipe_version: str = "rcp-2026.04-v1",
    weights_by_key: Optional[Mapping[str, float]] = None,
    feature_dim: int = 6,
) -> ShardMomentState:
    """Fold normalized charges in canonical key order into an exact ShardMomentState."""
    channels = [AnchorMomentChannel() for _ in range(feature_dim)]
    target_ch = AnchorMomentChannel()
    active_count = padded_skipped = total_w_fp = 0
    min_key = max_key = ""

    for item in sorted(charges, key=lambda elem: elem.sort_tuple):
        if not item.active_mask:
            padded_skipped += 1
            continue
        weight = 1.0 if weights_by_key is None else float(weights_by_key.get(item.canonical_key, 1.0))
        w_fp = to_weight_fixed(weight)
        if w_fp == 0:
            continue
        active_count += 1
        total_w_fp += w_fp
        min_key = item.canonical_key if (not min_key or item.canonical_key < min_key) else min_key
        max_key = item.canonical_key if (not max_key or item.canonical_key > max_key) else max_key
        for dim_idx in range(feature_dim):
            channels[dim_idx] = accumulate_channel_scalar(channels[dim_idx], item.features[dim_idx], weight)
        target_ch = accumulate_channel_scalar(target_ch, item.target_conversion, weight)

    feat_tuple = tuple(channels)
    return ShardMomentState(
        shard_id, recipe_version, feature_dim, active_count, padded_skipped, total_w_fp,
        feat_tuple, target_ch, min_key, max_key, channel_digest(feat_tuple, target_ch),
    )


def merge_shard_states(states: Sequence[ShardMomentState], merged_shard_id: str = "cluster-merged") -> FoldEnvelope:
    """Merge arbitrary furnace shard states in any order into a single FoldEnvelope."""
    if not states:
        empty = build_empty_shard_state(merged_shard_id, "rcp-2026.04-v1", feature_dim=6)
        return FoldEnvelope(empty, tuple(finalize_channel_stats(c) for c in empty.feature_channels), finalize_channel_stats(empty.target_channel), 0)

    dim, version = states[0].feature_dim, states[0].recipe_version
    channels = [AnchorMomentChannel() for _ in range(dim)]
    target_ch = AnchorMomentChannel()
    active_total = padded_total = weight_total = 0
    mins, maxs = [], []

    for state in states:
        if state.feature_dim != dim or state.recipe_version != version:
            raise ValueError(f"Incompatible shard state: dim={state.feature_dim}/{dim}, version={state.recipe_version}/{version}")
        active_total += state.active_count
        padded_total += state.padded_skipped
        weight_total += state.weight_fp
        if state.min_canonical_key:
            mins.append(state.min_canonical_key)
        if state.max_canonical_key:
            maxs.append(state.max_canonical_key)
        for idx in range(dim):
            channels[idx] = merge_moment_channels(channels[idx], state.feature_channels[idx])
        target_ch = merge_moment_channels(target_ch, state.target_channel)

    feat_tuple = tuple(channels)
    merged = ShardMomentState(
        merged_shard_id, version, dim, active_total, padded_total, weight_total,
        feat_tuple, target_ch, min(mins) if mins else "", max(maxs) if maxs else "",
        channel_digest(feat_tuple, target_ch),
    )
    return FoldEnvelope(
        merged, tuple(finalize_channel_stats(c) for c in feat_tuple), finalize_channel_stats(target_ch), len(states)
    )
