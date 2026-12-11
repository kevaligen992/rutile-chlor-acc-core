"""Deterministic multi-furnace shard folding with fixed-point integer and shifted-anchor moments."""

from .contracts import FIXED_POINT_SCALE, WEIGHT_SCALE, AnchorMomentChannel, FoldEnvelope, MomentStats, ShardMomentState
from .service import (
    accumulate_channel_scalar, build_empty_shard_state, channel_digest, finalize_channel_stats,
    fold_normalized_charges, fold_scalar_series, from_fixed_point, merge_moment_channels,
    merge_shard_states, shift_moment_channel, to_fixed_point, to_weight_fixed,
)

__all__ = [
    "FIXED_POINT_SCALE", "WEIGHT_SCALE", "AnchorMomentChannel", "FoldEnvelope", "MomentStats",
    "ShardMomentState", "accumulate_channel_scalar", "build_empty_shard_state", "channel_digest",
    "finalize_channel_stats", "fold_normalized_charges", "fold_scalar_series", "from_fixed_point",
    "merge_moment_channels", "merge_shard_states", "shift_moment_channel", "to_fixed_point", "to_weight_fixed",
]
