"""Contracts for deterministic fixed-point shard reduction across chlorinator furnaces."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


FIXED_POINT_SCALE: int = 10**15
WEIGHT_SCALE: int = 10**9


@dataclass(frozen=True)
class AnchorMomentChannel:
    """Exact integer-scaled first and second moment accumulator relative to a shifted anchor."""

    count: int = 0
    weight_fp: int = 0
    anchor_fp: int = 0
    sum_dx_fp: int = 0
    sum_dx2_fp: int = 0

    def is_empty(self) -> bool:
        return self.count == 0 or self.weight_fp == 0

    def as_dict(self) -> dict[str, int]:
        return {
            "count": self.count,
            "weight_fp": self.weight_fp,
            "anchor_fp": self.anchor_fp,
            "sum_dx_fp": self.sum_dx_fp,
            "sum_dx2_fp": self.sum_dx2_fp,
        }


@dataclass(frozen=True)
class MomentStats:
    """Finalized floating-point mean, variance, and std decoded from an integer moment channel."""

    count: int
    total_weight: float
    mean: float
    variance: float
    std: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "total_weight": self.total_weight,
            "mean": self.mean,
            "variance": self.variance,
            "std": self.std,
        }


@dataclass(frozen=True)
class ShardMomentState:
    """Associative, commutative reduction state for a single furnace shard or merged cluster."""

    shard_id: str
    recipe_version: str
    feature_dim: int
    active_count: int
    padded_skipped: int
    weight_fp: int
    feature_channels: tuple[AnchorMomentChannel, ...]
    target_channel: AnchorMomentChannel
    min_canonical_key: str
    max_canonical_key: str
    state_digest: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "shard_id": self.shard_id,
            "recipe_version": self.recipe_version,
            "feature_dim": self.feature_dim,
            "active_count": self.active_count,
            "padded_skipped": self.padded_skipped,
            "total_weight": self.weight_fp / WEIGHT_SCALE,
            "min_canonical_key": self.min_canonical_key,
            "max_canonical_key": self.max_canonical_key,
            "state_digest": self.state_digest,
        }


@dataclass(frozen=True)
class FoldEnvelope:
    """Complete reduction output with finalized feature and TiCl4 conversion statistics."""

    merged_state: ShardMomentState
    feature_stats: tuple[MomentStats, ...]
    target_stats: MomentStats
    shard_count: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "shard_count": self.shard_count,
            "merged_state": self.merged_state.as_dict(),
            "target_stats": self.target_stats.as_dict(),
            "feature_means": [item.mean for item in self.feature_stats],
            "feature_variances": [item.variance for item in self.feature_stats],
        }
