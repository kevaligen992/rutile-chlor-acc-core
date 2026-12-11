"""Contracts for versioned chlorination feedstock feature normalization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


FEATURE_ORDER: tuple[str, ...] = (
    "coke_rutile_ratio",
    "cl2_gauge_kpa",
    "bed_temp_c",
    "o2_cl2_ratio",
    "tio2_grade_pct",
    "chlorine_vel_mps",
)


@dataclass(frozen=True)
class FeatureAxisProfile:
    """Normalization statistics and clipping bounds for one chlorinator feature."""

    name: str
    mean: float
    std: float
    clip_z: float = 6.0
    unit: str = ""
    zero_variance: bool = False


@dataclass(frozen=True)
class NormalizationSchema:
    """Versioned normalization table for all chlorination feedstock channels."""

    recipe_version: str
    feature_order: tuple[str, ...]
    axes: dict[str, FeatureAxisProfile]
    sentinels: tuple[float, ...] = (-999.0, -9999.0, 999999.0)
    extreme_abs_ceiling: float = 1e30
    extreme_abs_floor: float = 1e-30
    zero_variance_eps: float = 1e-12

    def axis(self, name: str) -> FeatureAxisProfile:
        return self.axes[name]

    def as_dict(self) -> dict[str, Any]:
        return {
            "recipe_version": self.recipe_version,
            "feature_order": list(self.feature_order),
            "sentinels": list(self.sentinels),
            "axes": {
                key: {
                    "mean": axis.mean,
                    "std": axis.std,
                    "clip_z": axis.clip_z,
                    "zero_variance": axis.zero_variance,
                }
                for key, axis in self.axes.items()
            },
        }


@dataclass(frozen=True)
class NormalizedCharge:
    """Normalized feature vector and sentinel audit flags for a canonical feed slot."""

    canonical_key: str
    sort_tuple: tuple[str, str, int, int]
    furnace_id: str
    recipe_version: str
    active_mask: bool
    features: tuple[float, ...]
    missing_flags: tuple[bool, ...]
    extreme_flags: tuple[bool, ...]
    target_conversion: float
    raw_tio2_grade_pct: float
    raw_coke_ratio: float
    raw_bed_temp_c: float
    raw_sparger_dp_kpa: float
    raw_cl2_gauge_kpa: float
    raw_cl2_vel_mps: float
    prev_bed_temp_c: float | None = None

    def missing_count(self) -> int:
        return sum(1 for flag in self.missing_flags if flag)

    def extreme_count(self) -> int:
        return sum(1 for flag in self.extreme_flags if flag)


@dataclass(frozen=True)
class ScaleAudit:
    """Summary of sentinel isolations, extreme rescalings, and zero-variance guards."""

    recipe_version: str
    total_slots: int
    active_slots: int
    sentinel_channels_isolated: int
    extreme_channels_rescaled: int
    zero_variance_axes: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "recipe_version": self.recipe_version,
            "total_slots": self.total_slots,
            "active_slots": self.active_slots,
            "sentinel_channels_isolated": self.sentinel_channels_isolated,
            "extreme_channels_rescaled": self.extreme_channels_rescaled,
            "zero_variance_axes": list(self.zero_variance_axes),
        }
