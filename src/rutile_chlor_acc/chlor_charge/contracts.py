"""Data contracts for fluidized-bed chlorinator feed charges and micro-batch slices."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass(frozen=True)
class WindowPolicy:
    """Reaction cycle time-window boundaries and slot masking policy."""

    window_start_ms: int
    window_end_ms: int
    late_grace_ms: int = 300_000
    min_ore_kg: float = 1e-6
    min_coke_kg: float = 1e-6
    allow_late_in_window: bool = False

    def validate(self) -> None:
        if self.window_end_ms <= self.window_start_ms:
            raise ValueError(f"window_end_ms ({self.window_end_ms}) must exceed window_start_ms ({self.window_start_ms})")
        if self.late_grace_ms < 0:
            raise ValueError("late_grace_ms must be non-negative")


@dataclass(frozen=True)
class ChlorinatorCharge:
    """Single feed charge observation from a rutile fluidized-bed chlorinator."""

    furnace_id: str
    campaign_id: str
    cycle_ts_ms: int
    charge_seq: int
    ore_kg: Optional[float]
    coke_kg: Optional[float]
    cl2_gauge_kpa: Optional[float]
    bed_temp_c: Optional[float]
    o2_cl2_ratio: Optional[float]
    tio2_grade_pct: Optional[float]
    chlorine_vel_mps: Optional[float]
    sparger_dp_kpa: Optional[float]
    ticl4_conversion: Optional[float]
    recipe_version: str = "rcp-2026.04-v1"
    is_padded: bool = False
    shard_hint: Optional[str] = None
    prev_bed_temp_c: Optional[float] = None

    def coke_rutile_ratio(self) -> Optional[float]:
        if self.ore_kg is None or self.coke_kg is None or self.ore_kg <= 0.0:
            return None
        return self.coke_kg / self.ore_kg

    def to_feature_map(self) -> dict[str, Optional[float]]:
        return {
            "coke_rutile_ratio": self.coke_rutile_ratio(),
            "cl2_gauge_kpa": self.cl2_gauge_kpa,
            "bed_temp_c": self.bed_temp_c,
            "o2_cl2_ratio": self.o2_cl2_ratio,
            "tio2_grade_pct": self.tio2_grade_pct,
            "chlorine_vel_mps": self.chlorine_vel_mps,
        }


@dataclass(frozen=True)
class FeedSlot:
    """Canonicalized feed slot carrying hopper mask and reaction window status."""

    canonical_key: str
    sort_tuple: tuple[str, str, int, int]
    charge: ChlorinatorCharge
    active_mask: bool
    mask_reason: str
    window_status: str


@dataclass(frozen=True)
class ChargeSlice:
    """Deterministic micro-batch slice of canonical feed slots."""

    slice_id: str
    shard_id: str
    slots: tuple[FeedSlot, ...]
    active_count: int
    padded_count: int


@dataclass(frozen=True)
class WindowClipSummary:
    """Audit counts produced by charge intake and reaction-window clipping."""

    total_received: int
    active_kept: int
    padded_masked: int
    outside_window_dropped: int
    late_arrivals_flagged: int
    duplicates_dropped: int
    kept_keys: tuple[str, ...] = field(default_factory=tuple)

    def as_dict(self) -> dict[str, Any]:
        return {
            "total_received": self.total_received,
            "active_kept": self.active_kept,
            "padded_masked": self.padded_masked,
            "outside_window_dropped": self.outside_window_dropped,
            "late_arrivals_flagged": self.late_arrivals_flagged,
            "duplicates_dropped": self.duplicates_dropped,
        }
