"""Contracts for chlorinator sparger health, thermocouple spikes, and safety envelopes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ReactorSafetyRule:
    """Physical operating boundaries and natural-rutile long-tail preservation thresholds."""

    min_bed_temp_c: float = 780.0
    max_bed_temp_c: float = 1120.0
    max_sparger_dp_kpa: float = 52.0
    min_cl2_vel_mps: float = 0.08
    max_cl2_gauge_kpa: float = 260.0
    min_cl2_gauge_kpa: float = 18.0
    thermocouple_jump_c: float = 115.0
    blockage_damping_weight: float = 0.15
    natural_rutile_min_grade_pct: float = 94.5
    natural_rutile_max_conversion: float = 0.992
    natural_rutile_min_coke_ratio: float = 0.175
    ordinary_conversion_upper: float = 0.955
    ordinary_coke_ratio_lower: float = 0.205
    rule_revision: str = "rule-v1"

    def validate(self) -> None:
        if self.min_bed_temp_c >= self.max_bed_temp_c:
            raise ValueError("min_bed_temp_c must be less than max_bed_temp_c")
        if self.max_sparger_dp_kpa <= 0.0:
            raise ValueError("max_sparger_dp_kpa must be positive")
        if not (0.0 <= self.blockage_damping_weight <= 1.0):
            raise ValueError("blockage_damping_weight must be within [0.0, 1.0]")

    def as_dict(self) -> dict[str, Any]:
        return {
            "min_bed_temp_c": self.min_bed_temp_c,
            "max_bed_temp_c": self.max_bed_temp_c,
            "max_sparger_dp_kpa": self.max_sparger_dp_kpa,
            "min_cl2_vel_mps": self.min_cl2_vel_mps,
            "max_cl2_gauge_kpa": self.max_cl2_gauge_kpa,
            "min_cl2_gauge_kpa": self.min_cl2_gauge_kpa,
            "thermocouple_jump_c": self.thermocouple_jump_c,
            "blockage_damping_weight": self.blockage_damping_weight,
            "natural_rutile_min_grade_pct": self.natural_rutile_min_grade_pct,
            "natural_rutile_max_conversion": self.natural_rutile_max_conversion,
            "natural_rutile_min_coke_ratio": self.natural_rutile_min_coke_ratio,
            "rule_revision": self.rule_revision,
        }


@dataclass(frozen=True)
class WatchDecision:
    """Per-charge adjudication outcome with assigned gradient accumulation weight."""

    canonical_key: str
    furnace_id: str
    verdict: str
    weight: float
    reasons: tuple[str, ...] = field(default_factory=tuple)
    preserved_long_tail: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "canonical_key": self.canonical_key,
            "furnace_id": self.furnace_id,
            "verdict": self.verdict,
            "weight": self.weight,
            "reasons": list(self.reasons),
            "preserved_long_tail": self.preserved_long_tail,
        }


@dataclass(frozen=True)
class ShardHealthReport:
    """Batch-level summary of sparger safety enforcement and long-tail preservation."""

    rule_revision: str
    total_evaluated: int
    full_weight_count: int
    damped_count: int
    blocked_count: int
    natural_rutile_preserved_count: int
    decisions: tuple[WatchDecision, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "rule_revision": self.rule_revision,
            "total_evaluated": self.total_evaluated,
            "full_weight_count": self.full_weight_count,
            "damped_count": self.damped_count,
            "blocked_count": self.blocked_count,
            "natural_rutile_preserved_count": self.natural_rutile_preserved_count,
        }
