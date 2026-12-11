"""Service routines for sparger anomaly adjudication and natural-rutile long-tail protection."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from rutile_chlor_acc.coke_normalize.contracts import NormalizedCharge

from .contracts import ReactorSafetyRule, ShardHealthReport, WatchDecision


def load_safety_rule_from_file(path: str | Path) -> ReactorSafetyRule:
    """Load sparger safety boundary rules from reactor_rules.json."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    sec = payload.get("sparger_safety", payload)
    rule = merge_rule_patch(ReactorSafetyRule(), sec, next_revision=str(sec.get("rule_revision", "rule-v1")))
    return rule


def merge_rule_patch(
    base: ReactorSafetyRule,
    patch: Mapping[str, Any],
    next_revision: str | None = None,
) -> ReactorSafetyRule:
    """Create an updated ReactorSafetyRule from partial configuration overrides."""
    merged = ReactorSafetyRule(
        min_bed_temp_c=float(patch.get("min_bed_temp_c", base.min_bed_temp_c)),
        max_bed_temp_c=float(patch.get("max_bed_temp_c", base.max_bed_temp_c)),
        max_sparger_dp_kpa=float(patch.get("max_sparger_dp_kpa", base.max_sparger_dp_kpa)),
        min_cl2_vel_mps=float(patch.get("min_cl2_vel_mps", base.min_cl2_vel_mps)),
        max_cl2_gauge_kpa=float(patch.get("max_cl2_gauge_kpa", base.max_cl2_gauge_kpa)),
        min_cl2_gauge_kpa=float(patch.get("min_cl2_gauge_kpa", base.min_cl2_gauge_kpa)),
        thermocouple_jump_c=float(patch.get("thermocouple_jump_c", base.thermocouple_jump_c)),
        blockage_damping_weight=float(patch.get("blockage_damping_weight", base.blockage_damping_weight)),
        natural_rutile_min_grade_pct=float(patch.get("natural_rutile_min_grade_pct", base.natural_rutile_min_grade_pct)),
        natural_rutile_max_conversion=float(patch.get("natural_rutile_max_conversion", base.natural_rutile_max_conversion)),
        natural_rutile_min_coke_ratio=float(patch.get("natural_rutile_min_coke_ratio", base.natural_rutile_min_coke_ratio)),
        ordinary_conversion_upper=float(patch.get("ordinary_conversion_upper", base.ordinary_conversion_upper)),
        ordinary_coke_ratio_lower=float(patch.get("ordinary_coke_ratio_lower", base.ordinary_coke_ratio_lower)),
        rule_revision=next_revision or str(patch.get("rule_revision", base.rule_revision)),
    )
    merged.validate()
    return merged


def _is_verified_natural_rutile_long_tail(charge: NormalizedCharge, rule: ReactorSafetyRule) -> bool:
    """Detect legitimate high-grade natural rutile regime outside synthetic-rutile IQR."""
    if charge.raw_tio2_grade_pct < rule.natural_rutile_min_grade_pct:
        return False
    high_yield = rule.ordinary_conversion_upper < charge.target_conversion <= rule.natural_rutile_max_conversion
    low_coke = rule.natural_rutile_min_coke_ratio <= charge.raw_coke_ratio < rule.ordinary_coke_ratio_lower
    return high_yield or low_coke


def adjudicate_charge(charge: NormalizedCharge, rule: ReactorSafetyRule) -> WatchDecision:
    """Assign an accumulation weight to one normalized charge under physical safety rules."""
    if not charge.active_mask:
        return WatchDecision(charge.canonical_key, charge.furnace_id, "masked_inactive", 0.0, ("inactive_slot",), False)

    hard_faults: list[str] = []
    damping_flags: list[str] = []
    if charge.raw_bed_temp_c < rule.min_bed_temp_c or charge.raw_bed_temp_c > rule.max_bed_temp_c:
        hard_faults.append("bed_temp_out_of_bounds")
    if charge.prev_bed_temp_c is not None and math.isfinite(charge.prev_bed_temp_c):
        if abs(charge.raw_bed_temp_c - charge.prev_bed_temp_c) >= rule.thermocouple_jump_c:
            hard_faults.append("thermocouple_spike")
    if charge.raw_sparger_dp_kpa > rule.max_sparger_dp_kpa:
        hard_faults.append("sparger_severe_blockage")
    elif charge.raw_sparger_dp_kpa > rule.max_sparger_dp_kpa * 0.85:
        damping_flags.append("sparger_partial_fouling")
    if charge.raw_cl2_vel_mps < rule.min_cl2_vel_mps:
        hard_faults.append("fluidization_stall")
    if charge.raw_cl2_gauge_kpa < rule.min_cl2_gauge_kpa or charge.raw_cl2_gauge_kpa > rule.max_cl2_gauge_kpa:
        hard_faults.append("cl2_pressure_violation")

    if hard_faults:
        return WatchDecision(charge.canonical_key, charge.furnace_id, "blocked_fault", 0.0, tuple(hard_faults), False)
    if damping_flags:
        return WatchDecision(
            charge.canonical_key, charge.furnace_id, "damped_sparger", rule.blockage_damping_weight, tuple(damping_flags), False
        )
    if _is_verified_natural_rutile_long_tail(charge, rule):
        return WatchDecision(
            charge.canonical_key, charge.furnace_id, "natural_rutile_preserved", 1.0, ("high_grade_natural_rutile_regime",), True
        )
    if charge.target_conversion > rule.natural_rutile_max_conversion or charge.target_conversion < 0.05:
        return WatchDecision(
            charge.canonical_key, charge.furnace_id, "blocked_fault", 0.0, ("conversion_physical_bound_violation",), False
        )
    if charge.target_conversion > rule.ordinary_conversion_upper and charge.raw_tio2_grade_pct < rule.natural_rutile_min_grade_pct:
        return WatchDecision(
            charge.canonical_key, charge.furnace_id, "damped_outlier", rule.blockage_damping_weight, ("low_grade_conversion_anomaly",), False
        )
    return WatchDecision(charge.canonical_key, charge.furnace_id, "healthy", 1.0, (), False)


def evaluate_charge_batch(charges: Sequence[NormalizedCharge], rule: ReactorSafetyRule) -> ShardHealthReport:
    """Evaluate sparger health across a batch in canonical order."""
    rule.validate()
    decisions: list[WatchDecision] = []
    full_cnt = damped_cnt = blocked_cnt = preserved_cnt = 0

    for item in sorted(charges, key=lambda elem: elem.sort_tuple):
        decision = adjudicate_charge(item, rule)
        decisions.append(decision)
        if not item.active_mask:
            continue
        if decision.weight == 0.0:
            blocked_cnt += 1
        elif decision.weight < 1.0:
            damped_cnt += 1
        else:
            full_cnt += 1
        if decision.preserved_long_tail:
            preserved_cnt += 1

    return ShardHealthReport(
        rule_revision=rule.rule_revision,
        total_evaluated=sum(1 for item in charges if item.active_mask),
        full_weight_count=full_cnt,
        damped_count=damped_cnt,
        blocked_count=blocked_cnt,
        natural_rutile_preserved_count=preserved_cnt,
        decisions=tuple(decisions),
    )


def weights_map_from_report(report: ShardHealthReport) -> dict[str, float]:
    """Extract canonical_key -> accumulation weight lookup from a health report."""
    return {item.canonical_key: item.weight for item in report.decisions}
