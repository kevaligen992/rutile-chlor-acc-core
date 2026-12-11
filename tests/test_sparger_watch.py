"""Unit tests for sparger_watch fault interception and natural-rutile long-tail preservation."""

from __future__ import annotations

from pathlib import Path
import unittest

from rutile_chlor_acc.coke_normalize.contracts import NormalizedCharge
from rutile_chlor_acc.sparger_watch.contracts import ReactorSafetyRule
from rutile_chlor_acc.sparger_watch.service import (
    adjudicate_charge,
    evaluate_charge_batch,
    load_safety_rule_from_file,
    merge_rule_patch,
    weights_map_from_report,
)

RULES_PATH = Path(__file__).resolve().parents[1] / "config" / "reactor_rules.json"


def _make_norm(seq: int, **overrides: object) -> NormalizedCharge:
    base = dict(
        canonical_key=f"CLF-01|CMP-S|{1_745_000_000_000 + seq * 1000:015d}|{seq:08d}",
        sort_tuple=("CLF-01", "CMP-S", 1_745_000_000_000 + seq * 1000, seq),
        furnace_id="CLF-01",
        recipe_version="rcp-2026.04-v1",
        active_mask=True,
        features=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        missing_flags=(False,) * 6,
        extreme_flags=(False,) * 6,
        target_conversion=0.918,
        raw_tio2_grade_pct=92.4,
        raw_coke_ratio=0.245,
        raw_bed_temp_c=965.0,
        raw_sparger_dp_kpa=24.0,
        raw_cl2_gauge_kpa=118.0,
        raw_cl2_vel_mps=0.34,
        prev_bed_temp_c=962.0,
    )
    base.update(overrides)
    return NormalizedCharge(**base)


class TestSpargerWatch(unittest.TestCase):
    def setUp(self) -> None:
        self.rule = load_safety_rule_from_file(RULES_PATH)

    def test_severe_sparger_blockage_is_blocked_and_partial_fouling_is_damped(self) -> None:
        severe = _make_norm(1, raw_sparger_dp_kpa=58.0)
        partial = _make_norm(2, raw_sparger_dp_kpa=47.0)
        d_severe = adjudicate_charge(severe, self.rule)
        d_partial = adjudicate_charge(partial, self.rule)
        self.assertEqual(d_severe.verdict, "blocked_fault")
        self.assertEqual(d_severe.weight, 0.0)
        self.assertIn("sparger_severe_blockage", d_severe.reasons)
        self.assertEqual(d_partial.verdict, "damped_sparger")
        self.assertAlmostEqual(d_partial.weight, self.rule.blockage_damping_weight)

    def test_thermocouple_spike_and_bed_temp_runaway_are_blocked(self) -> None:
        spike = _make_norm(1, raw_bed_temp_c=1085.0, prev_bed_temp_c=940.0)
        runaway = _make_norm(2, raw_bed_temp_c=1160.0, prev_bed_temp_c=1150.0)
        d_spike = adjudicate_charge(spike, self.rule)
        d_runaway = adjudicate_charge(runaway, self.rule)
        self.assertEqual(d_spike.weight, 0.0)
        self.assertIn("thermocouple_spike", d_spike.reasons)
        self.assertEqual(d_runaway.weight, 0.0)
        self.assertIn("bed_temp_out_of_bounds", d_runaway.reasons)

    def test_high_grade_natural_rutile_long_tail_is_preserved_at_full_weight(self) -> None:
        natural_high_yield = _make_norm(
            1,
            raw_tio2_grade_pct=96.4,
            raw_coke_ratio=0.188,
            target_conversion=0.981,
        )
        decision = adjudicate_charge(natural_high_yield, self.rule)
        self.assertEqual(decision.verdict, "natural_rutile_preserved")
        self.assertEqual(decision.weight, 1.0)
        self.assertTrue(decision.preserved_long_tail)

    def test_low_grade_ore_anomalous_conversion_is_damped_not_preserved(self) -> None:
        low_grade_jump = _make_norm(
            1,
            raw_tio2_grade_pct=90.8,
            target_conversion=0.979,
        )
        decision = adjudicate_charge(low_grade_jump, self.rule)
        self.assertEqual(decision.verdict, "damped_outlier")
        self.assertFalse(decision.preserved_long_tail)
        self.assertAlmostEqual(decision.weight, self.rule.blockage_damping_weight)

    def test_fluidization_stall_and_cl2_pressure_violation_are_blocked(self) -> None:
        stall = _make_norm(1, raw_cl2_vel_mps=0.03)
        over_p = _make_norm(2, raw_cl2_gauge_kpa=285.0)
        self.assertEqual(adjudicate_charge(stall, self.rule).weight, 0.0)
        self.assertEqual(adjudicate_charge(over_p, self.rule).weight, 0.0)

    def test_evaluate_batch_and_merge_rule_patch_validation(self) -> None:
        batch = [
            _make_norm(1),
            _make_norm(2, raw_tio2_grade_pct=96.0, target_conversion=0.978),
            _make_norm(3, raw_sparger_dp_kpa=62.0),
            _make_norm(4, active_mask=False),
        ]
        report = evaluate_charge_batch(batch, self.rule)
        self.assertEqual(report.total_evaluated, 3)
        self.assertEqual(report.full_weight_count, 2)
        self.assertEqual(report.blocked_count, 1)
        self.assertEqual(report.natural_rutile_preserved_count, 1)
        wmap = weights_map_from_report(report)
        self.assertEqual(wmap[batch[3].canonical_key], 0.0)

        patched = merge_rule_patch(self.rule, {"max_sparger_dp_kpa": 48.0}, next_revision="rule-v2")
        self.assertEqual(patched.max_sparger_dp_kpa, 48.0)
        with self.assertRaises(ValueError):
            ReactorSafetyRule(min_bed_temp_c=1100.0, max_bed_temp_c=900.0).validate()


if __name__ == "__main__":
    unittest.main()
