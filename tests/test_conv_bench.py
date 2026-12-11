"""Unit tests for conv_bench residual reconciliation, five-mode parity, and benchmarks."""

from __future__ import annotations

from pathlib import Path
import unittest

from rutile_chlor_acc.chlor_charge.contracts import WindowPolicy
from rutile_chlor_acc.chlor_charge.service import ingest_charge_batch
from rutile_chlor_acc.coke_normalize.service import load_schema_from_file, normalize_slot_batch
from rutile_chlor_acc.conv_bench.service import (
    audit_conversion_residuals,
    generate_synthetic_charges,
    run_fault_replay_suite,
    run_throughput_benchmark,
    verify_five_mode_parity,
)
from rutile_chlor_acc.sparger_watch.service import (
    evaluate_charge_batch,
    load_safety_rule_from_file,
    weights_map_from_report,
)
from rutile_chlor_acc.yield_advance.contracts import AdvanceConfig
from rutile_chlor_acc.yield_advance.service import (
    accumulate_microbatch_grads,
    apply_grad_buffer,
    build_initial_model,
)

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"


class TestConvBench(unittest.TestCase):
    def setUp(self) -> None:
        self.schema = load_schema_from_file(CONFIG_DIR / "feedstock_bounds.json")
        self.rule = load_safety_rule_from_file(CONFIG_DIR / "reactor_rules.json")
        self.base_ts = 1_745_000_000_000
        self.policy = WindowPolicy(
            window_start_ms=self.base_ts - 60_000,
            window_end_ms=self.base_ts + 2_000_000,
        )

    def test_synthetic_charge_generator_is_deterministic_with_edge_cases(self) -> None:
        a = generate_synthetic_charges(count=25, seed=1408, base_ts_ms=self.base_ts)
        b = generate_synthetic_charges(count=25, seed=1408, base_ts_ms=self.base_ts)
        self.assertEqual(a, b)
        self.assertTrue(any(item.is_padded for item in a))
        self.assertTrue(any(item.cl2_gauge_kpa == -999.0 for item in a))
        self.assertTrue(any((item.tio2_grade_pct or 0.0) >= 94.5 for item in a))

    def test_five_mode_parity_verifier_is_bit_exact_across_all_five_modes(self) -> None:
        charges = generate_synthetic_charges(count=36, seed=1408, base_ts_ms=self.base_ts)
        report = verify_five_mode_parity(
            charges,
            self.schema,
            self.rule,
            self.policy,
            slice_size=5,
            shard_count=4,
        )
        self.assertTrue(report.parity_passed)
        self.assertTrue(report.all_digests_identical)
        self.assertEqual(report.max_weight_diff, 0.0)
        self.assertEqual(report.max_bias_diff, 0.0)
        self.assertEqual(report.max_moment_mean_diff, 0.0)
        self.assertEqual(report.max_moment_var_diff, 0.0)
        self.assertEqual(len(report.modes), 5)

    def test_audit_conversion_residuals_records_rmse_reduction_after_step(self) -> None:
        charges = generate_synthetic_charges(count=30, seed=77, base_ts_ms=self.base_ts)
        slots, _ = ingest_charge_batch(charges, self.policy)
        normed, _ = normalize_slot_batch(slots, self.schema)
        health = evaluate_charge_batch(normed, self.rule)
        wmap = weights_map_from_report(health)

        pre_model = build_initial_model(self.schema.recipe_version, 6, initial_bias=0.88)
        buf = accumulate_microbatch_grads(pre_model, normed, None, wmap)
        rec = apply_grad_buffer(pre_model, buf, AdvanceConfig(learning_rate=0.1))
        audit = audit_conversion_residuals(pre_model, rec.updated_model, normed, wmap)
        self.assertGreater(audit.active_count, 20)
        self.assertLess(audit.post_rmse, audit.pre_rmse)
        self.assertLess(audit.rmse_delta, 0.0)

    def test_throughput_benchmark_reports_positive_metrics_and_parity(self) -> None:
        report = run_throughput_benchmark(
            num_charges=120,
            slice_size=12,
            schema=self.schema,
            rule=self.rule,
        )
        self.assertEqual(report.charges_processed, 120)
        self.assertGreater(report.throughput_charges_per_sec, 0.0)
        self.assertGreaterEqual(report.p95_ms, 0.0)
        self.assertGreater(report.peak_kb, 0.0)
        self.assertTrue(report.parity_passed)

    def test_fault_replay_suite_passes_all_five_scenarios(self) -> None:
        outcomes = run_fault_replay_suite(schema=self.schema, rule=self.rule)
        self.assertEqual(len(outcomes), 5)
        for item in outcomes:
            self.assertTrue(item.passed, f"Fault scenario failed: {item.scenario} -> {item.details}")

    def test_five_mode_parity_handles_single_charge_dataset(self) -> None:
        charges = generate_synthetic_charges(
            count=1, seed=11, base_ts_ms=self.base_ts, include_edge_cases=False
        )
        report = verify_five_mode_parity(charges, self.schema, self.rule, self.policy, slice_size=1)
        self.assertTrue(report.parity_passed)
        self.assertEqual(report.modes[0].active_count, 1)


if __name__ == "__main__":
    unittest.main()
