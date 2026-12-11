"""Unit tests for coke_normalize versioned scaling, sentinel isolation, and extreme guards."""

from __future__ import annotations

import math
from pathlib import Path
import unittest

from rutile_chlor_acc.chlor_charge.contracts import ChlorinatorCharge, WindowPolicy
from rutile_chlor_acc.chlor_charge.service import ingest_charge_batch
from rutile_chlor_acc.coke_normalize.contracts import FeatureAxisProfile
from rutile_chlor_acc.coke_normalize.service import (
    fit_versioned_schema,
    load_schema_from_file,
    normalize_charge_slot,
    normalize_slot_batch,
    safe_l2_norm,
    safe_scale_deviation,
)

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "feedstock_bounds.json"


def _make_charge(seq: int, **overrides: object) -> ChlorinatorCharge:
    data = dict(
        furnace_id="CLF-01",
        campaign_id="CMP-N",
        cycle_ts_ms=1_745_000_010_000 + seq * 1000,
        charge_seq=seq,
        ore_kg=1000.0,
        coke_kg=245.0,
        cl2_gauge_kpa=118.0,
        bed_temp_c=965.0,
        o2_cl2_ratio=0.068,
        tio2_grade_pct=92.4,
        chlorine_vel_mps=0.34,
        sparger_dp_kpa=24.0,
        ticl4_conversion=0.915,
    )
    data.update(overrides)
    return ChlorinatorCharge(**data)


class TestCokeNormalize(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = WindowPolicy(
            window_start_ms=1_745_000_000_000,
            window_end_ms=1_745_000_500_000,
        )
        self.schema = load_schema_from_file(CONFIG_PATH)

    def test_load_schema_from_config_preserves_version_and_six_channels(self) -> None:
        self.assertEqual(self.schema.recipe_version, "rcp-2026.04-v1")
        self.assertEqual(len(self.schema.feature_order), 6)
        self.assertAlmostEqual(self.schema.axis("bed_temp_c").mean, 965.0)

    def test_missing_sentinels_and_non_finite_values_are_isolated(self) -> None:
        charges = [
            _make_charge(1, cl2_gauge_kpa=-999.0, bed_temp_c=None),
            _make_charge(2, o2_cl2_ratio=float("nan"), chlorine_vel_mps=float("inf")),
            _make_charge(3, tio2_grade_pct=-9999.0),
        ]
        slots, _ = ingest_charge_batch(charges, self.policy)
        normed, audit = normalize_slot_batch(slots, self.schema)
        self.assertEqual(audit.sentinel_channels_isolated, 5)
        for item in normed:
            for val, is_miss in zip(item.features, item.missing_flags):
                self.assertTrue(math.isfinite(val))
                if is_miss:
                    self.assertEqual(val, 0.0)

    def test_fit_versioned_schema_excludes_sentinels_from_statistics(self) -> None:
        charges = [
            _make_charge(1, cl2_gauge_kpa=100.0),
            _make_charge(2, cl2_gauge_kpa=120.0),
            _make_charge(3, cl2_gauge_kpa=-999.0),
            _make_charge(4, cl2_gauge_kpa=None),
        ]
        slots, _ = ingest_charge_batch(charges, self.policy)
        fitted = fit_versioned_schema(slots, "rcp-fitted-v2")
        axis = fitted.axis("cl2_gauge_kpa")
        self.assertAlmostEqual(axis.mean, 110.0, places=9)
        self.assertAlmostEqual(axis.std, 10.0, places=9)

    def test_zero_variance_column_never_divides_by_zero(self) -> None:
        charges = [_make_charge(i, bed_temp_c=960.0) for i in range(1, 6)]
        slots, _ = ingest_charge_batch(charges, self.policy)
        fitted = fit_versioned_schema(slots, "rcp-const-v1")
        self.assertTrue(fitted.axis("bed_temp_c").zero_variance)
        normed, audit = normalize_slot_batch(slots, fitted)
        self.assertIn("bed_temp_c", audit.zero_variance_axes)
        bed_idx = fitted.feature_order.index("bed_temp_c")
        for item in normed:
            self.assertEqual(item.features[bed_idx], 0.0)

    def test_extreme_1e120_and_1e_minus_120_scaling_without_overflow_or_underflow(self) -> None:
        big_axis = FeatureAxisProfile(name="cl2_gauge_kpa", mean=118.0, std=24.0, clip_z=6.0)
        z_big, extreme_big = safe_scale_deviation(1e120, big_axis)
        self.assertTrue(extreme_big)
        self.assertTrue(math.isfinite(z_big))
        self.assertGreater(z_big, 0.0)
        self.assertLessEqual(abs(z_big), 6.0)

        tiny_axis = FeatureAxisProfile(name="trace", mean=1e-120, std=2e-120, clip_z=6.0)
        z_tiny, extreme_tiny = safe_scale_deviation(5e-120, tiny_axis, zero_var_eps=0.0)
        self.assertTrue(extreme_tiny)
        self.assertAlmostEqual(z_tiny, 2.0, places=9)

    def test_safe_l2_norm_handles_1e120_and_1e_minus_120_vectors(self) -> None:
        norm_big = safe_l2_norm([3e120, 4e120])
        self.assertTrue(math.isfinite(norm_big))
        self.assertAlmostEqual(norm_big / 1e120, 5.0, places=9)

        norm_tiny = safe_l2_norm([3e-120, 4e-120])
        self.assertGreater(norm_tiny, 0.0)
        self.assertAlmostEqual(norm_tiny / 1e-120, 5.0, places=9)

    def test_normalize_charge_slot_flags_extreme_reading_end_to_end(self) -> None:
        extreme_charge = _make_charge(9, cl2_gauge_kpa=1e120)
        slots, _ = ingest_charge_batch([extreme_charge], self.policy)
        norm = normalize_charge_slot(slots[0], self.schema)
        self.assertEqual(norm.extreme_count(), 1)
        self.assertTrue(all(math.isfinite(v) for v in norm.features))


if __name__ == "__main__":
    unittest.main()
