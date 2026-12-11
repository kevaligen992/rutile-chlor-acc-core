"""Unit tests for chlor_charge intake, window clipping, hopper masking, and canonical slicing."""

from __future__ import annotations

import unittest

from rutile_chlor_acc.chlor_charge.contracts import ChlorinatorCharge, WindowPolicy
from rutile_chlor_acc.chlor_charge.service import (
    build_canonical_key,
    classify_slot,
    ingest_charge_batch,
    parse_charge_dict,
    partition_furnace_shards,
    slice_canonical_microbatches,
)


def _sample_charge(**overrides: object) -> ChlorinatorCharge:
    base = dict(
        furnace_id="CLF-01",
        campaign_id="CMP-2026A",
        cycle_ts_ms=1_745_000_050_000,
        charge_seq=1,
        ore_kg=1200.0,
        coke_kg=294.0,
        cl2_gauge_kpa=118.0,
        bed_temp_c=965.0,
        o2_cl2_ratio=0.068,
        tio2_grade_pct=92.5,
        chlorine_vel_mps=0.34,
        sparger_dp_kpa=24.0,
        ticl4_conversion=0.918,
    )
    base.update(overrides)
    return ChlorinatorCharge(**base)


class TestChlorCharge(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = WindowPolicy(
            window_start_ms=1_745_000_000_000,
            window_end_ms=1_745_000_600_000,
            late_grace_ms=60_000,
        )

    def test_canonical_key_normalizes_furnace_and_orders_deterministically(self) -> None:
        c1 = _sample_charge(furnace_id="clf-02", charge_seq=2)
        c2 = _sample_charge(furnace_id="CLF-01", charge_seq=10)
        k1, t1 = build_canonical_key(c1)
        k2, t2 = build_canonical_key(c2)
        self.assertTrue(k1.startswith("CLF-02|CMP-2026A|"))
        self.assertLess(t2, t1)

    def test_window_clipping_respects_half_open_bounds_and_late_grace(self) -> None:
        on_start = _sample_charge(cycle_ts_ms=self.policy.window_start_ms, charge_seq=1)
        on_end = _sample_charge(cycle_ts_ms=self.policy.window_end_ms, charge_seq=2)
        late = _sample_charge(cycle_ts_ms=self.policy.window_start_ms - 10_000, charge_seq=3)
        too_old = _sample_charge(cycle_ts_ms=self.policy.window_start_ms - 120_000, charge_seq=4)

        slots, summary = ingest_charge_batch([on_start, on_end, late, too_old], self.policy)
        self.assertEqual(summary.active_kept, 1)
        self.assertEqual(summary.late_arrivals_flagged, 1)
        self.assertEqual(summary.outside_window_dropped, 3)
        self.assertEqual(len(slots), 1)
        self.assertEqual(slots[0].charge.charge_seq, 1)

    def test_padded_and_empty_hopper_slots_receive_inactive_mask(self) -> None:
        valid = _sample_charge(charge_seq=1)
        padded = _sample_charge(charge_seq=2, is_padded=True)
        empty_ore = _sample_charge(charge_seq=3, ore_kg=0.0)
        empty_coke = _sample_charge(charge_seq=4, coke_kg=-5.0)
        missing_target = _sample_charge(charge_seq=5, ticl4_conversion=None)

        slots, summary = ingest_charge_batch(
            [valid, padded, empty_ore, empty_coke, missing_target],
            self.policy,
        )
        self.assertEqual(summary.active_kept, 1)
        self.assertEqual(summary.padded_masked, 4)
        reasons = {s.charge.charge_seq: s.mask_reason for s in slots}
        self.assertEqual(reasons[1], "active")
        self.assertEqual(reasons[2], "padded_slot")
        self.assertEqual(reasons[3], "empty_ore_hopper")
        self.assertEqual(reasons[4], "empty_coke_hopper")
        self.assertEqual(reasons[5], "missing_conversion_target")

    def test_duplicate_canonical_keys_are_dropped_cleanly(self) -> None:
        c1 = _sample_charge(charge_seq=7, ticl4_conversion=0.91)
        c1_dup = _sample_charge(charge_seq=7, ticl4_conversion=0.93)
        slots, summary = ingest_charge_batch([c1, c1_dup], self.policy)
        self.assertEqual(len(slots), 1)
        self.assertEqual(summary.duplicates_dropped, 1)
        self.assertEqual(slots[0].charge.ticl4_conversion, 0.91)

    def test_slice_canonical_microbatches_tracks_active_and_padded_counts(self) -> None:
        items = [
            _sample_charge(charge_seq=i, is_padded=(i % 3 == 0))
            for i in range(1, 10)
        ]
        slots, _ = ingest_charge_batch(list(reversed(items)), self.policy)
        slices = slice_canonical_microbatches(slots, slice_size=4, shard_id="clf-grp")
        self.assertEqual(len(slices), 3)
        self.assertEqual(sum(s.active_count for s in slices), 6)
        self.assertEqual(sum(s.padded_count for s in slices), 3)
        seqs = [slot.charge.charge_seq for sl in slices for slot in sl.slots]
        self.assertEqual(seqs, list(range(1, 10)))

    def test_partition_furnace_shards_is_order_independent_and_honors_hint(self) -> None:
        items = [
            _sample_charge(charge_seq=1, shard_hint="furnace-north"),
            _sample_charge(charge_seq=2),
            _sample_charge(charge_seq=3),
            _sample_charge(charge_seq=4),
        ]
        s_fwd, _ = ingest_charge_batch(items, self.policy)
        s_rev, _ = ingest_charge_batch(list(reversed(items)), self.policy)
        p_fwd = partition_furnace_shards(s_fwd, shard_count=3)
        p_rev = partition_furnace_shards(s_rev, shard_count=3)
        self.assertIn("furnace-north", p_fwd)
        self.assertEqual(
            {k: [x.canonical_key for x in v] for k, v in p_fwd.items()},
            {k: [x.canonical_key for x in v] for k, v in p_rev.items()},
        )

    def test_parse_charge_dict_and_classify_invalid_window_policy(self) -> None:
        parsed = parse_charge_dict(
            {
                "furnace_id": "clf-09",
                "cycle_ts_ms": 1_745_000_100_000,
                "charge_seq": 42,
                "ore_kg": "1100.5",
                "coke_kg": "275.0",
                "cl2_gauge_kpa": None,
                "ticl4_conversion": 0.92,
            }
        )
        slot = classify_slot(parsed, self.policy)
        self.assertTrue(slot.active_mask)
        self.assertIsNone(parsed.cl2_gauge_kpa)
        with self.assertRaises(ValueError):
            WindowPolicy(window_start_ms=500, window_end_ms=500).validate()


if __name__ == "__main__":
    unittest.main()
