"""Unit tests for reactor_fold fixed-point integer accumulation and shifted-anchor moments."""

from __future__ import annotations

import random
import unittest

from rutile_chlor_acc.coke_normalize.contracts import NormalizedCharge
from rutile_chlor_acc.reactor_fold.contracts import AnchorMomentChannel
from rutile_chlor_acc.reactor_fold.service import (
    accumulate_channel_scalar,
    finalize_channel_stats,
    fold_normalized_charges,
    fold_scalar_series,
    from_fixed_point,
    merge_moment_channels,
    merge_shard_states,
    shift_moment_channel,
    to_fixed_point,
)


def _norm_charge(seq: int, vals: tuple[float, ...], conv: float, active: bool = True) -> NormalizedCharge:
    furnace = f"CLF-0{(seq % 3) + 1}"
    key = f"{furnace}|CMP-F|{1_745_000_000_000 + seq * 1000:015d}|{seq:08d}"
    return NormalizedCharge(
        canonical_key=key,
        sort_tuple=(furnace, "CMP-F", 1_745_000_000_000 + seq * 1000, seq),
        furnace_id=furnace,
        recipe_version="rcp-2026.04-v1",
        active_mask=active,
        features=vals,
        missing_flags=(False,) * 6,
        extreme_flags=(False,) * 6,
        target_conversion=conv,
        raw_tio2_grade_pct=92.5,
        raw_coke_ratio=0.245,
        raw_bed_temp_c=965.0,
        raw_sparger_dp_kpa=24.0,
        raw_cl2_gauge_kpa=118.0,
        raw_cl2_vel_mps=0.34,
    )


class TestReactorFold(unittest.TestCase):
    def test_fixed_point_roundtrip_and_non_finite_rejection(self) -> None:
        fp = to_fixed_point(0.918273645123456)
        decoded = from_fixed_point(fp)
        self.assertAlmostEqual(decoded, 0.918273645123456, places=14)
        with self.assertRaises(ValueError):
            to_fixed_point(float("nan"))

    def test_large_offset_1e9_plus_delta_avoids_catastrophic_cancellation(self) -> None:
        deltas = [1.0, 2.0, 3.0, 4.0, 5.0]
        shifted = [1e9 + d for d in deltas]
        _, stats_shifted = fold_scalar_series(shifted)
        _, stats_plain = fold_scalar_series(deltas)
        self.assertEqual(stats_shifted.variance, 2.0)
        self.assertEqual(stats_shifted.variance, stats_plain.variance)
        self.assertAlmostEqual(stats_shifted.mean - 1e9, 3.0, places=12)

        fine_shifted = [1e9 + d for d in (1e-4, 2e-4, 3e-4, 4e-4, 5e-4)]
        _, fine_stats = fold_scalar_series(fine_shifted)
        self.assertGreater(fine_stats.variance, 0.0)
        self.assertAlmostEqual(fine_stats.variance, 2e-8, places=10)

    def test_shift_moment_channel_is_algebraically_lossless(self) -> None:
        ch = AnchorMomentChannel()
        for val, w in ((10.25, 1.0), (10.75, 0.5), (11.5, 1.5)):
            ch = accumulate_channel_scalar(ch, val, w)
        before = finalize_channel_stats(ch)
        reanchored = shift_moment_channel(ch, to_fixed_point(8.0))
        after = finalize_channel_stats(reanchored)
        self.assertEqual(before.mean, after.mean)
        self.assertEqual(before.variance, after.variance)

    def test_channel_merge_is_strictly_commutative_and_associative(self) -> None:
        vals = [1e9 + i * 1.37e-4 for i in range(1, 25)]
        c_all, _ = fold_scalar_series(vals)
        c_a, _ = fold_scalar_series(vals[:7])
        c_b, _ = fold_scalar_series(vals[7:16])
        c_c, _ = fold_scalar_series(vals[16:])

        left_assoc = merge_moment_channels(merge_moment_channels(c_a, c_b), c_c)
        right_assoc = merge_moment_channels(c_a, merge_moment_channels(c_b, c_c))
        reversed_merge = merge_moment_channels(merge_moment_channels(c_c, c_b), c_a)

        self.assertEqual(c_all, left_assoc)
        self.assertEqual(c_all, right_assoc)
        self.assertEqual(c_all, reversed_merge)

    def test_five_way_shard_and_shuffle_fold_produces_identical_digest(self) -> None:
        rng = random.Random(42)
        items = [
            _norm_charge(
                i,
                tuple(rng.uniform(-1.5, 1.5) for _ in range(6)),
                0.89 + rng.uniform(0.0, 0.06),
                active=(i % 5 != 0),
            )
            for i in range(1, 31)
        ]
        merged_full = merge_shard_states([fold_normalized_charges(items, shard_id="all")])

        shuffled = list(items)
        rng.shuffle(shuffled)
        merged_shuf = merge_shard_states([fold_normalized_charges(shuffled, shard_id="shuf")])

        shards = [
            fold_normalized_charges(items[i : i + 6], shard_id=f"s-{i}")
            for i in range(0, len(items), 6)
        ]
        merged_rev_shards = merge_shard_states(list(reversed(shards)))

        self.assertEqual(merged_full.merged_state.state_digest, merged_shuf.merged_state.state_digest)
        self.assertEqual(merged_full.merged_state.state_digest, merged_rev_shards.merged_state.state_digest)
        self.assertEqual(merged_full.target_stats.mean, merged_rev_shards.target_stats.mean)
        self.assertEqual(merged_full.target_stats.variance, merged_rev_shards.target_stats.variance)
        self.assertEqual(merged_full.merged_state.padded_skipped, 6)

    def test_zero_weight_entries_excluded_from_moment_denominator(self) -> None:
        items = [
            _norm_charge(1, (1.0, 0.0, 0.0, 0.0, 0.0, 0.0), 0.90),
            _norm_charge(2, (5.0, 0.0, 0.0, 0.0, 0.0, 0.0), 0.50),
        ]
        weights = {items[0].canonical_key: 1.0, items[1].canonical_key: 0.0}
        state = fold_normalized_charges(items, weights_by_key=weights)
        env = merge_shard_states([state])
        self.assertEqual(env.merged_state.active_count, 1)
        self.assertAlmostEqual(env.target_stats.mean, 0.90, places=12)

    def test_merge_rejects_mismatched_recipe_versions(self) -> None:
        s1 = fold_normalized_charges([], shard_id="a", recipe_version="rcp-v1")
        s2 = fold_normalized_charges([], shard_id="b", recipe_version="rcp-v2")
        with self.assertRaises(ValueError):
            merge_shard_states([s1, s2])


if __name__ == "__main__":
    unittest.main()
