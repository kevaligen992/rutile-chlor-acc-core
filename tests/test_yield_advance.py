"""Unit tests for yield_advance version-locked gradient accumulation and clipping."""

from __future__ import annotations

import math
import random
import unittest

from rutile_chlor_acc.coke_normalize.contracts import NormalizedCharge
from rutile_chlor_acc.yield_advance.contracts import AdvanceConfig
from rutile_chlor_acc.yield_advance.service import (
    accumulate_microbatch_grads,
    apply_grad_buffer,
    build_empty_grad_buffer,
    build_initial_model,
    clip_gradient_vector,
    merge_grad_buffers,
)


def _charge(
    seq: int,
    feats: tuple[float, ...],
    conv: float,
    version: str = "rcp-2026.04-v1",
    active: bool = True,
) -> NormalizedCharge:
    key = f"CLF-01|CMP-Y|{1_745_000_000_000 + seq * 1000:015d}|{seq:08d}"
    return NormalizedCharge(
        canonical_key=key,
        sort_tuple=("CLF-01", "CMP-Y", 1_745_000_000_000 + seq * 1000, seq),
        furnace_id="CLF-01",
        recipe_version=version,
        active_mask=active,
        features=feats,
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


class TestYieldAdvance(unittest.TestCase):
    def test_single_microbatch_merged_and_sharded_produce_identical_weights(self) -> None:
        rng = random.Random(1408)
        items = [
            _charge(
                i,
                tuple(rng.uniform(-1.2, 1.2) for _ in range(6)),
                0.90 + rng.uniform(-0.03, 0.04),
            )
            for i in range(1, 19)
        ]
        model = build_initial_model("rcp-2026.04-v1", feature_dim=6)
        cfg = AdvanceConfig(learning_rate=0.05, l2_lambda=0.002, grad_clip_norm=2.5)

        rec_merged = apply_grad_buffer(model, accumulate_microbatch_grads(model, items), cfg)

        buf_single = build_empty_grad_buffer(model.recipe_version, 6)
        for item in items:
            buf_single = accumulate_microbatch_grads(model, [item], buf_single)
        rec_single = apply_grad_buffer(model, buf_single, cfg)

        buf_shards = [
            accumulate_microbatch_grads(model, items[i : i + 5]) for i in range(0, len(items), 5)
        ]
        rec_sharded = apply_grad_buffer(model, merge_grad_buffers(list(reversed(buf_shards))), cfg)

        self.assertEqual(rec_merged.updated_model.weights, rec_single.updated_model.weights)
        self.assertEqual(rec_merged.updated_model.weights, rec_sharded.updated_model.weights)
        self.assertEqual(rec_merged.updated_model.bias, rec_sharded.updated_model.bias)
        self.assertEqual(rec_merged.updated_model.model_digest, rec_single.updated_model.model_digest)

    def test_padded_slots_do_not_dilute_gradient_denominator(self) -> None:
        valid = [
            _charge(1, (0.5, -0.3, 0.2, 0.1, 0.4, -0.2), 0.94),
            _charge(2, (-0.4, 0.6, 0.1, -0.2, 0.3, 0.5), 0.89),
        ]
        padded = [
            _charge(10 + i, (9.9, 9.9, 9.9, 9.9, 9.9, 9.9), 0.10, active=False)
            for i in range(8)
        ]
        model = build_initial_model("rcp-2026.04-v1", feature_dim=6)
        rec_clean = apply_grad_buffer(model, accumulate_microbatch_grads(model, valid))
        rec_with_pad = apply_grad_buffer(model, accumulate_microbatch_grads(model, valid + padded))

        self.assertEqual(rec_clean.updated_model.weights, rec_with_pad.updated_model.weights)
        self.assertEqual(rec_clean.updated_model.bias, rec_with_pad.updated_model.bias)
        self.assertEqual(rec_with_pad.padded_skipped, 8)
        self.assertEqual(rec_with_pad.active_count, 2)

    def test_recipe_version_switch_auto_resets_stale_grad_buffer(self) -> None:
        v1_items = [_charge(1, (1.0, 0.0, 0.0, 0.0, 0.0, 0.0), 0.85, version="rcp-v1")]
        v2_items = [_charge(2, (0.0, 1.0, 0.0, 0.0, 0.0, 0.0), 0.95, version="rcp-v2")]
        model_v1 = build_initial_model("rcp-v1", feature_dim=6)

        buf = accumulate_microbatch_grads(model_v1, v1_items)
        buf = accumulate_microbatch_grads(model_v1, v2_items, buf)
        self.assertEqual(buf.recipe_version, "rcp-v2")
        self.assertEqual(len(buf.reset_events), 1)
        self.assertEqual(buf.reset_events[0].discarded_active_count, 1)
        self.assertEqual(buf.active_count, 1)
        self.assertEqual(buf.grad_w_fp[0], 0)
        self.assertNotEqual(buf.grad_w_fp[1], 0)

    def test_clip_gradient_vector_handles_extreme_1e120_gradients_without_overflow(self) -> None:
        cw, cb, raw_norm, clipped_norm, clipped = clip_gradient_vector(
            [3e120, 4e120, 0.0, 0.0, 0.0, 0.0],
            0.0,
            max_norm=2.5,
        )
        self.assertTrue(clipped)
        self.assertTrue(math.isfinite(raw_norm))
        self.assertAlmostEqual(clipped_norm, 2.5, places=9)
        self.assertAlmostEqual(cw[0], 1.5, places=9)
        self.assertAlmostEqual(cw[1], 2.0, places=9)
        self.assertEqual(cb, 0.0)

    def test_all_blocked_or_empty_buffer_leaves_model_unchanged(self) -> None:
        items = [_charge(1, (0.5, 0.5, 0.5, 0.5, 0.5, 0.5), 0.94)]
        model = build_initial_model("rcp-2026.04-v1", feature_dim=6)
        buf = accumulate_microbatch_grads(model, items, weights_by_key={items[0].canonical_key: 0.0})
        rec = apply_grad_buffer(model, buf)
        self.assertFalse(rec.applied)
        self.assertEqual(rec.blocked_skipped, 1)
        self.assertEqual(rec.updated_model.step_index, 0)
        self.assertEqual(rec.updated_model.weights, model.weights)

    def test_merge_grad_buffers_rejects_cross_version_merge(self) -> None:
        b1 = build_empty_grad_buffer("rcp-v1", 6)
        b2 = build_empty_grad_buffer("rcp-v2", 6)
        with self.assertRaises(ValueError):
            merge_grad_buffers([b1, b2])

    def test_gradient_step_reduces_weighted_mse_loss_on_linear_trend(self) -> None:
        items = [
            _charge(1, (1.0, 0.0, 0.0, 0.0, 0.0, 0.0), 0.945),
            _charge(2, (-1.0, 0.0, 0.0, 0.0, 0.0, 0.0), 0.885),
            _charge(3, (0.5, 0.0, 0.0, 0.0, 0.0, 0.0), 0.930),
        ]
        model = build_initial_model("rcp-2026.04-v1", feature_dim=6, initial_bias=0.915)
        cfg = AdvanceConfig(learning_rate=0.2, l2_lambda=0.0, grad_clip_norm=5.0)
        r1 = apply_grad_buffer(model, accumulate_microbatch_grads(model, items), cfg)
        r2 = apply_grad_buffer(r1.updated_model, accumulate_microbatch_grads(r1.updated_model, items), cfg)
        self.assertLess(r2.mean_loss, r1.mean_loss)
        self.assertGreater(r1.updated_model.weights[0], 0.0)


if __name__ == "__main__":
    unittest.main()
