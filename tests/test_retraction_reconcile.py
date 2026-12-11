"""Pipeline-level tests for frozen-rule retraction, idempotency binding, and reconciliation."""

from __future__ import annotations

import copy
import unittest

from rutile_chlor_acc.pipeline import ChlorinatorPipeline, PipelineConfig
from rutile_chlor_acc.titania_repo.contracts import IdempotencyConflict


def _charges(count: int, seed: int, start_seq: int) -> list[dict]:
    from rutile_chlor_acc.conv_bench.service import generate_synthetic_charges

    out = []
    for idx, item in enumerate(generate_synthetic_charges(count=count, seed=seed, include_edge_cases=True)):
        out.append(
            {
                "furnace_id": item.furnace_id,
                "campaign_id": item.campaign_id,
                "cycle_ts_ms": item.cycle_ts_ms + start_seq * 1000,
                "charge_seq": start_seq + idx,
                "ore_kg": item.ore_kg,
                "coke_kg": item.coke_kg,
                "cl2_gauge_kpa": item.cl2_gauge_kpa,
                "bed_temp_c": item.bed_temp_c,
                "o2_cl2_ratio": item.o2_cl2_ratio,
                "tio2_grade_pct": item.tio2_grade_pct,
                "chlorine_vel_mps": item.chlorine_vel_mps,
                "sparger_dp_kpa": item.sparger_dp_kpa,
                "ticl4_conversion": item.ticl4_conversion,
                "recipe_version": item.recipe_version,
                "is_padded": item.is_padded,
                "prev_bed_temp_c": item.prev_bed_temp_c,
            }
        )
    return out


class TestRetractionCaliber(unittest.TestCase):
    def setUp(self) -> None:
        self.pipe = ChlorinatorPipeline(PipelineConfig(db_path=":memory:"))
        self.faulty = _charges(8, seed=101, start_seq=1)
        self.good1 = _charges(8, seed=202, start_seq=20)
        self.good2 = _charges(8, seed=303, start_seq=40)

    def tearDown(self) -> None:
        self.pipe.close()

    def test_retraction_reproduces_state_as_if_faulty_shard_never_arrived(self) -> None:
        self.pipe.align_charge_dicts(self.faulty, idempotency_key="k-f", shard_id="shard-f")
        self.pipe.align_charge_dicts(self.good1, idempotency_key="k-g1", shard_id="shard-g1")
        self.pipe.align_charge_dicts(self.good2, idempotency_key="k-g2", shard_id="shard-g2")

        reference = ChlorinatorPipeline(PipelineConfig(db_path=":memory:"))
        try:
            reference.align_charge_dicts(self.good1, idempotency_key="k-g1", shard_id="shard-g1")
            reference.align_charge_dicts(self.good2, idempotency_key="k-g2", shard_id="shard-g2")
            ref_ckpt = reference.repository.latest_checkpoint(self.pipe._default_version)

            receipt = self.pipe.retract_shard("shard-f")
            post = self.pipe.repository.latest_checkpoint(self.pipe._default_version)

            self.assertEqual(receipt["replayed_shards"], ["shard-g1", "shard-g2"])
            self.assertEqual(post.weights, ref_ckpt.weights)
            self.assertEqual(post.bias, ref_ckpt.bias)
            self.assertEqual(post.total_weight, ref_ckpt.total_weight)
            self.assertEqual(post.active_count, ref_ckpt.active_count)

            # Fold digest caliber: a single-pass fold over all surviving charges must equal the
            # rollback's whole-ledger merged fold digest (exact integer moments, grouping-free).
            from rutile_chlor_acc.chlor_charge.service import ingest_charge_batch, parse_charge_dict
            from rutile_chlor_acc.coke_normalize.service import normalize_slot_batch
            from rutile_chlor_acc.reactor_fold.service import fold_normalized_charges
            from rutile_chlor_acc.sparger_watch.service import (
                evaluate_charge_batch, weights_map_from_report,
            )

            version = self.pipe._default_version
            parsed = [parse_charge_dict(it, version) for it in (self.good1 + self.good2)]
            policy = self.pipe._infer_window_policy(parsed, None, None)
            norm, _ = normalize_slot_batch(ingest_charge_batch(parsed, policy)[0], self.pipe._schema)
            wmap = weights_map_from_report(evaluate_charge_batch(norm, self.pipe._safety_rule))
            expected = fold_normalized_charges(norm, "caliber", version, wmap)
            self.assertEqual(post.fold_digest, expected.state_digest)
        finally:
            reference.close()

    def test_retraction_result_is_independent_of_faulty_shard_position(self) -> None:
        # Faulty shard first.
        first = ChlorinatorPipeline(PipelineConfig(db_path=":memory:"))
        first.align_charge_dicts(self.faulty, idempotency_key="f", shard_id="shard-f")
        first.align_charge_dicts(self.good1, idempotency_key="g1", shard_id="shard-g1")
        first.align_charge_dicts(self.good2, idempotency_key="g2", shard_id="shard-g2")
        rollback_first = first.retract_shard("shard-f")["checkpoint"]

        # Faulty shard in the middle; same surviving set {g1, g2}.
        middle = ChlorinatorPipeline(PipelineConfig(db_path=":memory:"))
        middle.align_charge_dicts(self.good1, idempotency_key="g1", shard_id="shard-g1")
        middle.align_charge_dicts(self.faulty, idempotency_key="f", shard_id="shard-f")
        middle.align_charge_dicts(self.good2, idempotency_key="g2", shard_id="shard-g2")
        rollback_middle = middle.retract_shard("shard-f")["checkpoint"]

        self.assertEqual(rollback_first["weights"], rollback_middle["weights"])
        self.assertEqual(rollback_first["bias"], rollback_middle["bias"])
        self.assertEqual(rollback_first["fold_digest"], rollback_middle["fold_digest"])
        first.close()
        middle.close()


class TestFrozenRuleReplay(unittest.TestCase):
    def test_rule_swap_before_retract_does_not_change_unrelated_shards(self) -> None:
        pipe = ChlorinatorPipeline(PipelineConfig(db_path=":memory:"))
        try:
            s1 = _charges(10, seed=404, start_seq=1)
            s2 = _charges(10, seed=505, start_seq=30)
            r1 = pipe.align_charge_dicts(s1, idempotency_key="b1", shard_id="b-shard-1")
            pipe.align_charge_dicts(s2, idempotency_key="b2", shard_id="b-shard-2")

            entry = pipe.repository.get_ledger_entry("b-shard-1")
            self.assertEqual(entry.rule_revision, r1["sparger_health"]["rule_revision"])
            self.assertTrue(entry.frozen_decisions)

            pipe.update_safety_rules({"max_sparger_dp_kpa": 30.0, "rule_revision": "rule-v2-tight"})
            receipt = pipe.retract_shard("b-shard-1")
            post = pipe.repository.latest_checkpoint(pipe._default_version)

            solo = ChlorinatorPipeline(PipelineConfig(db_path=":memory:"))
            try:
                solo.align_charge_dicts(s2, idempotency_key="b2", shard_id="b-shard-2")
                solo_ckpt = solo.repository.latest_checkpoint(pipe._default_version)
            finally:
                solo.close()

            # Unrelated surviving shard keeps its original-caliber result despite the rule swap.
            self.assertEqual(post.weights, solo_ckpt.weights)
            self.assertEqual(post.fold_digest, solo_ckpt.fold_digest)
            self.assertEqual(receipt["rule_revision"], r1["sparger_health"]["rule_revision"])
        finally:
            pipe.close()

    def test_historical_verdict_remains_queryable_after_rule_change(self) -> None:
        pipe = ChlorinatorPipeline(PipelineConfig(db_path=":memory:"))
        try:
            pipe.align_charge_dicts(_charges(8, seed=11, start_seq=1), idempotency_key="h", shard_id="h-shard")
            before = [d.as_dict() for d in pipe.repository.get_ledger_entry("h-shard").frozen_decisions]
            pipe.update_safety_rules({"max_sparger_dp_kpa": 22.0, "rule_revision": "rule-v3"})
            after = [d.as_dict() for d in pipe.repository.get_ledger_entry("h-shard").frozen_decisions]
            self.assertEqual(before, after)
            self.assertEqual(pipe.repository.get_ledger_entry("h-shard").rule_revision, "rule-v1")
        finally:
            pipe.close()


class TestIdempotencyPayloadBinding(unittest.TestCase):
    def test_corrected_feed_under_same_request_number_is_rejected(self) -> None:
        pipe = ChlorinatorPipeline(PipelineConfig(db_path=":memory:"))
        try:
            payload = _charges(6, seed=606, start_seq=1)
            first = pipe.align_charge_dicts(payload, idempotency_key="idem-fixed", shard_id="shard-c")
            corrected = copy.deepcopy(payload)
            corrected[0]["bed_temp_c"] = 900.0

            with self.assertRaises(IdempotencyConflict) as ctx:
                pipe.align_charge_dicts(corrected, idempotency_key="idem-fixed", shard_id="shard-c")
            self.assertEqual(ctx.exception.idempotency_key, "idem-fixed")
            self.assertEqual(ctx.exception.stored_shard_id, "shard-c")

            # No extra checkpoint was written by the rejected retry.
            checkpoints = pipe.list_checkpoints(pipe._default_version)
            self.assertEqual(len(checkpoints), 1)

            replay = pipe.align_charge_dicts(payload, idempotency_key="idem-fixed", shard_id="shard-c")
            self.assertTrue(replay["idempotent_replay"])
            self.assertEqual(
                replay["checkpoint"]["checkpoint_id"], first["checkpoint"]["checkpoint_id"]
            )
        finally:
            pipe.close()


class TestHistoricalReconciliation(unittest.TestCase):
    def test_current_rule_readjudicates_history_without_mutating_ledger(self) -> None:
        pipe = ChlorinatorPipeline(PipelineConfig(db_path=":memory:"))
        try:
            pipe.align_charge_dicts(_charges(12, seed=707, start_seq=1), idempotency_key="d1", shard_id="d-shard-1")
            frozen_before = [
                d.as_dict() for d in pipe.repository.get_ledger_entry("d-shard-1").frozen_decisions
            ]
            pipe.update_safety_rules({"max_sparger_dp_kpa": 20.0, "rule_revision": "rule-v3-catch"})

            report = pipe.reconcile_historical_adjudications(shard_ids=["d-shard-1"])
            self.assertEqual(report["current_rule_revision"], "rule-v3-catch")
            self.assertEqual(report["scope_shard_ids"], ["d-shard-1"])
            self.assertGreaterEqual(report["newly_caught"], 1)
            self.assertTrue(all(d["included"] and d["changed"] for d in report["included_decisions"]))
            self.assertEqual(
                report["unchanged"] + report["newly_caught"], report["evaluated"]
            )

            # Old ledger untouched: historical verdicts stay exactly as decided at commit time.
            frozen_after = [
                d.as_dict() for d in pipe.repository.get_ledger_entry("d-shard-1").frozen_decisions
            ]
            self.assertEqual(frozen_before, frozen_after)
        finally:
            pipe.close()

    def test_reconciliation_scoped_to_requested_shards(self) -> None:
        pipe = ChlorinatorPipeline(PipelineConfig(db_path=":memory:"))
        try:
            pipe.align_charge_dicts(_charges(6, seed=1, start_seq=1), idempotency_key="x1", shard_id="x-1")
            pipe.align_charge_dicts(_charges(6, seed=2, start_seq=20), idempotency_key="x2", shard_id="x-2")
            report = pipe.reconcile_historical_adjudications(shard_ids=["x-1"])
            self.assertEqual(report["scope_shard_ids"], ["x-1"])
        finally:
            pipe.close()


if __name__ == "__main__":
    unittest.main()
