"""Unit tests for titania_repo SQLite WAL storage, idempotency, locking, and rollback."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from rutile_chlor_acc.titania_repo.contracts import IdempotencyConflict, OptimisticLockConflict
from rutile_chlor_acc.titania_repo.service import TitaniaRepository
from rutile_chlor_acc.yield_advance.contracts import AdvanceReceipt
from rutile_chlor_acc.yield_advance.service import build_initial_model


def _fake_receipt(version: str, step: int, bias: float, weight_0: float) -> AdvanceReceipt:
    model = build_initial_model(
        recipe_version=version,
        feature_dim=6,
        initial_bias=bias,
        initial_weights=(weight_0, 0.0, 0.0, 0.0, 0.0, 0.0),
    )
    stepped = type(model)(
        recipe_version=model.recipe_version,
        weights=model.weights,
        bias=model.bias,
        step_index=step,
        model_digest=f"dig-{version}-s{step}-{weight_0:.4f}",
    )
    return AdvanceReceipt(
        updated_model=stepped,
        applied=True,
        active_count=12,
        padded_skipped=1,
        blocked_skipped=0,
        total_weight=12.0,
        mean_loss=0.0004,
        raw_grad_norm=0.12,
        clipped_grad_norm=0.12,
        was_clipped=False,
        mean_grad_weights=(0.01, 0.0, 0.0, 0.0, 0.0, 0.0),
        mean_grad_bias=0.002,
    )


class TestTitaniaRepo(unittest.TestCase):
    def test_file_backed_sqlite_enables_wal_journal_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "chlor_state.sqlite3"
            repo = TitaniaRepository(db_file)
            try:
                self.assertEqual(repo.journal_mode(), "wal")
            finally:
                repo.close()

    def test_idempotent_commit_returns_original_checkpoint_without_double_write(self) -> None:
        repo = TitaniaRepository(":memory:")
        try:
            r1 = _fake_receipt("rcp-v1", step=1, bias=0.916, weight_0=0.02)
            first = repo.commit_checkpoint_atomic("idem-001", "shard-001", 0, r1, "fold-a", {"k": 1})
            replay = repo.commit_checkpoint_atomic("idem-001", "shard-001", 0, r1, "fold-a", {"k": 1})

            self.assertFalse(first.idempotent_replay)
            self.assertTrue(replay.idempotent_replay)
            self.assertEqual(first.checkpoint.checkpoint_id, replay.checkpoint.checkpoint_id)
            self.assertEqual(len(repo.list_checkpoints("rcp-v1")), 1)
        finally:
            repo.close()

    def test_same_idempotency_key_with_different_payload_raises_conflict(self) -> None:
        repo = TitaniaRepository(":memory:")
        try:
            r1 = _fake_receipt("rcp-v1", step=1, bias=0.916, weight_0=0.02)
            repo.commit_checkpoint_atomic("idem-bound", "shard-001", 0, r1, "fold-a", {"k": 1})
            with self.assertRaises(IdempotencyConflict) as ctx:
                repo.commit_checkpoint_atomic("idem-bound", "shard-001", 0, r1, "fold-a", {"k": 2})
            self.assertEqual(ctx.exception.stored_shard_id, "shard-001")
            # Only the original checkpoint exists; the conflicting retry wrote nothing.
            self.assertEqual(len(repo.list_checkpoints("rcp-v1")), 1)
        finally:
            repo.close()

    def test_commit_freezes_rule_revision_and_decisions_in_ledger(self) -> None:
        repo = TitaniaRepository(":memory:")
        try:
            from rutile_chlor_acc.titania_repo.contracts import AdjudicationRecord

            r1 = _fake_receipt("rcp-v1", step=1, bias=0.916, weight_0=0.02)
            frozen = (
                AdjudicationRecord("CLF-01|C|00001|00000001", "CLF-01", "blocked_fault", 0.0,
                                   ("sparger_severe_blockage",), "rule-v1"),
            )
            repo.commit_checkpoint_atomic(
                "idem-frz", "shard-frz", 0, r1, "fold-a", {"k": 1},
                rule_revision="rule-v1", frozen_decisions=frozen,
            )
            entry = repo.get_ledger_entry("shard-frz")
            assert entry is not None
            self.assertEqual(entry.rule_revision, "rule-v1")
            self.assertEqual(entry.frozen_decisions[0].verdict, "blocked_fault")
            self.assertEqual(entry.frozen_decisions[0].rule_revision, "rule-v1")
        finally:
            repo.close()

    def test_load_safety_rule_by_revision_reproduces_historical_payload(self) -> None:
        repo = TitaniaRepository(":memory:")
        try:
            repo.save_safety_rule("rule-v1", {"max_sparger_dp_kpa": 52.0})
            repo.save_safety_rule("rule-v2", {"max_sparger_dp_kpa": 46.0})
            self.assertEqual(repo.load_safety_rule("rule-v1"), {"max_sparger_dp_kpa": 52.0})
            self.assertIsNone(repo.load_safety_rule("rule-missing"))
        finally:
            repo.close()

    def test_optimistic_lock_rejects_stale_expected_revision(self) -> None:
        repo = TitaniaRepository(":memory:")
        try:
            r1 = _fake_receipt("rcp-v1", step=1, bias=0.916, weight_0=0.02)
            r2 = _fake_receipt("rcp-v1", step=2, bias=0.918, weight_0=0.03)
            repo.commit_checkpoint_atomic("idem-a", "shard-a", 0, r1, "fold-a")
            with self.assertRaises(OptimisticLockConflict) as ctx:
                repo.commit_checkpoint_atomic("idem-b", "shard-b", 0, r2, "fold-b")
            self.assertEqual(ctx.exception.expected_revision, 0)
            self.assertEqual(ctx.exception.actual_revision, 1)
            latest = repo.latest_checkpoint("rcp-v1")
            assert latest is not None
            self.assertEqual(latest.revision, 1)
        finally:
            repo.close()

    def test_retract_shard_rolls_back_and_replays_subsequent_shards_atomically(self) -> None:
        repo = TitaniaRepository(":memory:")
        try:
            r1 = _fake_receipt("rcp-v1", step=1, bias=0.916, weight_0=0.01)
            r2 = _fake_receipt("rcp-v1", step=2, bias=0.917, weight_0=0.02)
            r3 = _fake_receipt("rcp-v1", step=3, bias=0.919, weight_0=0.05)

            repo.commit_checkpoint_atomic("k1", "shard-1", 0, r1, "f1", {"delta": 0.01})
            repo.commit_checkpoint_atomic("k2", "shard-2", 1, r2, "f2", {"delta": 0.02})
            repo.commit_checkpoint_atomic("k3", "shard-3", 2, r3, "f3", {"delta": 0.03})

            def replay_cb(base_ckpt, subsequent):
                assert base_ckpt is not None
                base_w = base_ckpt.weights[0]
                for entry in subsequent:
                    base_w += float(entry.shard_payload["delta"])
                model = build_initial_model(
                    "rcp-v1",
                    initial_bias=base_ckpt.bias,
                    initial_weights=(base_w, 0.0, 0.0, 0.0, 0.0, 0.0),
                )
                return model, 12, 12.0, 0.0003, "replayed-fold"

            retracted = repo.retract_shard_atomic("shard-2", replay_callback=replay_cb)
            self.assertFalse(retracted.already_retracted)
            self.assertEqual(retracted.replayed_shards, ("shard-3",))
            self.assertEqual(retracted.checkpoint.revision, 4)
            self.assertAlmostEqual(retracted.checkpoint.weights[0], 0.04, places=9)

            repeat = repo.retract_shard_atomic("shard-2", replay_callback=replay_cb)
            self.assertTrue(repeat.already_retracted)
        finally:
            repo.close()

    def test_retract_unknown_shard_raises_key_error(self) -> None:
        repo = TitaniaRepository(":memory:")
        try:
            with self.assertRaises(KeyError):
                repo.retract_shard_atomic("shard-does-not-exist")
        finally:
            repo.close()

    def test_register_process_version_and_persist_safety_rules(self) -> None:
        repo = TitaniaRepository(":memory:")
        try:
            rec = repo.register_process_version("rcp-v2", {"feature_order": ["a", "b"]}, notes="v2")
            self.assertEqual(rec.recipe_version, "rcp-v2")
            repo.save_safety_rule("rule-v1", {"max_sparger_dp_kpa": 52.0})
            repo.save_safety_rule("rule-v2", {"max_sparger_dp_kpa": 48.0})
            latest = repo.load_latest_safety_rule()
            self.assertEqual(latest, {"max_sparger_dp_kpa": 48.0})
        finally:
            repo.close()


if __name__ == "__main__":
    unittest.main()
