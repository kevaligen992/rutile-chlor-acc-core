"""SQLite WAL transactional repository with idempotent commits, optimistic locks, and rollbacks."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from rutile_chlor_acc.yield_advance.contracts import AdvanceReceipt, YieldModelState

from .contracts import (
    AdjudicationRecord, CommitReceipt, ConversionCheckpoint, IdempotencyConflict,
    OptimisticLockConflict, ProcessVersionRecord, RetractReceipt, ShardLedgerEntry,
)

ReplayCallback = Callable[
    [Optional[ConversionCheckpoint], list[ShardLedgerEntry]],
    tuple[YieldModelState, int, float, float, str],
]

_SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS process_versions (recipe_version TEXT PRIMARY KEY, "
    "feature_schema_json TEXT NOT NULL, created_at_ms INTEGER NOT NULL, notes TEXT NOT NULL DEFAULT '');"
    "CREATE TABLE IF NOT EXISTS conversion_checkpoints (checkpoint_id TEXT PRIMARY KEY, "
    "recipe_version TEXT NOT NULL, revision INTEGER NOT NULL, step_index INTEGER NOT NULL, "
    "weights_json TEXT NOT NULL, bias REAL NOT NULL, model_digest TEXT NOT NULL, "
    "active_count INTEGER NOT NULL, total_weight REAL NOT NULL, mean_loss REAL NOT NULL, "
    "fold_digest TEXT NOT NULL, created_at_ms INTEGER NOT NULL, UNIQUE(recipe_version, revision));"
    "CREATE TABLE IF NOT EXISTS commit_receipts (idempotency_key TEXT PRIMARY KEY, "
    "shard_id TEXT NOT NULL, checkpoint_id TEXT NOT NULL, revision INTEGER NOT NULL, "
    "payload_digest TEXT NOT NULL, created_at_ms INTEGER NOT NULL, "
    "FOREIGN KEY(checkpoint_id) REFERENCES conversion_checkpoints(checkpoint_id));"
    "CREATE TABLE IF NOT EXISTS shard_ledger (seq INTEGER PRIMARY KEY AUTOINCREMENT, "
    "shard_id TEXT UNIQUE NOT NULL, idempotency_key TEXT NOT NULL, recipe_version TEXT NOT NULL, "
    "base_checkpoint_id TEXT, committed_checkpoint_id TEXT NOT NULL, "
    "status TEXT NOT NULL CHECK(status IN ('COMMITTED', 'RETRACTED')), "
    "shard_payload_json TEXT NOT NULL, created_at_ms INTEGER NOT NULL, retracted_at_ms INTEGER, "
    "rule_revision TEXT NOT NULL DEFAULT '', frozen_decisions_json TEXT NOT NULL DEFAULT '[]');"
    "CREATE TABLE IF NOT EXISTS safety_rules (seq INTEGER PRIMARY KEY AUTOINCREMENT, "
    "rule_revision TEXT UNIQUE NOT NULL, rules_json TEXT NOT NULL, updated_at_ms INTEGER NOT NULL);"
)

# Additive column migrations for databases created before per-shard rule freezing existed.
_COLUMN_MIGRATIONS = (
    ("shard_ledger", "rule_revision", "TEXT NOT NULL DEFAULT ''"),
    ("shard_ledger", "frozen_decisions_json", "TEXT NOT NULL DEFAULT '[]'"),
)


def _now_ms() -> int:
    return int(time.time() * 1000)


class TitaniaRepository:
    """Transactional SQLite WAL store for chlorinator recipe versions and model checkpoints."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, timeout=5.0, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON;")
        self._conn.execute("PRAGMA busy_timeout = 5000;")
        if self._db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL;")
            self._conn.execute("PRAGMA synchronous = NORMAL;")
        self._conn.executescript(_SCHEMA_SQL)
        self._run_column_migrations()

    def _run_column_migrations(self) -> None:
        """Apply additive, idempotent column migrations for older on-disk databases."""
        existing = {
            str(row["name"])
            for row in self._conn.execute("PRAGMA table_info(shard_ledger);").fetchall()
        }
        for table, column, decl in _COLUMN_MIGRATIONS:
            if column not in existing:
                self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl};")

    @staticmethod
    def _row_to_ledger_entry(row: sqlite3.Row) -> ShardLedgerEntry:
        decisions = tuple(
            AdjudicationRecord(
                canonical_key=str(item["canonical_key"]),
                furnace_id=str(item["furnace_id"]),
                verdict=str(item["verdict"]),
                weight=float(item["weight"]),
                reasons=tuple(str(r) for r in item.get("reasons", [])),
                rule_revision=str(item.get("rule_revision", "")),
            )
            for item in json.loads(row["frozen_decisions_json"])
        )
        return ShardLedgerEntry(
            shard_id=str(row["shard_id"]), idempotency_key=str(row["idempotency_key"]),
            recipe_version=str(row["recipe_version"]),
            base_checkpoint_id=str(row["base_checkpoint_id"]) if row["base_checkpoint_id"] else None,
            committed_checkpoint_id=str(row["committed_checkpoint_id"]),
            status=str(row["status"]), shard_payload=json.loads(row["shard_payload_json"]),
            created_at_ms=int(row["created_at_ms"]),
            retracted_at_ms=int(row["retracted_at_ms"]) if row["retracted_at_ms"] else None,
            rule_revision=str(row["rule_revision"]), frozen_decisions=decisions,
        )

    def close(self) -> None:
        self._conn.close()

    def journal_mode(self) -> str:
        row = self._conn.execute("PRAGMA journal_mode;").fetchone()
        return str(row[0]).lower() if row else "unknown"

    def _row_to_checkpoint(self, row: sqlite3.Row) -> ConversionCheckpoint:
        return ConversionCheckpoint(
            str(row["checkpoint_id"]), str(row["recipe_version"]), int(row["revision"]),
            int(row["step_index"]), tuple(float(v) for v in json.loads(row["weights_json"])),
            float(row["bias"]), str(row["model_digest"]), int(row["active_count"]),
            float(row["total_weight"]), float(row["mean_loss"]), str(row["fold_digest"]), int(row["created_at_ms"]),
        )

    def _insert_ckpt(
        self, ckpt_id: str, model: YieldModelState, rev: int,
        active_cnt: int, total_w: float, loss: float, fold_dig: str, now_ms: int,
    ) -> ConversionCheckpoint:
        self._conn.execute(
            "INSERT INTO conversion_checkpoints VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (ckpt_id, model.recipe_version, rev, model.step_index, json.dumps(list(model.weights)),
             model.bias, model.model_digest, active_cnt, total_w, loss, fold_dig, now_ms),
        )
        row = self._conn.execute("SELECT * FROM conversion_checkpoints WHERE checkpoint_id = ?", (ckpt_id,)).fetchone()
        assert row is not None
        return self._row_to_checkpoint(row)

    def register_process_version(
        self, recipe_version: str, feature_schema: dict[str, Any], notes: str = ""
    ) -> ProcessVersionRecord:
        now = _now_ms()
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            self._conn.execute(
                "INSERT INTO process_versions VALUES (?, ?, ?, ?) ON CONFLICT(recipe_version) DO UPDATE "
                "SET feature_schema_json=excluded.feature_schema_json, notes=excluded.notes",
                (recipe_version, json.dumps(feature_schema, sort_keys=True), now, notes),
            )
            self._conn.execute("COMMIT;")
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise
        return ProcessVersionRecord(recipe_version, feature_schema, now, notes)

    def get_checkpoint(self, checkpoint_id: str) -> Optional[ConversionCheckpoint]:
        row = self._conn.execute("SELECT * FROM conversion_checkpoints WHERE checkpoint_id = ?", (checkpoint_id,)).fetchone()
        return self._row_to_checkpoint(row) if row is not None else None

    def latest_checkpoint(self, recipe_version: str) -> Optional[ConversionCheckpoint]:
        row = self._conn.execute(
            "SELECT * FROM conversion_checkpoints WHERE recipe_version = ? ORDER BY revision DESC LIMIT 1",
            (recipe_version,),
        ).fetchone()
        return self._row_to_checkpoint(row) if row is not None else None

    def list_checkpoints(self, recipe_version: Optional[str] = None, limit: int = 50) -> list[ConversionCheckpoint]:
        if recipe_version:
            rows = self._conn.execute(
                "SELECT * FROM conversion_checkpoints WHERE recipe_version = ? ORDER BY revision DESC LIMIT ?",
                (recipe_version, limit),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM conversion_checkpoints ORDER BY created_at_ms DESC, revision DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._row_to_checkpoint(r) for r in rows]

    def commit_checkpoint_atomic(
        self, idempotency_key: str, shard_id: str, expected_revision: int,
        receipt: AdvanceReceipt, fold_digest: str, shard_payload: Optional[dict[str, Any]] = None,
        rule_revision: str = "",
        frozen_decisions: Optional[Sequence[AdjudicationRecord]] = None,
    ) -> CommitReceipt:
        """Atomically persist a conversion checkpoint with idempotency and optimistic locking.

        The idempotency key is permanently bound to the request's payload digest. Reusing the
        same key with corrected (different) feed content raises IdempotencyConflict instead of
        handing back a success receipt.
        """
        model = receipt.updated_model
        payload_json = json.dumps(shard_payload or {}, sort_keys=True)
        payload_digest = hashlib.sha256(payload_json.encode("utf-8")).hexdigest()[:24]
        decisions_json = json.dumps(
            [item.as_dict() for item in (frozen_decisions or ())], sort_keys=True
        )
        now = _now_ms()
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            existing = self._conn.execute(
                "SELECT shard_id, checkpoint_id, payload_digest FROM commit_receipts WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            if existing is not None:
                if str(existing["payload_digest"]) != payload_digest:
                    self._conn.execute("ROLLBACK;")
                    raise IdempotencyConflict(idempotency_key, str(existing["shard_id"]))
                ckpt = self.get_checkpoint(str(existing["checkpoint_id"]))
                self._conn.execute("COMMIT;")
                assert ckpt is not None
                return CommitReceipt(idempotency_key, str(existing["shard_id"]), ckpt, True)

            latest = self.latest_checkpoint(model.recipe_version)
            actual_rev = latest.revision if latest is not None else 0
            base_id = latest.checkpoint_id if latest is not None else None
            if actual_rev != expected_revision:
                self._conn.execute("ROLLBACK;")
                raise OptimisticLockConflict(model.recipe_version, expected_revision, actual_rev)

            next_rev = actual_rev + 1
            ckpt_id = f"ckpt-{model.recipe_version}-r{next_rev:05d}-{uuid.uuid4().hex[:6]}"
            ckpt = self._insert_ckpt(
                ckpt_id, model, next_rev, receipt.active_count, receipt.total_weight, receipt.mean_loss, fold_digest, now
            )
            self._conn.execute(
                "INSERT INTO commit_receipts VALUES (?, ?, ?, ?, ?, ?)",
                (idempotency_key, shard_id, ckpt_id, next_rev, payload_digest, now),
            )
            self._conn.execute(
                "INSERT INTO shard_ledger(shard_id, idempotency_key, recipe_version, base_checkpoint_id, "
                "committed_checkpoint_id, status, shard_payload_json, created_at_ms, retracted_at_ms, "
                "rule_revision, frozen_decisions_json) "
                "VALUES (?, ?, ?, ?, ?, 'COMMITTED', ?, ?, NULL, ?, ?)",
                (shard_id, idempotency_key, model.recipe_version, base_id, ckpt_id,
                 payload_json, now, rule_revision, decisions_json),
            )
            self._conn.execute("COMMIT;")
            return CommitReceipt(idempotency_key, shard_id, ckpt, False)
        except (OptimisticLockConflict, IdempotencyConflict):
            raise
        except Exception:
            if self._conn.in_transaction:
                self._conn.execute("ROLLBACK;")
            raise

    def retract_shard_atomic(
        self, shard_id: str, replay_callback: Optional[ReplayCallback] = None
    ) -> RetractReceipt:
        """Retract a committed furnace shard and atomically roll back or replay remaining shards."""
        now = _now_ms()
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            row = self._conn.execute("SELECT * FROM shard_ledger WHERE shard_id = ?", (shard_id,)).fetchone()
            if row is None:
                self._conn.execute("ROLLBACK;")
                raise KeyError(f"Shard not found in ledger: {shard_id}")

            version = str(row["recipe_version"])
            if str(row["status"]) == "RETRACTED":
                latest = self.latest_checkpoint(version)
                self._conn.execute("COMMIT;")
                assert latest is not None
                return RetractReceipt(
                    shard_id, version, True, (), latest, rule_revision=str(row["rule_revision"])
                )

            self._conn.execute(
                "UPDATE shard_ledger SET status = 'RETRACTED', retracted_at_ms = ? WHERE shard_id = ?", (now, shard_id)
            )
            sub_rows = self._conn.execute(
                "SELECT * FROM shard_ledger WHERE recipe_version = ? AND seq > ? AND status = 'COMMITTED' ORDER BY seq ASC",
                (version, int(row["seq"])),
            ).fetchall()
            sub_entries = [self._row_to_ledger_entry(r) for r in sub_rows]

            base_ckpt = self.get_checkpoint(str(row["base_checkpoint_id"])) if row["base_checkpoint_id"] else None
            latest = self.latest_checkpoint(version)
            next_rev = (latest.revision if latest is not None else 0) + 1
            if replay_callback is not None:
                model, active_cnt, total_w, mean_loss, fold_digest = replay_callback(base_ckpt, sub_entries)
            elif base_ckpt is not None:
                model, active_cnt, total_w, mean_loss, fold_digest = (
                    base_ckpt.to_model_state(), base_ckpt.active_count, base_ckpt.total_weight,
                    base_ckpt.mean_loss, base_ckpt.fold_digest,
                )
            else:
                model, active_cnt, total_w, mean_loss, fold_digest = (
                    YieldModelState(version, (0.0,) * 6, 0.915, 0, "rollback-empty-genesis"), 0, 0.0, 0.0, "rollback-empty"
                )
            ckpt = self._insert_ckpt(
                f"ckpt-{version}-rb{next_rev:05d}-{uuid.uuid4().hex[:6]}",
                model, next_rev, active_cnt, total_w, mean_loss, fold_digest, now,
            )
            self._conn.execute("COMMIT;")
            return RetractReceipt(
                shard_id, version, False, tuple(e.shard_id for e in sub_entries), ckpt,
                rule_revision=str(row["rule_revision"]),
            )
        except Exception:
            if self._conn.in_transaction:
                self._conn.execute("ROLLBACK;")
            raise

    def save_safety_rule(self, rule_revision: str, rules_dict: dict[str, Any]) -> None:
        now = _now_ms()
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            self._conn.execute(
                "INSERT INTO safety_rules(rule_revision, rules_json, updated_at_ms) VALUES (?, ?, ?) "
                "ON CONFLICT(rule_revision) DO UPDATE SET rules_json=excluded.rules_json, updated_at_ms=excluded.updated_at_ms",
                (rule_revision, json.dumps(rules_dict, sort_keys=True), now),
            )
            self._conn.execute("COMMIT;")
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    def load_latest_safety_rule(self) -> Optional[dict[str, Any]]:
        row = self._conn.execute("SELECT rules_json FROM safety_rules ORDER BY seq DESC LIMIT 1").fetchone()
        return json.loads(row["rules_json"]) if row is not None else None

    def load_safety_rule(self, rule_revision: str) -> Optional[dict[str, Any]]:
        """Return the exact rule payload stored under a revision, so historical verdicts are reproducible."""
        row = self._conn.execute(
            "SELECT rules_json FROM safety_rules WHERE rule_revision = ?", (rule_revision,)
        ).fetchone()
        return json.loads(row["rules_json"]) if row is not None else None

    def get_ledger_entry(self, shard_id: str) -> Optional[ShardLedgerEntry]:
        row = self._conn.execute("SELECT * FROM shard_ledger WHERE shard_id = ?", (shard_id,)).fetchone()
        return self._row_to_ledger_entry(row) if row is not None else None

    def list_ledger_entries(
        self, recipe_version: Optional[str] = None, include_retracted: bool = True
    ) -> list[ShardLedgerEntry]:
        """List shard ledger entries in commit order; supports bounded, scoped reconciliation."""
        sql = "SELECT * FROM shard_ledger"
        clauses: list[str] = []
        params: list[Any] = []
        if recipe_version:
            clauses.append("recipe_version = ?")
            params.append(recipe_version)
        if not include_retracted:
            clauses.append("status = 'COMMITTED'")
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY seq ASC"
        return [self._row_to_ledger_entry(r) for r in self._conn.execute(sql, tuple(params)).fetchall()]
