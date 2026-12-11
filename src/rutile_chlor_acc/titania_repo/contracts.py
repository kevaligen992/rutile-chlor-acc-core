"""Contracts and exception types for the SQLite WAL chlorination checkpoint repository."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from rutile_chlor_acc.yield_advance.contracts import YieldModelState


class OptimisticLockConflict(RuntimeError):
    """Raised when a checkpoint commit observes a stale optimistic lock revision."""

    def __init__(self, recipe_version: str, expected_revision: int, actual_revision: int) -> None:
        self.recipe_version = recipe_version
        self.expected_revision = expected_revision
        self.actual_revision = actual_revision
        super().__init__(f"Optimistic lock conflict for {recipe_version}: expected {expected_revision}, actual {actual_revision}")


class IdempotencyConflict(RuntimeError):
    """Raised when an idempotency key is reused with a different request payload.

    A corrected feed must not be able to obtain a fresh success receipt under the
    original request number: the key is permanently bound to its first payload.
    """

    def __init__(self, idempotency_key: str, stored_shard_id: str) -> None:
        self.idempotency_key = idempotency_key
        self.stored_shard_id = stored_shard_id
        super().__init__(
            f"Idempotency key {idempotency_key!r} is already bound to shard {stored_shard_id!r} "
            "with a different payload; the original request number cannot be retried with new content"
        )


@dataclass(frozen=True)
class ProcessVersionRecord:
    """Registered chlorination feedstock recipe version and schema metadata."""

    recipe_version: str
    feature_schema: dict[str, Any]
    created_at_ms: int
    notes: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "recipe_version": self.recipe_version,
            "feature_schema": self.feature_schema,
            "created_at_ms": self.created_at_ms,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class ConversionCheckpoint:
    """Persisted TiCl4 conversion model snapshot with optimistic revision counter."""

    checkpoint_id: str
    recipe_version: str
    revision: int
    step_index: int
    weights: tuple[float, ...]
    bias: float
    model_digest: str
    active_count: int
    total_weight: float
    mean_loss: float
    fold_digest: str
    created_at_ms: int

    def to_model_state(self) -> YieldModelState:
        return YieldModelState(self.recipe_version, self.weights, self.bias, self.step_index, self.model_digest)

    def as_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_id": self.checkpoint_id, "recipe_version": self.recipe_version,
            "revision": self.revision, "step_index": self.step_index,
            "weights": list(self.weights), "bias": self.bias,
            "model_digest": self.model_digest, "active_count": self.active_count,
            "total_weight": self.total_weight, "mean_loss": self.mean_loss,
            "fold_digest": self.fold_digest, "created_at_ms": self.created_at_ms,
        }


@dataclass(frozen=True)
class CommitReceipt:
    """Idempotent transaction receipt returned after committing a micro-batch shard."""

    idempotency_key: str
    shard_id: str
    checkpoint: ConversionCheckpoint
    idempotent_replay: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "idempotency_key": self.idempotency_key, "shard_id": self.shard_id,
            "idempotent_replay": self.idempotent_replay, "checkpoint": self.checkpoint.as_dict(),
        }


@dataclass(frozen=True)
class AdjudicationRecord:
    """Frozen per-charge safety verdict captured at commit time (the 'old ledger' evidence)."""

    canonical_key: str
    furnace_id: str
    verdict: str
    weight: float
    reasons: tuple[str, ...]
    rule_revision: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "canonical_key": self.canonical_key,
            "furnace_id": self.furnace_id,
            "verdict": self.verdict,
            "weight": self.weight,
            "reasons": list(self.reasons),
            "rule_revision": self.rule_revision,
        }


@dataclass(frozen=True)
class ShardLedgerEntry:
    """Tracked furnace shard commit record supporting late-arrival retraction."""

    shard_id: str
    idempotency_key: str
    recipe_version: str
    base_checkpoint_id: Optional[str]
    committed_checkpoint_id: str
    status: str
    shard_payload: dict[str, Any]
    created_at_ms: int
    retracted_at_ms: Optional[int] = None
    rule_revision: str = ""
    frozen_decisions: tuple[AdjudicationRecord, ...] = ()


@dataclass(frozen=True)
class RetractReceipt:
    """Outcome of retracting a late or faulty furnace shard and rolling back checkpoints."""

    shard_id: str
    recipe_version: str
    already_retracted: bool
    replayed_shards: tuple[str, ...]
    checkpoint: ConversionCheckpoint
    rule_revision: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "shard_id": self.shard_id, "recipe_version": self.recipe_version,
            "already_retracted": self.already_retracted,
            "replayed_shards": list(self.replayed_shards), "checkpoint": self.checkpoint.as_dict(),
            "rule_revision": self.rule_revision,
        }


@dataclass(frozen=True)
class ReconciliationDecision:
    """One system-adjudicated comparison between a frozen verdict and a current-rule re-adjudication."""

    canonical_key: str
    furnace_id: str
    frozen_rule_revision: str
    current_rule_revision: str
    frozen_verdict: str
    current_verdict: str
    frozen_weight: float
    current_weight: float
    changed: bool
    included: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "canonical_key": self.canonical_key,
            "furnace_id": self.furnace_id,
            "frozen_rule_revision": self.frozen_rule_revision,
            "current_rule_revision": self.current_rule_revision,
            "frozen_verdict": self.frozen_verdict,
            "current_verdict": self.current_verdict,
            "frozen_weight": self.frozen_weight,
            "current_weight": self.current_weight,
            "changed": self.changed,
            "included": self.included,
        }


@dataclass(frozen=True)
class ReconciliationReport:
    """Read-only historical re-adjudication under the current rule; never mutates the old ledger."""

    current_rule_revision: str
    scope_shard_ids: tuple[str, ...]
    evaluated: int
    newly_caught: int
    unchanged: int
    decisions: tuple[ReconciliationDecision, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "current_rule_revision": self.current_rule_revision,
            "scope_shard_ids": list(self.scope_shard_ids),
            "evaluated": self.evaluated,
            "newly_caught": self.newly_caught,
            "unchanged": self.unchanged,
            "included_decisions": [d.as_dict() for d in self.decisions if d.included],
        }
