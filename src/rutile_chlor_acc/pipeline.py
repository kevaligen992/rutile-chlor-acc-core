"""End-to-end orchestration pipeline connecting all seven chlorination modules."""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Optional, Sequence

from .chlor_charge.contracts import ChlorinatorCharge, WindowPolicy
from .chlor_charge.service import ingest_charge_batch, parse_charge_dict, slice_canonical_microbatches
from .coke_normalize.contracts import NormalizationSchema, NormalizedCharge
from .coke_normalize.service import load_schema_from_file, normalize_slot_batch
from .conv_bench.service import audit_conversion_residuals, verify_five_mode_parity
from .reactor_fold.service import fold_normalized_charges, merge_shard_states

if TYPE_CHECKING:
    from .reactor_fold.contracts import ShardMomentState
from .sparger_watch.contracts import ReactorSafetyRule, WatchDecision
from .sparger_watch.service import (
    evaluate_charge_batch, load_safety_rule_from_file, merge_rule_patch, weights_map_from_report,
)
from .titania_repo.contracts import (
    AdjudicationRecord, ConversionCheckpoint, ReconciliationDecision, ReconciliationReport, ShardLedgerEntry,
)
from .titania_repo.service import TitaniaRepository
from .yield_advance.contracts import AdvanceConfig, YieldModelState
from .yield_advance.service import (
    accumulate_microbatch_grads, apply_grad_buffer, build_empty_grad_buffer, build_initial_model,
)


def _default_config_dir() -> Path:
    env_dir = os.environ.get("RUTILE_CHLOR_CONFIG_DIR")
    return Path(env_dir) if env_dir else Path(__file__).resolve().parents[2] / "config"


@dataclass(frozen=True)
class PipelineConfig:
    """Resolved runtime configuration for the chlorinator alignment pipeline."""

    db_path: str = ":memory:"
    config_dir: Path = _default_config_dir()
    default_slice_size: int = 8
    window_duration_ms: int = 3_600_000


class ChlorinatorPipeline:
    """Stateful facade coordinating intake, normalization, folding, safety, update, and WAL storage."""

    def __init__(self, config: Optional[PipelineConfig] = None) -> None:
        self._cfg = config or PipelineConfig()
        rules_file = self._cfg.config_dir / "reactor_rules.json"
        bounds_file = self._cfg.config_dir / "feedstock_bounds.json"
        raw_rules = json.loads(rules_file.read_text(encoding="utf-8"))

        self._default_version = str(raw_rules.get("default_recipe_version", "rcp-2026.04-v1"))
        self._default_slice_size = int(raw_rules.get("default_slice_size", self._cfg.default_slice_size))
        self._window_duration_ms = int(raw_rules.get("window_duration_ms", self._cfg.window_duration_ms))
        self._advance_cfg = AdvanceConfig(
            learning_rate=float(raw_rules.get("learning_rate", 0.045)),
            l2_lambda=float(raw_rules.get("l2_lambda", 0.002)),
            grad_clip_norm=float(raw_rules.get("grad_clip_norm", 2.5)),
            min_active_weight=float(raw_rules.get("min_active_weight", 1e-9)),
        )
        self._schema: NormalizationSchema = load_schema_from_file(bounds_file)
        self._safety_rule: ReactorSafetyRule = load_safety_rule_from_file(rules_file)
        self._repo = TitaniaRepository(self._cfg.db_path)
        self._repo.register_process_version(self._schema.recipe_version, self._schema.as_dict(), notes="Loaded from config")
        # Cache of immutable rule revisions keyed by rule_revision; lets replay reconstruct
        # the exact rule that was active when each historical shard was committed.
        self._rule_cache: dict[str, ReactorSafetyRule] = {self._safety_rule.rule_revision: self._safety_rule}
        persisted = self._repo.load_latest_safety_rule()
        if persisted is not None:
            self._safety_rule = merge_rule_patch(self._safety_rule, persisted)
            self._rule_cache[self._safety_rule.rule_revision] = self._safety_rule
        else:
            self._repo.save_safety_rule(self._safety_rule.rule_revision, self._safety_rule.as_dict())

    def _rule_for_revision(self, rule_revision: str) -> ReactorSafetyRule:
        """Resolve the exact safety rule frozen on a shard, falling back to current rule for legacy rows."""
        if not rule_revision:
            return self._safety_rule
        cached = self._rule_cache.get(rule_revision)
        if cached is not None:
            return cached
        stored = self._repo.load_safety_rule(rule_revision)
        if stored is None:
            return self._safety_rule
        rule = merge_rule_patch(ReactorSafetyRule(), stored, next_revision=rule_revision)
        self._rule_cache[rule_revision] = rule
        return rule

    @staticmethod
    def _freeze_decisions(health_decisions: Sequence[WatchDecision], rule_revision: str) -> tuple[AdjudicationRecord, ...]:
        return tuple(
            AdjudicationRecord(
                canonical_key=d.canonical_key, furnace_id=d.furnace_id, verdict=d.verdict,
                weight=d.weight, reasons=d.reasons, rule_revision=rule_revision,
            )
            for d in health_decisions
        )

    def close(self) -> None:
        self._repo.close()

    @property
    def schema(self) -> NormalizationSchema:
        return self._schema

    @property
    def safety_rule(self) -> ReactorSafetyRule:
        return self._safety_rule

    @property
    def repository(self) -> TitaniaRepository:
        return self._repo

    def _current_model_and_rev(self, recipe_version: str) -> tuple[YieldModelState, int]:
        latest = self._repo.latest_checkpoint(recipe_version)
        if latest is None:
            return build_initial_model(recipe_version, len(self._schema.feature_order)), 0
        return latest.to_model_state(), latest.revision

    def _infer_window_policy(
        self, charges: Sequence[ChlorinatorCharge], start_ms: Optional[int], end_ms: Optional[int]
    ) -> WindowPolicy:
        if start_ms is not None and end_ms is not None:
            return WindowPolicy(start_ms, end_ms)
        if not charges:
            return WindowPolicy(0, self._window_duration_ms)
        min_ts, max_ts = min(c.cycle_ts_ms for c in charges), max(c.cycle_ts_ms for c in charges)
        start = start_ms if start_ms is not None else min_ts
        end = end_ms if end_ms is not None else max(max_ts + 1, start + self._window_duration_ms)
        return WindowPolicy(start, end)

    def align_charge_dicts(
        self,
        raw_charges: Sequence[dict[str, Any]],
        idempotency_key: Optional[str] = None,
        shard_id: Optional[str] = None,
        expected_revision: Optional[int] = None,
        slice_size: Optional[int] = None,
        window_start_ms: Optional[int] = None,
        window_end_ms: Optional[int] = None,
        verify_parity: bool = False,
    ) -> dict[str, Any]:
        """Execute full batch-invariant alignment, gradient accumulation, and WAL commit."""
        parsed = [parse_charge_dict(item, self._default_version) for item in raw_charges]
        policy = self._infer_window_policy(parsed, window_start_ms, window_end_ms)
        slots, clip_summary = ingest_charge_batch(parsed, policy)
        normalized, scale_audit = normalize_slot_batch(slots, self._schema)
        health = evaluate_charge_batch(normalized, self._safety_rule)
        wmap = weights_map_from_report(health)

        active_versions = [item.recipe_version for item in normalized if item.active_mask]
        target_version = active_versions[-1] if active_versions else self._default_version
        pre_model, latest_rev = self._current_model_and_rev(target_version)

        eff_slice = slice_size or self._default_slice_size
        slices = slice_canonical_microbatches(slots, slice_size=eff_slice, shard_id=shard_id or "shard-live")
        fold_states = []
        buf = build_empty_grad_buffer(pre_model.recipe_version, pre_model.feature_dim())
        for sl in slices:
            sl_norm, _ = normalize_slot_batch(sl.slots, self._schema)
            fold_states.append(fold_normalized_charges(sl_norm, sl.slice_id, target_version, wmap))
            buf = accumulate_microbatch_grads(pre_model, sl_norm, buf, wmap)

        fold_env = merge_shard_states(fold_states)
        adv = apply_grad_buffer(pre_model, buf, self._advance_cfg)
        residuals = audit_conversion_residuals(pre_model, adv.updated_model, normalized, wmap)

        commit = self._repo.commit_checkpoint_atomic(
            idempotency_key=idempotency_key or f"align-{uuid.uuid4().hex[:12]}",
            shard_id=shard_id or f"shard-{uuid.uuid4().hex[:10]}",
            expected_revision=latest_rev if expected_revision is None else int(expected_revision),
            receipt=adv,
            fold_digest=fold_env.merged_state.state_digest,
            shard_payload={
                "charges": list(raw_charges),
                "window_start_ms": policy.window_start_ms,
                "window_end_ms": policy.window_end_ms,
                "slice_size": eff_slice,
            },
            rule_revision=self._safety_rule.rule_revision,
            frozen_decisions=self._freeze_decisions(health.decisions, self._safety_rule.rule_revision),
        )
        response: dict[str, Any] = {
            "idempotency_key": commit.idempotency_key,
            "shard_id": commit.shard_id,
            "idempotent_replay": commit.idempotent_replay,
            "checkpoint": commit.checkpoint.as_dict(),
            "clip_summary": clip_summary.as_dict(),
            "scale_audit": scale_audit.as_dict(),
            "sparger_health": health.as_dict(),
            "fold_summary": fold_env.as_dict(),
            "advance": adv.as_dict(),
            "residuals": residuals.as_dict(),
        }
        if verify_parity and parsed:
            parity = verify_five_mode_parity(
                parsed, self._schema, self._safety_rule, policy, self._advance_cfg, max(1, min(eff_slice, 5))
            )
            response["five_mode_parity"] = parity.as_dict()
        return response

    def _weights_for_replay(
        self, entry: ShardLedgerEntry, normalized: Sequence[NormalizedCharge]
    ) -> dict[str, float]:
        """Reconstruct each shard's weights under the rule frozen at its commit time.

        Frozen per-charge decisions are authoritative; they make the replay invariant to later
        rule revisions, so retracting a faulty shard reproduces the state as if that shard had
        never been received. Legacy rows without frozen decisions are re-adjudicated under the
        shard's stored rule_revision (or the current rule as a last resort).
        """
        if entry.frozen_decisions:
            return {d.canonical_key: d.weight for d in entry.frozen_decisions}
        rule = self._rule_for_revision(entry.rule_revision)
        return weights_map_from_report(evaluate_charge_batch(normalized, rule))

    def _fold_entry(self, entry: ShardLedgerEntry, version: str) -> ShardMomentState:
        payload = entry.shard_payload
        parsed = [parse_charge_dict(item, version) for item in payload.get("charges", [])]
        policy = self._infer_window_policy(parsed, payload.get("window_start_ms"), payload.get("window_end_ms"))
        normalized, _ = normalize_slot_batch(ingest_charge_batch(parsed, policy)[0], self._schema)
        wmap = self._weights_for_replay(entry, normalized)
        return fold_normalized_charges(normalized, "replay-shard", version, wmap)

    def _replay_shards(
        self, base_ckpt: Optional[ConversionCheckpoint], subsequent: list[ShardLedgerEntry]
    ) -> tuple[YieldModelState, int, float, float, str]:
        version = base_ckpt.recipe_version if base_ckpt is not None else self._default_version
        model = base_ckpt.to_model_state() if base_ckpt else build_initial_model(version, len(self._schema.feature_order))
        active_cnt = base_ckpt.active_count if base_ckpt else 0
        total_w = base_ckpt.total_weight if base_ckpt else 0.0
        mean_loss = base_ckpt.mean_loss if base_ckpt else 0.0

        for entry in subsequent:
            payload = entry.shard_payload
            parsed = [parse_charge_dict(item, version) for item in payload.get("charges", [])]
            policy = self._infer_window_policy(parsed, payload.get("window_start_ms"), payload.get("window_end_ms"))
            normalized, _ = normalize_slot_batch(ingest_charge_batch(parsed, policy)[0], self._schema)
            wmap = self._weights_for_replay(entry, normalized)
            rec = apply_grad_buffer(model, accumulate_microbatch_grads(model, normalized, None, wmap), self._advance_cfg)
            model = rec.updated_model
            active_cnt, total_w, mean_loss = rec.active_count, rec.total_weight, rec.mean_loss

        # The rollback fold digest must cover EVERY surviving committed shard, including those
        # already absorbed into the base checkpoint. Re-fold the full surviving ledger under each
        # shard's frozen rule. Total work stays within the worst-case batch-retraction envelope
        # (retracting the earliest shard already replays the whole ledger).
        surviving = self._repo.list_ledger_entries(recipe_version=version, include_retracted=False)
        fold_states = [self._fold_entry(entry, version) for entry in surviving]
        fold_digest = (
            merge_shard_states(fold_states).merged_state.state_digest if fold_states
            else (base_ckpt.fold_digest if base_ckpt is not None else "genesis")
        )
        return model, active_cnt, total_w, mean_loss, fold_digest

    def retract_shard(self, shard_id: str) -> dict[str, Any]:
        """Retract a late or faulty furnace shard and replay remaining committed shards."""
        return self._repo.retract_shard_atomic(shard_id, replay_callback=self._replay_shards).as_dict()

    def reconcile_historical_adjudications(
        self,
        shard_ids: Optional[Sequence[str]] = None,
        recipe_version: Optional[str] = None,
        only_committed: bool = True,
    ) -> dict[str, Any]:
        """Read-only re-adjudication of historical shards under the *current* rule.

        The old ledger is never mutated: frozen verdicts stay queryable as they were decided at
        commit time. The system adjudicates inclusion — only active charges whose current-rule
        verdict differs from the frozen one are marked as newly included decisions.
        """
        current_rule = self._safety_rule
        if shard_ids:
            entries = [entry for sid in shard_ids if (entry := self._repo.get_ledger_entry(sid)) is not None]
        else:
            entries = self._repo.list_ledger_entries(
                recipe_version=recipe_version, include_retracted=not only_committed
            )

        decisions: list[ReconciliationDecision] = []
        scope_ids: list[str] = []
        for entry in entries:
            scope_ids.append(entry.shard_id)
            payload = entry.shard_payload
            parsed = [parse_charge_dict(item, entry.recipe_version) for item in payload.get("charges", [])]
            policy = self._infer_window_policy(parsed, payload.get("window_start_ms"), payload.get("window_end_ms"))
            normalized, _ = normalize_slot_batch(ingest_charge_batch(parsed, policy)[0], self._schema)
            current_report = evaluate_charge_batch(normalized, current_rule)
            current_map = {d.canonical_key: d for d in current_report.decisions}
            frozen_map = {d.canonical_key: d for d in entry.frozen_decisions}

            for key, current in current_map.items():
                frozen = frozen_map.get(key)
                if frozen is None:
                    continue
                changed = (
                    frozen.verdict != current.verdict
                    or abs(frozen.weight - current.weight) > 0.0
                )
                decisions.append(
                    ReconciliationDecision(
                        canonical_key=key,
                        furnace_id=current.furnace_id,
                        frozen_rule_revision=frozen.rule_revision or entry.rule_revision,
                        current_rule_revision=current_rule.rule_revision,
                        frozen_verdict=frozen.verdict,
                        current_verdict=current.verdict,
                        frozen_weight=frozen.weight,
                        current_weight=current.weight,
                        changed=changed,
                        included=changed,
                    )
                )

        newly_caught = sum(1 for d in decisions if d.included)
        report = ReconciliationReport(
            current_rule_revision=current_rule.rule_revision,
            scope_shard_ids=tuple(scope_ids),
            evaluated=len(decisions),
            newly_caught=newly_caught,
            unchanged=len(decisions) - newly_caught,
            decisions=tuple(decisions),
        )
        return report.as_dict()

    def list_checkpoints(self, recipe_version: Optional[str] = None, limit: int = 50) -> list[dict[str, Any]]:
        """List persisted conversion checkpoints in descending revision order."""
        return [item.as_dict() for item in self._repo.list_checkpoints(recipe_version, limit)]

    def update_safety_rules(self, patch: Mapping[str, Any]) -> dict[str, Any]:
        """Validate, persist, and activate an updated sparger safety rule configuration."""
        next_rev = str(patch.get("rule_revision") or f"rule-{uuid.uuid4().hex[:8]}")
        updated = merge_rule_patch(self._safety_rule, patch, next_revision=next_rev)
        self._repo.save_safety_rule(updated.rule_revision, updated.as_dict())
        self._safety_rule = updated
        self._rule_cache[updated.rule_revision] = updated
        return updated.as_dict()
