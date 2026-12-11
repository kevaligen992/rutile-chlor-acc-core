"""End-to-end orchestration pipeline connecting all seven chlorination modules."""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from .chlor_charge.contracts import ChlorinatorCharge, WindowPolicy
from .chlor_charge.service import ingest_charge_batch, parse_charge_dict, slice_canonical_microbatches
from .coke_normalize.contracts import NormalizationSchema
from .coke_normalize.service import load_schema_from_file, normalize_slot_batch
from .conv_bench.service import audit_conversion_residuals, verify_five_mode_parity
from .reactor_fold.service import fold_normalized_charges, merge_shard_states
from .sparger_watch.contracts import ReactorSafetyRule
from .sparger_watch.service import (
    evaluate_charge_batch, load_safety_rule_from_file, merge_rule_patch, weights_map_from_report,
)
from .titania_repo.contracts import ConversionCheckpoint, ShardLedgerEntry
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
        persisted = self._repo.load_latest_safety_rule()
        if persisted is not None:
            self._safety_rule = merge_rule_patch(self._safety_rule, persisted)
        else:
            self._repo.save_safety_rule(self._safety_rule.rule_revision, self._safety_rule.as_dict())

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

    def _replay_shards(
        self, base_ckpt: Optional[ConversionCheckpoint], subsequent: list[ShardLedgerEntry]
    ) -> tuple[YieldModelState, int, float, float, str]:
        version = base_ckpt.recipe_version if base_ckpt is not None else self._default_version
        model = base_ckpt.to_model_state() if base_ckpt else build_initial_model(version, len(self._schema.feature_order))
        active_cnt = base_ckpt.active_count if base_ckpt else 0
        total_w = base_ckpt.total_weight if base_ckpt else 0.0
        mean_loss = base_ckpt.mean_loss if base_ckpt else 0.0
        fold_digest = base_ckpt.fold_digest if base_ckpt else "genesis"

        for entry in subsequent:
            payload = entry.shard_payload
            parsed = [parse_charge_dict(item, version) for item in payload.get("charges", [])]
            policy = self._infer_window_policy(parsed, payload.get("window_start_ms"), payload.get("window_end_ms"))
            normalized, _ = normalize_slot_batch(ingest_charge_batch(parsed, policy)[0], self._schema)
            wmap = weights_map_from_report(evaluate_charge_batch(normalized, self._safety_rule))
            folded = fold_normalized_charges(normalized, entry.shard_id, model.recipe_version, wmap)
            rec = apply_grad_buffer(model, accumulate_microbatch_grads(model, normalized, None, wmap), self._advance_cfg)
            model, active_cnt, total_w, mean_loss, fold_digest = (
                rec.updated_model, rec.active_count, rec.total_weight, rec.mean_loss, folded.state_digest
            )
        return model, active_cnt, total_w, mean_loss, fold_digest

    def retract_shard(self, shard_id: str) -> dict[str, Any]:
        """Retract a late or faulty furnace shard and replay remaining committed shards."""
        return self._repo.retract_shard_atomic(shard_id, replay_callback=self._replay_shards).as_dict()

    def list_checkpoints(self, recipe_version: Optional[str] = None, limit: int = 50) -> list[dict[str, Any]]:
        """List persisted conversion checkpoints in descending revision order."""
        return [item.as_dict() for item in self._repo.list_checkpoints(recipe_version, limit)]

    def update_safety_rules(self, patch: Mapping[str, Any]) -> dict[str, Any]:
        """Validate, persist, and activate an updated sparger safety rule configuration."""
        next_rev = str(patch.get("rule_revision") or f"rule-{uuid.uuid4().hex[:8]}")
        updated = merge_rule_patch(self._safety_rule, patch, next_revision=next_rev)
        self._repo.save_safety_rule(updated.rule_revision, updated.as_dict())
        self._safety_rule = updated
        return updated.as_dict()
