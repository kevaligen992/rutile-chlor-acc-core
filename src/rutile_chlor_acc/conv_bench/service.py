"""Service routines for residual reconciliation, five-mode parity checks, and O(N) benchmarks."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Mapping, Optional, Sequence

from rutile_chlor_acc.chlor_charge.contracts import ChlorinatorCharge, WindowPolicy
from rutile_chlor_acc.chlor_charge.service import (
    ingest_charge_batch, partition_furnace_shards, slice_canonical_microbatches,
)
from rutile_chlor_acc.coke_normalize.contracts import NormalizationSchema, NormalizedCharge
from rutile_chlor_acc.coke_normalize.service import fit_versioned_schema, normalize_slot_batch
from rutile_chlor_acc.reactor_fold.service import fold_normalized_charges, fold_scalar_series, merge_shard_states
from rutile_chlor_acc.sparger_watch.contracts import ReactorSafetyRule
from rutile_chlor_acc.sparger_watch.service import evaluate_charge_batch, weights_map_from_report
from rutile_chlor_acc.titania_repo.contracts import OptimisticLockConflict
from rutile_chlor_acc.titania_repo.service import TitaniaRepository
from rutile_chlor_acc.yield_advance.contracts import AdvanceConfig, YieldModelState
from rutile_chlor_acc.yield_advance.service import (
    accumulate_microbatch_grads, apply_grad_buffer, build_empty_grad_buffer,
    build_initial_model, merge_grad_buffers, predict_conversion,
)

from .contracts import FaultReplayOutcome, FiveModeParityReport, ModeSnapshot, PerfBenchReport, ResidualAudit


def _eval_weighted_residuals(
    model: YieldModelState, charges: Sequence[NormalizedCharge], weights_by_key: Mapping[str, float]
) -> tuple[int, float, float, float, float]:
    active, w_sum, abs_sum, sq_sum, signed_sum = 0, 0.0, 0.0, 0.0, 0.0
    for item in charges:
        if not item.active_mask:
            continue
        w = float(weights_by_key.get(item.canonical_key, 1.0))
        if w <= 0.0:
            continue
        err = predict_conversion(model, item.features) - item.target_conversion
        active += 1
        w_sum += w
        abs_sum += w * abs(err)
        sq_sum += w * err * err
        signed_sum += w * err
    if w_sum <= 0.0:
        return 0, 0.0, 0.0, 0.0, 0.0
    return active, w_sum, abs_sum / w_sum, math.sqrt(sq_sum / w_sum), signed_sum / w_sum


def audit_conversion_residuals(
    pre_model: YieldModelState,
    post_model: YieldModelState,
    charges: Sequence[NormalizedCharge],
    weights_by_key: Mapping[str, float],
) -> ResidualAudit:
    """Reconcile pre-batch and post-batch weighted TiCl4 conversion residuals."""
    active, total_w, pre_mae, pre_rmse, pre_bias = _eval_weighted_residuals(pre_model, charges, weights_by_key)
    _, _, post_mae, post_rmse, post_bias = _eval_weighted_residuals(post_model, charges, weights_by_key)
    return ResidualAudit(active, total_w, pre_mae, post_mae, pre_rmse, post_rmse, pre_bias, post_bias, post_rmse - pre_rmse)


def generate_synthetic_charges(
    count: int = 64,
    seed: int = 1408,
    base_ts_ms: int = 1_745_000_000_000,
    recipe_version: str = "rcp-2026.04-v1",
    include_edge_cases: bool = True,
) -> list[ChlorinatorCharge]:
    """Generate deterministic multi-furnace fluidized-bed chlorinator charges."""
    rng = random.Random(seed)
    furnaces = ("CLF-01", "CLF-02", "CLF-03", "CLF-04")
    charges: list[ChlorinatorCharge] = []
    for idx in range(count):
        ore_kg = 1200.0 + rng.uniform(-120.0, 140.0)
        coke_ratio = 0.245 + rng.uniform(-0.025, 0.025)
        cl2_kpa = 118.0 + rng.uniform(-18.0, 22.0)
        bed_temp = 965.0 + rng.uniform(-28.0, 30.0)
        o2_ratio = 0.068 + rng.uniform(-0.012, 0.012)
        grade_pct = 92.4 + rng.uniform(-1.5, 1.5)
        vel_mps = 0.34 + rng.uniform(-0.05, 0.05)
        sparger_dp = 24.0 + rng.uniform(-5.0, 8.0)
        conv = max(
            0.80,
            min(
                0.952,
                0.912 + 0.012 * ((bed_temp - 965.0) / 38.0) + 0.008 * ((grade_pct - 92.4) / 2.1)
                - 0.006 * ((coke_ratio - 0.245) / 0.032) + 0.004 * ((cl2_kpa - 118.0) / 24.0) + rng.uniform(-0.004, 0.004),
            ),
        )
        is_padded = False
        prev_temp = bed_temp - rng.uniform(-6.0, 6.0)
        if include_edge_cases and count >= 20:
            if idx == 3:
                is_padded, ore_kg = True, 0.0
            elif idx == 7:
                cl2_kpa = -999.0
            elif idx == 11:
                grade_pct, coke_ratio, conv = 96.2, 0.192, 0.978
            elif idx == 15:
                sparger_dp = 64.0
            elif idx == 18:
                prev_temp, bed_temp = 910.0, 1045.0
        charges.append(
            ChlorinatorCharge(
                furnaces[idx % 4], "CMP-2026Q2", base_ts_ms + idx * 12_000, idx + 1,
                ore_kg, ore_kg * coke_ratio, cl2_kpa, bed_temp, o2_ratio, grade_pct,
                vel_mps, sparger_dp, conv, recipe_version, is_padded, None, prev_temp,
            )
        )
    return charges


def _run_mode_snapshot(
    mode_name: str,
    model: YieldModelState,
    normalized: Sequence[NormalizedCharge],
    weights_by_key: Mapping[str, float],
    cfg: AdvanceConfig,
    slice_size: Optional[int] = None,
    shard_groups: Optional[Sequence[Sequence[NormalizedCharge]]] = None,
) -> ModeSnapshot:
    if shard_groups is not None:
        folds = [fold_normalized_charges(g, f"s-{i}", model.recipe_version, weights_by_key) for i, g in enumerate(shard_groups)]
        envelope = merge_shard_states(list(reversed(folds)))
        bufs = [accumulate_microbatch_grads(model, g, None, weights_by_key) for g in shard_groups]
        merged_buf = merge_grad_buffers(list(reversed(bufs)))
    elif slice_size is not None:
        chunks = [normalized[i : i + slice_size] for i in range(0, len(normalized), slice_size)]
        envelope = merge_shard_states([
            fold_normalized_charges(ch, f"mb-{i}", model.recipe_version, weights_by_key) for i, ch in enumerate(chunks)
        ])
        merged_buf = build_empty_grad_buffer(model.recipe_version, model.feature_dim())
        for chunk in chunks:
            merged_buf = accumulate_microbatch_grads(model, chunk, merged_buf, weights_by_key)
    else:
        envelope = merge_shard_states([fold_normalized_charges(normalized, "merged", model.recipe_version, weights_by_key)])
        merged_buf = accumulate_microbatch_grads(model, normalized, None, weights_by_key)
    rec = apply_grad_buffer(model, merged_buf, cfg)
    return ModeSnapshot(
        mode_name, rec.updated_model.model_digest, envelope.merged_state.state_digest,
        rec.updated_model.weights, rec.updated_model.bias, envelope.target_stats.mean,
        envelope.target_stats.variance, rec.active_count,
    )


def verify_five_mode_parity(
    charges: Sequence[ChlorinatorCharge],
    schema: NormalizationSchema,
    rule: ReactorSafetyRule,
    policy: WindowPolicy,
    config: Optional[AdvanceConfig] = None,
    slice_size: int = 7,
    shard_count: int = 4,
    tolerance: float = 1e-12,
    shuffle_seed: int = 2026,
) -> FiveModeParityReport:
    """Verify exact equivalence across single, micro-batch, merged, shuffled, and sharded modes."""
    cfg = config if config is not None else AdvanceConfig()
    slots, _ = ingest_charge_batch(charges, policy)
    norm_can, _ = normalize_slot_batch(slots, schema)
    wmap = weights_map_from_report(evaluate_charge_batch(norm_can, rule))
    model = build_initial_model(schema.recipe_version, len(schema.feature_order))

    snap_merged = _run_mode_snapshot("merged_batch", model, norm_can, wmap, cfg)
    snap_single = _run_mode_snapshot("single_charge", model, norm_can, wmap, cfg, slice_size=1)
    snap_micro = _run_mode_snapshot("micro_batch", model, norm_can, wmap, cfg, slice_size=slice_size)

    shuffled_raw = list(charges)
    random.Random(shuffle_seed).shuffle(shuffled_raw)
    shuf_norm, _ = normalize_slot_batch(ingest_charge_batch(shuffled_raw, policy)[0], schema)
    shuf_wmap = weights_map_from_report(evaluate_charge_batch(shuf_norm, rule))
    snap_shuf = _run_mode_snapshot("shuffled_order", model, shuf_norm, shuf_wmap, cfg, slice_size=max(2, slice_size - 2))

    shard_groups = [normalize_slot_batch(g, schema)[0] for g in partition_furnace_shards(slots, shard_count).values()]
    snap_shard = _run_mode_snapshot("sharded_split", model, norm_can, wmap, cfg, shard_groups=shard_groups)

    snaps = (snap_single, snap_micro, snap_merged, snap_shuf, snap_shard)
    max_w = max(abs(a - b) for s in snaps for a, b in zip(s.weights, snap_merged.weights))
    max_b = max(abs(s.bias - snap_merged.bias) for s in snaps)
    max_m = max(abs(s.target_mean - snap_merged.target_mean) for s in snaps)
    max_v = max(abs(s.target_variance - snap_merged.target_variance) for s in snaps)
    digests_ok = all(s.model_digest == snap_merged.model_digest and s.fold_digest == snap_merged.fold_digest for s in snaps)
    passed = digests_ok and max(max_w, max_b, max_m, max_v) <= tolerance
    return FiveModeParityReport(passed, digests_ok, max_w, max_b, max_m, max_v, tolerance, snaps)


def run_throughput_benchmark(
    num_charges: int = 600,
    slice_size: int = 16,
    schema: Optional[NormalizationSchema] = None,
    rule: Optional[ReactorSafetyRule] = None,
) -> PerfBenchReport:
    """Measure O(N) throughput, per-slice P95 latency, and tracemalloc peak memory."""
    base_ts = 1_745_000_000_000
    charges = generate_synthetic_charges(num_charges, seed=1408, base_ts_ms=base_ts, include_edge_cases=True)
    policy = WindowPolicy(base_ts - 60_000, base_ts + max(num_charges, 1) * 15_000 + 60_000)
    slots_all, _ = ingest_charge_batch(charges, policy)
    active_schema = schema or fit_versioned_schema(slots_all, "rcp-2026.04-v1")
    active_rule = rule or ReactorSafetyRule()
    model = build_initial_model(active_schema.recipe_version, len(active_schema.feature_order))
    slices = slice_canonical_microbatches(slots_all, slice_size=slice_size)

    tracemalloc.start()
    lat_ms: list[float] = []
    t0 = time.perf_counter()
    buf = build_empty_grad_buffer(active_schema.recipe_version, model.feature_dim())
    folds = []
    for sl in slices:
        s0 = time.perf_counter()
        norm_batch, _ = normalize_slot_batch(sl.slots, active_schema)
        wmap = weights_map_from_report(evaluate_charge_batch(norm_batch, active_rule))
        folds.append(fold_normalized_charges(norm_batch, sl.slice_id, active_schema.recipe_version, wmap))
        buf = accumulate_microbatch_grads(model, norm_batch, buf, wmap)
        lat_ms.append((time.perf_counter() - s0) * 1000.0)
    merge_shard_states(folds)
    apply_grad_buffer(model, buf, AdvanceConfig())
    total_ms = (time.perf_counter() - t0) * 1000.0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    ordered_lat = sorted(lat_ms)
    p95 = ordered_lat[min(len(ordered_lat) - 1, int(math.ceil(0.95 * len(ordered_lat))) - 1)] if ordered_lat else 0.0
    parity = verify_five_mode_parity(charges[: min(48, len(charges))], active_schema, active_rule, policy, slice_size=min(slice_size, 7))
    return PerfBenchReport(
        num_charges, slice_size, len(slices), total_ms,
        (num_charges / (total_ms / 1000.0)) if total_ms > 0.0 else 0.0, p95, peak_bytes / 1024.0, parity.parity_passed,
    )


def run_fault_replay_suite(
    schema: Optional[NormalizationSchema] = None, rule: Optional[ReactorSafetyRule] = None
) -> list[FaultReplayOutcome]:
    """Replay deterministic numerical, safety, and transactional fault scenarios."""
    base_ts = 1_745_000_000_000
    charges = generate_synthetic_charges(36, seed=1408, base_ts_ms=base_ts, include_edge_cases=True)
    policy = WindowPolicy(base_ts - 60_000, base_ts + 900_000)
    slots, _ = ingest_charge_batch(charges, policy)
    active_schema = schema or fit_versioned_schema(slots, "rcp-2026.04-v1")
    active_rule = rule or ReactorSafetyRule()

    parity = verify_five_mode_parity(charges, active_schema, active_rule, policy, slice_size=5)
    _, shifted_stats = fold_scalar_series([1e9 + float(d) for d in (1.0, 2.0, 3.0, 4.0, 5.0)])
    var_err = abs(shifted_stats.variance - 2.0)

    norm_v1, _ = normalize_slot_batch(slots[:6], active_schema)
    v2_raw = generate_synthetic_charges(4, seed=99, base_ts_ms=base_ts + 400_000, recipe_version="rcp-2026.05-v2", include_edge_cases=False)
    norm_v2, _ = normalize_slot_batch(ingest_charge_batch(v2_raw, policy)[0], active_schema)
    model = build_initial_model("rcp-2026.04-v1", len(active_schema.feature_order))
    buf = accumulate_microbatch_grads(model, norm_v2, accumulate_microbatch_grads(model, norm_v1))

    norm_all, _ = normalize_slot_batch(slots, active_schema)
    health = evaluate_charge_batch(norm_all, active_rule)

    repo = TitaniaRepository(":memory:")
    try:
        r1 = apply_grad_buffer(model, accumulate_microbatch_grads(model, norm_all[:10], None, weights_map_from_report(health)))
        c1 = repo.commit_checkpoint_atomic("idem-replay-1", "shard-r1", 0, r1, "fold-1", {"n": 10})
        c1_dup = repo.commit_checkpoint_atomic("idem-replay-1", "shard-r1", 0, r1, "fold-1", {"n": 10})
        conflict_caught = False
        try:
            repo.commit_checkpoint_atomic("idem-replay-2", "shard-r2", 0, r1, "fold-2", {"n": 10})
        except OptimisticLockConflict:
            conflict_caught = True
        retract = repo.retract_shard_atomic("shard-r1")
        repo_ok = (not c1.idempotent_replay) and c1_dup.idempotent_replay and conflict_caught and retract.checkpoint.revision == 2
    finally:
        repo.close()

    return [
        FaultReplayOutcome("five_mode_batch_invariance", parity.parity_passed, {"max_weight_diff": parity.max_weight_diff, "all_digests_identical": parity.all_digests_identical}),
        FaultReplayOutcome("large_offset_second_moment", var_err == 0.0, {"computed_variance": shifted_stats.variance, "expected_variance": 2.0, "abs_error": var_err}),
        FaultReplayOutcome("recipe_version_buffer_reset", buf.recipe_version == "rcp-2026.05-v2" and len(buf.reset_events) == 1 and buf.active_count == 4, {"final_version": buf.recipe_version, "reset_events": len(buf.reset_events)}),
        FaultReplayOutcome("sparger_safety_and_natural_rutile", health.blocked_count >= 2 and health.natural_rutile_preserved_count >= 1, health.as_dict()),
        FaultReplayOutcome("sqlite_idempotency_lock_and_retract", repo_ok, {"idempotent_replay": c1_dup.idempotent_replay, "optimistic_conflict_caught": conflict_caught, "post_retract_revision": retract.checkpoint.revision}),
    ]
