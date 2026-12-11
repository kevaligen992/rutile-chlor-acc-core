"""Service routines for deterministic version-locked micro-batch gradient accumulation."""

from __future__ import annotations

import hashlib
import math
from decimal import Decimal, localcontext
from typing import Mapping, Optional, Sequence

from rutile_chlor_acc.coke_normalize.contracts import NormalizedCharge
from rutile_chlor_acc.coke_normalize.service import safe_l2_norm
from rutile_chlor_acc.reactor_fold.contracts import FIXED_POINT_SCALE, WEIGHT_SCALE
from rutile_chlor_acc.reactor_fold.service import to_fixed_point, to_weight_fixed

from .contracts import AdvanceConfig, AdvanceReceipt, GradBuffer, VersionResetRecord, YieldModelState

_DEC_FP = Decimal(FIXED_POINT_SCALE)
_DEC_W = Decimal(WEIGHT_SCALE)


def _compute_model_digest(recipe_version: str, weights: Sequence[float], bias: float, step_index: int) -> str:
    parts = [recipe_version, str(step_index), f"{bias:.12f}", *(f"{v:.12f}" for v in weights)]
    return hashlib.sha256("|".join(parts).encode("ascii")).hexdigest()[:24]


def build_initial_model(
    recipe_version: str = "rcp-2026.04-v1",
    feature_dim: int = 6,
    initial_bias: float = 0.915,
    initial_weights: Optional[Sequence[float]] = None,
) -> YieldModelState:
    """Create a deterministic initial model state for TiCl4 conversion prediction."""
    if initial_weights is not None:
        if len(initial_weights) != feature_dim:
            raise ValueError(f"Expected {feature_dim} weights, got {len(initial_weights)}")
        w_tuple = tuple(float(v) for v in initial_weights)
    else:
        w_tuple = tuple(0.0 for _ in range(feature_dim))
    return YieldModelState(
        recipe_version, w_tuple, float(initial_bias), 0, _compute_model_digest(recipe_version, w_tuple, initial_bias, 0)
    )


def build_empty_grad_buffer(
    recipe_version: str,
    feature_dim: int = 6,
    reset_events: tuple[VersionResetRecord, ...] = (),
) -> GradBuffer:
    """Construct a zeroed fixed-point gradient buffer locked to recipe_version."""
    return GradBuffer(recipe_version, tuple(0 for _ in range(feature_dim)), 0, 0, 0, 0, 0, 0, reset_events)


def predict_conversion(model: YieldModelState, features: Sequence[float]) -> float:
    """Compute TiCl4 conversion rate prediction from normalized feedstock features."""
    if len(features) != len(model.weights):
        raise ValueError(f"Feature length {len(features)} != model dim {len(model.weights)}")
    return model.bias + sum(w * f for w, f in zip(model.weights, features))


def clip_gradient_vector(
    grad_weights: Sequence[float],
    grad_bias: float,
    max_norm: float,
) -> tuple[tuple[float, ...], float, float, float, bool]:
    """Scale gradient vector to max_norm using overflow-safe dyadic norm computation."""
    if max_norm <= 0.0:
        raise ValueError("max_norm must be positive")
    raw_norm = safe_l2_norm([*grad_weights, grad_bias])
    if raw_norm == 0.0 or not math.isfinite(raw_norm) or raw_norm <= max_norm:
        return tuple(grad_weights), grad_bias, raw_norm, raw_norm, False
    _, g_exp = math.frexp(raw_norm)
    _, m_exp = math.frexp(max_norm)
    shift = -max(g_exp, m_exp)
    ratio = math.ldexp(max_norm, shift) / math.ldexp(raw_norm, shift)
    clipped_w = tuple(val * ratio for val in grad_weights)
    clipped_b = grad_bias * ratio
    return clipped_w, clipped_b, raw_norm, safe_l2_norm([*clipped_w, clipped_b]), True


def accumulate_microbatch_grads(
    model: YieldModelState,
    charges: Sequence[NormalizedCharge],
    buffer: Optional[GradBuffer] = None,
    weights_by_key: Optional[Mapping[str, float]] = None,
) -> GradBuffer:
    """Accumulate weighted gradients in fixed-point integer slots with version-switch reset."""
    dim = model.feature_dim()
    cur = buffer if buffer is not None else build_empty_grad_buffer(model.recipe_version, dim)
    if cur.feature_dim() != dim:
        raise ValueError(f"GradBuffer dim {cur.feature_dim()} != model dim {dim}")

    grad_w = list(cur.grad_w_fp)
    grad_b, loss_sum, weight_fp = cur.grad_b_fp, cur.loss_sum_fp, cur.weight_fp
    active_count, padded_skipped, blocked_skipped = cur.active_count, cur.padded_skipped, cur.blocked_skipped
    active_version = cur.recipe_version
    resets = list(cur.reset_events)

    for item in sorted(charges, key=lambda elem: elem.sort_tuple):
        if not item.active_mask:
            padded_skipped += 1
            continue
        if item.recipe_version != active_version:
            resets.append(
                VersionResetRecord(active_version, item.recipe_version, active_count, weight_fp / WEIGHT_SCALE, item.canonical_key)
            )
            grad_w, grad_b, loss_sum, weight_fp, active_count = [0] * dim, 0, 0, 0, 0
            active_version = item.recipe_version

        sample_w = 1.0 if weights_by_key is None else float(weights_by_key.get(item.canonical_key, 1.0))
        w_int = to_weight_fixed(sample_w)
        if w_int == 0:
            blocked_skipped += 1
            continue

        residual = predict_conversion(model, item.features) - item.target_conversion
        weighted_res = sample_w * residual
        grad_b += to_fixed_point(weighted_res)
        loss_sum += to_fixed_point(0.5 * sample_w * residual * residual)
        for idx in range(dim):
            grad_w[idx] += to_fixed_point(weighted_res * item.features[idx])
        weight_fp += w_int
        active_count += 1

    return GradBuffer(
        active_version, tuple(grad_w), grad_b, loss_sum, weight_fp,
        active_count, padded_skipped, blocked_skipped, tuple(resets),
    )


def merge_grad_buffers(buffers: Sequence[GradBuffer]) -> GradBuffer:
    """Associative, commutative merge of same-version fixed-point gradient buffers."""
    if not buffers:
        raise ValueError("Cannot merge an empty sequence of GradBuffers")
    version, dim = buffers[0].recipe_version, buffers[0].feature_dim()
    grad_w = [0] * dim
    grad_b = loss_sum = weight_fp = active_count = padded_skipped = blocked_skipped = 0
    resets: list[VersionResetRecord] = []

    for buf in buffers:
        if buf.recipe_version != version or buf.feature_dim() != dim:
            raise ValueError(f"Incompatible GradBuffer merge: {buf.recipe_version}/{version}, dim {buf.feature_dim()}/{dim}")
        for idx in range(dim):
            grad_w[idx] += buf.grad_w_fp[idx]
        grad_b += buf.grad_b_fp
        loss_sum += buf.loss_sum_fp
        weight_fp += buf.weight_fp
        active_count += buf.active_count
        padded_skipped += buf.padded_skipped
        blocked_skipped += buf.blocked_skipped
        resets.extend(buf.reset_events)

    return GradBuffer(
        version, tuple(grad_w), grad_b, loss_sum, weight_fp,
        active_count, padded_skipped, blocked_skipped, tuple(resets),
    )


def apply_grad_buffer(
    model: YieldModelState,
    buffer: GradBuffer,
    config: Optional[AdvanceConfig] = None,
) -> AdvanceReceipt:
    """Finalize accumulated fixed-point gradients, clip norm, and advance model weights."""
    cfg = config if config is not None else AdvanceConfig()
    cfg.validate()

    target_version = buffer.recipe_version
    if target_version != model.recipe_version:
        base_weights, base_bias, base_step = tuple(0.0 for _ in range(model.feature_dim())), model.bias, 0
    else:
        base_weights, base_bias, base_step = model.weights, model.bias, model.step_index

    total_weight = buffer.weight_fp / WEIGHT_SCALE
    if buffer.is_empty() or total_weight < cfg.min_active_weight:
        unchanged = YieldModelState(
            target_version, base_weights, base_bias, base_step,
            _compute_model_digest(target_version, base_weights, base_bias, base_step),
        )
        zeros = tuple(0.0 for _ in range(model.feature_dim()))
        return AdvanceReceipt(
            unchanged, False, buffer.active_count, buffer.padded_skipped, buffer.blocked_skipped,
            total_weight, 0.0, 0.0, 0.0, False, zeros, 0.0, buffer.reset_events,
        )

    with localcontext() as ctx:
        ctx.prec = 64
        w_dec = Decimal(buffer.weight_fp) / _DEC_W
        mean_gw_raw = [
            float((Decimal(g_fp) / _DEC_FP) / w_dec) + cfg.l2_lambda * w_val
            for g_fp, w_val in zip(buffer.grad_w_fp, base_weights)
        ]
        mean_gb_raw = float((Decimal(buffer.grad_b_fp) / _DEC_FP) / w_dec)
        mean_loss = float((Decimal(buffer.loss_sum_fp) / _DEC_FP) / w_dec)

    clipped_w, clipped_b, raw_norm, clipped_norm, was_clipped = clip_gradient_vector(
        mean_gw_raw, mean_gb_raw, cfg.grad_clip_norm
    )
    next_weights = tuple(w_val - cfg.learning_rate * g_val for w_val, g_val in zip(base_weights, clipped_w))
    next_bias = base_bias - cfg.learning_rate * clipped_b
    next_step = base_step + 1
    updated = YieldModelState(
        target_version, next_weights, next_bias, next_step,
        _compute_model_digest(target_version, next_weights, next_bias, next_step),
    )
    return AdvanceReceipt(
        updated, True, buffer.active_count, buffer.padded_skipped, buffer.blocked_skipped,
        total_weight, mean_loss, raw_norm, clipped_norm, was_clipped, clipped_w, clipped_b, buffer.reset_events,
    )
