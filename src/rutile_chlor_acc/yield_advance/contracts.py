"""Contracts for version-locked TiCl4 conversion regression state and gradient buffers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class AdvanceConfig:
    """Hyperparameters governing weighted ridge regression steps and clipping."""

    learning_rate: float = 0.045
    l2_lambda: float = 0.002
    grad_clip_norm: float = 2.5
    min_active_weight: float = 1e-9

    def validate(self) -> None:
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        if self.l2_lambda < 0.0:
            raise ValueError("l2_lambda must be non-negative")
        if self.grad_clip_norm <= 0.0:
            raise ValueError("grad_clip_norm must be positive")


@dataclass(frozen=True)
class YieldModelState:
    """Version-locked linear regression weights for fluidized-bed TiCl4 conversion."""

    recipe_version: str
    weights: tuple[float, ...]
    bias: float
    step_index: int = 0
    model_digest: str = ""

    def feature_dim(self) -> int:
        return len(self.weights)

    def as_dict(self) -> dict[str, Any]:
        return {
            "recipe_version": self.recipe_version,
            "weights": list(self.weights),
            "bias": self.bias,
            "step_index": self.step_index,
            "model_digest": self.model_digest,
        }


@dataclass(frozen=True)
class VersionResetRecord:
    """Audit event emitted when a recipe version transition flushes stale buffered gradients."""

    previous_version: str
    next_version: str
    discarded_active_count: int
    discarded_weight: float
    trigger_key: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "previous_version": self.previous_version,
            "next_version": self.next_version,
            "discarded_active_count": self.discarded_active_count,
            "discarded_weight": self.discarded_weight,
            "trigger_key": self.trigger_key,
        }


@dataclass(frozen=True)
class GradBuffer:
    """Exact fixed-point integer gradient accumulator locked to a single recipe version."""

    recipe_version: str
    grad_w_fp: tuple[int, ...]
    grad_b_fp: int = 0
    loss_sum_fp: int = 0
    weight_fp: int = 0
    active_count: int = 0
    padded_skipped: int = 0
    blocked_skipped: int = 0
    reset_events: tuple[VersionResetRecord, ...] = field(default_factory=tuple)

    def feature_dim(self) -> int:
        return len(self.grad_w_fp)

    def is_empty(self) -> bool:
        return self.active_count == 0 or self.weight_fp == 0


@dataclass(frozen=True)
class AdvanceReceipt:
    """Result of applying a finalized gradient buffer to advance YieldModelState."""

    updated_model: YieldModelState
    applied: bool
    active_count: int
    padded_skipped: int
    blocked_skipped: int
    total_weight: float
    mean_loss: float
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    mean_grad_weights: tuple[float, ...]
    mean_grad_bias: float
    reset_events: tuple[VersionResetRecord, ...] = field(default_factory=tuple)

    def as_dict(self) -> dict[str, Any]:
        return {
            "applied": self.applied,
            "recipe_version": self.updated_model.recipe_version,
            "step_index": self.updated_model.step_index,
            "model_digest": self.updated_model.model_digest,
            "active_count": self.active_count,
            "padded_skipped": self.padded_skipped,
            "blocked_skipped": self.blocked_skipped,
            "total_weight": self.total_weight,
            "mean_loss": self.mean_loss,
            "raw_grad_norm": self.raw_grad_norm,
            "clipped_grad_norm": self.clipped_grad_norm,
            "was_clipped": self.was_clipped,
            "reset_count": len(self.reset_events),
        }
