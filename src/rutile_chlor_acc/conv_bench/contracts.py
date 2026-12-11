"""Contracts for conversion residual auditing, five-mode parity verification, and benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ResidualAudit:
    """Pre-step and post-step weighted TiCl4 conversion residual reconciliation."""

    active_count: int
    total_weight: float
    pre_mae: float
    post_mae: float
    pre_rmse: float
    post_rmse: float
    pre_mean_residual: float
    post_mean_residual: float
    rmse_delta: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "active_count": self.active_count, "total_weight": self.total_weight,
            "pre_mae": self.pre_mae, "post_mae": self.post_mae,
            "pre_rmse": self.pre_rmse, "post_rmse": self.post_rmse,
            "pre_mean_residual": self.pre_mean_residual,
            "post_mean_residual": self.post_mean_residual, "rmse_delta": self.rmse_delta,
        }


@dataclass(frozen=True)
class ModeSnapshot:
    """Captured model and moment digest for one execution mode."""

    mode_name: str
    model_digest: str
    fold_digest: str
    weights: tuple[float, ...]
    bias: float
    target_mean: float
    target_variance: float
    active_count: int


@dataclass(frozen=True)
class FiveModeParityReport:
    """Equivalence check across single, micro-batch, merged, shuffled, and sharded modes."""

    parity_passed: bool
    all_digests_identical: bool
    max_weight_diff: float
    max_bias_diff: float
    max_moment_mean_diff: float
    max_moment_var_diff: float
    tolerance: float
    modes: tuple[ModeSnapshot, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "parity_passed": self.parity_passed, "all_digests_identical": self.all_digests_identical,
            "max_weight_diff": self.max_weight_diff, "max_bias_diff": self.max_bias_diff,
            "max_moment_mean_diff": self.max_moment_mean_diff, "max_moment_var_diff": self.max_moment_var_diff,
            "tolerance": self.tolerance,
            "modes": [
                {"mode_name": m.mode_name, "model_digest": m.model_digest, "fold_digest": m.fold_digest,
                 "active_count": m.active_count, "bias": m.bias}
                for m in self.modes
            ],
        }


@dataclass(frozen=True)
class PerfBenchReport:
    """O(N) throughput, P95 latency, and tracemalloc memory telemetry."""

    charges_processed: int
    slice_size: int
    slice_count: int
    total_ms: float
    throughput_charges_per_sec: float
    p95_ms: float
    peak_kb: float
    parity_passed: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "charges_processed": self.charges_processed, "slice_size": self.slice_size,
            "slice_count": self.slice_count, "total_ms": round(self.total_ms, 3),
            "throughput_charges_per_sec": round(self.throughput_charges_per_sec, 2),
            "p95_ms": round(self.p95_ms, 4), "peak_kb": round(self.peak_kb, 2),
            "parity_passed": self.parity_passed,
        }


@dataclass(frozen=True)
class FaultReplayOutcome:
    """Outcome of a single deterministic fault-replay scenario."""

    scenario: str
    passed: bool
    details: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {"scenario": self.scenario, "passed": self.passed, "details": self.details}
