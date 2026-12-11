"""Conversion residual reconciliation, five-mode parity verifier, and O(N) performance benchmark."""

from .contracts import FaultReplayOutcome, FiveModeParityReport, ModeSnapshot, PerfBenchReport, ResidualAudit
from .service import (
    audit_conversion_residuals, generate_synthetic_charges,
    run_fault_replay_suite, run_throughput_benchmark, verify_five_mode_parity,
)

__all__ = [
    "FaultReplayOutcome", "FiveModeParityReport", "ModeSnapshot", "PerfBenchReport", "ResidualAudit",
    "audit_conversion_residuals", "generate_synthetic_charges", "run_fault_replay_suite",
    "run_throughput_benchmark", "verify_five_mode_parity",
]
