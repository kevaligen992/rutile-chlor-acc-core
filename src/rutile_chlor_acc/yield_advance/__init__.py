"""Version-locked TiCl4 conversion micro-batch gradient accumulation and clipped weight advance."""

from .contracts import AdvanceConfig, AdvanceReceipt, GradBuffer, VersionResetRecord, YieldModelState
from .service import (
    accumulate_microbatch_grads, apply_grad_buffer, build_empty_grad_buffer,
    build_initial_model, clip_gradient_vector, merge_grad_buffers, predict_conversion,
)

__all__ = [
    "AdvanceConfig", "AdvanceReceipt", "GradBuffer", "VersionResetRecord", "YieldModelState",
    "accumulate_microbatch_grads", "apply_grad_buffer", "build_empty_grad_buffer",
    "build_initial_model", "clip_gradient_vector", "merge_grad_buffers", "predict_conversion",
]
