"""Versioned feedstock feature normalization, sentinel isolation, and extreme-scale guards."""

from .contracts import FEATURE_ORDER, FeatureAxisProfile, NormalizationSchema, NormalizedCharge, ScaleAudit
from .service import (
    fit_versioned_schema,
    load_schema_from_file,
    normalize_charge_slot,
    normalize_slot_batch,
    safe_l2_norm,
    safe_scale_deviation,
)

__all__ = [
    "FEATURE_ORDER", "FeatureAxisProfile", "NormalizationSchema", "NormalizedCharge", "ScaleAudit",
    "fit_versioned_schema", "load_schema_from_file", "normalize_charge_slot",
    "normalize_slot_batch", "safe_l2_norm", "safe_scale_deviation",
]
