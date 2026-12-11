"""Chlorinator charge intake, window clipping, hopper masking, and canonical slicing."""

from .contracts import ChargeSlice, ChlorinatorCharge, FeedSlot, WindowClipSummary, WindowPolicy
from .service import (
    build_canonical_key,
    classify_slot,
    ingest_charge_batch,
    parse_charge_dict,
    partition_furnace_shards,
    slice_canonical_microbatches,
)

__all__ = [
    "ChargeSlice", "ChlorinatorCharge", "FeedSlot", "WindowClipSummary", "WindowPolicy",
    "build_canonical_key", "classify_slot", "ingest_charge_batch", "parse_charge_dict",
    "partition_furnace_shards", "slice_canonical_microbatches",
]
