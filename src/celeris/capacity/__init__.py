"""Orthogonal SSOT Capacity & Admission Control Plane (`celeris.capacity`)."""
from __future__ import annotations

from celeris.capacity.admission import AdmissionDecision, AdmissionGate
from celeris.capacity.pool_controller import PoolCapacityController
from celeris.capacity.prefill_retry import PrefillBatchRetryController
from celeris.capacity.vram_probe import (
    VramProbe,
    VramSnapshot,
    paged_pool_free_bytes,
    read_process_vram_budget_gib,
    resolve_cuda_device,
)

__all__ = [
    "AdmissionDecision",
    "AdmissionGate",
    "PoolCapacityController",
    "PrefillBatchRetryController",
    "VramProbe",
    "VramSnapshot",
    "paged_pool_free_bytes",
    "read_process_vram_budget_gib",
    "resolve_cuda_device",
]
