"""Celeris fused Triton decode kernels (`celeris.kernels`)."""
from __future__ import annotations

from celeris.kernels.triton_decode import (
    _get_triton_rwkv7_decode_inplace_kernel,
    _get_triton_token_shift_step1_kernel,
    _run_triton_rwkv7_decode_step1_inplace,
    _run_triton_token_shift_step1_inplace,
    _verify_triton_rwkv7_decode_inplace,
    _verify_triton_token_shift_step1,
)

__all__ = [
    "_get_triton_rwkv7_decode_inplace_kernel",
    "_get_triton_token_shift_step1_kernel",
    "_run_triton_rwkv7_decode_step1_inplace",
    "_run_triton_token_shift_step1_inplace",
    "_verify_triton_rwkv7_decode_inplace",
    "_verify_triton_token_shift_step1",
]
