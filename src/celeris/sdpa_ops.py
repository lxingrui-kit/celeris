"""Zero-FA2-Modification GQA-Safe SDPA & Sparse/Subset Causal Attention Primitives.

Provides three algorithm-agnostic building blocks shared across Celeris internals and white-box
research workflows (sparse prefill, read-only global lifelines, token pruning, chunked continuation):

  1. `sdpa_gqa_safe`: Unmodified PyTorch SDPA that NEVER silently falls back to slow O(L^2) MATH
     attention when `enable_gqa=True` is combined with a 2D/4D `attn_mask` or unsupported head_dim.
  2. `tiled_zero_copy_gqa_causal`: Memory-bounded (<= 64 MiB default) tiled 4D GQA BF16/FP16
     Tensor-Core exact causal (and optional sliding-window) attention for small query subsets
     (`N_q <= 128`, 1D or batched 2D `q_positions`), with ZERO `repeat_interleave` K/V copies.
  3. `build_subset_causal_block_mask` + `sparse_causal_attn`: 3-tier zero-FA2-mod dispatcher
     (`tiled_zero_copy_gqa_causal` -> `torch.compile(flex_attention, dynamic=True)` with
     forward-only shared `BlockMask` -> `sdpa_gqa_safe` fallback).
"""
from __future__ import annotations

import math
from typing import Any

from celeris.runtime_hooks import needs_autograd

try:
    import torch as _torch  # type: ignore[import-not-found]
    import torch.nn.functional as _F  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    _torch = None  # type: ignore[assignment]
    _F = None  # type: ignore[assignment]


_NATIVE_GQA_CAUSAL_SDPA_CACHE: dict[tuple[int, int, str], bool] = {}
_FLEX_ATTN_COMPILED: Any = None
_FLEX_ATTN_CHECKED: bool = False
_FLEX_ATTN_OK: bool = False


def _require_torch() -> tuple[Any, Any]:
    global _torch, _F
    if _torch is None:
        import torch  # type: ignore[import-not-found]
        import torch.nn.functional as F  # type: ignore[import-not-found]

        _torch = torch
        _F = F
    return _torch, _F


def can_use_native_gqa_causal_sdpa(
    hq: int,
    hk: int,
    hd: int,
    device: Any,
    dtype: Any | None = None,
) -> bool:
    """Detect once per `(head_dim, dev_idx, dtype)` whether fused Flash/cuDNN/MemEff SDPA supports
    `enable_gqa=True` for unmasked `is_causal=True` (without silently dropping to eager MATH!).
    """
    if int(hq) == int(hk):
        return True
    torch, F = _require_torch()
    dev = device if isinstance(device, torch.device) else torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return False

    from celeris.introspect import sdpa_gqa_needs_repeat_kv

    if sdpa_gqa_needs_repeat_kv(int(hd)):
        return False

    dt = dtype if dtype is not None else torch.bfloat16
    if dt not in (torch.bfloat16, torch.float16, torch.float32):
        dt = torch.bfloat16
    dev_idx = int(dev.index if dev.index is not None else torch.cuda.current_device())
    key = (int(hd), dev_idx, str(dt))
    cached = _NATIVE_GQA_CAUSAL_SDPA_CACHE.get(key)
    if cached is not None:
        return cached

    ok = False
    try:
        import warnings
        from torch.nn.attention import SDPBackend, sdpa_kernel  # type: ignore[import-not-found]

        probe_g = max(2, int(hq) // max(1, int(hk)))
        probe_hk = min(int(hk), 2)
        probe_hq = probe_hk * probe_g
        with warnings.catch_warnings(), torch.no_grad():
            warnings.simplefilter("ignore", UserWarning)
            q_t = torch.empty((1, probe_hq, 16, int(hd)), device=dev, dtype=dt)
            k_t = torch.empty((1, probe_hk, 16, int(hd)), device=dev, dtype=dt)
            v_t = torch.empty((1, probe_hk, 16, int(hd)), device=dev, dtype=dt)
            for bk in (SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION):
                try:
                    with sdpa_kernel(bk):
                        F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=True, enable_gqa=True)
                    ok = True
                    break
                except (RuntimeError, TypeError):
                    continue
            del q_t, k_t, v_t
    except (ImportError, RuntimeError):
        ok = False

    _NATIVE_GQA_CAUSAL_SDPA_CACHE[key] = ok
    return ok


def sdpa_gqa_safe(
    q: Any,
    k: Any,
    v: Any,
    *,
    is_causal: bool = True,
    attn_mask: Any | None = None,
    scale: float | None = None,
    dropout_p: float = 0.0,
) -> Any:
    """GQA-safe PyTorch SDPA that NEVER silently falls back to slow MATH SDPA.

    - Uses zero-copy `enable_gqa=True` ONLY when `attn_mask is None`, `is_causal=True`, and the
      live CUDA device/dtype/head_dim is verified to hit Flash/cuDNN/MemEff with `enable_gqa=True`.
    - Whenever `attn_mask is not None` (or `not is_causal` or unsupported head_dim), expands `K/V`
      first so Flash/MemEff remain eligible and PyTorch never silently drops to O(L^2) MATH.
    """
    _, F = _require_torch()
    hq, hk = int(q.shape[1]), int(k.shape[1])
    hd = int(q.shape[-1])
    if hq != hk:
        use_native = (
            attn_mask is None
            and bool(is_causal)
            and float(dropout_p) == 0.0
            and can_use_native_gqa_causal_sdpa(hq, hk, hd, q.device, q.dtype)
        )
        if use_native:
            return F.scaled_dot_product_attention(
                q, k, v, dropout_p=0.0, is_causal=True, scale=scale, enable_gqa=True
            )
        g = hq // hk
        k = k.repeat_interleave(g, dim=1)
        v = v.repeat_interleave(g, dim=1)
    if attn_mask is not None:
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=float(dropout_p), is_causal=False, scale=scale
        )
    return F.scaled_dot_product_attention(
        q, k, v, dropout_p=float(dropout_p), is_causal=bool(is_causal), scale=scale
    )


def tiled_zero_copy_gqa_causal(
    q: Any,
    k: Any,
    v: Any,
    q_positions: Any,
    *,
    scale: float | None = None,
    sliding_window: int | None = None,
    max_score_elems: int = 16_777_216,
) -> Any:
    """Memory-bounded tiled Zero-Copy 4D GQA exact causal (and optional SWA) attention for small `N_q`.

    Computes `[B, H_k, g * N_q, D_k] @ [B, H_k, D_k, L]` directly on BF16/FP16 Tensor Cores with
    FP32 softmax accumulation, ZERO `repeat_interleave` K/V copies, ZERO 4D SDPA MATH fallback,
    and strictly bounded transient score memory (`<= max_score_elems * 4` bytes, default ~64 MiB).

    Args:
        q: `[B, H_q, N_q, D_k]`
        k: `[B, H_k, L, D_k]`
        v: `[B, H_k, L, D_v]`
        q_positions: `[N_q]` (shared across batch) or `[B, N_q]` (per-item KV position index)
        scale: Attention scale; defaults to `D_k ** -0.5`.
        sliding_window: Optional positive sliding window size (`kv_pos > q_pos - sliding_window`).
        max_score_elems: Peak FP32 score tensor element cap for automatic `N_q` tiling.
    """
    torch, _ = _require_torch()
    bsz, hq, n_q, d_k = int(q.shape[0]), int(q.shape[1]), int(q.shape[2]), int(q.shape[3])
    hk, kv_len, d_v = int(k.shape[1]), int(k.shape[2]), int(v.shape[-1])
    g = max(1, hq // max(1, hk))
    eff_scale = float(scale) if scale is not None else (1.0 / math.sqrt(float(d_k)))
    sw = int(sliding_window) if (sliding_window is not None and int(sliding_window) > 0) else 0
    dev = q.device

    k_pos = torch.arange(kv_len, dtype=torch.long, device=dev)
    k_t = k.transpose(-1, -2)  # [B, H_k, D_k, L] zero-copy view
    is_2d = int(q_positions.ndim) == 2

    per_q_elems = max(1, bsz * hq * kv_len)
    q_tile = max(1, min(n_q, int(max_score_elems) // per_q_elems))
    grad_mode = needs_autograd(q, k, v)

    def _run_tile(q_sub: Any, qp_sub: Any) -> Any:
        nq_i = int(q_sub.shape[2])
        q_g = q_sub.reshape(bsz, hk, g * nq_i, d_k)
        scores = torch.matmul(q_g, k_t).float() * eff_scale
        scores = scores.view(bsz, hk, g, nq_i, kv_len)
        if not is_2d:
            mask = k_pos.unsqueeze(0) <= qp_sub.unsqueeze(1)  # [nq_i, L]
            if sw > 0:
                mask = mask & (k_pos.unsqueeze(0) > (qp_sub.unsqueeze(1) - sw))
            m_view = ~mask.view(1, 1, 1, nq_i, kv_len)
        else:
            mask = k_pos.view(1, 1, kv_len) <= qp_sub.unsqueeze(-1)  # [B, nq_i, L]
            if sw > 0:
                mask = mask & (k_pos.view(1, 1, kv_len) > (qp_sub.unsqueeze(-1) - sw))
            m_view = ~mask.view(bsz, 1, 1, nq_i, kv_len)
        if grad_mode:
            scores = scores.masked_fill(m_view, float("-inf"))
        else:
            scores.masked_fill_(m_view, float("-inf"))
        probs = torch.softmax(scores, dim=-1).to(dtype=v.dtype).view(bsz, hk, g * nq_i, kv_len)
        return torch.matmul(probs, v).view(bsz, hq, nq_i, d_v)

    if q_tile >= n_q:
        return _run_tile(q, q_positions)

    if grad_mode:
        chunks = []
        for qs in range(0, n_q, q_tile):
            qe = min(n_q, qs + q_tile)
            qp_slice = q_positions[:, qs:qe] if is_2d else q_positions[qs:qe]
            chunks.append(_run_tile(q[:, :, qs:qe, :], qp_slice))
        return torch.cat(chunks, dim=2)

    out = torch.empty((bsz, hq, n_q, d_v), dtype=v.dtype, device=dev)
    for qs in range(0, n_q, q_tile):
        qe = min(n_q, qs + q_tile)
        qp_slice = q_positions[:, qs:qe] if is_2d else q_positions[qs:qe]
        out[:, :, qs:qe, :] = _run_tile(q[:, :, qs:qe, :], qp_slice)
    return out


def _get_flex_attention_compiled() -> Any | None:
    """Return process-wide `torch.compile(flex_attention, dynamic=True)` singleton or None."""
    global _FLEX_ATTN_COMPILED, _FLEX_ATTN_CHECKED, _FLEX_ATTN_OK
    if _FLEX_ATTN_CHECKED:
        return _FLEX_ATTN_COMPILED if _FLEX_ATTN_OK else None
    _FLEX_ATTN_CHECKED = True
    try:
        torch, _ = _require_torch()
        from torch.nn.attention.flex_attention import flex_attention  # type: ignore[import-not-found]

        _FLEX_ATTN_COMPILED = torch.compile(flex_attention, dynamic=True)
        _FLEX_ATTN_OK = True
    except (ImportError, RuntimeError):
        _FLEX_ATTN_COMPILED = None
        _FLEX_ATTN_OK = False
    return _FLEX_ATTN_COMPILED


def build_subset_causal_block_mask(
    q_positions: Any,
    kv_len: int,
    *,
    block_size: int = 128,
    include_backward: bool = False,
) -> Any:
    """Build a PyTorch native `BlockMask` for `kv_idx <= q_positions[q_idx]`.

    By default (`include_backward=False`), skips backward `q_num_blocks` / `q_indices` construction
    (`~1 ms`, ZERO `[N_q, L]` 4D mask), suitable for sharing across all deep FullAttn layers during
    inference. Set `include_backward=True` to populate transpose block indices for FlexAttention backward.
    Supports sorted `q_positions` of shape `[N_q]` (1D) or `[B, N_q]` (2D batched).
    """
    torch, F = _require_torch()
    from torch.nn.attention.flex_attention import BlockMask  # type: ignore[import-not-found]

    dev = q_positions.device
    is_batched = int(q_positions.ndim) == 2
    q_len = int(q_positions.shape[-1])
    bs = int(block_size)
    q_blocks = (q_len + bs - 1) // bs
    kv_blocks = (int(kv_len) + bs - 1) // bs

    q_starts = torch.arange(q_blocks, device=dev) * bs
    q_ends = (q_starts + bs - 1).clamp_max(max(0, q_len - 1))
    kv_starts = torch.arange(kv_blocks, device=dev) * bs
    kv_ends = kv_starts + bs - 1

    a2d = q_positions if is_batched else q_positions.unsqueeze(0)  # [B, N_q]
    min_pos = a2d.index_select(1, q_starts)  # [B, Q_blk]
    max_pos = a2d.index_select(1, q_ends)    # [B, Q_blk]

    full_mask = kv_ends.view(1, 1, kv_blocks) <= min_pos.unsqueeze(-1)
    any_mask = kv_starts.view(1, 1, kv_blocks) <= max_pos.unsqueeze(-1)
    partial_mask = any_mask & (~full_mask)

    def _pack(bm_3d: Any) -> tuple[Any, Any]:
        num = bm_3d.sum(dim=-1, dtype=torch.int32)
        idx = torch.argsort((~bm_3d).to(torch.int8), dim=-1, stable=True).to(torch.int32)
        return num.unsqueeze(1).contiguous(), idx.unsqueeze(1).contiguous()

    kv_num, kv_idx = _pack(partial_mask)
    full_num, full_idx = _pack(full_mask)
    if include_backward:
        q_num, q_idx = _pack(partial_mask.transpose(-1, -2))
        full_q_num, full_q_idx = _pack(full_mask.transpose(-1, -2))
    else:
        q_num = q_idx = full_q_num = full_q_idx = None

    pad_len = q_blocks * bs - q_len
    a_pad = F.pad(a2d, (0, pad_len), value=-1) if pad_len > 0 else a2d

    if is_batched:

        def mask_mod(b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
            return kv_idx <= a_pad[b, q_idx]
    else:
        a_pad_1d = a_pad[0]

        def mask_mod(b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
            return kv_idx <= a_pad_1d[q_idx]

    return BlockMask(
        seq_lengths=(q_len, int(kv_len)),
        kv_num_blocks=kv_num,
        kv_indices=kv_idx,
        full_kv_num_blocks=full_num,
        full_kv_indices=full_idx,
        q_num_blocks=q_num,
        q_indices=q_idx,
        full_q_num_blocks=full_q_num,
        full_q_indices=full_q_idx,
        BLOCK_SIZE=(bs, bs),
        mask_mod=mask_mod,
    )


def sparse_causal_attn(
    q: Any,
    k: Any,
    v: Any,
    q_positions: Any | None = None,
    *,
    scale: float | None = None,
    sliding_window: int | None = None,
    block_mask: Any | None = None,
    use_flex: bool = True,
    small_q_threshold: int = 128,
    max_score_elems: int = 16_777_216,
) -> Any:
    """Zero-FA2-mod exact causal attention over arbitrary sorted query positions `q_positions`.

    3-tier automatic dispatch (100% mathematically exact, zero custom CUDA extensions):
      1. `q_positions is None` (and no SWA): `sdpa_gqa_safe(..., is_causal=True)` (native Flash/cuDNN).
      2. `N_q <= small_q_threshold` or `L < 128`: `tiled_zero_copy_gqa_causal` (0 compile, 0 repeat_kv).
      3. Medium/large `N_q`: `torch.compile(flex_attention, dynamic=True)` with `BlockMask` (auto-disables
         cleanly on `RuntimeError`), falling back to GQA-safe `sdpa_gqa_safe` (never silent MATH).
    """
    global _FLEX_ATTN_OK
    torch, _ = _require_torch()
    hq, n_q, d_k = int(q.shape[1]), int(q.shape[2]), int(q.shape[3])
    hk, kv_len = int(k.shape[1]), int(k.shape[2])
    eff_scale = float(scale) if scale is not None else (1.0 / math.sqrt(float(d_k)))
    sw = int(sliding_window) if (sliding_window is not None and int(sliding_window) > 0) else 0

    if q_positions is None and sw <= 0 and n_q == kv_len:
        return sdpa_gqa_safe(q, k, v, is_causal=True, scale=eff_scale)

    if q_positions is None:
        q_positions = torch.arange(kv_len - n_q, kv_len, dtype=torch.long, device=q.device)

    if n_q <= int(small_q_threshold) or kv_len < 128:
        return tiled_zero_copy_gqa_causal(
            q,
            k,
            v,
            q_positions,
            scale=eff_scale,
            sliding_window=(sw if sw > 0 else None),
            max_score_elems=max_score_elems,
        )

    grad_mode = needs_autograd(q, k, v)
    flex_bwd_ok = (not grad_mode) or (block_mask is not None and getattr(block_mask, "q_num_blocks", None) is not None)
    if use_flex and flex_bwd_ok and sw <= 0 and q.is_cuda:
        flex_fn = _get_flex_attention_compiled()
        if flex_fn is not None:
            try:
                bm = (
                    block_mask
                    if block_mask is not None
                    else build_subset_causal_block_mask(q_positions, kv_len, block_size=128)
                )
                return flex_fn(q, k, v, block_mask=bm, scale=eff_scale, enable_gqa=(hq != hk))
            except RuntimeError:  # vr-lint-allow: fallback from FlexAttention inductor/triton runtime error to GQA-safe SDPA
                _FLEX_ATTN_OK = False

    # Safe fallback: GQA-safe expanded SDPA (never silently drops enable_gqa + 4D mask to MATH!)
    k_pos = torch.arange(kv_len, dtype=torch.long, device=q.device)
    if int(q_positions.ndim) == 2:
        cmask = k_pos.view(1, 1, kv_len) <= q_positions.unsqueeze(-1)
        if sw > 0:
            cmask = cmask & (k_pos.view(1, 1, kv_len) > (q_positions.unsqueeze(-1) - sw))
        cmask = cmask.unsqueeze(1)  # [B, 1, N_q, L]
    else:
        cmask = k_pos.unsqueeze(0) <= q_positions.unsqueeze(1)
        if sw > 0:
            cmask = cmask & (k_pos.unsqueeze(0) > (q_positions.unsqueeze(1) - sw))
        cmask = cmask.unsqueeze(0).unsqueeze(0)  # [1, 1, N_q, L]
    return sdpa_gqa_safe(q, k, v, is_causal=False, attn_mask=cmask, scale=eff_scale)


__all__ = [
    "build_subset_causal_block_mask",
    "can_use_native_gqa_causal_sdpa",
    "sdpa_gqa_safe",
    "sparse_causal_attn",
    "tiled_zero_copy_gqa_causal",
]
