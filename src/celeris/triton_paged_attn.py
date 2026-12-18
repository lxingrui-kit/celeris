"""Batched zero-copy Paged GQA Decode kernels (FlashInfer CSR + Triton Paged-GQA).

Both paths read KV directly from `KVBlockPool` (`[num_blocks, H_kv, block_size, D_h]`) via
GPU-resident block tables — ZERO dense gather allocation, 1 GPU kernel launch for the entire
batch `B`, and 100% compatible with CUDA Graph capture.
"""
from __future__ import annotations

import math
from typing import Any

try:
    import triton  # type: ignore[import-not-found]
    import triton.language as tl  # type: ignore[import-not-found]

    HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False

_HAS_FLASHINFER: bool | None = None


def flashinfer_available() -> bool:
    global _HAS_FLASHINFER
    if _HAS_FLASHINFER is None:
        try:
            import flashinfer  # type: ignore[import-not-found]  # noqa: F401

            _HAS_FLASHINFER = True
        except Exception:
            _HAS_FLASHINFER = False
    return _HAS_FLASHINFER


if HAS_TRITON:

    @triton.jit
    def _paged_gqa_decode_kernel(
        Q_ptr,
        K_pool_ptr,
        V_pool_ptr,
        BT_ptr,
        SEQLENS_ptr,
        OUT_ptr,
        stride_qb,
        stride_qh,
        stride_qd,
        stride_kp_blk,
        stride_kp_h,
        stride_kp_s,
        stride_kp_d,
        stride_vp_blk,
        stride_vp_h,
        stride_vp_s,
        stride_vp_d,
        stride_bt_b,
        stride_bt_m,
        stride_ob,
        stride_oh,
        stride_od,
        sm_scale,
        G_GROUPS: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        """One program per `(batch_idx, q_head_idx)` streaming online-softmax across paged KV blocks."""
        b_idx = tl.program_id(0)
        qh_idx = tl.program_id(1)
        kvh_idx = qh_idx // G_GROUPS

        seq_len = tl.load(SEQLENS_ptr + b_idx)
        offs_d = tl.arange(0, HEAD_DIM)
        q_off = b_idx * stride_qb + qh_idx * stride_qh + offs_d * stride_qd
        q = tl.load(Q_ptr + q_off).to(tl.float32)

        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

        num_pages = (seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE
        offs_s = tl.arange(0, BLOCK_SIZE)

        for p_idx in range(0, num_pages):
            bid = tl.load(BT_ptr + b_idx * stride_bt_b + p_idx * stride_bt_m).to(tl.int64)
            tok_pos = p_idx * BLOCK_SIZE + offs_s
            valid = tok_pos < seq_len

            k_ptrs = (
                K_pool_ptr
                + bid * stride_kp_blk
                + kvh_idx * stride_kp_h
                + offs_s[:, None] * stride_kp_s
                + offs_d[None, :] * stride_kp_d
            )
            k = tl.load(k_ptrs, mask=valid[:, None], other=0.0).to(tl.float32)

            qk = tl.sum(k * q[None, :], axis=1) * sm_scale
            qk = tl.where(valid, qk, -float("inf"))

            m_new = tl.maximum(m_i, tl.max(qk, axis=0))
            alpha = tl.exp(m_i - m_new)
            p = tl.where(valid, tl.exp(qk - m_new), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=0)

            v_ptrs = (
                V_pool_ptr
                + bid * stride_vp_blk
                + kvh_idx * stride_vp_h
                + offs_s[:, None] * stride_vp_s
                + offs_d[None, :] * stride_vp_d
            )
            v = tl.load(v_ptrs, mask=valid[:, None], other=0.0).to(tl.float32)
            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
            m_i = m_new

        out = tl.where(l_i > 0.0, acc / l_i, 0.0)
        o_off = b_idx * stride_ob + qh_idx * stride_oh + offs_d * stride_od
        tl.store(OUT_ptr + o_off, out.to(OUT_ptr.dtype.element_ty))


def triton_paged_gqa_decode(
    query: Any,  # [B, H_q, 1, D]
    k_pool: Any,  # [num_blocks, H_kv, block_size, D]
    v_pool: Any,  # [num_blocks, H_kv, block_size, D]
    block_table_gpu: Any,  # [B, max_blocks] int32
    seq_lens_gpu: Any,  # [B] int32
    *,
    scale: float | None = None,
) -> Any | None:
    """Launch 1 batched zero-copy Triton Paged-GQA decode kernel returning `[B, 1, H_q, D]` (or None)."""
    if not HAS_TRITON:
        return None
    import torch  # type: ignore[import-not-found]

    if not query.is_cuda:
        return None
    bsz, h_q, q_len, d_h = query.shape
    if q_len != 1:
        return None
    h_kv = int(k_pool.shape[1])
    block_size = int(k_pool.shape[2])
    if (
        int(v_pool.shape[-1]) != d_h
        or d_h > 256
        or (d_h & (d_h - 1)) != 0
        or (block_size & (block_size - 1)) != 0
    ):
        return None
    if h_q % h_kv != 0:
        return None
    # Triton `fp8e4nv` (`torch.float8_e4m3fn`) requires Ada/Hopper+ (`sm >= 89`); fall back cleanly on Ampere sm80!
    fp8_e4m3 = getattr(torch, "float8_e4m3fn", None)
    if fp8_e4m3 is not None and (k_pool.dtype == fp8_e4m3 or v_pool.dtype == fp8_e4m3):
        try:
            major, minor = torch.cuda.get_device_capability(query.device)
            if (major * 10 + minor) < 89:
                return None
        except Exception:
            return None

    q_3d = query[:, :, 0, :].contiguous()  # [B, H_q, D]
    out_3d = torch.empty_like(q_3d)
    sm_scale = float(scale) if scale is not None else (1.0 / math.sqrt(float(d_h)))
    grid = (bsz, h_q)
    try:
        _paged_gqa_decode_kernel[grid](
            q_3d,
            k_pool,
            v_pool,
            block_table_gpu,
            seq_lens_gpu,
            out_3d,
            q_3d.stride(0),
            q_3d.stride(1),
            q_3d.stride(2),
            k_pool.stride(0),
            k_pool.stride(1),
            k_pool.stride(2),
            k_pool.stride(3),
            v_pool.stride(0),
            v_pool.stride(1),
            v_pool.stride(2),
            v_pool.stride(3),
            block_table_gpu.stride(0),
            block_table_gpu.stride(1),
            out_3d.stride(0),
            out_3d.stride(1),
            out_3d.stride(2),
            sm_scale,
            G_GROUPS=h_q // h_kv,
            BLOCK_SIZE=block_size,
            HEAD_DIM=d_h,
        )
    except Exception:
        return None
    return out_3d.unsqueeze(1)  # [B, 1, H_q, D]


def pytorch_paged_gqa_decode(
    query: Any,  # [B, H_q, 1, D]
    k_pool: Any,  # [num_blocks, H_kv, block_size, D_k]
    v_pool: Any,  # [num_blocks, H_kv, block_size, D_v]
    block_table_gpu: Any,  # [B, max_blocks] int32
    seq_lens_gpu: Any,  # [B] int32
    *,
    scale: float | None = None,
) -> Any:
    """100% GPU-indirect pure-PyTorch Batched Paged-GQA decode (`[B, 1, H_q, D]`), CUDA Graph safe!

    Reads `block_table_gpu` and `seq_lens_gpu` purely on device (zero CPU->GPU copies, zero Python
    int baking), so Full CUDA Graph capture & multi-step replay work cleanly even without Triton/FlashInfer.
    """
    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    bsz, h_q, _, _d_h = query.shape
    max_blks = int(block_table_gpu.shape[1])
    h_kv = int(k_pool.shape[1])
    block_size = int(k_pool.shape[2])
    d_k = int(k_pool.shape[3])
    d_v = int(v_pool.shape[3])
    total_s = max_blks * block_size

    flat_bt = block_table_gpu.long().reshape(-1)
    k_g = k_pool.index_select(0, flat_bt).view(bsz, max_blks, h_kv, block_size, d_k)
    k_g = k_g.permute(0, 2, 1, 3, 4).reshape(bsz, h_kv, total_s, d_k)
    v_g = v_pool.index_select(0, flat_bt).view(bsz, max_blks, h_kv, block_size, d_v)
    v_g = v_g.permute(0, 2, 1, 3, 4).reshape(bsz, h_kv, total_s, d_v)
    if k_g.dtype != query.dtype:
        k_g = k_g.to(query.dtype)
    if v_g.dtype != query.dtype:
        v_g = v_g.to(query.dtype)
    if h_q != h_kv:
        g = h_q // h_kv
        k_g = k_g.repeat_interleave(g, dim=1)
        v_g = v_g.repeat_interleave(g, dim=1)

    pos_k = torch.arange(total_s, device=query.device, dtype=seq_lens_gpu.dtype)
    valid_mask = (pos_k[None, :] < seq_lens_gpu[:, None])[:, None, None, :]  # [B, 1, 1, total_s]
    out = F.scaled_dot_product_attention(
        query, k_g, v_g, attn_mask=valid_mask, dropout_p=0.0, is_causal=False, scale=scale
    )
    return out.transpose(1, 2).contiguous()  # [B, 1, H_q, D_v]


class FlashInferBatchedPagedRunner:
    """Reusable batched FlashInfer `BatchDecodeWithPagedKVCacheWrapper` (1 kernel for whole batch, zero copy)."""

    def __init__(self, device: Any, workspace_mb: int = 128) -> None:
        self.device = device
        self._workspace_mb = int(workspace_mb)
        self._wrapper: Any | None = None
        self._workspace: Any | None = None
        self._last_plan_sig: tuple[Any, ...] | None = None

    def _ensure_wrapper(self) -> Any | None:
        if not flashinfer_available():
            return None
        if self._wrapper is None:
            import torch  # type: ignore[import-not-found]
            import flashinfer  # type: ignore[import-not-found]

            self._workspace = torch.empty(
                self._workspace_mb * 1024 * 1024, dtype=torch.uint8, device=self.device
            )
            self._wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(self._workspace, "HND")
        return self._wrapper

    def decode(
        self,
        query: Any,  # [B, H_q, 1, D]
        k_pool: Any,  # [num_blocks, H_kv, block_size, D]
        v_pool: Any,  # [num_blocks, H_kv, block_size, D]
        *,
        kv_indptr: Any,
        kv_indices: Any,
        kv_last_page_len: Any,
        plan_sig: tuple[Any, ...],
        scale: float | None = None,
    ) -> Any | None:
        """Run batched zero-copy FlashInfer HND paged decode returning `[B, 1, H_q, D]` (or None on unsupported)."""
        if not query.is_cuda or int(query.shape[2]) != 1:
            return None
        import torch  # type: ignore[import-not-found]

        # Skip FlashInfer host-side plan() during CUDA Graph capture so Triton Paged-GQA captures cleanly!
        if hasattr(torch.cuda, "is_current_stream_capturing") and torch.cuda.is_current_stream_capturing():
            return None
        wrapper = self._ensure_wrapper()
        if wrapper is None:
            return None
        bsz, h_q, _, d_h = query.shape
        h_kv = int(k_pool.shape[1])
        page_size = int(k_pool.shape[2])
        if int(v_pool.shape[-1]) != d_h or d_h not in (64, 128, 256):
            return None
        try:
            full_sig = (plan_sig, h_q, h_kv, page_size, d_h, str(query.dtype), str(k_pool.dtype))
            if self._last_plan_sig != full_sig:
                wrapper.plan(
                    kv_indptr,
                    kv_indices,
                    kv_last_page_len,
                    num_qo_heads=h_q,
                    num_kv_heads=h_kv,
                    head_dim=d_h,
                    page_size=page_size,
                    q_data_type=query.dtype,
                    kv_data_type=k_pool.dtype,
                    sm_scale=scale,
                )
                self._last_plan_sig = full_sig
            out = wrapper.run(query[:, :, 0, :].contiguous(), (k_pool, v_pool))
            return out.unsqueeze(1)  # [B, 1, H_q, D]
        except Exception:
            self._last_plan_sig = None
            return None
