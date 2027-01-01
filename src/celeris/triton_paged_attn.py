"""Batched zero-copy Paged GQA Decode kernels (FlashInfer CSR + Grouped/Split-K Triton Paged-GQA).

Both paths read KV directly from `KVBlockPool` (`[num_blocks, H_kv, block_size, D_h]`) via
GPU-resident block tables — ZERO dense gather allocation, 100% compatible with CUDA Graph capture:
  - **Grouped-GQA KV-Head Sharing**: loads each K/V page from HBM ONCE across all `G_GROUPS`
    query heads sharing the same KV head (4x–8x HBM bandwidth savings) using Tensor Core `tl.dot`.
  - **Split-K FlashDecoding**: 2-stage split + base-2 log-sum-exp combine kernel when
    `bsz * h_kv < 48` and `max_pages >= 32` to saturate GPU SMs on low-batch long-context decode.
  - **`exp2` Fast Math**: pre-multiplied `sm_scale * log2(e)` using hardware SFU `tl.math.exp2`.
  - **Exact Sliding-Window Attention (SWA)**: jumps directly to `start_pos // BLOCK_SIZE` and
    masks `tok_pos >= max(0, seq_len - sliding_window)`, skipping evicted KV pages completely.
"""
from __future__ import annotations

import inspect
import logging
import math
import sys
from typing import Any

try:
    import triton  # type: ignore[import-not-found]
    import triton.language as tl  # type: ignore[import-not-found]

    HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False

_LOG2E: float = 1.4426950408889634
_HAS_FLASHINFER: bool | None = None
_SM_CAP_CACHE: dict[int, tuple[int, int]] = {}
_CUDA_FALLBACK_WARNED: bool = False
_LOGGER = logging.getLogger("celeris.triton_paged_attn")


def _get_sm_capability(device: Any) -> tuple[int, int] | None:
    """Cached per-device CUDA compute capability `(major, minor)` lookup."""
    dev_idx = getattr(device, "index", None)
    key = 0 if dev_idx is None else int(dev_idx)
    cached = _SM_CAP_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        import torch  # type: ignore[import-not-found]

        cap = tuple(int(x) for x in torch.cuda.get_device_capability(device))
        _SM_CAP_CACHE[key] = (cap[0], cap[1])
        return _SM_CAP_CACHE[key]
    except Exception:
        return None


def _warn_cuda_pytorch_fallback_once(reason: str) -> None:
    """Emit a single process-wide warning if CUDA decode falls back to dense PyTorch gather."""
    global _CUDA_FALLBACK_WARNED
    if _CUDA_FALLBACK_WARNED:
        return
    _CUDA_FALLBACK_WARNED = True
    msg = (
        f"[celeris][WARN] paged_attn falling back to dense pytorch_paged_gqa_decode on CUDA "
        f"({reason}); this may allocate extra KV gather memory."
    )
    _LOGGER.warning(msg)
    try:
        print(msg, file=sys.stderr, flush=True)
    except Exception:
        pass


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
    def _paged_gqa_decode_grouped_kernel(
        Q_ptr,
        K_pool_ptr,
        V_pool_ptr,
        BT_ptr,
        SEQLENS_ptr,
        OUT_ptr,
        LSE_ptr,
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
        stride_os,
        stride_od,
        stride_lb,
        stride_lh,
        stride_ls,
        sm_scale_log2,
        sliding_window,
        G_GROUPS: tl.constexpr,
        N_G_TILES: tl.constexpr,
        G_TILE: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        IS_SPLITK: tl.constexpr,
        HAS_SWA: tl.constexpr,
        USE_IEEE: tl.constexpr,
    ):
        """Grouped-GQA paged decode sharing one K/V HBM load across up to `G_TILE=16` query heads."""
        b_idx = tl.program_id(0)
        kv_g_idx = tl.program_id(1)
        split_idx = tl.program_id(2)

        kvh_idx = kv_g_idx // N_G_TILES
        g_tile_idx = kv_g_idx % N_G_TILES

        offs_g = g_tile_idx * G_TILE + tl.arange(0, G_TILE)
        mask_g = offs_g < G_GROUPS
        qh_idx = kvh_idx * G_GROUPS + offs_g
        offs_d = tl.arange(0, HEAD_DIM)

        # Load Q tile `[G_TILE, HEAD_DIM]` once in native dtype (BF16/FP16/FP32)
        q_ptrs = (
            Q_ptr
            + b_idx * stride_qb
            + qh_idx[:, None] * stride_qh
            + offs_d[None, :] * stride_qd
        )
        q = tl.load(q_ptrs, mask=mask_g[:, None], other=0.0)

        seq_len = tl.load(SEQLENS_ptr + b_idx)
        if HAS_SWA:
            start_pos = tl.maximum(0, seq_len - sliding_window)
        else:
            start_pos = 0
        start_page = start_pos // BLOCK_SIZE
        end_page = (seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE

        if IS_SPLITK:
            total_pages = tl.maximum(0, end_page - start_page)
            pages_per_split = (total_pages + NUM_SPLITS - 1) // NUM_SPLITS
            sp_start = start_page + split_idx * pages_per_split
            sp_end = tl.minimum(end_page, sp_start + pages_per_split)
        else:
            sp_start = start_page
            sp_end = end_page

        m_i = tl.full([G_TILE], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([G_TILE], dtype=tl.float32)
        acc = tl.zeros([G_TILE, HEAD_DIM], dtype=tl.float32)
        offs_s = tl.arange(0, BLOCK_SIZE)

        for p_idx in range(sp_start, sp_end):
            bid = tl.load(BT_ptr + b_idx * stride_bt_b + p_idx * stride_bt_m).to(tl.int64)
            tok_pos = p_idx * BLOCK_SIZE + offs_s
            if HAS_SWA:
                valid = (tok_pos < seq_len) & (tok_pos >= start_pos)
            else:
                valid = tok_pos < seq_len

            k_ptrs = (
                K_pool_ptr
                + bid * stride_kp_blk
                + kvh_idx * stride_kp_h
                + offs_s[:, None] * stride_kp_s
                + offs_d[None, :] * stride_kp_d
            )
            k = tl.load(k_ptrs, mask=valid[:, None], other=0.0).to(q.dtype)

            if USE_IEEE:
                qk = tl.dot(q, tl.trans(k), input_precision="ieee", out_dtype=tl.float32) * sm_scale_log2
            else:
                qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * sm_scale_log2
            qk = tl.where(valid[None, :], qk, -float("inf"))

            block_max = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, block_max)
            alpha = tl.where(m_new > -float("inf"), tl.math.exp2(m_i - m_new), 0.0)
            p = tl.where(valid[None, :], tl.math.exp2(qk - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)

            v_ptrs = (
                V_pool_ptr
                + bid * stride_vp_blk
                + kvh_idx * stride_vp_h
                + offs_s[:, None] * stride_vp_s
                + offs_d[None, :] * stride_vp_d
            )
            v = tl.load(v_ptrs, mask=valid[:, None], other=0.0).to(q.dtype)
            p_cast = p.to(q.dtype)
            if USE_IEEE:
                acc = acc * alpha[:, None] + tl.dot(p_cast, v, input_precision="ieee", out_dtype=tl.float32)
            else:
                acc = acc * alpha[:, None] + tl.dot(p_cast, v, out_dtype=tl.float32)
            m_i = m_new

        out = tl.where(l_i[:, None] > 0.0, acc / l_i[:, None], 0.0)
        if IS_SPLITK:
            o_ptrs = (
                OUT_ptr
                + b_idx * stride_ob
                + qh_idx[:, None] * stride_oh
                + split_idx * stride_os
                + offs_d[None, :] * stride_od
            )
            tl.store(o_ptrs, out, mask=mask_g[:, None])
            lse = tl.where(l_i > 0.0, m_i + tl.math.log2(l_i), -float("inf"))
            lse_ptrs = (
                LSE_ptr
                + b_idx * stride_lb
                + qh_idx * stride_lh
                + split_idx * stride_ls
            )
            tl.store(lse_ptrs, lse, mask=mask_g)
        else:
            o_ptrs = (
                OUT_ptr
                + b_idx * stride_ob
                + qh_idx[:, None] * stride_oh
                + offs_d[None, :] * stride_od
            )
            tl.store(o_ptrs, out.to(OUT_ptr.dtype.element_ty), mask=mask_g[:, None])

    @triton.jit
    def _paged_gqa_decode_kernel(
        Q_ptr,
        K_pool_ptr,
        V_pool_ptr,
        BT_ptr,
        SEQLENS_ptr,
        OUT_ptr,
        LSE_ptr,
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
        stride_os,
        stride_od,
        stride_lb,
        stride_lh,
        stride_ls,
        sm_scale_log2,
        sliding_window,
        G_GROUPS: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        IS_SPLITK: tl.constexpr,
        HAS_SWA: tl.constexpr,
    ):
        """One program per `(batch_idx, q_head_idx, split_idx)` streaming exp2 online-softmax + SWA."""
        b_idx = tl.program_id(0)
        qh_idx = tl.program_id(1)
        split_idx = tl.program_id(2)
        kvh_idx = qh_idx // G_GROUPS

        seq_len = tl.load(SEQLENS_ptr + b_idx)
        offs_d = tl.arange(0, HEAD_DIM)
        q_off = b_idx * stride_qb + qh_idx * stride_qh + offs_d * stride_qd
        q = tl.load(Q_ptr + q_off).to(tl.float32)

        if HAS_SWA:
            start_pos = tl.maximum(0, seq_len - sliding_window)
        else:
            start_pos = 0
        start_page = start_pos // BLOCK_SIZE
        end_page = (seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE

        if IS_SPLITK:
            total_pages = tl.maximum(0, end_page - start_page)
            pages_per_split = (total_pages + NUM_SPLITS - 1) // NUM_SPLITS
            sp_start = start_page + split_idx * pages_per_split
            sp_end = tl.minimum(end_page, sp_start + pages_per_split)
        else:
            sp_start = start_page
            sp_end = end_page

        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros([HEAD_DIM], dtype=tl.float32)
        offs_s = tl.arange(0, BLOCK_SIZE)

        for p_idx in range(sp_start, sp_end):
            bid = tl.load(BT_ptr + b_idx * stride_bt_b + p_idx * stride_bt_m).to(tl.int64)
            tok_pos = p_idx * BLOCK_SIZE + offs_s
            if HAS_SWA:
                valid = (tok_pos < seq_len) & (tok_pos >= start_pos)
            else:
                valid = tok_pos < seq_len

            k_ptrs = (
                K_pool_ptr
                + bid * stride_kp_blk
                + kvh_idx * stride_kp_h
                + offs_s[:, None] * stride_kp_s
                + offs_d[None, :] * stride_kp_d
            )
            k = tl.load(k_ptrs, mask=valid[:, None], other=0.0).to(tl.float32)

            qk = tl.sum(k * q[None, :], axis=1) * sm_scale_log2
            qk = tl.where(valid, qk, -float("inf"))

            m_new = tl.maximum(m_i, tl.max(qk, axis=0))
            alpha = tl.where(m_new > -float("inf"), tl.math.exp2(m_i - m_new), 0.0)
            p = tl.where(valid, tl.math.exp2(qk - m_new), 0.0)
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
        if IS_SPLITK:
            o_off = (
                b_idx * stride_ob
                + qh_idx * stride_oh
                + split_idx * stride_os
                + offs_d * stride_od
            )
            tl.store(OUT_ptr + o_off, out)
            lse = tl.where(l_i > 0.0, m_i + tl.math.log2(l_i), -float("inf"))
            tl.store(LSE_ptr + b_idx * stride_lb + qh_idx * stride_lh + split_idx * stride_ls, lse)
        else:
            o_off = b_idx * stride_ob + qh_idx * stride_oh + offs_d * stride_od
            tl.store(OUT_ptr + o_off, out.to(OUT_ptr.dtype.element_ty))

    @triton.jit
    def _paged_gqa_splitk_reduce_kernel(
        MID_OUT_ptr,
        MID_LSE_ptr,
        OUT_ptr,
        stride_mob,
        stride_moh,
        stride_mos,
        stride_mod,
        stride_lb,
        stride_lh,
        stride_ls,
        stride_ob,
        stride_oh,
        stride_od,
        NUM_SPLITS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        """Stage-2 base-2 log-sum-exp combine over `NUM_SPLITS` partial attention results."""
        b_idx = tl.program_id(0)
        qh_idx = tl.program_id(1)
        offs_s = tl.arange(0, NUM_SPLITS)
        offs_d = tl.arange(0, HEAD_DIM)

        lse = tl.load(MID_LSE_ptr + b_idx * stride_lb + qh_idx * stride_lh + offs_s * stride_ls)
        max_lse = tl.max(lse, axis=0)
        w = tl.where(lse > -float("inf"), tl.math.exp2(lse - max_lse), 0.0)
        w_sum = tl.sum(w, axis=0)

        mo_ptrs = (
            MID_OUT_ptr
            + b_idx * stride_mob
            + qh_idx * stride_moh
            + offs_s[:, None] * stride_mos
            + offs_d[None, :] * stride_mod
        )
        mid_o = tl.load(mo_ptrs)
        acc = tl.sum(w[:, None] * mid_o, axis=0)
        out = tl.where(w_sum > 0.0, acc / w_sum, 0.0)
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
    sliding_window: int | None = None,
) -> Any | None:
    """Launch batched zero-copy Triton Paged-GQA decode returning `[B, 1, H_q, D]` (or None)."""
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
    max_pages = int(block_table_gpu.shape[1])
    if (
        int(v_pool.shape[-1]) != d_h
        or d_h > 256
        or (d_h & (d_h - 1)) != 0
        or (block_size & (block_size - 1)) != 0
    ):
        _warn_cuda_pytorch_fallback_once(
            f"unsupported shape d_h={d_h}, v_d={int(v_pool.shape[-1])}, block_size={block_size}"
        )
        return None
    if h_q % h_kv != 0:
        _warn_cuda_pytorch_fallback_once(f"h_q={h_q} not divisible by h_kv={h_kv}")
        return None

    # Triton `fp8e4nv` (`torch.float8_e4m3fn`) requires Ada/Hopper+ (`sm >= 89`); fall back cleanly on Ampere sm80!
    fp8_e4m3 = getattr(torch, "float8_e4m3fn", None)
    if fp8_e4m3 is not None and (k_pool.dtype == fp8_e4m3 or v_pool.dtype == fp8_e4m3):
        cap = _get_sm_capability(query.device)
        if cap is None or (cap[0] * 10 + cap[1]) < 89:
            _warn_cuda_pytorch_fallback_once(f"fp8 KV requires sm>=89, got {cap}")
            return None

    q_3d = query[:, :, 0, :].contiguous()  # [B, H_q, D]
    out_3d = torch.empty_like(q_3d)
    sm_scale = float(scale) if scale is not None else (1.0 / math.sqrt(float(d_h)))
    sm_scale_log2 = sm_scale * _LOG2E
    g_groups = h_q // h_kv

    has_swa = sliding_window is not None and int(sliding_window) > 0
    sw_val = int(sliding_window) if has_swa else 0

    # Use Tensor-Core Grouped-GQA whenever G >= 2 and tile shapes satisfy tl.dot (>= 16)
    use_grouped = (g_groups >= 2) and (block_size >= 16) and (d_h >= 16)

    # Split-K FlashDecoding when low batch*h_kv and long context (`max_pages >= 32` => >= 512 tokens)
    num_splits = 1
    if (bsz * h_kv) < 48 and max_pages >= 32:
        num_splits = 8 if ((bsz * h_kv) <= 16 and max_pages >= 64) else 4
    is_splitk = num_splits > 1

    try:
        if is_splitk:
            mid_out = torch.empty((bsz, h_q, num_splits, d_h), dtype=torch.float32, device=query.device)
            mid_lse = torch.empty((bsz, h_q, num_splits), dtype=torch.float32, device=query.device)
            stage1_out = mid_out
            stage1_lse = mid_lse
            s_ob, s_oh, s_os, s_od = mid_out.stride(0), mid_out.stride(1), mid_out.stride(2), mid_out.stride(3)
            s_lb, s_lh, s_ls = mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2)
        else:
            stage1_out = out_3d
            stage1_lse = out_3d  # unused when IS_SPLITK=False
            s_ob, s_oh, s_os, s_od = out_3d.stride(0), out_3d.stride(1), 0, out_3d.stride(2)
            s_lb, s_lh, s_ls = 0, 0, 0

        if use_grouped:
            n_g_tiles = (g_groups + 15) // 16
            grid = (bsz, h_kv * n_g_tiles, num_splits)
            warps = 8 if d_h >= 256 else 4
            _paged_gqa_decode_grouped_kernel[grid](
                q_3d,
                k_pool,
                v_pool,
                block_table_gpu,
                seq_lens_gpu,
                stage1_out,
                stage1_lse,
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
                s_ob,
                s_oh,
                s_os,
                s_od,
                s_lb,
                s_lh,
                s_ls,
                sm_scale_log2,
                sw_val,
                G_GROUPS=g_groups,
                N_G_TILES=n_g_tiles,
                G_TILE=16,
                BLOCK_SIZE=block_size,
                HEAD_DIM=d_h,
                NUM_SPLITS=num_splits,
                IS_SPLITK=is_splitk,
                HAS_SWA=has_swa,
                USE_IEEE=(q_3d.dtype == torch.float32),
                num_warps=warps,
            )
        else:
            grid = (bsz, h_q, num_splits)
            warps = 4
            _paged_gqa_decode_kernel[grid](
                q_3d,
                k_pool,
                v_pool,
                block_table_gpu,
                seq_lens_gpu,
                stage1_out,
                stage1_lse,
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
                s_ob,
                s_oh,
                s_os,
                s_od,
                s_lb,
                s_lh,
                s_ls,
                sm_scale_log2,
                sw_val,
                G_GROUPS=g_groups,
                BLOCK_SIZE=block_size,
                HEAD_DIM=d_h,
                NUM_SPLITS=num_splits,
                IS_SPLITK=is_splitk,
                HAS_SWA=has_swa,
                num_warps=warps,
            )

        if is_splitk:
            _paged_gqa_splitk_reduce_kernel[(bsz, h_q)](
                stage1_out,
                stage1_lse,
                out_3d,
                stage1_out.stride(0),
                stage1_out.stride(1),
                stage1_out.stride(2),
                stage1_out.stride(3),
                stage1_lse.stride(0),
                stage1_lse.stride(1),
                stage1_lse.stride(2),
                out_3d.stride(0),
                out_3d.stride(1),
                out_3d.stride(2),
                NUM_SPLITS=num_splits,
                HEAD_DIM=d_h,
                num_warps=4,
            )
    except Exception as exc:
        _warn_cuda_pytorch_fallback_once(f"triton kernel error: {type(exc).__name__}: {exc}")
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
    sliding_window: int | None = None,
) -> Any:
    """100% GPU-indirect pure-PyTorch Batched Paged-GQA decode (`[B, 1, H_q, D]`), CUDA Graph safe!

    Reads `block_table_gpu` and `seq_lens_gpu` purely on device (zero CPU->GPU copies, zero Python
    int baking), so Full CUDA Graph capture & multi-step replay work cleanly even without Triton/FlashInfer.
    """
    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    if query.is_cuda:
        _warn_cuda_pytorch_fallback_once(
            f"direct pytorch_paged_gqa_decode on shape={tuple(query.shape)}, kv_dtype={k_pool.dtype}"
        )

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

    pos_k = torch.arange(total_s, device=query.device, dtype=seq_lens_gpu.dtype)
    valid_mask = pos_k[None, :] < seq_lens_gpu[:, None]
    if sliding_window is not None and int(sliding_window) > 0:
        start_pos = (seq_lens_gpu - int(sliding_window)).clamp_min(0)
        valid_mask = valid_mask & (pos_k[None, :] >= start_pos[:, None])
    valid_mask = valid_mask[:, None, None, :]  # [B, 1, 1, total_s]
    # Zero-copy 4D GQA decode: fold grouped query heads into q_len (`[B, H_kv, g, D_k]`) so K/V are
    # never expanded via `repeat_interleave` (valid_mask broadcasts across `g`, is_causal=False!).
    if h_q != h_kv and d_k == d_v:
        g = h_q // h_kv
        q_4d = query.reshape(bsz, h_kv, g, d_k)
        out_4d = F.scaled_dot_product_attention(
            q_4d, k_g, v_g, attn_mask=valid_mask, dropout_p=0.0, is_causal=False, scale=scale
        )
        return out_4d.reshape(bsz, h_q, 1, d_v).transpose(1, 2).contiguous()
    if h_q != h_kv:
        g = h_q // h_kv
        k_g = k_g.repeat_interleave(g, dim=1)
        v_g = v_g.repeat_interleave(g, dim=1)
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
        self._supports_window_left: bool | None = None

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
            try:
                self._supports_window_left = "window_left" in inspect.signature(self._wrapper.plan).parameters
            except Exception:
                self._supports_window_left = False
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
        sliding_window: int | None = None,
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
        sw_val = int(sliding_window) if (sliding_window is not None and int(sliding_window) > 0) else 0
        if sw_val > 0 and not self._supports_window_left:
            # Delegate cleanly to our SWA-exact Triton Paged-GQA kernel when FlashInfer lacks `window_left`.
            return None
        bsz, h_q, _, d_h = query.shape
        h_kv = int(k_pool.shape[1])
        page_size = int(k_pool.shape[2])
        if int(v_pool.shape[-1]) != d_h or d_h not in (64, 128, 256):
            return None
        try:
            full_sig = (plan_sig, h_q, h_kv, page_size, d_h, str(query.dtype), str(k_pool.dtype), sw_val)
            if self._last_plan_sig != full_sig:
                plan_kw: dict[str, Any] = {
                    "num_qo_heads": h_q,
                    "num_kv_heads": h_kv,
                    "head_dim": d_h,
                    "page_size": page_size,
                    "q_data_type": query.dtype,
                    "kv_data_type": k_pool.dtype,
                    "sm_scale": scale,
                }
                if sw_val > 0:
                    plan_kw["window_left"] = sw_val - 1
                wrapper.plan(
                    kv_indptr,
                    kv_indices,
                    kv_last_page_len,
                    **plan_kw,
                )
                self._last_plan_sig = full_sig
            out = wrapper.run(query[:, :, 0, :].contiguous(), (k_pool, v_pool))
            return out.unsqueeze(1)  # [B, 1, H_q, D]
        except Exception:
            self._last_plan_sig = None
            return None
