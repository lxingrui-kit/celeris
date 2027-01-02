"""Zero-compile, zero-host-sync, Full-CUDA-Graph-safe Pure-Triton Fused Sparse MoE (`celeris.triton_moe`).

Replaces HuggingFace `transformers`'s serial Python `for expert_idx in expert_hit:` / `.nonzero()` /
`torch.where()` loop (and non-Hopper C++ host-sync `grouped_mm` fallbacks on sm80/sm89/sm120) with
two static-grid pure-Triton grouped GEMM launches + fused `triton_silu_and_mul`:

  - ZERO GPU->CPU host syncs (no `.nonzero()`, `.where()`, `.item()`, `.tolist()`).
  - ZERO weight transposes or `[M*K, 2*I, H]` weight copies (arbitrary 3D strides `[E, N, K]` / `[E, K, N]`).
  - Static grid `(S // BLOCK_M + E, cdiv(N_out, BLOCK_N))` with 1-instruction `e_id < 0` early exit
    -> 100% Full CUDA Graph capturable across Ampere (A100), Ada (L4), Hopper (H100), and Blackwell (RTX 50xx).
  - 100% Autograd-safe (`needs_autograd(...)` delegates verbatim to original differentiable forward).
  - Parity-verified per module class before patching; cleanly reversible via `uninstall_triton_fused_moe()`.
"""
from __future__ import annotations

import inspect
from typing import Any
import weakref

try:
    import torch as _torch  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional dependency
    _torch = None  # type: ignore[assignment]

from celeris.runtime_hooks import needs_autograd

_HAS_TRITON: bool | None = None
_BUILD_BLOCK_TABLE_KERNEL: Any = None
_FUSED_MOE_GEMM_KERNEL: Any = None
_SMALL_M_GATE_UP_SILU_KERNEL: Any = None
_SMALL_M_GEMM_KERNEL: Any = None
_VERIFY_CACHE: dict[tuple[str, str], bool] = {}
_CLASS_PARITY_CACHE: dict[tuple[Any, ...], bool] = {}
_MISSING_ATTR = object()
_PATCHED_MOE_MODULES: "weakref.WeakKeyDictionary[Any, Any]" = weakref.WeakKeyDictionary()
# Direct-slot fused GEMV beats grouped Tensor Core GEMM while avg tokens/expert <= 3 (capped at 256 slots).
_SMALL_M_MAX_SLOTS_CAP: int = 256


def triton_fused_moe_available() -> bool:
    """Return True if `triton` + CUDA are importable for pure-Triton fused sparse MoE."""
    global _HAS_TRITON
    if _HAS_TRITON is not None:
        return _HAS_TRITON
    try:
        import torch  # type: ignore[import-not-found]
        import triton  # noqa: F401  # type: ignore[import-not-found]

        _HAS_TRITON = bool(torch.cuda.is_available())
    except Exception:
        _HAS_TRITON = False
    return _HAS_TRITON


def _get_moe_kernels() -> tuple[Any, Any, Any, Any]:
    """Lazily compile & cache pure-Triton MoE kernels (fused block-table, grouped GEMM, small-M direct GEMV)."""
    global _BUILD_BLOCK_TABLE_KERNEL, _FUSED_MOE_GEMM_KERNEL, _SMALL_M_GATE_UP_SILU_KERNEL, _SMALL_M_GEMM_KERNEL
    if (
        _BUILD_BLOCK_TABLE_KERNEL is not None
        and _FUSED_MOE_GEMM_KERNEL is not None
        and _SMALL_M_GATE_UP_SILU_KERNEL is not None
        and _SMALL_M_GEMM_KERNEL is not None
    ):
        return (
            _BUILD_BLOCK_TABLE_KERNEL,
            _FUSED_MOE_GEMM_KERNEL,
            _SMALL_M_GATE_UP_SILU_KERNEL,
            _SMALL_M_GEMM_KERNEL,
        )

    import triton  # type: ignore[import-not-found]
    import triton.language as tl  # type: ignore[import-not-found]

    @triton.jit
    def _moe_build_block_table_fused_kernel(
        tokens_per_expert_ptr,
        blk_eid_ptr,
        blk_tstart_ptr,
        blk_tcnt_ptr,
        num_experts,
        max_num_blocks,
        BLOCK_M: tl.constexpr,
    ) -> None:
        t_cur = 0
        b_cur = 0
        for e_id in range(0, num_experts):
            t_cnt = tl.load(tokens_per_expert_ptr + e_id)
            if t_cnt > 0:
                n_blks = (t_cnt + (BLOCK_M - 1)) // BLOCK_M
                for b in range(0, n_blks):
                    tok_off = b * BLOCK_M
                    cnt = tl.minimum(BLOCK_M, t_cnt - tok_off)
                    tl.store(blk_eid_ptr + b_cur, e_id)
                    tl.store(blk_tstart_ptr + b_cur, t_cur + tok_off)
                    tl.store(blk_tcnt_ptr + b_cur, cnt)
                    b_cur += 1
                t_cur += t_cnt
        for rem in range(b_cur, max_num_blocks):
            tl.store(blk_eid_ptr + rem, -1)

    @triton.jit
    def _small_m_gate_up_silu_kernel(
        A_ptr,
        W_ptr,
        Out_ptr,
        expert_ids_ptr,
        bias_ptr,
        N_half,
        K_in,
        stride_am,
        stride_ak,
        stride_we,
        stride_wk,
        stride_wn,
        stride_om,
        stride_on,
        stride_be,
        stride_bn,
        TOP_K: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ) -> None:
        pid_s = tl.program_id(0)
        pid_n = tl.program_id(1)
        e_id = tl.load(expert_ids_ptr + pid_s).to(tl.int64)
        a_row = tl.cast(pid_s // TOP_K, tl.int64)
        s_i64 = tl.cast(pid_s, tl.int64)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = offs_n < N_half
        offs_k = tl.arange(0, BLOCK_K)

        a_base = A_ptr + a_row * stride_am
        w_base = W_ptr + e_id * stride_we
        w_gate_ptrs = w_base + offs_n[:, None].to(tl.int64) * stride_wn + offs_k[None, :].to(tl.int64) * stride_wk
        w_up_ptrs = w_base + (offs_n + N_half)[:, None].to(tl.int64) * stride_wn + offs_k[None, :].to(tl.int64) * stride_wk

        acc_g = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc_u = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for k0 in range(0, K_in, BLOCK_K):
            k_mask = (k0 + offs_k) < K_in
            a_k = tl.load(a_base + (k0 + offs_k).to(tl.int64) * stride_ak, mask=k_mask, other=0.0).to(tl.float32)
            w_mask = n_mask[:, None] & k_mask[None, :]
            wg = tl.load(w_gate_ptrs, mask=w_mask, other=0.0).to(tl.float32)
            wu = tl.load(w_up_ptrs, mask=w_mask, other=0.0).to(tl.float32)
            acc_g += tl.sum(wg * a_k[None, :], axis=1)
            acc_u += tl.sum(wu * a_k[None, :], axis=1)
            w_gate_ptrs += BLOCK_K * stride_wk
            w_up_ptrs += BLOCK_K * stride_wk

        if HAS_BIAS:
            bg = tl.load(bias_ptr + e_id * stride_be + offs_n.to(tl.int64) * stride_bn, mask=n_mask, other=0.0).to(tl.float32)
            bu = tl.load(
                bias_ptr + e_id * stride_be + (offs_n + N_half).to(tl.int64) * stride_bn, mask=n_mask, other=0.0
            ).to(tl.float32)
            acc_g += bg
            acc_u += bu

        gated = (acc_g * tl.sigmoid(acc_g)) * acc_u
        o_ptrs = Out_ptr + s_i64 * stride_om + offs_n.to(tl.int64) * stride_on
        tl.store(o_ptrs, gated.to(Out_ptr.dtype.element_ty), mask=n_mask)

    @triton.jit
    def _small_m_gemm_kernel(
        A_ptr,
        W_ptr,
        Out_ptr,
        expert_ids_ptr,
        bias_ptr,
        weights_ptr,
        N_out,
        K_in,
        stride_am,
        stride_ak,
        stride_we,
        stride_wk,
        stride_wn,
        stride_om,
        stride_on,
        stride_be,
        stride_bn,
        TOP_K: tl.constexpr,
        GATHER_A_DIV_TOPK: tl.constexpr,
        MUL_ROUTING_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ) -> None:
        pid_s = tl.program_id(0)
        pid_n = tl.program_id(1)
        e_id = tl.load(expert_ids_ptr + pid_s).to(tl.int64)
        s_i64 = tl.cast(pid_s, tl.int64)
        a_row = tl.cast(pid_s // TOP_K, tl.int64) if GATHER_A_DIV_TOPK else s_i64

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = offs_n < N_out
        offs_k = tl.arange(0, BLOCK_K)

        a_base = A_ptr + a_row * stride_am
        w_base = W_ptr + e_id * stride_we
        w_ptrs = w_base + offs_n[:, None].to(tl.int64) * stride_wn + offs_k[None, :].to(tl.int64) * stride_wk

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for k0 in range(0, K_in, BLOCK_K):
            k_mask = (k0 + offs_k) < K_in
            a_k = tl.load(a_base + (k0 + offs_k).to(tl.int64) * stride_ak, mask=k_mask, other=0.0).to(tl.float32)
            w_nk = tl.load(w_ptrs, mask=n_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
            acc += tl.sum(w_nk * a_k[None, :], axis=1)
            w_ptrs += BLOCK_K * stride_wk

        if HAS_BIAS:
            b_n = tl.load(bias_ptr + e_id * stride_be + offs_n.to(tl.int64) * stride_bn, mask=n_mask, other=0.0).to(tl.float32)
            acc += b_n

        if MUL_ROUTING_WEIGHT:
            rw = tl.load(weights_ptr + pid_s).to(tl.float32)
            acc *= rw

        o_ptrs = Out_ptr + s_i64 * stride_om + offs_n.to(tl.int64) * stride_on
        tl.store(o_ptrs, acc.to(Out_ptr.dtype.element_ty), mask=n_mask)

    @triton.jit
    def _fused_moe_gemm_kernel(
        A_ptr,
        W_ptr,
        C_ptr,
        perm_ptr,
        blk_eid_ptr,
        blk_tstart_ptr,
        blk_tcnt_ptr,
        bias_ptr,
        weights_ptr,
        N_out,
        K_in,
        stride_am,
        stride_ak,
        stride_we,
        stride_wk,
        stride_wn,
        stride_cm,
        stride_cn,
        stride_be,
        stride_bn,
        TOP_K: tl.constexpr,
        GATHER_A_DIV_TOPK: tl.constexpr,
        SCATTER_C_PERM: tl.constexpr,
        MUL_ROUTING_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        USE_IEEE_FP32: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ) -> None:
        pid_m = tl.program_id(0)
        e_id = tl.load(blk_eid_ptr + pid_m)
        if e_id < 0:
            return

        pid_n = tl.program_id(1)
        t_start = tl.load(blk_tstart_ptr + pid_m)
        t_cnt = tl.load(blk_tcnt_ptr + pid_m)

        offs_m = tl.arange(0, BLOCK_M)
        m_mask = offs_m < t_cnt
        s_idx = t_start + offs_m

        if GATHER_A_DIV_TOPK or SCATTER_C_PERM or MUL_ROUTING_WEIGHT:
            perm_ids = tl.load(perm_ptr + s_idx, mask=m_mask, other=0)
        else:
            perm_ids = s_idx

        if GATHER_A_DIV_TOPK:
            a_rows = perm_ids // TOP_K
        else:
            a_rows = s_idx

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = offs_n < N_out
        offs_k = tl.arange(0, BLOCK_K)

        a_ptrs = A_ptr + a_rows[:, None].to(tl.int64) * stride_am + offs_k[None, :].to(tl.int64) * stride_ak
        w_base = W_ptr + e_id.to(tl.int64) * stride_we
        w_ptrs = w_base + offs_k[:, None].to(tl.int64) * stride_wk + offs_n[None, :].to(tl.int64) * stride_wn

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K_in, BLOCK_K):
            k_mask = (k0 + offs_k) < K_in
            a = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
            b = tl.load(w_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
            if USE_IEEE_FP32:
                acc += tl.dot(a, b, input_precision="ieee")
            else:
                acc += tl.dot(a, b)
            a_ptrs += BLOCK_K * stride_ak
            w_ptrs += BLOCK_K * stride_wk

        if HAS_BIAS:
            bias = tl.load(
                bias_ptr + e_id.to(tl.int64) * stride_be + offs_n.to(tl.int64) * stride_bn,
                mask=n_mask,
                other=0.0,
            )
            acc += bias[None, :].to(tl.float32)

        if MUL_ROUTING_WEIGHT:
            rw = tl.load(weights_ptr + perm_ids, mask=m_mask, other=0.0).to(tl.float32)
            acc *= rw[:, None]

        c_rows = perm_ids if SCATTER_C_PERM else s_idx
        c_ptrs = C_ptr + c_rows[:, None].to(tl.int64) * stride_cm + offs_n[None, :].to(tl.int64) * stride_cn
        tl.store(c_ptrs, acc.to(C_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])

    _BUILD_BLOCK_TABLE_KERNEL = _moe_build_block_table_fused_kernel
    _FUSED_MOE_GEMM_KERNEL = _fused_moe_gemm_kernel
    _SMALL_M_GATE_UP_SILU_KERNEL = _small_m_gate_up_silu_kernel
    _SMALL_M_GEMM_KERNEL = _small_m_gemm_kernel
    return (
        _BUILD_BLOCK_TABLE_KERNEL,
        _FUSED_MOE_GEMM_KERNEL,
        _SMALL_M_GATE_UP_SILU_KERNEL,
        _SMALL_M_GEMM_KERNEL,
    )


def _is_silu_act(act_fn: Any) -> bool:
    if act_fn is None:
        return True
    name = (getattr(act_fn, "__name__", "") or type(act_fn).__name__).lower()
    return ("silu" in name) or ("swish" in name)


def triton_fused_moe_experts(
    hidden_states: Any,
    top_k_index: Any,
    top_k_weights: Any,
    gate_up_proj: Any,
    down_proj: Any,
    *,
    gate_up_bias: Any | None = None,
    down_bias: Any | None = None,
    is_transposed: bool = False,
    has_gate: bool = True,
    is_concatenated: bool = True,
    act_fn: Any | None = None,
    apply_gate_fn: Any | None = None,
) -> Any:
    """Zero-sync pure-Triton sparse MoE experts forward (`[M, H]` -> `[M, H]`), 100% CUDA Graph safe.

    Supports both standard HF layout (`is_transposed=False`: `gate_up_proj [E, 2I, H]`,
    `down_proj [E, H, I]`) and transposed layout (`is_transposed=True`: `[E, H, 2I]`, `[E, I, H]`),
    gated/non-gated activations, and optional per-expert biases with zero weight copies.
    """
    torch = _torch
    if torch is None:
        import torch  # type: ignore[import-not-found]
    import triton  # type: ignore[import-not-found]

    x_2d = hidden_states.reshape(-1, int(hidden_states.shape[-1]))
    num_tokens = int(x_2d.shape[0])
    hidden_dim = int(x_2d.shape[1])
    if num_tokens == 0:
        return torch.zeros_like(hidden_states)

    top_k = int(top_k_index.shape[-1])
    num_experts = int(gate_up_proj.shape[0])
    total_slots = num_tokens * top_k
    orig_dtype = hidden_states.dtype
    w1_dtype = gate_up_proj.dtype
    w2_dtype = down_proj.dtype

    if is_transposed:
        w1_n = int(gate_up_proj.shape[2])
        w1_k = int(gate_up_proj.shape[1])
        w1_sw_e, w1_sw_k, w1_sw_n = gate_up_proj.stride(0), gate_up_proj.stride(1), gate_up_proj.stride(2)
        w2_n = int(down_proj.shape[2])
        w2_k = int(down_proj.shape[1])
        w2_sw_e, w2_sw_k, w2_sw_n = down_proj.stride(0), down_proj.stride(1), down_proj.stride(2)
    else:
        w1_n = int(gate_up_proj.shape[1])
        w1_k = int(gate_up_proj.shape[2])
        w1_sw_e, w1_sw_k, w1_sw_n = gate_up_proj.stride(0), gate_up_proj.stride(2), gate_up_proj.stride(1)
        w2_n = int(down_proj.shape[1])
        w2_k = int(down_proj.shape[2])
        w2_sw_e, w2_sw_k, w2_sw_n = down_proj.stride(0), down_proj.stride(2), down_proj.stride(1)

    if w1_k != hidden_dim or w2_n != hidden_dim:
        raise ValueError(
            f"MoE shape mismatch: hidden_dim={hidden_dim}, w1=(E={num_experts}, K={w1_k}, N={w1_n}), "
            f"w2=(E={int(down_proj.shape[0])}, K={w2_k}, N={w2_n})"
        )

    build_blk_kernel, gemm_kernel, small_gu_silu_kernel, small_gemm_kernel = _get_moe_kernels()
    x_in = x_2d if (x_2d.dtype == w1_dtype and x_2d.stride(-1) == 1) else x_2d.to(w1_dtype).contiguous()
    expert_ids = top_k_index.reshape(-1)
    has_b1 = gate_up_bias is not None
    has_b2 = down_bias is not None

    # Fast Small-M Direct-Slot Path: ZERO sort/histc/cumsum/block-table, fused gate_up+SiLU in registers!
    small_m_thr = min(_SMALL_M_MAX_SLOTS_CAP, max(24, 3 * num_experts))
    if total_slots <= small_m_thr:
        eids_i32 = expert_ids.to(torch.int32).contiguous()
        use_fused_gu = bool(has_gate and is_concatenated and _is_silu_act(act_fn) and apply_gate_fn is None and (w1_n % 2 == 0))
        if use_fused_gu:
            n_half = w1_n // 2
            gated = torch.empty((total_slots, n_half), dtype=w1_dtype, device=x_2d.device)
            bn_s = 16 if n_half >= 16 else 8
            bk_s = 128 if w1_k >= 128 else (64 if w1_k >= 64 else 32)
            b1_ptr = gate_up_bias if has_b1 else gated
            b1_se = gate_up_bias.stride(0) if has_b1 else 0
            b1_sn = gate_up_bias.stride(1) if has_b1 else 0
            small_gu_silu_kernel[(total_slots, triton.cdiv(n_half, bn_s))](
                x_in,
                gate_up_proj,
                gated,
                eids_i32,
                b1_ptr,
                n_half,
                w1_k,
                x_in.stride(0),
                x_in.stride(1),
                w1_sw_e,
                w1_sw_k,
                w1_sw_n,
                gated.stride(0),
                gated.stride(1),
                b1_se,
                b1_sn,
                TOP_K=top_k,
                HAS_BIAS=has_b1,
                BLOCK_N=bn_s,
                BLOCK_K=bk_s,
                num_warps=4,
            )
        else:
            inter = torch.empty((total_slots, w1_n), dtype=w1_dtype, device=x_2d.device)
            bn_s = 16 if w1_n >= 16 else 8
            bk_s = 128 if w1_k >= 128 else (64 if w1_k >= 64 else 32)
            b1_ptr = gate_up_bias if has_b1 else inter
            b1_se = gate_up_bias.stride(0) if has_b1 else 0
            b1_sn = gate_up_bias.stride(1) if has_b1 else 0
            small_gemm_kernel[(total_slots, triton.cdiv(w1_n, bn_s))](
                x_in,
                gate_up_proj,
                inter,
                eids_i32,
                b1_ptr,
                inter,
                w1_n,
                w1_k,
                x_in.stride(0),
                x_in.stride(1),
                w1_sw_e,
                w1_sw_k,
                w1_sw_n,
                inter.stride(0),
                inter.stride(1),
                b1_se,
                b1_sn,
                TOP_K=top_k,
                GATHER_A_DIV_TOPK=True,
                MUL_ROUTING_WEIGHT=False,
                HAS_BIAS=has_b1,
                BLOCK_N=bn_s,
                BLOCK_K=bk_s,
                num_warps=4,
            )
            if has_gate:
                if apply_gate_fn is not None:
                    gated = apply_gate_fn(inter)
                else:
                    gate, up = inter.chunk(2, dim=-1)
                    gated = (act_fn(gate) if act_fn is not None else torch.nn.functional.silu(gate)) * up
            else:
                gated = act_fn(inter) if act_fn is not None else torch.nn.functional.silu(inter)

        g_in = gated if (gated.dtype == w2_dtype and gated.stride(-1) == 1) else gated.to(w2_dtype).contiguous()
        w_flat = top_k_weights.reshape(-1).contiguous()
        out_buf = torch.empty((total_slots, hidden_dim), dtype=w2_dtype, device=x_2d.device)
        bn2_s = 16 if w2_n >= 16 else 8
        bk2_s = 128 if w2_k >= 128 else (64 if w2_k >= 64 else 32)
        b2_ptr = down_bias if has_b2 else out_buf
        b2_se = down_bias.stride(0) if has_b2 else 0
        b2_sn = down_bias.stride(1) if has_b2 else 0
        small_gemm_kernel[(total_slots, triton.cdiv(w2_n, bn2_s))](
            g_in,
            down_proj,
            out_buf,
            eids_i32,
            b2_ptr,
            w_flat,
            w2_n,
            w2_k,
            g_in.stride(0),
            g_in.stride(1),
            w2_sw_e,
            w2_sw_k,
            w2_sw_n,
            out_buf.stride(0),
            out_buf.stride(1),
            b2_se,
            b2_sn,
            TOP_K=top_k,
            GATHER_A_DIV_TOPK=False,
            MUL_ROUTING_WEIGHT=True,
            HAS_BIAS=has_b2,
            BLOCK_N=bn2_s,
            BLOCK_K=bk2_s,
            num_warps=4,
        )
        out_2d = out_buf.view(num_tokens, top_k, hidden_dim).sum(dim=1, dtype=torch.float32).to(orig_dtype)
        return out_2d.view_as(hidden_states)

    # Large-M Grouped Tensor Core Path: 1-launch fused block table (replaces 7 PyTorch setup kernels!)
    block_m = 32 if (total_slots >= max(512, num_experts * 16)) else 16
    sorted_eids, perm = torch.sort(expert_ids, stable=False)
    perm_i32 = perm.to(torch.int32).contiguous()

    tokens_per_expert = torch.histc(
        sorted_eids.to(torch.int32), bins=num_experts, min=0, max=num_experts - 1
    ).to(torch.int32)

    max_num_blocks = (total_slots // block_m) + num_experts
    blk_table = torch.empty((3, max_num_blocks), dtype=torch.int32, device=x_2d.device)
    blk_eid = blk_table[0]
    blk_tstart = blk_table[1]
    blk_tcnt = blk_table[2]

    build_blk_kernel[(1,)](
        tokens_per_expert,
        blk_eid,
        blk_tstart,
        blk_tcnt,
        num_experts,
        max_num_blocks,
        BLOCK_M=block_m,
        num_warps=1,
    )

    # Pass 1: Gather hidden_states[perm // top_k] @ W1[e] -> sorted inter [S, w1_n]
    inter = torch.empty((total_slots, w1_n), dtype=w1_dtype, device=x_2d.device)

    bn1 = 128 if (w1_n >= 128 and total_slots >= 256) else (64 if w1_n >= 64 else (32 if w1_n >= 32 else 16))
    bk1 = 64 if w1_k >= 64 else (32 if w1_k >= 32 else 16)
    b1_ptr = gate_up_bias if has_b1 else inter
    b1_se = gate_up_bias.stride(0) if has_b1 else 0
    b1_sn = gate_up_bias.stride(1) if has_b1 else 0

    gemm_kernel[(max_num_blocks, triton.cdiv(w1_n, bn1))](
        x_in,
        gate_up_proj,
        inter,
        perm_i32,
        blk_eid,
        blk_tstart,
        blk_tcnt,
        b1_ptr,
        inter,
        w1_n,
        w1_k,
        x_in.stride(0),
        x_in.stride(1),
        w1_sw_e,
        w1_sw_k,
        w1_sw_n,
        inter.stride(0),
        inter.stride(1),
        b1_se,
        b1_sn,
        TOP_K=top_k,
        GATHER_A_DIV_TOPK=True,
        SCATTER_C_PERM=False,
        MUL_ROUTING_WEIGHT=False,
        HAS_BIAS=has_b1,
        USE_IEEE_FP32=(w1_dtype == torch.float32),
        BLOCK_M=block_m,
        BLOCK_N=bn1,
        BLOCK_K=bk1,
        num_warps=4,
    )

    # Activation / Gating in sorted contiguous layout
    if has_gate:
        if is_concatenated and _is_silu_act(act_fn) and apply_gate_fn is None:
            from celeris.triton_conv1d import triton_silu_and_mul

            gated = triton_silu_and_mul(inter)
        elif apply_gate_fn is not None:
            gated = apply_gate_fn(inter)
        else:
            gate, up = inter.chunk(2, dim=-1)
            gated = (act_fn(gate) if act_fn is not None else torch.nn.functional.silu(gate)) * up
    else:
        gated = act_fn(inter) if act_fn is not None else torch.nn.functional.silu(inter)

    # Pass 2: Contiguous gated[s] @ W2[e] * top_k_weights[perm[s]] -> scatter out_buf[perm[s]]
    g_in = gated if (gated.dtype == w2_dtype and gated.stride(-1) == 1) else gated.to(w2_dtype).contiguous()
    w_flat = top_k_weights.reshape(-1).contiguous()
    out_buf = torch.empty((total_slots, hidden_dim), dtype=w2_dtype, device=x_2d.device)

    bn2 = 128 if (w2_n >= 128 and total_slots >= 256) else (64 if w2_n >= 64 else (32 if w2_n >= 32 else 16))
    bk2 = 64 if w2_k >= 64 else (32 if w2_k >= 32 else 16)
    b2_ptr = down_bias if has_b2 else out_buf
    b2_se = down_bias.stride(0) if has_b2 else 0
    b2_sn = down_bias.stride(1) if has_b2 else 0

    gemm_kernel[(max_num_blocks, triton.cdiv(w2_n, bn2))](
        g_in,
        down_proj,
        out_buf,
        perm_i32,
        blk_eid,
        blk_tstart,
        blk_tcnt,
        b2_ptr,
        w_flat,
        w2_n,
        w2_k,
        g_in.stride(0),
        g_in.stride(1),
        w2_sw_e,
        w2_sw_k,
        w2_sw_n,
        out_buf.stride(0),
        out_buf.stride(1),
        b2_se,
        b2_sn,
        TOP_K=top_k,
        GATHER_A_DIV_TOPK=False,
        SCATTER_C_PERM=True,
        MUL_ROUTING_WEIGHT=True,
        HAS_BIAS=has_b2,
        USE_IEEE_FP32=(w2_dtype == torch.float32),
        BLOCK_M=block_m,
        BLOCK_N=bn2,
        BLOCK_K=bk2,
        num_warps=4,
    )

    # Deterministic FP32 reduction across top_k experts (matches HF `_weighted_sum`, zero atomicAdd race!)
    out_2d = out_buf.view(num_tokens, top_k, hidden_dim).sum(dim=1, dtype=torch.float32).to(orig_dtype)
    return out_2d.view_as(hidden_states)


def verify_triton_fused_moe(*, device: Any | None = None, dtype: Any | None = None) -> bool:
    """Fast cached numerical parity gate verifying `triton_fused_moe_experts` vs reference eager MoE."""
    if not triton_fused_moe_available():
        return False
    torch = _torch
    if torch is None:
        import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    dev = torch.device(device) if device is not None else torch.device("cuda")
    if dev.type != "cuda":
        return False
    dt = dtype if dtype is not None else torch.bfloat16
    key = (str(dev), str(dt))
    cached = _VERIFY_CACHE.get(key)
    if cached is not None:
        return cached

    ok = False
    try:
        with torch.no_grad():
            gen = torch.Generator(device="cpu").manual_seed(42)
            num_e, top_k, m_tok, h_dim, i_dim = 8, 2, 19, 128, 64
            x = (torch.randn((m_tok, h_dim), generator=gen) * 0.5).to(device=dev, dtype=dt)
            w1 = (torch.randn((num_e, 2 * i_dim, h_dim), generator=gen) * (h_dim ** -0.5)).to(device=dev, dtype=dt)
            w2 = (torch.randn((num_e, h_dim, i_dim), generator=gen) * (i_dim ** -0.5)).to(device=dev, dtype=dt)
            logits = torch.randn((m_tok, num_e), generator=gen, device="cpu").to(dev)
            tk_val, tk_idx = logits.topk(top_k, dim=-1)
            tk_w = torch.softmax(tk_val, dim=-1).to(dt)

            # Exact HF eager reference
            ref = torch.zeros_like(x)
            for ei in range(num_e):
                mask = tk_idx == ei
                t_pos, k_pos = torch.where(mask)
                if t_pos.numel() == 0:
                    continue
                g, u = F.linear(x[t_pos], w1[ei]).chunk(2, dim=-1)
                h = F.silu(g) * u
                y = F.linear(h, w2[ei]) * tk_w[t_pos, k_pos, None]
                ref.index_add_(0, t_pos, y.to(ref.dtype))

            got = triton_fused_moe_experts(x, tk_idx, tk_w, w1, w2)
            got_sm = triton_fused_moe_experts(x[:3], tk_idx[:3], tk_w[:3], w1, w2)
            tol = 5e-2 if dt == torch.bfloat16 else (2e-2 if dt == torch.float16 else 3e-3)
            max_d = float((got.float() - ref.float()).abs().max().item())
            rel_d = float((got.float() - ref.float()).norm().item()) / float(ref.float().norm().clamp_min(1e-6).item())
            max_ds = float((got_sm.float() - ref[:3].float()).abs().max().item())
            rel_ds = float((got_sm.float() - ref[:3].float()).norm().item()) / float(
                ref[:3].float().norm().clamp_min(1e-6).item()
            )
            ok = (
                bool(torch.isfinite(got).all().item())
                and bool(torch.isfinite(got_sm).all().item())
                and max_d <= max(tol, 0.03 * float(ref.float().abs().max().item()))
                and rel_d <= 0.015
                and max_ds <= max(tol, 0.03 * float(ref[:3].float().abs().max().item()))
                and rel_ds <= 0.015
            )
    except Exception:
        ok = False
    _VERIFY_CACHE[key] = ok
    return ok


def _module_is_hooked(mod: Any) -> bool:
    for m in (mod.modules() if hasattr(mod, "modules") else (mod,)):
        for attr in ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_full_backward_hooks", "_backward_pre_hooks"):
            if getattr(m, attr, None):
                return True
    return False


def _is_candidate_3d_moe_experts(mod: Any) -> bool:
    """Detect HF 3D-weight sparse MoE expert containers (e.g. GraniteMoeHybridExperts, Qwen3MoeExperts, MixtralExperts)."""
    torch = _torch
    if torch is None:
        return False
    if getattr(mod, "_is_expert_parallel", False) or getattr(mod, "has_post_expert_norm", False):
        return False
    dp = getattr(mod, "down_proj", None)
    if not (torch.is_tensor(dp) and dp.ndim == 3 and dp.is_cuda and dp.dtype in (torch.bfloat16, torch.float16, torch.float32)):
        return False
    has_gate = bool(getattr(mod, "has_gate", hasattr(mod, "gate_up_proj")))
    w1 = getattr(mod, "gate_up_proj", None) if has_gate else getattr(mod, "up_proj", None)
    if not (torch.is_tensor(w1) and w1.ndim == 3 and w1.is_cuda and w1.dtype == dp.dtype and int(w1.shape[0]) == int(dp.shape[0])):
        return False
    if int(w1.shape[0]) < 2:
        return False
    # Confirm 3-arg `(hidden_states, top_k_index, top_k_weights)` forward signature
    try:
        params = [
            p for p in inspect.signature(mod.forward).parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if len(params) < 3:
            return False
    except (TypeError, ValueError):
        return False
    return True


def _extract_moe_root(model_or_adapter: Any) -> Any:
    for attr in ("inner", "model"):
        sub = getattr(model_or_adapter, attr, None)
        if sub is not None and hasattr(sub, "modules"):
            return sub
    return model_or_adapter


def install_triton_fused_moe(
    model_or_adapter: Any,
    *,
    device: Any | None = None,
    suspended_flag: list[bool] | None = None,
) -> int:
    """Reversibly install parity-verified pure-Triton fused MoE onto all unhooked 3D-weight expert modules.

    Returns the count of patched expert modules (0 if non-MoE, non-CUDA, or parity fails).
    """
    if not triton_fused_moe_available():
        return 0
    torch = _torch
    if torch is None:
        import torch  # type: ignore[import-not-found]

    root = _extract_moe_root(model_or_adapter)
    if root is None or not hasattr(root, "modules"):
        return 0

    susp = suspended_flag if suspended_flag is not None else [False]
    patched = 0
    for mod in root.modules():
        if not _is_candidate_3d_moe_experts(mod):
            continue
        if _module_is_hooked(mod):
            continue
        cur_fwd = mod.__dict__.get("forward", _MISSING_ATTR)
        if cur_fwd is not _MISSING_ATTR and getattr(cur_fwd, "_celeris_fused_moe_wrapper", False):
            continue

        has_gate = bool(getattr(mod, "has_gate", hasattr(mod, "gate_up_proj")))
        is_transposed = bool(getattr(mod, "is_transposed", False))
        is_concatenated = bool(getattr(mod, "is_concatenated", True))
        has_bias = bool(getattr(mod, "has_bias", False))
        w1 = mod.gate_up_proj if has_gate else mod.up_proj
        w2 = mod.down_proj
        b1 = (getattr(mod, "gate_up_proj_bias", None) if has_gate else getattr(mod, "up_proj_bias", None)) if has_bias else None
        b2 = getattr(mod, "down_proj_bias", None) if has_bias else None
        dev_m = torch.device(device) if device is not None else w1.device
        if dev_m.type != "cuda" or w1.device != dev_m:
            continue
        if not verify_triton_fused_moe(device=dev_m, dtype=w1.dtype):
            continue

        num_e = int(w1.shape[0])
        h_dim = int(w1.shape[1] if is_transposed else w1.shape[2])
        i_dim = int(w2.shape[1] if is_transposed else w2.shape[2])
        act_fn = getattr(mod, "act_fn", None)
        use_default_silu = bool(has_gate and is_concatenated and _is_silu_act(act_fn))
        # Check if module overrides `_apply_gate` with a custom gating function (e.g. interleaved/clamped SwiGLU)
        raw_apply_gate = getattr(mod, "_apply_gate", None)
        custom_apply_gate = None
        if has_gate and callable(raw_apply_gate):
            if (not use_default_silu) or getattr(raw_apply_gate, "__name__", "") != "_default_apply_gate":
                custom_apply_gate = raw_apply_gate

        ckey = (
            type(mod),
            num_e,
            h_dim,
            i_dim,
            is_transposed,
            has_gate,
            is_concatenated,
            has_bias,
            str(w1.dtype),
            str(dev_m),
        )
        cls_ok = _CLASS_PARITY_CACHE.get(ckey)
        orig_bound = mod.forward
        if cls_ok is None:
            cls_ok = False
            try:
                with torch.no_grad():
                    gen = torch.Generator(device="cpu").manual_seed(19)
                    m_p = 8
                    k_p = min(2, num_e)
                    px = (torch.randn((m_p, h_dim), generator=gen) * 0.25).to(device=dev_m, dtype=w1.dtype)
                    pl = torch.randn((m_p, num_e), generator=gen).to(device=dev_m)
                    pv, pi = pl.topk(k_p, dim=-1)
                    pw = torch.softmax(pv, dim=-1).to(w1.dtype)
                    ref_y = orig_bound(px, pi, pw).detach().float()
                    got_y = triton_fused_moe_experts(
                        px,
                        pi,
                        pw,
                        w1,
                        w2,
                        gate_up_bias=b1,
                        down_bias=b2,
                        is_transposed=is_transposed,
                        has_gate=has_gate,
                        is_concatenated=is_concatenated,
                        act_fn=act_fn,
                        apply_gate_fn=custom_apply_gate,
                    ).detach().float()
                    if bool(torch.isfinite(ref_y).all().item()) and bool(torch.isfinite(got_y).all().item()):
                        max_d = float((got_y - ref_y).abs().max().item())
                        rel_d = float((got_y - ref_y).norm().item()) / float(ref_y.norm().clamp_min(1e-6).item())
                        tol = 5e-2 if w1.dtype == torch.bfloat16 else (2e-2 if w1.dtype == torch.float16 else 3e-3)
                        cls_ok = max_d <= max(tol, 0.03 * float(ref_y.abs().max().item())) and rel_d <= 0.015
            except Exception:
                cls_ok = False
            _CLASS_PARITY_CACHE[ckey] = cls_ok
        if not cls_ok:
            continue

        orig_fwd_attr = cur_fwd

        def _make_moe_wrapper(
            m_ref: Any,
            orig_fn: Any,
            _has_gate: bool,
            _is_trans: bool,
            _is_cat: bool,
            _has_bias: bool,
            _act: Any,
            _cust_gate: Any,
            _susp: list[bool],
        ) -> Any:
            def _fused_moe_fwd(
                hidden_states: Any,
                top_k_index: Any,
                top_k_weights: Any,
                *args: Any,
                **kwargs: Any,
            ) -> Any:
                w1_cur = m_ref.gate_up_proj if _has_gate else m_ref.up_proj
                w2_cur = m_ref.down_proj
                if (
                    _susp[0]
                    or args
                    or kwargs
                    or (not hidden_states.is_cuda)
                    or int(hidden_states.shape[0]) == 0
                    or getattr(m_ref, "_is_expert_parallel", False)
                    or needs_autograd(hidden_states, top_k_weights, w1_cur, w2_cur)
                ):
                    return orig_fn(hidden_states, top_k_index, top_k_weights, *args, **kwargs)
                b1_cur = (
                    (getattr(m_ref, "gate_up_proj_bias", None) if _has_gate else getattr(m_ref, "up_proj_bias", None))
                    if _has_bias
                    else None
                )
                b2_cur = getattr(m_ref, "down_proj_bias", None) if _has_bias else None
                return triton_fused_moe_experts(
                    hidden_states,
                    top_k_index,
                    top_k_weights,
                    w1_cur,
                    w2_cur,
                    gate_up_bias=b1_cur,
                    down_bias=b2_cur,
                    is_transposed=_is_trans,
                    has_gate=_has_gate,
                    is_concatenated=_is_cat,
                    act_fn=_act,
                    apply_gate_fn=_cust_gate,
                )

            return _fused_moe_fwd

        wrapped = _make_moe_wrapper(
            mod,
            orig_bound,
            has_gate,
            is_transposed,
            is_concatenated,
            has_bias,
            act_fn,
            custom_apply_gate,
            susp,
        )
        wrapped._celeris_fused_moe_wrapper = True  # type: ignore[attr-defined]
        wrapped._celeris_fused_wrapper = True  # type: ignore[attr-defined]
        wrapped._celeris_orig_fwd_attr = orig_fwd_attr  # type: ignore[attr-defined]
        mod.__dict__["forward"] = wrapped
        try:
            _PATCHED_MOE_MODULES[mod] = orig_fwd_attr
        except TypeError:
            pass
        patched += 1

    return patched


def uninstall_triton_fused_moe(model_or_adapter: Any | None = None) -> int:
    """Restore original `forward` on patched 3D-weight MoE modules (for `model_or_adapter`, or all patched)."""
    restored = 0
    targets: list[Any]
    if model_or_adapter is not None:
        root = _extract_moe_root(model_or_adapter)
        targets = list(root.modules()) if (root is not None and hasattr(root, "modules")) else []
    else:
        targets = list(_PATCHED_MOE_MODULES.keys())

    for mod in targets:
        cur_fwd = mod.__dict__.get("forward", _MISSING_ATTR)
        if cur_fwd is _MISSING_ATTR or not getattr(cur_fwd, "_celeris_fused_moe_wrapper", False):
            continue
        orig_attr = getattr(cur_fwd, "_celeris_orig_fwd_attr", _MISSING_ATTR)
        if orig_attr is _MISSING_ATTR:
            mod.__dict__.pop("forward", None)
        else:
            mod.__dict__["forward"] = orig_attr
        try:
            _PATCHED_MOE_MODULES.pop(mod, None)
        except TypeError:
            pass
        restored += 1
    return restored


__all__ = [
    "install_triton_fused_moe",
    "triton_fused_moe_available",
    "triton_fused_moe_experts",
    "uninstall_triton_fused_moe",
    "verify_triton_fused_moe",
]
