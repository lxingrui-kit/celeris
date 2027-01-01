"""Triton in-place 1-token decode kernels (`token_shift` and RWKV-7) + live parity verifiers."""
from __future__ import annotations

from typing import Any

from celeris.runtime_hooks import needs_autograd

_TRITON_TOKEN_SHIFT_STEP1_KERNEL: Any | None = None
_TRITON_TOKEN_SHIFT_VERIFIED: bool | None = None
_TRITON_RWKV7_DECODE_INPLACE_KERNEL: Any | None = None
_TRITON_RWKV7_DECODE_VERIFIED: bool | None = None


def _get_triton_token_shift_step1_kernel() -> Any:
    import triton  # type: ignore[import-not-found]
    import triton.language as tl  # type: ignore[import-not-found]

    @triton.jit
    def _triton_token_shift_step1_kernel(
        X_ptr,
        C_ptr,
        Y_ptr,
        stride_xb,
        stride_cb,
        stride_yb,
        D,
        BLOCK_D: tl.constexpr,
    ):
        pid_b = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = offs < D
        x_val = tl.load(X_ptr + pid_b * stride_xb + offs, mask=mask, other=0)
        c_ptr = C_ptr + pid_b * stride_cb + offs
        c_val = tl.load(c_ptr, mask=mask, other=0).to(x_val.dtype)
        y_val = c_val - x_val
        tl.store(Y_ptr + pid_b * stride_yb + offs, y_val, mask=mask)
        tl.store(c_ptr, x_val.to(C_ptr.dtype.element_ty), mask=mask)

    return _triton_token_shift_step1_kernel


def _run_triton_token_shift_step1_inplace(x: Any, cache: Any) -> tuple[Any, Any]:
    """Single-kernel in-place 1-token `token_shift`: `delta = cache - x`, `cache <- x` (0 cache allocs)."""
    global _TRITON_TOKEN_SHIFT_STEP1_KERNEL
    import torch  # type: ignore[import-not-found]

    if needs_autograd(x, cache):
        x2 = x[:, 0, :]
        y = (cache.to(x.dtype) - x2).unsqueeze(1)
        return y, x2.to(cache.dtype)

    import triton  # type: ignore[import-not-found]

    if _TRITON_TOKEN_SHIFT_STEP1_KERNEL is None:
        _TRITON_TOKEN_SHIFT_STEP1_KERNEL = _get_triton_token_shift_step1_kernel()

    x2 = x[:, 0, :]
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    bsz, dim = int(x2.shape[0]), int(x2.shape[1])
    y2 = torch.empty((bsz, dim), dtype=x.dtype, device=x.device)
    block_d = 256 if dim >= 256 else 128
    grid = (bsz, triton.cdiv(dim, block_d))
    _TRITON_TOKEN_SHIFT_STEP1_KERNEL[grid](
        x2,
        cache,
        y2,
        int(x2.stride(0)),
        int(cache.stride(0)),
        int(y2.stride(0)),
        dim,
        BLOCK_D=block_d,
        num_warps=4,
    )
    return y2.unsqueeze(1), cache


def _verify_triton_token_shift_step1(device: Any) -> bool:
    global _TRITON_TOKEN_SHIFT_VERIFIED
    if _TRITON_TOKEN_SHIFT_VERIFIED is not None:
        return _TRITON_TOKEN_SHIFT_VERIFIED
    try:
        import torch  # type: ignore[import-not-found]
        from fla.modules.token_shift import token_shift as _orig_ts  # type: ignore[import-not-found]

        if not torch.cuda.is_available():
            _TRITON_TOKEN_SHIFT_VERIFIED = False
            return False
        gen = torch.Generator(device="cpu").manual_seed(53)
        with torch.no_grad():
            for dt in (torch.float32, torch.bfloat16):
                x = torch.randn((4, 1, 256), generator=gen, dtype=torch.float32).to(device=device, dtype=dt)
                c_ref = torch.randn((4, 256), generator=gen, dtype=torch.float32).to(device=device, dtype=dt)
                c_ip = c_ref.clone()
                y_ref, c_out_ref = _orig_ts(x, cache=c_ref, output_cache=True)
                y_ip, c_out_ip = _run_triton_token_shift_step1_inplace(x, c_ip)
                if (
                    c_out_ip.data_ptr() != c_ip.data_ptr()
                    or float((y_ref.float() - y_ip.float()).abs().max().item()) > 1e-6
                    or float((c_out_ref.float() - c_out_ip.float()).abs().max().item()) > 1e-6
                ):
                    _TRITON_TOKEN_SHIFT_VERIFIED = False
                    return False
        _TRITON_TOKEN_SHIFT_VERIFIED = True
        return True
    except Exception:
        _TRITON_TOKEN_SHIFT_VERIFIED = False
        return False


def _get_triton_rwkv7_decode_inplace_kernel() -> Any:
    import triton  # type: ignore[import-not-found]
    import triton.language as tl  # type: ignore[import-not-found]

    try:
        from fla.ops.utils.op import exp as _exp_fn  # type: ignore[import-not-found]
    except Exception:
        _exp_fn = tl.exp

    @triton.jit
    def _rwkv7_decode_step1_inplace_kernel(
        r,
        w,
        k,
        v,
        kk,
        a,
        o,
        h,
        scale,
        K: tl.constexpr,
        V: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        NV = tl.cdiv(V, BV)
        i_v = pid % NV
        i_nh = pid // NV

        o_k = tl.arange(0, BK)
        o_v = i_v * BV + tl.arange(0, BV)
        mask_k = o_k < K
        mask_v = o_v < V
        mask_h = mask_k[:, None] & mask_v[None, :]

        base_k = i_nh * K + o_k
        base_v = i_nh * V + o_v
        p_h = h + i_nh * K * V + o_k[:, None] * V + o_v[None, :]

        b_h = tl.load(p_h, mask=mask_h, other=0.0).to(tl.float32)
        b_r = tl.load(r + base_k, mask=mask_k, other=0.0).to(tl.float32) * scale
        b_w = tl.load(w + base_k, mask=mask_k, other=0.0).to(tl.float32)
        b_k = tl.load(k + base_k, mask=mask_k, other=0.0).to(tl.float32)
        b_v = tl.load(v + base_v, mask=mask_v, other=0.0).to(tl.float32)
        b_a = tl.load(a + base_k, mask=mask_k, other=0.0).to(tl.float32)
        b_kk = tl.load(kk + base_k, mask=mask_k, other=0.0).to(tl.float32)
        b_act_a = -b_kk
        b_b = b_kk * b_a

        b_h = _exp_fn(b_w)[:, None] * b_h + b_b[:, None] * tl.sum(b_act_a[:, None] * b_h, axis=0)[None, :]
        b_h = b_h + b_k[:, None] * b_v[None, :]
        b_o = tl.sum(b_h * b_r[:, None], axis=0)

        tl.store(o + base_v, b_o.to(o.dtype.element_ty), mask=mask_v)
        tl.store(p_h, b_h.to(p_h.dtype.element_ty), mask=mask_h)

    return _rwkv7_decode_step1_inplace_kernel


def _run_triton_rwkv7_decode_step1_inplace(
    r: Any,
    w: Any,
    k: Any,
    v: Any,
    kk: Any,
    a: Any,
    scale: float,
    initial_state: Any,
) -> tuple[Any, Any]:
    """Single-kernel in-place 1-token RWKV-7 decode updating `initial_state` directly (0 state allocs/copies)."""
    global _TRITON_RWKV7_DECODE_INPLACE_KERNEL
    import torch  # type: ignore[import-not-found]

    if needs_autograd(r, w, k, v, kk, a, initial_state):
        b_h = initial_state.float()
        b_r = r[:, 0].float() * float(scale)
        b_w = w[:, 0].float()
        b_k = k[:, 0].float()
        b_v = v[:, 0].float()
        b_a = a[:, 0].float()
        b_kk = kk[:, 0].float()
        b_act_a = -b_kk
        b_b = b_kk * b_a
        h_next = (
            torch.exp(b_w).unsqueeze(-1) * b_h
            + b_b.unsqueeze(-1) * (b_act_a.unsqueeze(-1) * b_h).sum(dim=-2, keepdim=True)
            + b_k.unsqueeze(-1) * b_v.unsqueeze(-2)
        )
        o_ref = (h_next * b_r.unsqueeze(-1)).sum(dim=-2).unsqueeze(1).to(v.dtype)
        return o_ref, h_next.to(initial_state.dtype)

    import triton  # type: ignore[import-not-found]

    if _TRITON_RWKV7_DECODE_INPLACE_KERNEL is None:
        _TRITON_RWKV7_DECODE_INPLACE_KERNEL = _get_triton_rwkv7_decode_inplace_kernel()

    r_c = r if r.is_contiguous() else r.contiguous()
    w_c = w if w.is_contiguous() else w.contiguous()
    k_c = k if k.is_contiguous() else k.contiguous()
    v_c = v if v.is_contiguous() else v.contiguous()
    kk_c = kk if kk.is_contiguous() else kk.contiguous()
    a_c = a if a.is_contiguous() else a.contiguous()

    bsz, _t, n_heads, k_dim = (int(k_c.shape[0]), int(k_c.shape[1]), int(k_c.shape[2]), int(k_c.shape[3]))
    v_dim = int(v_c.shape[3])
    o = torch.empty_like(v_c)
    bk = triton.next_power_of_2(k_dim)
    bv = 32 if v_dim >= 32 else 16
    grid = (triton.cdiv(v_dim, bv) * bsz * n_heads,)
    _TRITON_RWKV7_DECODE_INPLACE_KERNEL[grid](
        r_c,
        w_c,
        k_c,
        v_c,
        kk_c,
        a_c,
        o,
        initial_state,
        float(scale),
        K=k_dim,
        V=v_dim,
        BK=bk,
        BV=bv,
        num_warps=4,
    )
    return o, initial_state


def _verify_triton_rwkv7_decode_inplace(device: Any) -> bool:
    global _TRITON_RWKV7_DECODE_VERIFIED
    if _TRITON_RWKV7_DECODE_VERIFIED is not None:
        return _TRITON_RWKV7_DECODE_VERIFIED
    try:
        import torch  # type: ignore[import-not-found]
        from fla.ops.rwkv7.fused_recurrent import fused_mul_recurrent_rwkv7 as _orig_r7  # type: ignore[import-not-found]

        if not torch.cuda.is_available():
            _TRITON_RWKV7_DECODE_VERIFIED = False
            return False
        gen = torch.Generator(device="cpu").manual_seed(59)
        with torch.no_grad():
            for dt in (torch.float32, torch.bfloat16):
                bsz, h, k_dim, v_dim = 4, 4, 64, 64
                r = torch.randn((bsz, 1, h, k_dim), generator=gen, dtype=torch.float32).to(device=device, dtype=dt)
                w = (-torch.rand((bsz, 1, h, k_dim), generator=gen, dtype=torch.float32) - 0.1).to(device=device, dtype=dt)
                k = torch.randn((bsz, 1, h, k_dim), generator=gen, dtype=torch.float32).to(device=device, dtype=dt)
                v = torch.randn((bsz, 1, h, v_dim), generator=gen, dtype=torch.float32).to(device=device, dtype=dt)
                kk = torch.randn((bsz, 1, h, k_dim), generator=gen, dtype=torch.float32).to(device=device, dtype=dt) * 0.2
                a = torch.rand((bsz, 1, h, k_dim), generator=gen, dtype=torch.float32).to(device=device, dtype=dt)
                h0 = torch.randn((bsz, h, k_dim, v_dim), generator=gen, dtype=torch.float32).to(device=device)
                h_ip = h0.clone()
                o_ref, s_ref = _orig_r7(r, w, k, v, kk, a, scale=1.0, initial_state=h0.clone(), output_final_state=True)
                o_ip, s_ip = _run_triton_rwkv7_decode_step1_inplace(r, w, k, v, kk, a, 1.0, h_ip)
                if (
                    s_ip.data_ptr() != h_ip.data_ptr()
                    or not bool(torch.isfinite(o_ip).all().item())
                    or not bool(torch.isfinite(s_ip).all().item())
                    or float((o_ref.float() - o_ip.float()).abs().max().item()) > 1e-5
                    or float((s_ref.float() - s_ip.float()).abs().max().item()) > 1e-5
                ):
                    _TRITON_RWKV7_DECODE_VERIFIED = False
                    return False
        _TRITON_RWKV7_DECODE_VERIFIED = True
        return True
    except Exception:
        _TRITON_RWKV7_DECODE_VERIFIED = False
        return False


__all__ = [
    "_TRITON_RWKV7_DECODE_INPLACE_KERNEL",
    "_TRITON_RWKV7_DECODE_VERIFIED",
    "_TRITON_TOKEN_SHIFT_STEP1_KERNEL",
    "_TRITON_TOKEN_SHIFT_VERIFIED",
    "_get_triton_rwkv7_decode_inplace_kernel",
    "_get_triton_token_shift_step1_kernel",
    "_run_triton_rwkv7_decode_step1_inplace",
    "_run_triton_token_shift_step1_inplace",
    "_verify_triton_rwkv7_decode_inplace",
    "_verify_triton_token_shift_step1",
]
