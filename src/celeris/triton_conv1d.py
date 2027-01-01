"""Zero-compile Pure-Triton `causal_conv1d_update` & Mamba2 `selective_state_update` with Parity Verification.

Replaces HuggingFace's slow multi-kernel PyTorch fallbacks (`cat + copy_ + F.conv1d + slice + silu`
and reference Mamba/Mamba2 state updates) with single fused Triton kernels when compiled C++
wheels (`causal-conv1d`, `mamba-ssm`) are unavailable (e.g. Python 3.13 / CUDA 13 / Windows / Blackwell).

Design invariants:
  - **Zero C++ compilation**: pure Triton JIT, 100% CUDA Graph capturable, zero transpose.
  - **Exact mathematical parity**: FP32 accumulation matching `transformers` reference semantics,
    supporting optional slot-pool `conv_state_indices` / `state_batch_indices`.
  - **Live startup parity probe**: self-verifies BF16 & FP32 outputs AND in-place state mutations
    against exact reference PyTorch implementations before activating.
  - **Never overrides native C++ wheels** and cleanly supports `uninstall_*` rollback for parity gates.
"""
from __future__ import annotations

import importlib
import importlib.machinery
import importlib.util
import sys
from types import ModuleType
from typing import Any

from celeris.runtime_hooks import needs_autograd

_HAS_TRITON_CACHE: bool | None = None
_TRITON_CONV1D_VERIFIED: bool | None = None
_NATIVE_CAUSAL_CONV1D_PRESENT: bool | None = None
_SHIM_INSTALLED: bool = False
_PATCHED_CONV1D_MODULES: set[str] = set()

_TRITON_MAMBA2_VERIFIED: bool | None = None
_NATIVE_MAMBA_SSM_PRESENT: bool | None = None
_PATCHED_MAMBA2_MODULES: dict[str, list[str]] = {}


def _has_triton() -> bool:
    """Memoized check for Triton availability (never calls `find_spec` on hot decode steps)."""
    global _HAS_TRITON_CACHE
    if _HAS_TRITON_CACHE is not None:
        return _HAS_TRITON_CACHE
    try:
        if importlib.util.find_spec("triton") is None:
            _HAS_TRITON_CACHE = False
            return False
        import triton  # type: ignore[import-not-found]  # noqa: F401
        import triton.language as tl  # type: ignore[import-not-found]  # noqa: F401

        _HAS_TRITON_CACHE = True
        return True
    except Exception:
        _HAS_TRITON_CACHE = False
        return False


def has_native_causal_conv1d() -> bool:
    """Return True if a real compiled `causal_conv1d` package (not Celeris's Triton shim) is installed."""
    global _NATIVE_CAUSAL_CONV1D_PRESENT
    if _NATIVE_CAUSAL_CONV1D_PRESENT is not None:
        return _NATIVE_CAUSAL_CONV1D_PRESENT
    existing = sys.modules.get("causal_conv1d")
    if existing is not None and getattr(existing, "__celeris_triton_shim__", False):
        _NATIVE_CAUSAL_CONV1D_PRESENT = False
        return False
    try:
        spec = importlib.util.find_spec("causal_conv1d")
        if spec is None:
            _NATIVE_CAUSAL_CONV1D_PRESENT = False
            return False
        mod = importlib.import_module("causal_conv1d")
        ok = (
            not getattr(mod, "__celeris_triton_shim__", False)
            and callable(getattr(mod, "causal_conv1d_update", None))
            and callable(getattr(mod, "causal_conv1d_fn", None))
        )
        _NATIVE_CAUSAL_CONV1D_PRESENT = ok
        return ok
    except Exception:
        _NATIVE_CAUSAL_CONV1D_PRESENT = False
        return False


def _ref_causal_conv1d_update(
    x: Any,
    conv_state: Any,
    weight: Any,
    bias: Any | None = None,
    activation: str | None = None,
    conv_state_indices: Any | None = None,
) -> Any:
    """Exact PyTorch reference implementation matching HuggingFace `transformers` semantics."""
    import torch
    import torch.nn.functional as F

    is_2d = x.ndim == 2
    x3 = x.unsqueeze(-1) if is_2d else x
    bsz, d_model, seq_len = x3.shape
    state_len = int(conv_state.shape[-1])
    grad_mode = needs_autograd(x, conv_state, weight, bias)

    if conv_state_indices is not None:
        idx_l = conv_state_indices.to(device=conv_state.device, dtype=torch.long)
        valid_rows = idx_l >= 0
        safe_idx = idx_l.clamp_min(0)
        sel_state = conv_state.index_select(0, safe_idx)
        x_new = torch.cat([sel_state, x3], dim=-1).to(weight.dtype)
        upd = x_new[:, :, -state_len:].to(conv_state.dtype)
        if grad_mode:
            if not getattr(conv_state, "requires_grad", False):
                with torch.no_grad():
                    upd_d = upd.detach()
                    if bool(valid_rows.all().item()):
                        conv_state.index_copy_(0, safe_idx, upd_d)
                    else:
                        v_pos = torch.nonzero(valid_rows, as_tuple=False).reshape(-1)
                        if v_pos.numel() > 0:
                            conv_state.index_copy_(0, safe_idx.index_select(0, v_pos), upd_d.index_select(0, v_pos))
        else:
            if bool(valid_rows.all().item()):
                conv_state.index_copy_(0, safe_idx, upd)
            else:
                v_pos = torch.nonzero(valid_rows, as_tuple=False).reshape(-1)
                if v_pos.numel() > 0:
                    conv_state.index_copy_(0, safe_idx.index_select(0, v_pos), upd.index_select(0, v_pos))
        out = F.conv1d(x_new, weight.unsqueeze(1), bias, padding=0, groups=d_model)
        out = out[:, :, -seq_len:]
        if activation in ("silu", "swish"):
            out = F.silu(out)
        elif activation is not None:
            raise ValueError(f"Unsupported activation={activation!r} in causal_conv1d_update")
        out = out.masked_fill(~valid_rows[:, None, None], 0).to(x.dtype)
        return out.squeeze(-1) if is_2d else out

    x_new = torch.cat([conv_state, x3], dim=-1).to(weight.dtype)
    if grad_mode:
        if not getattr(conv_state, "requires_grad", False):
            with torch.no_grad():
                conv_state.copy_(x_new[:, :, -state_len:].detach().to(conv_state.dtype))
    else:
        conv_state.copy_(x_new[:, :, -state_len:].to(conv_state.dtype))
    out = F.conv1d(x_new, weight.unsqueeze(1), bias, padding=0, groups=d_model)
    out = out[:, :, -seq_len:]
    if activation in ("silu", "swish"):
        out = F.silu(out)
    elif activation is not None:
        raise ValueError(f"Unsupported activation={activation!r} in causal_conv1d_update")
    out = out.to(x.dtype)
    return out.squeeze(-1) if is_2d else out


def _ref_causal_conv1d_fn(
    x: Any,
    weight: Any,
    bias: Any | None = None,
    activation: str | None = None,
    dilation: int = 1,
    **kwargs: Any,
) -> Any:
    """Exact cuDNN `F.conv1d` + optional SiLU prefill implementation (already cuDNN-accelerated)."""
    import torch
    import torch.nn.functional as F

    grad_mode = needs_autograd(x, weight, bias)
    # Handle optional cu_seqlens packed sequences via fla (forward-only) or per-seq F.conv1d (autograd)
    cu_seqlens = kwargs.get("cu_seqlens")
    if cu_seqlens is not None:
        if not grad_mode:
            try:
                from fla.modules.causal_conv1d.ops import causal_conv1d_fwd as _fla_fwd  # type: ignore[import-not-found]

                x_btd = x.transpose(1, 2).contiguous()
                y_btd, _ = _fla_fwd(
                    x=x_btd,
                    weight=weight,
                    bias=bias,
                    activation=activation,
                    cu_seqlens=cu_seqlens,
                )
                return y_btd.transpose(1, 2).contiguous().to(x.dtype)
            except Exception:
                pass
        # Exact differentiable per-sequence causal conv1d along packed sequence boundaries
        cu_list = cu_seqlens.tolist() if hasattr(cu_seqlens, "tolist") else [int(v) for v in cu_seqlens]
        _, d_model_p, _ = x.shape
        w_len_p = int(weight.shape[-1])
        pad_p = (w_len_p - 1) * int(dilation)
        parts = []
        for s0, s1 in zip(cu_list[:-1], cu_list[1:]):
            s0_i, s1_i = int(s0), int(s1)
            if s1_i <= s0_i:
                continue
            seg = F.conv1d(
                x[:, :, s0_i:s1_i].to(weight.dtype),
                weight=weight.unsqueeze(1),
                bias=bias,
                padding=pad_p,
                groups=d_model_p,
                dilation=int(dilation),
            )[:, :, : (s1_i - s0_i)]
            if activation in ("silu", "swish"):
                seg = F.silu(seg)
            elif activation is not None:
                raise ValueError(f"Unsupported activation={activation!r} in causal_conv1d_fn")
            parts.append(seg)
        if parts:
            return torch.cat(parts, dim=-1).to(x.dtype)
        return x.new_empty(x.shape)

    _, d_model, seq_len = x.shape
    w_len = int(weight.shape[-1])
    pad = (w_len - 1) * int(dilation)
    out = F.conv1d(
        x.to(weight.dtype),
        weight=weight.unsqueeze(1),
        bias=bias,
        padding=pad,
        groups=d_model,
        dilation=int(dilation),
    )[:, :, :seq_len]
    if activation in ("silu", "swish"):
        out = F.silu(out)
    elif activation is not None:
        raise ValueError(f"Unsupported activation={activation!r} in causal_conv1d_fn")
    return out.to(x.dtype)


def _get_triton_update_kernel() -> Any:
    import triton  # type: ignore[import-not-found]
    import triton.language as tl  # type: ignore[import-not-found]

    @triton.jit
    def _causal_conv1d_update_1tok_kernel(
        X_ptr,
        S_ptr,
        W_ptr,
        B_ptr,
        Y_ptr,
        IDX_ptr,
        stride_xb,
        stride_xd,
        stride_sb,
        stride_sd,
        stride_sw,
        stride_wd,
        stride_ww,
        stride_yb,
        stride_yd,
        D,
        W: tl.constexpr,
        W_PAD: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        USE_SILU: tl.constexpr,
        HAS_STATE_IDX: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_d = tl.program_id(1)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        offs_w = tl.arange(0, W_PAD)
        mask_w = offs_w < W

        if HAS_STATE_IDX:
            state_row = tl.load(IDX_ptr + pid_b).to(tl.int64)
            row_valid = state_row >= 0
            safe_row = tl.where(row_valid, state_row, 0)
        else:
            row_valid = True
            safe_row = pid_b.to(tl.int64)

        mask_d_valid = mask_d & row_valid
        mask_dw = mask_d_valid[:, None] & mask_w[None, :]

        # 1. Load incoming 1-token x[b, d]
        x_raw = tl.load(X_ptr + pid_b * stride_xb + offs_d * stride_xd, mask=mask_d_valid, other=0.0)

        # 2. Coalesced 2D load of shifted conv_state[state_row, d, 1..W-1]
        s_base = S_ptr + safe_row * stride_sb + offs_d[:, None] * stride_sd
        mask_shift = mask_d_valid[:, None] & (offs_w[None, :] < (W - 1))
        s_shift = tl.load(s_base + (offs_w[None, :] + 1) * stride_sw, mask=mask_shift, other=0.0)
        new_state = tl.where(offs_w[None, :] == (W - 1), x_raw.to(s_shift.dtype)[:, None], s_shift)

        # 3. Coalesced 2D in-place write back of updated conv_state[state_row, d, 0..W-1]
        tl.store(s_base + offs_w[None, :] * stride_sw, new_state, mask=mask_dw)

        # 4. Coalesced 2D load of depthwise weight[d, 0..W-1] + FP32 dot reduction + optional bias & SiLU
        w_vals = tl.load(
            W_ptr + offs_d[:, None] * stride_wd + offs_w[None, :] * stride_ww,
            mask=mask_dw,
            other=0.0,
        )
        acc = tl.sum(new_state.to(tl.float32) * w_vals.to(tl.float32), axis=1)
        if HAS_BIAS:
            acc += tl.load(B_ptr + offs_d, mask=mask_d_valid, other=0.0).to(tl.float32)
        if USE_SILU:
            acc = acc * tl.sigmoid(acc)
        if HAS_STATE_IDX:
            acc = tl.where(row_valid, acc, 0.0)

        tl.store(Y_ptr + pid_b * stride_yb + offs_d * stride_yd, acc, mask=mask_d)

    return _causal_conv1d_update_1tok_kernel


_KERNEL_SINGLETON: Any | None = None


def triton_causal_conv1d_update(
    x: Any,
    conv_state: Any,
    weight: Any,
    bias: Any | None = None,
    activation: str | None = None,
    cache_seqlens: Any | None = None,
    conv_state_indices: Any | None = None,
    **kwargs: Any,
) -> Any:
    """Single-kernel fused Triton `causal_conv1d_update` for 1-token CUDA decode (CUDA Graph safe).

    Matches HuggingFace `causal_conv1d_update(x, conv_state, weight, bias, activation)` signature,
    including optional 1D `conv_state_indices` indirect slot-pool lookup.
    """
    global _KERNEL_SINGLETON
    import torch

    is_2d = x.ndim == 2
    seq_len = 1 if is_2d else int(x.shape[-1])
    w_len = int(weight.shape[-1])
    state_len = int(conv_state.shape[-1])
    has_idx = conv_state_indices is not None
    idx_ok = (not has_idx) or (
        torch.is_tensor(conv_state_indices)
        and conv_state_indices.is_cuda
        and conv_state_indices.ndim == 1
        and int(conv_state_indices.shape[0]) == int(x.shape[0])
    )

    can_triton = (
        not needs_autograd(x, conv_state, weight, bias)
        and x.is_cuda
        and conv_state.is_cuda
        and weight.is_cuda
        and seq_len == 1
        and state_len == w_len
        and 2 <= w_len <= 16
        and activation in (None, "silu", "swish")
        and cache_seqlens is None
        and idx_ok
        and _has_triton()
    )
    if not can_triton:
        return _ref_causal_conv1d_update(
            x,
            conv_state,
            weight,
            bias=bias,
            activation=activation,
            conv_state_indices=conv_state_indices,
        )

    import triton  # type: ignore[import-not-found]

    if _KERNEL_SINGLETON is None:
        _KERNEL_SINGLETON = _get_triton_update_kernel()

    x2 = x if is_2d else x[:, :, 0]
    bsz, d_model = int(x2.shape[0]), int(x2.shape[1])
    y2 = torch.empty((bsz, d_model), dtype=x.dtype, device=x.device)

    has_bias = bias is not None
    b_ptr = bias if has_bias else weight  # unused when HAS_BIAS=False
    idx_ptr = conv_state_indices.contiguous() if has_idx else x2  # unused when HAS_STATE_IDX=False
    w_pad = 1
    while w_pad < w_len:
        w_pad <<= 1
    block_d = 128 if d_model >= 512 else 64
    grid = (bsz, triton.cdiv(d_model, block_d))

    _KERNEL_SINGLETON[grid](
        x2,
        conv_state,
        weight,
        b_ptr,
        y2,
        idx_ptr,
        int(x2.stride(0)),
        int(x2.stride(1)),
        int(conv_state.stride(0)),
        int(conv_state.stride(1)),
        int(conv_state.stride(2)),
        int(weight.stride(0)),
        int(weight.stride(1)),
        int(y2.stride(0)),
        int(y2.stride(1)),
        d_model,
        W=w_len,
        W_PAD=w_pad,
        HAS_BIAS=has_bias,
        USE_SILU=(activation in ("silu", "swish")),
        HAS_STATE_IDX=has_idx,
        BLOCK_D=block_d,
        num_warps=4,
    )
    return y2 if is_2d else y2.unsqueeze(-1)


def triton_causal_conv1d_fn(
    x: Any,
    weight: Any,
    bias: Any | None = None,
    activation: str | None = None,
    dilation: int = 1,
    **kwargs: Any,
) -> Any:
    """Fast prefill `causal_conv1d_fn` backed by cuDNN depthwise `F.conv1d` (+ optional `fla` packed path)."""
    return _ref_causal_conv1d_fn(x, weight, bias=bias, activation=activation, dilation=dilation, **kwargs)


def verify_triton_causal_conv1d(device: Any | None = None) -> bool:
    """Run a fast (<5ms) live numerical parity probe on CUDA before enabling the Triton kernel."""
    global _TRITON_CONV1D_VERIFIED
    if _TRITON_CONV1D_VERIFIED is not None:
        return _TRITON_CONV1D_VERIFIED
    try:
        import torch

        if not (torch.cuda.is_available() and _has_triton()):
            _TRITON_CONV1D_VERIFIED = False
            return False
        dev = device if (device is not None and getattr(device, "type", str(device)).startswith("cuda")) else torch.device("cuda")
        gen = torch.Generator(device="cpu").manual_seed(0)
        with torch.no_grad():
            for dt, abs_tol, rel_tol in (
                (torch.float32, 1e-4, 1e-4),
                (torch.bfloat16, 0.08, 1e-2),
            ):
                x = torch.randn((3, 256, 1), generator=gen, dtype=torch.float32).to(device=dev, dtype=dt)
                s_ref = torch.randn((3, 256, 4), generator=gen, dtype=torch.float32).to(device=dev, dtype=dt)
                s_tri = s_ref.clone()
                w = torch.randn((256, 4), generator=gen, dtype=torch.float32).to(device=dev, dtype=dt)
                b = torch.randn((256,), generator=gen, dtype=torch.float32).to(device=dev, dtype=dt)

                y_ref = _ref_causal_conv1d_update(x, s_ref, w, bias=b, activation="silu")
                y_tri = triton_causal_conv1d_update(x, s_tri, w, bias=b, activation="silu")
                if not (torch.isfinite(y_tri).all().item() and torch.isfinite(s_tri).all().item()):
                    _TRITON_CONV1D_VERIFIED = False
                    return False
                y_rf = y_ref.float()
                y_tf = y_tri.float()
                y_err = float((y_rf - y_tf).abs().max().item())
                y_rel = float((y_rf - y_tf).norm().item()) / float(y_rf.norm().clamp_min(1e-6).item())
                s_err = float((s_ref.float() - s_tri.float()).abs().max().item())
                eff_abs = max(abs_tol, rel_tol * float(y_rf.abs().max().item()))
                if y_err > eff_abs or y_rel > rel_tol or s_err > 1e-5:
                    _TRITON_CONV1D_VERIFIED = False
                    return False
        _TRITON_CONV1D_VERIFIED = True
        return True
    except Exception:
        _TRITON_CONV1D_VERIFIED = False
        return False


def triton_causal_conv1d_available(device: Any | None = None) -> bool:
    """Return True if either native `causal-conv1d` OR verified Celeris pure-Triton `causal_conv1d` is ready."""
    if has_native_causal_conv1d():
        return True
    return verify_triton_causal_conv1d(device=device)


def install_triton_causal_conv1d(
    model_or_modules: Any | None = None,
    *,
    device: Any | None = None,
) -> bool:
    """Install Celeris's parity-verified pure-Triton `causal_conv1d` shim if native C++ `causal_conv1d` is absent.

    Works regardless of import order:
      1. Registers a virtual `sys.modules["causal_conv1d"]` module so future HuggingFace model
         imports pick up `causal_conv1d_update` & `causal_conv1d_fn` natively with zero fallback warnings.
      2. Hot-patches already-imported `transformers.models.*` modules (and any module owning layers
         of `model_or_modules`) whose `causal_conv1d_update` / `causal_conv1d_fn` globals fell back.
    """
    global _SHIM_INSTALLED

    def _maybe_chain_mamba2() -> None:
        if model_or_modules is None:
            return
        try:
            from celeris.model_spec import model_has_mamba_ssm

            if model_has_mamba_ssm(model_or_modules):
                install_triton_mamba2_ssm(model_or_modules, device=device)
        except Exception:
            pass

    native_cc = has_native_causal_conv1d()
    use_native_fn = False
    native_upd: Any = None
    native_fn: Any = None
    if native_cc:
        try:
            import causal_conv1d as _ncc  # type: ignore[import-not-found]

            native_upd = getattr(_ncc, "causal_conv1d_update", None)
            native_fn = getattr(_ncc, "causal_conv1d_fn", None)
            use_native_fn = callable(native_upd) and callable(native_fn)
        except Exception:
            use_native_fn = False

    if not use_native_fn:
        if not verify_triton_causal_conv1d(device=device):
            _maybe_chain_mamba2()
            return False

        if "causal_conv1d" not in sys.modules:
            mod = ModuleType("causal_conv1d")
            mod.__celeris_triton_shim__ = True  # type: ignore[attr-defined]
            mod.__file__ = __file__
            mod.__spec__ = importlib.machinery.ModuleSpec("causal_conv1d", loader=None)
            mod.causal_conv1d_update = triton_causal_conv1d_update  # type: ignore[attr-defined]
            mod.causal_conv1d_fn = triton_causal_conv1d_fn  # type: ignore[attr-defined]
            sys.modules["causal_conv1d"] = mod
            _SHIM_INSTALLED = True
        else:
            existing_mod = sys.modules["causal_conv1d"]
            if getattr(existing_mod, "__celeris_triton_shim__", False) and getattr(existing_mod, "__spec__", None) is None:
                existing_mod.__spec__ = importlib.machinery.ModuleSpec("causal_conv1d", loader=None)

        tf_iu = sys.modules.get("transformers.utils.import_utils")
        if tf_iu is not None:
            if hasattr(tf_iu, "_causal_conv1d_available"):
                if not hasattr(tf_iu, "_celeris_orig_causal_conv1d_available"):
                    setattr(tf_iu, "_celeris_orig_causal_conv1d_available", getattr(tf_iu, "_causal_conv1d_available"))
                setattr(tf_iu, "_causal_conv1d_available", True)
            avail_fn = getattr(tf_iu, "is_causal_conv1d_available", None)
            cache_clear = getattr(avail_fn, "cache_clear", None)
            if callable(cache_clear):
                try:
                    cache_clear()
                except Exception:
                    pass

    # Hot-patch already-imported HF & FLA modeling modules.
    # CRITICAL: in transformers 5.x with `USE_HUB_KERNELS=0`, `@use_kernel_func_from_hub_with_fallback`
    # wraps `causal_conv1d_update`/`causal_conv1d_fn` in a `Func` module that silently falls back to
    # slow unfused PyTorch EVEN WHEN native `causal_conv1d` IS installed! Patch those hub `Func` wrappers
    # directly to native `causal_conv1d` (when installed) or verified pure-Triton kernels.
    target_mod_names: set[str] = {
        name
        for name in list(sys.modules.keys())
        if name.startswith("transformers.models.") or name.startswith("fla.layers.")
    }
    if model_or_modules is not None:
        inner = getattr(model_or_modules, "inner", model_or_modules)
        for obj in (model_or_modules, inner):
            mn = getattr(type(obj), "__module__", None)
            if mn:
                target_mod_names.add(mn)
        layers = getattr(model_or_modules, "layers", None) or getattr(inner, "layers", None) or ()
        for lyr in layers:
            mn = getattr(type(lyr), "__module__", None)
            if mn:
                target_mod_names.add(mn)
            for sub_attr in ("linear_attn", "mamba", "mixer"):
                sub = getattr(lyr, sub_attr, None)
                if sub is not None:
                    smn = getattr(type(sub), "__module__", None)
                    if smn:
                        target_mod_names.add(smn)

    def _is_hub_kernel_func_wrapper(obj: Any) -> bool:
        t = type(obj)
        return t.__name__ == "Func" and "transformers." in getattr(t, "__module__", "")

    def _make_safe_native_update(fn_upd: Any, fallback_upd: Any) -> Any:
        def _upd(x: Any, conv_state: Any, weight: Any, bias: Any = None, activation: Any = None, **kw: Any) -> Any:
            if (not getattr(x, "is_cuda", False)) or needs_autograd(x, conv_state, weight, bias):
                return fallback_upd(x, conv_state, weight, bias, activation=activation, **kw)
            try:
                if kw:
                    return fn_upd(x, conv_state, weight, bias, activation=activation, **kw)
                return fn_upd(x, conv_state, weight, bias, activation=activation)
            except Exception:
                return fallback_upd(x, conv_state, weight, bias, activation=activation, **kw)

        return _upd

    def _make_safe_native_fn(fn_cf: Any, fallback_cf: Any) -> Any:
        def _cf(x: Any, weight: Any, bias: Any = None, activation: Any = None, **kw: Any) -> Any:
            if not getattr(x, "is_cuda", False) or int(kw.get("dilation", 1) or 1) != 1:
                return fallback_cf(x, weight, bias, activation=activation, **kw)
            try:
                return fn_cf(x, weight, bias, activation=activation)
            except Exception:
                return fallback_cf(x, weight, bias, activation=activation, **kw)

        return _cf

    for mn in target_mod_names:
        m = sys.modules.get(mn)
        if m is None:
            continue
        if hasattr(m, "causal_conv1d_update") and not getattr(m, "_celeris_triton_conv1d_patched", False):
            cur_upd = getattr(m, "causal_conv1d_update")
            if use_native_fn and not _is_hub_kernel_func_wrapper(cur_upd):
                continue
            setattr(m, "_celeris_orig_causal_conv1d_update", cur_upd)
            upd_repl = _make_safe_native_update(native_upd, cur_upd) if use_native_fn else triton_causal_conv1d_update
            setattr(m, "causal_conv1d_update", upd_repl)
            if hasattr(m, "causal_conv1d_fn"):
                cur_fn = getattr(m, "causal_conv1d_fn")
                setattr(m, "_celeris_orig_causal_conv1d_fn", cur_fn)
                fn_repl = _make_safe_native_fn(native_fn, cur_fn) if use_native_fn else triton_causal_conv1d_fn
                setattr(m, "causal_conv1d_fn", fn_repl)
            setattr(m, "_celeris_triton_conv1d_patched", True)
            _PATCHED_CONV1D_MODULES.add(mn)

    # Auto-chain pure-Triton Mamba2 SSD patch whenever caller passes a Mamba/Mamba2/Codestral model
    # so pre-engine probes (e.g. shape detection / calibration) never hit FLA/HF's 4 GiB PyTorch fallback!
    _maybe_chain_mamba2()
    return True


def uninstall_triton_causal_conv1d() -> int:
    """Restore original HF `causal_conv1d_update` / `causal_conv1d_fn` globals and drop virtual shim."""
    global _SHIM_INSTALLED
    restored = 0
    for mn in list(_PATCHED_CONV1D_MODULES):
        m = sys.modules.get(mn)
        if m is not None and getattr(m, "_celeris_triton_conv1d_patched", False):
            if hasattr(m, "_celeris_orig_causal_conv1d_update"):
                setattr(m, "causal_conv1d_update", getattr(m, "_celeris_orig_causal_conv1d_update"))
                delattr(m, "_celeris_orig_causal_conv1d_update")
            if hasattr(m, "_celeris_orig_causal_conv1d_fn"):
                setattr(m, "causal_conv1d_fn", getattr(m, "_celeris_orig_causal_conv1d_fn"))
                delattr(m, "_celeris_orig_causal_conv1d_fn")
            setattr(m, "_celeris_triton_conv1d_patched", False)
            restored += 1
        _PATCHED_CONV1D_MODULES.discard(mn)
    existing = sys.modules.get("causal_conv1d")
    if existing is not None and getattr(existing, "__celeris_triton_shim__", False):
        sys.modules.pop("causal_conv1d", None)
        _SHIM_INSTALLED = False
    tf_iu = sys.modules.get("transformers.utils.import_utils")
    if tf_iu is not None:
        if hasattr(tf_iu, "_celeris_orig_causal_conv1d_available"):
            setattr(tf_iu, "_causal_conv1d_available", getattr(tf_iu, "_celeris_orig_causal_conv1d_available"))
            delattr(tf_iu, "_celeris_orig_causal_conv1d_available")
        avail_fn = getattr(tf_iu, "is_causal_conv1d_available", None)
        cache_clear = getattr(avail_fn, "cache_clear", None)
        if callable(cache_clear):
            try:
                cache_clear()
            except Exception:
                pass
    return restored


# =============================================================================
# Pure-Triton Mamba2 / Mamba1 `selective_state_update` (Zero-Compile, CUDA Graph Safe)
# =============================================================================


def has_native_mamba_ssm() -> bool:
    """Return True if a real compiled `mamba_ssm` package with `selective_state_update` is installed."""
    global _NATIVE_MAMBA_SSM_PRESENT
    if _NATIVE_MAMBA_SSM_PRESENT is not None:
        return _NATIVE_MAMBA_SSM_PRESENT
    try:
        spec = importlib.util.find_spec("mamba_ssm")
        if spec is None:
            _NATIVE_MAMBA_SSM_PRESENT = False
            return False
        mod = importlib.import_module("mamba_ssm.ops.triton.selective_state_update")
        ok = callable(getattr(mod, "selective_state_update", None))
        _NATIVE_MAMBA_SSM_PRESENT = ok
        return ok
    except Exception:
        _NATIVE_MAMBA_SSM_PRESENT = False
        return False


def _ref_selective_state_update(
    state: Any,
    x: Any,
    dt: Any,
    A: Any,
    B: Any,
    C: Any,
    D: Any | None = None,
    z: Any | None = None,
    dt_bias: Any | None = None,
    dt_softplus: bool = False,
    state_batch_indices: Any | None = None,
) -> Any:
    """Exact PyTorch reference matching HF `mamba2_selective_state_update` & `mamba_selective_state_update`."""
    import torch
    import torch.nn.functional as F

    is_mamba1 = state.ndim == 3
    if is_mamba1:
        # Promote Mamba1 `[B, D, N]` -> `[B, 1, D, N]` sharing underlying storage
        s4 = state.unsqueeze(1)
        x3 = x.unsqueeze(1)
        dt3 = dt.unsqueeze(1)
        a3 = A.unsqueeze(0)
        b3 = B.unsqueeze(1)
        c3 = C.unsqueeze(1)
        d2 = D.unsqueeze(0) if D is not None else None
        dtb2 = dt_bias.unsqueeze(0) if dt_bias is not None else None
        z3 = z.unsqueeze(1) if z is not None else None
    else:
        s4, x3, dt3, a3, b3, c3, d2, dtb2, z3 = state, x, dt, A, B, C, D, dt_bias, z

    bsz, num_heads, head_dim = int(x3.shape[0]), int(x3.shape[1]), int(x3.shape[2])
    num_groups = int(b3.shape[1])
    state_size = int(b3.shape[-1])

    dt_eff = dt3.float()
    if dtb2 is not None:
        dt_eff = dt_eff + dtb2.float()
    if dt_softplus:
        dt_eff = F.softplus(dt_eff)
    dt_exp = dt_eff[..., None]

    dA = torch.exp(dt_exp.float() * a3.float()).to(device=s4.device)

    b_exp = b3.reshape(bsz, num_groups, 1, state_size).expand(
        bsz, num_groups, num_heads // num_groups, state_size
    ).reshape(bsz, num_heads, 1, state_size)
    dBx = (dt_exp.float() * b_exp.float() * x3.float()[..., None]).to(device=s4.device)

    grad_mode = needs_autograd(s4, x3, dt3, a3, b3, c3, d2, dtb2, z3)
    if state_batch_indices is not None:
        idx_l = state_batch_indices.to(device=s4.device, dtype=torch.long)
        valid_rows = idx_l >= 0
        safe_idx = idx_l.clamp_min(0)
        cur_s = s4.index_select(0, safe_idx).float()
        ssm_states = cur_s * dA + dBx
        upd = ssm_states.to(s4.dtype)
        if grad_mode:
            if not getattr(s4, "requires_grad", False):
                with torch.no_grad():
                    upd_d = upd.detach()
                    if bool(valid_rows.all().item()):
                        s4.index_copy_(0, safe_idx, upd_d)
                    else:
                        v_pos = torch.nonzero(valid_rows, as_tuple=False).reshape(-1)
                        if v_pos.numel() > 0:
                            s4.index_copy_(0, safe_idx.index_select(0, v_pos), upd_d.index_select(0, v_pos))
        else:
            if bool(valid_rows.all().item()):
                s4.index_copy_(0, safe_idx, upd)
            else:
                v_pos = torch.nonzero(valid_rows, as_tuple=False).reshape(-1)
                if v_pos.numel() > 0:
                    s4.index_copy_(0, safe_idx.index_select(0, v_pos), upd.index_select(0, v_pos))
    else:
        # Clone `s4` before multiplying under autograd: when `s4.dtype == float32`, `s4.float()`
        # returns `s4` itself, so in-place `s4.copy_(...)` would bump `s4._version` and crash backward!
        s_prev = s4.float().clone() if grad_mode else s4.float()
        ssm_states = s_prev * dA + dBx
        if grad_mode:
            if not getattr(s4, "requires_grad", False):
                with torch.no_grad():
                    s4.copy_(ssm_states.detach().to(s4.dtype))
        else:
            s4.copy_(ssm_states.to(s4.dtype))

    c_exp = c3.reshape(bsz, num_groups, 1, state_size).expand(
        bsz, num_groups, num_heads // num_groups, state_size
    ).reshape(bsz, num_heads, state_size)
    out = torch.sum(ssm_states * c_exp.float().unsqueeze(2), dim=-1)

    if d2 is not None:
        out = out + x3.float() * d2.float()
    if z3 is not None:
        out = out * F.silu(z3.float())
    if state_batch_indices is not None:
        valid_rows = state_batch_indices.to(device=out.device, dtype=torch.long) >= 0
        out = out.masked_fill(~valid_rows[:, None, None], 0.0)
    out = out.to(x3.dtype)
    return out.squeeze(1) if is_mamba1 else out


def _get_triton_mamba2_ssm_kernel() -> Any:
    import triton  # type: ignore[import-not-found]
    import triton.language as tl  # type: ignore[import-not-found]

    @triton.jit
    def _selective_state_update_kernel(
        S_ptr,
        X_ptr,
        DT_ptr,
        A_ptr,
        B_ptr,
        C_ptr,
        D_ptr,
        Z_ptr,
        DTB_ptr,
        OUT_ptr,
        IDX_ptr,
        stride_sb,
        stride_sh,
        stride_sp,
        stride_sn,
        stride_xb,
        stride_xh,
        stride_xp,
        stride_dtb,
        stride_dth,
        stride_dtp,
        stride_ah,
        stride_ap,
        stride_an,
        stride_bb,
        stride_bg,
        stride_bn,
        stride_cb,
        stride_cg,
        stride_cn,
        stride_dh,
        stride_dp,
        stride_zb,
        stride_zh,
        stride_zp,
        stride_dtbh,
        stride_dtbp,
        stride_ob,
        stride_oh,
        stride_op,
        P,
        N,
        HEADS_PER_GROUP: tl.constexpr,
        BLOCK_P: tl.constexpr,
        N_PAD: tl.constexpr,
        HAS_D: tl.constexpr,
        HAS_Z: tl.constexpr,
        HAS_DT_BIAS: tl.constexpr,
        DT_SOFTPLUS: tl.constexpr,
        HAS_STATE_IDX: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_h = tl.program_id(1)
        pid_p = tl.program_id(2)

        offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
        mask_p = offs_p < P
        offs_n = tl.arange(0, N_PAD)
        mask_n = offs_n < N

        if HAS_STATE_IDX:
            state_row = tl.load(IDX_ptr + pid_b).to(tl.int64)
            row_valid = state_row >= 0
            safe_row = tl.where(row_valid, state_row, 0)
        else:
            row_valid = True
            safe_row = pid_b.to(tl.int64)

        mask_p_valid = mask_p & row_valid
        mask_pn = mask_p_valid[:, None] & mask_n[None, :]
        group_id = pid_h // HEADS_PER_GROUP

        x_val = tl.load(X_ptr + pid_b * stride_xb + pid_h * stride_xh + offs_p * stride_xp, mask=mask_p_valid, other=0.0).to(tl.float32)
        dt_val = tl.load(DT_ptr + pid_b * stride_dtb + pid_h * stride_dth + offs_p * stride_dtp, mask=mask_p_valid, other=0.0).to(tl.float32)
        if HAS_DT_BIAS:
            dt_val += tl.load(DTB_ptr + pid_h * stride_dtbh + offs_p * stride_dtbp, mask=mask_p_valid, other=0.0).to(tl.float32)
        if DT_SOFTPLUS:
            dt_val = tl.where(dt_val <= 20.0, tl.log(1.0 + tl.exp(dt_val)), dt_val)

        a_val = tl.load(
            A_ptr + pid_h * stride_ah + offs_p[:, None] * stride_ap + offs_n[None, :] * stride_an,
            mask=mask_pn,
            other=0.0,
        ).to(tl.float32)
        dA = tl.exp(dt_val[:, None] * a_val)

        b_val = tl.load(B_ptr + pid_b * stride_bb + group_id * stride_bg + offs_n * stride_bn, mask=mask_n & row_valid, other=0.0).to(tl.float32)
        c_val = tl.load(C_ptr + pid_b * stride_cb + group_id * stride_cg + offs_n * stride_cn, mask=mask_n & row_valid, other=0.0).to(tl.float32)

        s_ptrs = (
            S_ptr
            + safe_row * stride_sb
            + pid_h * stride_sh
            + offs_p[:, None] * stride_sp
            + offs_n[None, :] * stride_sn
        )
        s_old = tl.load(s_ptrs, mask=mask_pn, other=0.0).to(tl.float32)
        s_new = s_old * dA + (dt_val * x_val)[:, None] * b_val[None, :]
        tl.store(s_ptrs, s_new.to(S_ptr.dtype.element_ty), mask=mask_pn)

        out = tl.sum(s_new * c_val[None, :], axis=1)
        if HAS_D:
            d_val = tl.load(D_ptr + pid_h * stride_dh + offs_p * stride_dp, mask=mask_p_valid, other=0.0).to(tl.float32)
            out = out + x_val * d_val
        if HAS_Z:
            z_val = tl.load(Z_ptr + pid_b * stride_zb + pid_h * stride_zh + offs_p * stride_zp, mask=mask_p_valid, other=0.0).to(tl.float32)
            out = out * (z_val * tl.sigmoid(z_val))
        if HAS_STATE_IDX:
            out = tl.where(row_valid, out, 0.0)

        tl.store(
            OUT_ptr + pid_b * stride_ob + pid_h * stride_oh + offs_p * stride_op,
            out.to(OUT_ptr.dtype.element_ty),
            mask=mask_p,
        )

    return _selective_state_update_kernel


_MAMBA2_KERNEL_SINGLETON: Any | None = None


def triton_selective_state_update(
    state: Any,
    x: Any = None,
    dt: Any = None,
    A: Any = None,
    B: Any = None,
    C: Any = None,
    D: Any | None = None,
    z: Any | None = None,
    dt_bias: Any | None = None,
    dt_softplus: bool = False,
    state_batch_indices: Any | None = None,
    **kwargs: Any,
) -> Any:
    """Zero-compile, 100% CUDA-Graph-capturable pure-Triton Mamba2/Mamba1 `selective_state_update`.

    Supports both Mamba2 4D state `[B, H, D_head, D_state]` (Granite-4.0-h, Mamba2, Bamba) and
    Mamba1 3D state `[B, D_inner, D_state]` (Jamba), plus optional `state_batch_indices`.
    """
    global _MAMBA2_KERNEL_SINGLETON
    import torch

    if x is None and "hidden_states" in kwargs:
        x = kwargs["hidden_states"]

    is_mamba1 = state.ndim == 3
    if is_mamba1:
        s4 = state.unsqueeze(1)
        x3 = x.unsqueeze(1)
        dt3 = dt.unsqueeze(1)
        a3 = A.unsqueeze(0)
        b3 = B.unsqueeze(1)
        c3 = C.unsqueeze(1)
        d2 = D.unsqueeze(0) if D is not None else None
        dtb2 = dt_bias.unsqueeze(0) if dt_bias is not None else None
        z3 = z.unsqueeze(1) if z is not None else None
    elif state.ndim == 4:
        s4, x3, dt3, a3, b3, c3, d2, dtb2, z3 = state, x, dt, A, B, C, D, dt_bias, z
    else:
        return _ref_selective_state_update(
            state, x, dt, A, B, C, D=D, z=z, dt_bias=dt_bias, dt_softplus=dt_softplus, state_batch_indices=state_batch_indices
        )

    bsz, num_heads, head_dim = int(x3.shape[0]), int(x3.shape[1]), int(x3.shape[2])
    num_groups = int(b3.shape[1])
    state_size = int(b3.shape[-1])
    has_idx = state_batch_indices is not None
    idx_ok = (not has_idx) or (
        torch.is_tensor(state_batch_indices)
        and state_batch_indices.is_cuda
        and state_batch_indices.ndim == 1
        and int(state_batch_indices.shape[0]) == bsz
    )

    can_triton = (
        not needs_autograd(s4, x3, dt3, a3, b3, c3, d2, dtb2, z3)
        and s4.is_cuda
        and x3.is_cuda
        and dt3.is_cuda
        and a3.is_cuda
        and b3.is_cuda
        and c3.is_cuda
        and num_groups > 0
        and (num_heads % num_groups) == 0
        and 1 <= state_size <= 256
        and idx_ok
        and _has_triton()
    )
    if not can_triton:
        return _ref_selective_state_update(
            state, x, dt, A, B, C, D=D, z=z, dt_bias=dt_bias, dt_softplus=dt_softplus, state_batch_indices=state_batch_indices
        )

    import triton  # type: ignore[import-not-found]

    if _MAMBA2_KERNEL_SINGLETON is None:
        _MAMBA2_KERNEL_SINGLETON = _get_triton_mamba2_ssm_kernel()

    n_pad = 1
    while n_pad < state_size:
        n_pad <<= 1
    block_p = 32 if n_pad >= 128 else 64
    out3 = torch.empty((bsz, num_heads, head_dim), dtype=x3.dtype, device=x3.device)

    has_d = d2 is not None
    has_z = z3 is not None
    has_dtb = dtb2 is not None
    d_ptr = d2 if has_d else x3
    z_ptr = z3 if has_z else x3
    dtb_ptr = dtb2 if has_dtb else x3
    idx_ptr = state_batch_indices.contiguous() if has_idx else x3

    grid = (bsz, num_heads, triton.cdiv(head_dim, block_p))
    _MAMBA2_KERNEL_SINGLETON[grid](
        s4,
        x3,
        dt3,
        a3,
        b3,
        c3,
        d_ptr,
        z_ptr,
        dtb_ptr,
        out3,
        idx_ptr,
        int(s4.stride(0)),
        int(s4.stride(1)),
        int(s4.stride(2)),
        int(s4.stride(3)),
        int(x3.stride(0)),
        int(x3.stride(1)),
        int(x3.stride(2)),
        int(dt3.stride(0)),
        int(dt3.stride(1)),
        int(dt3.stride(2)),
        int(a3.stride(0)),
        int(a3.stride(1)),
        int(a3.stride(2)),
        int(b3.stride(0)),
        int(b3.stride(1)),
        int(b3.stride(2)),
        int(c3.stride(0)),
        int(c3.stride(1)),
        int(c3.stride(2)),
        int(d2.stride(0)) if has_d else 0,
        int(d2.stride(1)) if has_d else 0,
        int(z3.stride(0)) if has_z else 0,
        int(z3.stride(1)) if has_z else 0,
        int(z3.stride(2)) if has_z else 0,
        int(dtb2.stride(0)) if has_dtb else 0,
        int(dtb2.stride(1)) if has_dtb else 0,
        int(out3.stride(0)),
        int(out3.stride(1)),
        int(out3.stride(2)),
        head_dim,
        state_size,
        HEADS_PER_GROUP=num_heads // num_groups,
        BLOCK_P=block_p,
        N_PAD=n_pad,
        HAS_D=has_d,
        HAS_Z=has_z,
        HAS_DT_BIAS=has_dtb,
        DT_SOFTPLUS=bool(dt_softplus),
        HAS_STATE_IDX=has_idx,
        num_warps=4,
    )
    return out3.squeeze(1) if is_mamba1 else out3


def verify_triton_mamba2_ssm(device: Any | None = None) -> bool:
    """Run a fast (<5ms) live BF16 & FP32 numerical parity probe on CUDA before enabling Mamba2 Triton."""
    global _TRITON_MAMBA2_VERIFIED
    if _TRITON_MAMBA2_VERIFIED is not None:
        return _TRITON_MAMBA2_VERIFIED
    try:
        import torch

        if not (torch.cuda.is_available() and _has_triton()):
            _TRITON_MAMBA2_VERIFIED = False
            return False
        dev = device if (device is not None and getattr(device, "type", str(device)).startswith("cuda")) else torch.device("cuda")
        gen = torch.Generator(device="cpu").manual_seed(7)
        with torch.no_grad():
            for dt_t, abs_tol, rel_tol in (
                (torch.float32, 1e-4, 1e-4),
                (torch.bfloat16, 0.08, 1e-2),
            ):
                bsz, h, p, g, n = 2, 4, 32, 2, 64
                s_ref = torch.randn((bsz, h, p, n), generator=gen, dtype=torch.float32).to(device=dev, dtype=torch.float32)
                s_tri = s_ref.clone()
                x = torch.randn((bsz, h, p), generator=gen, dtype=torch.float32).to(device=dev, dtype=dt_t)
                dt = torch.randn((bsz, h, 1), generator=gen, dtype=torch.float32).to(device=dev, dtype=dt_t).expand(-1, -1, p)
                A = (-torch.rand((h, 1, 1), generator=gen, dtype=torch.float32) - 0.1).to(device=dev).expand(-1, p, n)
                B = torch.randn((bsz, g, n), generator=gen, dtype=torch.float32).to(device=dev, dtype=dt_t)
                C = torch.randn((bsz, g, n), generator=gen, dtype=torch.float32).to(device=dev, dtype=dt_t)
                D = torch.randn((h, 1), generator=gen, dtype=torch.float32).to(device=dev, dtype=dt_t).expand(-1, p)
                dtb = torch.randn((h, 1), generator=gen, dtype=torch.float32).to(device=dev, dtype=dt_t).expand(-1, p)
                z = torch.randn((bsz, h, p), generator=gen, dtype=torch.float32).to(device=dev, dtype=dt_t)

                y_ref = _ref_selective_state_update(s_ref, x, dt, A, B, C, D=D, z=z, dt_bias=dtb, dt_softplus=True)
                y_tri = triton_selective_state_update(s_tri, x, dt, A, B, C, D=D, z=z, dt_bias=dtb, dt_softplus=True)
                if not (torch.isfinite(y_tri).all().item() and torch.isfinite(s_tri).all().item()):
                    _TRITON_MAMBA2_VERIFIED = False
                    return False
                y_rf, y_tf = y_ref.float(), y_tri.float()
                y_err = float((y_rf - y_tf).abs().max().item())
                y_rel = float((y_rf - y_tf).norm().item()) / float(y_rf.norm().clamp_min(1e-6).item())
                s_err = float((s_ref.float() - s_tri.float()).abs().max().item())
                eff_abs = max(abs_tol, rel_tol * float(y_rf.abs().max().item()))
                if y_err > eff_abs or y_rel > rel_tol or s_err > 1e-3:
                    _TRITON_MAMBA2_VERIFIED = False
                    return False
        _TRITON_MAMBA2_VERIFIED = True
        return True
    except Exception:
        _TRITON_MAMBA2_VERIFIED = False
        return False


def triton_mamba2_ssm_available(device: Any | None = None) -> bool:
    """Return True if either native `mamba_ssm` OR verified pure-Triton `selective_state_update` is ready."""
    if has_native_mamba_ssm():
        return True
    return verify_triton_mamba2_ssm(device=device)


def _patch_fla_mamba2_chunked_continuation(m: Any) -> bool:
    """Enable exact multi-token cached chunk continuation on `fla.layers.mamba2.Mamba2`.

    Upstream `fla.layers.mamba2.Mamba2.{cuda_kernels_forward,torch_forward}` raises
    `ValueError("Mamba2 cached decoding only supports a single new token per step.")` whenever
    `last_state is not None` and `seq_len > 1`, breaking chunked prefill and multi-turn continuation
    on `Mamba-Codestral-7B` and other FLA Mamba2 models. This wrapper intercepts only that
    otherwise-crashing branch (`last_state is not None and seq_len > 1`) and computes the exact
    causal `conv1d` continuation from `conv_state` followed by `mamba_chunk_scan_combined(...,
    initial_states=ssm_state, return_final_states=True)`.
    """
    m2_cls = getattr(m, "Mamba2", None)
    if m2_cls is None or getattr(m2_cls, "_celeris_chunk_cont_patched", False):
        return False
    orig_fwd = getattr(m2_cls, "forward", None)
    get_cache_fn = getattr(m, "get_layer_cache", None)
    upd_cache_fn = getattr(m, "update_layer_cache", None)
    if not (callable(orig_fwd) and callable(get_cache_fn) and callable(upd_cache_fn)):
        return False

    def _mamba2_forward_with_chunk_cont(
        self: Any,
        hidden_states: Any,
        attention_mask: Any = None,
        past_key_values: Any = None,
        use_cache: bool | None = False,
        output_attentions: bool | None = False,
        **kwargs: Any,
    ) -> Any:
        if (
            past_key_values is not None
            and hasattr(hidden_states, "shape")
            and len(hidden_states.shape) >= 2
            and int(hidden_states.shape[1]) > 1
        ):
            last_state = get_cache_fn(self, past_key_values)
            if (
                isinstance(last_state, dict)
                and last_state.get("conv_state") is not None
                and last_state.get("recurrent_state") is not None
            ):
                import torch as _t
                import torch.nn.functional as _F

                batch_size, seq_len, _ = hidden_states.shape
                projected_states = self.in_proj(hidden_states)
                groups_time_state_size = int(self.n_groups) * int(self.ssm_state_size)
                d_mlp = (
                    int(projected_states.shape[-1])
                    - 2 * int(self.intermediate_size)
                    - 2 * groups_time_state_size
                    - int(self.num_heads)
                ) // 2
                if d_mlp == 0:
                    _, _, gate, hidden_states_B_C, dt = projected_states.split(
                        [d_mlp, d_mlp, int(self.intermediate_size), int(self.conv_dim), int(self.num_heads)],
                        dim=-1,
                    )
                    if attention_mask is not None and attention_mask.shape == hidden_states_B_C.shape[:2]:
                        hidden_states_B_C = (hidden_states_B_C * attention_mask[:, :, None]).to(hidden_states_B_C.dtype)

                    conv_state = last_state["conv_state"]
                    ssm_state = last_state["recurrent_state"]
                    k_conv = int(self.conv_kernel_size)
                    x_t = hidden_states_B_C.transpose(1, 2)  # [B, conv_dim, T]
                    prev_conv = conv_state.to(device=x_t.device, dtype=x_t.dtype)
                    if k_conv > 1:
                        x_ext = _t.cat([prev_conv[:, :, -(k_conv - 1) :], x_t], dim=-1)
                    else:
                        x_ext = x_t
                    new_conv_state = x_ext[:, :, -k_conv:].contiguous()

                    w_conv = self.conv1d.weight.to(device=x_ext.device, dtype=x_ext.dtype)
                    b_conv = (
                        self.conv1d.bias.to(device=x_ext.device, dtype=x_ext.dtype)
                        if self.conv1d.bias is not None
                        else None
                    )
                    y_conv = _F.conv1d(x_ext, w_conv, bias=b_conv, padding=0, groups=int(self.conv_dim))
                    if getattr(self, "activation", "silu") in ("silu", "swish"):
                        y_conv = _F.silu(y_conv)
                    else:
                        y_conv = self.act(y_conv)
                    hidden_states_B_C = y_conv.transpose(1, 2).contiguous()
                    if attention_mask is not None and attention_mask.shape == hidden_states_B_C.shape[:2]:
                        hidden_states_B_C = (hidden_states_B_C * attention_mask[:, :, None]).to(hidden_states_B_C.dtype)

                    x_ssm, B_t, C_t = _t.split(
                        hidden_states_B_C,
                        [int(self.intermediate_size), groups_time_state_size, groups_time_state_size],
                        dim=-1,
                    )
                    A = -_t.exp(self.A_log.float())
                    dt_limit_kwargs = {} if self.dt_limit == (0.0, float("inf")) else {"dt_limit": self.dt_limit}
                    scan_fn = getattr(m, "mamba_chunk_scan_combined", None)
                    if not callable(scan_fn):
                        from celeris.triton_mamba2_chunk import triton_mamba2_chunk_scan

                        scan_fn = triton_mamba2_chunk_scan
                    scan_out, new_ssm_state = scan_fn(
                        x_ssm.view(batch_size, seq_len, -1, int(self.head_dim)),
                        dt,
                        A,
                        B_t.view(batch_size, seq_len, int(self.n_groups), -1),
                        C_t.view(batch_size, seq_len, int(self.n_groups), -1),
                        chunk_size=int(self.chunk_size),
                        D=self._get_D(),
                        z=None if self.rmsnorm else gate.view(batch_size, seq_len, int(self.num_heads), int(self.head_dim)),
                        initial_states=ssm_state,
                        return_final_states=True,
                        dt_bias=self.dt_bias,
                        dt_softplus=True,
                        **dt_limit_kwargs,
                    )
                    scan_out = scan_out.view(batch_size, seq_len, -1).to(hidden_states.dtype)
                    if self.rmsnorm:
                        scan_out = self.norm(scan_out, gate)
                    out = self.out_proj(scan_out)
                    upd_cache_fn(
                        self,
                        past_key_values,
                        recurrent_state=new_ssm_state,
                        conv_state=new_conv_state,
                        offset=seq_len,
                    )
                    return out, None, past_key_values
        return orig_fwd(
            self,
            hidden_states,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_attentions=output_attentions,
            **kwargs,
        )

    setattr(m2_cls, "_celeris_orig_forward", orig_fwd)
    setattr(m2_cls, "forward", _mamba2_forward_with_chunk_cont)
    setattr(m2_cls, "_celeris_chunk_cont_patched", True)
    return True


def install_triton_mamba2_ssm(
    model_or_modules: Any | None = None,
    *,
    device: Any | None = None,
) -> bool:
    """Hot-patch HF Mamba2/Granite/Bamba/Jamba `selective_state_update` with verified pure-Triton kernel.

    Leaves native compiled `mamba_ssm` completely untouched when installed.
    """
    _fla_m2 = sys.modules.get("fla.layers.mamba2")
    if _fla_m2 is not None:
        _patch_fla_mamba2_chunked_continuation(_fla_m2)
    if has_native_mamba_ssm():
        return True
    if not verify_triton_mamba2_ssm(device=device):
        return False

    target_mod_names: set[str] = {
        name
        for name in list(sys.modules.keys())
        if (
            name.startswith("transformers.models.")
            and any(tok in name for tok in ("mamba2", "granitemoehybrid", "bamba", "jamba", "mamba", "falcon_h1", "nemotron_h"))
        )
        or name in ("fla.layers.mamba2", "fla.layers.mamba")
    }
    if model_or_modules is not None:
        inner = getattr(model_or_modules, "inner", model_or_modules)
        for obj in (model_or_modules, inner):
            mn = getattr(type(obj), "__module__", None)
            if mn:
                target_mod_names.add(mn)
        layers = getattr(model_or_modules, "layers", None) or getattr(inner, "layers", None) or ()
        for lyr in layers:
            mn = getattr(type(lyr), "__module__", None)
            if mn:
                target_mod_names.add(mn)
            for sub_attr in ("mamba", "mixer", "ssm", "linear_attn", "attn"):
                sub = getattr(lyr, sub_attr, None)
                if sub is not None:
                    smn = getattr(type(sub), "__module__", None)
                    if smn:
                        target_mod_names.add(smn)

    _ATTR_NAMES = ("mamba2_selective_state_update", "mamba_selective_state_update", "selective_state_update")
    chunk_fn: Any | None = None
    chunk_combined_fn: Any | None = None
    try:
        from celeris.triton_mamba2_chunk import triton_mamba2_chunk_scan, verify_triton_mamba2_chunk_scan

        if verify_triton_mamba2_chunk_scan(device=device):
            chunk_fn = triton_mamba2_chunk_scan

            def _chunk_scan_combined(hidden_states: Any, *args: Any, **kwargs: Any) -> Any:
                res = triton_mamba2_chunk_scan(hidden_states, *args, **kwargs)
                if isinstance(res, tuple):
                    out_t = res[0]
                    if hasattr(out_t, "to") and out_t.dtype != hidden_states.dtype:
                        out_t = out_t.to(hidden_states.dtype)
                    return (out_t, *res[1:])
                if hasattr(res, "to") and res.dtype != hidden_states.dtype:
                    return res.to(hidden_states.dtype)
                return res

            chunk_combined_fn = _chunk_scan_combined
    except Exception:
        chunk_fn = None
        chunk_combined_fn = None

    for mn in target_mod_names:
        m = sys.modules.get(mn)
        if m is None or getattr(m, "_celeris_triton_mamba2_patched", False):
            continue
        patched_attrs: list[str] = []
        for attr in _ATTR_NAMES:
            if hasattr(m, attr):
                cur_val = getattr(m, attr)
                if callable(cur_val) or cur_val is None:
                    setattr(m, f"_celeris_orig_{attr}", cur_val)
                    setattr(m, attr, triton_selective_state_update)
                    patched_attrs.append(attr)
        if chunk_fn is not None:
            for c_attr, repl_fn in (
                ("mamba2_chunk_scan", chunk_fn),
                ("mamba_chunk_scan_combined", chunk_combined_fn or chunk_fn),
            ):
                if hasattr(m, c_attr):
                    cur_val = getattr(m, c_attr)
                    if callable(cur_val) or cur_val is None:
                        setattr(m, f"_celeris_orig_{c_attr}", cur_val)
                        setattr(m, c_attr, repl_fn)
                        patched_attrs.append(c_attr)
        # Zero-clone in-place 1-token decode fast path for transformers v5 `mamba2_scan_forward`
        # (e.g. `modeling_falcon_h1`): avoids `next_state = recurrent_state.clone()` + `.copy_()`
        # on every layer of every decode step when running on a Celeris static graph cache!
        if (
            hasattr(m, "mamba2_scan_forward")
            and hasattr(m, "mamba2_selective_state_update")
            and callable(getattr(m, "mamba2_scan_forward"))
        ):
            orig_scan = getattr(m, "mamba2_scan_forward")

            def _make_inplace_mamba2_scan(_mod: Any, _orig: Any) -> Any:
                def _inplace_mamba2_scan_forward(
                    module: Any,
                    hidden_states: Any,
                    B: Any,
                    C: Any,
                    dt: Any,
                    cache: Any,
                    **kwargs: Any,
                ) -> Any:
                    if (
                        not needs_autograd()
                        and cache is not None
                        and getattr(cache, "_is_static_graph_cache", False)
                        and int(hidden_states.shape[1]) == 1
                        and not (hasattr(cache, "is_recording_past") and bool(cache.is_recording_past(module.layer_idx)))
                    ):
                        rec_st = cache.get_recurrent_state(module.layer_idx, state_idx=0)
                        if rec_st is not None:
                            import torch as _t

                            bsz = int(hidden_states.shape[0])
                            a_mat = -_t.exp(module.A_log.float())
                            h_v = hidden_states.view(bsz, module.num_heads, module.head_dim)
                            dt_v = dt.transpose(1, 2).expand(-1, -1, module.head_dim)
                            a_v = a_mat[:, None, None].expand(-1, module.head_dim, module.ssm_state_size)
                            b_v = B.view(bsz, module.n_groups, module.ssm_state_size)
                            c_v = C.view(bsz, module.n_groups, module.ssm_state_size)
                            d_v = module.D[:, None].expand(-1, module.head_dim)
                            dtb_v = module.dt_bias[:, None].expand(-1, module.head_dim)
                            upd_fn = getattr(_mod, "mamba2_selective_state_update")
                            scan_out = upd_fn(
                                rec_st,
                                h_v,
                                dt_v,
                                a_v,
                                b_v,
                                c_v,
                                d_v,
                                z=None,
                                dt_bias=dtb_v,
                                dt_softplus=True,
                                **kwargs,
                            )
                            cache.update_recurrent_state(rec_st, module.layer_idx)
                            return scan_out.view(bsz, 1, -1)
                    return _orig(module, hidden_states, B, C, dt, cache, **kwargs)

                return _inplace_mamba2_scan_forward

            setattr(m, "_celeris_orig_mamba2_scan_forward", orig_scan)
            setattr(m, "mamba2_scan_forward", _make_inplace_mamba2_scan(m, orig_scan))
            patched_attrs.append("mamba2_scan_forward")
        if (
            patched_attrs
            and hasattr(m, "is_fast_path_available")
            and not bool(getattr(m, "is_fast_path_available", False))
            and getattr(m, "selective_state_update", None) is not None
            and (
                (hasattr(m, "mamba_chunk_scan_combined") and getattr(m, "mamba_chunk_scan_combined", None) is not None)
                or (hasattr(m, "selective_scan_fn") and getattr(m, "selective_scan_fn", None) is not None)
            )
        ):
            setattr(m, "_celeris_orig_is_fast_path_available", getattr(m, "is_fast_path_available"))
            setattr(m, "is_fast_path_available", True)
            patched_attrs.append("is_fast_path_available")
        if patched_attrs:
            setattr(m, "_celeris_triton_mamba2_patched", True)
            _PATCHED_MAMBA2_MODULES[mn] = patched_attrs
        if mn == "fla.layers.mamba2":
            _patch_fla_mamba2_chunked_continuation(m)
    return True


def uninstall_triton_mamba2_ssm() -> int:
    """Restore all HF modules patched by `install_triton_mamba2_ssm()`."""
    restored = 0
    for mn, attrs in list(_PATCHED_MAMBA2_MODULES.items()):
        m = sys.modules.get(mn)
        if m is not None and getattr(m, "_celeris_triton_mamba2_patched", False):
            for attr in attrs:
                orig_key = f"_celeris_orig_{attr}"
                if hasattr(m, orig_key):
                    setattr(m, attr, getattr(m, orig_key))
                    delattr(m, orig_key)
            setattr(m, "_celeris_triton_mamba2_patched", False)
            restored += 1
        _PATCHED_MAMBA2_MODULES.pop(mn, None)
    return restored


# =============================================================================
# Pure-Triton Single-Pass Gated RMSNorm (`triton_rms_norm_gated`)
#   Matches `Qwen3_5RMSNormGated`, `OlmoHybridRMSNormGated`, and `MambaRMSNormGated`
#   in ONE kernel launch (eliminating ~7 PyTorch ops/layer = ~2.3ms/step on 18L Qwen3.5).
# =============================================================================

_RMS_NORM_GATED_KERNEL_SINGLETON: Any | None = None
_TRITON_RMS_NORM_GATED_VERIFIED: bool | None = None


def _get_triton_rms_norm_gated_kernel() -> Any:
    import triton  # type: ignore[import-not-found]
    import triton.language as tl  # type: ignore[import-not-found]

    @triton.jit
    def _rms_norm_gated_kernel(
        X_ptr,
        G_ptr,
        W_ptr,
        OUT_ptr,
        stride_xm,
        stride_gm,
        stride_om,
        D,
        eps,
        BLOCK_D: tl.constexpr,
        N_GROUPS: tl.constexpr,
        NORM_BEFORE_GATE: tl.constexpr,
        ACT_KIND: tl.constexpr,  # 0 = silu/swish, 1 = gelu
    ):
        pid_m = tl.program_id(0)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        w_base = (pid_m % N_GROUPS) * D if N_GROUPS > 1 else 0

        x_raw = tl.load(X_ptr + pid_m * stride_xm + offs, mask=mask, other=0.0)
        g_raw = tl.load(G_ptr + pid_m * stride_gm + offs, mask=mask, other=0.0)
        w_raw = tl.load(W_ptr + w_base + offs, mask=mask, other=0.0)

        x_f32 = x_raw.to(tl.float32)
        g_f32 = g_raw.to(tl.float32)
        w_f32 = w_raw.to(tl.float32)

        if ACT_KIND == 0:
            g_act = g_f32 * tl.sigmoid(g_f32)
        else:
            # Exact erf GELU
            g_act = 0.5 * g_f32 * (1.0 + tl.erf(g_f32 * 0.7071067811865476))

        if NORM_BEFORE_GATE:
            var = tl.sum(x_f32 * x_f32, axis=0) / D
            rstd = tl.rsqrt(var + eps)
            # Match HF cast order: (x * rstd).to(input_dtype) * weight * act(gate_f32)
            x_norm = (x_f32 * rstd).to(X_ptr.dtype.element_ty).to(tl.float32)
            out = x_norm * w_f32 * g_act
        else:
            xg = x_f32 * g_act
            var = tl.sum(xg * xg, axis=0) / D
            rstd = tl.rsqrt(var + eps)
            x_norm = (xg * rstd).to(X_ptr.dtype.element_ty).to(tl.float32)
            out = x_norm * w_f32

        tl.store(OUT_ptr + pid_m * stride_om + offs, out.to(OUT_ptr.dtype.element_ty), mask=mask)

    return _rms_norm_gated_kernel


def triton_rms_norm_gated(
    hidden_states: Any,
    gate: Any,
    weight: Any,
    *,
    eps: float = 1e-6,
    activation: str = "silu",
    norm_before_gate: bool = True,
    group_size: int | None = None,
) -> Any:
    """Zero-dependency, 100% CUDA-Graph-safe pure-Triton fused (Grouped) Gated RMSNorm."""
    global _RMS_NORM_GATED_KERNEL_SINGLETON
    import torch

    act_low = str(activation or "silu").lower()
    act_kind = 0 if act_low in ("silu", "swish") else (1 if act_low == "gelu" else -1)
    dim = int(hidden_states.shape[-1])
    eff_gs = int(group_size) if (group_size is not None and int(group_size) > 0 and (dim % int(group_size)) == 0) else dim
    n_groups = dim // max(1, eff_gs)
    if (
        needs_autograd(hidden_states, gate, weight)
        or act_kind < 0
        or (not hidden_states.is_cuda)
        or (not gate.is_cuda)
        or (not weight.is_cuda)
        or eff_gs <= 0
        or eff_gs > 8192
        or (not _has_triton())
    ):
        import torch.nn.functional as F

        inp_dt = hidden_states.dtype
        g_f = gate.to(torch.float32)
        g_act = F.silu(g_f) if act_low in ("silu", "swish") else F.gelu(g_f)
        if norm_before_gate:
            xf = hidden_states.to(torch.float32).reshape(*hidden_states.shape[:-1], n_groups, eff_gs)
            x_norm = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + float(eps))).reshape_as(hidden_states)
            return (weight * x_norm.to(inp_dt) * g_act).to(inp_dt)
        xg = (hidden_states.to(torch.float32) * g_act).reshape(*hidden_states.shape[:-1], n_groups, eff_gs)
        x_norm = (xg * torch.rsqrt(xg.pow(2).mean(-1, keepdim=True) + float(eps))).reshape_as(hidden_states)
        return (weight * x_norm.to(inp_dt)).to(inp_dt)

    # Reshape to [-1, eff_gs] (for grouped Mamba-2/Granite/Nemotron-H norms, rows cycle modulo n_groups)
    x_2d = hidden_states.contiguous().view(-1, eff_gs) if (n_groups > 1 and not hidden_states.is_contiguous()) else hidden_states.reshape(-1, eff_gs)
    if x_2d.stride(-1) != 1:
        x_2d = x_2d.contiguous()
    g_2d = gate.contiguous().view(-1, eff_gs) if (n_groups > 1 and not gate.is_contiguous()) else gate.reshape(-1, eff_gs)
    if g_2d.stride(-1) != 1:
        g_2d = g_2d.contiguous()
    w_1d = weight if (weight.ndim == 1 and weight.stride(0) == 1) else weight.contiguous().view(-1)

    m_rows = int(x_2d.shape[0])
    out_2d = torch.empty_like(x_2d)
    if m_rows == 0:
        return out_2d.view_as(hidden_states)

    if _RMS_NORM_GATED_KERNEL_SINGLETON is None:
        _RMS_NORM_GATED_KERNEL_SINGLETON = _get_triton_rms_norm_gated_kernel()

    block_d = 1
    while block_d < eff_gs:
        block_d <<= 1
    num_warps = 2 if block_d <= 128 else (4 if block_d <= 1024 else 8)
    _RMS_NORM_GATED_KERNEL_SINGLETON[(m_rows,)](
        x_2d,
        g_2d,
        w_1d,
        out_2d,
        int(x_2d.stride(0)),
        int(g_2d.stride(0)),
        int(out_2d.stride(0)),
        eff_gs,
        float(eps),
        BLOCK_D=block_d,
        N_GROUPS=n_groups,
        NORM_BEFORE_GATE=bool(norm_before_gate),
        ACT_KIND=act_kind,
        num_warps=num_warps,
    )
    return out_2d.view_as(hidden_states)


def verify_triton_rms_norm_gated(device: Any | None = None) -> bool:
    """Fast (<3ms) live FP32 & BF16 parity check for `triton_rms_norm_gated`."""
    global _TRITON_RMS_NORM_GATED_VERIFIED
    if _TRITON_RMS_NORM_GATED_VERIFIED is not None:
        return _TRITON_RMS_NORM_GATED_VERIFIED
    try:
        import torch
        import torch.nn.functional as F

        if not (torch.cuda.is_available() and _has_triton()):
            _TRITON_RMS_NORM_GATED_VERIFIED = False
            return False
        dev = device if (device is not None and getattr(device, "type", str(device)).startswith("cuda")) else torch.device("cuda")
        gen = torch.Generator(device="cpu").manual_seed(17)
        with torch.no_grad():
            for dt_t, tol in ((torch.float32, 1e-4), (torch.bfloat16, 4e-2)):
                x = torch.randn((16, 128), generator=gen, dtype=torch.float32).to(device=dev, dtype=dt_t)
                g = torch.randn((16, 128), generator=gen, dtype=torch.float32).to(device=dev, dtype=dt_t)
                w = torch.randn((128,), generator=gen, dtype=torch.float32).to(device=dev, dtype=dt_t)
                xf = x.to(torch.float32)
                ref = (w * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)).to(dt_t) * F.silu(g.to(torch.float32))).to(dt_t)
                got = triton_rms_norm_gated(x, g, w, eps=1e-6, activation="silu", norm_before_gate=True)
                if not bool(torch.isfinite(got).all().item()):
                    _TRITON_RMS_NORM_GATED_VERIFIED = False
                    return False
                if float((ref.float() - got.float()).abs().max().item()) > tol:
                    _TRITON_RMS_NORM_GATED_VERIFIED = False
                    return False
                # Grouped Mamba-2/Granite/Nemotron-H path: norm_before_gate=False, group_size=32
                xg = (xf * F.silu(g.to(torch.float32))).reshape(16, 4, 32)
                ref_g = (w * (xg * torch.rsqrt(xg.pow(2).mean(-1, keepdim=True) + 1e-6)).reshape(16, 128).to(dt_t)).to(dt_t)
                got_g = triton_rms_norm_gated(
                    x, g, w, eps=1e-6, activation="silu", norm_before_gate=False, group_size=32
                )
                if not bool(torch.isfinite(got_g).all().item()):
                    _TRITON_RMS_NORM_GATED_VERIFIED = False
                    return False
                if float((ref_g.float() - got_g.float()).abs().max().item()) > tol:
                    _TRITON_RMS_NORM_GATED_VERIFIED = False
                    return False
        _TRITON_RMS_NORM_GATED_VERIFIED = True
        return True
    except Exception:
        _TRITON_RMS_NORM_GATED_VERIFIED = False
        return False


# =============================================================================
# Pure-Triton Single-Pass In-Place Gated Delta Rule Decode Kernel
#   (`triton_recurrent_gated_delta_rule_step`):
#   Zero `tl.dot` (100% safe on Blackwell sm120 + Triton 3.6 AND Colab L4/A100/Pro6000!),
#   1.0x theoretical DRAM traffic (reads & writes FP32 state [B, HV, DK, DV] ONCE in-place!),
#   zero intermediate allocations, strided Q/K/V/g/beta loads, GVA (`HV >= HK`), CUDA Graph safe.
# =============================================================================

_RECURRENT_GDN_KERNEL_SINGLETON: Any | None = None
_TRITON_RECURRENT_GDN_VERIFIED: bool | None = None


def _get_triton_recurrent_gdn_kernel() -> Any:
    import triton  # type: ignore[import-not-found]
    import triton.language as tl  # type: ignore[import-not-found]

    @triton.jit
    def _recurrent_gdn_step_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        G_ptr,
        BETA_ptr,
        A_LOG_ptr,
        DT_BIAS_ptr,
        S_ptr,
        O_ptr,
        sqb,
        sqh,
        sqk,
        skb,
        skh,
        skk,
        svb,
        svh,
        svv,
        sgb,
        sgh,
        sbb,
        sbh,
        ssb,
        ssh,
        ssk,
        ssv,
        sob,
        soh,
        sov,
        HV,
        DK,
        DV,
        Q_SCALE,
        HEADS_PER_K: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_V: tl.constexpr,
        USE_QK_L2NORM: tl.constexpr,
        FUSED_AB: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_v = tl.program_id(1)
        pid_b = pid_bh // HV
        pid_hv = pid_bh - pid_b * HV
        pid_hk = pid_hv // HEADS_PER_K

        offs_k = tl.arange(0, BLOCK_K)
        mask_k = offs_k < DK
        offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        mask_v = offs_v < DV

        q = tl.load(Q_ptr + pid_b * sqb + pid_hk * sqh + offs_k * sqk, mask=mask_k, other=0.0).to(tl.float32)
        k = tl.load(K_ptr + pid_b * skb + pid_hk * skh + offs_k * skk, mask=mask_k, other=0.0).to(tl.float32)
        if USE_QK_L2NORM:
            q = q * tl.rsqrt(tl.sum(q * q, axis=0) + 1e-6)
            k = k * tl.rsqrt(tl.sum(k * k, axis=0) + 1e-6)
        q = q * Q_SCALE

        v = tl.load(V_ptr + pid_b * svb + pid_hv * svh + offs_v * svv, mask=mask_v, other=0.0).to(tl.float32)
        g_val = tl.load(G_ptr + pid_b * sgb + pid_hv * sgh).to(tl.float32)
        b_val = tl.load(BETA_ptr + pid_b * sbb + pid_hv * sbh).to(tl.float32)
        if FUSED_AB:
            b_val = tl.sigmoid(b_val)
            a_plus = g_val + tl.load(DT_BIAS_ptr + pid_hv).to(tl.float32)
            sp = tl.where(a_plus > 20.0, a_plus, tl.log(1.0 + tl.exp(tl.where(a_plus > 20.0, 0.0, a_plus))))
            a_log_v = tl.load(A_LOG_ptr + pid_hv).to(tl.float32)
            g_val = -tl.exp(a_log_v) * sp
        decay = tl.exp(g_val)

        s_ptrs = S_ptr + pid_b * ssb + pid_hv * ssh + offs_k[:, None] * ssk + offs_v[None, :] * ssv
        mask_kv = mask_k[:, None] & mask_v[None, :]
        s = tl.load(s_ptrs, mask=mask_kv, other=0.0).to(tl.float32)
        s = s * decay
        kv_mem = tl.sum(s * k[:, None], axis=0)
        delta = (v - kv_mem) * b_val
        s = s + k[:, None] * delta[None, :]
        tl.store(s_ptrs, s.to(S_ptr.dtype.element_ty), mask=mask_kv)

        out = tl.sum(s * q[:, None], axis=0)
        tl.store(
            O_ptr + pid_b * sob + pid_hv * soh + offs_v * sov,
            out.to(O_ptr.dtype.element_ty),
            mask=mask_v,
        )

    return _recurrent_gdn_step_kernel


def _ref_recurrent_gated_delta_rule_step(
    query: Any,
    key: Any,
    value: Any,
    g: Any,
    beta: Any,
    initial_state: Any,
    *,
    output_final_state: bool = True,
    use_qk_l2norm_in_kernel: bool = False,
    a_log: Any | None = None,
    dt_bias: Any | None = None,
) -> tuple[Any, Any | None]:
    """Exact differentiable PyTorch reference for 1-token GDN decode step (`seq_len == 1`)."""
    import torch
    import torch.nn.functional as F

    bsz, _seq_len, hk, dk = int(query.shape[0]), int(query.shape[1]), int(query.shape[2]), int(query.shape[3])
    hv, dv = int(value.shape[2]), int(value.shape[3])
    qf = query[:, 0].float()
    kf = key[:, 0].float()
    if hv != hk:
        rep = hv // hk
        qf = qf.repeat_interleave(rep, dim=1)
        kf = kf.repeat_interleave(rep, dim=1)
    if use_qk_l2norm_in_kernel:
        qf = qf * torch.rsqrt((qf * qf).sum(dim=-1, keepdim=True) + 1e-6)
        kf = kf * torch.rsqrt((kf * kf).sum(dim=-1, keepdim=True) + 1e-6)
    qf = qf * (float(dk) ** -0.5)
    vf = value[:, 0].float()

    g2 = (g[:, 0, :] if g.ndim == 3 else g[:, 0, :, 0]).float()
    b2 = (beta[:, 0, :] if beta.ndim == 3 else beta[:, 0, :, 0]).float()
    if a_log is not None and dt_bias is not None:
        b2 = torch.sigmoid(b2)
        g2 = -torch.exp(a_log.float()) * F.softplus(g2 + dt_bias.float())

    if initial_state is None:
        s_prev = torch.zeros((bsz, hv, dk, dv), dtype=torch.float32, device=query.device)
    else:
        s_prev = initial_state.float()
    s_new = s_prev * torch.exp(g2)[..., None, None]
    kv_mem = (s_new * kf.unsqueeze(-1)).sum(dim=-2)
    s_new = s_new + kf.unsqueeze(-1) * ((vf - kv_mem) * b2.unsqueeze(-1)).unsqueeze(-2)
    out = (s_new * qf.unsqueeze(-1)).sum(dim=-2).unsqueeze(1).to(query.dtype)
    return out, (s_new if output_final_state else None)


def triton_recurrent_gated_delta_rule_step(
    query: Any,
    key: Any,
    value: Any,
    g: Any,
    beta: Any,
    initial_state: Any,
    *,
    output_final_state: bool = True,
    use_qk_l2norm_in_kernel: bool = False,
    a_log: Any | None = None,
    dt_bias: Any | None = None,
) -> tuple[Any, Any | None]:
    """Single-pass, in-place, zero-`tl.dot` pure-Triton GDN 1-token decode step (`seq_len == 1`).

    When `a_log` and `dt_bias` are supplied, `g` and `beta` are treated as raw linear outputs `a`
    and `b` and fused inside the kernel (`beta = sigmoid(b)`, `g = -exp(a_log) * softplus(a + dt_bias)`),
    eliminating 6 PyTorch elementwise launches per GDN layer!
    """
    global _RECURRENT_GDN_KERNEL_SINGLETON
    import torch

    bsz, seq_len, hk, dk = int(query.shape[0]), int(query.shape[1]), int(query.shape[2]), int(query.shape[3])
    hv, dv = int(value.shape[2]), int(value.shape[3])
    if seq_len != 1 or hk <= 0 or (hv % hk) != 0 or dk <= 0 or dk > 256 or dv <= 0:
        raise ValueError(f"Unsupported GDN step shape: q={tuple(query.shape)}, v={tuple(value.shape)}")

    if (
        needs_autograd(query, key, value, g, beta, initial_state, a_log, dt_bias)
        or (not getattr(query, "is_cuda", False))
        or (not _has_triton())
    ):
        return _ref_recurrent_gated_delta_rule_step(
            query,
            key,
            value,
            g,
            beta,
            initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            a_log=a_log,
            dt_bias=dt_bias,
        )

    import triton  # type: ignore[import-not-found]

    if initial_state is None:
        state = torch.zeros((bsz, hv, dk, dv), dtype=torch.float32, device=query.device)
    elif output_final_state:
        state = initial_state
    else:
        state = initial_state.clone()

    q3 = query[:, 0, :, :]
    k3 = key[:, 0, :, :]
    v3 = value[:, 0, :, :]
    g2 = g[:, 0, :] if g.ndim == 3 else g[:, 0, :, 0]
    b2 = beta[:, 0, :] if beta.ndim == 3 else beta[:, 0, :, 0]
    fused_ab = (a_log is not None) and (dt_bias is not None)
    a_log_ptr = a_log if fused_ab else g2
    dt_bias_ptr = dt_bias if fused_ab else b2

    out4 = torch.empty((bsz, 1, hv, dv), dtype=query.dtype, device=query.device)
    o3 = out4[:, 0, :, :]

    if _RECURRENT_GDN_KERNEL_SINGLETON is None:
        _RECURRENT_GDN_KERNEL_SINGLETON = _get_triton_recurrent_gdn_kernel()

    block_k = 1
    while block_k < dk:
        block_k <<= 1
    block_v = 16 if block_k >= 128 else 32
    grid = (bsz * hv, triton.cdiv(dv, block_v))
    _RECURRENT_GDN_KERNEL_SINGLETON[grid](
        q3,
        k3,
        v3,
        g2,
        b2,
        a_log_ptr,
        dt_bias_ptr,
        state,
        o3,
        int(q3.stride(0)),
        int(q3.stride(1)),
        int(q3.stride(2)),
        int(k3.stride(0)),
        int(k3.stride(1)),
        int(k3.stride(2)),
        int(v3.stride(0)),
        int(v3.stride(1)),
        int(v3.stride(2)),
        int(g2.stride(0)),
        int(g2.stride(1)),
        int(b2.stride(0)),
        int(b2.stride(1)),
        int(state.stride(0)),
        int(state.stride(1)),
        int(state.stride(2)),
        int(state.stride(3)),
        int(o3.stride(0)),
        int(o3.stride(1)),
        int(o3.stride(2)),
        hv,
        dk,
        dv,
        float(dk) ** -0.5,
        HEADS_PER_K=hv // hk,
        BLOCK_K=block_k,
        BLOCK_V=block_v,
        USE_QK_L2NORM=bool(use_qk_l2norm_in_kernel),
        FUSED_AB=fused_ab,
        num_warps=4,
    )
    return out4, (state if output_final_state else None)


def verify_triton_recurrent_gdn(device: Any | None = None) -> bool:
    """Fast (<5ms) live FP32 & BF16 numerical parity probe for `triton_recurrent_gated_delta_rule_step`."""
    global _TRITON_RECURRENT_GDN_VERIFIED
    if _TRITON_RECURRENT_GDN_VERIFIED is not None:
        return _TRITON_RECURRENT_GDN_VERIFIED
    try:
        import torch

        if not (torch.cuda.is_available() and _has_triton()):
            _TRITON_RECURRENT_GDN_VERIFIED = False
            return False
        dev = device if (device is not None and getattr(device, "type", str(device)).startswith("cuda")) else torch.device("cuda")
        gen = torch.Generator(device="cpu").manual_seed(29)
        with torch.no_grad():
            for dt_t, o_tol, s_tol in ((torch.float32, 1e-4, 1e-4), (torch.bfloat16, 4e-2, 5e-3)):
                bsz, hk, hv, dk, dv = 2, 4, 8, 128, 128
                q = torch.randn((bsz, 1, hk, dk), generator=gen, dtype=torch.float32).to(device=dev, dtype=dt_t)
                k = torch.randn((bsz, 1, hk, dk), generator=gen, dtype=torch.float32).to(device=dev, dtype=dt_t)
                v = torch.randn((bsz, 1, hv, dv), generator=gen, dtype=torch.float32).to(device=dev, dtype=dt_t)
                g = (-torch.rand((bsz, 1, hv), generator=gen, dtype=torch.float32) - 0.05).to(device=dev)
                beta = torch.rand((bsz, 1, hv), generator=gen, dtype=torch.float32).to(device=dev, dtype=dt_t)
                s_ref = torch.randn((bsz, hv, dk, dv), generator=gen, dtype=torch.float32).to(device=dev)
                s_tri = s_ref.clone()

                # Reference FP32 math matching HF `torch_recurrent_gated_delta_rule`
                qf = q.repeat_interleave(hv // hk, dim=2)[:, 0].float()
                kf = k.repeat_interleave(hv // hk, dim=2)[:, 0].float()
                vf = v[:, 0].float()
                qf = qf * torch.rsqrt((qf * qf).sum(dim=-1, keepdim=True) + 1e-6) * (dk ** -0.5)
                kf = kf * torch.rsqrt((kf * kf).sum(dim=-1, keepdim=True) + 1e-6)
                s_r = s_ref * g[:, 0].float().exp()[..., None, None]
                kv_m = (s_r * kf.unsqueeze(-1)).sum(dim=-2)
                s_r = s_r + kf.unsqueeze(-1) * ((vf - kv_m) * beta[:, 0].float().unsqueeze(-1)).unsqueeze(-2)
                o_r = (s_r * qf.unsqueeze(-1)).sum(dim=-2).unsqueeze(1).to(dt_t)

                o_t, s_t = triton_recurrent_gated_delta_rule_step(
                    q, k, v, g, beta, s_tri, output_final_state=True, use_qk_l2norm_in_kernel=True
                )
                if (
                    s_t is None
                    or s_t.data_ptr() != s_tri.data_ptr()
                    or not bool(torch.isfinite(o_t).all().item())
                    or not bool(torch.isfinite(s_t).all().item())
                ):
                    _TRITON_RECURRENT_GDN_VERIFIED = False
                    return False
                if (
                    float((o_r.float() - o_t.float()).abs().max().item()) > o_tol
                    or float((s_r.float() - s_t.float()).abs().max().item()) > s_tol
                ):
                    _TRITON_RECURRENT_GDN_VERIFIED = False
                    return False
        _TRITON_RECURRENT_GDN_VERIFIED = True
        return True
    except Exception:
        _TRITON_RECURRENT_GDN_VERIFIED = False
        return False


# =============================================================================
# Pure-Triton Single-Pass `triton_silu_and_mul` (vLLM-style Fused SwiGLU)
#   Takes fused `[..., 2 * I]` output of `F.linear(x, W_gate_up)` and computes
#   `(silu(gate) * up).to(dtype)` in ONE pass (eliminating silu + mul + intermediate buffers).
# =============================================================================

_SILU_AND_MUL_KERNEL_SINGLETON: Any | None = None
_TRITON_SILU_AND_MUL_VERIFIED: bool | None = None


def _get_triton_silu_and_mul_kernel() -> Any:
    import triton  # type: ignore[import-not-found]
    import triton.language as tl  # type: ignore[import-not-found]

    @triton.jit
    def _silu_and_mul_kernel(
        GU_ptr,
        OUT_ptr,
        stride_gum,
        stride_om,
        I,
        BLOCK_I: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_i = tl.program_id(1)
        offs = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
        mask = offs < I

        row_base = GU_ptr + pid_m * stride_gum
        g = tl.load(row_base + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(row_base + I + offs, mask=mask, other=0.0).to(tl.float32)
        out = (g * tl.sigmoid(g)) * u
        tl.store(OUT_ptr + pid_m * stride_om + offs, out.to(OUT_ptr.dtype.element_ty), mask=mask)

    return _silu_and_mul_kernel


def triton_silu_and_mul(gate_up: Any) -> Any:
    """Single-pass pure-Triton `silu(gate_up[..., :I]) * gate_up[..., I:]` (100% CUDA Graph safe)."""
    global _SILU_AND_MUL_KERNEL_SINGLETON
    import torch

    two_i = int(gate_up.shape[-1])
    inter = two_i // 2
    if needs_autograd(gate_up) or (not gate_up.is_cuda) or (two_i % 2 != 0) or inter <= 0 or (not _has_triton()):
        import torch.nn.functional as F

        return F.silu(gate_up[..., :inter]) * gate_up[..., inter:]

    import triton  # type: ignore[import-not-found]

    gu_2d = gate_up.reshape(-1, two_i)
    if gu_2d.stride(-1) != 1:
        gu_2d = gu_2d.contiguous()
    m_rows = int(gu_2d.shape[0])
    out_2d = torch.empty((m_rows, inter), dtype=gu_2d.dtype, device=gu_2d.device)
    if m_rows == 0:
        return out_2d.view(*gate_up.shape[:-1], inter)

    if _SILU_AND_MUL_KERNEL_SINGLETON is None:
        _SILU_AND_MUL_KERNEL_SINGLETON = _get_triton_silu_and_mul_kernel()

    block_i = 1024 if inter >= 1024 else 512
    grid = (m_rows, triton.cdiv(inter, block_i))
    _SILU_AND_MUL_KERNEL_SINGLETON[grid](
        gu_2d,
        out_2d,
        int(gu_2d.stride(0)),
        int(out_2d.stride(0)),
        inter,
        BLOCK_I=block_i,
        num_warps=4,
    )
    return out_2d.view(*gate_up.shape[:-1], inter)


def verify_triton_silu_and_mul(device: Any | None = None) -> bool:
    """Fast (<2ms) live FP32 & BF16 parity check for `triton_silu_and_mul`."""
    global _TRITON_SILU_AND_MUL_VERIFIED
    if _TRITON_SILU_AND_MUL_VERIFIED is not None:
        return _TRITON_SILU_AND_MUL_VERIFIED
    try:
        import torch
        import torch.nn.functional as F

        if not (torch.cuda.is_available() and _has_triton()):
            _TRITON_SILU_AND_MUL_VERIFIED = False
            return False
        dev = device if (device is not None and getattr(device, "type", str(device)).startswith("cuda")) else torch.device("cuda")
        gen = torch.Generator(device="cpu").manual_seed(31)
        with torch.no_grad():
            for dt_t, tol in ((torch.float32, 1e-4), (torch.bfloat16, 4e-2)):
                gu = torch.randn((8, 2048), generator=gen, dtype=torch.float32).to(device=dev, dtype=dt_t)
                ref = (F.silu(gu[:, :1024]) * gu[:, 1024:]).to(dt_t)
                got = triton_silu_and_mul(gu)
                if not bool(torch.isfinite(got).all().item()):
                    _TRITON_SILU_AND_MUL_VERIFIED = False
                    return False
                rf, gf = ref.float(), got.float()
                max_err = float((rf - gf).abs().max().item())
                rel_err = float((rf - gf).norm().item()) / float(rf.norm().clamp_min(1e-6).item())
                eff_tol = max(tol, 0.015 * float(rf.abs().max().item()))
                if max_err > eff_tol or rel_err > 1e-2:
                    _TRITON_SILU_AND_MUL_VERIFIED = False
                    return False
        _TRITON_SILU_AND_MUL_VERIFIED = True
        return True
    except Exception:
        _TRITON_SILU_AND_MUL_VERIFIED = False
        return False
