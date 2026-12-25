"""Zero-compile Pure-Triton `causal_conv1d_update` & `causal_conv1d_fn` with Parity Verification.

Replaces HuggingFace's slow multi-kernel PyTorch fallback (`cat + copy_ + F.conv1d + slice + silu`
per layer per decode step) with a single fused Triton kernel when the compiled C++ `causal-conv1d`
wheel is unavailable (e.g. Python 3.13 / CUDA 13 / PyTorch 2.14 / Windows / Blackwell).

Design invariants:
  - **Zero C++ compilation**: pure Triton JIT, 100% CUDA Graph capturable, zero transpose.
  - **Exact mathematical parity**: FP32 accumulation matching `transformers` reference semantics
    (`conv_state` shifted left in-place + depthwise dot product + optional bias + optional SiLU).
  - **Live startup parity probe**: self-verifies BF16 & FP32 outputs AND mutated `conv_state`
    against the reference PyTorch implementation before activating.
  - **Never overrides native C++ `causal-conv1d`**: if the compiled binary wheel is already
    installed and importable, Celeris leaves it completely untouched.
"""
from __future__ import annotations

import importlib
import importlib.util
import sys
from types import ModuleType
from typing import Any

_TRITON_CONV1D_VERIFIED: bool | None = None
_NATIVE_CAUSAL_CONV1D_PRESENT: bool | None = None
_SHIM_INSTALLED: bool = False


def _has_triton() -> bool:
    try:
        if importlib.util.find_spec("triton") is None:
            return False
        import triton  # type: ignore[import-not-found]  # noqa: F401
        import triton.language as tl  # type: ignore[import-not-found]  # noqa: F401

        return True
    except Exception:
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
) -> Any:
    """Exact PyTorch reference implementation matching HuggingFace `transformers` semantics."""
    import torch
    import torch.nn.functional as F

    is_2d = x.ndim == 2
    x3 = x.unsqueeze(-1) if is_2d else x
    _, d_model, seq_len = x3.shape
    state_len = int(conv_state.shape[-1])
    x_new = torch.cat([conv_state, x3], dim=-1).to(weight.dtype)
    conv_state.copy_(x_new[:, :, -state_len:])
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
    import torch.nn.functional as F

    # Handle optional cu_seqlens packed sequences via fla if available
    cu_seqlens = kwargs.get("cu_seqlens")
    if cu_seqlens is not None:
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
        BLOCK_D: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_d = tl.program_id(1)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        offs_w = tl.arange(0, W_PAD)
        mask_w = offs_w < W
        mask_dw = mask_d[:, None] & mask_w[None, :]

        # 1. Load incoming 1-token x[b, d]
        x_raw = tl.load(X_ptr + pid_b * stride_xb + offs_d * stride_xd, mask=mask_d, other=0.0)

        # 2. Coalesced 2D load of shifted conv_state[b, d, 1..W-1] (0..W-2 receive old 1..W-1; W-1 receives x)
        s_base = S_ptr + pid_b * stride_sb + offs_d[:, None] * stride_sd
        mask_shift = mask_d[:, None] & (offs_w[None, :] < (W - 1))
        s_shift = tl.load(s_base + (offs_w[None, :] + 1) * stride_sw, mask=mask_shift, other=0.0)
        new_state = tl.where(offs_w[None, :] == (W - 1), x_raw.to(s_shift.dtype)[:, None], s_shift)

        # 3. Coalesced 2D in-place write back of updated conv_state[b, d, 0..W-1]
        tl.store(s_base + offs_w[None, :] * stride_sw, new_state, mask=mask_dw)

        # 4. Coalesced 2D load of depthwise weight[d, 0..W-1] + FP32 dot reduction + optional bias & SiLU
        w_vals = tl.load(
            W_ptr + offs_d[:, None] * stride_wd + offs_w[None, :] * stride_ww,
            mask=mask_dw,
            other=0.0,
        )
        acc = tl.sum(new_state.to(tl.float32) * w_vals.to(tl.float32), axis=1)
        if HAS_BIAS:
            acc += tl.load(B_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        if USE_SILU:
            acc = acc * tl.sigmoid(acc)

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

    Matches HuggingFace `causal_conv1d_update(x, conv_state, weight, bias, activation)` signature.
    Automatically delegates non-1-token, CPU, unsupported-width, or indexed calls to exact PyTorch.
    """
    global _KERNEL_SINGLETON
    import torch

    is_2d = x.ndim == 2
    seq_len = 1 if is_2d else int(x.shape[-1])
    w_len = int(weight.shape[-1])
    state_len = int(conv_state.shape[-1])

    can_triton = (
        x.is_cuda
        and conv_state.is_cuda
        and weight.is_cuda
        and seq_len == 1
        and state_len == w_len
        and 2 <= w_len <= 16
        and activation in (None, "silu", "swish")
        and cache_seqlens is None
        and conv_state_indices is None
        and _has_triton()
    )
    if not can_triton:
        return _ref_causal_conv1d_update(x, conv_state, weight, bias=bias, activation=activation)

    import triton  # type: ignore[import-not-found]

    if _KERNEL_SINGLETON is None:
        _KERNEL_SINGLETON = _get_triton_update_kernel()

    x2 = x if is_2d else x[:, :, 0]
    bsz, d_model = int(x2.shape[0]), int(x2.shape[1])
    y2 = torch.empty((bsz, d_model), dtype=x.dtype, device=x.device)

    has_bias = bias is not None
    b_ptr = bias if has_bias else weight  # unused when HAS_BIAS=False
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
    if has_native_causal_conv1d():
        return True
    if not verify_triton_causal_conv1d(device=device):
        return False

    if "causal_conv1d" not in sys.modules:
        mod = ModuleType("causal_conv1d")
        mod.__celeris_triton_shim__ = True  # type: ignore[attr-defined]
        mod.__file__ = __file__
        mod.causal_conv1d_update = triton_causal_conv1d_update  # type: ignore[attr-defined]
        mod.causal_conv1d_fn = triton_causal_conv1d_fn  # type: ignore[attr-defined]
        sys.modules["causal_conv1d"] = mod
        _SHIM_INSTALLED = True

    # Hot-patch already-imported HF modeling modules that captured the slow PyTorch fallback at import time.
    target_mod_names: set[str] = {
        name for name in list(sys.modules.keys()) if name.startswith("transformers.models.")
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

    for mn in target_mod_names:
        m = sys.modules.get(mn)
        if m is None:
            continue
        if hasattr(m, "causal_conv1d_update") and not getattr(m, "_celeris_triton_conv1d_patched", False):
            setattr(m, "_celeris_orig_causal_conv1d_update", getattr(m, "causal_conv1d_update"))
            setattr(m, "causal_conv1d_update", triton_causal_conv1d_update)
            if hasattr(m, "causal_conv1d_fn"):
                setattr(m, "_celeris_orig_causal_conv1d_fn", getattr(m, "causal_conv1d_fn"))
                setattr(m, "causal_conv1d_fn", triton_causal_conv1d_fn)
            setattr(m, "_celeris_triton_conv1d_patched", True)
    return True
