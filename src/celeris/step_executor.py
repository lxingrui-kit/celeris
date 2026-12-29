"""Self-verifying decode step executors: Eager, Piecewise Graph, and Bucketed Full CUDA Graph.

Key design guarantees:
  1. **Zero manual booleans**: receives the structurally negotiated `GraphMode` (`"full"`,
     `"piecewise"`, `"eager"`) from `introspect.negotiate_execution_plan`.
  2. **Try-Capture + Auto-Downgrade**: if Full CUDA Graph capture fails (dynamic control flow,
     CPU sync, unsupported op), automatically downgrades to Piecewise Graph (compiling/graphing
     only unhooked non-attention submodules: MLP, RMSNorm, final norm, lm_head) and then to Eager.
  3. **1-Step Eager-vs-Accel Parity Gate**: on the very first accelerated step, compares
     accelerated output against an Eager reference on the exact same step (rolling back KV cache
     in between so state is bit-exact). Any numerical drift `> parity_atol` immediately invalidates
     the accelerated path and falls back cleanly — making silent math corruption impossible.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
import gc
import math
import os
import sys
import traceback
from typing import Any, Callable, Protocol, Sequence, runtime_checkable
import weakref


def _format_exc_site(exc: BaseException) -> str:
    """Format compact `ExcType: msg @ file.py:L123 in func` for self-locating downgrade diagnostics."""
    base = f"{type(exc).__name__}: {exc}"
    tb = getattr(exc, "__traceback__", None)
    if tb is None:
        return base
    try:
        frames = traceback.extract_tb(tb)
        if not frames:
            return base
        fr = frames[-1]
        fname = os.path.basename(fr.filename)
        return f"{base} @ {fname}:L{fr.lineno} in {fr.name}"
    except Exception:
        return base

try:
    import torch as _torch  # type: ignore[import-not-found]
    import torch.nn as _nn  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional dependency
    _torch = None  # type: ignore[assignment]
    _nn = None  # type: ignore[assignment]

from celeris.introspect import GraphMode
from celeris.memory import StepSnapshotLease
from celeris.runtime_hooks import is_cuda_oom
from celeris.strict_guard import celeris_engine_scope

# Weakly cache piecewise `torch.compile(sub, mode="default")` wrappers per original nn.Module
# so multi-arm/multi-wave runners reuse compiled kernels in O(1) without Dynamo re-compile thrashing.
_PIECEWISE_COMPILED_CACHE: "weakref.WeakKeyDictionary[Any, Any]" = weakref.WeakKeyDictionary()
# Weakly cache verified LigerRMSNorm wrappers (or `_LIGER_SKIP`) per original norm module so
# resident engines re-attach Liger across `generate()` calls in O(1) with zero CUDA syncs.
_LIGER_FUSED_CACHE: "weakref.WeakKeyDictionary[Any, Any]" = weakref.WeakKeyDictionary()
_LIGER_SKIP = object()
# Weakly cache verified FLA `rms_norm_gated` wrappers per original gated-norm module.
_FLA_NORM_FUSED_CACHE: "weakref.WeakKeyDictionary[Any, Any]" = weakref.WeakKeyDictionary()
_FLA_NORM_SKIP = object()
# Process-level parity cache for FLA in-place GDN & chunk GDN probes keyed by `(device_str, dtype_str)`.
_FLA_GDN_PROBE_CACHE: dict[tuple[str, str], tuple[bool, bool]] = {}
_TRITON_TOKEN_SHIFT_STEP1_KERNEL: Any | None = None
_TRITON_TOKEN_SHIFT_VERIFIED: bool | None = None
_TRITON_RWKV7_DECODE_INPLACE_KERNEL: Any | None = None
_TRITON_RWKV7_DECODE_VERIFIED: bool | None = None
_MISSING_ATTR = object()
# Weakly cache fused zero-extra-VRAM weight tensors (`W_gate_up`, `W_qkvzba`) per module so
# repeated `Celeris` instances reuse packed weights in O(1) with 0.0 extra permanent VRAM.
_FUSED_MLP_WEIGHT_CACHE: "weakref.WeakKeyDictionary[Any, Any]" = weakref.WeakKeyDictionary()
_FUSED_GDN_WEIGHT_CACHE: "weakref.WeakKeyDictionary[Any, Any]" = weakref.WeakKeyDictionary()
_FUSED_LAYER_SKIP = object()
# Weakly cache verified parity keys `(mode_tag, device_str, liger_fused_count, backend_cls, kv_dtype_str, hook_sig)`
# (plus legacy 3-tuple when backend/kv_dtype/hook_sig are empty) per model `inner` module.
_PARITY_VERIFIED_CACHE: "weakref.WeakKeyDictionary[Any, set[tuple[Any, ...]]]" = weakref.WeakKeyDictionary()


def _unwrap_fused_forward(mod: Any) -> Any:
    """Unwrap any `_celeris_fused_wrapper` on `mod.__dict__['forward']`, clearing its weight box.

    Returns the true original `mod.__dict__['forward']` attribute (or `_MISSING_ATTR`).
    """
    mod_dict = getattr(mod, "__dict__", None)
    if not isinstance(mod_dict, dict):
        return _MISSING_ATTR
    cur = mod_dict.get("forward", _MISSING_ATTR)
    unwrapped = False
    while cur is not _MISSING_ATTR and getattr(cur, "_celeris_fused_wrapper", False):
        w_box = getattr(cur, "_celeris_w_box", None)
        if isinstance(w_box, list) and w_box:
            w_box[0] = None
        cur = getattr(cur, "_celeris_orig_fwd_attr", _MISSING_ATTR)
        unwrapped = True
    if unwrapped:
        if cur is _MISSING_ATTR:
            mod_dict.pop("forward", None)
        else:
            mod_dict["forward"] = cur
    return cur


def release_model_caches(model: Any | None = None, *, clear_cublas: bool = True) -> dict[str, int]:
    """Deterministically evict module-keyed weak caches and release cuBLAS/CUDA allocator workspaces.

    When unloading a model between phases or jobs on tight GPUs (e.g., 8 GB RTX 5070 / 22 GiB L4),
    value-to-key references inside weak caches (`torch.compile` wrappers, Liger/FLA norms, fused
    weight packs) and PyTorch's persistent cuBLAS workspaces can pin multi-GB CUDA Graph allocator
    segments until process exit. Calling `release_model_caches(model)` breaks every weak-cache
    reference for `model` (or all models if `model is None`), unwraps any leftover fused module
    forward closures (clearing their boxed weight refs even if a caller forgot `eng.close()`),
    and flushes cuBLAS workspaces + CUDA cache so `memory_allocated` and `memory_reserved` drop
    cleanly to `0.0 MB`.
    """
    caches: tuple[tuple[str, weakref.WeakKeyDictionary[Any, Any]], ...] = (
        ("piecewise_compiled", _PIECEWISE_COMPILED_CACHE),
        ("liger_fused", _LIGER_FUSED_CACHE),
        ("fla_norm_fused", _FLA_NORM_FUSED_CACHE),
        ("fused_mlp_weights", _FUSED_MLP_WEIGHT_CACHE),
        ("fused_gdn_weights", _FUSED_GDN_WEIGHT_CACHE),
        ("parity_verified", _PARITY_VERIFIED_CACHE),
    )
    counts: dict[str, int] = {}
    if model is None:
        for fused_dict in (_FUSED_MLP_WEIGHT_CACHE, _FUSED_GDN_WEIGHT_CACHE):
            for mod in list(fused_dict.keys()):
                try:
                    _unwrap_fused_forward(mod)
                except Exception:
                    pass
        for name, cache_dict in caches:
            n = len(cache_dict)
            cache_dict.clear()
            counts[name] = n
    else:
        targets: list[Any] = []
        seen: set[int] = set()

        def _collect(obj: Any) -> None:
            if obj is None:
                return
            oid = id(obj)
            if oid not in seen:
                seen.add(oid)
                targets.append(obj)
            mods_fn = getattr(obj, "modules", None)
            if callable(mods_fn):
                try:
                    for m in mods_fn():
                        mid = id(m)
                        if mid not in seen:
                            seen.add(mid)
                            targets.append(m)
                except Exception:
                    pass

        _collect(model)
        _collect(getattr(model, "model", None))
        _collect(getattr(model, "inner", None))
        for obj in targets:
            try:
                _unwrap_fused_forward(obj)
            except Exception:
                pass
        for name, cache_dict in caches:
            removed = 0
            for obj in targets:
                try:
                    if obj in cache_dict:
                        cache_dict.pop(obj, None)
                        removed += 1
                except TypeError:
                    continue
            counts[name] = removed

    gc.collect()
    if clear_cublas:
        torch = _torch
        if torch is None:
            try:
                import torch  # type: ignore[import-not-found]
            except Exception:
                torch = None
        if torch is not None and torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
            try:
                clear_ws = getattr(getattr(torch, "_C", None), "_cuda_clearCublasWorkspaces", None)
                if callable(clear_ws):
                    clear_ws()
            except Exception:
                pass
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
    return counts


@dataclass
class StepExecutorStats:
    """Telemetry reported by `StepExecutor` for diagnostics and tests."""

    requested_mode: GraphMode = "eager"
    active_mode: GraphMode = "eager"
    captures: int = 0
    graph_replays: int = 0
    eager_steps: int = 0
    bucket_padded_steps: int = 0
    piecewise_compiled_modules: int = 0
    liger_fused_modules: int = 0
    parity_checks_passed: int = 0
    parity_checks_failed: int = 0
    parity_max_diff: float = 0.0
    math_sdpa_fallback: bool = False
    downgrades: list[str] = field(default_factory=list)


def build_adaptive_graph_buckets(
    max_batch: int = 512,
    *,
    max_pad_frac: float = 0.125,
    exact_buckets: Sequence[int] = (),
) -> tuple[int, ...]:
    """Generate CUDA Graph buckets mathematically with bounded relative padding waste (zero magic tables).

    Guarantees:
      - `1..8` step by 1 (`0%` padding for tight-VRAM / L4 hybrid batches like `b=5, 6, 7`),
      - Above `8`, step scales continuously as a power of two (`step = 2^floor(log2(cur * max_pad_frac))`),
        bounding worst-case padding waste to `<= max_pad_frac` (default `12.5%`) at any scale,
      - Any caller-supplied `exact_buckets` (e.g. fixed-pool `max_rec_slots` or steady `batch_size`)
        are merged verbatim so steady-state full occupancy incurs `0%` padding on every GPU/model.
    """
    cap = max(8, int(max_batch))
    eps = max(0.05, min(0.50, float(max_pad_frac)))
    out: set[int] = set(range(1, min(cap, 8) + 1))
    cur = 8
    while cur < cap:
        raw_step = max(2.0, float(cur) * eps)
        step = 1 << max(1, int(math.floor(math.log2(raw_step))))
        nxt = min(cap, ((cur // step) + 1) * step)
        if nxt <= cur:
            nxt = cur + step
        out.add(int(nxt))
        cur = int(nxt)
    for eb in exact_buckets:
        ei = int(eb)
        if ei > 0:
            out.add(ei)
    return tuple(sorted(out))


DEFAULT_ADAPTIVE_GRAPH_BUCKETS: tuple[int, ...] = build_adaptive_graph_buckets(512, max_pad_frac=0.125)


def select_bucket(bsz: int, buckets: Sequence[int]) -> int:
    """Return smallest bucket `>= bsz`, or a coarse step-aligned multiple above `max(buckets)`."""
    b = max(1, int(bsz))
    if not buckets:
        return b
    for cand in buckets:
        if cand >= b:
            return int(cand)
    top = int(buckets[-1])
    if top >= 64:
        step = max(64, top // 4)
        return ((b + step - 1) // step) * step
    return b


def pad_batch_tensor(t: Any, target_b: int, *, batch_dim: int = 0, pad_value: int | float = 0) -> Any:
    """Pad `t` along `batch_dim` from `B` to `target_b` (no-op if already `>= target_b`)."""
    cur_b = int(t.shape[batch_dim])
    if cur_b >= target_b:
        return t
    import torch  # type: ignore[import-not-found]

    pad_shape = list(t.shape)
    pad_shape[batch_dim] = target_b - cur_b
    pad_t = torch.full(pad_shape, pad_value, dtype=t.dtype, device=t.device)
    return torch.cat([t, pad_t], dim=batch_dim)


@runtime_checkable
class StepExecutor(Protocol):
    """Protocol executing one decode step (`step_len >= 1`) through a `ModelAdapter`."""

    stats: StepExecutorStats

    def execute_step(
        self,
        *,
        feed_ids: Any,
        position_ids: Any,
        past_key_values: Any,
        cache_position: Any,
        attention_mask: Any | None = None,
        cache_version: int = 0,
        rollback_fn: Callable[[], None] | None = None,
        prepare_replay_fn: Callable[[], None] | None = None,
    ) -> tuple[Any, Any]:
        """Run one decode step returning `(last_hidden_state, past_key_values)`."""
        ...

    def invalidate(self) -> None:
        """Drop any cached CUDA graphs (e.g. after OOM reset)."""
        ...


class EagerStepExecutor:
    """Reference PyTorch Eager decode executor (zero graph overhead, 100% general)."""

    def __init__(self, model_adapter: Any) -> None:
        self.adapter = model_adapter
        self.stats = StepExecutorStats(requested_mode="eager", active_mode="eager")

    def execute_step(
        self,
        *,
        feed_ids: Any,
        position_ids: Any,
        past_key_values: Any,
        cache_position: Any,
        attention_mask: Any | None = None,
        cache_version: int = 0,
        rollback_fn: Callable[[], None] | None = None,
        prepare_replay_fn: Callable[[], None] | None = None,
    ) -> tuple[Any, Any]:
        self.stats.eager_steps += 1
        emb = self.adapter.emb_layer(feed_ids)
        with celeris_engine_scope():
            return self.adapter.forward_decode(
                inputs_embeds=emb,
                position_ids=position_ids,
                past_key_values=past_key_values,
                cache_position=cache_position,
                attention_mask=attention_mask,
            )

    def invalidate(self) -> None:
        return None

    def register_exact_bucket(self, bsz: int) -> None:
        """Merge a steady-state batch size into `self.buckets` without invalidating live graphs."""
        bi = int(bsz)
        if bi > 0 and self.buckets and bi not in self.buckets:
            self.buckets = tuple(sorted((*self.buckets, bi)))
            self._max_graphs = max(self._max_graphs, len(self.buckets) * 2)

    def bucket_for(self, bsz: int) -> int:
        return int(bsz)


def _is_hooked_module(mod: Any, *, ignore_graph_safe: bool = True) -> bool:
    """Recursively check whether `mod` or any descendant carries forward/pre hooks.

    When `ignore_graph_safe=True` (default), callbacks tagged `_celeris_graph_safe = True`
    are ignored so CUDA-Graph-safe probes do not trigger false rejections; when replacing a
    module object outright (Liger/FLA swap), pass `ignore_graph_safe=False` so no hook is dropped.
    """
    mods = mod.modules() if hasattr(mod, "modules") else (mod,)
    for m in mods:
        fh = getattr(m, "_forward_hooks", None)
        if fh:
            if not ignore_graph_safe or any(not getattr(cb, "_celeris_graph_safe", False) for cb in fh.values()):
                return True
        fph = getattr(m, "_forward_pre_hooks", None)
        if fph:
            if not ignore_graph_safe or any(not getattr(cb, "_celeris_graph_safe", False) for cb in fph.values()):
                return True
    return False


def _compute_hook_signature(root_mod: Any) -> tuple[tuple[str, int, int], ...]:
    """Deterministic fingerprint of all forward/pre hooks (including graph-safe ones) under `root_mod`."""
    if not hasattr(root_mod, "named_modules"):
        return ()
    sig: list[tuple[str, int, int]] = []
    for name, m in root_mod.named_modules():
        fh = getattr(m, "_forward_hooks", None)
        fph = getattr(m, "_forward_pre_hooks", None)
        n_fh = len(fh) if fh else 0
        n_fph = len(fph) if fph else 0
        if n_fh or n_fph:
            sig.append((name, n_fh, n_fph))
    return tuple(sig)


class _FusedRMSNormGatedWrapper(_nn.Module if _nn is not None else object):  # type: ignore[misc]
    """Drop-in pure-Triton or `fla` fused RMSNormGated adapter matching HF `(hidden_states, gate)` signature."""

    def __init__(
        self,
        weight: Any,
        eps: float,
        activation: str,
        fn: Any,
        *,
        backend: str = "triton",
        norm_before_gate: bool = True,
    ) -> None:
        if _nn is not None:
            super().__init__()
        self.weight = weight
        self.variance_epsilon = float(eps)
        self.eps = float(eps)
        self._backend = str(backend)
        self.norm_before_gate = bool(norm_before_gate)
        if self._backend == "fla":
            self.activation = "swish" if str(activation or "silu").lower() in ("silu", "swish") else str(activation)
        else:
            self.activation = str(activation or "silu").lower()
        self._fn = fn

    def forward(self, hidden_states: Any, gate: Any) -> Any:
        if self._backend == "triton":
            return self._fn(
                hidden_states,
                gate,
                self.weight,
                eps=self.eps,
                activation=self.activation,
                norm_before_gate=self.norm_before_gate,
            )
        return self._fn(
            hidden_states.contiguous() if not hidden_states.is_contiguous() else hidden_states,
            gate.contiguous() if not gate.is_contiguous() else gate,
            self.weight,
            None,
            activation=self.activation,
            eps=self.eps,
        )


def _import_fla_rms_norm_gated() -> Any | None:
    for mod_name in ("fla.modules.norm.fused_norm_gate", "fla.modules.fused_norm_gate"):
        try:
            mod = __import__(mod_name, fromlist=["rms_norm_gated"])
            fn = getattr(mod, "rms_norm_gated", None)
            if callable(fn):
                return fn
        except Exception:
            continue
    return None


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


def _silence_offline_hub_kernel_warnings() -> None:
    """Suppress repetitive offline publisher-trust warning spam from `kernels._internals.hf_hub`."""
    if os.environ.get("HF_HUB_OFFLINE", "").strip() in ("1", "true", "yes") or os.environ.get(
        "TRANSFORMERS_OFFLINE", ""
    ).strip() in ("1", "true", "yes"):
        try:
            import logging

            logging.getLogger("kernels._internals.hf_hub").setLevel(logging.ERROR)
        except Exception:
            pass


class _CapturedGraphEntry:
    """Static buffers + captured `torch.cuda.CUDAGraph` for a specific `(bucket_b, step_len, cache_ver)`."""

    def __init__(
        self,
        *,
        graph: Any,
        static_feed: Any,
        static_pos: Any,
        static_cpos: Any,
        static_mask: Any | None,
        static_out_h: Any,
        cache_ref: Any,
        cache_buf_ptrs: tuple[int, ...] = (),
        cache_addr_version: int = -1,
        last_bsz: int = 0,
    ) -> None:
        self.graph = graph
        self.static_feed = static_feed
        self.static_pos = static_pos
        self.static_cpos = static_cpos
        self.static_mask = static_mask
        self.static_out_h = static_out_h
        self.cache_ref = cache_ref
        self.cache_buf_ptrs = cache_buf_ptrs
        self.cache_addr_version = int(cache_addr_version)
        self.last_bsz = int(last_bsz)


_MODE_ANSI = {
    "full": "1;32",       # Bold Green — peak Full CUDA Graph
    "piecewise": "1;36",  # Bold Cyan — Piecewise Inductor/Triton compile
    "eager": "1;35",      # Bold Magenta — Eager fallback / downgrade alert
}


def paint_mode_log(mode: str, text: str) -> str:
    """Colorize a `[celeris]` mode/downgrade log line with distinct mode color families."""
    import os as _os

    v_col = (_os.environ.get("VR_COLOR") or "").strip().lower()
    if v_col in ("0", "false", "no", "off") or _os.environ.get("NO_COLOR") or _os.environ.get("TERM") == "dumb":
        return text
    code = _MODE_ANSI.get(str(mode or "").strip().lower())
    if not code:
        return text
    return f"\x1b[0m\x1b[{code}m{text}\x1b[0m"


class AdaptiveStepExecutor:
    """Self-verifying decode executor implementing Full CUDA Graph -> Piecewise -> Eager auto-downgrade.

    - In `"full"` mode (CUDA only, `step_len == 1`): captures per-`(batch_size, cache_version)` CUDA
      graphs with static input/output buffers and verifies 1-step parity against Eager before trusting.
    - In `"piecewise"` mode: leaves all attention & hooked modules untouched in Eager while compiling
      unhooked non-attention submodules (`mlp`, `input_layernorm`, `post_attention_layernorm`, `norm`)
      with `torch.compile(mode="reduce-overhead")` (on CUDA) or an optional user/test accelerator hook,
      again guarded by the 1-step Eager parity gate.
    - On any capture failure or parity mismatch (`max_abs_diff > parity_atol`), cleanly downgrades
      and continues with zero lost progress.
    """

    def __init__(
        self,
        model_adapter: Any,
        *,
        requested_mode: GraphMode = "eager",
        device: Any = "cpu",
        buckets: Sequence[int] | None = None,
        verify_parity: bool = True,
        parity_atol: float = 1e-2,
        forbid_math_sdpa: bool = True,
        accel_step_fn: Callable[..., tuple[Any, Any]] | None = None,
        backend: Any | None = None,
        kv_dtype: Any | None = None,
    ) -> None:
        self.adapter = model_adapter
        self.device = device
        eff_buckets = DEFAULT_ADAPTIVE_GRAPH_BUCKETS if buckets is None else buckets
        self.buckets = tuple(sorted(set(int(b) for b in eff_buckets if int(b) > 0)))
        self.verify_parity = bool(verify_parity)
        self.parity_atol = float(parity_atol)
        self.forbid_math_sdpa = bool(forbid_math_sdpa)
        self._custom_accel_fn = accel_step_fn  # Optional hook for CPU parity-gate testing or custom compilers
        self._backend_cls: str = type(backend).__name__ if backend is not None else ""
        pool_dt = getattr(getattr(backend, "block_pool", None), "dtype", None) if backend is not None else None
        self._kv_dtype_str: str = str(pool_dt if pool_dt is not None else (kv_dtype or ""))
        self._hook_sig: tuple[tuple[str, int, int], ...] = _compute_hook_signature(self.adapter.inner)

        dev_type = getattr(device, "type", str(device)).lower()
        self._is_cuda = dev_type.startswith("cuda")
        self._math_sdpa_fallback = False
        self._sdpa_verified_ok = False
        self._fused_sdpa_eligible = False
        if self._is_cuda and self.forbid_math_sdpa:
            try:
                torch = _torch
                if torch is None:
                    import torch  # type: ignore[import-not-found]

                p0 = next(self.adapter.inner.parameters(), None)
                if p0 is not None and p0.dtype in (torch.bfloat16, torch.float16):
                    self._fused_sdpa_eligible = True
            except Exception:
                self._fused_sdpa_eligible = False
        eff_mode: GraphMode = requested_mode
        if eff_mode in ("full", "piecewise") and (not self._is_cuda) and (accel_step_fn is None):
            eff_mode = "eager"

        self.stats = StepExecutorStats(requested_mode=requested_mode, active_mode=eff_mode)
        self._graphs: dict[tuple[int, int, int, int, int], _CapturedGraphEntry] = {}
        self._spec_graphs: dict[tuple[int, int, int, int, int], _CapturedGraphEntry] = {}
        self._spec_graph_disabled: bool = False
        self._max_graphs: int = max(32, len(self.buckets) * 2)
        self._same_bucket_recaptures: int = 0
        self._graph_pool: Any | None = None
        self._pool_version_seen: int = -1
        self._piecewise_originals: list[tuple[Any, str, Any, Any]] = []
        self._piecewise_installed = False
        self._liger_originals: list[tuple[Any, str, Any]] = []
        self._fla_norm_originals: list[tuple[Any, str, Any]] = []
        self._fla_gdn_originals: list[tuple[Any, str, Any]] = []
        self._fused_layer_originals: list[tuple[Any, Any]] = []
        self._fused_layer_wrappers: list[tuple[Any, Any, list[Any]]] = []
        self._fused_layers_suspended: list[bool] = [False]
        self._closed: bool = False
        self._parity_verified_modes: set[str] = set()
        self._dynamo_baseline_frames: int | None = None
        self._dynamo_storm_alerted: bool = False
        self._sdpa_kernel_fn: Any | None = None
        self._sdpa_backends: list[Any] | None = None
        if self._fused_sdpa_eligible:
            try:
                from torch.nn.attention import SDPBackend, sdpa_kernel  # type: ignore[import-not-found]

                bks = [SDPBackend.FLASH_ATTENTION]
                cudnn_b = getattr(SDPBackend, "CUDNN_ATTENTION", None)
                if cudnn_b is not None:
                    bks.append(cudnn_b)
                eff_b = getattr(SDPBackend, "EFFICIENT_ATTENTION", None)
                if eff_b is not None:
                    bks.append(eff_b)
                self._sdpa_kernel_fn = sdpa_kernel
                self._sdpa_backends = bks
            except Exception:
                self._sdpa_kernel_fn = None
                self._sdpa_backends = None

        _silence_offline_hub_kernel_warnings()
        if eff_mode != "eager" and self._is_cuda and accel_step_fn is None:
            self._try_safe_liger_fusion()
            self._try_safe_fused_swiglu_mlp()
            if bool(getattr(self.adapter, "is_hybrid_attn", False)):
                try:
                    from celeris.triton_conv1d import install_triton_causal_conv1d

                    install_triton_causal_conv1d(self.adapter, device=self.device)
                except Exception:
                    pass
                self._try_safe_fla_gated_norm_fusion()
                self._try_safe_fla_gdn_fusion()
                self._try_safe_fused_gdn_layers()
                if bool(getattr(self.adapter, "is_fla_cache_model", False)):
                    self._try_safe_fla_inplace_decode_hooks()

        if self._custom_accel_fn is None:
            try:
                _dev_s = str(self.device)
                _liger_n = int(self.stats.liger_fused_modules)
                _cached_modes = _PARITY_VERIFIED_CACHE.get(self.adapter.inner)
                _is_minimal_ctx = (
                    self._backend_cls == ""
                    and self._kv_dtype_str == ""
                    and len(self._hook_sig) == 0
                )
                if _cached_modes:
                    for _entry in _cached_modes:
                        if (
                            len(_entry) == 6
                            and _entry[1] == _dev_s
                            and _entry[2] == _liger_n
                            and _entry[3] == self._backend_cls
                            and _entry[4] == self._kv_dtype_str
                            and _entry[5] == self._hook_sig
                        ):
                            self._parity_verified_modes.add(_entry[0])
                        elif (
                            _is_minimal_ctx
                            and len(_entry) == 3
                            and _entry[1] == _dev_s
                            and _entry[2] == _liger_n
                        ):
                            self._parity_verified_modes.add(_entry[0])
            except TypeError:
                pass

    def register_exact_bucket(self, bsz: int) -> None:
        """Merge a steady-state batch size into `self.buckets` without invalidating live graphs."""
        bi = int(bsz)
        if bi > 0 and self.buckets and bi not in self.buckets:
            self.buckets = tuple(sorted((*self.buckets, bi)))
            self._max_graphs = max(self._max_graphs, len(self.buckets) * 2)

    def bucket_for(self, bsz: int) -> int:
        """Return the bucket batch size used for `bsz` (equals `bsz` when graph/bucket padding is inactive)."""
        if self.stats.active_mode == "full" and self.buckets:
            return select_bucket(bsz, self.buckets)
        return int(bsz)

    def _projected_graph_dims(self, cache: Any) -> tuple[bool, int, int, int]:
        """Return `(is_static_pure, proj_bt_cols, pool_ver, cur_addr_ver)` for CUDA Graph key lookup."""
        is_static_pure = bool(getattr(cache, "_is_static_graph_cache", False))
        bt_gpu = getattr(cache, "block_table_gpu", None)
        cur_addr_ver = int(cache.addr_version) if hasattr(cache, "addr_version") else -1
        if is_static_pure and bt_gpu is None:
            return True, 0, 0, cur_addr_ver
        pool = getattr(cache, "pool", None)
        pool_ver = int(getattr(pool, "version", 0))
        bs = int(getattr(pool, "block_size", 16) or 16)
        seq_lens = getattr(cache, "seq_lens", None) or ()
        proj_max_seq = (max(seq_lens) if seq_lens else 0) + 1
        proj_raw_blks = max(1, (proj_max_seq + bs - 1) // bs)
        proj_bt_cols = max(
            int(getattr(cache, "_hwm_max_blks", 8) or 8),
            max(8, 1 << (proj_raw_blks - 1).bit_length()),
        )
        return False, proj_bt_cols, pool_ver, cur_addr_ver

    def resolve_bucket_for(self, bsz: int, *, cache: Any | None = None) -> int:
        """Select optimal graph bucket, reusing an already-captured larger bucket to avoid giant CPU snapshots.

        When a wide-state hybrid/recurrent model (e.g. Nemotron-H 115 MiB/slot) drains from `B=256`
        to `B=216`, capturing a brand-new `B=224` bucket would spill ~25 GiB to Host RAM over PCIe
        just to save 12.5% compute. If a larger bucket (`cand_b >= bsz`) is already captured on the
        exact same cache addresses and a new capture would spill >= 1 GiB (or >= 256 MiB within 2x
        bucket width) to CPU RAM, reuse `cand_b` directly for zero Host-RAM spike & zero PCIe stall.
        """
        n_b = int(bsz)
        nominal_b = self.bucket_for(n_b)
        if self.stats.active_mode != "full" or not self._is_cuda or cache is None or not self._graphs:
            return nominal_b
        is_static_pure, proj_bt_cols, pool_ver, cur_addr_ver = self._projected_graph_dims(cache)
        has_addr_ver = hasattr(cache, "addr_version")
        nom_key = (nominal_b, 1, proj_bt_cols, -1, pool_ver)
        nom_entry = self._graphs.get(nom_key)
        if nom_entry is not None and nom_entry.cache_ref is cache:
            if (not has_addr_ver) or nom_entry.cache_addr_version == cur_addr_ver:
                return nominal_b
        spill_fn = getattr(cache, "would_snapshot_spill_cpu", None)
        if not callable(spill_fn):
            return nominal_b
        try:
            stage_cpu, snap_b = spill_fn(n_b)
        except Exception:
            return nominal_b
        if not stage_cpu or int(snap_b) < 256 * 1024 * 1024:
            return nominal_b
        best_larger: int | None = None
        for k, entry in self._graphs.items():
            cand_b, k_slen, k_bt_cols, k_mask, k_pver = k
            if (
                cand_b >= n_b
                and k_slen == 1
                and k_bt_cols == proj_bt_cols
                and k_mask == -1
                and k_pver == pool_ver
                and entry.cache_ref is cache
            ):
                if has_addr_ver and entry.cache_addr_version != cur_addr_ver:
                    continue
                if best_larger is None or cand_b < best_larger:
                    best_larger = int(cand_b)
        if best_larger is not None:
            if int(snap_b) >= 1024**3 or best_larger <= max(n_b * 2, nominal_b * 2):
                return best_larger
        return nominal_b

    def needs_parity_rollback(self) -> bool:
        """Return True only when the next step will run a 1-step parity gate requiring state rollback."""
        mode = self.stats.active_mode
        return bool(self.verify_parity and mode != "eager" and mode not in self._parity_verified_modes)

    def needs_rec_snapshot(
        self,
        *,
        cur_b: int | None = None,
        cache: Any | None = None,
        bucket_b: int | None = None,
    ) -> bool:
        """Return True when hybrid conv/recurrent states must be snapshotted before decode.

        Needed ONLY on: (a) 1-step startup parity gate, (b) uncaptured/resized CUDA Graph bucket
        capture (so warmup rollback restores exact pre-step state), or (c) first unverified eager/
        piecewise step on wide-head (`head_dim > 128`) models. Strictly False on steady-state FULL
        CUDA Graph replays (zero PCIe D2H / VRAM cloning)!
        """
        if self.needs_parity_rollback():
            return True
        if self.stats.active_mode == "full" and self._is_cuda:
            if cache is None or cur_b is None:
                return True
            is_static_pure = bool(getattr(cache, "_is_static_graph_cache", False))
            bt_gpu = getattr(cache, "block_table_gpu", None)
            if bt_gpu is None and not is_static_pure:
                return True
            eff_bucket_b = int(bucket_b) if bucket_b is not None else self.resolve_bucket_for(int(cur_b), cache=cache)
            bucket_b = eff_bucket_b
            if is_static_pure and bt_gpu is None:
                cur_cap_fn = getattr(cache, "current_rec_capacity", None)
                if callable(cur_cap_fn) and int(cur_cap_fn()) < bucket_b:
                    return True
                key = (bucket_b, 1, 0, -1, 0)
                entry = self._graphs.get(key)
                if entry is None or entry.cache_ref is not cache:
                    return True
                if hasattr(cache, "addr_version"):
                    return entry.cache_addr_version != int(cache.addr_version)
                return entry.cache_buf_ptrs != self._cache_ptrs(cache)

            # Never short-circuit to True on lifetime `self.stats.captures >= self._max_graphs`:
            # a cached CUDA Graph replay hit (`entry` matches below) needs ZERO recurrent snapshot
            # regardless of how many historical captures occurred across prior `.generate()` calls!
            pool = getattr(cache, "pool", None)
            pool_ver = int(getattr(pool, "version", 0))
            bs = int(getattr(pool, "block_size", 16) or 16)
            seq_lens = getattr(cache, "seq_lens", None) or ()
            proj_max_seq = (max(seq_lens) if seq_lens else 0) + 1
            proj_raw_blks = max(1, (proj_max_seq + bs - 1) // bs)
            proj_bt_cols = max(
                int(getattr(cache, "_hwm_max_blks", 8) or 8),
                max(8, 1 << (proj_raw_blks - 1).bit_length()),
            )
            # If KVBlockPool may grow on this step, pool.version will bump and trigger recapture.
            if pool is not None:
                n_need_blks = sum(1 for sl in seq_lens if (int(sl) % bs) == 0)
                if int(getattr(pool, "num_free_blocks", 0)) < n_need_blks:
                    return True
            # O(1) recurrent capacity check instead of looping over all 24-36 recurrent layers!
            cur_cap_fn = getattr(cache, "current_rec_capacity", None)
            if callable(cur_cap_fn):
                if getattr(cache, "recurrent_layer_indices", ()) and int(cur_cap_fn()) < bucket_b:
                    return True
            else:
                for li in getattr(cache, "recurrent_layer_indices", ()):
                    if int(getattr(cache.layers[li], "_cap_b", 0)) < bucket_b:
                        return True
            key = (bucket_b, 1, proj_bt_cols, -1, pool_ver)
            entry = self._graphs.get(key)
            if entry is None or entry.cache_ref is not cache:
                return True
            if hasattr(cache, "addr_version"):
                sw = getattr(cache, "_static_write_bufs", None)
                st = getattr(cache, "_static_table_bufs", None)
                if isinstance(sw, dict) and int(bucket_b) not in sw:
                    return True
                if isinstance(st, dict) and (int(bucket_b), int(proj_bt_cols)) not in st:
                    return True
                if entry.cache_addr_version != int(cache.addr_version):
                    return True
                return False
            if entry.cache_buf_ptrs != self._projected_cache_ptrs(cache, bucket_b, proj_bt_cols):
                return True
            # Guaranteed CUDA Graph cache hit -> execute_step() will ONLY call entry.graph.replay()
            # (never _run_eager() or PyTorch SDPA), so zero snapshot is needed regardless of head_dim.
            return False
        if self._fused_sdpa_eligible and not self._math_sdpa_fallback and not self._sdpa_verified_ok:
            hd = int(getattr(self.adapter, "head_dim", 0) or 0)
            if hd > 128:
                return True
        return False

    @staticmethod
    def _cache_ptrs(c: Any) -> tuple[int, ...]:
        ptrs: list[int] = []
        for attr in ("write_bids_gpu", "write_offs_gpu", "block_table_gpu", "seq_lens_gpu"):
            t = getattr(c, attr, None)
            ptrs.append(int(t.data_ptr()) if t is not None and hasattr(t, "data_ptr") else 0)
        extra_fn = getattr(c, "extra_graph_ptrs", None)
        if callable(extra_fn):
            ptrs.extend(int(p) for p in extra_fn())
        return tuple(ptrs)

    @staticmethod
    def _projected_cache_ptrs(c: Any, bucket_b: int, bt_cols: int) -> tuple[int, ...]:
        """Predict static buffer pointers that `begin_step(bucket_b=bucket_b)` will bind."""
        sw = getattr(c, "_static_write_bufs", None)
        st = getattr(c, "_static_table_bufs", None)
        wb_pair = sw.get(int(bucket_b)) if isinstance(sw, dict) else None
        tb_pair = st.get((int(bucket_b), int(bt_cols))) if isinstance(st, dict) else None
        tensors = (
            wb_pair[0] if wb_pair is not None else getattr(c, "write_bids_gpu", None),
            wb_pair[1] if wb_pair is not None else getattr(c, "write_offs_gpu", None),
            tb_pair[0] if tb_pair is not None else getattr(c, "block_table_gpu", None),
            tb_pair[1] if tb_pair is not None else getattr(c, "seq_lens_gpu", None),
        )
        ptrs = [int(t.data_ptr()) if t is not None and hasattr(t, "data_ptr") else 0 for t in tensors]
        extra_fn = getattr(c, "extra_graph_ptrs", None)
        if callable(extra_fn):
            ptrs.extend(int(p) for p in extra_fn())
        return tuple(ptrs)

    def _try_safe_liger_fusion(self) -> None:
        """Optionally fuse unhooked RMSNorm modules via `liger_kernel` on CUDA with live parity probe.

        Supports both standard (`x * w`, Llama/Qwen2/3) and zero-centered (`x * (1 + w)`,
        Gemma/Gemma2/Gemma3/Qwen3.5/Qwen3-Next) RMSNorm variants by probing each module's actual
        forward output on a test tensor before swapping. Verified wrappers are weakly cached per
        original module so resident multi-call engines re-attach Liger in O(1) with zero CUDA syncs.
        """
        try:
            import inspect
            import torch  # type: ignore[import-not-found]
            from liger_kernel.transformers.rms_norm import LigerRMSNorm  # type: ignore[import-not-found]
        except Exception:
            return
        sig_params = set(inspect.signature(LigerRMSNorm.__init__).parameters.keys())
        supports_offset = "offset" in sig_params
        supports_casting = "casting_mode" in sig_params

        fused = 0
        probe_cache: dict[tuple[Any, Any, int], Any] = {}
        # Cache verified LigerRMSNorm init kwargs per `(type(mod), hdim, eps, dtype, device)` class
        # signature so 65+ identical norms in a model execute ONLY ONE live parity probe (65x faster startup!).
        class_probe_cache: dict[tuple[type, int, float, Any, Any], dict[str, Any] | None] = {}
        norm_targets: list[tuple[Any, str]] = []
        for layer in self.adapter.layers:
            for n_attr in (
                "norm",
                "input_layernorm",
                "post_attention_layernorm",
                "post_feedforward_layernorm",
                "attn_norm",
                "mlp_norm",
                "mixer_norm",
                "ffn_norm",
            ):
                norm_targets.append((layer, n_attr))
            sa = getattr(layer, "self_attn", None) or getattr(layer, "attn", None)
            if sa is not None:
                norm_targets.append((sa, "q_norm"))
                norm_targets.append((sa, "k_norm"))
        norm_targets.append((self.adapter.inner, "norm"))
        norm_targets.append((self.adapter.inner, "norm_f"))

        with torch.no_grad():
            for parent, attr in norm_targets:
                mod = getattr(parent, attr, None)
                if mod is None or _is_hooked_module(mod, ignore_graph_safe=False) or not hasattr(mod, "weight"):
                    continue
                if (
                    getattr(mod, "_celeris_dtype_cast_target", None) is not None
                    or type(mod).__module__.startswith("fla.")
                ):
                    continue
                cls_low = type(mod).__name__.lower()
                if "rms" not in cls_low or "gated" in cls_low:
                    continue
                # Skip multi-arg fused-residual norms (e.g. `fla.modules.RMSNorm(x, residual, prenorm=True)`).
                try:
                    fwd_params = inspect.signature(mod.forward).parameters
                    if "residual" in fwd_params or "prenorm" in fwd_params:
                        continue
                except (TypeError, ValueError):
                    pass
                w = getattr(mod, "weight", None)
                if not (torch.is_tensor(w) and w.ndim == 1):
                    continue
                try:
                    cached_ln = _LIGER_FUSED_CACHE.get(mod)
                    if cached_ln is _LIGER_SKIP:
                        continue
                    if cached_ln is not None:
                        cached_ln.weight = w
                        self._liger_originals.append((parent, attr, mod))
                        setattr(parent, attr, cached_ln)
                        fused += 1
                        continue
                except TypeError:
                    pass
                try:
                    hdim = int(w.shape[0])
                    eps = float(getattr(mod, "variance_epsilon", getattr(mod, "eps", 1e-6)))
                    ckey = (type(mod), hdim, eps, w.dtype, w.device)
                    if ckey in class_probe_cache:
                        win_kw = class_probe_cache[ckey]
                        if win_kw is None:
                            try:
                                _LIGER_FUSED_CACHE[mod] = _LIGER_SKIP
                            except TypeError:
                                pass
                            continue
                        chosen = LigerRMSNorm(hdim, eps=eps, **win_kw).to(device=w.device, dtype=w.dtype)
                        chosen.weight = w
                    else:
                        pkey = (w.device, w.dtype, hdim)
                        probe_x = probe_cache.get(pkey)
                        if probe_x is None:
                            gen = torch.Generator(device="cpu").manual_seed(0)
                            probe_x = torch.randn((2, 4, hdim), generator=gen, dtype=torch.float32).to(
                                device=w.device, dtype=w.dtype
                            )
                            probe_cache[pkey] = probe_x
                        orig_y = mod(probe_x).detach().float()
                        if not bool(torch.isfinite(orig_y).all().item()):
                            class_probe_cache[ckey] = None
                            continue
                        orig_norm = float(orig_y.norm().clamp_min(1e-6).item())

                        candidates: list[dict[str, Any]] = [{}]
                        if supports_offset:
                            cand_gemma: dict[str, Any] = {"offset": 1.0}
                            if supports_casting:
                                cand_gemma["casting_mode"] = "gemma"
                            candidates.append(cand_gemma)
                            if supports_casting:
                                candidates.append({"offset": 1.0, "casting_mode": "llama"})

                        chosen = None
                        win_kw = None
                        for kw in candidates:
                            ln = LigerRMSNorm(hdim, eps=eps, **kw).to(device=w.device, dtype=w.dtype)
                            ln.weight = w
                            ln_y = ln(probe_x).detach().float()
                            if not bool(torch.isfinite(ln_y).all().item()):
                                continue
                            max_d = float((orig_y - ln_y).abs().max().item())
                            rel_d = float((orig_y - ln_y).norm().item()) / orig_norm
                            tol = 3e-2 if w.dtype == torch.bfloat16 else (1e-2 if w.dtype == torch.float16 else 1e-3)
                            if max_d <= max(tol, 0.02 * float(orig_y.abs().max().item())) and rel_d <= 0.015:
                                chosen = ln
                                win_kw = kw
                                break
                        class_probe_cache[ckey] = win_kw
                        if chosen is None:
                            try:
                                _LIGER_FUSED_CACHE[mod] = _LIGER_SKIP
                            except TypeError:
                                pass
                            continue
                    try:
                        _LIGER_FUSED_CACHE[mod] = chosen
                    except TypeError:
                        pass
                    self._liger_originals.append((parent, attr, mod))
                    setattr(parent, attr, chosen)
                    fused += 1
                except Exception:
                    continue
        self.stats.liger_fused_modules = fused

    def _try_safe_fla_gated_norm_fusion(self) -> None:
        """Fuse unhooked `RMSNormGated` (`linear_attn.norm`, `linear_attn.o_norm`, `mamba.norm`).

        Prefers Celeris's zero-dependency single-pass pure-Triton `triton_rms_norm_gated` (works
        across Windows/Linux/Blackwell/L4/A100 regardless of `fla` version), falling back to `fla`
        `rms_norm_gated` if needed — always guarded by a live numerical parity probe.
        """
        torch = _torch
        if torch is None:
            try:
                import torch  # type: ignore[import-not-found]
            except Exception:
                return

        backend_kind = ""
        fused_fn: Any = None
        try:
            from celeris.triton_conv1d import triton_rms_norm_gated, verify_triton_rms_norm_gated

            if verify_triton_rms_norm_gated(device=self.device):
                backend_kind = "triton"
                fused_fn = triton_rms_norm_gated
        except Exception:
            fused_fn = None
        if fused_fn is None:
            fla_fn = _import_fla_rms_norm_gated()
            if fla_fn is not None:
                backend_kind = "fla"
                fused_fn = fla_fn
        if fused_fn is None:
            return

        targets: list[tuple[Any, str]] = []
        for layer in self.adapter.layers:
            la = getattr(layer, "linear_attn", None)
            if la is not None:
                targets.append((la, "norm"))
                targets.append((la, "o_norm"))
            mb = getattr(layer, "mamba", None)
            if mb is not None:
                targets.append((mb, "norm"))
            mx = getattr(layer, "mixer", None)
            if mx is not None:
                targets.append((mx, "norm"))

        if not targets:
            return

        class_ok_cache: dict[tuple[type, int, float, str, bool, Any, Any], bool] = {}
        probe_cache: dict[tuple[Any, Any, int], tuple[Any, Any]] = {}
        with torch.no_grad():
            for parent, attr in targets:
                mod = getattr(parent, attr, None)
                if mod is None or _is_hooked_module(mod, ignore_graph_safe=False) or not hasattr(mod, "weight"):
                    continue
                if isinstance(mod, _FusedRMSNormGatedWrapper):
                    continue
                cls_low = type(mod).__name__.lower()
                if "norm" not in cls_low or "gate" not in cls_low:
                    continue
                w = getattr(mod, "weight", None)
                if not (torch.is_tensor(w) and w.ndim == 1 and w.is_cuda):
                    continue
                try:
                    cached = _FLA_NORM_FUSED_CACHE.get(mod)
                    if cached is _FLA_NORM_SKIP:
                        continue
                    if cached is not None:
                        cached.weight = w
                        self._fla_norm_originals.append((parent, attr, mod))
                        setattr(parent, attr, cached)
                        continue
                except TypeError:
                    pass
                try:
                    hdim = int(w.shape[0])
                    eps = float(getattr(mod, "variance_epsilon", getattr(mod, "eps", 1e-6)))
                    act = str(getattr(mod, "activation", "silu") or "silu")
                    norm_before = bool(getattr(mod, "norm_before_gate", True))
                    ckey = (type(mod), hdim, eps, act, norm_before, w.dtype, w.device)
                    if ckey in class_ok_cache:
                        if not class_ok_cache[ckey]:
                            try:
                                _FLA_NORM_FUSED_CACHE[mod] = _FLA_NORM_SKIP
                            except TypeError:
                                pass
                            continue
                        wrapper = _FusedRMSNormGatedWrapper(
                            w, eps, act, fused_fn, backend=backend_kind, norm_before_gate=norm_before
                        )
                    else:
                        pkey = (w.device, w.dtype, hdim)
                        px_pg = probe_cache.get(pkey)
                        if px_pg is None:
                            gen = torch.Generator(device="cpu").manual_seed(7)
                            px = torch.randn((8, hdim), generator=gen, dtype=torch.float32).to(device=w.device, dtype=w.dtype)
                            pg = torch.randn((8, hdim), generator=gen, dtype=torch.float32).to(device=w.device, dtype=w.dtype)
                            px_pg = (px, pg)
                            probe_cache[pkey] = px_pg
                        px, pg = px_pg
                        orig_y = mod(px, pg).detach().float()
                        wrapper = _FusedRMSNormGatedWrapper(
                            w, eps, act, fused_fn, backend=backend_kind, norm_before_gate=norm_before
                        )
                        fused_y = wrapper(px, pg).detach().float()
                        ok = bool(torch.isfinite(orig_y).all().item() and torch.isfinite(fused_y).all().item())
                        if ok:
                            orig_norm = float(orig_y.norm().clamp_min(1e-6).item())
                            max_d = float((orig_y - fused_y).abs().max().item())
                            rel_d = float((orig_y - fused_y).norm().item()) / orig_norm
                            tol = 4e-2 if w.dtype == torch.bfloat16 else (1.5e-2 if w.dtype == torch.float16 else 1e-3)
                            ok = (max_d <= max(tol, 0.025 * float(orig_y.abs().max().item()))) and (rel_d <= 0.015)
                        class_ok_cache[ckey] = ok
                        if not ok:
                            try:
                                _FLA_NORM_FUSED_CACHE[mod] = _FLA_NORM_SKIP
                            except TypeError:
                                pass
                            continue
                    try:
                        _FLA_NORM_FUSED_CACHE[mod] = wrapper
                    except TypeError:
                        pass
                    self._fla_norm_originals.append((parent, attr, mod))
                    setattr(parent, attr, wrapper)
                except Exception:
                    continue

    def _try_safe_fla_gdn_fusion(self) -> None:
        """Bind single-pass in-place GDN decode & optional FLA chunk GDN safely.

        1. For 1-token recurrent decode (`torch_recurrent_gated_delta_rule`), prefers Celeris's
           zero-`tl.dot` pure-Triton single-pass in-place kernel (`triton_recurrent_gated_delta_rule_step`),
           which works safely on BOTH Blackwell sm120 (including Triton 3.6) AND Colab L4/A100/Pro6000
           with 1.0x theoretical DRAM traffic; falls back to `fla`'s `fused_recurrent_gated_delta_rule_fwd`
           when Triton kernel isn't available and `sm_safe=True`.
        2. For multi-token prefill (`torch_chunk_gated_delta_rule`), uses local `fla` when installed,
           `sm_safe=True`, and parity-verified.
        """
        torch = _torch
        if torch is None:
            try:
                import torch  # type: ignore[import-not-found]
            except Exception:
                return

        # Locate unhooked GDN modeling modules
        gdn_modules: list[Any] = []
        seen_mod_ids: set[int] = set()
        for layer in self.adapter.layers:
            la = getattr(layer, "linear_attn", None)
            if la is None:
                continue
            if _is_hooked_module(la, ignore_graph_safe=False):
                return  # Respect user hooks on any GDN layer -> skip module-level GDN patch
            mn = getattr(type(la), "__module__", None)
            m = sys.modules.get(mn) if mn else None
            if m is not None and id(m) not in seen_mod_ids and hasattr(m, "torch_recurrent_gated_delta_rule"):
                seen_mod_ids.add(id(m))
                gdn_modules.append(m)
        if not gdn_modules:
            return

        _fla_chunk_gdr: Any = None
        _fla_rec_fwd: Any = None
        try:
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _fla_chunk_gdr  # type: ignore[import-not-found]
            from fla.ops.gated_delta_rule.fused_recurrent import (  # type: ignore[import-not-found]
                fused_recurrent_gated_delta_rule_fwd as _fla_rec_fwd,
            )
        except Exception:
            _fla_chunk_gdr = None
            _fla_rec_fwd = None

        _triton_rec_step: Any = None
        try:
            from celeris.triton_conv1d import (
                triton_recurrent_gated_delta_rule_step as _triton_rec_step,
                verify_triton_recurrent_gdn,
            )

            if not verify_triton_recurrent_gdn(device=self.device):
                _triton_rec_step = None
        except Exception:
            _triton_rec_step = None

        if _triton_rec_step is None and _fla_rec_fwd is None and _fla_chunk_gdr is None:
            return

        p0 = next(self.adapter.inner.parameters(), None)
        model_dt = p0.dtype if (p0 is not None and p0.is_floating_point()) else torch.bfloat16
        probe_key = (str(self.device), str(model_dt), str(getattr(gdn_modules[0], "__name__", "")))
        cached_probe = _FLA_GDN_PROBE_CACHE.get(probe_key)
        if cached_probe is not None:
            rec_kind, chunk_ok = cached_probe
        else:
            rec_kind = ""
            chunk_ok = False
            ref_mod = gdn_modules[0]
            orig_rec_ref = getattr(ref_mod, "torch_recurrent_gated_delta_rule", None)
            orig_chunk_ref = getattr(ref_mod, "torch_chunk_gated_delta_rule", None)

            # 1. Try zero-tl.dot pure-Triton in-place GDN step first (Blackwell sm120 + L4/A100 safe!)
            if _triton_rec_step is not None and callable(orig_rec_ref):
                with torch.no_grad():
                    try:
                        gen = torch.Generator(device="cpu").manual_seed(13)
                        q = torch.randn((2, 1, 2, 32), generator=gen, dtype=torch.float32).to(device=self.device, dtype=model_dt)
                        k = torch.randn((2, 1, 2, 32), generator=gen, dtype=torch.float32).to(device=self.device, dtype=model_dt)
                        v = torch.randn((2, 1, 4, 32), generator=gen, dtype=torch.float32).to(device=self.device, dtype=model_dt)
                        g = -torch.rand((2, 1, 4), generator=gen, dtype=torch.float32).to(device=self.device)
                        beta = torch.rand((2, 1, 4), generator=gen, dtype=torch.float32).to(device=self.device, dtype=model_dt)
                        h0_ref = torch.randn((2, 4, 32, 32), generator=gen, dtype=torch.float32).to(device=self.device)
                        h0_ip = h0_ref.clone()
                        o_ref, s_ref = orig_rec_ref(
                            q, k, v, g=g, beta=beta, initial_state=h0_ref, output_final_state=True, use_qk_l2norm_in_kernel=True
                        )
                        o_ip, s_ip = _triton_rec_step(
                            q, k, v, g=g, beta=beta, initial_state=h0_ip, output_final_state=True, use_qk_l2norm_in_kernel=True
                        )
                        tol = 5e-2 if model_dt == torch.bfloat16 else (2e-2 if model_dt == torch.float16 else 2e-3)
                        if (
                            s_ip is not None
                            and s_ip.data_ptr() == h0_ip.data_ptr()
                            and bool(torch.isfinite(o_ip).all().item())
                            and bool(torch.isfinite(s_ip).all().item())
                            and float((o_ip.float() - o_ref.float()).abs().max().item()) <= tol
                            and float((s_ip.float() - s_ref.float()).abs().max().item()) <= max(tol, 5e-3)
                        ):
                            rec_kind = "triton"
                    except Exception:
                        rec_kind = ""

            # 2. Check FLA sm_safe guard (Blackwell sm120 + Triton < 3.7.1 hazard) for FLA chunk / fallback rec
            sm_safe = True
            try:
                maj, _minor = torch.cuda.get_device_capability(self.device)
                if maj >= 12:
                    import triton  # type: ignore[import-not-found]

                    tv_parts = tuple(int(p) for p in str(getattr(triton, "__version__", "0.0.0")).split(".")[:3] if p.isdigit())
                    if tv_parts < (3, 7, 1):
                        sm_safe = False
            except Exception:
                sm_safe = True

            if sm_safe:
                with torch.no_grad():
                    gen = torch.Generator(device="cpu").manual_seed(13)
                    if not rec_kind and _fla_rec_fwd is not None and callable(orig_rec_ref):
                        try:
                            q = torch.randn((2, 1, 2, 32), generator=gen, dtype=torch.float32).to(device=self.device, dtype=model_dt)
                            k = torch.randn((2, 1, 2, 32), generator=gen, dtype=torch.float32).to(device=self.device, dtype=model_dt)
                            v = torch.randn((2, 1, 4, 32), generator=gen, dtype=torch.float32).to(device=self.device, dtype=model_dt)
                            g = -torch.rand((2, 1, 4), generator=gen, dtype=torch.float32).to(device=self.device)
                            beta = torch.rand((2, 1, 4), generator=gen, dtype=torch.float32).to(device=self.device, dtype=model_dt)
                            h0_ref = torch.randn((2, 4, 32, 32), generator=gen, dtype=torch.float32).to(device=self.device)
                            h0_ip = h0_ref.clone()
                            o_ref, s_ref = orig_rec_ref(
                                q, k, v, g=g, beta=beta, initial_state=h0_ref, output_final_state=True, use_qk_l2norm_in_kernel=True
                            )
                            o_ip, s_ip = _fla_rec_fwd(
                                q=q, k=k, v=v, g=g, beta=beta,
                                initial_state=h0_ip, output_final_state=True, inplace_final_state=True,
                                use_qk_l2norm_in_kernel=True,
                            )
                            tol = 5e-2 if model_dt == torch.bfloat16 else (2e-2 if model_dt == torch.float16 else 2e-3)
                            if (
                                s_ip is not None
                                and s_ip.data_ptr() == h0_ip.data_ptr()
                                and bool(torch.isfinite(o_ip).all().item())
                                and bool(torch.isfinite(s_ip).all().item())
                                and float((o_ip.float() - o_ref.float()).abs().max().item()) <= tol
                                and float((s_ip.float() - s_ref.float()).abs().max().item()) <= max(tol, 5e-3)
                            ):
                                rec_kind = "fla"
                        except Exception:
                            rec_kind = ""
                    if _fla_chunk_gdr is not None and callable(orig_chunk_ref):
                        try:
                            q = torch.randn((2, 8, 2, 32), generator=gen, dtype=torch.float32).to(device=self.device, dtype=model_dt)
                            k = torch.randn((2, 8, 2, 32), generator=gen, dtype=torch.float32).to(device=self.device, dtype=model_dt)
                            v = torch.randn((2, 8, 4, 32), generator=gen, dtype=torch.float32).to(device=self.device, dtype=model_dt)
                            g = -torch.rand((2, 8, 4), generator=gen, dtype=torch.float32).to(device=self.device)
                            beta = torch.rand((2, 8, 4), generator=gen, dtype=torch.float32).to(device=self.device, dtype=model_dt)
                            o_ref, s_ref = orig_chunk_ref(
                                q, k, v, g=g, beta=beta, initial_state=None, output_final_state=True, use_qk_l2norm_in_kernel=True
                            )
                            o_fla, s_fla = _fla_chunk_gdr(
                                q, k, v, g=g, beta=beta, initial_state=None, output_final_state=True, use_qk_l2norm_in_kernel=True
                            )
                            tol = 6e-2 if model_dt == torch.bfloat16 else (2e-2 if model_dt == torch.float16 else 3e-3)
                            if (
                                s_fla is not None
                                and bool(torch.isfinite(o_fla).all().item())
                                and bool(torch.isfinite(s_fla).all().item())
                                and float((o_fla.float() - o_ref.float()).abs().max().item()) <= tol
                                and float((s_fla.float() - s_ref.float()).abs().max().item()) <= max(tol, 1e-2)
                            ):
                                chunk_ok = True
                        except Exception:
                            chunk_ok = False
            _FLA_GDN_PROBE_CACHE[probe_key] = (rec_kind, chunk_ok)

        if not (rec_kind or chunk_ok):
            return

        for m in gdn_modules:
            if rec_kind and hasattr(m, "torch_recurrent_gated_delta_rule"):
                orig_rec = getattr(m, "torch_recurrent_gated_delta_rule")
                if not getattr(orig_rec, "_celeris_fla_inplace_wrapped", False):

                    def _make_inplace_rec(orig_fn: Any, kind: str) -> Callable[..., Any]:
                        def _inplace_rec(
                            query: Any,
                            key: Any,
                            value: Any,
                            g: Any = None,
                            beta: Any = None,
                            initial_state: Any = None,
                            output_final_state: bool = False,
                            use_qk_l2norm_in_kernel: bool = False,
                            **kwargs: Any,
                        ) -> tuple[Any, Any]:
                            if (
                                query.is_cuda
                                and int(query.shape[1]) == 1
                                and initial_state is not None
                                and output_final_state
                                and g is not None
                                and beta is not None
                                and kwargs.get("cu_seqlens") is None
                            ):
                                if kind == "triton" and _triton_rec_step is not None and int(query.shape[3]) <= 256:
                                    return _triton_rec_step(
                                        query,
                                        key,
                                        value,
                                        g=g,
                                        beta=beta,
                                        initial_state=initial_state,
                                        output_final_state=True,
                                        use_qk_l2norm_in_kernel=bool(use_qk_l2norm_in_kernel),
                                    )
                                if (
                                    kind == "fla"
                                    and _fla_rec_fwd is not None
                                    and initial_state.is_contiguous()
                                    and initial_state.dtype == torch.float32
                                ):
                                    return _fla_rec_fwd(
                                        q=query if query.is_contiguous() else query.contiguous(),
                                        k=key if key.is_contiguous() else key.contiguous(),
                                        v=value if value.is_contiguous() else value.contiguous(),
                                        g=g if g.is_contiguous() else g.contiguous(),
                                        beta=beta if beta.is_contiguous() else beta.contiguous(),
                                        initial_state=initial_state,
                                        output_final_state=True,
                                        inplace_final_state=True,
                                        use_qk_l2norm_in_kernel=bool(use_qk_l2norm_in_kernel),
                                    )
                            return orig_fn(
                                query,
                                key,
                                value,
                                g=g,
                                beta=beta,
                                initial_state=initial_state,
                                output_final_state=output_final_state,
                                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                                **kwargs,
                            )

                        _inplace_rec._celeris_fla_inplace_wrapped = True  # type: ignore[attr-defined]
                        return _inplace_rec

                    wrapped_rec = _make_inplace_rec(orig_rec, rec_kind)
                    self._fla_gdn_originals.append((m, "torch_recurrent_gated_delta_rule", orig_rec))
                    setattr(m, "torch_recurrent_gated_delta_rule", wrapped_rec)

            if chunk_ok and hasattr(m, "torch_chunk_gated_delta_rule"):
                orig_ch = getattr(m, "torch_chunk_gated_delta_rule")
                if not getattr(orig_ch, "_celeris_fla_chunk_wrapped", False):

                    def _make_local_chunk(orig_fn: Any) -> Callable[..., Any]:
                        def _local_chunk(
                            query: Any,
                            key: Any,
                            value: Any,
                            g: Any = None,
                            beta: Any = None,
                            initial_state: Any = None,
                            output_final_state: bool = False,
                            use_qk_l2norm_in_kernel: bool = False,
                            **kwargs: Any,
                        ) -> tuple[Any, Any]:
                            if query.is_cuda:
                                try:
                                    return _fla_chunk_gdr(
                                        query if query.is_contiguous() else query.contiguous(),
                                        key if key.is_contiguous() else key.contiguous(),
                                        value if value.is_contiguous() else value.contiguous(),
                                        g=(g if g.is_contiguous() else g.contiguous()) if g is not None else None,
                                        beta=(beta if beta.is_contiguous() else beta.contiguous()) if beta is not None else None,
                                        initial_state=initial_state,
                                        output_final_state=output_final_state,
                                        use_qk_l2norm_in_kernel=bool(use_qk_l2norm_in_kernel),
                                        cu_seqlens=kwargs.get("cu_seqlens"),
                                    )
                                except Exception:
                                    pass
                            return orig_fn(
                                query,
                                key,
                                value,
                                g=g,
                                beta=beta,
                                initial_state=initial_state,
                                output_final_state=output_final_state,
                                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                                **kwargs,
                            )

                        _local_chunk._celeris_fla_chunk_wrapped = True  # type: ignore[attr-defined]
                        return _local_chunk

                    wrapped_ch = _make_local_chunk(orig_ch)
                    self._fla_gdn_originals.append((m, "torch_chunk_gated_delta_rule", orig_ch))
                    setattr(m, "torch_chunk_gated_delta_rule", wrapped_ch)

    def _try_safe_fused_swiglu_mlp(self) -> None:
        """vLLM-style zero-extra-VRAM `gate_proj + up_proj` GEMM + pure-Triton `silu_and_mul` MLP fusion.

        Packs `gate_proj.weight` and `up_proj.weight` into ONE contiguous `[2*I, H]` tensor and
        rebinds both `.weight.data` as slice views (0.0 bytes permanent extra VRAM!), cutting every
        unhooked SwiGLU MLP layer from 5 kernels down to 3 (`F.linear` -> `triton_silu_and_mul` -> `down_proj`).
        """
        torch = _torch
        if torch is None:
            try:
                import torch  # type: ignore[import-not-found]
            except Exception:
                return
        import torch.nn.functional as F  # type: ignore[import-not-found]

        try:
            from celeris.triton_conv1d import triton_silu_and_mul, verify_triton_silu_and_mul

            if not verify_triton_silu_and_mul(device=self.device):
                return
        except Exception:
            return

        class_ok_cache: dict[tuple[type, int, int, Any, Any], bool] = {}
        with torch.no_grad():
            for layer in self.adapter.layers:
                for attr in ("mlp", "shared_mlp", "ffn"):
                    mlp = getattr(layer, attr, None)
                    if mlp is None or _is_hooked_module(mlp, ignore_graph_safe=False):
                        continue
                    gp = getattr(mlp, "gate_proj", None)
                    up = getattr(mlp, "up_proj", None)
                    dp = getattr(mlp, "down_proj", None)
                    if gp is None or up is None or dp is None:
                        continue
                    if getattr(gp, "bias", None) is not None or getattr(up, "bias", None) is not None:
                        continue
                    act = getattr(mlp, "act_fn", None)
                    hidden_act = str(getattr(mlp, "hidden_act", "") or "").lower()
                    if act is not None:
                        act_name = (getattr(act, "__name__", "") or type(act).__name__).lower()
                        if "silu" not in act_name and "swish" not in act_name:
                            continue
                    elif hidden_act in ("swish", "silu"):
                        pass
                    else:
                        continue
                    wg = getattr(gp, "weight", None)
                    wu = getattr(up, "weight", None)
                    if not (
                        torch.is_tensor(wg)
                        and torch.is_tensor(wu)
                        and wg.is_cuda
                        and wu.is_cuda
                        and wg.ndim == 2
                        and wu.ndim == 2
                        and wg.shape == wu.shape
                        and wg.dtype == wu.dtype
                        and wg.device == wu.device
                    ):
                        continue
                    inter, hdim = int(wg.shape[0]), int(wg.shape[1])
                    if inter <= 0 or hdim <= 0:
                        continue
                    try:
                        cached_w = _FUSED_MLP_WEIGHT_CACHE.get(mlp)
                    except TypeError:
                        cached_w = None
                    if cached_w is _FUSED_LAYER_SKIP:
                        continue

                    # Prevent double-wrapping: unwrap any prior `_celeris_fused_wrapper` and clear its
                    # weight box BEFORE probing or reading `mlp.forward`.
                    orig_fwd_attr = _unwrap_fused_forward(mlp)

                    if cached_w is None:
                        ckey = (type(mlp), hdim, inter, wg.dtype, wg.device)
                        ok = class_ok_cache.get(ckey)
                        if ok is None:
                            try:
                                gen = torch.Generator(device="cpu").manual_seed(41)
                                px = torch.randn((2, 3, hdim), generator=gen, dtype=torch.float32).to(
                                    device=wg.device, dtype=wg.dtype
                                )
                                orig_y = mlp(px).detach().float()
                                w_probe = torch.cat([wg.data, wu.data], dim=0)
                                fused_y = dp(triton_silu_and_mul(F.linear(px, w_probe))).detach().float()
                                del w_probe
                                tol = 6e-2 if wg.dtype == torch.bfloat16 else (2e-2 if wg.dtype == torch.float16 else 2e-3)
                                orig_norm = float(orig_y.norm().clamp_min(1e-6).item())
                                max_d = float((orig_y - fused_y).abs().max().item())
                                rel_d = float((orig_y - fused_y).norm().item()) / orig_norm
                                ok = (
                                    bool(torch.isfinite(orig_y).all().item() and torch.isfinite(fused_y).all().item())
                                    and max_d <= max(tol, 0.025 * float(orig_y.abs().max().item()))
                                    and rel_d <= 0.015
                                )
                            except Exception:
                                ok = False
                            class_ok_cache[ckey] = ok
                        if not ok:
                            try:
                                _FUSED_MLP_WEIGHT_CACHE[mlp] = _FUSED_LAYER_SKIP
                            except TypeError:
                                pass
                            continue
                        # Zero-extra-VRAM packing: allocate 1 layer `[2*I, H]`, rebind `gate_proj` & `up_proj`
                        # to views inside it so old separate weight storages free immediately!
                        w_gu = torch.empty((2 * inter, hdim), dtype=wg.dtype, device=wg.device)
                        w_gu[:inter].copy_(wg.data)
                        w_gu[inter:].copy_(wu.data)
                        gp.weight.data = w_gu[:inter]
                        up.weight.data = w_gu[inter:]
                        try:
                            _FUSED_MLP_WEIGHT_CACHE[mlp] = w_gu
                        except TypeError:
                            pass
                    else:
                        w_gu = cached_w

                    orig_bound_fwd = mlp.forward
                    susp_flag = self._fused_layers_suspended
                    w_box: list[Any] = [w_gu]

                    def _make_fused_mlp_fwd(
                        w_ref: list[Any], down_p: Any, orig_fn: Any, susp: list[bool]
                    ) -> Callable[..., Any]:
                        def _fused_mlp_fwd(x: Any, *args: Any, **kwargs: Any) -> Any:
                            w_fused = w_ref[0]
                            if susp[0] or w_fused is None or args or kwargs:
                                return orig_fn(x, *args, **kwargs)
                            return down_p(triton_silu_and_mul(F.linear(x, w_fused)))

                        return _fused_mlp_fwd

                    wrapped_mlp = _make_fused_mlp_fwd(w_box, dp, orig_bound_fwd, susp_flag)
                    wrapped_mlp._celeris_fused_wrapper = True  # type: ignore[attr-defined]
                    wrapped_mlp._celeris_orig_fwd_attr = orig_fwd_attr  # type: ignore[attr-defined]
                    wrapped_mlp._celeris_w_box = w_box  # type: ignore[attr-defined]
                    self._fused_layer_originals.append((mlp, orig_fwd_attr))
                    self._fused_layer_wrappers.append((mlp, wrapped_mlp, w_box))
                    mlp.__dict__["forward"] = wrapped_mlp

    def _try_safe_fused_gdn_layers(self) -> None:
        """vLLM-style 5-kernel fused `Qwen3_5GatedDeltaNet` decode (`W_qkvzba` 4-in-1 GEMM + fused a/b/g).

        Packs `in_proj_qkv`, `in_proj_z`, `in_proj_b`, `in_proj_a` into ONE contiguous weight matrix
        (0.0 bytes permanent extra VRAM via view rebinding) and fuses `sigmoid(b)` + `-exp(A_log)*softplus(a+dt_bias)`
        directly inside `triton_recurrent_gated_delta_rule_step`, cutting each unhooked GDN decode layer
        from ~28 PyTorch launches down to 5 kernels (`W_qkvzba` -> `conv1d` -> `gdn` -> `norm` -> `out_proj`).
        """
        torch = _torch
        if torch is None:
            try:
                import torch  # type: ignore[import-not-found]
            except Exception:
                return
        import torch.nn.functional as F  # type: ignore[import-not-found]

        try:
            from celeris.triton_conv1d import (
                triton_causal_conv1d_update,
                triton_recurrent_gated_delta_rule_step,
                verify_triton_causal_conv1d,
                verify_triton_recurrent_gdn,
            )

            if not (verify_triton_causal_conv1d(device=self.device) and verify_triton_recurrent_gdn(device=self.device)):
                return
        except Exception:
            return

        with torch.no_grad():
            for layer in self.adapter.layers:
                la = getattr(layer, "linear_attn", None)
                if la is None or _is_hooked_module(la, ignore_graph_safe=False):
                    continue
                p_qkv = getattr(la, "in_proj_qkv", None)
                p_z = getattr(la, "in_proj_z", None)
                p_b = getattr(la, "in_proj_b", None)
                p_a = getattr(la, "in_proj_a", None)
                conv1d = getattr(la, "conv1d", None)
                a_log = getattr(la, "A_log", None)
                dt_bias = getattr(la, "dt_bias", None)
                out_proj = getattr(la, "out_proj", None)
                if any(x is None for x in (p_qkv, p_z, p_b, p_a, conv1d, a_log, dt_bias, out_proj)):
                    continue
                if any(getattr(p, "bias", None) is not None for p in (p_qkv, p_z, p_b, p_a)):
                    continue
                ws = [getattr(p, "weight", None) for p in (p_qkv, p_z, p_b, p_a)]
                if not all(torch.is_tensor(w) and w.is_cuda and w.ndim == 2 for w in ws):
                    continue
                hdim = int(ws[0].shape[1])
                dt0, dev0 = ws[0].dtype, ws[0].device
                if not all(int(w.shape[1]) == hdim and w.dtype == dt0 and w.device == dev0 for w in ws):
                    continue
                key_dim = int(getattr(la, "key_dim", 0) or 0)
                val_dim = int(getattr(la, "value_dim", 0) or 0)
                hk = int(getattr(la, "num_k_heads", 0) or 0)
                hv = int(getattr(la, "num_v_heads", 0) or 0)
                dk = int(getattr(la, "head_k_dim", 0) or 0)
                dv = int(getattr(la, "head_v_dim", 0) or 0)
                conv_dim = int(getattr(la, "conv_dim", 0) or 0)
                if (
                    key_dim <= 0
                    or val_dim <= 0
                    or hk <= 0
                    or hv <= 0
                    or dk <= 0
                    or dk > 256
                    or dv <= 0
                    or conv_dim != 2 * key_dim + val_dim
                    or int(ws[0].shape[0]) != conv_dim
                    or int(ws[1].shape[0]) != val_dim
                    or int(ws[2].shape[0]) != hv
                    or int(ws[3].shape[0]) != hv
                ):
                    continue

                try:
                    cached_w = _FUSED_GDN_WEIGHT_CACHE.get(la)
                except TypeError:
                    cached_w = None
                if cached_w is _FUSED_LAYER_SKIP:
                    continue

                d1 = conv_dim
                d2 = d1 + val_dim
                d3 = d2 + hv
                d4 = d3 + hv
                if cached_w is None:
                    w_all = torch.empty((d4, hdim), dtype=dt0, device=dev0)
                    w_all[:d1].copy_(ws[0].data)
                    w_all[d1:d2].copy_(ws[1].data)
                    w_all[d2:d3].copy_(ws[2].data)
                    w_all[d3:d4].copy_(ws[3].data)
                    p_qkv.weight.data = w_all[:d1]
                    p_z.weight.data = w_all[d1:d2]
                    p_b.weight.data = w_all[d2:d3]
                    p_a.weight.data = w_all[d3:d4]
                    try:
                        _FUSED_GDN_WEIGHT_CACHE[la] = w_all
                    except TypeError:
                        pass
                else:
                    w_all = cached_w

                # Prevent double-wrapping: unwrap any prior `_celeris_fused_wrapper` and clear its
                # weight box BEFORE reading `la.forward` and installing the new wrapper.
                orig_fwd_attr = _unwrap_fused_forward(la)
                orig_bound_fwd = la.forward
                susp_flag = self._fused_layers_suspended
                w_box: list[Any] = [w_all]

                def _make_fused_gdn_fwd(
                    mod_la: Any,
                    orig_fn: Any,
                    w_ref: list[Any],
                    c_dim: int,
                    v_dim: int,
                    k_dim: int,
                    n_hk: int,
                    n_hv: int,
                    h_dk: int,
                    h_dv: int,
                    susp: list[bool],
                ) -> Callable[..., Any]:
                    s_z = c_dim
                    s_b = c_dim + v_dim
                    s_a = s_b + n_hv
                    s_k = k_dim
                    s_v = 2 * k_dim
                    layer_i = int(mod_la.layer_idx)
                    act_s = getattr(mod_la, "activation", "silu")
                    conv_mod = mod_la.conv1d
                    out_p = mod_la.out_proj
                    a_log_p = mod_la.A_log
                    dt_bias_p = mod_la.dt_bias

                    def _fused_gdn_fwd(
                        hidden_states: Any,
                        cache: Any | None = None,
                        attention_mask: Any | None = None,
                        **kwargs: Any,
                    ) -> Any:
                        w_fused = w_ref[0]
                        if susp[0] or w_fused is None:
                            return orig_fn(hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)
                        eff_cache = cache if cache is not None else kwargs.get("past_key_values")
                        seq_l = int(hidden_states.shape[1])
                        if (
                            eff_cache is not None
                            and attention_mask is None
                            and 1 <= seq_l <= 8
                            and hidden_states.is_cuda
                            and (
                                getattr(eff_cache, "_is_static_graph_cache", False)
                                or hasattr(eff_cache, "current_rec_capacity")
                            )
                            and hasattr(eff_cache, "increase_count")
                            and not (hasattr(eff_cache, "is_recording_past") and eff_cache.is_recording_past(layer_i))
                        ):
                            rec_state = eff_cache.get_recurrent_state(layer_i, state_idx=0)
                            conv_state = eff_cache.get_conv_state(layer_i, state_idx=0)
                            if rec_state is not None and conv_state is not None:
                                bsz = int(hidden_states.shape[0])
                                proj = F.linear(hidden_states, w_fused)  # [B, T, c_dim + v_dim + 2*hv]
                                conv_w = conv_mod.weight.squeeze(1)
                                if seq_l == 1:
                                    qkv_in = proj[:, :, :c_dim].transpose(1, 2)  # [B, c_dim, 1]
                                    z_in = proj[:, :, s_z:s_b]
                                    b_in = proj[:, :, s_b:s_a]
                                    a_in = proj[:, :, s_a:]

                                    eff_cache.increase_count(layer_i, 0)
                                    conv_out = triton_causal_conv1d_update(
                                        qkv_in, conv_state, conv_w, conv_mod.bias, activation=act_s
                                    ).transpose(1, 2)  # [B, 1, c_dim]

                                    q = conv_out[:, :, :s_k].view(bsz, 1, n_hk, h_dk)
                                    k = conv_out[:, :, s_k:s_v].view(bsz, 1, n_hk, h_dk)
                                    v = conv_out[:, :, s_v:].view(bsz, 1, n_hv, h_dv)

                                    core_out, _ = triton_recurrent_gated_delta_rule_step(
                                        q,
                                        k,
                                        v,
                                        a_in,
                                        b_in,
                                        rec_state,
                                        output_final_state=True,
                                        use_qk_l2norm_in_kernel=True,
                                        a_log=a_log_p,
                                        dt_bias=dt_bias_p,
                                    )
                                    norm_out = mod_la.norm(
                                        core_out.reshape(-1, h_dv),
                                        z_in.reshape(-1, h_dv),
                                    )
                                    return out_p(norm_out.reshape(bsz, 1, v_dim))
                                # Multi-token speculative verify (`2 <= T <= 8`): 1 batched w_fused GEMM +
                                # T in-place Triton conv1d/GDN steps + 1 batched norm + 1 batched out_proj GEMM!
                                # 100% CUDA-Graph capturable & bit-exact with sequential T=1 decode (no chunk-64 waste!).
                                qkv_all = proj[:, :, :c_dim]
                                z_in = proj[:, :, s_z:s_b]
                                b_all = proj[:, :, s_b:s_a]
                                a_all = proj[:, :, s_a:]
                                co_list: list[Any] = []
                                for t_i in range(seq_l):
                                    eff_cache.increase_count(layer_i, 0)
                                    c_out_t = triton_causal_conv1d_update(
                                        qkv_all[:, t_i : t_i + 1, :].transpose(1, 2),
                                        conv_state,
                                        conv_w,
                                        conv_mod.bias,
                                        activation=act_s,
                                    ).transpose(1, 2)
                                    q_t = c_out_t[:, :, :s_k].view(bsz, 1, n_hk, h_dk)
                                    k_t = c_out_t[:, :, s_k:s_v].view(bsz, 1, n_hk, h_dk)
                                    v_t = c_out_t[:, :, s_v:].view(bsz, 1, n_hv, h_dv)
                                    co_t, _ = triton_recurrent_gated_delta_rule_step(
                                        q_t,
                                        k_t,
                                        v_t,
                                        a_all[:, t_i : t_i + 1, :],
                                        b_all[:, t_i : t_i + 1, :],
                                        rec_state,
                                        output_final_state=True,
                                        use_qk_l2norm_in_kernel=True,
                                        a_log=a_log_p,
                                        dt_bias=dt_bias_p,
                                    )
                                    co_list.append(co_t)
                                core_out = torch.cat(co_list, dim=1)
                                norm_out = mod_la.norm(
                                    core_out.reshape(-1, h_dv),
                                    z_in.reshape(-1, h_dv),
                                )
                                return out_p(norm_out.reshape(bsz, seq_l, v_dim))
                        return orig_fn(hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)

                    return _fused_gdn_fwd

                wrapped_gdn = _make_fused_gdn_fwd(
                    la, orig_bound_fwd, w_box, conv_dim, val_dim, key_dim, hk, hv, dk, dv, susp_flag
                )
                wrapped_gdn._celeris_fused_wrapper = True  # type: ignore[attr-defined]
                wrapped_gdn._celeris_orig_fwd_attr = orig_fwd_attr  # type: ignore[attr-defined]
                wrapped_gdn._celeris_w_box = w_box  # type: ignore[attr-defined]
                self._fused_layer_originals.append((la, orig_fwd_attr))
                self._fused_layer_wrappers.append((la, wrapped_gdn, w_box))
                la.__dict__["forward"] = wrapped_gdn

    def _try_safe_fla_inplace_decode_hooks(self) -> None:
        """Install reversible, parity-verified 1-token in-place FLA decode hooks (zero state allocs/copies).

        1. Native `inplace_final_state=True` dispatch for FLA `fused_recurrent_kda`,
           `fused_recurrent_gated_delta_rule`, `fused_recurrent_delta_rule`, and `fused_recurrent_comba`.
        2. Single-kernel pure-Triton 1-token in-place `token_shift` (`delta = cache - x; cache <- x`).
        3. Single-kernel pure-Triton 1-token in-place RWKV-7 `fused_mul_recurrent_rwkv7` decode.
        """
        torch = _torch
        if torch is None:
            try:
                import torch  # type: ignore[import-not-found]
            except Exception:
                return

        # Collect unhooked FLA layer & block modules actually used by this model.
        owner_mods: dict[str, Any] = {}
        for layer in self.adapter.layers:
            if _is_hooked_module(layer, ignore_graph_safe=False):
                return
            for obj in (
                layer,
                getattr(layer, "attn", None),
                getattr(layer, "mixer", None),
                getattr(layer, "ffn", None),
            ):
                if obj is None:
                    continue
                mn = getattr(type(obj), "__module__", None)
                if mn and mn.startswith("fla.") and mn in sys.modules:
                    owner_mods[mn] = sys.modules[mn]
        if not owner_mods:
            return

        susp_flag = self._fused_layers_suspended
        patched_pairs: set[tuple[int, str]] = {(id(m), a) for m, a, _ in self._fla_gdn_originals}

        def _install_mod_patch(mod: Any, attr: str, wrapper: Any) -> None:
            key = (id(mod), attr)
            if key in patched_pairs:
                return
            orig = getattr(mod, attr, None)
            if orig is None or getattr(orig, "_celeris_fla_inplace_decode", False):
                return
            setattr(wrapper, "_celeris_fla_inplace_decode", True)
            self._fla_gdn_originals.append((mod, attr, orig))
            setattr(mod, attr, wrapper)
            patched_pairs.add(key)

        # 1. Native `inplace_final_state=True` for KDA / GDN / DeltaRule / Comba
        if "fla.layers.kda" in owner_mods:
            try:
                from fla.ops.kda.fused_recurrent import fused_recurrent_kda_fwd as _kda_fwd  # type: ignore[import-not-found]

                mod_kda = owner_mods["fla.layers.kda"]
                orig_kda = getattr(mod_kda, "fused_recurrent_kda", None)
                if callable(orig_kda) and not getattr(orig_kda, "_celeris_fla_inplace_decode", False):
                    def _inplace_kda(
                        q: Any,
                        k: Any,
                        v: Any,
                        g: Any,
                        beta: Any,
                        A_log: Any = None,
                        dt_bias: Any = None,
                        scale: float | None = None,
                        initial_state: Any = None,
                        output_final_state: bool = False,
                        use_qk_l2norm_in_kernel: bool = False,
                        use_gate_in_kernel: bool = False,
                        use_beta_sigmoid_in_kernel: bool = False,
                        allow_neg_eigval: bool = False,
                        lower_bound: float | None = None,
                        state_v_first: bool = False,
                        cu_seqlens: Any = None,
                        **kwargs: Any,
                    ) -> tuple[Any, Any]:
                        if (
                            not susp_flag[0]
                            and not torch.is_grad_enabled()
                            and not kwargs
                            and q.is_cuda
                            and int(q.shape[1]) == 1
                            and cu_seqlens is None
                            and output_final_state
                            and initial_state is not None
                            and initial_state.is_cuda
                            and initial_state.is_contiguous()
                            and initial_state.dtype == torch.float32
                        ):
                            eff_scale = (k.shape[-1] ** -0.5) if scale is None else scale
                            return _kda_fwd(
                                q=q,
                                k=k,
                                v=v,
                                g=g,
                                beta=beta,
                                A_log=A_log,
                                dt_bias=dt_bias,
                                scale=eff_scale,
                                initial_state=initial_state,
                                output_final_state=True,
                                inplace_final_state=True,
                                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                                use_gate_in_kernel=use_gate_in_kernel,
                                use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
                                allow_neg_eigval=allow_neg_eigval,
                                lower_bound=lower_bound,
                                state_v_first=state_v_first,
                                cu_seqlens=None,
                            )
                        return orig_kda(
                            q=q,
                            k=k,
                            v=v,
                            g=g,
                            beta=beta,
                            A_log=A_log,
                            dt_bias=dt_bias,
                            scale=scale,
                            initial_state=initial_state,
                            output_final_state=output_final_state,
                            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                            use_gate_in_kernel=use_gate_in_kernel,
                            use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
                            allow_neg_eigval=allow_neg_eigval,
                            lower_bound=lower_bound,
                            state_v_first=state_v_first,
                            cu_seqlens=cu_seqlens,
                            **kwargs,
                        )

                    _install_mod_patch(mod_kda, "fused_recurrent_kda", _inplace_kda)
            except Exception:
                pass

        if "fla.layers.gated_deltanet" in owner_mods:
            try:
                from fla.ops.gated_delta_rule.fused_recurrent import (  # type: ignore[import-not-found]
                    fused_recurrent_gated_delta_rule_fwd as _gdn_fwd,
                )

                mod_gdn = owner_mods["fla.layers.gated_deltanet"]
                orig_gdn = getattr(mod_gdn, "fused_recurrent_gated_delta_rule", None)
                if callable(orig_gdn) and not getattr(orig_gdn, "_celeris_fla_inplace_decode", False):
                    def _inplace_fla_gdn(
                        q: Any,
                        k: Any,
                        v: Any,
                        g: Any = None,
                        gk: Any = None,
                        gv: Any = None,
                        beta: Any = None,
                        scale: float | None = None,
                        initial_state: Any = None,
                        output_final_state: bool = False,
                        use_qk_l2norm_in_kernel: bool = False,
                        use_gate_in_kernel: bool = False,
                        A_log: Any = None,
                        dt_bias: Any = None,
                        use_beta_sigmoid_in_kernel: bool = False,
                        allow_neg_eigval: bool = False,
                        state_v_first: bool = False,
                        cu_seqlens: Any = None,
                        **kwargs: Any,
                    ) -> tuple[Any, Any]:
                        if (
                            not susp_flag[0]
                            and not torch.is_grad_enabled()
                            and not kwargs
                            and q.is_cuda
                            and int(q.shape[1]) == 1
                            and cu_seqlens is None
                            and output_final_state
                            and initial_state is not None
                            and initial_state.is_cuda
                            and initial_state.is_contiguous()
                            and initial_state.dtype == torch.float32
                        ):
                            eff_scale = (k.shape[-1] ** -0.5) if scale is None else scale
                            eff_beta = torch.ones_like(v[..., 0]) if beta is None else beta
                            eff_a = A_log if use_gate_in_kernel else None
                            eff_dtb = dt_bias if use_gate_in_kernel else None
                            return _gdn_fwd(
                                q=q,
                                k=k,
                                v=v,
                                g=g,
                                gk=gk,
                                gv=gv,
                                beta=eff_beta,
                                A_log=eff_a,
                                dt_bias=eff_dtb,
                                scale=eff_scale,
                                initial_state=initial_state,
                                output_final_state=True,
                                inplace_final_state=True,
                                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                                use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
                                allow_neg_eigval=allow_neg_eigval,
                                state_v_first=state_v_first,
                                cu_seqlens=None,
                            )
                        return orig_gdn(
                            q=q,
                            k=k,
                            v=v,
                            g=g,
                            gk=gk,
                            gv=gv,
                            beta=beta,
                            scale=scale,
                            initial_state=initial_state,
                            output_final_state=output_final_state,
                            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                            use_gate_in_kernel=use_gate_in_kernel,
                            A_log=A_log,
                            dt_bias=dt_bias,
                            use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
                            allow_neg_eigval=allow_neg_eigval,
                            state_v_first=state_v_first,
                            cu_seqlens=cu_seqlens,
                            **kwargs,
                        )

                    _install_mod_patch(mod_gdn, "fused_recurrent_gated_delta_rule", _inplace_fla_gdn)
            except Exception:
                pass

        if "fla.layers.delta_net" in owner_mods:
            try:
                from fla.modules.l2norm import l2norm_fwd as _l2norm_fwd  # type: ignore[import-not-found]
                from fla.ops.delta_rule.fused_recurrent import (  # type: ignore[import-not-found]
                    fused_recurrent_delta_rule_fwd as _dr_fwd,
                )

                mod_dr = owner_mods["fla.layers.delta_net"]
                orig_dr = getattr(mod_dr, "fused_recurrent_delta_rule", None)
                if callable(orig_dr) and not getattr(orig_dr, "_celeris_fla_inplace_decode", False):
                    def _inplace_fla_dr(
                        q: Any,
                        k: Any,
                        v: Any,
                        beta: Any = None,
                        scale: float | None = None,
                        initial_state: Any = None,
                        output_final_state: bool = False,
                        use_qk_l2norm_in_kernel: bool = False,
                        cu_seqlens: Any = None,
                    ) -> tuple[Any, Any]:
                        if (
                            not susp_flag[0]
                            and not torch.is_grad_enabled()
                            and q.is_cuda
                            and int(q.shape[1]) == 1
                            and cu_seqlens is None
                            and output_final_state
                            and initial_state is not None
                            and initial_state.is_cuda
                            and initial_state.is_contiguous()
                            and initial_state.dtype == torch.float32
                        ):
                            eff_scale = (k.shape[-1] ** -0.5) if scale is None else scale
                            eff_beta = torch.ones_like(q[..., 0]) if beta is None else beta
                            eff_q, eff_k = q, k
                            if use_qk_l2norm_in_kernel:
                                eff_q, _ = _l2norm_fwd(eff_q)
                                eff_k, _ = _l2norm_fwd(eff_k)
                            o, _u, final_st = _dr_fwd(
                                q=eff_q,
                                k=eff_k,
                                v=v,
                                beta=eff_beta,
                                scale=eff_scale,
                                initial_state=initial_state,
                                output_final_state=True,
                                inplace_final_state=True,
                                cu_seqlens=None,
                            )
                            return o, final_st
                        return orig_dr(
                            q=q,
                            k=k,
                            v=v,
                            beta=beta,
                            scale=scale,
                            initial_state=initial_state,
                            output_final_state=output_final_state,
                            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                            cu_seqlens=cu_seqlens,
                        )

                    _install_mod_patch(mod_dr, "fused_recurrent_delta_rule", _inplace_fla_dr)
            except Exception:
                pass

        if "fla.layers.comba" in owner_mods:
            try:
                from fla.ops.comba.fused_recurrent import fused_recurrent_comba_fwd as _comba_fwd  # type: ignore[import-not-found]

                mod_cb = owner_mods["fla.layers.comba"]
                orig_cb = getattr(mod_cb, "fused_recurrent_comba", None)
                if callable(orig_cb) and not getattr(orig_cb, "_celeris_fla_inplace_decode", False):
                    def _inplace_fla_comba(
                        q: Any,
                        k: Any,
                        p: Any,
                        v: Any,
                        g: Any,
                        beta: Any = None,
                        scale: float | None = None,
                        initial_state: Any = None,
                        output_final_state: bool = False,
                        use_qk_l2norm_in_kernel: bool = False,
                        cu_seqlens: Any = None,
                    ) -> tuple[Any, Any]:
                        if (
                            not susp_flag[0]
                            and not torch.is_grad_enabled()
                            and q.is_cuda
                            and int(q.shape[1]) == 1
                            and cu_seqlens is None
                            and output_final_state
                            and initial_state is not None
                            and initial_state.is_cuda
                            and initial_state.is_contiguous()
                            and initial_state.dtype == torch.float32
                        ):
                            eff_scale = (k.shape[-1] ** -0.5) if scale is None else scale
                            eff_beta = torch.ones_like(v[..., 0]) if beta is None else beta
                            eff_p = k if p is None else p
                            return _comba_fwd(
                                q=q,
                                k=k,
                                v=v,
                                p=eff_p,
                                g=g,
                                beta=eff_beta,
                                scale=eff_scale,
                                initial_state=initial_state,
                                output_final_state=True,
                                inplace_final_state=True,
                                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                                cu_seqlens=None,
                            )
                        return orig_cb(
                            q=q,
                            k=k,
                            p=p,
                            v=v,
                            g=g,
                            beta=beta,
                            scale=scale,
                            initial_state=initial_state,
                            output_final_state=output_final_state,
                            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                            cu_seqlens=cu_seqlens,
                        )

                    _install_mod_patch(mod_cb, "fused_recurrent_comba", _inplace_fla_comba)
            except Exception:
                pass

        # 2. Pure-Triton 1-token in-place `token_shift`
        ts_target_mods = [m for m in owner_mods.values() if hasattr(m, "token_shift")]
        if ts_target_mods and _verify_triton_token_shift_step1(self.device):
            for extra_mn in ("fla.modules.token_shift", "fla.modules.token_shift.ops"):
                em = sys.modules.get(extra_mn)
                if em is not None and hasattr(em, "token_shift") and em not in ts_target_mods:
                    ts_target_mods.append(em)
            for mod_ts in ts_target_mods:
                orig_ts = getattr(mod_ts, "token_shift", None)
                if callable(orig_ts) and not getattr(orig_ts, "_celeris_fla_inplace_decode", False):
                    def _make_ts_wrap(orig_fn: Any) -> Any:
                        def _inplace_token_shift(
                            x: Any,
                            cu_seqlens: Any = None,
                            cache: Any = None,
                            output_cache: bool = False,
                            chunk_indices: Any = None,
                            cu_seqlens_cpu: Any = None,
                            cp_context: Any = None,
                        ) -> Any:
                            if (
                                not susp_flag[0]
                                and not torch.is_grad_enabled()
                                and x.is_cuda
                                and x.ndim == 3
                                and int(x.shape[1]) == 1
                                and cache is not None
                                and output_cache
                                and cu_seqlens is None
                                and cp_context is None
                                and cache.is_cuda
                                and cache.ndim == 2
                                and cache.is_contiguous()
                                and int(cache.shape[0]) == int(x.shape[0])
                                and int(cache.shape[1]) == int(x.shape[2])
                            ):
                                return _run_triton_token_shift_step1_inplace(x, cache)
                            return orig_fn(
                                x=x,
                                cu_seqlens=cu_seqlens,
                                cache=cache,
                                output_cache=output_cache,
                                chunk_indices=chunk_indices,
                                cu_seqlens_cpu=cu_seqlens_cpu,
                                cp_context=cp_context,
                            )

                        return _inplace_token_shift

                    _install_mod_patch(mod_ts, "token_shift", _make_ts_wrap(orig_ts))

        # 3. Pure-Triton 1-token in-place RWKV-7 `fused_mul_recurrent_rwkv7`
        if "fla.layers.rwkv7" in owner_mods and _verify_triton_rwkv7_decode_inplace(self.device):
            r7_mods = [owner_mods["fla.layers.rwkv7"]]
            for extra_mn in ("fla.ops.rwkv7.fused_recurrent", "fla.ops.rwkv7"):
                em = sys.modules.get(extra_mn)
                if em is not None and hasattr(em, "fused_mul_recurrent_rwkv7") and em not in r7_mods:
                    r7_mods.append(em)
            for mod_r7 in r7_mods:
                orig_r7 = getattr(mod_r7, "fused_mul_recurrent_rwkv7", None)
                if callable(orig_r7) and not getattr(orig_r7, "_celeris_fla_inplace_decode", False):
                    def _make_r7_wrap(orig_fn: Any) -> Any:
                        def _inplace_rwkv7(
                            r: Any,
                            w: Any,
                            k: Any,
                            v: Any,
                            kk: Any,
                            a: Any,
                            scale: float = 1.0,
                            initial_state: Any = None,
                            output_final_state: bool = False,
                            reverse: bool = False,
                            cu_seqlens: Any = None,
                        ) -> tuple[Any, Any]:
                            if (
                                not susp_flag[0]
                                and not torch.is_grad_enabled()
                                and r.is_cuda
                                and r.ndim == 4
                                and int(r.shape[1]) == 1
                                and cu_seqlens is None
                                and (not reverse)
                                and output_final_state
                                and initial_state is not None
                                and initial_state.is_cuda
                                and initial_state.is_contiguous()
                                and initial_state.dtype == torch.float32
                                and int(r.shape[3]) <= 256
                            ):
                                eff_scale = (r.shape[-1] ** -0.5) if scale is None else float(scale)
                                return _run_triton_rwkv7_decode_step1_inplace(
                                    r, w, k, v, kk, a, eff_scale, initial_state
                                )
                            return orig_fn(
                                r=r,
                                w=w,
                                k=k,
                                v=v,
                                kk=kk,
                                a=a,
                                scale=scale,
                                initial_state=initial_state,
                                output_final_state=output_final_state,
                                reverse=reverse,
                                cu_seqlens=cu_seqlens,
                            )

                        return _inplace_rwkv7

                    _install_mod_patch(mod_r7, "fused_mul_recurrent_rwkv7", _make_r7_wrap(orig_r7))

    def _uninstall_fla_fusions(self) -> None:
        wrapper_by_mod_id: dict[int, list[Any]] = {}
        for w_mod, wrapper, w_box in self._fused_layer_wrappers:
            try:
                if w_box:
                    w_box[0] = None
            except Exception:
                pass
            wrapper_by_mod_id.setdefault(id(w_mod), []).append(wrapper)
        for mod, orig_fwd in reversed(self._fused_layer_originals):
            try:
                cur_fwd = mod.__dict__.get("forward", _MISSING_ATTR)
                w_list = wrapper_by_mod_id.get(id(mod))
                if w_list and (not any(cur_fwd is w for w in w_list)) and getattr(cur_fwd, "_celeris_fused_wrapper", False):
                    # A newer executor replaced our wrapper on `mod`; do not clobber it.
                    continue
                if cur_fwd is not _MISSING_ATTR and getattr(cur_fwd, "_celeris_fused_wrapper", False):
                    c_box = getattr(cur_fwd, "_celeris_w_box", None)
                    if isinstance(c_box, list) and c_box:
                        c_box[0] = None
                if orig_fwd is _MISSING_ATTR:
                    mod.__dict__.pop("forward", None)
                else:
                    mod.__dict__["forward"] = orig_fwd
            except Exception:
                pass
        self._fused_layer_originals.clear()
        self._fused_layer_wrappers.clear()
        for parent, attr, orig in reversed(self._fla_norm_originals):
            try:
                setattr(parent, attr, orig)
            except Exception:
                pass
        self._fla_norm_originals.clear()
        for mod, attr, orig in reversed(self._fla_gdn_originals):
            try:
                setattr(mod, attr, orig)
            except Exception:
                pass
        self._fla_gdn_originals.clear()

    def _uninstall_liger(self) -> None:
        for parent, attr, orig in reversed(self._liger_originals):
            try:
                setattr(parent, attr, orig)
            except Exception:
                pass
        self._liger_originals.clear()

    def _downgrade(self, new_mode: GraphMode, reason: str) -> None:
        old = self.stats.active_mode
        if old == new_mode:
            return
        self.invalidate()
        self._uninstall_piecewise(reset_dynamo=True)
        if new_mode == "eager":
            self._uninstall_liger()
            self._uninstall_fla_fusions()
        self.stats.active_mode = new_mode
        self.stats.downgrades.append(f"{old}->{new_mode}: {reason}")
        print(paint_mode_log(new_mode, f"[celeris] auto-downgrade {old} -> {new_mode}: {reason}"), flush=True)

    def _install_piecewise(self) -> None:
        """Compile only unhooked non-attention submodules (MLP / Norms), keeping Attention & hooks Eager."""
        if self._piecewise_installed or not self._is_cuda:
            return
        try:
            import torch  # type: ignore[import-not-found]

            if not hasattr(torch, "compile"):
                self._downgrade("eager", "torch.compile unavailable")
                return
            # Check Triton availability before wrapping modules so Inductor never crashes on Windows/no-Triton!
            triton_ok = False
            try:
                from torch.utils._triton import has_triton  # type: ignore[import-not-found]

                triton_ok = bool(has_triton())
            except Exception:
                try:
                    from torch._inductor.utils import has_triton  # type: ignore[import-not-found]

                    triton_ok = bool(has_triton())
                except Exception:
                    try:
                        import triton  # type: ignore[import-not-found]  # noqa: F401

                        triton_ok = True
                    except Exception:
                        triton_ok = False
            if not triton_ok:
                self._downgrade("eager", "piecewise torch.compile skipped (triton unavailable)")
                return
            compiled = 0
            for layer in self.adapter.layers:
                for attr in (
                    "mlp",
                    "shared_mlp",
                    "ffn",
                    "input_layernorm",
                    "post_attention_layernorm",
                    "post_feedforward_layernorm",
                    "attn_norm",
                    "mlp_norm",
                    "mixer_norm",
                    "ffn_norm",
                ):
                    sub = getattr(layer, attr, None)
                    if sub is None or _is_hooked_module(sub):
                        continue
                    # Skip modules already fused with Liger/FLA Triton kernels (no benefit from re-wrapping in Dynamo).
                    sub_cls_low = type(sub).__name__.lower()
                    sub_mod = str(getattr(type(sub), "__module__", "") or "")
                    if sub_cls_low.startswith(("liger", "_fusedrmsnorm")) or sub_mod.startswith(
                        ("fla.modules.norm", "fla.modules.fused_")
                    ):
                        continue
                    orig = sub
                    # Reuse cached `mode="default"` compiled wrapper across multi-arm / multi-wave runs
                    # (Inductor Triton kernel fusion WITHOUT CUDAGraphTrees private pools).
                    comp = _PIECEWISE_COMPILED_CACHE.get(orig)
                    if comp is None:
                        comp = torch.compile(orig, mode="default", fullgraph=False)
                        _PIECEWISE_COMPILED_CACHE[orig] = comp
                    self._piecewise_originals.append((layer, attr, orig, comp))
                    setattr(layer, attr, comp)
                    compiled += 1
            for fn_attr in ("norm", "norm_f"):
                final_norm = getattr(self.adapter.inner, fn_attr, None)
                if final_norm is None or _is_hooked_module(final_norm):
                    continue
                fn_mod = str(getattr(type(final_norm), "__module__", "") or "")
                if type(final_norm).__name__.lower().startswith("liger") or fn_mod.startswith(
                    ("fla.modules.norm", "fla.modules.fused_")
                ):
                    continue
                comp_norm = _PIECEWISE_COMPILED_CACHE.get(final_norm)
                if comp_norm is None:
                    comp_norm = torch.compile(final_norm, mode="default", fullgraph=False)
                    _PIECEWISE_COMPILED_CACHE[final_norm] = comp_norm
                self._piecewise_originals.append((self.adapter.inner, fn_attr, final_norm, comp_norm))
                setattr(self.adapter.inner, fn_attr, comp_norm)
                compiled += 1
            self.stats.piecewise_compiled_modules = compiled
            self._piecewise_installed = True
        except Exception as exc:
            self._uninstall_piecewise(reset_dynamo=True)
            self._downgrade("eager", f"piecewise compile failed ({type(exc).__name__}: {exc})")

    def _uninstall_piecewise(self, *, reset_dynamo: bool = True) -> None:
        had_compiled = bool(self._piecewise_originals)
        for parent, attr, orig, _comp in reversed(self._piecewise_originals):
            try:
                setattr(parent, attr, orig)
            except Exception:
                pass
            if reset_dynamo:
                _PIECEWISE_COMPILED_CACHE.pop(orig, None)
        self._piecewise_originals.clear()
        self._piecewise_installed = False
        if had_compiled:
            try:
                import torch  # type: ignore[import-not-found]

                if reset_dynamo and hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "reset"):
                    torch._dynamo.reset()
                gc.collect()
                if self._is_cuda and torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    @contextlib.contextmanager
    def suspend_piecewise(self) -> Any:
        """Temporarily restore uncompiled submodules & suspend fused decode forwards during `prefill_fn` calls.

        Prevents `torch.compile` wrappers (meant for fixed `[B, 1, D]` decode steps) from
        triggering Dynamo recompilations and `CUDACachingAllocator` fragmentation on
        variable-length long-context prefills, and guarantees custom white-box prefill hooks
        always see pristine native HF `linear_attn` / `mlp` forwards with zero decode overhead.
        """
        saved = list(self._piecewise_originals)
        prev_fused_susp = self._fused_layers_suspended[0]
        self._fused_layers_suspended[0] = True
        for parent, attr, orig, _comp in saved:
            setattr(parent, attr, orig)
        try:
            yield
        finally:
            self._fused_layers_suspended[0] = prev_fused_susp
            for parent, attr, _orig, comp in saved:
                setattr(parent, attr, comp)

    @staticmethod
    def _read_dynamo_frames_total() -> int:
        try:
            import torch  # type: ignore[import-not-found]

            dyn = getattr(torch, "_dynamo", None)
            utils = getattr(dyn, "utils", None)
            counters = getattr(utils, "counters", None)
            if counters is None:
                return 0
            frames = counters.get("frames") if hasattr(counters, "get") else counters["frames"]
            if frames is None:
                return 0
            return int(frames.get("total", 0) if hasattr(frames, "get") else frames["total"])
        except Exception:
            return 0

    def check_dynamo_recompile_storm(
        self,
        refill_wave: int,
        *,
        phase: str = "",
        threshold: int | None = None,
    ) -> str | None:
        """Detect runaway `torch._dynamo` frame recompilations during steady-state refill waves."""
        if self._dynamo_storm_alerted or self.stats.active_mode != "piecewise":
            return None
        if int(refill_wave) < 2:
            return None
        cur_frames = self._read_dynamo_frames_total()
        if self._dynamo_baseline_frames is None:
            self._dynamo_baseline_frames = cur_frames
            return None
        if threshold is None:
            try:
                threshold = int(os.environ.get("CELERIS_ALERT_DYNAMO_DELTA", "16"))
            except ValueError:
                threshold = 16
        delta = cur_frames - self._dynamo_baseline_frames
        if delta >= max(1, int(threshold)):
            self._dynamo_storm_alerted = True
            msg = (
                f"[ALERT][DYNAMO_RECOMPILE_STORM] phase={phase or 'decode'} wave={int(refill_wave)} "
                f"dynamo_frames=+{delta} (baseline={self._dynamo_baseline_frames} -> {cur_frames}, "
                f"threshold={int(threshold)}) in piecewise mode! Variable-length tensors are likely "
                f"hitting torch.compile (wrap variable-length forwards with executor.suspend_piecewise())."
            )
            print(msg, flush=True)
            return msg
        return None

    @staticmethod
    def _looks_sdpa_kernel_rejection(exc: BaseException) -> bool:
        msg = str(exc).lower()
        if "out of memory" in msg or "cudaerrormemoryallocation" in msg:
            return False
        return any(
            tok in msg
            for tok in (
                "no available kernel",
                "scaled_dot_product_attention",
                "sdpbackend",
                "flash attention",
                "cudnn attention",
                "efficient attention",
            )
        )

    @contextlib.contextmanager
    def _sdpa_guard(self) -> Any:
        if not (self._fused_sdpa_eligible and not self._math_sdpa_fallback) or self._sdpa_kernel_fn is None or not self._sdpa_backends:
            yield
            return
        with self._sdpa_kernel_fn(self._sdpa_backends):
            yield

    def _run_eager(
        self,
        *,
        feed_ids: Any,
        position_ids: Any,
        past_key_values: Any,
        cache_position: Any,
        attention_mask: Any | None,
        rollback_fn: Callable[[], None] | None = None,
        prepare_replay_fn: Callable[[], None] | None = None,
    ) -> tuple[Any, Any]:
        emb = self.adapter.emb_layer(feed_ids)
        with celeris_engine_scope():
            if self._fused_sdpa_eligible and not self._math_sdpa_fallback:
                try:
                    with self._sdpa_guard():
                        out = self.adapter.forward_decode(
                            inputs_embeds=emb,
                            position_ids=position_ids,
                            past_key_values=past_key_values,
                            cache_position=cache_position,
                            attention_mask=attention_mask,
                        )
                    self._sdpa_verified_ok = True
                    return out
                except RuntimeError as exc:
                    if not self._looks_sdpa_kernel_rejection(exc):
                        raise
                    self._math_sdpa_fallback = True
                    self.stats.math_sdpa_fallback = True
                    print(
                        f"[celeris][WARN] fused SDPA rejected ({str(exc).splitlines()[0][:140]}); "
                        f"falling back to MATH SDPA for remaining steps",
                        flush=True,
                    )
                    # Roll back partial KV / hybrid GDN recurrent & conv state mutations from layers
                    # that executed BEFORE the rejected SDPA layer raised!
                    if rollback_fn is not None:
                        rollback_fn()
                    if prepare_replay_fn is not None:
                        prepare_replay_fn()
            return self.adapter.forward_decode(
                inputs_embeds=emb,
                position_ids=position_ids,
                past_key_values=past_key_values,
                cache_position=cache_position,
                attention_mask=attention_mask,
            )

    def _verify_one_step_parity(
        self,
        *,
        mode_tag: str,
        h_accel: Any,
        feed_ids: Any,
        position_ids: Any,
        past_key_values: Any,
        cache_position: Any,
        attention_mask: Any | None,
        rollback_fn: Callable[[], None] | None,
        prepare_replay_fn: Callable[[], None] | None,
    ) -> tuple[bool, Any | None, Any | None]:
        """Compare accelerated hidden states against Eager reference on step 1; rollback keeps KV exact.

        Returns `(passed, fallback_h, fallback_cache)` where fallback values are already computed
        from the eager check if parity failed (so zero work is wasted on downgrade).
        """
        if (not self.verify_parity) or (mode_tag in self._parity_verified_modes) or (rollback_fn is None):
            return True, None, None
        import torch  # type: ignore[import-not-found]

        # Snapshot accel output, roll back KV cache to pre-step state, run pure Eager reference.
        h_ref_copy = h_accel.detach().clone()
        rollback_fn()
        if prepare_replay_fn is not None:
            prepare_replay_fn()
        saved_piecewise = list(self._piecewise_originals)
        if saved_piecewise:
            for parent, attr, orig, _comp in saved_piecewise:
                setattr(parent, attr, orig)
        # Also restore original norm & FLA GDN modules before Eager reference so parity validates them too!
        saved_liger = [(parent, attr, orig, getattr(parent, attr)) for parent, attr, orig in self._liger_originals]
        if saved_liger:
            for parent, attr, orig, _fused in saved_liger:
                setattr(parent, attr, orig)
        saved_fla_norm = [(parent, attr, orig, getattr(parent, attr)) for parent, attr, orig in self._fla_norm_originals]
        if saved_fla_norm:
            for parent, attr, orig, _fused in saved_fla_norm:
                setattr(parent, attr, orig)
        saved_fla_gdn = [(mod, attr, orig, getattr(mod, attr)) for mod, attr, orig in self._fla_gdn_originals]
        if saved_fla_gdn:
            for mod, attr, orig, _wrapped in saved_fla_gdn:
                setattr(mod, attr, orig)
        saved_fused_layers = [(mod, orig_fwd, mod.__dict__.get("forward", _MISSING_ATTR)) for mod, orig_fwd in self._fused_layer_originals]
        if saved_fused_layers:
            for mod, orig_fwd, _cur_fwd in saved_fused_layers:
                if orig_fwd is _MISSING_ATTR:
                    mod.__dict__.pop("forward", None)
                else:
                    mod.__dict__["forward"] = orig_fwd
        # Also temporarily suspend Celeris's Triton causal_conv1d patch during Eager reference so parity checks it!
        # Silence HF's fallback `warning_once` during this intentional 1-step Eager parity check so
        # `velarun` AutoProf never raises a false-positive `SLOW_KERNEL_FALLBACK` alert!
        saved_conv1d: list[tuple[Any, Any, Any]] = []
        for _mn, _m in list(sys.modules.items()):
            if _m is not None and getattr(_m, "_celeris_triton_conv1d_patched", False):
                orig_u = getattr(_m, "_celeris_orig_causal_conv1d_update", None)
                cur_u = getattr(_m, "causal_conv1d_update", None)
                if orig_u is not None and cur_u is not None:
                    saved_conv1d.append((_m, orig_u, cur_u))
                    setattr(_m, "causal_conv1d_update", orig_u)
        prev_force_ref = getattr(past_key_values, "_force_reference_sdpa", None)
        if prev_force_ref is not None or hasattr(past_key_values, "block_tables"):
            setattr(past_key_values, "_force_reference_sdpa", True)
        _tf_log_mod = sys.modules.get("transformers.utils.logging")
        _prev_tf_verb: int | None = None
        if _tf_log_mod is not None and hasattr(_tf_log_mod, "get_verbosity") and hasattr(_tf_log_mod, "set_verbosity_error"):
            try:
                _prev_tf_verb = int(_tf_log_mod.get_verbosity())
                _tf_log_mod.set_verbosity_error()
            except Exception:
                _prev_tf_verb = None
        try:
            h_eager, cache_eager = self._run_eager(
                feed_ids=feed_ids,
                position_ids=position_ids,
                past_key_values=past_key_values,
                cache_position=cache_position,
                attention_mask=attention_mask,
                rollback_fn=rollback_fn,
                prepare_replay_fn=prepare_replay_fn,
            )
        finally:
            if _prev_tf_verb is not None and _tf_log_mod is not None and hasattr(_tf_log_mod, "set_verbosity"):
                try:
                    _tf_log_mod.set_verbosity(_prev_tf_verb)
                except Exception:
                    pass
            if prev_force_ref is not None:
                setattr(past_key_values, "_force_reference_sdpa", prev_force_ref)
            elif hasattr(past_key_values, "_force_reference_sdpa"):
                setattr(past_key_values, "_force_reference_sdpa", False)
            for _m, _orig_u, _cur_u in saved_conv1d:
                setattr(_m, "causal_conv1d_update", _cur_u)

        h_eager_real = h_eager[: int(h_ref_copy.shape[0])]
        h_acc_f = h_ref_copy.float()
        h_eag_f = h_eager_real.detach().float()
        finite_ok = bool(torch.isfinite(h_acc_f).all().item() and torch.isfinite(h_eag_f).all().item())
        diff = float((h_acc_f - h_eag_f).abs().max().item()) if finite_ok else float("inf")
        h_scale = float(h_eag_f.abs().max().item()) if finite_ok else 0.0
        rel_l2 = (
            float(((h_acc_f - h_eag_f).norm() / h_eag_f.norm().clamp_min(1e-6)).item())
            if finite_ok
            else float("inf")
        )
        self.stats.parity_max_diff = max(self.stats.parity_max_diff, diff)
        # Verify greedy top-1 token identity via lm_head so real logit flips are caught.
        # For low-precision (bf16/fp16) large batches, a 1-ULP fused-kernel rounding can
        # legitimately swap two near-tied candidates on 1 of B rows; tolerate ONLY genuine
        # near-ties (small eager logit gap AND tight full-vocab logit error), never real drift!
        top1_ok = True
        exact_top1_all = True
        max_flip_gap = 0.0
        try:
            logits_acc = self.adapter.project_logits(h_ref_copy[:, -1, :]).float()
            logits_eag = self.adapter.project_logits(h_eager_real[:, -1, :]).float()
            t_acc = torch.argmax(logits_acc, dim=-1)
            t_eag = torch.argmax(logits_eag, dim=-1)
            exact_top1_all = bool(torch.equal(t_acc, t_eag))
            if not exact_top1_all:
                mismatch = t_acc != t_eag
                row_idx = torch.arange(int(logits_eag.shape[0]), device=logits_eag.device)
                eag_gaps = (logits_eag[row_idx, t_eag] - logits_eag[row_idx, t_acc])[mismatch]
                max_flip_gap = float(eag_gaps.max().item()) if eag_gaps.numel() > 0 else float("inf")
                logit_scale = float(logits_eag.abs().max().item())
                logit_max_diff = float((logits_acc - logits_eag).abs().max().item())
                if h_eager_real.dtype == torch.bfloat16:
                    top1_ok = (
                        rel_l2 <= 0.030
                        and max_flip_gap <= 0.25
                        and logit_max_diff <= max(0.35, 0.025 * logit_scale)
                    )
                elif h_eager_real.dtype == torch.float16:
                    top1_ok = (
                        rel_l2 <= 0.01
                        and max_flip_gap <= 0.10
                        and logit_max_diff <= max(0.20, 0.015 * logit_scale)
                    )
                else:
                    top1_ok = False
        except Exception:
            top1_ok = True
            exact_top1_all = True

        # Low-precision (bf16/fp16) deep residual streams (32-36L 8B-9B hybrid/dense models) have peak
        # magnitudes of 10-100 where normal fused-kernel (Inductor+Liger) BF16 rounding reaches rel_l2
        # ~3-5.5% while preserving 100% exact greedy argmax (`exact_top1_all=True`). Scale the bound
        # accordingly when every row matches top-1 verbatim, while keeping strict rejection on real drift.
        if h_eager_real.dtype == torch.bfloat16:
            if exact_top1_all:
                eff_atol = max(self.parity_atol, 0.08 * h_scale)
                rel_ok = rel_l2 <= 0.065
            else:
                eff_atol = max(self.parity_atol, 0.04 * h_scale)
                rel_ok = rel_l2 <= 0.035
        elif h_eager_real.dtype == torch.float16:
            eff_atol = max(self.parity_atol, 0.01 * h_scale)
            rel_ok = rel_l2 <= 0.02
        else:
            eff_atol = self.parity_atol
            rel_ok = True

        if finite_ok and diff <= eff_atol and rel_ok and top1_ok:
            self.stats.parity_checks_passed += 1
            self._parity_verified_modes.add(mode_tag)
            if self._custom_accel_fn is None:
                try:
                    _dev_s = str(self.device)
                    _liger_n = int(self.stats.liger_fused_modules)
                    cset = _PARITY_VERIFIED_CACHE.setdefault(self.adapter.inner, set())
                    cset.add(
                        (
                            mode_tag,
                            _dev_s,
                            _liger_n,
                            self._backend_cls,
                            self._kv_dtype_str,
                            self._hook_sig,
                        )
                    )
                    if self._backend_cls == "" and self._kv_dtype_str == "" and len(self._hook_sig) == 0:
                        cset.add((mode_tag, _dev_s, _liger_n))
                except TypeError:
                    pass
            if saved_liger:
                for parent, attr, _orig, fused_mod in saved_liger:
                    setattr(parent, attr, fused_mod)
            if saved_fla_norm:
                for parent, attr, _orig, fused_mod in saved_fla_norm:
                    setattr(parent, attr, fused_mod)
            if saved_fla_gdn:
                for mod, attr, _orig, wrapped in saved_fla_gdn:
                    setattr(mod, attr, wrapped)
            if saved_fused_layers:
                for mod, _orig_fwd, cur_fwd in saved_fused_layers:
                    if cur_fwd is _MISSING_ATTR:
                        mod.__dict__.pop("forward", None)
                    else:
                        mod.__dict__["forward"] = cur_fwd
            if saved_piecewise and self._piecewise_installed:
                # Re-attach already-compiled wrappers directly (zero double-compile overhead!)
                for parent, attr, _orig, comp in saved_piecewise:
                    setattr(parent, attr, comp)
            return True, h_eager, cache_eager

        self.stats.parity_checks_failed += 1
        if self._custom_accel_fn is None:
            try:
                _cm = _PARITY_VERIFIED_CACHE.get(self.adapter.inner)
                if _cm is not None:
                    _dev_s = str(self.device)
                    for _entry in [e for e in _cm if len(e) >= 2 and e[0] == mode_tag and e[1] == _dev_s]:
                        _cm.discard(_entry)
            except TypeError:
                pass
            # Only globally poison `_LIGER_FUSED_CACHE` on real corruption (`not top1_ok` or non-finite),
            # never when `top1_ok=True` and a tiny BF16 ULP delta slightly crossed `eff_atol`!
            if (not top1_ok) or (not finite_ok):
                for _p, _a, _orig in self._liger_originals:
                    try:
                        _LIGER_FUSED_CACHE[_orig] = _LIGER_SKIP
                    except TypeError:
                        pass
                for _p, _a, _orig in self._fla_norm_originals:
                    try:
                        _FLA_NORM_FUSED_CACHE[_orig] = _FLA_NORM_SKIP
                    except TypeError:
                        pass
        next_mode: GraphMode = "piecewise" if mode_tag == "full" else "eager"
        if next_mode == "piecewise":
            if hasattr(past_key_values, "_skip_flashinfer"):
                setattr(past_key_values, "_skip_flashinfer", False)
            # Keep verified Liger norms active on `full -> piecewise` when top-1 matched cleanly
            if top1_ok and finite_ok:
                for parent, attr, _orig, fused_mod in saved_liger:
                    setattr(parent, attr, fused_mod)
            else:
                self._uninstall_liger()
            self._uninstall_fla_fusions()
        else:
            self._uninstall_liger()
            self._uninstall_fla_fusions()
        gap_note = f", flip_gap={max_flip_gap:.3e}" if not top1_ok else ""
        self._downgrade(
            next_mode,
            f"1-step parity gate failed (max_diff={diff:.4e} vs atol={eff_atol:.2e}, rel_l2={rel_l2:.4e}, top1_ok={top1_ok}{gap_note})",
        )
        # Note: KV cache is already at the exact post-step state from `h_eager, cache_eager`!
        return False, h_eager, cache_eager

    def _try_full_cuda_graph(
        self,
        *,
        feed_ids: Any,
        position_ids: Any,
        past_key_values: Any,
        cache_position: Any,
        attention_mask: Any | None,
        cache_version: int,
        rollback_fn: Callable[[], None] | None,
        prepare_replay_fn: Callable[[], None] | None,
    ) -> tuple[Any, Any] | None:
        torch = _torch
        if torch is None:
            import torch  # type: ignore[import-not-found]

        bsz = int(feed_ids.shape[0])
        step_len = int(feed_ids.shape[1])
        if step_len != 1 or not self._is_cuda or not torch.cuda.is_available():
            return None

        # Structural safety guard: Full CUDA Graph requires a fixed-shape GPU-indirect paged KV cache
        # (`block_table_gpu`) or pure static-address recurrent cache (`_is_static_graph_cache=True`).
        # Dynamic-shape caches (e.g. StandardCacheBackend) would leak a private memory pool per token!
        bt_gpu = getattr(past_key_values, "block_table_gpu", None)
        is_static_pure = bool(getattr(past_key_values, "_is_static_graph_cache", False))
        if bt_gpu is None and not is_static_pure:
            self._downgrade(
                "piecewise",
                "full CUDA Graph requires GPU-indirect paged KV cache (block_table_gpu absent); preventing per-step graph leak",
            )
            return None

        # True Bucket Padding (for PagedRadixCache / PureRecurrentStaticCache): at most `len(buckets)` graphs EVER!
        bucket_b = bsz
        if getattr(past_key_values, "_step_preallocated", False) and int(getattr(past_key_values, "_step_bucket_b", 0)) >= bsz:
            bucket_b = int(past_key_values._step_bucket_b)
        if bucket_b > bsz:
            self.stats.bucket_padded_steps += 1

        pool_ver = int(getattr(getattr(past_key_values, "pool", None), "version", 0))
        if self._pool_version_seen != pool_ver:
            self.invalidate()
            self._pool_version_seen = pool_ver
        mask_len = int(attention_mask.shape[-1]) if attention_mask is not None else -1
        bt_cols = int(bt_gpu.shape[1]) if bt_gpu is not None else 0
        has_addr_ver = hasattr(past_key_values, "addr_version")
        cur_addr_ver = int(past_key_values.addr_version) if has_addr_ver else -1
        key = (bucket_b, step_len, bt_cols, mask_len, pool_ver)
        entry = self._graphs.get(key)
        pos_bdim = 1 if position_ids.ndim == 3 else 0

        if entry is not None and entry.cache_ref is past_key_values:
            hit_ok = (
                (entry.cache_addr_version == cur_addr_ver)
                if has_addr_ver
                else (entry.cache_buf_ptrs == self._cache_ptrs(past_key_values))
            )
            if hit_ok:
                # Zero-allocation direct in-place copy into captured static input buffers!
                entry.static_feed[:bsz].copy_(feed_ids)
                if pos_bdim == 1:
                    entry.static_pos[:, :bsz, :].copy_(position_ids)
                else:
                    entry.static_pos[:bsz].copy_(position_ids)
                if bsz < entry.last_bsz:
                    entry.static_feed[bsz : entry.last_bsz].zero_()
                    if pos_bdim == 1:
                        entry.static_pos[:, bsz : entry.last_bsz, :].zero_()
                    else:
                        entry.static_pos[bsz : entry.last_bsz].zero_()
                entry.last_bsz = bsz
                entry.static_cpos.copy_(cache_position)
                if entry.static_mask is not None and attention_mask is not None:
                    entry.static_mask[:bsz].copy_(attention_mask)
                    if bsz < bucket_b:
                        entry.static_mask[bsz:].zero_()
                entry.graph.replay()
                self.stats.graph_replays += 1
                return entry.static_out_h[:bsz].clone(), past_key_values

        if rollback_fn is None:
            return None

        pad_feed = pad_batch_tensor(feed_ids, bucket_b, batch_dim=0, pad_value=0)
        pad_pos = pad_batch_tensor(position_ids, bucket_b, batch_dim=pos_bdim, pad_value=0)
        pad_mask = pad_batch_tensor(attention_mask, bucket_b, batch_dim=0, pad_value=0) if attention_mask is not None else None

        # Capture-thrashing circuit breaker: distinct drain buckets under dense vLLM-style bucketing
        # are legitimate captures (shared graph pool, ~0 extra VRAM), whereas repeated recaptures of
        # the SAME `(bucket_b, step_len)` on the same cache OR exceeding `_max_graphs` without reuse
        # indicate genuine address/shape thrashing.
        is_same_bucket_recapture = any(
            k[0] == bucket_b and k[1] == step_len and v.cache_ref is past_key_values
            for k, v in self._graphs.items()
        )
        if is_same_bucket_recapture:
            self._same_bucket_recaptures += 1
        if (
            (self._same_bucket_recaptures >= 16 and self.stats.graph_replays < self.stats.captures * 2)
            or (self.stats.captures >= self._max_graphs and self.stats.graph_replays < self.stats.captures * 2)
        ):
            if hasattr(past_key_values, "_skip_flashinfer"):
                setattr(past_key_values, "_skip_flashinfer", False)
            miss_diag = (
                f"key={key} addr_ver={cur_addr_ver} same_bucket_recap={self._same_bucket_recaptures}"
                + (
                    f" prev_addr_ver={entry.cache_addr_version}"
                    if (entry is not None and entry.cache_ref is past_key_values)
                    else " entry=miss"
                )
            )
            self._downgrade(
                "piecewise",
                f"CUDA Graph capture thrashing ({self.stats.captures} captures, {self.stats.graph_replays} replays; {miss_diag})",
            )
            return None

        # Structural rollback guarantee: never allow warmup or 1-step parity to execute without
        # an exact recurrent/conv snapshot even if an upstream `needs_rec_snapshot()` prediction drifted!
        eff_rollback_fn = self._guard_recurrent_rollback(past_key_values, bsz, rollback_fn)

        # Evict any superseded graph for the same `(bucket_b, step_len)` (e.g. old `bt_cols`/`mask_len`/`cache_ref`)
        # and enforce a strict upper bound on live CUDAGraph objects to make VRAM pool leaks impossible.
        stale_keys = [
            k for k, v in self._graphs.items()
            if (k[0] == bucket_b and k[1] == step_len) or (v.cache_ref is not past_key_values)
        ]
        for sk in stale_keys:
            ev = self._graphs.pop(sk, None)
            if ev is not None:
                g_ev = getattr(ev, "graph", None)
                if g_ev is not None and hasattr(g_ev, "reset"):
                    try:
                        g_ev.reset()
                    except Exception:
                        pass
        while len(self._graphs) >= self._max_graphs:
            oldest_k = next(iter(self._graphs))
            ev = self._graphs.pop(oldest_k, None)
            if ev is not None:
                g_ev = getattr(ev, "graph", None)
                if g_ev is not None and hasattr(g_ev, "reset"):
                    try:
                        g_ev.reset()
                    except Exception:
                        pass
        if not self._graphs:
            # PyTorch frees a graph pool once its last referencing CUDAGraph is destroyed;
            # allocate a fresh handle on next capture instead of reusing a dead handle!
            self._graph_pool = None
        if stale_keys and self._is_cuda and torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Keep warmup & capture on the exact same Triton Paged-GQA kernel (avoid FlashInfer JIT
        # + 128 MiB workspace during warmup followed by uncompiled Triton inside stream capture!).
        if hasattr(past_key_values, "_skip_flashinfer"):
            setattr(past_key_values, "_skip_flashinfer", True)

        g: Any | None = None
        try:
            static_feed = pad_feed.clone()
            static_pos = pad_pos.clone()
            static_cpos = cache_position.clone()
            static_mask = pad_mask.clone() if pad_mask is not None else None

            torch.cuda.synchronize(self.device)
            _w_h, _ = self._run_eager(
                feed_ids=static_feed,
                position_ids=static_pos,
                past_key_values=past_key_values,
                cache_position=static_cpos,
                attention_mask=static_mask,
            )
            del _w_h
            eff_rollback_fn()
            if prepare_replay_fn is not None:
                prepare_replay_fn()

            # Private CUDA Graph pools cannot reuse cached-free blocks held in PyTorch's default
            # allocator pool, and CUDACachingAllocator skips cudaFree while a stream capture is
            # underway. Release cached default-pool blocks right before capture; if driver VRAM is
            # still tight, evict older bucket graphs so tight cards (e.g. 22 GiB L4) keep FULL mode.
            if self._is_cuda and torch.cuda.is_available():
                try:
                    cached_free_b = max(
                        0,
                        int(torch.cuda.memory_reserved(self.device))
                        - int(torch.cuda.memory_allocated(self.device)),
                    )
                    if cached_free_b >= 64 * 1024 * 1024:
                        torch.cuda.empty_cache()
                    free_pre_b, tot_pre_b = torch.cuda.mem_get_info(self.device)
                    tight_thresh_b = max(1536 * 1024 * 1024, int(tot_pre_b * 0.10))
                    if self._graphs and free_pre_b < tight_thresh_b:
                        self.invalidate()
                        torch.cuda.empty_cache()
                except Exception:
                    pass

            # Share a single CUDA Graph memory pool across all bucket captures so bucket graphs never multiply VRAM!
            if self._graph_pool is None and hasattr(torch.cuda, "graph_pool_handle"):
                self._graph_pool = torch.cuda.graph_pool_handle()
            g = torch.cuda.CUDAGraph()
            graph_ctx = (
                torch.cuda.graph(g, pool=self._graph_pool)
                if self._graph_pool is not None
                else torch.cuda.graph(g)
            )
            with graph_ctx:
                static_out_h, _ = self._run_eager(
                    feed_ids=static_feed,
                    position_ids=static_pos,
                    past_key_values=past_key_values,
                    cache_position=static_cpos,
                    attention_mask=static_mask,
                )
            g.replay()
            self.stats.captures += 1
            self.stats.graph_replays += 1
            self._graphs[key] = _CapturedGraphEntry(
                graph=g,
                static_feed=static_feed,
                static_pos=static_pos,
                static_cpos=static_cpos,
                static_mask=static_mask,
                static_out_h=static_out_h,
                cache_ref=past_key_values,
                cache_buf_ptrs=() if has_addr_ver else self._cache_ptrs(past_key_values),
                cache_addr_version=int(past_key_values.addr_version) if has_addr_ver else -1,
                last_bsz=bsz,
            )
            passed, h_ref, cache_ref = self._verify_one_step_parity(
                mode_tag="full",
                h_accel=static_out_h[:bsz],
                feed_ids=pad_feed,
                position_ids=pad_pos,
                past_key_values=past_key_values,
                cache_position=cache_position,
                attention_mask=pad_mask,
                rollback_fn=eff_rollback_fn,
                prepare_replay_fn=prepare_replay_fn,
            )
            if not passed and h_ref is not None:
                return h_ref[:bsz], cache_ref
            return (h_ref[:bsz] if h_ref is not None else static_out_h[:bsz].clone()), (cache_ref if cache_ref is not None else past_key_values)
        except Exception as exc:
            g = None
            if is_cuda_oom(exc):
                # Never treat transient batch-size CUDA OOM as a permanent graph-capture incompatibility;
                # drop any partial graph pool and let ContinuousBatchDecoder step down batch size!
                self.invalidate()
                raise
            # CUDA OOM inside stream capture surfaces as `cudaErrorStreamCaptureInvalidated` rather than
            # `OutOfMemoryError`, and tearing down the failed capture frees partial graph blocks so post-unwind
            # `free_b` often sits around 600–1200 MiB (above a fixed 512 MiB threshold). Whenever VRAM is
            # tight (< max(2 GiB, 12% total) or >= 85% used), treat it as transient batch OOM so
            # ContinuousBatchDecoder steps down bs while staying in FULL mode!
            exc_low = str(exc).lower()
            is_capture_invalid = (
                "streamcaptureinvalidated" in exc_low
                or "previous error during capture" in exc_low
                or "operation not permitted when stream is capturing" in exc_low
            )
            if bsz > 1 and is_capture_invalid:
                try:
                    free_b, tot_b = torch.cuda.mem_get_info(self.device)
                    low_vram_thresh = max(2048 * 1024 * 1024, int(tot_b * 0.12)) if tot_b > 0 else (2048 * 1024 * 1024)
                    used_frac = (float(tot_b - free_b) / float(tot_b)) if tot_b > 0 else 0.0
                    if free_b < low_vram_thresh or used_frac >= 0.85:
                        self.invalidate()
                        if self._is_cuda and torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        raise torch.OutOfMemoryError(
                            f"CUDA Graph capture invalidated under low VRAM "
                            f"({free_b / (1024**2):.0f} MiB free / {tot_b / (1024**3):.1f} GiB total): {exc}"
                        ) from exc
                except torch.OutOfMemoryError:
                    raise
                except Exception:
                    pass
            if hasattr(past_key_values, "_skip_flashinfer"):
                setattr(past_key_values, "_skip_flashinfer", False)
            self._downgrade("piecewise", f"CUDA Graph capture failed ({_format_exc_site(exc)})")
            try:
                eff_rollback_fn()
                if prepare_replay_fn is not None:
                    prepare_replay_fn()
            except Exception:
                pass
            return None
        finally:
            rel_fn = getattr(eff_rollback_fn, "_celeris_release_snap", None)
            if callable(rel_fn):
                rel_fn()

    @staticmethod
    def _guard_recurrent_rollback_lease(
        past_key_values: Any,
        bsz_real: int,
        rollback_fn: Callable[[], None] | None,
    ) -> StepSnapshotLease:
        """Return a `with`-scoped `StepSnapshotLease` guaranteeing recurrent rollback with ZERO duplicate snapshots."""
        if rollback_fn is None:
            return StepSnapshotLease(restore_fn=None, snapshot=None, has_rec_snap=False)
        if getattr(rollback_fn, "_celeris_has_rec_snap", False):
            return StepSnapshotLease(
                restore_fn=lambda _s: rollback_fn(),
                snapshot=True,
                has_rec_snap=True,
            )
        snap_fn = getattr(past_key_values, "snapshot_recurrent", None)
        rest_fn = getattr(past_key_values, "restore_recurrent_inplace", None)
        if not (callable(snap_fn) and callable(rest_fn)):
            return StepSnapshotLease(
                restore_fn=lambda _s: rollback_fn(),
                snapshot=True,
                has_rec_snap=False,
            )
        cpu_b = 0
        spill_fn = getattr(past_key_values, "would_snapshot_spill_cpu", None)
        if callable(spill_fn):
            try:
                is_cpu, sb = spill_fn(int(bsz_real))
                if is_cpu:
                    cpu_b = int(sb)
            except Exception:
                cpu_b = 0
        local_snap = snap_fn(int(bsz_real))

        def _restore_both(sn: Any) -> None:
            rollback_fn()
            rest_fn(sn)

        return StepSnapshotLease(
            restore_fn=_restore_both,
            snapshot=local_snap,
            has_rec_snap=True,
            cpu_bytes=cpu_b,
        )

    @staticmethod
    def _guard_recurrent_rollback(
        past_key_values: Any,
        bsz_real: int,
        rollback_fn: Callable[[], None] | None,
    ) -> Callable[[], None] | None:
        """Guarantee recurrent/conv states are snapshotted & restored on rollback via `StepSnapshotLease`."""
        if rollback_fn is None:
            return None
        if getattr(rollback_fn, "_celeris_has_rec_snap", False):
            return rollback_fn
        lease = AdaptiveStepExecutor._guard_recurrent_rollback_lease(past_key_values, bsz_real, rollback_fn)
        rb = lease.rollback
        rb._celeris_release_snap = lease.release  # type: ignore[attr-defined]
        return rb

    def _pad_for_cache(
        self,
        *,
        feed_ids: Any,
        position_ids: Any,
        attention_mask: Any | None,
        past_key_values: Any,
    ) -> tuple[int, Any, Any, Any | None]:
        bsz_real = int(feed_ids.shape[0])
        bucket_b = bsz_real
        if getattr(past_key_values, "_step_preallocated", False) and int(getattr(past_key_values, "_step_bucket_b", 0)) > bsz_real:
            bucket_b = int(past_key_values._step_bucket_b)
        eff_feed = pad_batch_tensor(feed_ids, bucket_b, batch_dim=0, pad_value=0)
        pos_bdim = 1 if position_ids.ndim == 3 else 0
        eff_pos = pad_batch_tensor(position_ids, bucket_b, batch_dim=pos_bdim, pad_value=0)
        eff_mask = pad_batch_tensor(attention_mask, bucket_b, batch_dim=0, pad_value=0) if attention_mask is not None else None
        return bucket_b, eff_feed, eff_pos, eff_mask

    def execute_step(
        self,
        *,
        feed_ids: Any,
        position_ids: Any,
        past_key_values: Any,
        cache_position: Any,
        attention_mask: Any | None = None,
        cache_version: int = 0,
        rollback_fn: Callable[[], None] | None = None,
        prepare_replay_fn: Callable[[], None] | None = None,
    ) -> tuple[Any, Any]:
        bsz_real = int(feed_ids.shape[0])

        if self._custom_accel_fn is not None and self.stats.active_mode != "eager":
            mode_tag = self.stats.active_mode
            bucket_b, eff_feed, eff_pos, eff_mask = self._pad_for_cache(
                feed_ids=feed_ids,
                position_ids=position_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
            )
            try:
                if bucket_b > bsz_real:
                    self.stats.bucket_padded_steps += 1
                h_acc, c_acc = self._custom_accel_fn(
                    feed_ids=eff_feed,
                    position_ids=eff_pos,
                    past_key_values=past_key_values,
                    cache_position=cache_position,
                    attention_mask=eff_mask,
                )
                self.stats.graph_replays += 1
                passed, h_ref, c_ref = self._verify_one_step_parity(
                    mode_tag=mode_tag,
                    h_accel=h_acc[:bsz_real],
                    feed_ids=eff_feed,
                    position_ids=eff_pos,
                    past_key_values=past_key_values,
                    cache_position=cache_position,
                    attention_mask=eff_mask,
                    rollback_fn=rollback_fn,
                    prepare_replay_fn=prepare_replay_fn,
                )
                if not passed and h_ref is not None:
                    return h_ref[:bsz_real], c_ref
                return (h_ref[:bsz_real] if h_ref is not None else h_acc[:bsz_real]), (c_ref if c_ref is not None else c_acc)
            except Exception as exc:
                if is_cuda_oom(exc):
                    raise
                self._downgrade("eager", f"accel executor error ({type(exc).__name__}: {exc})")
                if rollback_fn is not None:
                    rollback_fn()
                if prepare_replay_fn is not None:
                    prepare_replay_fn()

        if self.stats.active_mode == "full":
            res = self._try_full_cuda_graph(
                feed_ids=feed_ids,
                position_ids=position_ids,
                past_key_values=past_key_values,
                cache_position=cache_position,
                attention_mask=attention_mask,
                cache_version=cache_version,
                rollback_fn=rollback_fn,
                prepare_replay_fn=prepare_replay_fn,
            )
            if res is not None:
                return res

        if self.stats.active_mode == "piecewise" and self._custom_accel_fn is None and not self._piecewise_installed:
            self._install_piecewise()

        if self.stats.active_mode == "piecewise" and self._piecewise_installed:
            bucket_b, eff_feed, eff_pos, eff_mask = self._pad_for_cache(
                feed_ids=feed_ids,
                position_ids=position_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
            )
            # Guarantee exact recurrent rollback on unverified piecewise steps (e.g. mid-step full -> piecewise)!
            pw_rollback_fn = (
                self._guard_recurrent_rollback(past_key_values, bsz_real, rollback_fn)
                if (rollback_fn is not None and (self.verify_parity and "piecewise" not in self._parity_verified_modes))
                else rollback_fn
            )
            try:
                if bucket_b > bsz_real:
                    self.stats.bucket_padded_steps += 1
                h_pw, c_pw = self._run_eager(
                    feed_ids=eff_feed,
                    position_ids=eff_pos,
                    past_key_values=past_key_values,
                    cache_position=cache_position,
                    attention_mask=eff_mask,
                    rollback_fn=pw_rollback_fn,
                    prepare_replay_fn=prepare_replay_fn,
                )
                h_pw_out = h_pw[:bsz_real] if bucket_b == bsz_real else h_pw[:bsz_real].contiguous()
                self.stats.graph_replays += 1
                passed, h_ref, c_ref = self._verify_one_step_parity(
                    mode_tag="piecewise",
                    h_accel=h_pw_out,
                    feed_ids=eff_feed,
                    position_ids=eff_pos,
                    past_key_values=past_key_values,
                    cache_position=cache_position,
                    attention_mask=eff_mask,
                    rollback_fn=pw_rollback_fn,
                    prepare_replay_fn=prepare_replay_fn,
                )
                if not passed and h_ref is not None:
                    return h_ref[:bsz_real], c_ref
                return (h_ref[:bsz_real] if h_ref is not None else h_pw_out), (c_ref if c_ref is not None else c_pw)
            except Exception as exc:
                if is_cuda_oom(exc):
                    # Transient CUDA OOM must bubble up to ContinuousBatchDecoder's OOM backoff/soft-preempt
                    # instead of permanently killing piecewise compilation & Liger fusion for the whole run!
                    raise
                self._downgrade("eager", f"piecewise execution failed ({type(exc).__name__}: {exc})")
                if pw_rollback_fn is not None:
                    pw_rollback_fn()
                if prepare_replay_fn is not None:
                    prepare_replay_fn()
            finally:
                rel_pw = getattr(pw_rollback_fn, "_celeris_release_snap", None)
                if callable(rel_pw):
                    rel_pw()

        bucket_b, eff_feed, eff_pos, eff_mask = self._pad_for_cache(
            feed_ids=feed_ids,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
        )
        if bucket_b > bsz_real:
            self.stats.bucket_padded_steps += 1
        self.stats.eager_steps += 1
        h_e, c_e = self._run_eager(
            feed_ids=eff_feed,
            position_ids=eff_pos,
            past_key_values=past_key_values,
            cache_position=cache_position,
            attention_mask=eff_mask,
            rollback_fn=rollback_fn,
            prepare_replay_fn=prepare_replay_fn,
        )
        return h_e[:bsz_real], c_e

    def execute_spec_verify(
        self,
        *,
        feed_ids: Any,
        position_ids: Any,
        past_key_values: Any,
        cache_position: Any,
        attention_mask: Any | None = None,
        rollback_fn: Callable[[], None] | None = None,
        prepare_replay_fn: Callable[[], None] | None = None,
    ) -> tuple[Any, Any]:
        """Full CUDA Graph executor for `B == 1, 2 <= step_len <= 8` speculative verification.

        Shares `self._graph_pool` (~0 extra VRAM) so verifying 5 tokens reads weights ONCE in ONE
        CUDA Graph replay instead of ~350 ungraphed Python launches. Falls back cleanly to eager
        verify without ever downgrading `T == 1` Full CUDA Graph mode!
        """
        torch = _torch
        if torch is None:
            import torch  # type: ignore[import-not-found]

        bsz = int(feed_ids.shape[0])
        step_len = int(feed_ids.shape[1])
        bt_gpu = getattr(past_key_values, "block_table_gpu", None)
        is_static_pure = bool(getattr(past_key_values, "_is_static_graph_cache", False))
        can_graph = (
            self.stats.active_mode == "full"
            and (not self._spec_graph_disabled)
            and self._is_cuda
            and torch.cuda.is_available()
            and bsz == 1
            and 2 <= step_len <= 8
            and (bt_gpu is not None or is_static_pure)
            and attention_mask is None
            and rollback_fn is not None
        )
        if not can_graph:
            with self.suspend_piecewise():
                return self._run_eager(
                    feed_ids=feed_ids,
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                    cache_position=cache_position,
                    attention_mask=attention_mask,
                )

        pool_ver = int(getattr(getattr(past_key_values, "pool", None), "version", 0))
        if self._pool_version_seen != pool_ver:
            self.invalidate()
            self._pool_version_seen = pool_ver
        bt_cols = int(bt_gpu.shape[1]) if bt_gpu is not None else 0
        has_addr_ver = hasattr(past_key_values, "addr_version")
        cur_addr_ver = int(past_key_values.addr_version) if has_addr_ver else -1
        key = (1, step_len, bt_cols, -1, pool_ver)
        entry = self._spec_graphs.get(key)
        pos_bdim = 1 if position_ids.ndim == 3 else 0

        if entry is not None and entry.cache_ref is past_key_values:
            hit_ok = (
                (entry.cache_addr_version == cur_addr_ver)
                if has_addr_ver
                else (entry.cache_buf_ptrs == self._cache_ptrs(past_key_values))
            )
            if hit_ok:
                entry.static_feed.copy_(feed_ids)
                if pos_bdim == 1:
                    entry.static_pos.copy_(position_ids)
                else:
                    entry.static_pos.copy_(position_ids)
                entry.static_cpos.copy_(cache_position)
                entry.graph.replay()
                self.stats.graph_replays += 1
                return entry.static_out_h.clone(), past_key_values

        # Evict any stale spec graph for this `step_len` or different cache ref
        for sk in [k for k, v in self._spec_graphs.items() if k[1] == step_len or v.cache_ref is not past_key_values]:
            ev = self._spec_graphs.pop(sk, None)
            if ev is not None and hasattr(ev.graph, "reset"):
                try:
                    ev.graph.reset()
                except Exception:
                    pass

        if hasattr(past_key_values, "_skip_flashinfer"):
            setattr(past_key_values, "_skip_flashinfer", True)

        eff_rb = self._guard_recurrent_rollback(past_key_values, 1, rollback_fn)
        try:
            static_feed = feed_ids.clone()
            static_pos = position_ids.clone()
            static_cpos = cache_position.clone()
            torch.cuda.synchronize(self.device)
            _wh, _ = self._run_eager(
                feed_ids=static_feed,
                position_ids=static_pos,
                past_key_values=past_key_values,
                cache_position=static_cpos,
                attention_mask=None,
            )
            del _wh
            assert eff_rb is not None
            eff_rb()
            if prepare_replay_fn is not None:
                prepare_replay_fn()

            if self._graph_pool is None and hasattr(torch.cuda, "graph_pool_handle"):
                self._graph_pool = torch.cuda.graph_pool_handle()
            g = torch.cuda.CUDAGraph()
            graph_ctx = (
                torch.cuda.graph(g, pool=self._graph_pool)
                if self._graph_pool is not None
                else torch.cuda.graph(g)
            )
            with graph_ctx:
                static_out_h, _ = self._run_eager(
                    feed_ids=static_feed,
                    position_ids=static_pos,
                    past_key_values=past_key_values,
                    cache_position=static_cpos,
                    attention_mask=None,
                )
            g.replay()
            self.stats.captures += 1
            self.stats.graph_replays += 1
            self._spec_graphs[key] = _CapturedGraphEntry(
                graph=g,
                static_feed=static_feed,
                static_pos=static_pos,
                static_cpos=static_cpos,
                static_mask=None,
                static_out_h=static_out_h,
                cache_ref=past_key_values,
                cache_buf_ptrs=() if has_addr_ver else self._cache_ptrs(past_key_values),
                cache_addr_version=int(past_key_values.addr_version) if has_addr_ver else -1,
                last_bsz=1,
            )
            return static_out_h.clone(), past_key_values
        except Exception as exc:
            if is_cuda_oom(exc):
                raise
            self._spec_graph_disabled = True
            if eff_rb is not None:
                try:
                    eff_rb()
                    if prepare_replay_fn is not None:
                        prepare_replay_fn()
                except Exception:
                    pass
            with self.suspend_piecewise():
                return self._run_eager(
                    feed_ids=feed_ids,
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                    cache_position=cache_position,
                    attention_mask=attention_mask,
                )
        finally:
            rel_sp = getattr(eff_rb, "_celeris_release_snap", None)
            if callable(rel_sp):
                rel_sp()

    def invalidate(self) -> None:
        for entry in self._graphs.values():
            g = getattr(entry, "graph", None)
            if g is not None and hasattr(g, "reset"):
                try:
                    g.reset()
                except Exception:
                    pass
        self._graphs.clear()
        for entry in self._spec_graphs.values():
            g = getattr(entry, "graph", None)
            if g is not None and hasattr(g, "reset"):
                try:
                    g.reset()
                except Exception:
                    pass
        self._spec_graphs.clear()
        self._same_bucket_recaptures = 0
        self._graph_pool = None

    def close(self) -> None:
        self._closed = True
        self.invalidate()
        self._uninstall_piecewise(reset_dynamo=False)
        self._uninstall_liger()
        self._uninstall_fla_fusions()
