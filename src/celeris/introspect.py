"""Zero-manual-bool structural introspector and execution-plan negotiator.

Instead of asking researchers or agents to manually maintain parallel boolean capability
flags (which inevitably drift out of sync with code), `inspect_model(...)` and
`negotiate_execution_plan(...)` derive safe acceleration modes directly from:
  1. Live PyTorch `nn.Module` hook registries across the full `model` (including `lm_head`, MLP submodules, etc.)
  2. Active HF attention implementation (`config._attn_implementation`)
  3. Concrete `CacheBackend` type & `DecodeHook` method overrides
  4. Single user intent knob: `perf_mode` (`"auto"` | `"benchmark"` | `"eager"`)
"""
from __future__ import annotations

from dataclasses import dataclass, field
import os
from typing import Any, Literal

PerfMode = Literal["auto", "benchmark", "piecewise", "eager"]
GraphMode = Literal["full", "piecewise", "eager"]
AttnRoute = Literal["flashinfer", "sdpa", "custom"]
SpecMode = Literal["prompt_lookup", "off"]

_STANDARD_ATTN_IMPLS = frozenset({"", "sdpa", "eager", "flash_attention_2", "flash_attention_3", "celeris_paged"})


@dataclass(frozen=True)
class ModelInspection:
    """Factual structural observations gathered directly from live model/backend/hook objects."""

    has_attn_hooks: bool
    has_non_attn_hooks: bool
    hooked_module_names: tuple[str, ...]
    attn_implementation: str
    is_custom_attn_impl: bool
    is_mrope_vlm: bool
    is_cuda: bool
    has_flashinfer: bool
    backend_kind: str  # "paged_radix" | "hybrid_paged_radix" | "pure_recurrent_static" | "standard" | "custom"
    hook_mutates_decode: bool
    hook_intercepts_before_step: bool
    is_hybrid_attn: bool = False
    head_dim: int = 0
    missing_fast_kernels: tuple[str, ...] = ()
    supports_pure_recurrent_static: bool = False
    supports_chunked_continuation: bool = True


@dataclass(frozen=True)
class ExecutionPlan:
    """Resolved acceleration plan with human-readable downgrade reasons (zero black-box magic)."""

    perf_mode: PerfMode
    graph_mode: GraphMode
    attn_route: AttnRoute
    speculative_mode: SpecMode
    use_async_prefetch: bool
    use_chunked_prefill: bool
    use_radix_prefix: bool
    reasons: tuple[str, ...] = field(default_factory=tuple)

    def format_summary(self, max_len: int | None = None) -> str:
        base = (
            f"[celeris] plan(mode={self.perf_mode}): "
            f"graph={self.graph_mode} attn={self.attn_route} "
            f"spec={self.speculative_mode} radix={int(self.use_radix_prefix)} "
            f"chunked={int(self.use_chunked_prefill)} async={int(self.use_async_prefetch)}"
        )
        full = f"{base} | notes: {'; '.join(self.reasons)}" if self.reasons else base
        if max_len is not None and len(full) > int(max_len):
            return full[: max(16, int(max_len) - 3)] + "..."
        return full


def _has_module(mod_name: str) -> bool:
    try:
        import importlib.util

        return importlib.util.find_spec(mod_name) is not None
    except Exception:
        return False


def _has_flashinfer() -> bool:
    return _has_module("flashinfer")


_SDPA_GQA_PROBE_CACHE: dict[tuple[str, str, int, bool], dict[str, Any]] = {}
_SDPA_GQA_FORCE_REPEAT_HEAD_DIMS: set[int] = set()
_SDPA_GQA_LOGGED_KEYS: set[tuple[str, int, str]] = set()
_HF_USE_GQA_PATCHED: bool = False


def probe_sdpa_gqa_math_fallback(
    device: Any,
    *,
    dtype: Any | None = None,
    head_dim: int = 128,
    n_q_heads: int = 8,
    n_kv_heads: int = 2,
) -> dict[str, Any]:
    """~5ms cached probe checking whether `(device, dtype, head_dim, GQA)` silently falls back to MATH SDPA.

    On Windows PyTorch (no FlashAttention) and cuDNN (`head_dim > 128`), `F.scaled_dot_product_attention`
    with `enable_gqa=True` rejects `EFFICIENT_ATTENTION` because `H_q != H_kv` and silently falls back
    to 10x slower O(L^2) `MATH` SDPA, whereas repeating `K, V` (`enable_gqa=False`) hits `EFFICIENT_ATTENTION`.
    """
    hd = int(head_dim or 0)
    hq = max(1, int(n_q_heads or 0))
    hkv = max(1, int(n_kv_heads or 0))
    is_gqa = hq > hkv > 0 and (hq % hkv == 0)
    dev_type = getattr(device, "type", str(device)).lower()
    if hd <= 0 or not dev_type.startswith("cuda"):
        return {
            "probed": False,
            "gqa_math_fallback": False,
            "repeat_kv_fixes": False,
            "all_math_fallback": False,
            "head_dim": hd,
            "is_gqa": is_gqa,
        }
    try:
        import torch  # type: ignore[import-not-found]
        import torch.nn.functional as F  # type: ignore[import-not-found]
        from torch.nn.attention import SDPBackend, sdpa_kernel  # type: ignore[import-not-found]
    except Exception:
        return {
            "probed": False,
            "gqa_math_fallback": False,
            "repeat_kv_fixes": False,
            "all_math_fallback": False,
            "head_dim": hd,
            "is_gqa": is_gqa,
        }
    if not torch.cuda.is_available():
        return {
            "probed": False,
            "gqa_math_fallback": False,
            "repeat_kv_fixes": False,
            "all_math_fallback": False,
            "head_dim": hd,
            "is_gqa": is_gqa,
        }
    dt = dtype if dtype is not None else torch.bfloat16
    if dt not in (torch.bfloat16, torch.float16, torch.float32):
        dt = torch.bfloat16
    key = (str(device), str(dt), hd, is_gqa)
    cached = _SDPA_GQA_PROBE_CACHE.get(key)
    if cached is not None:
        return dict(cached)

    fused = [SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]
    probe_hq = min(hq, 8) if is_gqa else 4
    probe_hkv = (probe_hq // (hq // hkv)) if (is_gqa and (probe_hq % (hq // hkv) == 0)) else (min(hkv, 2) if is_gqa else 4)
    if is_gqa and probe_hq == probe_hkv:
        probe_hq = 4
        probe_hkv = 2
    gqa_fused_ok = True
    repeat_fused_ok = True
    import warnings

    with warnings.catch_warnings(), torch.no_grad():
        warnings.simplefilter("ignore", UserWarning)
        q = torch.empty((1, probe_hq, 64, hd), dtype=dt, device=device)
        k = torch.empty((1, probe_hkv, 64, hd), dtype=dt, device=device)
        v = torch.empty((1, probe_hkv, 64, hd), dtype=dt, device=device)
        if is_gqa:
            try:
                with sdpa_kernel(fused):
                    F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            except Exception:
                gqa_fused_ok = False
        if (not is_gqa) or (not gqa_fused_ok):
            try:
                k_rep = k.repeat_interleave(probe_hq // probe_hkv, dim=1) if is_gqa else k
                v_rep = v.repeat_interleave(probe_hq // probe_hkv, dim=1) if is_gqa else v
                with sdpa_kernel(fused):
                    F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=True)
            except Exception:
                repeat_fused_ok = False
                if not is_gqa:
                    gqa_fused_ok = False
        del q, k, v

    res = {
        "probed": True,
        "gqa_math_fallback": bool(is_gqa and not gqa_fused_ok),
        "repeat_kv_fixes": bool(is_gqa and (not gqa_fused_ok) and repeat_fused_ok),
        "all_math_fallback": bool((not gqa_fused_ok) and (not repeat_fused_ok)),
        "head_dim": hd,
        "is_gqa": is_gqa,
    }
    _SDPA_GQA_PROBE_CACHE[key] = res
    return dict(res)


def sdpa_gqa_needs_repeat_kv(head_dim: int) -> bool:
    """Return True if `head_dim` was probed to hit MATH SDPA under `enable_gqa=True` and needs `repeat_kv`."""
    return int(head_dim or 0) in _SDPA_GQA_FORCE_REPEAT_HEAD_DIMS


def install_sdpa_gqa_repeat_kv_guard(
    model_adapter: Any,
    device: Any,
    *,
    dtype: Any | None = None,
) -> dict[str, Any]:
    """Probe SDPA GQA kernel support and auto-enable `repeat_kv` if `enable_gqa=True` falls back to MATH."""
    global _HF_USE_GQA_PATCHED
    hd = int(getattr(model_adapter, "head_dim", 0) or 0)
    hq = int(getattr(model_adapter, "n_q_heads", 0) or 0)
    hkv = int(getattr(model_adapter, "n_kv_heads", 0) or 0)
    if hd <= 0 or hq <= 0 or hkv <= 0:
        return {"probed": False, "gqa_math_fallback": False, "repeat_kv_fixes": False, "all_math_fallback": False}
    if dtype is None:
        try:
            inner = getattr(model_adapter, "inner", model_adapter)
            p0 = next(inner.parameters(), None)
            if p0 is not None and p0.is_floating_point():
                dtype = p0.dtype
        except Exception:
            dtype = None
    info = probe_sdpa_gqa_math_fallback(
        device,
        dtype=dtype,
        head_dim=hd,
        n_q_heads=hq,
        n_kv_heads=hkv,
    )
    if info.get("repeat_kv_fixes"):
        _SDPA_GQA_FORCE_REPEAT_HEAD_DIMS.add(hd)
        if not _HF_USE_GQA_PATCHED:
            try:
                from transformers.integrations import sdpa_attention as _hf_sdpa  # type: ignore[import-not-found]

                orig_use_gqa = getattr(_hf_sdpa, "use_gqa_in_sdpa", None)
                if callable(orig_use_gqa) and not getattr(orig_use_gqa, "_celeris_gqa_guard", False):
                    def _guarded_use_gqa(attention_mask: Any, key: Any, *args: Any, **kwargs: Any) -> bool:
                        if (
                            getattr(key, "is_cuda", False)
                            and getattr(key, "ndim", 0) >= 4
                            and int(key.shape[-1]) in _SDPA_GQA_FORCE_REPEAT_HEAD_DIMS
                        ):
                            return False
                        return bool(orig_use_gqa(attention_mask, key, *args, **kwargs))

                    _guarded_use_gqa._celeris_gqa_guard = True  # type: ignore[attr-defined]
                    _hf_sdpa.use_gqa_in_sdpa = _guarded_use_gqa
                _HF_USE_GQA_PATCHED = True
            except Exception:
                pass
        log_k = (str(device), hd, "repeat")
        if log_k not in _SDPA_GQA_LOGGED_KEYS:
            _SDPA_GQA_LOGGED_KEYS.add(log_k)
            # Dark Cockpit: healthy auto-fix stays quiet unless CELERIS_VERBOSE_LOGS=1;
            # true MATH SDPA fallback below remains loud unconditionally.
            if os.environ.get("CELERIS_VERBOSE_LOGS", "").strip().lower() in ("1", "true", "yes"):
                print(
                    f"[celeris] SDPA GQA (head_dim={hd}) misses fused kernels under enable_gqa=True -> "
                    f"enabled auto repeat_kv (EFFICIENT_ATTENTION fast path)",
                    flush=True,
                )
    elif info.get("all_math_fallback"):
        log_k = (str(device), hd, "math")
        if log_k not in _SDPA_GQA_LOGGED_KEYS:
            _SDPA_GQA_LOGGED_KEYS.add(log_k)
            print(
                f"[celeris][WARN][MATH_SDPA_FALLBACK] head_dim={hd} on {device} has no fused SDPA kernel "
                f"(FLASH/CUDNN/EFFICIENT unavailable); attention will fall back to O(L^2) MATH SDPA.",
                flush=True,
            )
    return info


def _is_stub_non_fla_linear_layer(model_adapter: Any) -> bool:
    """Detect parameterless stub linear layers (e.g., unit-test `nn.Identity` mocks) on non-FLA hybrids."""
    if bool(getattr(model_adapter, "is_fla_cache_model", False)):
        return False
    layers = getattr(model_adapter, "layers", None)
    if not layers:
        return False
    rec_indices = getattr(model_adapter, "recurrent_layer_indices", ())
    if not rec_indices:
        return False
    for li in rec_indices:
        if li >= len(layers):
            continue
        sub = getattr(layers[li], "linear_attn", None)
        if sub is not None and type(sub).__name__ == "Identity":
            return True
    return False


def _detect_missing_fast_kernels(model_adapter: Any) -> tuple[str, ...]:
    if not bool(getattr(model_adapter, "is_hybrid_attn", False)):
        return ()
    if hasattr(model_adapter, "needs_mamba_ssm"):
        needs_mamba = bool(getattr(model_adapter, "needs_mamba_ssm", False))
    else:
        model = getattr(model_adapter, "model", model_adapter)
        cfg = getattr(model, "config", None)
        mt = str(getattr(cfg, "model_type", "") or "").lower()
        lt: list[str] = []
        for c in (getattr(cfg, "text_config", None), cfg):
            if c is None:
                continue
            for attr in ("layer_types", "layers_block_type"):
                raw_lt = getattr(c, attr, None)
                if isinstance(raw_lt, (list, tuple)) and raw_lt:
                    lt = [str(x).lower() for x in raw_lt]
                    break
            if lt:
                break
        needs_mamba = any("mamba" in t or "ssm" in t for t in lt) or any(
            k in mt for k in ("mamba", "jamba", "zamba", "bamba", "samba", "granitemoehybrid")
        )

    if hasattr(model_adapter, "has_conv1d"):
        needs_conv1d = bool(getattr(model_adapter, "has_conv1d", False)) or _is_stub_non_fla_linear_layer(model_adapter)
    else:
        needs_conv1d = True

    has_conv1d_kernel = _has_module("causal_conv1d")
    if not has_conv1d_kernel and _has_module("triton"):
        try:
            from celeris.triton_conv1d import triton_causal_conv1d_available

            has_conv1d_kernel = triton_causal_conv1d_available()
        except Exception:
            has_conv1d_kernel = False

    missing: list[str] = []
    if needs_mamba:
        has_mamba = _has_module("mamba_ssm")
        if not has_mamba and _has_module("triton"):
            try:
                from celeris.triton_conv1d import triton_mamba2_ssm_available
                from celeris.triton_mamba2_chunk import triton_mamba2_chunk_scan_available

                has_mamba = triton_mamba2_ssm_available() and triton_mamba2_chunk_scan_available()
            except Exception:
                has_mamba = False
        if not has_mamba:
            missing.append("mamba-ssm")
    else:
        if not _has_module("fla"):
            missing.append("flash-linear-attention")
    if needs_conv1d and not has_conv1d_kernel:
        missing.append("causal-conv1d")
    return tuple(missing)


def _detect_attn_impl(model: Any) -> str:
    cfg = getattr(model, "config", None)
    if cfg is None:
        return ""
    for c in (getattr(cfg, "text_config", None), cfg):
        if c is None:
            continue
        impl = getattr(c, "_attn_implementation", None) or getattr(c, "attn_implementation", None)
        if impl:
            return str(impl)
    return ""


def _method_overridden(obj: Any, method_name: str, base_cls: type | None = None) -> bool:
    if obj is None:
        return False
    fn = getattr(type(obj), method_name, None)
    if fn is None or not callable(fn):
        return False
    if base_cls is not None:
        base_fn = getattr(base_cls, method_name, None)
        if fn is base_fn:
            return False
    return True


def inspect_model(
    model_adapter: Any,
    *,
    device: Any,
    backend: Any,
    step_hook: Any | None = None,
) -> ModelInspection:
    """Inspect live PyTorch modules (recursively across full `model` + `inner`), backend type, and hooks."""
    if not hasattr(model_adapter, "is_hybrid_attn"):
        try:
            from celeris.model_adapter import auto_model_adapter

            model_adapter = auto_model_adapter(model_adapter)
        except Exception:
            pass
    root_model = getattr(model_adapter, "model", None)
    inner = getattr(model_adapter, "inner", model_adapter)
    hooked_names: list[str] = []
    has_attn_hooks = False
    has_non_attn_hooks = False
    seen_mod_ids: set[int] = set()

    # Scan full model recursively (catches `lm_head`, `mlp.down_proj`, `gate_proj`, etc.) AND `inner`.
    for root in (root_model, inner):
        if root is None or not hasattr(root, "named_modules"):
            continue
        for name, mod in root.named_modules():
            mid = id(mod)
            if mid in seen_mod_ids:
                continue
            seen_mod_ids.add(mid)
            fh = getattr(mod, "_forward_hooks", None)
            fph = getattr(mod, "_forward_pre_hooks", None)
            unsafe_fh = [cb for cb in (fh.values() if fh else ()) if not getattr(cb, "_celeris_graph_safe", False)]
            unsafe_fph = [cb for cb in (fph.values() if fph else ()) if not getattr(cb, "_celeris_graph_safe", False)]
            if unsafe_fh or unsafe_fph:
                hooked_names.append(name or type(mod).__name__)
                low = name.lower()
                if "attn" in low or "q_proj" in low or "k_proj" in low or "v_proj" in low or "o_proj" in low:
                    has_attn_hooks = True
                else:
                    has_non_attn_hooks = True

    attn_impl = _detect_attn_impl(root_model if root_model is not None else inner)
    is_custom_attn = bool(attn_impl and attn_impl not in _STANDARD_ATTN_IMPLS)

    # Identify backend structurally without requiring manual boolean flags.
    b_cls = type(backend).__name__
    if b_cls == "HybridPagedRecurrentBackend":
        backend_kind = "hybrid_paged_radix"
    elif b_cls == "PureRecurrentStaticBackend":
        backend_kind = "pure_recurrent_static"
    elif b_cls == "PagedRadixBackend" or hasattr(backend, "block_pool"):
        backend_kind = "paged_radix"
    elif b_cls in ("StandardCacheBackend", "HybridNonUniformCacheBackend"):
        backend_kind = "standard"
    else:
        backend_kind = "custom"

    dev_type = getattr(device, "type", str(device)).lower()
    is_cuda = dev_type.startswith("cuda")

    hook_mutates_decode = _method_overridden(step_hook, "on_after_step")
    hook_before = _method_overridden(step_hook, "on_before_step")

    return ModelInspection(
        has_attn_hooks=has_attn_hooks,
        has_non_attn_hooks=has_non_attn_hooks,
        hooked_module_names=tuple(hooked_names),
        attn_implementation=attn_impl,
        is_custom_attn_impl=is_custom_attn,
        is_mrope_vlm=bool(getattr(model_adapter, "is_mrope", False)),
        is_cuda=is_cuda,
        has_flashinfer=_has_flashinfer() if is_cuda else False,
        backend_kind=backend_kind,
        hook_mutates_decode=hook_mutates_decode,
        hook_intercepts_before_step=hook_before,
        is_hybrid_attn=bool(getattr(model_adapter, "is_hybrid_attn", False)),
        head_dim=int(getattr(model_adapter, "head_dim", 0) or 0),
        missing_fast_kernels=_detect_missing_fast_kernels(model_adapter),
        supports_pure_recurrent_static=bool(getattr(model_adapter, "supports_pure_recurrent_static", False)),
        supports_chunked_continuation=bool(getattr(model_adapter, "supports_chunked_continuation", True)),
    )


def negotiate_execution_plan(
    inspection: ModelInspection,
    *,
    perf_mode: PerfMode = "auto",
    temperature: float = 0.0,
    enable_cuda_graph: bool | None = None,
    enable_speculative: bool | None = None,
    chunked_prefill_size: int = 4096,
    async_prefetch: bool = True,
) -> ExecutionPlan:
    """Derive the highest safe acceleration plan from live structural inspection + `perf_mode`."""
    reasons: list[str] = []

    if perf_mode == "eager":
        return ExecutionPlan(
            perf_mode="eager",  # celeris-allow: ExecutionPlan constructor for explicit eager mode
            graph_mode="eager",
            attn_route="custom" if inspection.is_custom_attn_impl else "sdpa",
            speculative_mode="off",
            use_async_prefetch=False,
            use_chunked_prefill=bool(chunked_prefill_size > 0),
            use_radix_prefix=(inspection.backend_kind == "paged_radix"),
            reasons=("perf_mode=eager requested",),
        )

    # 1. Attention routing
    if inspection.is_custom_attn_impl or inspection.backend_kind == "custom":
        attn_route: AttnRoute = "custom"
        reasons.append(f"attn=custom ({inspection.attn_implementation or inspection.backend_kind})")
    elif (
        inspection.backend_kind in ("paged_radix", "hybrid_paged_radix")
        and inspection.has_flashinfer
        and not inspection.has_attn_hooks
    ):
        attn_route = "flashinfer"
    else:
        attn_route = "sdpa"

    # 2. CUDA Graph routing (Full -> Piecewise -> Eager)
    if enable_cuda_graph is False:
        graph_mode: GraphMode = "eager"
        reasons.append("cuda_graph disabled")
    elif not inspection.is_cuda:
        graph_mode = "eager"
        reasons.append("non-CUDA -> eager")
    elif perf_mode == "piecewise":
        graph_mode = "piecewise"
        reasons.append("perf_mode=piecewise requested")
    elif (
        inspection.is_hybrid_attn
        or inspection.supports_pure_recurrent_static
        or inspection.backend_kind in ("hybrid_paged_radix", "pure_recurrent_static")
    ):
        no_unsafe_hooks = not (
            inspection.has_non_attn_hooks
            or inspection.has_attn_hooks
            or inspection.is_custom_attn_impl
            or inspection.hook_intercepts_before_step
        )
        if no_unsafe_hooks and inspection.backend_kind in ("hybrid_paged_radix", "pure_recurrent_static"):
            graph_mode = "full"
            if inspection.missing_fast_kernels:
                reasons.append(f"missing fast kernels ({', '.join(inspection.missing_fast_kernels)})")
        else:
            graph_mode = "piecewise"
            reasons.append("hybrid attn -> piecewise")
            if inspection.missing_fast_kernels:
                reasons.append(f"missing fast kernels ({', '.join(inspection.missing_fast_kernels)})")
    elif (
        inspection.has_non_attn_hooks
        or inspection.has_attn_hooks
        or inspection.is_custom_attn_impl
        or inspection.backend_kind != "paged_radix"
        or inspection.hook_intercepts_before_step
    ):
        graph_mode = "piecewise"
        if inspection.has_non_attn_hooks:
            reasons.append(f"non-attn hooks ({inspection.hooked_module_names[:2]}) -> piecewise")
        elif inspection.backend_kind == "standard" and not (
            inspection.has_attn_hooks or inspection.is_custom_attn_impl or inspection.hook_intercepts_before_step
        ):
            reasons.append("standard KV cache -> piecewise")
        else:
            reasons.append("custom attn/hooks -> piecewise")
    else:
        graph_mode = "full"

    # 3. Speculative decoding (Prompt-Lookup lossless exact greedy verify; runtime-gated to small B)
    if perf_mode == "benchmark":
        spec_mode: SpecMode = "off"
        reasons.append("benchmark disables spec")
    elif enable_speculative is False:
        spec_mode = "off"
    elif float(temperature) > 0.0:
        spec_mode = "off"
        if enable_speculative is True:
            reasons.append("temp>0 disables spec")
    elif (
        inspection.is_hybrid_attn
        or inspection.supports_pure_recurrent_static
        or inspection.backend_kind in ("hybrid_paged_radix", "pure_recurrent_static")
    ):
        # HybridPagedRecurrentBackend & PureRecurrentStaticBackend support exact B==1 lossless
        # Prompt-Lookup speculative verify+rollback whenever the model supports T>1 continuation!
        if (
            inspection.backend_kind in ("hybrid_paged_radix", "pure_recurrent_static")
            and inspection.supports_chunked_continuation
            and not inspection.hook_mutates_decode
            and not inspection.hook_intercepts_before_step
        ):
            spec_mode = "prompt_lookup"
        else:
            spec_mode = "off"
            reasons.append("hybrid rec-state disables spec")
    elif inspection.backend_kind == "custom" or inspection.hook_mutates_decode:
        spec_mode = "off"
        if enable_speculative is True:
            reasons.append("custom backend/hook disables spec")
    elif enable_speculative is True:
        spec_mode = "prompt_lookup"
    else:
        spec_mode = "prompt_lookup"

    return ExecutionPlan(
        perf_mode=perf_mode,
        graph_mode=graph_mode,
        attn_route=attn_route,
        speculative_mode=spec_mode,
        use_async_prefetch=bool(async_prefetch),
        use_chunked_prefill=bool(chunked_prefill_size > 0),
        use_radix_prefix=(
            inspection.backend_kind == "paged_radix"
            and not inspection.is_hybrid_attn
            and not inspection.supports_pure_recurrent_static
        ),
        reasons=tuple(reasons),
    )
