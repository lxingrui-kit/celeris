"""Single Source of Truth for model/config/layer/cache geometry introspection (`celeris.model_spec`).

Eliminates duplicated `getattr(cfg, ...)` attribute-guessing across `model_adapter.py`,
`paged_radix.py`, `token_budget.py`, `engine.py`, and downstream user code:
  - One canonical `resolve_text_config` / `extract_model_layers` / `get_layer_attn_module` /
    `get_layer_recurrent_module` / `extract_mamba_dims` / `model_has_mamba_ssm` /
    `is_mamba_pytorch_fallback` / `recommended_prefill_chunk_size`.
  - One immutable `ModelGeometrySpec` (`@dataclass(frozen=True, slots=True)`) exposed on
    `adapter.geometry` and `engine.geometry`.
  - Live-Probe-First: `measure_live_cache_geometry(cache)` reads exact tensor shapes/dtypes
    directly from a live `B=1` forward cache, so unseen HF config field names can NEVER cause
    silent under-estimation or `2 MiB/layer` fallback guesses!
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence


_NON_KV_RECURRENT_TOKENS = (
    "linear_attn",
    "linearattn",
    "linearattention",
    "gateddeltanet",
    "deltanet",
    "mamba",
    "ssm",
    "rwkv",
    "gla",
    "hgrn",
    "retnet",
    "kda",
    "comba",
    "mesa",
    "gsa",
    "abc",
    "rodimus",
    "lightnet",
    "shortconv",
    "kalman",
    "raven",
    "momattention",
)

_MAMBA_MODEL_TYPE_TOKENS = (
    "mamba",
    "granitemoehybrid",
    "bamba",
    "jamba",
    "zamba",
    "falcon_h1",
    "nemotron_h",
)

_KV_LAYER_TYPE_EXACT = frozenset({"attention", "self_attention", "swa", "mha", "gqa", "mqa", "mla"})
_RECURRENT_LAYER_TYPE_EXACT = frozenset({"conv", "shortconv", "hybrid"})
_RECURRENT_LAYER_TYPE_SUBSTRS = (
    "linear",
    "mamba",
    "ssm",
    "delta",
    "gla",
    "rwkv",
    "hgrn",
    "retnet",
    "kda",
    "comba",
    "mesa",
    "conv",
    "hybrid",
    "gsa",
    "abc",
    "rodimus",
    "lightnet",
    "kalman",
    "raven",
)


def is_kv_layer_type(layer_type: Any) -> bool:
    """Single Source of Truth: return True iff a `layer_types` entry allocates O(T) KV cache (full OR sliding)."""
    t = str(layer_type or "").lower().strip()
    if not t:
        return False
    return ("full" in t) or ("sliding" in t) or (t in _KV_LAYER_TYPE_EXACT)


def is_recurrent_layer_type(layer_type: Any) -> bool:
    """Single Source of Truth: return True iff a `layer_types` entry allocates O(1) recurrent/conv/SSM state."""
    t = str(layer_type or "").lower().strip()
    if not t:
        return False
    if t in _RECURRENT_LAYER_TYPE_EXACT:
        return True
    return any(tok in t for tok in _RECURRENT_LAYER_TYPE_SUBSTRS)


def resolve_text_config(model_or_config: Any) -> tuple[Any, Any]:
    """Return `(root_cfg, text_sub_cfg)` cleanly for any model, adapter, or HF config object."""
    if model_or_config is None:
        return None, None
    cfg = getattr(model_or_config, "config", model_or_config)
    if hasattr(model_or_config, "model") and hasattr(model_or_config, "layers"):
        cfg = getattr(model_or_config.model, "config", cfg)
    sub_cfg = getattr(cfg, "text_config", None) or getattr(cfg, "llm_config", None) or cfg
    return cfg, sub_cfg


def extract_model_layers(model_or_config: Any) -> Any | None:
    """Return the `ModuleList` of transformer/hybrid layers from a model or adapter, or `None`."""
    if model_or_config is None:
        return None
    if hasattr(model_or_config, "layers"):
        lyrs = getattr(model_or_config, "layers", None)
        if lyrs is not None:
            return lyrs
    for attr in ("model", "transformer", "backbone"):
        sub = getattr(model_or_config, attr, None)
        if sub is None:
            continue
        lyrs = getattr(sub, "layers", None) or getattr(sub, "h", None)
        if lyrs is not None:
            return lyrs
        lm = getattr(sub, "language_model", None)
        if lm is not None:
            lm_inner = getattr(lm, "model", None) or lm
            lyrs = getattr(lm_inner, "layers", None) or getattr(lm_inner, "h", None)
            if lyrs is not None:
                return lyrs
    return None


def _is_kv_attn_submodule(sub: Any) -> bool:
    if sub is None:
        return False
    cls_name = type(sub).__name__
    cls_low = cls_name.lower()
    if any(tok in cls_low for tok in _NON_KV_RECURRENT_TOKENS):
        return False
    return ("attn" in cls_low) or ("attention" in cls_low)


def get_layer_attn_module(layer: Any) -> Any | None:
    """Return the Full/Sliding KV attention submodule of `layer` (handles `self_attn`, `mixer`, `attn`)."""
    if layer is None:
        return None
    sa = getattr(layer, "self_attn", None)
    if sa is not None and _is_kv_attn_submodule(sa):
        return sa
    if sa is not None and getattr(layer, "mixer", None) is None and getattr(layer, "attn", None) is None:
        # Standard HF layers whose `self_attn` class name may omit 'attn'
        cls_low = type(sa).__name__.lower()
        if not any(tok in cls_low for tok in _NON_KV_RECURRENT_TOKENS):
            return sa
    for attr in ("mixer", "attn"):
        cand = getattr(layer, attr, None)
        if cand is not None and _is_kv_attn_submodule(cand):
            return cand
    return None


def get_layer_recurrent_module(layer: Any) -> Any | None:
    """Return the recurrent/SSM/linear-attention submodule of `layer` (if any)."""
    if layer is None:
        return None
    for attr in ("linear_attn", "mamba", "ssm"):
        sub = getattr(layer, attr, None)
        if sub is not None:
            return sub
    for attr in ("mixer", "attn", "self_attn"):
        sub = getattr(layer, attr, None)
        if sub is None:
            continue
        cls_low = type(sub).__name__.lower()
        if any(tok in cls_low for tok in _NON_KV_RECURRENT_TOKENS):
            return sub
        if hasattr(sub, "ssm_state_size") or (hasattr(sub, "D") and (hasattr(sub, "A_log") or hasattr(sub, "dt_bias"))):
            return sub
    return None


def extract_mamba_dims(model_or_config: Any) -> tuple[int, int, int]:
    """Return `(n_heads, head_dim, d_state)` across ALL HF Mamba2/Hybrid naming conventions.

    Unifies:
      - Granite-4.0-H / Falcon-H1: `mamba_n_heads`, `mamba_d_head`, `mamba_d_state`
      - Nemotron-H: `mamba_num_heads`, `mamba_head_dim`, `ssm_state_size`
      - Pure Mamba-2/3: `num_heads`, `head_dim`, `state_size`
    """
    _cfg, sub_cfg = resolve_text_config(model_or_config)
    if sub_cfg is None:
        return 0, 0, 0
    m_h = int(getattr(sub_cfg, "mamba_n_heads", 0) or getattr(sub_cfg, "mamba_num_heads", 0) or 0)
    m_dh = int(getattr(sub_cfg, "mamba_d_head", 0) or getattr(sub_cfg, "mamba_head_dim", 0) or 0)
    m_ds = int(getattr(sub_cfg, "mamba_d_state", 0) or getattr(sub_cfg, "ssm_state_size", 0) or 0)
    if m_h > 0 and m_dh > 0 and m_ds > 0:
        return m_h, m_dh, m_ds
    # Pure Mamba-2/3 configs (`Mamba2Config` / `Mamba3Config`)
    m2_h = int(getattr(sub_cfg, "num_heads", 0) or 0)
    m2_dh = int(getattr(sub_cfg, "head_dim", 0) or 0)
    m2_ds = int(getattr(sub_cfg, "state_size", 0) or 0)
    if m2_h > 0 and m2_dh > 0 and m2_ds > 0:
        return m2_h, m2_dh, m2_ds
    return m_h, m_dh, m_ds


def model_has_mamba_ssm(model_or_config: Any, layers: Any | None = None) -> bool:
    """Single authoritative check for whether a model/config/adapter uses Mamba/Mamba2/SSM layers."""
    if model_or_config is None:
        return False
    if bool(getattr(model_or_config, "needs_mamba_ssm", False)):
        return True
    cfg, sub_cfg = resolve_text_config(model_or_config)
    m_h, _m_dh, m_ds = extract_mamba_dims(sub_cfg)
    if m_h > 0 and m_ds > 0:
        return True
    for c in (sub_cfg, cfg):
        if c is None:
            continue
        mt = str(getattr(c, "model_type", "") or "").lower()
        if any(tok in mt for tok in _MAMBA_MODEL_TYPE_TOKENS):
            return True
        for attr in ("layer_types", "layers_block_type"):
            lt = getattr(c, attr, None)
            if isinstance(lt, (list, tuple)) and any(
                "mamba" in str(x).lower() or "ssm" in str(x).lower() for x in lt
            ):
                return True
    lyrs = layers if layers is not None else extract_model_layers(model_or_config)
    if lyrs is not None:
        for lyr in lyrs:
            if getattr(lyr, "mamba", None) is not None or getattr(lyr, "ssm", None) is not None:
                return True
            mx = getattr(lyr, "mixer", None)
            if mx is not None and ("mamba" in type(mx).__name__.lower() or hasattr(mx, "ssm_state_size")):
                return True
    return False


def is_mamba_pytorch_fallback(model_or_config: Any, *, device: Any = None) -> bool:
    """Return True iff `model_or_config` has Mamba/SSM layers AND neither native `mamba_ssm` nor Triton SSD is active."""
    if not model_has_mamba_ssm(model_or_config):
        return False
    try:
        from celeris.triton_conv1d import has_native_mamba_ssm

        if has_native_mamba_ssm():
            return False
    except Exception:
        pass
    try:
        from celeris.triton_mamba2_chunk import triton_mamba2_chunk_scan_available

        if triton_mamba2_chunk_scan_available(device=device):
            return False
    except Exception:
        pass
    return True


def recommended_prefill_chunk_size(
    model_or_config: Any,
    *,
    device: Any = None,
    default_chunk: int = 2048,
    min_chunk: int = 128,
) -> int:
    """Continuous physics-based prefill chunk size keeping transient activations within live VRAM headroom.

    Adapts automatically to ANY GPU (8G RTX 5070, 22G L4, 40G/80G A100, 96G PRO6000, 170HX) with
    ZERO hardcoded GPU-tier ladders:
      1. Caps PyTorch Mamba2 fallback and wide-head Mamba2 (`n_heads * d_state >= 8192`) at `512`.
      2. On CUDA, measures live free VRAM (`free + (reserved - allocated)`) and estimates per-token
         transient prefill workspace from `hidden_size` & `intermediate_size` (MLP + FLA/GDN/Attn
         chunk scratch), sizing `chunk_size` to stay within ~25% of current free headroom and
         rounding down to a power-of-2 multiple of `128` in `[min_chunk, default_chunk]`.
    """
    cap = max(int(min_chunk), int(default_chunk))
    if is_mamba_pytorch_fallback(model_or_config, device=device):
        cap = min(cap, 512)
    m_h, _m_dh, m_ds = extract_mamba_dims(model_or_config)
    if m_h > 0 and m_ds > 0 and (m_h * m_ds) >= 8192:
        cap = min(cap, 512)

    try:
        from celeris.capacity.vram_probe import VramProbe, resolve_cuda_device

        dev = resolve_cuda_device(device, fallback_obj=model_or_config)
        snap = VramProbe.snapshot(dev) if dev is not None else None
        if snap is not None and snap.raw_free_gib > 0.0:
            eff_free_b = int(snap.raw_free_gib * float(1024 ** 3))
            _cfg, sub_cfg = resolve_text_config(model_or_config)
            hid = int(getattr(sub_cfg, "hidden_size", 0) or 4096)
            inter = int(getattr(sub_cfg, "intermediate_size", 0) or (hid * 3))
            # Transient prefill workspace per token: SwiGLU MLP (~4x intermediate in bf16/fp32)
            # + recurrent/FLA chunk scratch (~8x hidden in fp32). For Qwen3.5-9B (hid=4096,
            # inter=12288), ~480 KiB/tok -> 2048 tok ≈ 0.96 GiB, 512 tok ≈ 240 MiB.
            bytes_per_tok = max(65536, 4 * inter * 4 + 8 * hid * 4)
            budget_b = max(bytes_per_tok * int(min_chunk), int(eff_free_b * 0.25))
            raw_toks = max(int(min_chunk), min(cap, budget_b // bytes_per_tok))
            # Quantize down to a clean power-of-2 multiple of 128 (`128, 256, 512, 1024, 2048, 4096`)
            p2 = int(min_chunk)
            while (p2 * 2) <= raw_toks:
                p2 *= 2
            cap = min(cap, p2)
    except Exception:
        pass
    return max(int(min_chunk), int(cap))


def measure_live_cache_geometry(
    cache_obj: Any,
) -> tuple[tuple[int, ...], tuple[int, ...], float, float, dict[int, Any]]:
    """Measure exact `(fa_layers, rec_layers, rec_bytes_per_slot, kv_bytes_per_token, rec_specs)` from a live `B=1` cache.

    Zero config guessing: inspects the actual PyTorch tensors produced by a live forward pass!
    """
    if cache_obj is None:
        return (), (), 0.0, 0.0, {}
    import torch  # type: ignore[import-not-found]
    from celeris.state_tree import cache_num_layers, extract_layer_leaves

    fa_layers: list[int] = []
    rec_layers: list[int] = []
    rec_total_b = 0.0
    kv_bpt_total = 0.0
    rec_specs: dict[int, Any] = {}
    n_layers = cache_num_layers(cache_obj)

    for li in range(n_layers):
        conv_leaves, rec_leaves, attn_spec, schemas = extract_layer_leaves(cache_obj, li)
        conv_d: dict[Any, tuple[tuple[int, ...], Any]] = {}
        rec_d: dict[Any, tuple[tuple[int, ...], Any]] = {}
        for k, t in conv_leaves.items():
            if torch.is_tensor(t) and t.ndim >= 2 and int(t.shape[0]) > 0:
                rec_total_b += float(t.numel() * t.element_size()) / float(int(t.shape[0]))
                conv_d[k] = (tuple(int(d) for d in t.shape[1:]), t.dtype)
        for k, t in rec_leaves.items():
            if torch.is_tensor(t) and t.ndim >= 2 and int(t.shape[0]) > 0:
                rec_total_b += float(t.numel() * t.element_size()) / float(int(t.shape[0]))
                rec_d[k] = (tuple(int(d) for d in t.shape[1:]), t.dtype)
        if conv_d or rec_d:
            rec_layers.append(li)
            rec_specs[li] = (conv_d, rec_d, schemas)
        if attn_spec is not None and len(attn_spec.tensors) >= 2:
            k_t, v_t = attn_spec.tensors[0], attn_spec.tensors[1]
            sdim = int(attn_spec.seq_dim)
            if (
                torch.is_tensor(k_t)
                and torch.is_tensor(v_t)
                and k_t.ndim > sdim
                and int(k_t.shape[0]) > 0
                and int(k_t.shape[sdim]) > 0
            ):
                fa_layers.append(li)
                b_sz = float(int(k_t.shape[0]))
                t_len = float(int(k_t.shape[sdim]))
                kv_bpt_total += float(k_t.numel() * k_t.element_size() + v_t.numel() * v_t.element_size()) / (b_sz * t_len)

    return tuple(fa_layers), tuple(rec_layers), rec_total_b, kv_bpt_total, rec_specs


def bind_paged_attention_modules(
    layers: Sequence[Any],
    layer_indices: Sequence[int] | None,
    cache: Any,
    backend: Any,
    bound_modules: list[Any],
    orig_attn_impls: list[tuple[Any, Any]],
) -> None:
    """Shared paged-attention module binding for both `PagedRadixBackend` and `HybridPagedRecurrentBackend`."""
    if not bound_modules:
        seen_cfg: set[int] = set()
        idxs = list(layer_indices) if layer_indices is not None else list(range(len(layers)))
        for li in idxs:
            if li < 0 or li >= len(layers):
                continue
            sa = get_layer_attn_module(layers[li])
            if sa is None:
                continue
            cfg = getattr(sa, "config", None)
            if cfg is not None and id(cfg) not in seen_cfg:
                seen_cfg.add(id(cfg))
                orig = getattr(cfg, "_attn_implementation", None)
                if orig != "celeris_paged":
                    orig_attn_impls.append((cfg, orig))
                    cfg._attn_implementation = "celeris_paged"
            sa._celeris_orig_attn_impl = orig_attn_impls[0][1] if orig_attn_impls else "sdpa"
            bound_modules.append(sa)
    for sa in bound_modules:
        sa._celeris_paged_cache = cache
        sa._celeris_paged_backend = backend


@dataclass(frozen=True, slots=True)
class ModelGeometrySpec:
    """Immutable Single Source of Truth for a model's layer topology & memory geometry."""

    model_type: str
    n_layers: int
    full_attn_layer_indices: tuple[int, ...]
    recurrent_layer_indices: tuple[int, ...]
    is_hybrid_attn: bool
    is_pure_recurrent: bool
    has_mamba_ssm: bool
    mamba_n_heads: int
    mamba_head_dim: int
    mamba_d_state: int
    n_q_heads: int
    n_kv_heads: int
    head_dim: int
    kv_bytes_per_token: float
    rec_bytes_per_slot: float
    recommended_prefill_chunk: int
    live_verified: bool = False
    rec_state_specs: dict[int, Any] = field(default_factory=dict)


def inspect_model_geometry(
    model_or_config: Any,
    *,
    kv_dtype: Any = None,
    device: Any = None,
    measured_rec_bytes: float = 0.0,
    measured_kv_bpt: float = 0.0,
    rec_state_specs: dict[int, Any] | None = None,
    live_verified: bool = False,
) -> ModelGeometrySpec:
    """Build a canonical `ModelGeometrySpec` from a model, adapter, or HF config (live measurements override guesses)."""
    from celeris.token_budget import (
        _is_pure_recurrent_model,
        estimate_kv_bytes_per_token,
        estimate_recurrent_state_bytes_per_slot,
    )

    cfg, sub_cfg = resolve_text_config(model_or_config)
    mt = str(getattr(sub_cfg, "model_type", "") or getattr(cfg, "model_type", "") or "").lower()
    lyrs = extract_model_layers(model_or_config)

    n_layers = int(
        getattr(model_or_config, "n_layers", 0)
        or getattr(sub_cfg, "num_hidden_layers", 0)
        or getattr(sub_cfg, "n_layer", 0)
        or (len(lyrs) if lyrs is not None else 0)
    )
    fa_idx = tuple(int(i) for i in (getattr(model_or_config, "full_attn_layer_indices", ()) or ()))
    rec_idx = tuple(int(i) for i in (getattr(model_or_config, "recurrent_layer_indices", ()) or ()))
    if not fa_idx and not rec_idx and lyrs is not None:
        fa_l: list[int] = []
        rec_l: list[int] = []
        for li, lyr in enumerate(lyrs):
            if get_layer_attn_module(lyr) is not None:
                fa_l.append(li)
            if get_layer_recurrent_module(lyr) is not None:
                rec_l.append(li)
        fa_idx = tuple(fa_l)
        rec_idx = tuple(rec_l)

    is_pure_rec = bool(_is_pure_recurrent_model(model_or_config)) or (bool(rec_idx) and not fa_idx)
    is_hybrid = bool(getattr(model_or_config, "is_hybrid_attn", False)) or bool(rec_idx) or is_pure_rec
    has_mamba = model_has_mamba_ssm(model_or_config, layers=lyrs)
    m_h, m_dh, m_ds = extract_mamba_dims(sub_cfg)

    n_q = int(getattr(model_or_config, "n_q_heads", 0) or getattr(sub_cfg, "num_attention_heads", 0) or 0)
    n_kv = int(getattr(model_or_config, "n_kv_heads", 0) or getattr(sub_cfg, "num_key_value_heads", 0) or n_q)
    h_dim = int(getattr(model_or_config, "head_dim", 0) or getattr(sub_cfg, "head_dim", 0) or 0)
    if h_dim <= 0 and n_q > 0:
        hid = int(getattr(sub_cfg, "hidden_size", 0) or 0)
        if hid > 0:
            h_dim = hid // n_q

    est_kv = estimate_kv_bytes_per_token(model_or_config, kv_dtype=kv_dtype, overhead_factor=1.0)
    est_rec = estimate_recurrent_state_bytes_per_slot(model_or_config, overhead_factor=1.0)
    eff_kv = float(measured_kv_bpt) if float(measured_kv_bpt) > 0.0 else float(est_kv)
    eff_rec = float(measured_rec_bytes) if float(measured_rec_bytes) > 0.0 else float(est_rec)

    rec_chunk = recommended_prefill_chunk_size(model_or_config, device=device)

    return ModelGeometrySpec(
        model_type=mt,
        n_layers=n_layers,
        full_attn_layer_indices=fa_idx,
        recurrent_layer_indices=rec_idx,
        is_hybrid_attn=is_hybrid,
        is_pure_recurrent=is_pure_rec,
        has_mamba_ssm=has_mamba,
        mamba_n_heads=m_h,
        mamba_head_dim=m_dh,
        mamba_d_state=m_ds,
        n_q_heads=n_q,
        n_kv_heads=n_kv,
        head_dim=h_dim,
        kv_bytes_per_token=eff_kv,
        rec_bytes_per_slot=eff_rec,
        recommended_prefill_chunk=rec_chunk,
        live_verified=bool(live_verified),
        rec_state_specs=dict(rec_state_specs) if rec_state_specs else {},
    )
