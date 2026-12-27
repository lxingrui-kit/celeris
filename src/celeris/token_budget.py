"""Length-invariant token-budget batching and VRAM-derived KV budget estimation.

Solves variable-length benchmark oscillation (e.g., LongBench 2K–32K sub-tasks,
multi-duration video prompts, or multi-turn agent traces) where fixed sequence-count
`batch_size` either wastes minutes ramping up on short tasks or OOMs on long tasks:

  - `estimate_kv_bytes_per_token`: derives per-token KV cache memory directly from any
    HF model/config/adapter (supports GQA, MQA, MLA, and FP8/BF16/FP16/FP32 KV).
  - `estimate_token_budget`: converts live free VRAM into a safe active-token budget.
  - `sort_by_length` / `restore_order`: groups similar lengths to eliminate padding waste
    while preserving exact original output ordering.
  - `pack_waves_by_token_budget`: pure wave packer for `"padded"` (`max_len * B <= T`)
    and `"packed"` (`sum(len) <= T`) execution.
  - `TokenBudgetBatcher`: adaptive wave runner with mid-run CUDA OOM backoff
    (`budget *= 0.75`, zero lost progress) and gentle headroom growth.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Sequence, TypeVar

from celeris.kv_utils import get_attn_dims
from celeris.runtime_hooks import clear_cuda, is_cuda_oom
from celeris.state_tree import cache_num_layers, extract_layer_leaves

T = TypeVar("T")
R = TypeVar("R")

PackMode = Literal["padded", "packed"]


def _dtype_bytes(kv_dtype: Any) -> float:
    if kv_dtype is None:
        return 2.0
    if isinstance(kv_dtype, (int, float)):
        return max(0.5, float(kv_dtype))
    s = str(kv_dtype).lower().strip()
    if any(tok in s for tok in ("fp8", "float8", "e4m3", "e5m2", "int8", "uint8")):
        return 1.0
    if any(tok in s for tok in ("int4", "nf4", "fp4")):
        return 0.5
    if any(tok in s for tok in ("float32", "fp32")):
        return 4.0
    return 2.0


_PURE_RECURRENT_MODEL_TYPE_PREFIXES = (
    "rwkv6",
    "rwkv7",
    "mamba",
    "mamba2",
    "mamba3",
    "log_linear_mamba2",
    "falcon_mamba",
    "gla",
    "delta_net",
    "gated_deltanet",
    "gated_deltaproduct",
    "kda",
    "hgrn",
    "hgrn2",
    "retnet",
    "comba",
    "mesa_net",
    "mom",
    "abc",
    "gsa",
    "gsa2",
    "linear_attn",
    "lightnet",
    "rodimus",
    "precond_gated_deltanet",
    "precond_kda",
    "iso_kdn",
    "gka",
    "raven",
    "samba",
)


def _fla_attn_layer_indices_and_specs(sub_cfg: Any) -> tuple[set[int], list[dict[str, Any]]]:
    """Extract `(full_attn_layer_set, non_empty_specs)` from FLA `config.attn` (dict OR list[AttentionSpec])."""
    attn_cfg = getattr(sub_cfg, "attn", None)
    if attn_cfg is None:
        return set(), []
    raw_specs = [attn_cfg] if isinstance(attn_cfg, dict) else (attn_cfg if isinstance(attn_cfg, (list, tuple)) else [])
    specs: list[dict[str, Any]] = []
    full_layers: set[int] = set()
    for sp in raw_specs:
        if not isinstance(sp, dict):
            continue
        lyrs = sp.get("layers")
        if isinstance(lyrs, (list, tuple)) and len(lyrs) > 0:
            specs.append(sp)
            for idx in lyrs:
                if isinstance(idx, int) and not isinstance(idx, bool):
                    full_layers.add(int(idx))
    return full_layers, specs


def _live_model_layers(model_or_config: Any) -> Any | None:
    if hasattr(model_or_config, "layers"):
        return getattr(model_or_config, "layers", None)
    for attr in ("model", "transformer", "backbone"):
        sub = getattr(model_or_config, attr, None)
        if sub is not None:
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


def _is_pure_recurrent_model(model_or_config: Any) -> bool:
    """Return True iff the model/adapter/config has recurrent/SSM layers and ZERO FullAttn KV layers."""
    if bool(getattr(model_or_config, "supports_pure_recurrent_static", False)):
        return True
    if hasattr(model_or_config, "full_attn_layer_indices") and hasattr(model_or_config, "recurrent_layer_indices"):
        fa_idx = getattr(model_or_config, "full_attn_layer_indices", ())
        rec_idx = getattr(model_or_config, "recurrent_layer_indices", ())
        if len(rec_idx) > 0:
            return len(fa_idx) == 0
    cfg = getattr(model_or_config, "config", model_or_config)
    if hasattr(model_or_config, "model") and hasattr(model_or_config, "layers"):
        cfg = getattr(model_or_config.model, "config", cfg)
    sub_cfg = getattr(cfg, "text_config", None) or getattr(cfg, "llm_config", None) or cfg
    layer_types = getattr(sub_cfg, "layer_types", None) or getattr(sub_cfg, "layers_block_type", None)
    if isinstance(layer_types, (list, tuple)) and len(layer_types) > 0:
        n_full = sum(
            1 for t in layer_types if ("full" in str(t).lower()) or (str(t).lower().strip() == "attention")
        )
        n_rec = sum(
            1
            for t in layer_types
            if any(
                k in str(t).lower()
                for k in ("linear", "mamba", "ssm", "delta", "gla", "rwkv", "hgrn", "retnet", "kda", "comba", "mesa")
            )
        )
        return n_rec > 0 and n_full == 0
    full_fla_layers, _ = _fla_attn_layer_indices_and_specs(sub_cfg)
    has_hybrid_attn_layers = len(full_fla_layers) > 0
    if has_hybrid_attn_layers:
        return False
    mt_low = str(getattr(sub_cfg, "model_type", "") or getattr(cfg, "model_type", "") or "").lower()
    if any(mt_low == tok or mt_low.startswith(tok + "_") for tok in _PURE_RECURRENT_MODEL_TYPE_PREFIXES):
        return True
    # Live module fallback for unregistered FLA/recurrent models
    live_layers = _live_model_layers(model_or_config)
    if live_layers is not None and len(live_layers) > 0:
        try:
            from celeris.model_adapter import _FLA_KV_ATTN_CLASS_NAMES, _is_fla_obj

            if _is_fla_obj(model_or_config) or any(
                _is_fla_obj(getattr(live_layers[0], a, None)) for a in ("attn", "mixer", "self_attn")
            ):
                n_full_live = 0
                n_rec_live = 0
                for lyr in live_layers:
                    sub = getattr(lyr, "attn", None) or getattr(lyr, "mixer", None) or getattr(lyr, "self_attn", None)
                    if sub is None:
                        continue
                    if type(sub).__name__ in _FLA_KV_ATTN_CLASS_NAMES:
                        n_full_live += 1
                    elif _is_fla_obj(sub):
                        n_rec_live += 1
                return n_rec_live > 0 and n_full_live == 0
        except Exception:
            pass
    return False


def estimate_kv_bytes_per_token(
    model_or_config: Any,
    *,
    kv_dtype: Any = None,
    overhead_factor: float = 1.25,
) -> float:
    """Estimate total KV-cache bytes per active token across all layers (with safety margin).

    Supports standard MHA/GQA/MQA (`2 * n_layers * n_kv_heads * head_dim`), DeepSeek-style
    MLA (`n_layers * (kv_lora_rank + qk_rope_head_dim)`), FLA hybrid `config.attn` (dict or list),
    and returns `0.0` for pure-recurrent / pure-SSM models that carry zero O(T) KV cache.
    """
    if _is_pure_recurrent_model(model_or_config):
        return 0.0
    cfg = getattr(model_or_config, "config", model_or_config)
    if hasattr(model_or_config, "model") and hasattr(model_or_config, "layers"):
        # ModelAdapter passed directly
        cfg = getattr(model_or_config.model, "config", cfg)
    sub_cfg = getattr(cfg, "text_config", None) or getattr(cfg, "llm_config", None) or cfg

    n_layers = int(getattr(sub_cfg, "num_hidden_layers", 0) or getattr(sub_cfg, "n_layer", 0) or 0)
    live_layers = _live_model_layers(model_or_config)
    if n_layers <= 0 and live_layers is not None:
        try:
            n_layers = len(live_layers)
        except Exception:
            n_layers = 0
    if n_layers <= 0:
        n_layers = 32

    # Hybrid Linear/GDN/Mamba + FullAttn models only store O(T) KV cache on full-attention layers.
    kv_layers = n_layers
    full_fla_layers, fla_attn_specs = _fla_attn_layer_indices_and_specs(sub_cfg)
    adapter_fa = getattr(model_or_config, "full_attn_layer_indices", None)
    if isinstance(adapter_fa, (list, tuple)) and len(adapter_fa) > 0:
        kv_layers = len(adapter_fa)
    else:
        layer_types = getattr(sub_cfg, "layer_types", None) or getattr(sub_cfg, "layers_block_type", None)
        if isinstance(layer_types, (list, tuple)) and len(layer_types) > 0:
            n_full_lt = sum(
                1
                for t in layer_types
                if ("full" in str(t).lower()) or (str(t).lower().strip() == "attention")
            )
            if 0 < n_full_lt < len(layer_types):
                kv_layers = n_full_lt
        elif full_fla_layers:
            kv_layers = len(full_fla_layers)
        else:
            fa_int = int(getattr(sub_cfg, "full_attention_interval", 0) or 0)
            if fa_int > 1:
                kv_layers = max(1, n_layers // fa_int)

    elem_b = _dtype_bytes(kv_dtype)
    kv_lora = getattr(sub_cfg, "kv_lora_rank", None)
    rope_hd = getattr(sub_cfg, "qk_rope_head_dim", None)
    if kv_lora is not None and rope_hd is not None:
        raw_bytes = float(kv_layers) * float(int(kv_lora) + int(rope_hd)) * elem_b
        return max(64.0, raw_bytes * float(overhead_factor))

    n_kv = int(
        getattr(sub_cfg, "num_key_value_heads", 0)
        or getattr(sub_cfg, "num_attention_heads", 0)
        or getattr(sub_cfg, "n_head", 0)
        or 0
    )
    head_dim = int(getattr(sub_cfg, "head_dim", 0) or 0)
    hidden = int(getattr(sub_cfg, "hidden_size", 0) or getattr(sub_cfg, "n_embd", 0) or 0)
    if n_kv <= 0 and fla_attn_specs:
        sp0 = fla_attn_specs[0]
        sp_nq = int(sp0.get("num_heads", 0) or 0)
        n_kv = int(sp0.get("num_kv_heads", 0) or sp_nq)
        head_dim = int(sp0.get("head_dim", 0) or (hidden // max(1, sp_nq) if (hidden > 0 and sp_nq > 0) else head_dim))
    if head_dim <= 0:
        n_q = int(getattr(sub_cfg, "num_attention_heads", 0) or getattr(sub_cfg, "n_head", 0) or 0)
        if hidden > 0 and n_q > 0:
            head_dim = hidden // n_q
    if (n_kv <= 0 or head_dim <= 0) and hasattr(model_or_config, "n_kv_heads") and hasattr(model_or_config, "head_dim"):
        n_kv = n_kv or int(getattr(model_or_config, "n_kv_heads", 0) or 0)
        head_dim = head_dim or int(getattr(model_or_config, "head_dim", 0) or 0)
    if (n_kv <= 0 or head_dim <= 0) and hasattr(model_or_config, "named_modules"):
        try:
            _, _, n_kv_d, head_dim_d = get_attn_dims(model_or_config)
            n_kv = n_kv or int(n_kv_d)
            head_dim = head_dim or int(head_dim_d)
        except Exception:
            pass
    if n_kv <= 0:
        n_kv = 8
    if head_dim <= 0:
        head_dim = 128

    raw_bytes = 2.0 * float(kv_layers) * float(n_kv) * float(head_dim) * elem_b
    return max(64.0, raw_bytes * float(overhead_factor))


def _estimate_live_recurrent_layer_bytes(sub: Any, *, state_dtype_bytes: float) -> float:
    """Estimate O(1) recurrent state bytes from a live recurrent/SSM module's structural attributes."""
    if sub is None:
        return 0.0
    # Mamba-1 / Mamba-2 / Mamba-3 / SSM layers
    d_state = int(
        getattr(sub, "ssm_state_size", 0)
        or getattr(sub, "d_state", 0)
        or getattr(sub, "state_size", 0)
        or 0
    )
    if d_state > 0:
        nh = int(getattr(sub, "num_heads", 0) or getattr(sub, "n_heads", 0) or 0)
        hd = int(getattr(sub, "head_dim", 0) or getattr(sub, "d_head", 0) or 0)
        if nh > 0 and hd > 0:
            return float(nh) * float(hd) * float(d_state) * float(state_dtype_bytes)
        d_inner = int(getattr(sub, "intermediate_size", 0) or getattr(sub, "d_inner", 0) or 0)
        if d_inner > 0:
            return float(d_inner) * float(d_state) * float(state_dtype_bytes)

    # Linear attention / GDN / KDA / GLA / RetNet / MesaNet / Comba / RWKV layers
    nh = int(getattr(sub, "num_v_heads", 0) or getattr(sub, "num_heads", 0) or 0)
    dk = int(getattr(sub, "head_k_dim", 0) or getattr(sub, "head_dim", 0) or 0)
    dv = int(getattr(sub, "head_v_dim", 0) or getattr(sub, "head_dim", 0) or 0)
    if nh > 0 and (dk <= 0 or dv <= 0):
        k_dim = int(getattr(sub, "key_dim", 0) or 0)
        v_dim = int(getattr(sub, "value_dim", 0) or 0)
        if dk <= 0 and k_dim > 0:
            dk = k_dim // nh
        if dv <= 0 and v_dim > 0:
            dv = v_dim // nh
    if nh > 0 and dk > 0 and dv > 0:
        cls_low = type(sub).__name__.lower()
        if "mesa" in cls_low or "precond" in cls_low:
            # Dual matrix states `(h_kk [H, K, K], h_kv [H, K, V])`
            return float(nh) * float(dk * dk + dk * dv) * float(state_dtype_bytes)
        return float(nh) * float(dk) * float(dv) * float(state_dtype_bytes)
    return 0.0


def estimate_recurrent_state_bytes_per_slot(
    model_or_config: Any,
    *,
    state_dtype_bytes: float = 4.0,
    overhead_factor: float = 1.25,
) -> float:
    """Estimate O(1) per-slot recurrent/SSM state bytes for hybrid/pure-linear models (GDN, KDA, Mamba-1/2/3, RWKV, GLA).

    Returns `0.0` for pure Full-Attention transformers so dense models incur zero budget penalty.
    """
    cfg = getattr(model_or_config, "config", model_or_config)
    if hasattr(model_or_config, "model") and hasattr(model_or_config, "layers"):
        cfg = getattr(model_or_config.model, "config", cfg)
    sub_cfg = getattr(cfg, "text_config", None) or getattr(cfg, "llm_config", None) or cfg
    live_layers = _live_model_layers(model_or_config)

    layer_types = getattr(sub_cfg, "layer_types", None) or getattr(sub_cfg, "layers_block_type", None)
    n_layers = int(getattr(sub_cfg, "num_hidden_layers", 0) or getattr(sub_cfg, "n_layer", 0) or 0)
    if n_layers <= 0 and live_layers is not None:
        try:
            n_layers = len(live_layers)
        except Exception:
            n_layers = 0

    full_fla_layers, _ = _fla_attn_layer_indices_and_specs(sub_cfg)
    adapter_rec = getattr(model_or_config, "recurrent_layer_indices", None)
    n_rec = 0
    if isinstance(adapter_rec, (list, tuple)):
        n_rec = len(adapter_rec)
    elif isinstance(layer_types, (list, tuple)) and len(layer_types) > 0:
        n_rec = sum(
            1
            for t in layer_types
            if any(
                k in str(t).lower()
                for k in ("linear", "mamba", "ssm", "delta", "gla", "rwkv", "hgrn", "retnet", "kda", "comba", "mesa", "hybrid")
            )
        )
    else:
        fa_int = int(getattr(sub_cfg, "full_attention_interval", 0) or 0)
        attn_period = int(getattr(sub_cfg, "attn_layer_period", 0) or 0)
        mt_low = str(getattr(sub_cfg, "model_type", "") or getattr(cfg, "model_type", "") or "").lower()
        is_known_rec_mt = any(mt_low == tok or mt_low.startswith(tok + "_") for tok in _PURE_RECURRENT_MODEL_TYPE_PREFIXES)
        if full_fla_layers and n_layers > 0:
            n_rec = max(0, n_layers - len(full_fla_layers))
        elif fa_int > 1 and n_layers > 0:
            n_rec = max(0, n_layers - max(1, n_layers // fa_int))
        elif attn_period > 1 and n_layers > 0:
            n_full_j = max(1, n_layers // attn_period)
            n_rec = max(0, n_layers - n_full_j)
        elif n_layers > 0 and (is_known_rec_mt or _is_pure_recurrent_model(model_or_config)):
            n_rec = n_layers
    if n_rec <= 0:
        return 0.0

    # GatedDeltaNet / Linear-Attention: [H_v, D_k, D_v] FP32 matrix state per layer
    h_v = int(getattr(sub_cfg, "linear_num_value_heads", 0) or 0)
    dk = int(getattr(sub_cfg, "linear_key_head_dim", 0) or 0)
    dv = int(getattr(sub_cfg, "linear_value_head_dim", 0) or 0)
    if h_v > 0 and dk > 0 and dv > 0:
        raw = float(n_rec) * float(h_v) * float(dk) * float(dv) * float(state_dtype_bytes)
        return raw * float(overhead_factor)

    # RWKV-6/7 / FLA matrix-state linear RNNs: [num_heads, head_dim, head_v_dim] FP32 + 2x token_shift BF16
    mt_low_s = str(getattr(sub_cfg, "model_type", "") or getattr(cfg, "model_type", "") or "").lower()
    if any(
        k in mt_low_s
        for k in (
            "rwkv",
            "gla",
            "delta_net",
            "gated_deltanet",
            "gated_deltaproduct",
            "kda",
            "retnet",
            "comba",
            "mesa_net",
            "hgrn",
            "gsa",
            "abc",
            "linear_attn",
            "lightnet",
            "precond_",
        )
    ):
        r_hd = int(getattr(sub_cfg, "head_dim", 0) or 0)
        r_h = int(getattr(sub_cfg, "num_v_heads", 0) or getattr(sub_cfg, "num_heads", 0) or 0)
        r_hid = int(getattr(sub_cfg, "hidden_size", 0) or 0)
        exp_k = float(getattr(sub_cfg, "expand_k", 0) or 0)
        exp_v = float(getattr(sub_cfg, "expand_v", 0) or 0)
        if r_h <= 0 and r_hid > 0 and r_hd > 0:
            r_h = r_hid // r_hd
        if r_hd <= 0 and r_hid > 0 and r_h > 0:
            r_hd = int(round(r_hid * (exp_k if exp_k > 0 else 1.0))) // r_h
        v_dim_raw = getattr(sub_cfg, "value_dim", None)
        if isinstance(v_dim_raw, (list, tuple)) and v_dim_raw:
            r_v_tot = int(v_dim_raw[0])
            r_hvd = (r_v_tot // max(1, r_h)) if r_h > 0 else r_hd
        elif isinstance(v_dim_raw, int) and v_dim_raw > 0:
            r_v_tot = int(v_dim_raw)
            r_hvd = (r_v_tot // max(1, r_h)) if r_h > 0 else r_hd
        elif exp_v > 0.0 and r_hd > 0 and ("rwkv" not in mt_low_s):
            if r_hid > 0 and exp_k > 0.0:
                r_hvd = int(round(r_hid * exp_v)) // max(1, r_h)
            else:
                r_hvd = int(round(r_hd * exp_v))
        else:
            r_v_tot = r_hid if r_hid > 0 else (r_h * r_hd)
            r_hvd = (r_v_tot // max(1, r_h)) if r_h > 0 else r_hd
        if r_h > 0 and r_hd > 0 and r_hvd > 0:
            if "mesa" in mt_low_s or "precond" in mt_low_s:
                mat_b = float(n_rec) * float(r_h) * float(r_hd * r_hd + r_hd * r_hvd) * float(state_dtype_bytes)
            else:
                mat_b = float(n_rec) * float(r_h) * float(r_hd) * float(r_hvd) * float(state_dtype_bytes)
            shift_b = float(n_rec) * 2.0 * float(max(r_hid, r_h * r_hd)) * 2.0
            return (mat_b + shift_b) * float(overhead_factor)

    # Mamba-2 hybrid (e.g., Granite-4.0-h): [mamba_n_heads, mamba_d_head, mamba_d_state] FP32 SSM state
    m_h = int(getattr(sub_cfg, "mamba_n_heads", 0) or 0)
    m_dh = int(getattr(sub_cfg, "mamba_d_head", 0) or 0)
    m_ds = int(getattr(sub_cfg, "mamba_d_state", 0) or 0)
    if m_h > 0 and m_dh > 0 and m_ds > 0:
        raw = float(n_rec) * float(m_h) * float(m_dh) * float(m_ds) * float(state_dtype_bytes)
        return raw * float(overhead_factor)

    # Pure Mamba-2/3 (Mamba2Config / Mamba3Config): [num_heads, head_dim, state_size] FP32 SSM state
    m2_h = int(getattr(sub_cfg, "num_heads", 0) or 0)
    m2_dh = int(getattr(sub_cfg, "head_dim", 0) or 0)
    m2_ds = int(getattr(sub_cfg, "state_size", 0) or 0)
    if m2_h > 0 and m2_dh > 0 and m2_ds > 0:
        raw = float(n_rec) * float(m2_h) * float(m2_dh) * float(m2_ds) * float(state_dtype_bytes)
        return raw * float(overhead_factor)

    # Jamba / Mamba-1 / Samba: [mamba_expand * hidden_size, mamba_d_state] FP32 SSM state
    m1_exp = float(getattr(sub_cfg, "mamba_expand", 0) or getattr(sub_cfg, "expand", 0) or 0)
    m1_hidden = int(getattr(sub_cfg, "hidden_size", 0) or getattr(sub_cfg, "d_model", 0) or 0)
    m1_inner = int(getattr(sub_cfg, "intermediate_size", 0) or 0)
    m1_ds = int(getattr(sub_cfg, "mamba_d_state", 0) or getattr(sub_cfg, "state_size", 0) or 0)
    if m1_ds > 0 and ((m1_exp > 0.0 and m1_hidden > 0) or m1_inner > 0):
        d_inner = int(round(m1_exp * float(m1_hidden))) if (m1_exp > 0.0 and m1_hidden > 0) else m1_inner
        raw = float(n_rec) * float(d_inner) * float(m1_ds) * float(state_dtype_bytes)
        return raw * float(overhead_factor)

    # Live model/adapter layer inspection when config fields are absent
    if live_layers is not None and len(live_layers) > 0:
        rec_indices = (
            list(adapter_rec)
            if isinstance(adapter_rec, (list, tuple)) and adapter_rec
            else [i for i in range(len(live_layers)) if i not in full_fla_layers]
        )
        live_total = 0.0
        for li in rec_indices:
            if li >= len(live_layers):
                continue
            lyr = live_layers[li]
            for attr in ("linear_attn", "mamba", "ssm", "mixer", "attn"):
                sub = getattr(lyr, attr, None)
                if sub is None:
                    continue
                b_l = _estimate_live_recurrent_layer_bytes(sub, state_dtype_bytes=state_dtype_bytes)
                if b_l > 0.0:
                    live_total += b_l
                    break
        if live_total > 0.0:
            return live_total * float(overhead_factor)

    # Conservative fallback for unknown recurrent layer type (~2 MiB/layer)
    return float(n_rec) * 2.0 * (1024.0 ** 2) * float(overhead_factor)


def estimate_decode_act_bytes_per_slot(
    model_or_config: Any,
    *,
    act_dtype_bytes: float = 2.0,
) -> float:
    """Estimate per-slot decode activation + logits + CUDA Graph workspace bytes from model config.

    Inference layers execute sequentially and reuse activation buffers inside PyTorch's caching
    allocator and CUDA Graph private pools, so active workspace scales as O(1) layers (~2x ping-pong)
    rather than multiplying by `n_layers`.
    """
    cfg = getattr(model_or_config, "config", model_or_config)
    if hasattr(model_or_config, "model") and hasattr(model_or_config, "layers"):
        cfg = getattr(model_or_config.model, "config", cfg)
    sub_cfg = getattr(cfg, "text_config", None) or getattr(cfg, "llm_config", None) or cfg

    vocab = int(getattr(sub_cfg, "vocab_size", 0) or getattr(cfg, "vocab_size", 0) or 151936)
    hidden = int(getattr(sub_cfg, "hidden_size", 0) or getattr(sub_cfg, "n_embd", 0) or 2048)
    inter = int(getattr(sub_cfg, "intermediate_size", 0) or hidden * 3)
    # FP32 logits + sampling scratch (~2x vocab) + O(1) sequential layer activation ping-pong workspace
    logits_b = float(vocab) * 4.0 * 2.0
    graph_ws_b = float(hidden * 16 + inter * 4) * float(act_dtype_bytes) * 2.0
    return max(64.0 * 1024.0, logits_b + graph_ws_b)


@dataclass(frozen=True)
class VRAMPlan:
    """Authoritative physics-based VRAM budget plan derived from live GPU headroom & model geometry."""

    free_vram_gib: float
    total_vram_gib: float
    reserve_gib: float
    usable_bytes: int
    kv_bytes_per_token: float
    rec_bytes_per_slot: float
    decode_act_bytes_per_slot: float
    rec_equiv_tokens: int
    recommended_max_active_tokens: int
    recommended_num_blocks: int
    recommended_max_batch: int
    recommended_prefill_batch_max_tokens: int


def estimate_vram_plan(
    model_or_config: Any,
    *,
    max_prompt_len: int = 2048,
    max_new_tokens: int = 512,
    kv_dtype: Any = None,
    block_size: int = 16,
    free_vram_gib: float | None = None,
    total_vram_gib: float | None = None,
    device: Any = None,
    reserve_gib: float | None = None,
    utilization: float = 0.80,
    max_batch_cap: int = 256,
) -> VRAMPlan:
    """Compute a unified, binary-GiB physics VRAM plan for KV pool, batch size, and prefill caps."""
    if free_vram_gib is None or total_vram_gib is None:
        queried = TokenBudgetBatcher._query_cuda_vram(device)
        if queried is not None:
            q_free, q_tot = queried
            if free_vram_gib is None:
                free_vram_gib = q_free
            if total_vram_gib is None:
                total_vram_gib = q_tot
    eff_tot = float(total_vram_gib if total_vram_gib is not None else 24.0)
    eff_free = float(free_vram_gib if free_vram_gib is not None else max(4.0, eff_tot * 0.65))
    eff_res = float(reserve_gib) if reserve_gib is not None else min(4.0, max(1.5, eff_tot * 0.10))
    eff_util = max(0.10, min(0.95, float(utilization)))
    usable_gib = max(0.0, (eff_free - eff_res) * eff_util)
    usable_bytes = int(usable_gib * float(1024 ** 3))

    kv_bpt = estimate_kv_bytes_per_token(model_or_config, kv_dtype=kv_dtype, overhead_factor=1.25)
    rec_bps = estimate_recurrent_state_bytes_per_slot(model_or_config, overhead_factor=1.25)
    act_bps = estimate_decode_act_bytes_per_slot(model_or_config)
    slot_fixed_b = (rec_bps * 1.25 + act_bps) if rec_bps > 0.0 else act_bps
    rec_equiv = int(slot_fixed_b / max(64.0, kv_bpt))

    max_active_toks = estimate_token_budget(
        eff_free,
        kv_bpt,
        reserve_gb=eff_res,
        utilization=eff_util,
        min_tokens=max(2048, int(max_new_tokens) * 2),
    )
    seq_budget_toks = max(1, int(max_prompt_len) + int(max_new_tokens))
    bytes_per_slot = float(seq_budget_toks) * kv_bpt + slot_fixed_b
    rec_bs = max(1, min(int(max_batch_cap), int(usable_bytes // max(1.0, bytes_per_slot))))

    bs_blk = max(1, int(block_size))
    # Reserve recurrent + activation budget for `rec_bs` slots, dedicate remaining usable bytes to KV blocks.
    if kv_bpt <= 0.0:
        rec_num_blocks = 0
    else:
        kv_only_bytes = max(0, usable_bytes - int(rec_bs * slot_fixed_b))
        raw_kv_bpt = kv_bpt / 1.25
        bytes_per_blk = max(64.0, raw_kv_bpt * float(bs_blk))
        target_blks_from_slots = ((rec_bs * seq_budget_toks) + bs_blk - 1) // bs_blk
        cap_blks_from_vram = max(256, int(kv_only_bytes // bytes_per_blk))
        rec_num_blocks = max(256, min(cap_blks_from_vram, max(512, target_blks_from_slots)))

    if usable_gib >= 32.0:
        pf_cap = 16384
    elif usable_gib >= 12.0:
        pf_cap = 8192
    else:
        pf_cap = 4096

    return VRAMPlan(
        free_vram_gib=eff_free,
        total_vram_gib=eff_tot,
        reserve_gib=eff_res,
        usable_bytes=usable_bytes,
        kv_bytes_per_token=kv_bpt,
        rec_bytes_per_slot=rec_bps,
        decode_act_bytes_per_slot=act_bps,
        rec_equiv_tokens=rec_equiv,
        recommended_max_active_tokens=max_active_toks,
        recommended_num_blocks=rec_num_blocks,
        recommended_max_batch=rec_bs,
        recommended_prefill_batch_max_tokens=pf_cap,
    )


@dataclass
class UnifiedPoolBudget:
    """vLLM-style t=0 fixed VRAM pool allocation plan (`allow_grow=False`, zero fragmentation)."""

    num_blocks: int
    max_rec_slots: int
    vram_utilization: float
    pool_bytes: int
    free_vram_gib: float
    total_vram_gib: float
    reserve_gib: float
    profiled_prefill_gib: float = 0.0
    measured_rec_bytes_per_slot: float = 0.0
    rec_state_specs: dict[int, Any] = field(default_factory=dict)


def _is_mamba_pytorch_fallback(model_or_config: Any, *, device: Any = None) -> bool:
    """Return True when a Mamba/SSM hybrid model will use PyTorch reference chunk scan (no native `mamba_ssm` or Triton SSD)."""
    cfg = getattr(model_or_config, "config", model_or_config)
    if hasattr(model_or_config, "model") and hasattr(model_or_config, "layers"):
        cfg = getattr(model_or_config.model, "config", cfg)
    sub_cfg = getattr(cfg, "text_config", None) or getattr(cfg, "llm_config", None) or cfg
    mt_low = str(getattr(sub_cfg, "model_type", "") or getattr(cfg, "model_type", "") or "").lower()
    is_mamba = (
        int(getattr(sub_cfg, "mamba_n_heads", 0) or 0) > 0
        or int(getattr(sub_cfg, "mamba_d_state", 0) or 0) > 0
        or any(k in mt_low for k in ("mamba", "granitemoehybrid", "bamba", "jamba", "zamba", "falcon_h1"))
    )
    if not is_mamba:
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


def _extract_recurrent_specs_from_cache(cache_obj: Any) -> tuple[float, dict[int, Any]]:
    """Measure exact per-slot recurrent+conv bytes and CPU-only `(conv_d, rec_d, schemas)` specs from a B=1 sample cache."""
    if cache_obj is None:
        return 0.0, {}
    try:
        import torch  # type: ignore[import-not-found]
    except Exception:
        return 0.0, {}

    total_bytes = 0.0
    specs: dict[int, Any] = {}
    n_layers = cache_num_layers(cache_obj)
    for li in range(n_layers):
        conv_leaves, rec_leaves, _attn_spec, schemas = extract_layer_leaves(cache_obj, li)
        conv_d: dict[Any, tuple[tuple[int, ...], Any]] = {}
        rec_d: dict[Any, tuple[tuple[int, ...], Any]] = {}
        for k, t in conv_leaves.items():
            if torch.is_tensor(t) and t.ndim >= 2 and int(t.shape[0]) > 0:
                total_bytes += float(t.numel() * t.element_size()) / float(int(t.shape[0]))
                conv_d[k] = (tuple(int(d) for d in t.shape[1:]), t.dtype)
        for k, t in rec_leaves.items():
            if torch.is_tensor(t) and t.ndim >= 2 and int(t.shape[0]) > 0:
                total_bytes += float(t.numel() * t.element_size()) / float(int(t.shape[0]))
                rec_d[k] = (tuple(int(d) for d in t.shape[1:]), t.dtype)
        if conv_d or rec_d:
            specs[li] = (conv_d, rec_d, schemas)
    return total_bytes, specs


def profile_prefill_activation_peak(
    model_or_config: Any,
    *,
    device: Any = None,
    chunk_size: int = 1024,
) -> tuple[float, float, dict[int, Any]]:
    """vLLM-style ~50-150ms startup dummy profile run measuring live prefill activation peak & exact SSM state specs.

    Runs a single `B=1` no-grad forward pass on the backbone (`inner`, avoiding full-vocab logits)
    before pool allocation so `solve_unified_pool_budget()` reserves the *real* prefill workspace
    for the active model + kernels instead of guessing a magic constant.

    Returns `(profiled_prefill_gib, measured_rec_bytes_per_slot, rec_state_specs)` — all pure
    Python / CPU metadata (retains zero GPU tensors).
    """
    try:
        import torch  # type: ignore[import-not-found]
        import torch.nn as nn  # type: ignore[import-not-found]
    except Exception:
        return 0.0, 0.0, {}

    root_mod = model_or_config
    if not isinstance(root_mod, nn.Module):
        cand_mod = getattr(model_or_config, "model", None)
        if isinstance(cand_mod, nn.Module):
            root_mod = cand_mod
        else:
            return 0.0, 0.0, {}
    if not torch.cuda.is_available():
        return 0.0, 0.0, {}

    dev = device
    if dev is None:
        try:
            dev = next(root_mod.parameters()).device
        except StopIteration:
            return 0.0, 0.0, {}
    if getattr(dev, "type", str(dev)).lower() != "cuda":
        return 0.0, 0.0, {}

    inner = (
        getattr(root_mod, "model", None)
        or getattr(root_mod, "transformer", None)
        or getattr(root_mod, "backbone", None)
    )
    if inner is None or not isinstance(inner, nn.Module):
        inner = root_mod
    cfg = getattr(root_mod, "config", None)
    sub_cfg = getattr(cfg, "text_config", None) or getattr(cfg, "llm_config", None) or cfg
    vocab = int(getattr(sub_cfg, "vocab_size", 0) or getattr(cfg, "vocab_size", 0) or 32)
    max_pos = int(getattr(sub_cfg, "max_position_embeddings", 0) or 4096)
    eff_chunk = max(64, int(chunk_size or 1024))
    prof_len = min(eff_chunk, 1024, max(32, max_pos // 2 if max_pos > 64 else max_pos))
    tok_id = min(1, max(0, vocab - 1))

    out = None
    dummy_ids = None
    try:
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        base_alloc = int(torch.cuda.memory_allocated(dev))
        with torch.no_grad():
            dummy_ids = torch.full((1, prof_len), tok_id, dtype=torch.long, device=dev)
            call_kw: dict[str, Any] = {"input_ids": dummy_ids, "use_cache": True}
            if inner is root_mod:
                import inspect as _insp

                try:
                    if "logits_to_keep" in _insp.signature(inner.forward).parameters:
                        call_kw["logits_to_keep"] = 1
                except Exception:
                    pass
            out = inner(**call_kw)
        torch.cuda.synchronize(dev)
        peak_alloc = int(torch.cuda.max_memory_allocated(dev))
        peak_delta_b = max(0, peak_alloc - base_alloc)
        pkv = getattr(out, "past_key_values", None)
        if pkv is None and isinstance(out, tuple) and len(out) >= 2:
            pkv = out[1]
        meas_rec_bps, rec_specs = _extract_recurrent_specs_from_cache(pkv)
        # Scale transient activation delta (excluding O(1) recurrent state) when chunk_size > prof_len
        transient_b = max(0.0, float(peak_delta_b) - meas_rec_bps)
        scale = min(2.0, float(eff_chunk) / float(max(1, prof_len))) if eff_chunk > prof_len else 1.0
        proj_peak_gib = (transient_b * scale + meas_rec_bps) / float(1024 ** 3)
        return round(proj_peak_gib, 4), meas_rec_bps, rec_specs
    except Exception:
        clear_cuda(dev)
        return 0.0, 0.0, {}
    finally:
        out = None
        dummy_ids = None
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass


def solve_unified_pool_budget(
    model_or_config: Any,
    *,
    device: Any = None,
    vram_utilization: float | str | None = 0.85,
    block_size: int = 16,
    kv_dtype: Any = None,
    target_context_len: int = 1024,
    max_slots_cap: int = 512,
    reserve_gib: float | None = None,
    chunk_size: int = 1024,
    run_profile: bool = True,
) -> UnifiedPoolBudget:
    """Jointly solve fixed `(num_blocks, max_rec_slots)` from live VRAM + startup profile run (vLLM-style fixed-pool).

    Pre-allocates a bounded fraction of GPU VRAM once at engine startup so:
      - A ~50-150ms dummy profile run measures real prefill activation peak & exact SSM state shapes,
      - `KVBlockPool` runs with `allow_grow=False` (0 fragmentation, 0 mid-run pool growth),
      - Hybrid/SSM recurrent state pools pre-size to `max_rec_slots` at `t=0` (0 `addr_version` recaptures),
      - `vram_utilization="auto"` selects `0.89` on Linux CUDA `<= 26 GiB`, `0.86` on Linux CUDA
        `> 26 GiB`, and `0.76` on Windows WDDM (`os.name == "nt"`),
      - Windows WDDM automatically clamps utilization `<= 0.78` to prevent PCIe shared-RAM spill
        (Linux CUDA permits up to `0.93`),
      - A dedicated safety headroom (`reserve_gib`) accounts for measured prefill workspace,
        CUDA Graphs, and white-box hooks.
    """
    import os as _os

    is_win = _os.name == "nt"
    is_auto = (
        vram_utilization is None
        or (isinstance(vram_utilization, str) and vram_utilization.strip().lower() == "auto")
    )
    mamba_py_fallback = _is_mamba_pytorch_fallback(model_or_config, device=device)

    profiled_prefill_gib = 0.0
    measured_rec_bps = 0.0
    rec_state_specs: dict[int, Any] = {}
    if run_profile:
        profiled_prefill_gib, measured_rec_bps, rec_state_specs = profile_prefill_activation_peak(
            model_or_config, device=device, chunk_size=chunk_size
        )

    queried = TokenBudgetBatcher._query_cuda_vram(device)
    if queried is None:
        if is_auto:
            eff_util = 0.76 if is_win else 0.86
        else:
            eff_util = max(0.20, min(0.78 if is_win else 0.93, float(vram_utilization)))
        return UnifiedPoolBudget(
            num_blocks=512,
            max_rec_slots=16,
            vram_utilization=eff_util,
            pool_bytes=0,
            free_vram_gib=0.0,
            total_vram_gib=0.0,
            reserve_gib=1.5,
            profiled_prefill_gib=profiled_prefill_gib,
            measured_rec_bytes_per_slot=measured_rec_bps,
            rec_state_specs=rec_state_specs,
        )
    free_gib, tot_gib = queried
    raw_kv_bpt = estimate_kv_bytes_per_token(model_or_config, kv_dtype=kv_dtype, overhead_factor=1.0)
    raw_rec_bps = estimate_recurrent_state_bytes_per_slot(model_or_config, overhead_factor=1.0)
    act_bps = estimate_decode_act_bytes_per_slot(model_or_config)
    eff_rec_bps = max(raw_rec_bps, measured_rec_bps)
    # Parallel hybrids / huge-state SSMs (e.g. 44L Falcon-H1-7B: 132 MiB/slot SSM + 44 KiB/tok KV)
    # incur ~300 MiB per staged 4K prefill slot plus larger multi-layer CUDA Graph private pools.
    # Reserve sufficient raw VRAM on <=26 GiB cards (L4 22-24G) so long/white-box prefill never OOMs.
    is_huge_rec_slot = eff_rec_bps >= 64.0 * (1024.0 ** 2)
    if is_auto:
        if is_win:
            eff_util = 0.76
        elif tot_gib <= 26.0:
            if mamba_py_fallback:
                eff_util = 0.80
            elif is_huge_rec_slot and raw_kv_bpt >= 24576.0:
                eff_util = 0.82
            elif is_huge_rec_slot:
                eff_util = 0.84
            else:
                eff_util = 0.89
        else:
            eff_util = 0.86
    else:
        eff_util = max(0.20, min(0.78 if is_win else 0.93, float(vram_utilization)))
    used_gib = max(0.0, tot_gib - free_gib)
    # Reserve explicit safety headroom for CUDA Graphs, decode activations, and white-box hook scratch
    default_res = (
        min(2.2, max(1.4, tot_gib * 0.08))
        if tot_gib <= 26.0
        else min(4.0, max(2.2, tot_gib * 0.08))
    )
    if is_huge_rec_slot and tot_gib <= 26.0:
        # Reserve >= 2x staged 4K slot + 44L CUDA Graph pool headroom (~2.8-3.6 GiB on 22-24 GiB L4)
        staged_4k_gib = (eff_rec_bps + 4096.0 * max(0.0, raw_kv_bpt)) / float(1024 ** 3)
        huge_res = min(3.8, max(2.6, 2.2 + 2.5 * staged_4k_gib))
        default_res = max(default_res, huge_res)
    if mamba_py_fallback:
        # PyTorch reference `mamba_chunk_scan_combined` allocates ~1.2 GiB transient FP32 workspace on 2K chunks
        default_res = min(3.8, default_res + 1.5) if tot_gib <= 26.0 else min(5.5, default_res + 1.5)
    if profiled_prefill_gib > 0.0:
        # vLLM-style measured prefill headroom + CUDA Graph pool reserve (capped reasonably on <=12 GiB cards)
        graph_res = min(1.2, max(0.45, tot_gib * 0.04))
        prof_res = profiled_prefill_gib * 1.25 + graph_res
        max_prof_res = tot_gib * 0.30 if tot_gib <= 12.0 else tot_gib * 0.25
        default_res = max(default_res, min(max_prof_res, prof_res))
    eff_res = float(reserve_gib) if reserve_gib is not None else default_res
    target_pool_gib = max(0.0, min(free_gib - eff_res, (tot_gib * eff_util) - used_gib))
    pool_bytes = int(target_pool_gib * float(1024 ** 3))

    bs_blk = max(1, int(block_size))
    is_pure_rec = raw_kv_bpt <= 0.0 and (raw_rec_bps > 0.0 or measured_rec_bps > 0.0)
    bytes_per_blk = 0.0 if is_pure_rec else max(64.0, raw_kv_bpt * float(bs_blk))

    if raw_rec_bps > 0.0 or measured_rec_bps > 0.0:
        # Hybrid/Pure-Linear model: jointly balance `max_rec_slots` and `num_blocks` for `target_context_len`.
        # Use exact profiled bytes (conv/ffn + SSM/RNN) when measured, else config estimate + 3% overhead.
        slot_rec_with_conv = (
            max(raw_rec_bps * 1.03, measured_rec_bps * 1.02)
            if measured_rec_bps > 0.0
            else raw_rec_bps * 1.03
        )
        kv_per_slot_b = 0.0 if is_pure_rec else float(max(bs_blk, int(target_context_len))) * raw_kv_bpt
        denom = slot_rec_with_conv + kv_per_slot_b + act_bps * 1.25
        eff_slots_cap = int(max_slots_cap)
        # Prevent large-state Mamba2/SSM/RNN pools (>= 28 MiB/slot) from pinning excessive VRAM in
        # unused slots once GPU compute is already saturated (leaving ample headroom for CUDA Graphs & 4K prefill):
        #   <= 26 GiB (L4 22-24G): cap <= 64 slots
        #   26-50 GiB (A100 40G / L40S 48G): cap <= 192 slots (~6.1 GiB for 32.5 MiB/slot RWKV7-7.2B vs 16.3 GiB @ 512)
        #   >  50 GiB (A100 80G / H100 / G4 96G): cap <= 256 slots (~8.1 GiB)
        if slot_rec_with_conv >= 28.0 * (1024.0 ** 2):
            if tot_gib <= 26.0 and (64.0 * slot_rec_with_conv) >= 1.75 * (1024.0 ** 3):
                eff_slots_cap = min(eff_slots_cap, 64)
            elif tot_gib <= 50.0 and (192.0 * slot_rec_with_conv) >= 5.0 * (1024.0 ** 3):
                eff_slots_cap = min(eff_slots_cap, 192)
            elif tot_gib > 50.0 and (256.0 * slot_rec_with_conv) >= 7.0 * (1024.0 ** 3):
                eff_slots_cap = min(eff_slots_cap, 256)
        raw_slots = max(1, min(eff_slots_cap, int(pool_bytes // max(1.0, denom))))
        _STD = (1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 192, 256, 320, 384, 512)
        snapped = 1
        for b in _STD:
            if b <= raw_slots:
                snapped = b
        max_rec_slots = max(1, snapped)
        if is_pure_rec:
            num_blocks = 0
        else:
            rem_for_kv = max(0, pool_bytes - int(max_rec_slots * (slot_rec_with_conv + act_bps * 1.0)))
            # Bound hybrid KV blocks to <= 2x `max_rec_slots * max(target_context_len, 2048)` so snapping
            # `max_rec_slots` down never wastes multi-GiB in a 500K-token KV pool on 4-FA-layer hybrids!
            max_useful_blks = max(
                2048,
                int(((max_rec_slots * max(int(target_context_len), 2048) * 2) + bs_blk - 1) // bs_blk),
            )
            num_blocks = max(64, min(65536, max_useful_blks, int(rem_for_kv // bytes_per_blk)))
    else:
        max_rec_slots = 0
        num_blocks = max(64, min(65536, int(pool_bytes // max(64.0, bytes_per_blk))))

    return UnifiedPoolBudget(
        num_blocks=num_blocks,
        max_rec_slots=max_rec_slots,
        vram_utilization=eff_util,
        pool_bytes=pool_bytes,
        free_vram_gib=free_gib,
        total_vram_gib=tot_gib,
        reserve_gib=eff_res,
        profiled_prefill_gib=profiled_prefill_gib,
        measured_rec_bytes_per_slot=measured_rec_bps,
        rec_state_specs=rec_state_specs,
    )


def estimate_token_budget(
    free_vram_gb: float,
    kv_bytes_per_tok: float,
    *,
    reserve_gb: float = 4.0,
    utilization: float = 0.78,
    min_tokens: int = 2048,
    max_tokens: int = 0,
) -> int:
    """Convert available free GPU VRAM (GiB) into a safe active-token budget."""
    avail_gb = max(0.0, (float(free_vram_gb) - float(reserve_gb)) * max(0.1, min(0.95, float(utilization))))
    bpt = max(64.0, float(kv_bytes_per_tok))
    raw = int((avail_gb * (1024.0 ** 3)) / bpt)
    budget = max(int(min_tokens), raw)
    if int(max_tokens) > 0:
        budget = min(budget, int(max_tokens))
    return max(1, budget)


def sort_by_length(
    items: Sequence[T],
    *,
    len_fn: Callable[[T], int],
    descending: bool = True,
) -> tuple[list[T], list[int]]:
    """Sort `items` by `len_fn(item)` and return `(sorted_items, orig_indices)`.

    Use `restore_order(results, orig_indices)` to recover exact input ordering.
    """
    pairs = [(i, int(len_fn(x)), x) for i, x in enumerate(items)]
    pairs.sort(key=lambda t: (-t[1] if descending else t[1], t[0]))
    sorted_items = [x for _, _, x in pairs]
    orig_indices = [i for i, _, _ in pairs]
    return sorted_items, orig_indices


def restore_order(results: Sequence[R], orig_indices: Sequence[int]) -> list[R]:
    """Restore results computed on `sort_by_length` output back to exact input order."""
    if len(results) != len(orig_indices):
        raise ValueError(f"Length mismatch: {len(results)} results vs {len(orig_indices)} indices")
    out: list[Any] = [None] * len(results)
    for res, orig_i in zip(results, orig_indices):
        out[orig_i] = res
    return out


def pack_waves_by_token_budget(
    items: Sequence[T],
    *,
    len_fn: Callable[[T], int],
    token_budget: int,
    max_batch_size: int = 0,
    mode: PackMode = "padded",
    gen_tokens_per_item: int = 0,
) -> list[list[T]]:
    """Greedily pack `items` into waves whose token cost fits within `token_budget`.

    - `mode="padded"`: `max(len + gen) * len(wave) <= token_budget` (left-padded dense batches).
    - `mode="packed"`: `sum(len + gen) <= token_budget` (ragged/paged/packed KV caches).
    Always admits at least 1 item per wave so extreme outliers never deadlock.
    """
    budget = max(1, int(token_budget))
    max_bs = int(max_batch_size or 0)
    gen_pad = max(0, int(gen_tokens_per_item))
    waves: list[list[T]] = []
    cur_wave: list[T] = []
    cur_sum = 0
    cur_max = 0

    for item in items:
        item_len = max(1, int(len_fn(item))) + gen_pad
        if not cur_wave:
            cur_wave = [item]
            cur_sum = item_len
            cur_max = item_len
            continue
        next_bs = len(cur_wave) + 1
        if max_bs > 0 and next_bs > max_bs:
            waves.append(cur_wave)
            cur_wave = [item]
            cur_sum = item_len
            cur_max = item_len
            continue
        next_cost = (max(cur_max, item_len) * next_bs) if mode == "padded" else (cur_sum + item_len)
        if next_cost <= budget:
            cur_wave.append(item)
            cur_sum += item_len
            if item_len > cur_max:
                cur_max = item_len
        else:
            waves.append(cur_wave)
            cur_wave = [item]
            cur_sum = item_len
            cur_max = item_len

    if cur_wave:
        waves.append(cur_wave)
    return waves


@dataclass
class TokenBudgetStats:
    """Telemetry emitted by `TokenBudgetBatcher` after running a sequence of waves."""

    waves_run: int = 0
    oom_rollbacks: int = 0
    budget_grows: int = 0
    initial_token_budget: int = 0
    final_token_budget: int = 0
    min_wave_bs: int = 0
    max_wave_bs: int = 0


class TokenBudgetBatcher:
    """Adaptive token-budget wave packer for variable-length multi-arm or fixed-wave workloads.

    Unlike fixed `batch_size` controllers, `token_budget` stays invariant across 10x prompt-length
    swings: once calibrated, long sub-tasks automatically pack into small waves (e.g. B=4 at 24K)
    and short sub-tasks immediately pack into large waves (e.g. B=48 at 2K) on wave 1.
    """

    def __init__(
        self,
        token_budget: int,
        *,
        min_token_budget: int = 2048,
        max_token_budget: int = 0,
        max_batch_size: int = 64,
        mode: PackMode = "padded",
        gen_tokens_per_item: int = 0,
        sort_by_len: bool = True,
        oom_shrink_factor: float = 0.75,
        grow_factor: float = 1.35,
        grow_below_vram_frac: float = 0.70,
        grow_after_waves: int = 2,
        device: Any = None,
        vram_free_total_fn: Callable[[], tuple[float, float] | None] | None = None,
        on_clear_cuda: Callable[[], None] | None = None,
    ) -> None:
        self.token_budget = max(1, int(token_budget))
        self.min_token_budget = max(1, int(min_token_budget))
        self.max_token_budget = max(0, int(max_token_budget))
        self.max_batch_size = max(0, int(max_batch_size))
        self.mode: PackMode = mode
        self.gen_tokens_per_item = max(0, int(gen_tokens_per_item))
        self.sort_by_len = bool(sort_by_len)
        self.oom_shrink_factor = min(0.95, max(0.25, float(oom_shrink_factor)))
        self.grow_factor = max(1.05, float(grow_factor))
        self.grow_below_vram_frac = min(0.90, max(0.30, float(grow_below_vram_frac)))
        self.grow_after_waves = max(1, int(grow_after_waves))
        self.device = device
        self._vram_fn = vram_free_total_fn
        self._on_clear_cuda = on_clear_cuda
        self._oom_ceiling: int | None = None
        self._low_vram_streak = 0
        self.stats = TokenBudgetStats(
            initial_token_budget=self.token_budget,
            final_token_budget=self.token_budget,
        )

    @classmethod
    def from_model(
        cls,
        model_or_config: Any,
        *,
        device: Any = None,
        kv_dtype: Any = None,
        reserve_gb: float = 4.0,
        utilization: float = 0.78,
        overhead_factor: float = 1.25,
        fallback_token_budget: int = 65536,
        vram_free_total_fn: Callable[[], tuple[float, float] | None] | None = None,
        **kwargs: Any,
    ) -> "TokenBudgetBatcher":
        """Auto-calibrate initial `token_budget` from live free VRAM and model KV geometry."""
        info = vram_free_total_fn() if vram_free_total_fn is not None else cls._query_cuda_vram(device)
        if info is not None:
            free_gb, _tot_gb = info
            bpt = estimate_kv_bytes_per_token(
                model_or_config, kv_dtype=kv_dtype, overhead_factor=overhead_factor
            )
            budget = estimate_token_budget(
                free_gb, bpt, reserve_gb=reserve_gb, utilization=utilization
            )
        else:
            budget = int(fallback_token_budget)
        return cls(
            budget,
            device=device,
            vram_free_total_fn=vram_free_total_fn,
            **kwargs,
        )

    @staticmethod
    def _query_cuda_vram(device: Any) -> tuple[float, float] | None:
        try:
            import torch  # type: ignore[import-not-found]
        except Exception:
            return None
        if not torch.cuda.is_available():
            return None
        dev = device if device is not None else torch.device("cuda:0")
        if getattr(dev, "type", str(dev)) != "cuda":
            return None
        try:
            free_b, tot_b = torch.cuda.mem_get_info(dev)
            cached_free_b = max(
                0,
                int(torch.cuda.memory_reserved(dev)) - int(torch.cuda.memory_allocated(dev)),
            )
            gib = float(1024 ** 3)
            return float(free_b + cached_free_b) / gib, float(tot_b) / gib
        except Exception:
            return None

    def _pop_next_wave(
        self,
        queue: deque[tuple[int, int, T]],
    ) -> list[tuple[int, int, T]]:
        budget = max(1, int(self.token_budget))
        max_bs = int(self.max_batch_size)
        wave: list[tuple[int, int, T]] = []
        cur_sum = 0
        cur_max = 0
        while queue:
            idx, cost_len, item = queue[0]
            if not wave:
                wave.append(queue.popleft())
                cur_sum = cost_len
                cur_max = cost_len
                continue
            next_bs = len(wave) + 1
            if max_bs > 0 and next_bs > max_bs:
                break
            next_cost = (max(cur_max, cost_len) * next_bs) if self.mode == "padded" else (cur_sum + cost_len)
            if next_cost <= budget:
                wave.append(queue.popleft())
                cur_sum += cost_len
                if cost_len > cur_max:
                    cur_max = cost_len
            else:
                break
        return wave

    def _maybe_grow_after_wave(self, wave_cost: int, wave_bs: int) -> None:
        # Only grow when the wave was actually constrained by token_budget (not max_batch_size or tail)
        if self.max_batch_size > 0 and wave_bs >= self.max_batch_size:
            return
        if wave_cost < int(self.token_budget * 0.70):
            return
        info = self._vram_fn() if self._vram_fn is not None else self._query_cuda_vram(self.device)
        if info is None:
            return
        free_gb, tot_gb = info
        if tot_gb <= 0.0:
            return
        used_frac = max(0.0, min(1.0, (tot_gb - free_gb) / tot_gb))
        if used_frac >= self.grow_below_vram_frac:
            self._low_vram_streak = 0
            return
        self._low_vram_streak += 1
        if self._low_vram_streak < self.grow_after_waves:
            return
        self._low_vram_streak = 0
        next_b = int(self.token_budget * self.grow_factor)
        if self._oom_ceiling is not None:
            next_b = min(next_b, max(self.token_budget, (self.token_budget + self._oom_ceiling) // 2))
        if self.max_token_budget > 0:
            next_b = min(next_b, self.max_token_budget)
        if next_b > self.token_budget:
            self.token_budget = next_b
            self.stats.budget_grows += 1
            self.stats.final_token_budget = self.token_budget

    def run(
        self,
        items: Sequence[T],
        wave_fn: Callable[[list[T]], Sequence[R]],
        *,
        len_fn: Callable[[T], int],
    ) -> list[R]:
        """Execute `wave_fn(wave_items)` across `items` using adaptive token-budget waves.

        Preserves exact input order in the returned `list[R]`, even when `sort_by_len=True`
        or when CUDA OOM causes a wave to split and retry at a smaller `token_budget`.
        """
        if not items:
            return []
        gen_pad = self.gen_tokens_per_item
        indexed = [(i, max(1, int(len_fn(x))) + gen_pad, x) for i, x in enumerate(items)]
        if self.sort_by_len:
            indexed.sort(key=lambda t: (-t[1], t[0]))
        queue: deque[tuple[int, int, T]] = deque(indexed)
        out: list[Any] = [None] * len(items)

        while queue:
            wave = self._pop_next_wave(queue)
            wave_items = [x for _, _, x in wave]
            wave_bs = len(wave)
            wave_cost = (
                max(cl for _, cl, _ in wave) * wave_bs
                if self.mode == "padded"
                else sum(cl for _, cl, _ in wave)
            )
            try:
                wave_res = list(wave_fn(wave_items))
            except Exception as exc:
                if (not is_cuda_oom(exc)) or wave_bs <= 1:
                    raise
                self.stats.oom_rollbacks += 1
                self._low_vram_streak = 0
                failed_cost = max(1, wave_cost)
                self._oom_ceiling = (
                    failed_cost if self._oom_ceiling is None else min(self._oom_ceiling, failed_cost)
                )
                shrunk = max(self.min_token_budget, int(min(self.token_budget, failed_cost) * self.oom_shrink_factor))
                if shrunk >= failed_cost:
                    shrunk = max(1, failed_cost - 1)
                self.token_budget = shrunk
                self.stats.final_token_budget = self.token_budget
                # Re-queue failed wave items at front so they split cleanly on next iteration
                for entry in reversed(wave):
                    queue.appendleft(entry)
                clear_cuda(self.device, on_clear=self._on_clear_cuda)
                continue

            if len(wave_res) != wave_bs:
                raise ValueError(f"wave_fn returned {len(wave_res)} outputs for {wave_bs} inputs")
            for (orig_i, _, _), res in zip(wave, wave_res):
                out[orig_i] = res
            self.stats.waves_run += 1
            self.stats.min_wave_bs = wave_bs if self.stats.min_wave_bs == 0 else min(self.stats.min_wave_bs, wave_bs)
            self.stats.max_wave_bs = max(self.stats.max_wave_bs, wave_bs)
            self.stats.final_token_budget = self.token_budget
            self._maybe_grow_after_wave(wave_cost, wave_bs)

        return out
