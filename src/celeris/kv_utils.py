"""Model-agnostic KV-cache, RoPE, and CausalLM introspection utilities (transformers v4/v5 compatible)."""
from __future__ import annotations

from typing import Any

from celeris.state_tree import (
    get_conv_state,
    get_recurrent_state,
    has_any_recurrent_state,
)

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - optional dependency
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

try:
    from transformers.cache_utils import DynamicCache
except ImportError:  # pragma: no cover - optional dependency
    DynamicCache = None  # type: ignore[assignment]

try:
    from transformers.cache_utils import DynamicLayer as _DynLayerBase
except ImportError:  # pragma: no cover - transformers v4 or absent
    _DynLayerBase = object  # type: ignore[assignment, misc]


def extract_kv_pairs(cache: Any) -> list[tuple[Any, Any]]:
    """Extract per-layer `(K, V)` tensors across transformers v4/v5 and tuple caches."""
    if cache is None:
        return []
    pairs: list[tuple[Any, Any]] = []
    layers = getattr(cache, "layers", None)
    if layers is not None:
        for lyr in layers:
            k = getattr(lyr, "keys", None)
            v = getattr(lyr, "values", None)
            if torch is not None and isinstance(k, torch.Tensor) and isinstance(v, torch.Tensor) and k.numel() > 0:
                pairs.append((k, v))
        return pairs
    key_cache = getattr(cache, "key_cache", None)
    value_cache = getattr(cache, "value_cache", None)
    if key_cache is not None and value_cache is not None:
        for k, v in zip(key_cache, value_cache):
            if torch is not None and isinstance(k, torch.Tensor) and isinstance(v, torch.Tensor) and k.numel() > 0:
                pairs.append((k, v))
        return pairs
    for pair in cache:
        if pair is not None and len(pair) >= 2 and (torch is None or isinstance(pair[0], torch.Tensor)):
            pairs.append((pair[0], pair[1]))
    return pairs


def build_dynamic_cache(pairs: list[tuple[Any, Any]]) -> Any:
    """Build a HuggingFace `DynamicCache` (or tuple fallback) from per-layer `(K, V)` tensors."""
    if DynamicCache is None:
        return tuple(pairs)
    out = DynamicCache()
    for l_idx, (k, v) in enumerate(pairs):
        out.update(k, v, l_idx)
    return out


class TailBufferLayerMixin(_DynLayerBase):  # type: ignore[valid-type, misc]
    """Shared dynamic-growth tail-buffer logic for preallocated and ragged KV layers."""

    is_sliding = False

    def lazy_initialization(self, key_states: Any, value_states: Any) -> None:
        self.dtype, self.device = key_states.dtype, key_states.device
        self.is_initialized = True

    def get_max_cache_shape(self) -> int:
        return -1

    def _append_tail(
        self,
        k_attr: str,
        v_attr: str,
        cur_attr: str,
        key_states: Any,
        value_states: Any,
    ) -> tuple[Any, Any]:
        k_buf = getattr(self, k_attr)
        v_buf = getattr(self, v_attr)
        cur = int(getattr(self, cur_attr))
        end = cur + int(key_states.shape[-2])
        cap = int(k_buf.shape[-2])
        if end > cap:
            new_cap = max(end + 128, cap * 2)
            new_k = torch.empty(
                (k_buf.shape[0], k_buf.shape[1], new_cap, k_buf.shape[3]),
                dtype=k_buf.dtype,
                device=k_buf.device,
            )
            new_v = torch.empty(
                (v_buf.shape[0], v_buf.shape[1], new_cap, v_buf.shape[3]),
                dtype=v_buf.dtype,
                device=v_buf.device,
            )
            if cur > 0:
                new_k[:, :, :cur, :].copy_(k_buf[:, :, :cur, :])
                new_v[:, :, :cur, :].copy_(v_buf[:, :, :cur, :])
            k_buf, v_buf = new_k, new_v
            setattr(self, k_attr, k_buf)
            setattr(self, v_attr, v_buf)
        k_buf[:, :, cur:end, :].copy_(key_states)
        v_buf[:, :, cur:end, :].copy_(value_states)
        setattr(self, cur_attr, end)
        return k_buf[:, :, :end, :], v_buf[:, :, :end, :]


def compact_rows_inplace(buf: Any, keep_py: list[int], *, seq_len: int | None = None) -> bool:
    """Compact strictly-ascending surviving batch rows `[0..k-1]` IN-PLACE with zero extra allocation.

    Splits overlapping left-shifts (`dst < src < dst + run`) into strictly disjoint chunks of size
    `delta = src - dst` so CUDA/CPU `.copy_()` never reads overlapping memory while coalescing
    contiguous runs into minimal slice copies. Returns True if compacted in-place, False if caller
    should fall back to out-of-place `index_select` (e.g. non-ascending or duplicate indices).
    """
    n_keep = len(keep_py)
    if n_keep == 0:
        return True
    old_b = int(buf.shape[0])
    prev = -1
    for idx in keep_py:
        if idx <= prev or idx >= old_b:
            return False
        prev = idx

    # Coalesce contiguous runs: (dst_start, src_start, run_len)
    i = 0
    while i < n_keep:
        dst = i
        src = keep_py[i]
        run = 1
        while (i + run) < n_keep and keep_py[i + run] == src + run:
            run += 1
        if dst != src:
            delta = src - dst  # strictly > 0 because keep_py is strictly ascending >= 0
            # Fast single-layer scratch copy when `delta < run` (e.g. evicting slot 0 of 16:
            # 2 contiguous kernels instead of 15 sequential 1-row kernels; falls back to
            # zero-allocation chunked copies automatically on OOM!).
            if delta < run and run >= 3:
                try:
                    if seq_len is not None and buf.ndim >= 3:
                        tmp = buf[src : src + run, :, :seq_len, :].clone()
                        buf[dst : dst + run, :, :seq_len, :].copy_(tmp)
                    else:
                        tmp = buf[src : src + run].clone()
                        buf[dst : dst + run].copy_(tmp)
                    del tmp
                    i += run
                    continue
                except RuntimeError:
                    pass
            off = 0
            while off < run:
                step = delta if (run - off) > delta else (run - off)
                d0 = dst + off
                s0 = src + off
                if seq_len is not None and buf.ndim >= 3:
                    buf[d0 : d0 + step, :, :seq_len, :].copy_(buf[s0 : s0 + step, :, :seq_len, :])
                else:
                    buf[d0 : d0 + step].copy_(buf[s0 : s0 + step])
                off += step
        i += run
    return True


class PreallocatedDynamicLayer(TailBufferLayerMixin):
    """Preallocated KV layer avoiding per-token `torch.cat` reallocation during decode."""

    def __init__(self, k_buf: Any, v_buf: Any, init_len: int) -> None:
        self.is_sliding = False
        self.is_initialized = True
        self.dtype = k_buf.dtype
        self.device = k_buf.device
        self._k_buf = k_buf
        self._v_buf = v_buf
        self._cur = int(init_len)

    @property
    def keys(self) -> Any:
        return self._k_buf[:, :, : self._cur, :]

    @property
    def values(self) -> Any:
        return self._v_buf[:, :, : self._cur, :]

    def update(self, key_states: Any, value_states: Any, *args: Any, **kwargs: Any) -> tuple[Any, Any]:
        return self._append_tail("_k_buf", "_v_buf", "_cur", key_states, value_states)

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        return self._cur + int(query_length), 0

    def get_seq_length(self) -> int:
        return self._cur

    def crop(self, max_length: int) -> None:
        if max_length < 0:
            max_length = self._cur - abs(max_length)
        if 0 <= max_length < self._cur:
            self._cur = int(max_length)

    def batch_repeat_interleave(self, repeats: int) -> None:
        if self._cur > 0:
            self._k_buf = self._k_buf.repeat_interleave(repeats, dim=0)
            self._v_buf = self._v_buf.repeat_interleave(repeats, dim=0)

    def batch_select_indices(self, indices: Any) -> None:
        if self._k_buf is None or self._v_buf is None:
            return
        if self._cur <= 0:
            try:
                n_keep = int(indices.numel()) if hasattr(indices, "numel") else len(indices)
                self._k_buf = self._k_buf[:n_keep]
                self._v_buf = self._v_buf[:n_keep]
            except Exception:
                self._k_buf = self._k_buf[indices, ...]
                self._v_buf = self._v_buf[indices, ...]
            return
        keep_py: list[int] | None = None
        if isinstance(indices, (list, tuple)):
            keep_py = [int(x) for x in indices]
        elif torch is not None and isinstance(indices, torch.Tensor) and indices.ndim == 1 and not indices.dtype == torch.bool:
            keep_py = [int(x) for x in indices.tolist()]
        if keep_py is not None and compact_rows_inplace(self._k_buf, keep_py, seq_len=self._cur):
            compact_rows_inplace(self._v_buf, keep_py, seq_len=self._cur)
            n_keep = len(keep_py)
            self._k_buf = self._k_buf[:n_keep]
            self._v_buf = self._v_buf[:n_keep]
            return
        self._k_buf = self._k_buf[indices, ...]
        self._v_buf = self._v_buf[indices, ...]


def build_preallocated_cache(
    pairs: list[tuple[Any, Any]],
    *,
    max_extra: int = 128,
) -> Any:
    """Build a DynamicCache backed by preallocated per-layer buffers (zero-copy decode views)."""
    if DynamicCache is None or _DynLayerBase is object:
        return build_dynamic_cache(pairs)
    out = DynamicCache()
    if not (hasattr(out, "layers") and hasattr(out, "layer_class_to_replicate")):
        return build_dynamic_cache(pairs)
    extra = max(1, int(max_extra))
    layers: list[Any] = []
    for k, v in pairs:
        b, h_kv, init_len, d_k = k.shape
        d_v = int(v.shape[-1])
        cap = init_len + extra
        k_buf = torch.empty((b, h_kv, cap, d_k), dtype=k.dtype, device=k.device)
        v_buf = torch.empty((b, h_kv, cap, d_v), dtype=v.dtype, device=v.device)
        k_buf[:, :, :init_len, :].copy_(k)
        v_buf[:, :, :init_len, :].copy_(v)
        layers.append(PreallocatedDynamicLayer(k_buf, v_buf, init_len))
    out.layers = layers
    out.layer_class_to_replicate = None
    return out


def build_preallocated_cache_batched(
    pairs_cpu: list[tuple[Any, Any]],
    *,
    batch_size: int,
    max_extra: int = 128,
    device: Any,
) -> Any:
    """Allocate one contiguous `[B, H_kv, init_len + max_extra, D_h]` KV cache per layer on `device`."""
    if DynamicCache is None or _DynLayerBase is object:
        return build_dynamic_cache(
            [
                (
                    k.to(device).expand(batch_size, -1, -1, -1).contiguous(),
                    v.to(device).expand(batch_size, -1, -1, -1).contiguous(),
                )
                for k, v in pairs_cpu
            ]
        )
    out = DynamicCache()
    if not (hasattr(out, "layers") and hasattr(out, "layer_class_to_replicate")):
        return build_dynamic_cache(
            [
                (
                    k.to(device).expand(batch_size, -1, -1, -1).contiguous(),
                    v.to(device).expand(batch_size, -1, -1, -1).contiguous(),
                )
                for k, v in pairs_cpu
            ]
        )
    extra = max(1, int(max_extra))
    bsz = int(batch_size)
    layers: list[Any] = []
    for k_cpu, v_cpu in pairs_cpu:
        _, h_kv, init_len, d_k = k_cpu.shape
        d_v = int(v_cpu.shape[-1])
        cap = init_len + extra
        k_buf = torch.empty((bsz, h_kv, cap, d_k), dtype=k_cpu.dtype, device=device)
        v_buf = torch.empty((bsz, h_kv, cap, d_v), dtype=v_cpu.dtype, device=device)
        k_buf[:, :, :init_len, :].copy_(k_cpu.to(device))
        v_buf[:, :, :init_len, :].copy_(v_cpu.to(device))
        layers.append(PreallocatedDynamicLayer(k_buf, v_buf, init_len))
    out.layers = layers
    out.layer_class_to_replicate = None
    return out


def kv_seq_len(cache: Any) -> int:
    """Return KV sequence length across transformers v4/v5 and tuple caches."""
    pairs = extract_kv_pairs(cache)
    if pairs:
        return int(pairs[0][0].shape[-2])
    get_len = getattr(cache, "get_seq_length", None)
    if callable(get_len):
        try:
            return int(get_len())
        except Exception:
            return 0
    return 0


def is_mla_model(model: Any) -> bool:
    """Detect Multi-head Latent Attention (MLA, e.g. DeepSeek-V2/V3) with compressed/asymmetric KV."""
    cfg = getattr(model, "config", None)
    if cfg is None:
        return False
    for c in (getattr(cfg, "text_config", None), cfg):
        if c is None:
            continue
        kv_lora = int(getattr(c, "kv_lora_rank", 0) or 0)
        if kv_lora > 0:
            return True
        qk_nope = int(getattr(c, "qk_nope_head_dim", 0) or 0)
        qk_rope = int(getattr(c, "qk_rope_head_dim", 0) or 0)
        v_dim = int(getattr(c, "v_head_dim", 0) or 0)
        if qk_nope > 0 and v_dim > 0 and (qk_nope + qk_rope) != v_dim:
            return True
    return False


def has_recurrent_layers(cache: Any) -> bool:
    """Return True if `cache` carries any recurrent/conv/SSM layer (HF DynamicCache, MambaCache, or FLA Cache)."""
    return has_any_recurrent_state(cache)


def unwrap_inner_and_layers(model: Any) -> tuple[Any, Any, Any, Any]:
    """Return `(inner_transformer, layers, embed_tokens, lm_head)` for CausalLM, VLM (`language_model`), SSM (`backbone`), or stub."""
    lm_head = getattr(model, "lm_head", None)
    inner = (
        getattr(model, "model", None)
        or getattr(model, "transformer", None)
        or getattr(model, "backbone", None)
        or model
    )
    # VLM nesting (e.g. Qwen2.5-VL / Qwen3-VL / LLaVA / InternVL in transformers v4 & v5)
    if getattr(inner, "layers", None) is None and getattr(inner, "h", None) is None:
        lm_sub = getattr(inner, "language_model", None) or getattr(model, "language_model", None)
        if lm_sub is not None:
            inner = getattr(lm_sub, "model", None) or lm_sub
            if lm_head is None:
                lm_head = getattr(lm_sub, "lm_head", None)
    layers = getattr(inner, "layers", None)
    if layers is None:
        layers = getattr(inner, "h", None)
    emb = getattr(inner, "embed_tokens", None) or getattr(inner, "embeddings", None)
    if emb is None:
        emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    if layers is None or emb is None or lm_head is None:
        raise ValueError("Unsupported causal LM / VLM structure: missing layers / embed_tokens / lm_head")
    return inner, layers, emb, lm_head


def _fla_attn_specs_from_cfg(cfg: Any) -> list[dict[str, Any]]:
    attn_cfg = getattr(cfg, "attn", None)
    if isinstance(attn_cfg, dict):
        return [attn_cfg] if attn_cfg.get("layers") else []
    if isinstance(attn_cfg, (list, tuple)):
        return [s for s in attn_cfg if isinstance(s, dict) and s.get("layers")]
    return []


def get_attn_dims(model: Any) -> tuple[int, int, int, int]:
    """Return `(n_layers, n_q_heads, n_kv_heads, head_dim)` supporting GQA, MLA, VLM `text_config`, and FLA configs."""
    _, layers, emb, _ = unwrap_inner_and_layers(model)
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", None) if cfg is not None else None
    eff_cfg = (
        text_cfg
        if (
            text_cfg is not None
            and (
                getattr(text_cfg, "num_attention_heads", 0)
                or getattr(text_cfg, "num_heads", 0)
                or getattr(text_cfg, "attn", None) is not None
            )
        )
        else cfg
    )
    n_layers = len(layers)
    d_model = int(emb.weight.shape[1])

    n_q = int(getattr(eff_cfg, "num_attention_heads", 0) or 0)
    n_kv = int(getattr(eff_cfg, "num_key_value_heads", 0) or 0)
    qk_nope = int(getattr(eff_cfg, "qk_nope_head_dim", 0) or 0)
    qk_rope = int(getattr(eff_cfg, "qk_rope_head_dim", 0) or 0)
    head_dim = 0

    if n_q > 0:
        n_kv = n_kv or n_q
        if qk_nope > 0 and qk_rope > 0:
            head_dim = qk_nope + qk_rope
        else:
            head_dim = int(getattr(eff_cfg, "head_dim", 0) or (d_model // max(1, n_q)))
        return n_layers, n_q, n_kv, head_dim

    # FLA hybrid configs (`config.attn` dict or `list[AttentionSpec]`) carry dedicated FullAttn head geometry.
    attn_specs = _fla_attn_specs_from_cfg(eff_cfg)
    if attn_specs:
        spec0 = attn_specs[0]
        n_q = int(spec0.get("num_heads", 0) or 0)
        n_kv = int(spec0.get("num_kv_heads", 0) or n_q)
        hidden = int(getattr(eff_cfg, "hidden_size", 0) or d_model)
        head_dim = int(spec0.get("head_dim", 0) or (hidden // max(1, n_q) if n_q > 0 else 0))
        if n_q > 0 and head_dim > 0:
            return n_layers, n_q, n_kv, head_dim

    # Pure FLA / SSM configs (`num_heads`, `num_kv_heads`, `head_dim`, `hidden_size`)
    n_q = int(getattr(eff_cfg, "num_heads", 0) or getattr(eff_cfg, "n_head", 0) or 0)
    n_kv = int(getattr(eff_cfg, "num_kv_heads", 0) or n_q)
    head_dim = int(getattr(eff_cfg, "head_dim", 0) or 0)
    hidden = int(getattr(eff_cfg, "hidden_size", 0) or d_model)
    if n_q <= 0 and head_dim > 0 and hidden > 0 and (hidden % head_dim) == 0:
        n_q = hidden // head_dim
        n_kv = n_kv or n_q

    # Live layer fallback when config omits head counts (e.g. derived from `expand * hidden_size // head_dim`)
    if n_q <= 0 or head_dim <= 0:
        for lyr in layers:
            for attr in ("self_attn", "attn", "mixer", "linear_attn", "mamba", "ssm"):
                sub = getattr(lyr, attr, None)
                if sub is None:
                    continue
                s_nq = int(getattr(sub, "num_heads", 0) or getattr(sub, "num_attention_heads", 0) or 0)
                s_nkv = int(getattr(sub, "num_kv_heads", 0) or getattr(sub, "num_key_value_heads", 0) or s_nq)
                s_hd = int(getattr(sub, "head_dim", 0) or getattr(sub, "head_k_dim", 0) or 0)
                if s_nq > 0:
                    n_q = n_q or s_nq
                    n_kv = n_kv or s_nkv or n_q
                    head_dim = head_dim or s_hd or (hidden // max(1, n_q))
                    break
            if n_q > 0 and head_dim > 0:
                break

    if head_dim <= 0 and n_q > 0:
        head_dim = hidden // max(1, n_q)
    if n_q <= 0:
        raise ValueError("Could not determine num_attention_heads from model.config")
    return n_layers, n_q, n_kv or n_q, head_dim


def _rotate_half(x: Any) -> Any:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rope_single(q: Any, cos: Any, sin: Any | None = None) -> Any:
    """Apply rotary position embeddings to `[B, H, S, D_h]` (supports `(cos, sin)`, MLA `d_nope`, complex `freqs_cis`)."""
    if sin is None:
        if isinstance(cos, (tuple, list)):
            cos, sin = cos[0], cos[1]
        elif torch.is_complex(cos):
            d_r = int(cos.shape[-1]) * 2
            d_nope = int(q.shape[-1]) - d_r
            q_pe = q[..., d_nope:] if d_nope > 0 else q
            q_c = torch.view_as_complex(q_pe.float().reshape(*q_pe.shape[:-1], -1, 2))
            q_rot = torch.view_as_real(q_c * cos.unsqueeze(1).to(q.device)).flatten(-2).to(q.dtype)
            return torch.cat([q[..., :d_nope], q_rot], dim=-1) if d_nope > 0 else q_rot
        else:
            raise ValueError("apply_rope_single requires either (cos, sin) or complex freqs_cis")

    d_r = int(cos.shape[-1])
    d_nope = int(q.shape[-1]) - d_r
    c = cos.unsqueeze(1) if cos.dtype == q.dtype else cos.unsqueeze(1).to(q.dtype)
    s = sin.unsqueeze(1) if sin.dtype == q.dtype else sin.unsqueeze(1).to(q.dtype)
    if d_nope > 0:
        q_pe = q[..., d_nope:]
        q_rot = (q_pe * c) + (_rotate_half(q_pe) * s)
        return torch.cat([q[..., :d_nope], q_rot], dim=-1)
    return (q * c) + (_rotate_half(q) * s)


def apply_rope_partial(
    x: Any,
    cos: Any,
    sin: Any,
    *,
    rope_first: bool = True,
) -> Any:
    """Apply rotary position embeddings to `[B, H, S, D_h]` with exact FP32-safe multiply-then-cast.

    Unlike `apply_rope_single` (which follows MLA `[NoPE | RoPE]` layout and pre-casts cos/sin to
    `x.dtype`), `apply_rope_partial` matches HF partial-RoPE architectures (`Qwen3.5`, `LFM2/3`,
    `Phi`, `GPT-NeoX`: `[RoPE | NoPE]` when `rope_first=True`), preserves FP32 `cos/sin` precision
    during the rotation multiply (preventing LFM3/BF16 RoPE drift), and casts strictly back to
    `x.dtype` so downstream Flash/cuDNN SDPA never hits a dtype mismatch.
    """
    orig_dtype = x.dtype
    c = cos.unsqueeze(1) if int(cos.ndim) == 3 else cos
    s = sin.unsqueeze(1) if int(sin.ndim) == 3 else sin
    rot_dim = int(c.shape[-1])
    total_dim = int(x.shape[-1])
    if rot_dim >= total_dim:
        return ((x * c) + (_rotate_half(x) * s)).to(dtype=orig_dtype)
    if rope_first:
        x_rot, x_pass = x[..., :rot_dim], x[..., rot_dim:]
        out_rot = ((x_rot * c) + (_rotate_half(x_rot) * s)).to(dtype=orig_dtype)
        return torch.cat([out_rot, x_pass], dim=-1)
    x_pass, x_rot = x[..., : total_dim - rot_dim], x[..., total_dim - rot_dim :]
    out_rot = ((x_rot * c) + (_rotate_half(x_rot) * s)).to(dtype=orig_dtype)
    return torch.cat([x_pass, out_rot], dim=-1)


def apply_qk_norm_compat(
    norm_mod: Any | None,
    raw_flat: Any,
    bsz: int,
    seq_len: int,
    head_dim: int,
) -> Any:
    """Apply either full-width QK-norm (`OLMo-Hybrid`) or per-head QK-norm (`Qwen3.5`, `LFM2/3`).

    Returns `[B, S, H, head_dim]` cleanly across both conventions.
    """
    hd = int(head_dim)
    if norm_mod is None:
        return raw_flat.view(int(bsz), int(seq_len), -1, hd)
    w = getattr(norm_mod, "weight", None)
    if w is not None and int(w.shape[-1]) == int(raw_flat.shape[-1]) and int(raw_flat.shape[-1]) != hd:
        return norm_mod(raw_flat).view(int(bsz), int(seq_len), -1, hd)
    return norm_mod(raw_flat.view(int(bsz), int(seq_len), -1, hd))


def unapply_rope_single(x: Any, cos: Any, sin: Any | None = None) -> Any:
    """Invert RoPE on `[B, H, S, D_h]` keys/queries."""
    if sin is None:
        if isinstance(cos, (tuple, list)):
            cos, sin = cos[0], cos[1]
        elif torch.is_complex(cos):
            return apply_rope_single(x, cos.conj())
        else:
            raise ValueError("unapply_rope_single requires either (cos, sin) or complex freqs_cis")
    return apply_rope_single(x, cos, -sin)
