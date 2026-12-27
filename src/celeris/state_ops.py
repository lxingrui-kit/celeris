"""Unified cross-architecture recurrent/conv/KV state operations & cycle-free patching.

100% standalone inside `celeris` (ZERO `velarun` dependency; requires only PyTorch).
Provides canonical read/write/clone/slice/compact/concat/expand primitives across ALL
supported cache formats:
  - HF `DynamicCache` / `HybridCache` / `Qwen3_5DynamicCache` / `PreallocatedDynamicLayer`
  - HF `HybridMambaAttentionDynamicCache` (`Granite-4.0-H`, `Bamba`, `Jamba`, `Nemotron-H`)
  - HF `FalconH1` parallel hybrid (`LinearAttentionAndFullAttentionLayer`)
  - FLA `FLACache` / `Cache` / `LegacyFLACache` (`RWKV-7`, `Mamba2`, `GDN`, `GLA`, `KDA`)
  - Legacy transformers v4 `MambaCache` / `Mamba2Cache`
  - Celeris `HybridPagedRecurrentCache`, `PureRecurrentStaticCache`, `BatchedCacheSlice`
"""
from __future__ import annotations

from contextlib import contextmanager
import copy
from dataclasses import dataclass
from typing import Any, Iterator, Mapping, Sequence

from celeris.kv_utils import extract_kv_pairs
from celeris.model_adapter import auto_model_adapter
from celeris.state_tree import (
    BatchedCacheSlice,
    flatten_state_value,
    get_conv_state,
    get_ffn_state,
    get_recurrent_state,
    has_any_recurrent_state,
    is_fla_cache_obj,
    make_empty_like_cache,
    map_cache_tensors,
    map_state_value,
)

try:
    import torch as _torch  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    _torch = None  # type: ignore[assignment]


_MISSING = object()


def _get_torch() -> Any:
    global _torch
    if _torch is None:
        import torch  # type: ignore[import-not-found]

        _torch = torch
    return _torch


# ---------------------------------------------------------------------------
# Cycle-free attribute/method patching (prevents `cache.update_conv_state = orig` leaks!)
# ---------------------------------------------------------------------------


@contextmanager
def scoped_attr_patch(obj: Any, attr: str, value: Any) -> Iterator[Any]:
    """Safely patch `obj.<attr> = value` and restore via `delattr` if not originally in `obj.__dict__`.

    Eliminates Python bound-method self-reference cycles (`obj -> __dict__ -> bound_method -> obj`)
    that otherwise pin GPU caches in VRAM until cyclic GC runs.
    """
    d = getattr(obj, "__dict__", None)
    had_own = isinstance(d, dict) and (attr in d)
    orig_own = d[attr] if had_own else _MISSING
    prev_val = orig_own if had_own else getattr(obj, attr, None)
    setattr(obj, attr, value)
    try:
        yield prev_val
    finally:
        if had_own:
            try:
                setattr(obj, attr, orig_own)
            except Exception:
                if isinstance(d, dict):
                    d[attr] = orig_own
        else:
            if isinstance(d, dict):
                d.pop(attr, None)
            else:
                try:
                    delattr(obj, attr)
                except Exception:
                    pass


# ---------------------------------------------------------------------------
# Layer topology introspection
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HybridLayerTopology:
    """Normalized per-layer attention vs recurrent topology for any CausalLM / Hybrid / Linear model."""

    n_layers: int
    full_attn_indices: tuple[int, ...]
    recurrent_indices: tuple[int, ...]
    parallel_indices: tuple[int, ...]
    is_hybrid: bool
    is_pure_linear: bool
    is_parallel_hybrid: bool
    is_fla_cache_model: bool
    layer_kinds: tuple[str, ...]  # per layer: "full_attn" | "recurrent" | "parallel_hybrid" | "other"


def resolve_layer_topology(model: Any) -> HybridLayerTopology:
    """Inspect `model` once via `auto_model_adapter` and return normalized layer indices & kinds."""
    adapter = auto_model_adapter(model)
    n_layers = int(adapter.n_layers)
    fa = tuple(int(i) for i in getattr(adapter, "full_attn_layer_indices", ()))
    rec = tuple(int(i) for i in getattr(adapter, "recurrent_layer_indices", ()))
    fa_set = set(fa)
    rec_set = set(rec)
    if not fa_set and not rec_set and n_layers > 0:
        # Pure dense transformer where adapter didn't enumerate hybrid splits
        fa = tuple(range(n_layers))
        fa_set = set(fa)
    par = tuple(sorted(fa_set & rec_set))
    par_set = set(par)

    kinds: list[str] = []
    for li in range(n_layers):
        if li in par_set:
            kinds.append("parallel_hybrid")
        elif li in fa_set:
            kinds.append("full_attn")
        elif li in rec_set:
            kinds.append("recurrent")
        else:
            kinds.append("other")

    return HybridLayerTopology(
        n_layers=n_layers,
        full_attn_indices=fa,
        recurrent_indices=rec,
        parallel_indices=par,
        is_hybrid=bool(getattr(adapter, "is_hybrid_attn", False)),
        is_pure_linear=bool(len(rec_set) > 0 and len(fa_set) == 0),
        is_parallel_hybrid=bool(len(par_set) > 0),
        is_fla_cache_model=bool(getattr(adapter, "is_fla_cache_model", False)),
        layer_kinds=tuple(kinds),
    )


# ---------------------------------------------------------------------------
# Canonical state mutators (companion to state_tree.get_*_state)
# ---------------------------------------------------------------------------


def set_recurrent_state(cache: Any, layer_idx: int, value: Any, *, state_idx: int = 0) -> bool:
    """Write a recurrent/SSM state back into `cache` at `layer_idx` across all HF/FLA/Mamba formats.

    Returns True if written, False if `layer_idx` is not a recurrent layer on `cache`.
    """
    if cache is None or isinstance(cache, BatchedCacheSlice):
        return False
    li = int(layer_idx)
    if li < 0:
        return False

    layers = getattr(cache, "layers", None)
    if isinstance(layers, (list, tuple)) and li < len(layers):
        lyr = layers[li]
        # FLA FLALayer (`lyr.state["recurrent_state"]`)
        st = getattr(lyr, "state", None)
        if isinstance(st, dict) and not hasattr(lyr, "recurrent_states"):
            st["recurrent_state"] = value
            return True
        # HF DynamicCache / HybridCache / Qwen3_5DynamicCache / FalconH1 (`lyr.recurrent_states[state_idx]`)
        rs = getattr(lyr, "recurrent_states", None)
        if isinstance(rs, dict):
            rs[state_idx] = value
            hp = getattr(lyr, "has_previous_state", None)
            if isinstance(hp, dict):
                hp[state_idx] = value is not None
            is_init = getattr(lyr, "is_recurrent_states_initialized", None)
            if isinstance(is_init, dict):
                is_init[state_idx] = value is not None
            return True
        return False

    # LegacyFLACache (`cache.states[li]["recurrent_state"]`)
    states = getattr(cache, "states", None)
    if isinstance(states, (list, tuple)) and li < len(states) and isinstance(states[li], dict):
        states[li]["recurrent_state"] = value
        return True

    # Legacy v4 MambaCache / Mamba2Cache (`cache.ssm_states[li]`)
    ss_list = getattr(cache, "ssm_states", None)
    if isinstance(ss_list, list) and li < len(ss_list):
        ss_list[li] = value
        return True
    if _torch is not None and _torch.is_tensor(ss_list) and li < int(ss_list.shape[0]):
        ss_list[li].copy_(value)
        return True

    return False


def set_conv_state(cache: Any, layer_idx: int, value: Any, *, state_idx: int = 0) -> bool:
    """Write a conv1d/token-shift state back into `cache` at `layer_idx` across all HF/FLA/Mamba formats."""
    if cache is None or isinstance(cache, BatchedCacheSlice):
        return False
    li = int(layer_idx)
    if li < 0:
        return False

    layers = getattr(cache, "layers", None)
    if isinstance(layers, (list, tuple)) and li < len(layers):
        lyr = layers[li]
        st = getattr(lyr, "state", None)
        if isinstance(st, dict) and not hasattr(lyr, "conv_states"):
            st["conv_state"] = value
            return True
        cs = getattr(lyr, "conv_states", None)
        if isinstance(cs, dict):
            cs[state_idx] = value
            hp = getattr(lyr, "has_previous_state", None)
            if isinstance(hp, dict):
                hp[state_idx] = value is not None
            is_init = getattr(lyr, "is_conv_states_initialized", None)
            if isinstance(is_init, dict):
                is_init[state_idx] = value is not None
            return True
        return False

    states = getattr(cache, "states", None)
    if isinstance(states, (list, tuple)) and li < len(states) and isinstance(states[li], dict):
        states[li]["conv_state"] = value
        return True

    cs_list = getattr(cache, "conv_states", None)
    if isinstance(cs_list, list) and li < len(cs_list):
        cs_list[li] = value
        return True
    if _torch is not None and _torch.is_tensor(cs_list) and li < int(cs_list.shape[0]):
        cs_list[li].copy_(value)
        return True

    return False


# ---------------------------------------------------------------------------
# Universal cache memory accounting & batch algebra
# ---------------------------------------------------------------------------


def cache_nbytes(cache: Any) -> int:
    """Compute exact tensor memory footprint (bytes) of ANY HF/FLA/Mamba/Celeris cache."""
    if cache is None:
        return 0
    if isinstance(cache, BatchedCacheSlice):
        # Estimate 1/B share of underlying batched cache
        tot = cache_nbytes(cache.cache)
        return tot // max(1, int(cache.batch_size))

    torch = _get_torch()
    seen_ptrs: set[tuple[int, int]] = set()
    total = [0]

    def _add_val(val: Any) -> None:
        if val is None:
            return
        if torch.is_tensor(val):
            nb = int(val.numel()) * int(val.element_size())
            if nb > 0:
                pk = (int(val.data_ptr()), nb)
                if pk not in seen_ptrs:
                    seen_ptrs.add(pk)
                    total[0] += nb
            return
        flat, _ = flatten_state_value(val)
        for _, t in flat:
            if torch.is_tensor(t):
                nb = int(t.numel()) * int(t.element_size())
                if nb > 0:
                    pk = (int(t.data_ptr()), nb)
                    if pk not in seen_ptrs:
                        seen_ptrs.add(pk)
                        total[0] += nb

    layers = getattr(cache, "layers", None)
    if isinstance(layers, (list, tuple)):
        for lyr in layers:
            for attr in ("keys", "values", "conv_states", "recurrent_states", "state", "cumulative_length_linear"):
                _add_val(getattr(lyr, attr, None))
        return total[0]

    for attr in ("states", "key_cache", "value_cache", "conv_states", "ssm_states"):
        v = getattr(cache, attr, None)
        if v is not None:
            _add_val(v)
    if total[0] == 0 and isinstance(cache, (list, tuple, Mapping)):
        _add_val(cache)
    return total[0]


def clone_cache(cache: Any, *, device: Any | None = None, detach: bool = True) -> Any:
    """Deep-clone ANY cache (HF DynamicCache / Hybrid / Mamba / Falcon-H1 / FLA) onto `device`."""
    if cache is None:
        return None
    if detach:
        return map_cache_tensors(cache, lambda t: t.detach().clone(), target_device=device)
    return map_cache_tensors(cache, lambda t: t.clone(), target_device=device)


def slice_cache_item(
    cache: Any,
    row_idx: int,
    *,
    pad_left: int = 0,
    device: Any | None = None,
) -> Any:
    """Extract a standalone contiguous `B=1` cache for batch element `row_idx` (trimming `pad_left` KV tokens)."""
    if cache is None:
        return None
    ri = int(row_idx)
    return map_cache_tensors(
        cache,
        lambda t: t[ri : ri + 1].detach().clone().contiguous(),
        pad_left=max(0, int(pad_left)),
        target_device=device,
    )


def compact_cache(cache: Any, keep_indices: Sequence[int]) -> Any:
    """Select surviving rows `keep_indices` from a batched cache (for Zero-Pad Staircase prefill)."""
    if cache is None:
        return None
    keep = [int(i) for i in keep_indices]
    if not keep:
        return None
    torch = _get_torch()
    idx_cache: dict[Any, Any] = {}

    def _sel(t: Any) -> Any:
        if t.ndim == 0:
            return t.detach().clone()
        dev = t.device
        idx_t = idx_cache.get(dev)
        if idx_t is None:
            idx_t = torch.tensor(keep, dtype=torch.long, device=dev)
            idx_cache[dev] = idx_t
        return t.index_select(0, idx_t).detach().contiguous()

    return map_cache_tensors(cache, _sel)


def expand_cache(cache_b1: Any, batch_size: int, *, device: Any | None = None) -> Any:
    """Expand a `B=1` prefix cache into an independent mutable `[batch_size, ...]` cache on `device`."""
    if cache_b1 is None:
        return None
    bsz = max(1, int(batch_size))
    if bsz == 1:
        return clone_cache(cache_b1, device=device, detach=True)
    return map_cache_tensors(
        cache_b1,
        lambda t: (
            t.detach().expand(bsz, *t.shape[1:]).clone().contiguous()
            if (t.ndim >= 1 and int(t.shape[0]) == 1)
            else t.detach().clone()
        ),
        target_device=device,
    )


def concat_caches(caches: Sequence[Any], *, device: Any | None = None) -> Any:
    """Concatenate a sequence of `B=1` (or multi-row) caches along batch dim 0 into one batched cache."""
    valid = [c.slice_row() if isinstance(c, BatchedCacheSlice) else c for c in caches if c is not None]
    if not valid:
        return None
    if len(valid) == 1:
        return clone_cache(valid[0], device=device, detach=True)

    torch = _get_torch()
    tdev = torch.device(device) if device is not None else None

    def _cat_vals(vals: list[Any]) -> Any:
        v0 = vals[0]
        if v0 is None:
            return None
        if torch.is_tensor(v0):
            ts = [v.detach().to(tdev) if tdev is not None else v.detach() for v in vals]
            return torch.cat(ts, dim=0).contiguous() if v0.ndim >= 1 else ts[0].clone()
        if isinstance(v0, tuple):
            return tuple(_cat_vals([v[i] for v in vals]) for i in range(len(v0)))
        if isinstance(v0, list):
            return [_cat_vals([v[i] for v in vals]) for i in range(len(v0))]
        if isinstance(v0, dict):
            return {k: _cat_vals([v[k] for v in vals]) for k in v0.keys()}
        return copy.deepcopy(v0)

    c0 = valid[0]
    out = make_empty_like_cache(c0)

    # 1. Layer-based caches (HF DynamicCache / Hybrid / FalconH1 / Qwen3.5 / FLACache)
    layers0 = getattr(c0, "layers", None)
    if isinstance(layers0, (list, tuple)):
        new_layers: list[Any] = []
        is_fla = is_fla_cache_obj(c0)
        for li in range(len(layers0)):
            l0 = layers0[li]
            l_all = [c.layers[li] for c in valid]
            if hasattr(l0, "_k_buf") and hasattr(l0, "_v_buf") and hasattr(l0, "_cur"):
                from celeris.kv_utils import PreallocatedDynamicLayer

                k_cat = _cat_vals([lx.keys for lx in l_all])
                v_cat = _cat_vals([lx.values for lx in l_all])
                new_layers.append(PreallocatedDynamicLayer(k_cat, v_cat, int(k_cat.shape[2])))
                continue
            cl = copy.copy(l0)
            if tdev is not None and getattr(cl, "device", None) is not None:
                cl.device = tdev
            for attr in ("keys", "values"):
                if torch.is_tensor(getattr(l0, attr, None)):
                    setattr(cl, attr, _cat_vals([getattr(lx, attr) for lx in l_all]))
            for d_attr in ("conv_states", "recurrent_states"):
                if isinstance(getattr(l0, d_attr, None), dict):
                    setattr(cl, d_attr, _cat_vals([getattr(lx, d_attr) for lx in l_all]))
            if isinstance(getattr(l0, "state", None), dict):
                cl.state = _cat_vals([lx.state for lx in l_all])
            for b_attr in (
                "is_conv_states_initialized",
                "is_recurrent_states_initialized",
                "has_previous_state",
                "conv_kernel_size",
                "_has_conv_state",
                "_has_rec_state",
            ):
                bv = getattr(l0, b_attr, None)
                if isinstance(bv, dict):
                    setattr(cl, b_attr, dict(bv))
            cl_lin = getattr(l0, "cumulative_length_linear", None)
            if torch.is_tensor(cl_lin):
                cl.cumulative_length_linear = _cat_vals([lx.cumulative_length_linear for lx in l_all])
            new_layers.append(cl)
        out.layers = new_layers
        if hasattr(out, "layer_class_to_replicate") and not is_fla:
            out.layer_class_to_replicate = None
        return out

    # 2. LegacyFLACache (`cache.states`)
    if isinstance(getattr(c0, "states", None), list):
        out.states = [
            _cat_vals([c.states[li] for c in valid])
            for li in range(len(c0.states))
        ]
        return out

    # 3. Legacy HF v4 `key_cache` / `value_cache`
    if isinstance(getattr(c0, "key_cache", None), list) and isinstance(getattr(c0, "value_cache", None), list):
        out.key_cache = [_cat_vals([c.key_cache[li] for c in valid]) for li in range(len(c0.key_cache))]
        out.value_cache = [_cat_vals([c.value_cache[li] for c in valid]) for li in range(len(c0.value_cache))]
        return out

    # 4. Legacy v4 MambaCache (`conv_states` / `ssm_states`)
    if getattr(c0, "conv_states", None) is not None or getattr(c0, "ssm_states", None) is not None:
        out = copy.copy(c0)
        if getattr(c0, "conv_states", None) is not None:
            out.conv_states = _cat_vals([c.conv_states for c in valid])
        if getattr(c0, "ssm_states", None) is not None:
            out.ssm_states = _cat_vals([c.ssm_states for c in valid])
        return out

    return c0


def cache_to_prefilled_kv_payload(cache_b1: Any) -> Any:
    """Convert a `B=1` cache into the `kv_payload` format expected by `PrefilledSlot`."""
    if cache_b1 is None:
        return []
    if has_any_recurrent_state(cache_b1):
        return cache_b1
    pairs = extract_kv_pairs(cache_b1)
    return [(k.detach().contiguous(), v.detach().contiguous()) for k, v in pairs]


__all__ = [
    "HybridLayerTopology",
    "cache_nbytes",
    "cache_to_prefilled_kv_payload",
    "clone_cache",
    "compact_cache",
    "concat_caches",
    "expand_cache",
    "get_conv_state",
    "get_ffn_state",
    "get_recurrent_state",
    "resolve_layer_topology",
    "scoped_attr_patch",
    "set_conv_state",
    "set_recurrent_state",
    "slice_cache_item",
]
