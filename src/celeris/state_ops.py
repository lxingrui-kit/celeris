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
    """Normalized per-layer attention vs recurrent topology for any CausalLM / Hybrid / Linear model.

    Note: `full_attn_indices` preserves KV-pool semantics (all KV-cached attention layers, including
    sliding-window attention). Use `global_attn_indices` vs `sliding_attn_indices` vs
    `mlp_only_indices` when distinguishing global full attention from SWA or MLP-only layers.
    """

    n_layers: int
    full_attn_indices: tuple[int, ...]
    recurrent_indices: tuple[int, ...]
    parallel_indices: tuple[int, ...]
    is_hybrid: bool
    is_pure_linear: bool
    is_parallel_hybrid: bool
    is_fla_cache_model: bool
    layer_kinds: tuple[str, ...]  # per layer: "full_attn" | "sliding_attn" | "recurrent" | "mlp_only" | "parallel_hybrid" | "other"
    global_attn_indices: tuple[int, ...] = ()
    sliding_attn_indices: tuple[int, ...] = ()
    mlp_only_indices: tuple[int, ...] = ()
    non_global_kind: str = ""


def resolve_layer_topology(model: Any) -> HybridLayerTopology:
    """Inspect `model` once via `auto_model_adapter` and return normalized layer indices & kinds.

    Handles dense Transformers, GDN+FA (`Qwen3.5`, `OLMo-Hybrid`), ShortConv+FA (`LFM2-VL`),
    3-way ShortConv+SWA+FA (`LFM3-VL`), Mamba2+FA+MLP (`Granite-4.0-H`, `Nemotron-Nano-v2`),
    Parallel Hybrid (`Falcon-H1`), and Pure-Linear FLA models (`RWKV-7`, `GLA`, `DeltaNet`).
    """
    adapter = auto_model_adapter(model)
    layers = list(getattr(adapter, "layers", ()))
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

    cfg = getattr(model, "config", None)
    tcfg = getattr(cfg, "text_config", cfg)
    raw_lt = getattr(tcfg, "layer_types", None) or getattr(tcfg, "layers_block_type", None)
    if not isinstance(raw_lt, (list, tuple)) or len(raw_lt) != n_layers:
        raw_lt = None

    global_attn: list[int] = []
    sliding_attn: list[int] = []
    mlp_only: list[int] = []
    non_global_kinds: set[str] = set()

    for li in range(n_layers):
        lyr = layers[li] if li < len(layers) else None
        lt_i = str(raw_lt[li]).lower() if raw_lt is not None else ""
        bt_i = str(getattr(lyr, "block_type", "")).lower() if lyr is not None else ""
        eff_t = lt_i or bt_i
        attn_mod = (getattr(lyr, "self_attn", None) or getattr(lyr, "mixer", None)) if lyr is not None else None
        has_sw = bool(attn_mod is not None and getattr(attn_mod, "sliding_window", None) is not None)
        is_swa = ("sliding" in eff_t) or (li in fa_set and has_sw and not getattr(lyr, "is_global", False))

        if li in par_set:
            global_attn.append(li)
        elif li in fa_set:
            if is_swa:
                sliding_attn.append(li)
            else:
                global_attn.append(li)
        elif eff_t in ("mlp", "moe") or (
            li not in rec_set
            and lyr is not None
            and getattr(lyr, "self_attn", None) is None
            and getattr(lyr, "linear_attn", None) is None
            and getattr(lyr, "mamba", None) is None
            and getattr(lyr, "conv", None) is None
            and getattr(lyr, "mixer", None) is not None
            and "attn" not in type(getattr(lyr, "mixer")).__name__.lower()
            and "mamba" not in type(getattr(lyr, "mixer")).__name__.lower()
        ):
            mlp_only.append(li)

        if li in rec_set:
            if eff_t == "mamba" or (lyr is not None and getattr(lyr, "mamba", None) is not None):
                non_global_kinds.add("Mamba2")
            elif eff_t == "conv" or (
                lyr is not None and hasattr(lyr, "is_attention_layer") and not bool(lyr.is_attention_layer)
            ):
                non_global_kinds.add("ShortConv")
            else:
                mx = getattr(lyr, "mixer", None) if lyr is not None else None
                if mx is not None and "mamba" in type(mx).__name__.lower():
                    non_global_kinds.add("Mamba2")
                else:
                    non_global_kinds.add("GDN" if (lyr is not None and getattr(lyr, "linear_attn", None) is not None) else "Recurrent")

    swa_set = set(sliding_attn)
    mlp_set = set(mlp_only)
    kinds: list[str] = []
    for li in range(n_layers):
        if li in par_set:
            kinds.append("parallel_hybrid")
        elif li in swa_set:
            kinds.append("sliding_attn")
        elif li in fa_set:
            kinds.append("full_attn")
        elif li in rec_set:
            kinds.append("recurrent")
        elif li in mlp_set:
            kinds.append("mlp_only")
        else:
            kinds.append("other")

    parts = sorted(non_global_kinds)
    if sliding_attn:
        parts.append("SWA")
    if mlp_only:
        parts.append("MLP")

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
        global_attn_indices=tuple(global_attn),
        sliding_attn_indices=tuple(sliding_attn),
        mlp_only_indices=tuple(mlp_only),
        non_global_kind="+".join(parts),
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


# ---------------------------------------------------------------------------
# Heterogeneous Left-Padded Cache Stacking, Unpacking & Zero-Sync Mask Indexing
# ---------------------------------------------------------------------------


def valid_indices_batch(valid_mask: Any) -> list[Any]:
    """Compute per-row valid column indices with ONE tiny D2H copy instead of `B` blocking GPU `nonzero()` syncs."""
    torch = _get_torch()
    dev = valid_mask.device
    vm_cpu = valid_mask.detach().to("cpu")
    out: list[Any] = []
    for b_i in range(int(vm_cpu.shape[0])):
        idx_cpu = torch.nonzero(vm_cpu[b_i], as_tuple=False).squeeze(-1)
        out.append(idx_cpu.to(device=dev, non_blocking=True) if dev.type == "cuda" else idx_cpu)
    return out


def stack_caches_left_padded(
    b1_caches: Sequence[Any],
    seq_lens: Sequence[int],
    *,
    device: Any | None = None,
) -> tuple[Any, Any]:
    """Stack `B` heterogeneous-length `B=1` caches (HF Dynamic/Hybrid or FLA Cache) into one batched cache + `valid_mask`.

    Shorter KV caches are zero-padded on the left to `max(seq_lens)` while recurrent/conv states
    are concatenated cleanly along dim 0. Returns `(batched_cache, valid_mask)` where `valid_mask`
    has shape `[B, max_len]` (`dtype=torch.long`).
    """
    torch = _get_torch()
    valid = [c.slice_row() if isinstance(c, BatchedCacheSlice) else c for c in b1_caches]
    bsz = len(valid)
    if bsz == 0:
        raise ValueError("stack_caches_left_padded requires at least one cache")
    lens = [int(s) for s in seq_lens]
    if len(lens) != bsz:
        raise ValueError(f"seq_lens length ({len(lens)}) must match b1_caches ({bsz})")
    max_len = max(lens)
    tdev = torch.device(device) if device is not None else None

    if bsz == 1:
        c0 = clone_cache(valid[0], device=tdev, detach=True)
        vm_dev = tdev if tdev is not None else torch.device("cpu")
        if tdev is None:
            for _, t in flatten_state_value(getattr(c0, "layers", c0)):
                if torch.is_tensor(t):
                    vm_dev = t.device
                    break
        return c0, torch.ones((1, max_len), dtype=torch.long, device=vm_dev)

    # Pure equal-length fast path delegates straight to `concat_caches`
    if len(set(lens)) == 1:
        merged = concat_caches(valid, device=tdev)
        vm_dev = tdev if tdev is not None else torch.device("cpu")
        if tdev is None:
            for _, t in flatten_state_value(getattr(merged, "layers", merged)):
                if torch.is_tensor(t):
                    vm_dev = t.device
                    break
        return merged, torch.ones((bsz, max_len), dtype=torch.long, device=vm_dev)

    # FLA pure-linear caches have fixed-size recurrent/conv states (no KV seq dim!)
    if is_fla_cache_obj(valid[0]):
        merged = concat_caches(valid, device=tdev)
        vm_dev = tdev if tdev is not None else torch.device("cpu")
        if tdev is None:
            for _, t in flatten_state_value(getattr(merged, "layers", getattr(merged, "states", merged))):
                if torch.is_tensor(t):
                    vm_dev = t.device
                    break
        return merged, torch.ones((bsz, max_len), dtype=torch.long, device=vm_dev)

    def _cat_state(vals: list[Any]) -> Any:
        v0 = vals[0]
        if v0 is None:
            return None
        if torch.is_tensor(v0):
            ts = [v.detach().to(tdev, non_blocking=True) if tdev is not None else v.detach() for v in vals]
            return torch.cat(ts, dim=0).contiguous() if v0.ndim >= 1 else ts[0].clone()
        if isinstance(v0, tuple):
            return tuple(_cat_state([v[i] for v in vals]) for i in range(len(v0)))
        if isinstance(v0, list):
            return [_cat_state([v[i] for v in vals]) for i in range(len(v0))]
        if isinstance(v0, dict):
            return {k: _cat_state([v[k] for v in vals]) for k in v0.keys()}
        return copy.deepcopy(v0)

    def _left_pad_kv_list(kv_tensors: list[Any]) -> Any:
        parts: list[Any] = []
        for idx_b, t in enumerate(kv_tensors):
            td = t.detach().to(tdev, non_blocking=True) if tdev is not None else t.detach()
            cur_s = int(td.shape[-2])
            if cur_s < max_len:
                pad_s = max_len - cur_s
                z_shape = (*td.shape[:-2], pad_s, int(td.shape[-1]))
                td = torch.cat([torch.zeros(z_shape, dtype=td.dtype, device=td.device), td], dim=-2)
            parts.append(td)
        return torch.cat(parts, dim=0).contiguous()

    c0 = valid[0]
    out = make_empty_like_cache(c0)
    vm_dev = tdev if tdev is not None else torch.device("cpu")

    layers0 = getattr(c0, "layers", None)
    if isinstance(layers0, (list, tuple)):
        new_layers: list[Any] = []
        for li in range(len(layers0)):
            l0 = layers0[li]
            l_all = [c.layers[li] for c in valid]
            if hasattr(l0, "_k_buf") and hasattr(l0, "_v_buf") and hasattr(l0, "_cur"):
                from celeris.kv_utils import PreallocatedDynamicLayer

                k_cat = _left_pad_kv_list([lx.keys for lx in l_all])
                v_cat = _left_pad_kv_list([lx.values for lx in l_all])
                vm_dev = k_cat.device
                new_layers.append(PreallocatedDynamicLayer(k_cat, v_cat, max_len))
                continue
            cl = copy.copy(l0)
            if tdev is not None and getattr(cl, "device", None) is not None:
                cl.device = tdev
            for attr in ("keys", "values"):
                if torch.is_tensor(getattr(l0, attr, None)):
                    cat_t = _left_pad_kv_list([getattr(lx, attr) for lx in l_all])
                    vm_dev = cat_t.device
                    setattr(cl, attr, cat_t)
            for d_attr in ("conv_states", "recurrent_states"):
                if isinstance(getattr(l0, d_attr, None), dict):
                    setattr(cl, d_attr, _cat_state([getattr(lx, d_attr) for lx in l_all]))
                elif torch.is_tensor(getattr(l0, d_attr, None)):
                    setattr(cl, d_attr, _cat_state([getattr(lx, d_attr) for lx in l_all]))
            if isinstance(getattr(l0, "state", None), dict):
                cl.state = _cat_state([lx.state for lx in l_all])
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
                cl.cumulative_length_linear = torch.tensor(max_len, dtype=cl_lin.dtype, device=vm_dev)
            new_layers.append(cl)
        out.layers = new_layers
        if hasattr(out, "layer_class_to_replicate"):
            out.layer_class_to_replicate = None
    elif isinstance(getattr(c0, "key_cache", None), list) and isinstance(getattr(c0, "value_cache", None), list):
        out.key_cache = [_left_pad_kv_list([c.key_cache[li] for c in valid]) for li in range(len(c0.key_cache))]
        out.value_cache = [_left_pad_kv_list([c.value_cache[li] for c in valid]) for li in range(len(c0.value_cache))]
        if out.key_cache and torch.is_tensor(out.key_cache[0]):
            vm_dev = out.key_cache[0].device
    else:
        out = concat_caches(valid, device=tdev)

    vm = torch.zeros((bsz, max_len), dtype=torch.long, device=vm_dev)
    for bi, sl in enumerate(lens):
        if sl > 0:
            vm[bi, max_len - sl :] = 1
    return out, vm


def unpack_batch_cache_to_single(
    batch_cache: Any,
    row_idx: int,
    valid_indices: Any,
    seq_len: int,
) -> Any:
    """Extract one exact unpadded `B=1` cache from a left-padded batched cache using `valid_indices`."""
    if batch_cache is None:
        return None
    if is_fla_cache_obj(batch_cache):
        return slice_cache_item(batch_cache, row_idx, pad_left=0)

    torch = _get_torch()
    ri = int(row_idx)
    out = make_empty_like_cache(batch_cache)
    layers = getattr(batch_cache, "layers", None)
    if isinstance(layers, (list, tuple)):
        new_layers: list[Any] = []
        for lyr in layers:
            if hasattr(lyr, "_k_buf") and hasattr(lyr, "_v_buf") and hasattr(lyr, "_cur"):
                from celeris.kv_utils import PreallocatedDynamicLayer

                k_sel = lyr.keys[ri : ri + 1, :, valid_indices, :].detach().contiguous()
                v_sel = lyr.values[ri : ri + 1, :, valid_indices, :].detach().contiguous()
                new_layers.append(PreallocatedDynamicLayer(k_sel, v_sel, int(k_sel.shape[2])))
                continue
            sl = copy.copy(lyr)
            for d_attr in ("conv_states", "recurrent_states"):
                if hasattr(lyr, d_attr):
                    val = getattr(lyr, d_attr)
                    if isinstance(val, dict):
                        setattr(
                            sl,
                            d_attr,
                            {
                                k: (v[ri : ri + 1].detach().clone() if torch.is_tensor(v) else copy.deepcopy(v))
                                for k, v in val.items()
                            },
                        )
                    elif torch.is_tensor(val):
                        setattr(sl, d_attr, val[ri : ri + 1].detach().clone())
            for b_attr in (
                "is_conv_states_initialized",
                "is_recurrent_states_initialized",
                "has_previous_state",
                "conv_kernel_size",
                "_has_conv_state",
                "_has_rec_state",
            ):
                bv = getattr(lyr, b_attr, None)
                if isinstance(bv, dict):
                    setattr(sl, b_attr, dict(bv))
            clen = getattr(lyr, "cumulative_length_linear", None)
            if torch.is_tensor(clen):
                sl.cumulative_length_linear = torch.tensor(int(seq_len), dtype=clen.dtype, device=clen.device)
            k_t = getattr(lyr, "keys", None)
            v_t = getattr(lyr, "values", None)
            if torch.is_tensor(k_t):
                sl.keys = k_t[ri : ri + 1, :, valid_indices, :].detach().contiguous()
            if torch.is_tensor(v_t):
                sl.values = v_t[ri : ri + 1, :, valid_indices, :].detach().contiguous()
            new_layers.append(sl)
        out.layers = new_layers
        if hasattr(out, "layer_class_to_replicate"):
            out.layer_class_to_replicate = None
        return out

    if isinstance(getattr(batch_cache, "key_cache", None), list) and isinstance(
        getattr(batch_cache, "value_cache", None), list
    ):
        out.key_cache = [k[ri : ri + 1, :, valid_indices, :].detach().contiguous() for k in batch_cache.key_cache]
        out.value_cache = [v[ri : ri + 1, :, valid_indices, :].detach().contiguous() for v in batch_cache.value_cache]
        return out

    return slice_cache_item(batch_cache, ri, pad_left=0)


# ---------------------------------------------------------------------------
# Cross-Architecture Recurrent Kernel Site Introspection & Arg Normalization
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RecurrentKernelSite:
    """One patchable recurrent/SSM kernel call site resolved across HF/FLA versions."""

    owner: Any
    attr: str
    fn: Any
    arch: str   # "gdn" | "mamba2" | "rwkv7"
    scope: str  # "instance" | "module"


def _resolve_layers_seq(model_or_layers: Any) -> list[Any]:
    if isinstance(model_or_layers, (list, tuple)):
        return list(model_or_layers)
    from celeris.model_spec import extract_model_layers

    return list(extract_model_layers(model_or_layers))


def _classify_recurrent_layer(layer: Any) -> tuple[str | None, Any]:
    """Return `(arch, submodule)` where `arch` in `('gdn', 'mamba2', 'rwkv7')` or `(None, None)`."""
    from celeris.model_spec import get_layer_recurrent_module

    sub = get_layer_recurrent_module(layer)
    if sub is None:
        sub = getattr(layer, "linear_attn", None) or getattr(layer, "mamba", None) or getattr(layer, "attn", None)
    if sub is None:
        return None, None
    cls_low = type(sub).__name__.lower()
    mod_low = str(getattr(type(sub), "__module__", "")).lower()
    if "rwkv7" in cls_low or "rwkv7" in mod_low:
        return "rwkv7", sub
    if "mamba" in cls_low or "mamba" in mod_low or hasattr(sub, "A_log"):
        return "mamba2", sub
    if (
        "gateddeltanet" in cls_low
        or "gdn" in cls_low
        or "deltanet" in cls_low
        or hasattr(layer, "linear_attn")
        or hasattr(sub, "chunk_gated_delta_rule")
    ):
        return "gdn", sub
    return None, None


def recurrent_state_layout(model_or_layers: Any, layer_idx: int) -> str:
    """Return native recurrent-state matrix axis order for `layer_idx`.

    - `"key_last"`: Mamba-2 native `[B, H, P, N]` (`P = D_v` axis -2, `N = D_k` axis -1).
    - `"key_first"`: GDN / RWKV-7 / GLA canonical `[B, H, D_k, D_v]`.
    """
    layers = _resolve_layers_seq(model_or_layers)
    li = int(layer_idx)
    if 0 <= li < len(layers):
        arch, _ = _classify_recurrent_layer(layers[li])
        if arch == "mamba2":
            return "key_last"
    return "key_first"


def resolve_recurrent_kernel_sites(
    model_or_layers: Any,
    layer_indices: Sequence[int] | None = None,
) -> list[RecurrentKernelSite]:
    """Resolve all patchable GDN / Mamba-2 / RWKV-7 kernel call sites across HF `<=5.14` & `>=5.15` and FLA."""
    import sys as _sys

    layers = _resolve_layers_seq(model_or_layers)
    idxs = list(range(len(layers))) if layer_indices is None else [int(i) for i in layer_indices if 0 <= int(i) < len(layers)]

    sites: list[RecurrentKernelSite] = []
    seen_inst: set[tuple[int, str]] = set()
    seen_mod: set[tuple[int, str]] = set()

    for li in idxs:
        arch, sub = _classify_recurrent_layer(layers[li])
        if arch is None or sub is None:
            continue
        py_mod = _sys.modules.get(type(sub).__module__)

        if arch == "gdn":
            for attr in ("chunk_gated_delta_rule", "recurrent_gated_delta_rule"):
                fn = getattr(sub, attr, None)
                if callable(fn) and (id(sub), attr) not in seen_inst:
                    seen_inst.add((id(sub), attr))
                    sites.append(RecurrentKernelSite(sub, attr, fn, "gdn", "instance"))
            if py_mod is not None:
                for attr in (
                    "chunk_gated_delta_rule",
                    "torch_chunk_gated_delta_rule",
                    "recurrent_gated_delta_rule",
                    "torch_recurrent_gated_delta_rule",
                ):
                    fn = getattr(py_mod, attr, None)
                    if callable(fn) and (id(py_mod), attr) not in seen_mod:
                        seen_mod.add((id(py_mod), attr))
                        sites.append(RecurrentKernelSite(py_mod, attr, fn, "gdn", "module"))
        elif arch == "mamba2":
            if py_mod is not None:
                for attr in ("mamba2_chunk_scan", "mamba2_selective_state_update"):
                    fn = getattr(py_mod, attr, None)
                    if callable(fn) and (id(py_mod), attr) not in seen_mod:
                        seen_mod.add((id(py_mod), attr))
                        sites.append(RecurrentKernelSite(py_mod, attr, fn, "mamba2", "module"))
        elif arch == "rwkv7":
            if py_mod is not None:
                for attr in ("chunk_rwkv7", "fused_mul_recurrent_rwkv7"):
                    fn = getattr(py_mod, attr, None)
                    if callable(fn) and (id(py_mod), attr) not in seen_mod:
                        seen_mod.add((id(py_mod), attr))
                        sites.append(RecurrentKernelSite(py_mod, attr, fn, "rwkv7", "module"))

    return sites


def extract_gdr_args(args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize `(query, key, value, g, beta)` across HF (`query/key/value`) and FLA (`q/k/v`) signatures.

    Returns dict with keys `'query'`, `'key'`, `'value'`, `'g'`, `'beta'`, and `'locations'`
    (mapping canonical name -> `('kw', name)` or `('pos', idx)`). Includes positional `(g, beta)`
    sign-order safeguard when both are passed positionally.
    """
    torch = _get_torch()
    specs = (
        ("query", 0, ("query", "q")),
        ("key", 1, ("key", "k")),
        ("value", 2, ("value", "v")),
        ("g", 3, ("g", "gk")),
        ("beta", 4, ("beta", "b")),
    )
    vals: dict[str, Any] = {}
    locs: dict[str, tuple[str, Any]] = {}
    for canonical, pos_idx, aliases in specs:
        found = False
        for al in aliases:
            if al in kwargs:
                vals[canonical] = kwargs[al]
                locs[canonical] = ("kw", al)
                found = True
                break
        if not found:
            if pos_idx < len(args):
                vals[canonical] = args[pos_idx]
                locs[canonical] = ("pos", pos_idx)
            else:
                vals[canonical] = None

    gv, bv = vals["g"], vals["beta"]
    if (
        torch.is_tensor(gv)
        and torch.is_tensor(bv)
        and locs.get("g", ("",))[0] == "pos"
        and locs.get("beta", ("",))[0] == "pos"
    ):
        g_pos_frac = float((gv.detach().float() > 1e-4).float().mean().item())
        b_neg_frac = float((bv.detach().float() < -1e-4).float().mean().item())
        if g_pos_frac > 0.5 and b_neg_frac > 0.5:
            vals["g"], vals["beta"] = bv, gv
            locs["g"], locs["beta"] = locs["beta"], locs["g"]

    vals["locations"] = locs
    return vals


__all__ = [
    "HybridLayerTopology",
    "RecurrentKernelSite",
    "cache_nbytes",
    "cache_to_prefilled_kv_payload",
    "clone_cache",
    "compact_cache",
    "concat_caches",
    "expand_cache",
    "extract_gdr_args",
    "get_conv_state",
    "get_ffn_state",
    "get_recurrent_state",
    "recurrent_state_layout",
    "resolve_layer_topology",
    "resolve_recurrent_kernel_sites",
    "scoped_attr_patch",
    "set_conv_state",
    "set_recurrent_state",
    "slice_cache_item",
    "stack_caches_left_padded",
    "unpack_batch_cache_to_single",
    "valid_indices_batch",
]
