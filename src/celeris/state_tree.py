"""Universal Pytree State Codec across HF, FLA, Mamba, and Celeris static caches.

Provides zero-hardcode flatten / reconstruct / map / inspect primitives for EVERY cache container:
  - HuggingFace `DynamicCache` / `HybridCache` / `Qwen3_5DynamicCache`
    (`layers[i].keys`, `.values`, `.conv_states`, `.recurrent_states`, `cumulative_length_linear`)
  - FLA `FLACache` / `Cache` (`layers[i].state` dict with `recurrent_state`, `conv_state`,
    `ffn_state`, `attn_state` where ANY value may be a `Tensor`, `tuple`, `list`, `dict`,
    `@dataclass`, scalar, or `None` — including `None` inside tuples and heterogeneous shapes,
    plus `seq_dim = 1` for `attn_state` vs `seq_dim = 2` for HF `keys`/`values`)
  - FLA `LegacyFLACache` (`cache.states[i]` dict)
  - Legacy transformers v4 `MambaCache` / `Mamba2Cache` (`cache.conv_states[i]`, `cache.ssm_states[i]`)
  - Celeris `HybridPagedRecurrentCache`, `PureRecurrentStaticCache`, and `BatchedCacheSlice`
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, fields, is_dataclass
from typing import Any, Callable, Mapping, Sequence

try:
    import torch as _torch  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional dependency
    _torch = None  # type: ignore[assignment]


def _get_torch() -> Any:
    global _torch
    if _torch is None:
        import torch  # type: ignore[import-not-found]

        _torch = torch
    return _torch


def _is_tensor(val: Any) -> bool:
    t = _torch
    if t is None:
        return False
    return bool(t.is_tensor(val))


# ---------------------------------------------------------------------------
# Lightweight pytree schemas (zero-overhead single-tensor & flat-tuple paths)
# ---------------------------------------------------------------------------


class _TensorSchema:
    __slots__ = ()

    def __repr__(self) -> str:
        return "TensorSchema"


class _NoneSchema:
    __slots__ = ()

    def __repr__(self) -> str:
        return "NoneSchema"


_TENSOR_SCHEMA = _TensorSchema()
_NONE_SCHEMA = _NoneSchema()


class _LiteralSchema:
    __slots__ = ("value",)

    def __init__(self, value: Any) -> None:
        self.value = value

    def __repr__(self) -> str:
        return f"LiteralSchema({self.value!r})"


class _SeqSchema:
    __slots__ = ("kind", "children", "counts", "total_leaves", "all_simple")

    def __init__(self, kind: type, children: tuple[Any, ...], counts: tuple[int, ...]) -> None:
        self.kind = kind
        self.children = children
        self.counts = counts
        self.total_leaves = sum(counts)
        self.all_simple = all(
            (c is _TENSOR_SCHEMA or c is _NONE_SCHEMA or isinstance(c, _LiteralSchema)) for c in children
        )

    def __repr__(self) -> str:
        return f"SeqSchema({self.kind.__name__}, {self.children!r})"


class _DictSchema:
    __slots__ = ("keys", "children", "counts", "total_leaves")

    def __init__(self, keys: tuple[Any, ...], children: tuple[Any, ...], counts: tuple[int, ...]) -> None:
        self.keys = keys
        self.children = children
        self.counts = counts
        self.total_leaves = sum(counts)

    def __repr__(self) -> str:
        return f"DictSchema({self.keys!r}, {self.children!r})"


class _DataclassSchema:
    __slots__ = ("cls", "field_names", "children", "counts", "total_leaves")

    def __init__(
        self,
        cls: type,
        field_names: tuple[str, ...],
        children: tuple[Any, ...],
        counts: tuple[int, ...],
    ) -> None:
        self.cls = cls
        self.field_names = field_names
        self.children = children
        self.counts = counts
        self.total_leaves = sum(counts)

    def __repr__(self) -> str:
        return f"DataclassSchema({self.cls.__name__}, {self.field_names!r})"


@dataclass(frozen=True)
class AttnStateSpec:
    """Normalized view of a layer's attention KV state across HF (`seq_dim=2`) and FLA (`seq_dim=1`)."""

    kind: str  # "hf" | "fla"
    seq_dim: int
    tensors: tuple[Any, ...]
    schema: Any


@dataclass
class BatchedCacheSlice:
    """Zero-copy view referencing row `row_idx` inside a contiguous `[batch_size, ...]` prefilled cache.

    Allows `prefill_batch` (e.g. packed `cu_seqlens` FLA prefill) to hand contiguous batched caches
    directly into `PureRecurrentStaticBackend.splice()` -> `ingest_batched()` for 1 contiguous copy
    per leaf instead of `N` serial 1-row copies, while remaining 100% self-contained if a fallback
    backend materializes a single row via `.slice_row()`.
    """

    cache: Any
    row_idx: int
    batch_size: int
    pad_left: int = 0

    def slice_row(self) -> Any:
        ri = int(self.row_idx)
        return map_cache_tensors(
            self.cache,
            lambda t: t[ri : ri + 1].detach().contiguous(),
            pad_left=self.pad_left,
        )


def _flatten_into(val: Any, prefix: tuple[Any, ...], out: list[tuple[tuple[Any, ...], Any]]) -> Any:
    if val is None:
        return _NONE_SCHEMA
    if _is_tensor(val):
        out.append((prefix, val))
        return _TENSOR_SCHEMA
    if isinstance(val, (tuple, list)):
        children: list[Any] = []
        counts: list[int] = []
        for idx, item in enumerate(val):
            before = len(out)
            child = _flatten_into(item, (*prefix, idx), out)
            children.append(child)
            counts.append(len(out) - before)
        return _SeqSchema(type(val), tuple(children), tuple(counts))
    if isinstance(val, dict):
        keys = tuple(val.keys())
        children = []
        counts = []
        for k in keys:
            before = len(out)
            child = _flatten_into(val[k], (*prefix, k), out)
            children.append(child)
            counts.append(len(out) - before)
        return _DictSchema(keys, tuple(children), tuple(counts))
    if is_dataclass(val) and not isinstance(val, type):
        f_names = tuple(f.name for f in fields(val))
        children = []
        counts = []
        for fname in f_names:
            before = len(out)
            child = _flatten_into(getattr(val, fname), (*prefix, fname), out)
            children.append(child)
            counts.append(len(out) - before)
        return _DataclassSchema(type(val), f_names, tuple(children), tuple(counts))
    return _LiteralSchema(val)


def flatten_state_value(val: Any) -> tuple[list[tuple[tuple[Any, ...], Any]], Any]:
    """Flatten any state container into `([(sub_path, tensor), ...], schema)`.

    Fast-paths single `Tensor` and `None` with zero intermediate allocations. Preserves `tuple`,
    `list`, `dict`, `@dataclass`, scalar metadata, and `None` placeholders cleanly.
    """
    if val is None:
        return [], _NONE_SCHEMA
    if _is_tensor(val):
        return [((), val)], _TENSOR_SCHEMA
    out: list[tuple[tuple[Any, ...], Any]] = []
    schema = _flatten_into(val, (), out)
    return out, schema


def _reconstruct_from_cursor(schema: Any, flat_tensors: Sequence[Any], pos: int) -> tuple[Any, int]:
    if schema is _TENSOR_SCHEMA:
        return flat_tensors[pos], pos + 1
    if schema is _NONE_SCHEMA:
        return None, pos
    if isinstance(schema, _LiteralSchema):
        return schema.value, pos
    if isinstance(schema, _SeqSchema):
        if schema.all_simple:
            items: list[Any] = []
            cur = pos
            for c in schema.children:
                if c is _TENSOR_SCHEMA:
                    items.append(flat_tensors[cur])
                    cur += 1
                elif c is _NONE_SCHEMA:
                    items.append(None)
                else:
                    items.append(c.value)
            if schema.kind is tuple:
                return tuple(items), cur
            if schema.kind is list:
                return items, cur
            return schema.kind(items), cur
        items = []
        cur = pos
        for c in schema.children:
            item, cur = _reconstruct_from_cursor(c, flat_tensors, cur)
            items.append(item)
        if schema.kind is tuple:
            return tuple(items), cur
        if schema.kind is list:
            return items, cur
        return schema.kind(items), cur
    if isinstance(schema, _DictSchema):
        res_d: dict[Any, Any] = {}
        cur = pos
        for k, c in zip(schema.keys, schema.children):
            item, cur = _reconstruct_from_cursor(c, flat_tensors, cur)
            res_d[k] = item
        return res_d, cur
    if isinstance(schema, _DataclassSchema):
        kw: dict[str, Any] = {}
        cur = pos
        for fname, c in zip(schema.field_names, schema.children):
            item, cur = _reconstruct_from_cursor(c, flat_tensors, cur)
            kw[fname] = item
        return schema.cls(**kw), cur
    raise TypeError(f"Unsupported state schema: {type(schema).__name__}")


def _reconstruct_from_mapping(
    schema: Any,
    flat_map: Mapping[tuple[Any, ...], Any],
    prefix: tuple[Any, ...],
) -> Any:
    if schema is _TENSOR_SCHEMA:
        return flat_map[prefix]
    if schema is _NONE_SCHEMA:
        return None
    if isinstance(schema, _LiteralSchema):
        return schema.value
    if isinstance(schema, _SeqSchema):
        items = [
            _reconstruct_from_mapping(c, flat_map, (*prefix, idx))
            for idx, c in enumerate(schema.children)
        ]
        if schema.kind is tuple:
            return tuple(items)
        if schema.kind is list:
            return items
        return schema.kind(items)
    if isinstance(schema, _DictSchema):
        return {
            k: _reconstruct_from_mapping(c, flat_map, (*prefix, k))
            for k, c in zip(schema.keys, schema.children)
        }
    if isinstance(schema, _DataclassSchema):
        kw = {
            fname: _reconstruct_from_mapping(c, flat_map, (*prefix, fname))
            for fname, c in zip(schema.field_names, schema.children)
        }
        return schema.cls(**kw)
    raise TypeError(f"Unsupported state schema: {type(schema).__name__}")


def reconstruct_state_value(schema: Any, flat_tensors: Sequence[Any] | Mapping[tuple[Any, ...], Any]) -> Any:
    """Reconstruct exact `Tensor | tuple | list | dict | @dataclass | None` from `(schema, flat_tensors)`."""
    if schema is _NONE_SCHEMA or schema is None:
        return None
    if isinstance(flat_tensors, Mapping):
        if schema is _TENSOR_SCHEMA:
            return flat_tensors[()]
        return _reconstruct_from_mapping(schema, flat_tensors, ())
    if schema is _TENSOR_SCHEMA:
        return flat_tensors[0]
    val, _ = _reconstruct_from_cursor(schema, flat_tensors, 0)
    return val


def map_state_value(val: Any, fn: Callable[[Any], Any]) -> Any:
    """Apply `fn(tensor)` to every `torch.Tensor` leaf inside `val`, preserving exact structure."""
    if val is None:
        return None
    if _is_tensor(val):
        return fn(val)
    if isinstance(val, tuple):
        return tuple(map_state_value(item, fn) for item in val)
    if isinstance(val, list):
        return [map_state_value(item, fn) for item in val]
    if isinstance(val, dict):
        return {k: map_state_value(v, fn) for k, v in val.items()}
    if is_dataclass(val) and not isinstance(val, type):
        return type(val)(**{f.name: map_state_value(getattr(val, f.name), fn) for f in fields(val)})
    return val


# ---------------------------------------------------------------------------
# Cache container detection & factory helpers
# ---------------------------------------------------------------------------


def is_fla_cache_obj(cache: Any) -> bool:
    """Return True if `cache` is an FLA `FLACache` / `Cache` / `LegacyFLACache` instance."""
    if cache is None:
        return False
    if isinstance(cache, BatchedCacheSlice):
        return is_fla_cache_obj(cache.cache)
    if bool(getattr(cache, "_is_static_graph_cache", False)):
        return False
    cls_mod = str(type(cache).__module__ or "")
    if cls_mod.startswith("fla."):
        return True
    layers = getattr(cache, "layers", None)
    if isinstance(layers, (list, tuple)) and layers:
        l0 = layers[0]
        if isinstance(getattr(l0, "state", None), dict) or type(l0).__name__ == "FLALayer":
            return True
    states = getattr(cache, "states", None)
    if isinstance(states, (list, tuple)) and (
        type(cache).__name__ == "LegacyFLACache"
        or (len(states) > 0 and isinstance(states[0], dict))
    ):
        return True
    return False


def make_empty_like_cache(cache: Any) -> Any:
    """Create a fresh empty cache container matching `cache`'s class (`FLACache`, `LegacyFLACache`, `DynamicCache`)."""
    if isinstance(cache, BatchedCacheSlice):
        return make_empty_like_cache(cache.cache)
    if is_fla_cache_obj(cache):
        try:
            return type(cache)()
        except Exception:
            try:
                from fla.models.cache_utils import FLACache  # type: ignore[import-not-found]

                return FLACache()
            except Exception:
                pass
    if bool(getattr(cache, "_is_static_graph_cache", False)) and bool(getattr(cache, "_fla_compat", False)):
        try:
            from fla.models.cache_utils import FLACache  # type: ignore[import-not-found]

            return FLACache()
        except Exception:
            pass
    from transformers.cache_utils import DynamicCache  # type: ignore[import-not-found]

    return DynamicCache()


def cache_num_layers(cache: Any) -> int:
    """Return layer count across HF `DynamicCache`, FLA `FLACache`/`LegacyFLACache`, v4 `MambaCache`, and Celeris caches."""
    if cache is None:
        return 0
    if isinstance(cache, BatchedCacheSlice):
        return cache_num_layers(cache.cache)
    layers = getattr(cache, "layers", None)
    if isinstance(layers, (list, tuple)) and len(layers) > 0:
        return len(layers)
    states = getattr(cache, "states", None)
    if isinstance(states, (list, tuple)) and len(states) > 0:
        return len(states)
    cs = getattr(cache, "conv_states", None)
    ss = getattr(cache, "ssm_states", None)
    if (isinstance(cs, (list, tuple)) and len(cs) > 0) or (isinstance(ss, (list, tuple)) and len(ss) > 0):
        return max(len(cs or ()), len(ss or ()))
    key_cache = getattr(cache, "key_cache", None)
    if isinstance(key_cache, (list, tuple)) and len(key_cache) > 0:
        return len(key_cache)
    if isinstance(cache, (list, tuple)):
        return len(cache)
    return 0


# ---------------------------------------------------------------------------
# Layer leaf extraction (HF + FLA + LegacyFLA + MambaCache + Celeris Static)
# ---------------------------------------------------------------------------


def _ingest_field_leaves(
    val: Any,
    *,
    kind_prefix: str,
    single_key: Any,
    dst_leaves: dict[Any, Any],
    schemas: dict[str, Any],
    schema_key: str,
    keys_key: str,
) -> None:
    if val is None:
        return
    flat, schema = flatten_state_value(val)
    schemas[schema_key] = schema
    if schema is _TENSOR_SCHEMA:
        dst_leaves[single_key] = flat[0][1]
        schemas[keys_key] = (single_key,)
        return
    leaf_keys: list[Any] = []
    for sub_path, t in flat:
        k: Any = (kind_prefix, *sub_path)
        dst_leaves[k] = t
        leaf_keys.append(k)
    schemas[keys_key] = tuple(leaf_keys)


def _extract_from_fla_dict(
    st: Mapping[str, Any],
) -> tuple[dict[Any, Any], dict[Any, Any], AttnStateSpec | None, dict[str, Any]]:
    conv_leaves: dict[Any, Any] = {}
    rec_leaves: dict[Any, Any] = {}
    schemas: dict[str, Any] = {}

    _ingest_field_leaves(
        st.get("conv_state"),
        kind_prefix="conv",
        single_key=0,
        dst_leaves=conv_leaves,
        schemas=schemas,
        schema_key="conv",
        keys_key="conv_keys",
    )
    _ingest_field_leaves(
        st.get("ffn_state"),
        kind_prefix="ffn",
        single_key=1,
        dst_leaves=conv_leaves,
        schemas=schemas,
        schema_key="ffn",
        keys_key="ffn_keys",
    )
    _ingest_field_leaves(
        st.get("recurrent_state"),
        kind_prefix="rec",
        single_key=0,
        dst_leaves=rec_leaves,
        schemas=schemas,
        schema_key="rec",
        keys_key="rec_keys",
    )

    attn_spec: AttnStateSpec | None = None
    attn_val = st.get("attn_state")
    if attn_val is not None:
        flat_a, schema_a = flatten_state_value(attn_val)
        if flat_a:
            attn_spec = AttnStateSpec(
                kind="fla",
                seq_dim=1,
                tensors=tuple(t for _, t in flat_a),
                schema=schema_a,
            )
    return conv_leaves, rec_leaves, attn_spec, schemas


def extract_layer_leaves_from_layer(
    layer_obj: Any,
) -> tuple[dict[Any, Any], dict[Any, Any], AttnStateSpec | None, dict[str, Any]]:
    """Extract `(conv_leaves, rec_leaves, attn_spec_or_none, schemas)` from a single layer object or state dict."""
    if layer_obj is None:
        return {}, {}, None, {}

    # Direct FLA state dict (e.g. `LegacyFLACache.states[i]` or `FLALayer.state`)
    if isinstance(layer_obj, Mapping):
        if any(k in layer_obj for k in ("recurrent_state", "conv_state", "ffn_state", "attn_state")):
            return _extract_from_fla_dict(layer_obj)
        return {}, {}, None, {}

    # FLA `FLALayer` (`layer.state` dict)
    st = getattr(layer_obj, "state", None)
    if isinstance(st, dict) and not (hasattr(layer_obj, "conv_states") or hasattr(layer_obj, "recurrent_states")):
        return _extract_from_fla_dict(st)

    conv_leaves: dict[Any, Any] = {}
    rec_leaves: dict[Any, Any] = {}
    schemas: dict[str, Any] = {}

    # Preserve existing schemas from Celeris `_HybridStaticRecurrentLayer` when present
    if getattr(layer_obj, "_conv_schema", None) is not None:
        schemas["conv"] = layer_obj._conv_schema
        schemas["conv_keys"] = tuple(getattr(layer_obj, "_conv_keys", ()))
    if getattr(layer_obj, "_ffn_schema", None) is not None:
        schemas["ffn"] = layer_obj._ffn_schema
        schemas["ffn_keys"] = tuple(getattr(layer_obj, "_ffn_keys", ()))
    if getattr(layer_obj, "_rec_schema", None) is not None:
        schemas["rec"] = layer_obj._rec_schema
        schemas["rec_keys"] = tuple(getattr(layer_obj, "_rec_keys", ()))

    cs = getattr(layer_obj, "conv_states", None)
    if isinstance(cs, dict):
        has_conv_flags = getattr(layer_obj, "_has_conv_state", None)
        for k, v in cs.items():
            if v is None:
                continue
            if isinstance(has_conv_flags, dict) and k in has_conv_flags and not has_conv_flags[k]:
                continue
            if _is_tensor(v):
                conv_leaves[k] = v
            else:
                flat, sc = flatten_state_value(v)
                for sub_path, t in flat:
                    conv_leaves[(k, *sub_path)] = t
                if k == 0 and "conv" not in schemas:
                    schemas["conv"] = sc
                    schemas["conv_keys"] = tuple((k, *p) for p, _ in flat)
                elif k == 1 and "ffn" not in schemas:
                    schemas["ffn"] = sc
                    schemas["ffn_keys"] = tuple((k, *p) for p, _ in flat)

    rs = getattr(layer_obj, "recurrent_states", None)
    if isinstance(rs, dict):
        has_rec_flags = getattr(layer_obj, "_has_rec_state", None)
        for k, v in rs.items():
            if v is None:
                continue
            if isinstance(has_rec_flags, dict) and k in has_rec_flags and not has_rec_flags[k]:
                continue
            if _is_tensor(v):
                rec_leaves[k] = v
            else:
                flat, sc = flatten_state_value(v)
                for sub_path, t in flat:
                    rec_leaves[(k, *sub_path)] = t
                if k == 0 and "rec" not in schemas:
                    schemas["rec"] = sc
                    schemas["rec_keys"] = tuple((k, *p) for p, _ in flat)

    # Ensure single-tensor default schemas are recorded when keys 0 / 1 are present without custom schema
    if "conv" not in schemas and 0 in conv_leaves:
        schemas["conv"] = _TENSOR_SCHEMA
        schemas["conv_keys"] = (0,)
    if "ffn" not in schemas and 1 in conv_leaves:
        schemas["ffn"] = _TENSOR_SCHEMA
        schemas["ffn_keys"] = (1,)
    if "rec" not in schemas and 0 in rec_leaves:
        schemas["rec"] = _TENSOR_SCHEMA
        schemas["rec_keys"] = (0,)

    # HF FullAttn / SWA KV layer (`keys`, `values` shaped `[B, H_kv, T, D]`, `seq_dim=2`)
    attn_spec: AttnStateSpec | None = None
    k_t = getattr(layer_obj, "keys", None)
    v_t = getattr(layer_obj, "values", None)
    if _is_tensor(k_t) and _is_tensor(v_t) and k_t.numel() > 0:
        attn_spec = AttnStateSpec(
            kind="hf",
            seq_dim=2,
            tensors=(k_t, v_t),
            schema=_SeqSchema(tuple, (_TENSOR_SCHEMA, _TENSOR_SCHEMA), (1, 1)),
        )

    return conv_leaves, rec_leaves, attn_spec, schemas


def extract_layer_leaves(
    cache: Any,
    layer_idx: int,
) -> tuple[dict[Any, Any], dict[Any, Any], AttnStateSpec | None, dict[str, Any]]:
    """Extract `(conv_leaves, rec_leaves, attn_spec_or_none, schemas)` from `cache` at `layer_idx`.

    Leaf keys keep integer keys `0`, `1` for single-tensor conv/ffn/rec states (100% compatible
    with HF dict caches and RWKV-7 hooks) and deterministic tuple keys `("conv", i)`, `("ffn", i)`,
    `("rec", i)` / `("rec", field_name)` for multi-tensor tuple/list/dataclass states.
    """
    if cache is None:
        return {}, {}, None, {}
    li = int(layer_idx)
    if li < 0:
        return {}, {}, None, {}

    if isinstance(cache, BatchedCacheSlice):
        conv_l, rec_l, attn_s, schemas = extract_layer_leaves(cache.cache, li)
        ri = int(cache.row_idx)
        pl = max(0, int(cache.pad_left))
        conv_sliced = {k: (v[ri : ri + 1] if _is_tensor(v) else v) for k, v in conv_l.items()}
        rec_sliced = {k: (v[ri : ri + 1] if _is_tensor(v) else v) for k, v in rec_l.items()}
        if attn_s is not None:
            sd = attn_s.seq_dim
            sliced_ts = []
            for t in attn_s.tensors:
                if _is_tensor(t):
                    ts = t[ri : ri + 1]
                    if pl > 0 and ts.ndim > sd and int(ts.shape[sd]) > pl:
                        ts = ts.narrow(sd, pl, int(ts.shape[sd]) - pl)
                    sliced_ts.append(ts)
                else:
                    sliced_ts.append(t)
            attn_s = AttnStateSpec(kind=attn_s.kind, seq_dim=sd, tensors=tuple(sliced_ts), schema=attn_s.schema)
        return conv_sliced, rec_sliced, attn_s, schemas

    layers = getattr(cache, "layers", None)
    if isinstance(layers, (list, tuple)) and len(layers) > 0:
        if li >= len(layers):
            return {}, {}, None, {}
        return extract_layer_leaves_from_layer(layers[li])

    # LegacyFLACache (`cache.states[li]`; note `LegacyFLACache.layers` is an empty `[]` from `HFCacheBase`)
    states = getattr(cache, "states", None)
    if isinstance(states, (list, tuple)) and len(states) > 0:
        if li >= len(states):
            return {}, {}, None, {}
        return extract_layer_leaves_from_layer(states[li])

    # Legacy v4 `MambaCache` / `Mamba2Cache` (`cache.conv_states[li]`, `cache.ssm_states[li]`)
    cs_list = getattr(cache, "conv_states", None)
    ss_list = getattr(cache, "ssm_states", None)
    if cs_list is not None or ss_list is not None:
        conv_leaves: dict[Any, Any] = {}
        rec_leaves: dict[Any, Any] = {}
        schemas: dict[str, Any] = {}
        if cs_list is not None and li < len(cs_list):
            _ingest_field_leaves(
                cs_list[li],
                kind_prefix="conv",
                single_key=0,
                dst_leaves=conv_leaves,
                schemas=schemas,
                schema_key="conv",
                keys_key="conv_keys",
            )
        if ss_list is not None and li < len(ss_list):
            _ingest_field_leaves(
                ss_list[li],
                kind_prefix="rec",
                single_key=0,
                dst_leaves=rec_leaves,
                schemas=schemas,
                schema_key="rec",
                keys_key="rec_keys",
            )
        return conv_leaves, rec_leaves, None, schemas

    # Legacy v4 HF DynamicCache (`key_cache`, `value_cache`)
    key_cache = getattr(cache, "key_cache", None)
    value_cache = getattr(cache, "value_cache", None)
    if isinstance(key_cache, (list, tuple)) and isinstance(value_cache, (list, tuple)):
        if li < len(key_cache) and li < len(value_cache):
            kt, vt = key_cache[li], value_cache[li]
            if _is_tensor(kt) and _is_tensor(vt) and kt.numel() > 0:
                return (
                    {},
                    {},
                    AttnStateSpec(
                        kind="hf",
                        seq_dim=2,
                        tensors=(kt, vt),
                        schema=_SeqSchema(tuple, (_TENSOR_SCHEMA, _TENSOR_SCHEMA), (1, 1)),
                    ),
                    {},
                )
        return {}, {}, None, {}

    # Tuple/list of `(K, V)` pairs
    if isinstance(cache, (list, tuple)) and li < len(cache):
        pair = cache[li]
        if isinstance(pair, (list, tuple)) and len(pair) >= 2 and _is_tensor(pair[0]) and _is_tensor(pair[1]):
            return (
                {},
                {},
                AttnStateSpec(
                    kind="hf",
                    seq_dim=2,
                    tensors=(pair[0], pair[1]),
                    schema=_SeqSchema(tuple, (_TENSOR_SCHEMA, _TENSOR_SCHEMA), (1, 1)),
                ),
                {},
            )

    return {}, {}, None, {}


# ---------------------------------------------------------------------------
# Byte accounting & universal cache transformation
# ---------------------------------------------------------------------------


def cache_nbytes(cache: Any) -> int:
    """Compute total tensor bytes stored across ALL layers and nested pytree leaves in `cache`."""
    if cache is None:
        return 0
    n_layers = cache_num_layers(cache)
    total = 0
    for li in range(n_layers):
        conv_l, rec_l, attn_s, _ = extract_layer_leaves(cache, li)
        for t in conv_l.values():
            if _is_tensor(t):
                total += int(t.numel()) * int(t.element_size())
        for t in rec_l.values():
            if _is_tensor(t):
                total += int(t.numel()) * int(t.element_size())
        if attn_s is not None:
            for t in attn_s.tensors:
                if _is_tensor(t):
                    total += int(t.numel()) * int(t.element_size())
    return total


def _apply_dev(t: Any, target_dev: Any | None) -> Any:
    if target_dev is None or not _is_tensor(t):
        return t
    if t.device == target_dev:
        return t
    return t.to(device=target_dev, non_blocking=(bool(t.is_pinned()) and target_dev.type == "cuda"))


def _wrap_attn_fn(
    fn: Callable[[Any], Any],
    *,
    seq_dim: int,
    pad_left: int,
    target_dev: Any | None,
) -> Callable[[Any], Any]:
    pl = max(0, int(pad_left))

    def _call(t: Any) -> Any:
        if not _is_tensor(t):
            return t
        if t.numel() == 0:
            return _apply_dev(fn(t), target_dev)
        src = t
        if pl > 0 and src.ndim > seq_dim and int(src.shape[seq_dim]) > pl:
            src = src.narrow(seq_dim, pl, int(src.shape[seq_dim]) - pl)
        return _apply_dev(fn(src), target_dev)

    return _call


def _wrap_rec_fn(fn: Callable[[Any], Any], *, target_dev: Any | None) -> Callable[[Any], Any]:
    def _call(t: Any) -> Any:
        if not _is_tensor(t):
            return t
        return _apply_dev(fn(t), target_dev)

    return _call


def map_cache_tensors(
    cache: Any,
    fn_rec: Callable[[Any], Any],
    *,
    fn_attn: Callable[[Any], Any] | None = None,
    pad_left: int = 0,
    target_device: Any | None = None,
) -> Any:
    """Transform every tensor in `cache` (clone / expand / compact / slice-row), preserving exact container types.

    Automatically handles:
      - HF `DynamicCache` / `HybridCache` / `Qwen3_5DynamicCache` / `PreallocatedDynamicLayer` (`seq_dim = 2`)
      - FLA `FLACache` / `Cache` (`layers[i].state`, `attn_state` has `seq_dim = 1`)
      - FLA `LegacyFLACache` (`states[i]`, `attn_state` has `seq_dim = 1`)
      - Legacy v4 `MambaCache` / `Mamba2Cache` (`conv_states[i]`, `ssm_states[i]`)
      - Arbitrary nested `tuple` / `list` / `dict` / `@dataclass` / `None` leaves
    """
    if cache is None:
        return None
    if isinstance(cache, BatchedCacheSlice):
        cache = cache.slice_row()

    torch = _get_torch()
    target_dev = torch.device(target_device) if target_device is not None else None
    eff_fn_attn = fn_attn if fn_attn is not None else fn_rec
    pl = max(0, int(pad_left))

    rec_tx = _wrap_rec_fn(fn_rec, target_dev=target_dev)
    attn_hf_tx = _wrap_attn_fn(eff_fn_attn, seq_dim=2, pad_left=pl, target_dev=target_dev)
    attn_fla_tx = _wrap_attn_fn(eff_fn_attn, seq_dim=1, pad_left=pl, target_dev=target_dev)

    # 1. LegacyFLACache (`cache.states` list of dicts)
    if isinstance(getattr(cache, "states", None), list) and not getattr(cache, "layers", None):
        out = make_empty_like_cache(cache)
        new_states: list[Any] = []
        for st in cache.states:
            if not isinstance(st, dict):
                new_states.append(st)
                continue
            nst: dict[Any, Any] = {}
            for k, v in st.items():
                if k == "attn_state":
                    nst[k] = map_state_value(v, attn_fla_tx)
                else:
                    nst[k] = map_state_value(v, rec_tx)
            new_states.append(nst)
        out.states = new_states
        if hasattr(cache, "_seen_tokens"):
            out._seen_tokens = max(0, int(getattr(cache, "_seen_tokens", 0)) - pl)
        return out

    # 2. Legacy v4 MambaCache / Mamba2Cache (`conv_states` / `ssm_states`, no `layers`)
    if getattr(cache, "layers", None) is None and (
        getattr(cache, "conv_states", None) is not None or getattr(cache, "ssm_states", None) is not None
    ):
        out = copy.copy(cache)
        cs_list = getattr(cache, "conv_states", None)
        if isinstance(cs_list, (list, tuple)):
            out.conv_states = [map_state_value(x, rec_tx) for x in cs_list]
        ss_list = getattr(cache, "ssm_states", None)
        if isinstance(ss_list, (list, tuple)):
            out.ssm_states = [map_state_value(x, rec_tx) for x in ss_list]
        return out

    # 3. Layer-based caches (`FLACache`, HF `DynamicCache` / `HybridCache` / `Qwen3_5DynamicCache`)
    layers = getattr(cache, "layers", None)
    if isinstance(layers, (list, tuple)):
        out = make_empty_like_cache(cache)
        new_layers: list[Any] = []
        is_fla = is_fla_cache_obj(cache)
        for lyr in layers:
            # Handle Celeris `PreallocatedDynamicLayer` whose `keys`/`values` are read-only properties
            if hasattr(lyr, "_k_buf") and hasattr(lyr, "_v_buf") and hasattr(lyr, "_cur"):
                k_new = attn_hf_tx(lyr.keys)
                v_new = attn_hf_tx(lyr.values)
                from celeris.kv_utils import PreallocatedDynamicLayer

                new_layers.append(PreallocatedDynamicLayer(k_new, v_new, int(k_new.shape[2])))
                continue

            cl = copy.copy(lyr)
            if target_dev is not None and getattr(cl, "device", None) is not None:
                cl.device = target_dev

            # HF FullAttn / SWA KV tensors (`seq_dim = 2`)
            for attr in ("keys", "values"):
                t = getattr(lyr, attr, None)
                if _is_tensor(t):
                    setattr(cl, attr, attn_hf_tx(t))

            # HF Linear/SSM dict states
            for d_attr in ("conv_states", "recurrent_states"):
                st_d = getattr(lyr, d_attr, None)
                if isinstance(st_d, dict):
                    setattr(cl, d_attr, {k: map_state_value(v, rec_tx) for k, v in st_d.items()})

            # FLA `FLALayer.state` dict (`attn_state` has `seq_dim = 1`, others use `rec_tx`)
            st = getattr(lyr, "state", None)
            if isinstance(st, dict):
                cl.state = {
                    k: (map_state_value(v, attn_fla_tx) if k == "attn_state" else map_state_value(v, rec_tx))
                    for k, v in st.items()
                }
                if pl > 0 and hasattr(lyr, "_seen_tokens"):
                    cl._seen_tokens = max(0, int(getattr(lyr, "_seen_tokens", 0)) - pl)

            for b_attr in (
                "is_conv_states_initialized",
                "is_recurrent_states_initialized",
                "has_previous_state",
                "conv_kernel_size",
                "_has_conv_state",
                "_has_rec_state",
            ):
                v = getattr(lyr, b_attr, None)
                if isinstance(v, dict):
                    setattr(cl, b_attr, dict(v))

            cl_lin = getattr(lyr, "cumulative_length_linear", None)
            if _is_tensor(cl_lin):
                cl_copy = cl_lin.detach().clone()
                if pl > 0:
                    cl_copy = (cl_copy - pl).clamp_min(0)
                cl.cumulative_length_linear = _apply_dev(cl_copy, target_dev)

            new_layers.append(cl)

        out.layers = new_layers
        if hasattr(out, "_seen_tokens") and hasattr(cache, "_seen_tokens"):
            out._seen_tokens = max(0, int(getattr(cache, "_seen_tokens", 0)) - pl)
        if hasattr(out, "layer_class_to_replicate") and not is_fla:
            out.layer_class_to_replicate = None
        return out

    # 4. Legacy HF v4 `key_cache` / `value_cache`
    kc = getattr(cache, "key_cache", None)
    vc = getattr(cache, "value_cache", None)
    if isinstance(kc, list) and isinstance(vc, list):
        out = make_empty_like_cache(cache)
        out.key_cache = [attn_hf_tx(k) for k in kc]
        out.value_cache = [attn_hf_tx(v) for v in vc]
        return out

    return cache


# ---------------------------------------------------------------------------
# Public canonical anti-agent-bug accessors
# ---------------------------------------------------------------------------


def get_recurrent_state(cache: Any, layer_idx: int, *, state_idx: int = 0) -> Any:
    """Return the recurrent/SSM state at `layer_idx` across HF, FLA, Mamba, and Celeris caches (or `None`)."""
    if cache is None:
        return None
    if isinstance(cache, BatchedCacheSlice):
        val = get_recurrent_state(cache.cache, layer_idx, state_idx=state_idx)
        if val is None:
            return None
        ri = int(cache.row_idx)
        return map_state_value(val, lambda t: t[ri : ri + 1])

    li = int(layer_idx)
    if li < 0:
        return None

    # Celeris static caches (`PureRecurrentStaticCache`, `HybridPagedRecurrentCache`) & layer-based caches
    layers = getattr(cache, "layers", None)
    if isinstance(layers, (list, tuple)) and len(layers) > 0:
        if li >= len(layers):
            return None
        lyr = layers[li]
        get_sv = getattr(lyr, "get_state_value", None)
        if callable(get_sv):
            if state_idx == 0:
                return get_sv("rec")
            has_r = getattr(lyr, "_has_rec_state", None)
            if isinstance(has_r, dict) and not has_r.get(state_idx, False):
                return None
            return getattr(lyr, "recurrent_states", {}).get(state_idx)
        # FLA FLALayer
        st = getattr(lyr, "state", None)
        if isinstance(st, dict) and not hasattr(lyr, "recurrent_states"):
            return st.get("recurrent_state")
        # HF DynamicCache / HybridCache linear layer
        rs = getattr(lyr, "recurrent_states", None)
        if isinstance(rs, dict):
            hp = getattr(lyr, "has_previous_state", None)
            if isinstance(hp, dict) and state_idx in hp and not hp[state_idx]:
                return None
            return rs.get(state_idx)
        return None

    # LegacyFLACache (`cache.states[li]`)
    states = getattr(cache, "states", None)
    if isinstance(states, (list, tuple)) and len(states) > 0:
        if li >= len(states) or not isinstance(states[li], dict):
            return None
        return states[li].get("recurrent_state")

    # Legacy v4 MambaCache / Mamba2Cache (`cache.ssm_states[li]`)
    ss_list = getattr(cache, "ssm_states", None)
    if ss_list is not None:
        try:
            return ss_list[li] if li < len(ss_list) else None
        except Exception:
            return None

    # Generic dict-indexable cache fallback
    try:
        item = cache[li]
        if isinstance(item, Mapping):
            return item.get("recurrent_state")
    except Exception:
        pass
    return None


def get_conv_state(cache: Any, layer_idx: int, *, state_idx: int = 0) -> Any:
    """Return the conv1d/token-shift state at `layer_idx` across HF, FLA, Mamba, and Celeris caches (or `None`)."""
    if cache is None:
        return None
    if isinstance(cache, BatchedCacheSlice):
        val = get_conv_state(cache.cache, layer_idx, state_idx=state_idx)
        if val is None:
            return None
        ri = int(cache.row_idx)
        return map_state_value(val, lambda t: t[ri : ri + 1])

    li = int(layer_idx)
    if li < 0:
        return None

    layers = getattr(cache, "layers", None)
    if isinstance(layers, (list, tuple)) and len(layers) > 0:
        if li >= len(layers):
            return None
        lyr = layers[li]
        get_sv = getattr(lyr, "get_state_value", None)
        if callable(get_sv):
            if state_idx == 0:
                return get_sv("conv")
            if state_idx == 1 and getattr(lyr, "_ffn_schema", None) is not None:
                return get_sv("ffn")
            has_c = getattr(lyr, "_has_conv_state", None)
            if isinstance(has_c, dict) and not has_c.get(state_idx, False):
                return None
            return getattr(lyr, "conv_states", {}).get(state_idx)
        st = getattr(lyr, "state", None)
        if isinstance(st, dict) and not hasattr(lyr, "conv_states"):
            return st.get("conv_state")
        cs = getattr(lyr, "conv_states", None)
        if isinstance(cs, dict):
            hp = getattr(lyr, "has_previous_state", None)
            if isinstance(hp, dict) and state_idx in hp and not hp[state_idx]:
                return None
            return cs.get(state_idx)
        return None

    states = getattr(cache, "states", None)
    if isinstance(states, (list, tuple)) and len(states) > 0:
        if li >= len(states) or not isinstance(states[li], dict):
            return None
        return states[li].get("conv_state")

    cs_list = getattr(cache, "conv_states", None)
    if cs_list is not None:
        try:
            return cs_list[li] if li < len(cs_list) else None
        except Exception:
            return None

    try:
        item = cache[li]
        if isinstance(item, Mapping):
            return item.get("conv_state")
    except Exception:
        pass
    return None


def get_ffn_state(cache: Any, layer_idx: int) -> Any:
    """Return the auxiliary `ffn_state` (e.g. RWKV-7 FFN token shift) at `layer_idx`, or `None`."""
    if cache is None:
        return None
    if isinstance(cache, BatchedCacheSlice):
        val = get_ffn_state(cache.cache, layer_idx)
        if val is None:
            return None
        ri = int(cache.row_idx)
        return map_state_value(val, lambda t: t[ri : ri + 1])

    li = int(layer_idx)
    if li < 0:
        return None

    layers = getattr(cache, "layers", None)
    if isinstance(layers, (list, tuple)) and len(layers) > 0:
        if li >= len(layers):
            return None
        lyr = layers[li]
        get_sv = getattr(lyr, "get_state_value", None)
        if callable(get_sv):
            return get_sv("ffn")
        st = getattr(lyr, "state", None)
        if isinstance(st, dict):
            return st.get("ffn_state")
        return None

    states = getattr(cache, "states", None)
    if isinstance(states, (list, tuple)) and len(states) > 0:
        if li >= len(states) or not isinstance(states[li], dict):
            return None
        return states[li].get("ffn_state")

    return None


def set_recurrent_state(cache: Any, layer_idx: int, value: Any, *, state_idx: int = 0) -> Any:
    """Write the recurrent/SSM state at `layer_idx` uniformly across HF, FLA, Mamba, and Celeris caches."""
    if cache is None:
        return None
    if isinstance(cache, BatchedCacheSlice):
        raise TypeError("Cannot mutate a read-only BatchedCacheSlice; materialize via `.slice_row()` first.")

    li = int(layer_idx)
    if li < 0:
        raise IndexError(f"layer_idx={li} must be >= 0")

    layers = getattr(cache, "layers", None)
    if isinstance(layers, (list, tuple)) and len(layers) > 0:
        if li >= len(layers):
            raise IndexError(f"layer_idx={li} out of range for cache with {len(layers)} layers")
        lyr = layers[li]
        # Celeris static pool layer (`_HybridStaticRecurrentLayer` / `_HybridParallelLayer`)
        upd_sv = getattr(lyr, "update_state_value", None)
        if callable(upd_sv) and state_idx == 0:
            return upd_sv("rec", value)
        upd_rec = getattr(lyr, "update_recurrent_state", None)
        if callable(upd_rec) and getattr(lyr, "_rec_pools", None) is not None:
            return upd_rec(value, state_idx=state_idx)
        # FLA `FLALayer` (`layer.state` dict)
        st = getattr(lyr, "state", None)
        if isinstance(st, dict) and not hasattr(lyr, "recurrent_states"):
            st["recurrent_state"] = value
            return value
        # HF `DynamicCache` / `HybridCache` linear layer
        rs = getattr(lyr, "recurrent_states", None)
        if isinstance(rs, dict):
            rs[state_idx] = value
            for attr in ("is_recurrent_states_initialized", "has_previous_state"):
                d = getattr(lyr, attr, None)
                if isinstance(d, dict):
                    d[state_idx] = value is not None
            return value
        raise TypeError(f"Layer {li} ({type(lyr).__name__}) does not store a recurrent state")

    # LegacyFLACache (`cache.states[li]`)
    states = getattr(cache, "states", None)
    if isinstance(states, (list, tuple)) and len(states) > 0:
        if li >= len(states) or not isinstance(states[li], dict):
            raise IndexError(f"layer_idx={li} out of range for LegacyFLACache")
        states[li]["recurrent_state"] = value
        return value

    # Legacy v4 MambaCache / Mamba2Cache (`cache.ssm_states[li]`)
    ss_list = getattr(cache, "ssm_states", None)
    if ss_list is not None:
        ss_list[li] = value
        return value

    raise TypeError(f"Unsupported cache type for set_recurrent_state: {type(cache).__name__}")


def set_conv_state(cache: Any, layer_idx: int, value: Any, *, state_idx: int = 0) -> Any:
    """Write the conv1d/token-shift state at `layer_idx` uniformly across HF, FLA, Mamba, and Celeris caches."""
    if cache is None:
        return None
    if isinstance(cache, BatchedCacheSlice):
        raise TypeError("Cannot mutate a read-only BatchedCacheSlice; materialize via `.slice_row()` first.")

    li = int(layer_idx)
    if li < 0:
        raise IndexError(f"layer_idx={li} must be >= 0")

    layers = getattr(cache, "layers", None)
    if isinstance(layers, (list, tuple)) and len(layers) > 0:
        if li >= len(layers):
            raise IndexError(f"layer_idx={li} out of range for cache with {len(layers)} layers")
        lyr = layers[li]
        upd_sv = getattr(lyr, "update_state_value", None)
        if callable(upd_sv):
            if state_idx == 0:
                return upd_sv("conv", value)
            if state_idx == 1 and getattr(lyr, "_ffn_schema", None) is not None:
                return upd_sv("ffn", value)
        upd_dc = getattr(lyr, "update_direct_conv_state", None)
        if callable(upd_dc) and getattr(lyr, "_conv_pools", None) is not None:
            return upd_dc(value, state_idx=state_idx)
        st = getattr(lyr, "state", None)
        if isinstance(st, dict) and not hasattr(lyr, "conv_states"):
            st["conv_state"] = value
            return value
        cs = getattr(lyr, "conv_states", None)
        if isinstance(cs, dict):
            cs[state_idx] = value
            for attr in ("is_conv_states_initialized", "has_previous_state"):
                d = getattr(lyr, attr, None)
                if isinstance(d, dict):
                    d[state_idx] = value is not None
            return value
        raise TypeError(f"Layer {li} ({type(lyr).__name__}) does not store a conv state")

    states = getattr(cache, "states", None)
    if isinstance(states, (list, tuple)) and len(states) > 0:
        if li >= len(states) or not isinstance(states[li], dict):
            raise IndexError(f"layer_idx={li} out of range for LegacyFLACache")
        states[li]["conv_state"] = value
        return value

    cs_list = getattr(cache, "conv_states", None)
    if cs_list is not None:
        cs_list[li] = value
        return value

    raise TypeError(f"Unsupported cache type for set_conv_state: {type(cache).__name__}")


def set_ffn_state(cache: Any, layer_idx: int, value: Any) -> Any:
    """Write the auxiliary `ffn_state` (e.g. RWKV-7 FFN token shift) at `layer_idx`."""
    if cache is None:
        return None
    if isinstance(cache, BatchedCacheSlice):
        raise TypeError("Cannot mutate a read-only BatchedCacheSlice; materialize via `.slice_row()` first.")

    li = int(layer_idx)
    if li < 0:
        raise IndexError(f"layer_idx={li} must be >= 0")

    layers = getattr(cache, "layers", None)
    if isinstance(layers, (list, tuple)) and len(layers) > 0:
        if li >= len(layers):
            raise IndexError(f"layer_idx={li} out of range for cache with {len(layers)} layers")
        lyr = layers[li]
        upd_sv = getattr(lyr, "update_state_value", None)
        if callable(upd_sv):
            return upd_sv("ffn", value)
        st = getattr(lyr, "state", None)
        if isinstance(st, dict):
            st["ffn_state"] = value
            return value
        raise TypeError(f"Layer {li} ({type(lyr).__name__}) does not store an ffn_state")

    states = getattr(cache, "states", None)
    if isinstance(states, (list, tuple)) and len(states) > 0:
        if li >= len(states) or not isinstance(states[li], dict):
            raise IndexError(f"layer_idx={li} out of range for LegacyFLACache")
        states[li]["ffn_state"] = value
        return value

    raise TypeError(f"Unsupported cache type for set_ffn_state: {type(cache).__name__}")


def _value_has_any_tensor(val: Any) -> bool:
    if val is None:
        return False
    if _is_tensor(val):
        return True
    flat, _ = flatten_state_value(val)
    return bool(flat)


def has_any_recurrent_state(cache: Any) -> bool:
    """Return True if `cache` carries any recurrent/conv/ffn/SSM layer or state across ALL cache formats."""
    if cache is None:
        return False
    if isinstance(cache, BatchedCacheSlice):
        return has_any_recurrent_state(cache.cache)
    if bool(getattr(cache, "_is_static_graph_cache", False)) and bool(getattr(cache, "recurrent_layer_indices", ())):
        return True
    if bool(getattr(cache, "recurrent_layer_indices", ())) and hasattr(cache, "pool"):
        return True

    layers = getattr(cache, "layers", None)
    if isinstance(layers, (list, tuple)) and layers:
        for lyr in layers:
            if hasattr(lyr, "conv_states") or hasattr(lyr, "recurrent_states"):
                return True
            st = getattr(lyr, "state", None)
            if isinstance(st, dict):
                for key in ("recurrent_state", "conv_state", "ffn_state"):
                    if _value_has_any_tensor(st.get(key)):
                        return True

    states = getattr(cache, "states", None)
    if isinstance(states, (list, tuple)):
        for st in states:
            if isinstance(st, dict):
                for key in ("recurrent_state", "conv_state", "ffn_state"):
                    if _value_has_any_tensor(st.get(key)):
                        return True

    if getattr(cache, "ssm_states", None) is not None:
        return True
    if getattr(cache, "conv_states", None) is not None and not isinstance(layers, (list, tuple)):
        return True
    return False


def _slice_state_tree_slot(val: Any, slot_idx: int | None, *, clone: bool) -> Any:
    """Optionally slice batch row `[slot_idx:slot_idx+1]` and clone/detach across any state pytree."""
    if val is None:
        return None

    def _xform(t: Any) -> Any:
        sub = t[int(slot_idx) : int(slot_idx) + 1] if (slot_idx is not None and t.ndim >= 1 and t.shape[0] > int(slot_idx)) else t
        return sub.detach().clone() if clone else sub.detach()

    return map_state_value(val, _xform)


def extract_recurrent_state_snapshot(
    cache: Any,
    *,
    layers: Sequence[int] | None = None,
    slot_idx: int | None = None,
    clone: bool = True,
) -> dict[int, dict[str, Any]]:
    """Extract a clean `{layer_idx: {'recurrent_state', 'conv_state', 'ffn_state'}}` snapshot from ANY cache.

    Works uniformly across HF `DynamicCache`, `MambaCache`, FLA `FLACache`, `HybridPagedRecurrentCache`,
    and `PureRecurrentStaticCache`. Designed for cross-modal state arithmetic (e.g. Lina-Speech
    `S_spk - S_silence`, Qwen3.5-VL anchor restoration, RWKV/GLA/Mamba initial-state injection).
    """
    if cache is None:
        return {}
    if layers is not None:
        cand_layers = [int(i) for i in layers]
    else:
        n_l = 0
        if isinstance(getattr(cache, "layers", None), (list, tuple)):
            n_l = len(cache.layers)
        elif isinstance(getattr(cache, "states", None), (list, tuple)):
            n_l = len(cache.states)
        elif getattr(cache, "ssm_states", None) is not None:
            n_l = len(cache.ssm_states)
        elif getattr(cache, "conv_states", None) is not None:
            n_l = len(cache.conv_states)
        cand_layers = list(range(n_l))

    snap: dict[int, dict[str, Any]] = {}
    for li in cand_layers:
        rec_v = get_recurrent_state(cache, li)
        conv_v = get_conv_state(cache, li)
        ffn_v = get_ffn_state(cache, li)
        if rec_v is None and conv_v is None and ffn_v is None:
            continue
        entry: dict[str, Any] = {}
        if rec_v is not None:
            entry["recurrent_state"] = _slice_state_tree_slot(rec_v, slot_idx, clone=clone)
        if conv_v is not None:
            entry["conv_state"] = _slice_state_tree_slot(conv_v, slot_idx, clone=clone)
        if ffn_v is not None:
            entry["ffn_state"] = _slice_state_tree_slot(ffn_v, slot_idx, clone=clone)
        snap[li] = entry
    return snap


def inject_recurrent_state_snapshot(
    cache: Any,
    snapshot: Mapping[int, Mapping[str, Any]],
    *,
    slot_idx: int | None = None,
) -> Any:
    """Inject a `{layer_idx: {'recurrent_state', 'conv_state', 'ffn_state'}}` snapshot into ANY cache.

    When `slot_idx` is None, overwrites the full batch tensor via `set_recurrent_state` / `set_conv_state`.
    When `slot_idx` is set, copies in-place into row `[slot_idx:slot_idx+1]` of existing cache tensors
    (CUDA-Graph pointer invariant on static pools!).
    """
    if cache is None or not snapshot:
        return cache

    def _copy_into_slot(dst: Any, src: Any, row: int) -> bool:
        if dst is None or src is None:
            return False
        if _is_tensor(dst) and _is_tensor(src) and dst.ndim >= 1 and dst.shape[0] > row:
            s_t = src.detach().to(device=dst.device, dtype=dst.dtype)
            if s_t.ndim == dst.ndim - 1:
                dst[row].copy_(s_t)
            else:
                dst[row : row + 1].copy_(s_t[:1])
            return True
        d_flat, _ = flatten_state_value(dst)
        s_flat, _ = flatten_state_value(src)
        if d_flat and len(d_flat) == len(s_flat):
            for (_dk, dt), (_sk, st) in zip(d_flat, s_flat):
                if dt.ndim >= 1 and dt.shape[0] > row:
                    s_t = st.detach().to(device=dt.device, dtype=dt.dtype)
                    if s_t.ndim == dt.ndim - 1:
                        dt[row].copy_(s_t)
                    else:
                        dt[row : row + 1].copy_(s_t[:1])
            return True
        return False

    for li_raw, entry in snapshot.items():
        li = int(li_raw)
        if "recurrent_state" in entry and entry["recurrent_state"] is not None:
            val = entry["recurrent_state"]
            if slot_idx is not None and _copy_into_slot(get_recurrent_state(cache, li), val, int(slot_idx)):
                pass
            else:
                set_recurrent_state(cache, li, val)
        if "conv_state" in entry and entry["conv_state"] is not None:
            val = entry["conv_state"]
            if slot_idx is not None and _copy_into_slot(get_conv_state(cache, li), val, int(slot_idx)):
                pass
            else:
                set_conv_state(cache, li, val)
        if "ffn_state" in entry and entry["ffn_state"] is not None:
            val = entry["ffn_state"]
            if slot_idx is not None and _copy_into_slot(get_ffn_state(cache, li), val, int(slot_idx)):
                pass
            else:
                layers_obj = getattr(cache, "layers", None)
                if isinstance(layers_obj, (list, tuple)) and li < len(layers_obj):
                    st = getattr(layers_obj[li], "state", None)
                    if isinstance(st, dict):
                        st["ffn_state"] = val
    return cache
