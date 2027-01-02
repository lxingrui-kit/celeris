"""Static-address recurrent/conv pools and shared RecurrentPoolMixin."""
from __future__ import annotations

from dataclasses import dataclass
import sys
from typing import Any, Callable, Sequence

try:
    import torch as _torch  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional dependency
    _torch = None  # type: ignore[assignment]

from celeris.kv_utils import compact_rows_inplace
from celeris.paged.radix_cache import PagedRadixCache, _PagedRadixLayer
from celeris.state_tree import (
    _TENSOR_SCHEMA,
    extract_layer_leaves_from_layer,
    flatten_state_value,
    reconstruct_state_value,
)

try:
    from transformers.cache_utils import LinearAttentionCacheLayerMixin as _LinearLayerBase  # type: ignore[import-not-found]
except Exception:
    _LinearLayerBase = object  # type: ignore[assignment, misc]


def _query_cuda_effective_vram_bytes(dev: Any) -> tuple[int, int] | None:
    """Return `(eff_free_bytes, eff_tot_bytes)` honoring `VR_VRAM_BUDGET_GB` if set."""
    if not getattr(dev, "type", str(dev)).lower().startswith("cuda"):
        return None
    torch = _torch
    if torch is None:
        try:
            import torch  # type: ignore[import-not-found]
        except Exception:
            return None
    if not torch.cuda.is_available():
        return None
    try:
        free_b, tot_b = torch.cuda.mem_get_info(dev)
        alloc_b = int(torch.cuda.memory_allocated(dev))
        res_b = int(torch.cuda.memory_reserved(dev))
        cached_free_b = max(0, res_b - alloc_b)
        eff_free_b = int(free_b) + cached_free_b
        eff_tot_b = int(tot_b)
        try:
            from celeris.token_budget import read_process_vram_budget_gib

            budget_gib = read_process_vram_budget_gib()
            if budget_gib is not None:
                budget_b = int(budget_gib * (1024 ** 3))
                eff_tot_b = min(eff_tot_b, budget_b)
                eff_free_b = min(eff_free_b, max(0, budget_b - alloc_b))
        except Exception:
            pass
        return eff_free_b, eff_tot_b
    except Exception:
        return None


def _alloc_cpu_pinned_copy(src: Any, *, prefer_pin: bool) -> Any:
    """Copy tensor to CPU, using pinned memory when `prefer_pin=True` (with graceful fallback)."""
    torch = _torch
    if torch is None:
        import torch  # type: ignore[import-not-found]
    if prefer_pin and torch.cuda.is_available():
        try:
            buf = torch.empty(tuple(src.shape), dtype=src.dtype, device="cpu", pin_memory=True)
            buf.copy_(src, non_blocking=False)
            return buf
        except RuntimeError:
            pass
    return src.detach().to(device="cpu", copy=True).contiguous()


@dataclass
class BatchedExtractedCache:
    """Standalone batched HF/FLA cache (`B = len(slot_indices)`) extracted from paged/static pools.

    Right-pads heterogeneous-length slots to `max_kv_len` so token span indices `[s0:s1)` stay
    unshifted in every row. Pass `attention_mask=ext.attention_mask_2d`,
    `position_ids=adapter.make_decode_position_ids(ext.position_ids_1d, step_len=1)`,
    `past_key_values=ext.cache`, and `cache_position=ext.cache_position` directly to
    `adapter.forward_decode(...)` for a single vectorized `B=K` rollback/counterfactual step.
    """

    cache: Any
    seq_lens: list[int]
    max_kv_len: int
    attention_mask_2d: Any
    cache_position: Any
    position_ids_1d: Any


def _build_batched_decode_masks(
    seq_lens: Sequence[int],
    max_kv_len: int,
    device: Any,
) -> tuple[Any, Any, Any]:
    """Build `(attention_mask_2d [B, max_kv_len+1], cache_position [1], position_ids_1d [B])` for right-padded decode."""
    torch = _torch
    if torch is None:
        import torch  # type: ignore[import-not-found]
    bsz = len(seq_lens)
    mlen = max(0, int(max_kv_len))
    lens_t = torch.tensor([max(0, int(x)) for x in seq_lens], dtype=torch.long, device=device)
    if mlen == 0:
        attn_2d = torch.ones((bsz, 1), dtype=torch.long, device=device)
    else:
        col = torch.arange(mlen + 1, dtype=torch.long, device=device).unsqueeze(0)
        attn_2d = ((col < lens_t.unsqueeze(1)) | (col == mlen)).to(torch.long)
    cpos = torch.tensor([mlen], dtype=torch.long, device=device)
    return attn_2d, cpos, lens_t


def _is_cache_subobj(v: Any) -> bool:
    torch = _torch
    if torch is not None and isinstance(v, torch.nn.Module):
        return False
    if isinstance(v, type) or callable(v):
        return False
    cname = type(v).__name__
    if "Config" in cname:
        return False
    mod = getattr(type(v), "__module__", "")
    return hasattr(v, "__dict__") and (
        "cache" in mod.lower()
        or "cache" in cname.lower()
        or "layer" in cname.lower()
        or "state" in cname.lower()
    )


def clone_hf_cache(cache: Any, *, target_device: Any | None = None) -> Any:
    """Fast GPU-native deep clone of ANY HF/Hybrid/Mamba/GDN/FLA cache (preserving exact subclass)."""
    import copy

    torch = _torch
    if torch is None:
        import torch  # type: ignore[import-not-found]
    tdev = torch.device(target_device) if target_device is not None else None

    def _clone(obj: Any, memo: dict[int, Any]) -> Any:
        if isinstance(obj, torch.Tensor):
            if tdev is not None and obj.device != tdev:
                return obj.detach().to(device=tdev, copy=True).contiguous()
            return obj.detach().clone().contiguous()
        if obj is None or isinstance(obj, (int, float, bool, str, bytes, torch.dtype, torch.device)):
            return obj
        oid = id(obj)
        if oid in memo:
            return memo[oid]
        if isinstance(obj, list):
            res: list[Any] = []
            memo[oid] = res
            res.extend(_clone(x, memo) for x in obj)
            return res
        if isinstance(obj, tuple):
            return tuple(_clone(x, memo) for x in obj)
        if isinstance(obj, dict):
            res_d: dict[Any, Any] = {}
            memo[oid] = res_d
            for k, v in obj.items():
                res_d[k] = _clone(v, memo)
            return res_d
        if hasattr(obj, "__dict__"):
            nl = copy.copy(obj)
            memo[oid] = nl
            for k, v in list(vars(obj).items()):
                if k == "device" and tdev is not None:
                    setattr(nl, k, tdev)
                elif isinstance(v, (torch.Tensor, list, tuple, dict)) or _is_cache_subobj(v):
                    setattr(nl, k, _clone(v, memo))
            return nl
        return obj

    return _clone(cache, {})


def repeat_hf_cache(cache: Any, repeats: int, *, target_device: Any | None = None) -> Any:
    """Repeat a `B=1` HF/Hybrid/Mamba/GDN/FLA cache into an independent `B=repeats` batched cache on GPU.

    Enables 1-pass batched counterfactual/layer-ranking probes (e.g. DIRECTER `_rank_layers`)
    by cloning every batch-leading (`shape[0] == 1`) state tensor to `shape[0] == repeats` with
    zero CPU round-trips and zero memory aliasing across branches.
    """
    import copy

    rep = int(repeats)
    if rep < 1:
        raise ValueError(f"repeats must be >= 1, got {rep}")
    if rep == 1:
        return clone_hf_cache(cache, target_device=target_device)

    torch = _torch
    if torch is None:
        import torch  # type: ignore[import-not-found]
    tdev = torch.device(target_device) if target_device is not None else None

    def _rep_tensor(t: Any) -> Any:
        src = t.detach()
        if tdev is not None and src.device != tdev:
            src = src.to(device=tdev)
        if src.ndim >= 1 and int(src.shape[0]) == 1:
            return src.expand(rep, *src.shape[1:]).clone().contiguous()
        return src.clone().contiguous()

    def _rep(obj: Any, memo: dict[int, Any]) -> Any:
        if isinstance(obj, torch.Tensor):
            return _rep_tensor(obj)
        if obj is None or isinstance(obj, (int, float, bool, str, bytes, torch.dtype, torch.device)):
            return obj
        oid = id(obj)
        if oid in memo:
            return memo[oid]
        if isinstance(obj, list):
            res: list[Any] = []
            memo[oid] = res
            res.extend(_rep(x, memo) for x in obj)
            return res
        if isinstance(obj, tuple):
            return tuple(_rep(x, memo) for x in obj)
        if isinstance(obj, dict):
            res_d: dict[Any, Any] = {}
            memo[oid] = res_d
            for k, v in obj.items():
                res_d[k] = _rep(v, memo)
            return res_d
        if hasattr(obj, "__dict__"):
            nl = copy.copy(obj)
            memo[oid] = nl
            for k, v in list(vars(obj).items()):
                if k == "device" and tdev is not None:
                    setattr(nl, k, tdev)
                elif isinstance(v, (torch.Tensor, list, tuple, dict)) or _is_cache_subobj(v):
                    setattr(nl, k, _rep(v, memo))
            return nl
        return obj

    return _rep(cache, {})


@dataclass
class RecurrentStateSnapshot:
    """Lightweight O(1) snapshot of recurrent & conv states (ZERO historical FullAttn KV tokens).

    Designed for 1-step rollback, speculative verification, steering/contrastive controllers
    (e.g. DIRECTER), and white-box state diffing without copying full KV caches to Host RAM.
    Supports zero-allocation ping-pong reuse via `cache.snapshot_recurrent_states(..., out=buf)`,
    VRAM-aware GPU residency or pinned async D2H (`non_blocking=True` + `.sync()`),
    and slot-table lifecycle alignment via `.select(keep_indices)` and `.concat(other)`.
    """

    layer_states: dict[int, tuple[dict[Any, Any], dict[Any, Any]]]
    seq_lens: list[int]
    n_slots: int
    device: str
    _copy_event: Any = None

    def sync(self) -> "RecurrentStateSnapshot":
        """Ensure any pending async CUDA copy into this snapshot has completed before host/consumer reads."""
        ev = self._copy_event
        if ev is not None:
            ev.synchronize()
            self._copy_event = None
        return self

    def nbytes(self) -> int:
        total = 0
        for cs, rs in self.layer_states.values():
            for d in (cs, rs):
                for t in d.values():
                    if hasattr(t, "numel") and hasattr(t, "element_size"):
                        total += int(t.numel()) * int(t.element_size())
        return total

    def clone(self) -> "RecurrentStateSnapshot":
        """Return an independent deep copy of all stored tensors (zero buffer aliasing)."""
        self.sync()
        new_layers: dict[int, tuple[dict[Any, Any], dict[Any, Any]]] = {}

        def _cl(v: Any) -> Any:
            if v.device.type == "cpu" and bool(v.is_pinned()):
                return _alloc_cpu_pinned_copy(v, prefer_pin=True)
            return v.detach().clone().contiguous()

        for li, (cs, rs) in self.layer_states.items():
            new_layers[li] = (
                {k: _cl(v) for k, v in cs.items()},
                {k: _cl(v) for k, v in rs.items()},
            )
        return RecurrentStateSnapshot(
            layer_states=new_layers,
            seq_lens=list(self.seq_lens),
            n_slots=int(self.n_slots),
            device=str(self.device),
        )

    def select(self, keep_indices: Sequence[int] | Any) -> "RecurrentStateSnapshot":
        """Compact snapshot rows along batch dim 0 to stay aligned after `DecodeHook.on_shrink(keep_idx)`."""
        self.sync()
        keep_py = (
            [int(x) for x in keep_indices.tolist()]
            if hasattr(keep_indices, "tolist")
            else [int(x) for x in keep_indices]
        )
        for i in keep_py:
            if i < 0 or i >= self.n_slots:
                raise IndexError(f"keep index {i} out of range for RecurrentStateSnapshot(n_slots={self.n_slots})")
        new_seq = [int(self.seq_lens[i]) for i in keep_py if i < len(self.seq_lens)]
        if not self.layer_states:
            return RecurrentStateSnapshot(
                layer_states={},
                seq_lens=new_seq,
                n_slots=len(keep_py),
                device=self.device,
            )
        torch = _torch
        if torch is None:
            import torch  # type: ignore[import-not-found]
        idx_by_dev: dict[Any, Any] = {}

        def _sel(t: Any) -> Any:
            if not keep_py:
                return t[:0].clone()
            dev = t.device
            idx_t = idx_by_dev.get(dev)
            if idx_t is None:
                idx_t = torch.tensor(keep_py, dtype=torch.long, device=dev)
                idx_by_dev[dev] = idx_t
            out_t = t.index_select(0, idx_t).contiguous()
            if dev.type == "cpu" and bool(t.is_pinned()):
                return _alloc_cpu_pinned_copy(out_t, prefer_pin=True)
            return out_t

        new_layers: dict[int, tuple[dict[Any, Any], dict[Any, Any]]] = {}
        for li, (cs, rs) in self.layer_states.items():
            new_layers[li] = (
                {k: _sel(v) for k, v in cs.items()},
                {k: _sel(v) for k, v in rs.items()},
            )
        return RecurrentStateSnapshot(
            layer_states=new_layers,
            seq_lens=new_seq,
            n_slots=len(keep_py),
            device=self.device,
        )

    def concat(self, other: "RecurrentStateSnapshot") -> "RecurrentStateSnapshot":
        """Concatenate two snapshots along batch dim 0 (e.g. appending newly spliced slots)."""
        self.sync()
        other.sync()
        if self.n_slots == 0:
            return other.clone()
        if other.n_slots == 0:
            return self.clone()
        if set(self.layer_states.keys()) != set(other.layer_states.keys()):
            raise ValueError(
                f"Cannot concat RecurrentStateSnapshot with mismatched layer keys: "
                f"{sorted(self.layer_states.keys())} vs {sorted(other.layer_states.keys())}"
            )
        if not self.layer_states:
            return RecurrentStateSnapshot(
                layer_states={},
                seq_lens=list(self.seq_lens) + list(other.seq_lens),
                n_slots=self.n_slots + other.n_slots,
                device=self.device,
            )
        torch = _torch
        if torch is None:
            import torch  # type: ignore[import-not-found]
        new_layers: dict[int, tuple[dict[Any, Any], dict[Any, Any]]] = {}

        def _cat_pair(a: Any, b: Any) -> Any:
            cat_t = torch.cat([a, b.to(device=a.device, dtype=a.dtype)], dim=0).contiguous()
            if a.device.type == "cpu" and bool(a.is_pinned()):
                return _alloc_cpu_pinned_copy(cat_t, prefer_pin=True)
            return cat_t

        for li, (cs_a, rs_a) in self.layer_states.items():
            cs_b, rs_b = other.layer_states[li]
            if set(cs_a.keys()) != set(cs_b.keys()) or set(rs_a.keys()) != set(rs_b.keys()):
                raise ValueError(f"Cannot concat layer {li} with mismatched state keys")
            nc = {k: _cat_pair(cs_a[k], cs_b[k]) for k in cs_a}
            nr = {k: _cat_pair(rs_a[k], rs_b[k]) for k in rs_a}
            new_layers[li] = (nc, nr)
        return RecurrentStateSnapshot(
            layer_states=new_layers,
            seq_lens=list(self.seq_lens) + list(other.seq_lens),
            n_slots=self.n_slots + other.n_slots,
            device=self.device,
        )


def _spec_bytes(
    conv_specs: dict[Any, tuple[tuple[int, ...], Any]],
    rec_specs: dict[Any, tuple[tuple[int, ...], Any]],
    cap_b: int,
) -> int:
    total = 0
    rows = max(0, int(cap_b))
    if rows <= 0:
        return 0
    for specs in (conv_specs, rec_specs):
        for shape_tail, dt in specs.values():
            elems = rows
            for d in shape_tail:
                elems *= int(d)
            itemsize = int(getattr(dt, "itemsize", 4) or 4)
            total += elems * itemsize
    return total


class _HybridStaticRecurrentLayer(_LinearLayerBase):  # type: ignore[valid-type, misc]
    """Static-address capacity-pooled recurrent/conv layer for Hybrid & Pure-Linear Full CUDA Graph decode."""

    is_compileable = True
    is_croppable = False
    supports_early_init = False

    def __init__(
        self,
        device: Any,
        number_of_states: int = 1,
        *,
        on_realloc: Callable[[], None] | None = None,
    ) -> None:
        torch = _torch
        if torch is None:
            import torch  # type: ignore[import-not-found]

        self.number_of_states = int(number_of_states)
        self.device = device
        self.dtype: Any | None = None
        self.conv_states: dict[Any, Any] = dict.fromkeys(range(self.number_of_states))
        self.recurrent_states: dict[Any, Any] = dict.fromkeys(range(self.number_of_states))
        self.is_conv_states_initialized: dict[Any, bool] = dict.fromkeys(range(self.number_of_states), False)
        self.is_recurrent_states_initialized: dict[Any, bool] = dict.fromkeys(range(self.number_of_states), False)
        self._has_conv_state: dict[Any, bool] = dict.fromkeys(range(self.number_of_states), False)
        self._has_rec_state: dict[Any, bool] = dict.fromkeys(range(self.number_of_states), False)
        self.has_previous_state: dict[Any, bool] = dict.fromkeys(range(self.number_of_states), False)
        self.conv_kernel_size: dict[Any, int | None] = dict.fromkeys(range(self.number_of_states))
        self.cumulative_length_linear = torch.tensor(0, dtype=torch.long, device=device)
        self._seq_len_py: int = 0
        self.record_past = False

        self._conv_schema: Any = None
        self._conv_keys: tuple[Any, ...] = ()
        self._ffn_schema: Any = None
        self._ffn_keys: tuple[Any, ...] = ()
        self._rec_schema: Any = None
        self._rec_keys: tuple[Any, ...] = ()
        self._has_empty_conv_schema: bool = False
        self._has_empty_ffn_schema: bool = False
        self._has_empty_rec_schema: bool = False

        self._conv_pools: dict[Any, Any] = {}
        self._rec_pools: dict[Any, Any] = {}
        self._saved_specs: tuple[
            dict[Any, tuple[tuple[int, ...], Any]],
            dict[Any, tuple[tuple[int, ...], Any]],
            dict[str, Any],
        ] | None = None
        self._cap_b: int = 0
        self._active_b: int = 0
        self._bucket_b: int = 0
        self._bound_active_b: int = -1
        self._bound_bucket_b: int = -1
        self._pad_needs_zero: bool = True
        self._on_realloc = on_realloc

    def _notify_realloc(self) -> None:
        cb = self._on_realloc
        if cb is not None:
            cb()

    def _apply_schemas(self, schemas: dict[str, Any] | None) -> None:
        if not schemas:
            return
        if "conv" in schemas and schemas["conv"] is not None:
            self._conv_schema = schemas["conv"]
            self._conv_keys = tuple(schemas.get("conv_keys", ()))
        if "ffn" in schemas and schemas["ffn"] is not None:
            self._ffn_schema = schemas["ffn"]
            self._ffn_keys = tuple(schemas.get("ffn_keys", ()))
        if "rec" in schemas and schemas["rec"] is not None:
            self._rec_schema = schemas["rec"]
            self._rec_keys = tuple(schemas.get("rec_keys", ()))

    def capture_specs(
        self,
    ) -> tuple[
        dict[Any, tuple[tuple[int, ...], Any]],
        dict[Any, tuple[tuple[int, ...], Any]],
        dict[str, Any],
    ] | None:
        """Capture pure-Python `(conv_specs, rec_specs, schemas)` metadata from live pools (0 VRAM)."""
        if not self._conv_pools and not self._rec_pools:
            return self._saved_specs
        conv_specs = {k: (tuple(int(d) for d in p.shape[1:]), p.dtype) for k, p in self._conv_pools.items()}
        rec_specs = {k: (tuple(int(d) for d in p.shape[1:]), p.dtype) for k, p in self._rec_pools.items()}
        schemas: dict[str, Any] = {}
        if self._conv_schema is not None:
            schemas["conv"] = self._conv_schema
            schemas["conv_keys"] = self._conv_keys
        if self._ffn_schema is not None:
            schemas["ffn"] = self._ffn_schema
            schemas["ffn_keys"] = self._ffn_keys
        if self._rec_schema is not None:
            schemas["rec"] = self._rec_schema
            schemas["rec_keys"] = self._rec_keys
        snap = (conv_specs, rec_specs, schemas)
        self._saved_specs = snap
        return snap

    def get_state_value(self, kind: str) -> Any:
        """Reconstruct `conv` | `ffn` | `rec` state views directly from static GPU pools (zero CUDA alloc)."""
        if kind == "rec":
            sc = self._rec_schema
            if sc is not None:
                keys = self._rec_keys
                if not keys:
                    return reconstruct_state_value(sc, ()) if self._has_empty_rec_schema else None
                if sc is _TENSOR_SCHEMA:
                    k0 = keys[0]
                    return self.recurrent_states.get(k0) if self._has_rec_state.get(k0, False) else None
                if not all(self._has_rec_state.get(k, False) for k in keys):
                    return None
                return reconstruct_state_value(sc, [self.recurrent_states[k] for k in keys])
            return self.recurrent_states.get(0) if self._has_rec_state.get(0, False) else None

        if kind == "conv":
            sc = self._conv_schema
            if sc is not None:
                keys = self._conv_keys
                if not keys:
                    return reconstruct_state_value(sc, ()) if self._has_empty_conv_schema else None
                if sc is _TENSOR_SCHEMA:
                    k0 = keys[0]
                    return self.conv_states.get(k0) if self._has_conv_state.get(k0, False) else None
                if not all(self._has_conv_state.get(k, False) for k in keys):
                    return None
                return reconstruct_state_value(sc, [self.conv_states[k] for k in keys])
            return self.conv_states.get(0) if self._has_conv_state.get(0, False) else None

        if kind == "ffn":
            sc = self._ffn_schema
            if sc is not None:
                keys = self._ffn_keys
                if not keys:
                    return reconstruct_state_value(sc, ()) if self._has_empty_ffn_schema else None
                if sc is _TENSOR_SCHEMA:
                    k0 = keys[0]
                    return self.conv_states.get(k0) if self._has_conv_state.get(k0, False) else None
                if not all(self._has_conv_state.get(k, False) for k in keys):
                    return None
                return reconstruct_state_value(sc, [self.conv_states[k] for k in keys])
            return self.conv_states.get(1) if self._has_conv_state.get(1, False) else None

        raise ValueError(f"Unknown state kind={kind!r}; expected 'conv', 'ffn', or 'rec'")

    def lazy_initialization(
        self,
        conv_states: Any | None = None,
        recurrent_states: Any | None = None,
        state_idx: Any = 0,
        conv_kernel_size: int | None = None,
    ) -> None:
        torch = _torch
        if torch is None:
            import torch  # type: ignore[import-not-found]

        changed = False
        if conv_states is not None:
            k_sz = int(conv_states.shape[-1]) if conv_kernel_size is None else int(conv_kernel_size)
            self.conv_kernel_size[state_idx] = k_sz
            bsz = int(conv_states.shape[0])
            cap = max(self._cap_b, bsz)
            self._cap_b = cap
            pool = torch.zeros((cap, *conv_states.shape[1:-1], k_sz), dtype=conv_states.dtype, device=self.device)
            self._conv_pools[state_idx] = pool
            self.conv_states[state_idx] = pool[:bsz]
            self.is_conv_states_initialized[state_idx] = True
            self._has_conv_state.setdefault(state_idx, False)
            self.has_previous_state.setdefault(state_idx, False)
            self.dtype = conv_states.dtype
            changed = True
        if recurrent_states is not None:
            t0 = recurrent_states if torch.is_tensor(recurrent_states) else recurrent_states[0]
            bsz = int(t0.shape[0])
            cap = max(self._cap_b, bsz)
            self._cap_b = cap
            pool = torch.zeros((cap, *t0.shape[1:]), dtype=t0.dtype, device=self.device)
            self._rec_pools[state_idx] = pool
            self.recurrent_states[state_idx] = pool[:bsz]
            self.is_recurrent_states_initialized[state_idx] = True
            self._has_rec_state.setdefault(state_idx, False)
            self.has_previous_state.setdefault(state_idx, False)
            changed = True
        if changed:
            self.capture_specs()
            self._pad_needs_zero = True
            self._bound_bucket_b = -1
            self._notify_realloc()

    def _ensure_capacity(self, min_b: int) -> bool:
        torch = _torch
        if torch is None:
            import torch  # type: ignore[import-not-found]

        need = max(1, int(min_b))
        if need <= self._cap_b:
            return False
        new_cap = need
        new_conv: dict[Any, Any] = {}
        new_rec: dict[Any, Any] = {}
        for k, old in self._conv_pools.items():
            nb = torch.zeros((new_cap, *old.shape[1:]), dtype=old.dtype, device=self.device)
            if self._active_b > 0:
                nb[: self._active_b].copy_(old[: self._active_b])
            new_conv[k] = nb
        for k, old in self._rec_pools.items():
            nb = torch.zeros((new_cap, *old.shape[1:]), dtype=old.dtype, device=self.device)
            if self._active_b > 0:
                nb[: self._active_b].copy_(old[: self._active_b])
            new_rec[k] = nb
        self._conv_pools = new_conv
        self._rec_pools = new_rec
        self._cap_b = new_cap
        self._pad_needs_zero = True
        self._bound_bucket_b = -1
        self._notify_realloc()
        return True

    def preallocate_from_spec(
        self,
        cap_b: int,
        conv_specs: dict[Any, tuple[tuple[int, ...], Any]],
        rec_specs: dict[Any, tuple[tuple[int, ...], Any]],
        schemas: dict[str, Any] | None = None,
    ) -> None:
        """Eagerly pre-allocate static pools at `t=0` from CPU-only `(shape_tail, dtype)` descriptors & schemas."""
        torch = _torch
        if torch is None:
            import torch  # type: ignore[import-not-found]

        target_cap = max(1, int(cap_b))
        tmp_conv: dict[Any, Any] = {}
        tmp_rec: dict[Any, Any] = {}
        for k, (shape_tail, dt) in conv_specs.items():
            if k not in self._conv_pools:
                tmp_conv[k] = torch.zeros((target_cap, *shape_tail), dtype=dt, device=self.device)
        for k, (shape_tail, dt) in rec_specs.items():
            if k not in self._rec_pools:
                tmp_rec[k] = torch.zeros((target_cap, *shape_tail), dtype=dt, device=self.device)
        self._cap_b = max(self._cap_b, target_cap)
        for k, buf in tmp_conv.items():
            self._conv_pools[k] = buf
            self.is_conv_states_initialized[k] = True
            self._has_conv_state[k] = False
            self.has_previous_state[k] = False
            self.conv_kernel_size[k] = int(buf.shape[-1])
            self.dtype = buf.dtype
        for k, buf in tmp_rec.items():
            self._rec_pools[k] = buf
            self.is_recurrent_states_initialized[k] = True
            self._has_rec_state[k] = False
            self.has_previous_state[k] = False
        self._apply_schemas(schemas)
        self.capture_specs()
        self._active_b = 0
        self._pad_needs_zero = True
        self._bound_bucket_b = -1
        self._notify_realloc()

    def _alloc_missing_leaf_pools(
        self,
        missing_conv: list[tuple[Any, Any]],
        missing_rec: list[tuple[Any, Any]],
        target_cap: int,
    ) -> bool:
        if not missing_conv and not missing_rec:
            return False
        torch = _torch
        if torch is None:
            import torch  # type: ignore[import-not-found]

        eff_cap = max(self._cap_b, int(target_cap))
        tmp_conv: dict[Any, Any] = {}
        tmp_rec: dict[Any, Any] = {}
        for k, t in missing_conv:
            tmp_conv[k] = torch.zeros((eff_cap, *t.shape[1:]), dtype=t.dtype, device=self.device)
        for k, t in missing_rec:
            tmp_rec[k] = torch.zeros((eff_cap, *t.shape[1:]), dtype=t.dtype, device=self.device)
        self._cap_b = eff_cap
        for k, buf in tmp_conv.items():
            self._conv_pools[k] = buf
            self.is_conv_states_initialized[k] = True
            self._has_conv_state[k] = False
            self.has_previous_state[k] = False
            self.conv_kernel_size[k] = int(buf.shape[-1])
            self.dtype = buf.dtype
        for k, buf in tmp_rec.items():
            self._rec_pools[k] = buf
            self.is_recurrent_states_initialized[k] = True
            self._has_rec_state[k] = False
            self.has_previous_state[k] = False
        self.capture_specs()
        self._pad_needs_zero = True
        self._bound_bucket_b = -1
        self._notify_realloc()
        return True

    def _mark_empty_schemas_populated(self, schemas: dict[str, Any] | None) -> None:
        if not schemas:
            return
        if schemas.get("conv") is not None and not schemas.get("conv_keys"):
            self._has_empty_conv_schema = True
        if schemas.get("ffn") is not None and not schemas.get("ffn_keys"):
            self._has_empty_ffn_schema = True
        if schemas.get("rec") is not None and not schemas.get("rec_keys"):
            self._has_empty_rec_schema = True

    def ingest_slots(self, start_row: int, src_layers: list[Any], *, min_cap_b: int = 0) -> bool:
        """Copy newly prefilled slots directly into `[start_row : start_row + added]` (zero full-batch cat!)."""
        torch = _torch
        if torch is None:
            import torch  # type: ignore[import-not-found]

        if not src_layers:
            return False

        extracted: list[tuple[dict[Any, Any], dict[Any, Any], dict[str, Any]]] = []
        added = 0
        for s_lyr in src_layers:
            if (
                isinstance(s_lyr, tuple)
                and len(s_lyr) == 3
                and isinstance(s_lyr[0], dict)
                and isinstance(s_lyr[1], dict)
                and isinstance(s_lyr[2], dict)
            ):
                c_leaves, r_leaves, sc = s_lyr
            else:
                c_leaves, r_leaves, _attn, sc = extract_layer_leaves_from_layer(s_lyr)
            extracted.append((c_leaves, r_leaves, sc))
            t_any = next((v for v in c_leaves.values() if torch.is_tensor(v)), None)
            if t_any is None:
                t_any = next((v for v in r_leaves.values() if torch.is_tensor(v)), None)
            added += int(t_any.shape[0]) if t_any is not None else 1

        need_b = int(start_row) + added
        alloc_b = max(need_b, int(min_cap_b or 0))
        grew = False

        missing_conv_map: dict[Any, Any] = {}
        missing_rec_map: dict[Any, Any] = {}
        for c_leaves, r_leaves, sc in extracted:
            self._apply_schemas(sc)
            for k, t in c_leaves.items():
                if torch.is_tensor(t) and k not in self._conv_pools and k not in missing_conv_map:
                    missing_conv_map[k] = t
            for k, t in r_leaves.items():
                if torch.is_tensor(t) and k not in self._rec_pools and k not in missing_rec_map:
                    missing_rec_map[k] = t

        if alloc_b > self._cap_b:
            if self._conv_pools or self._rec_pools:
                grew = self._ensure_capacity(alloc_b) or grew
            else:
                self._cap_b = alloc_b
        if missing_conv_map or missing_rec_map:
            grew = self._alloc_missing_leaf_pools(
                list(missing_conv_map.items()),
                list(missing_rec_map.items()),
                max(self._cap_b, alloc_b),
            ) or grew

        row = int(start_row)
        if len(extracted) > 1:
            # Coalesced bulk ingest: turns B x L x 2 tiny B=1 GPU copies into 1 contiguous copy per leaf key!
            row_counts: list[int] = []
            for c_leaves, r_leaves, sc in extracted:
                t_any = next((v for v in c_leaves.values() if torch.is_tensor(v)), None)
                if t_any is None:
                    t_any = next((v for v in r_leaves.values() if torch.is_tensor(v)), None)
                row_counts.append(int(t_any.shape[0]) if t_any is not None else 1)
                self._mark_empty_schemas_populated(sc)
            total_rb = sum(row_counts)

            def _bulk_copy_map(pool_dict: dict[Any, Any], has_dict: dict[Any, bool], idx_slot: int) -> None:
                for k, buf in pool_dict.items():
                    parts: list[Any] = []
                    all_present = True
                    target_dt = buf.dtype
                    target_dev = buf.device
                    for entry_tup in extracted:
                        t = entry_tup[idx_slot].get(k)
                        if not torch.is_tensor(t):
                            all_present = False
                            break
                        td = t.detach()
                        if td.device != target_dev or td.dtype != target_dt:
                            td = td.to(device=target_dev, dtype=target_dt)
                        parts.append(td)
                    if all_present and parts:
                        buf[row : row + total_rb].copy_(parts[0] if len(parts) == 1 else torch.cat(parts, dim=0))
                        has_dict[k] = True
                        self.has_previous_state[k] = True
                    else:
                        cur_r = row
                        for entry_tup, rc_i in zip(extracted, row_counts):
                            t = entry_tup[idx_slot].get(k)
                            if torch.is_tensor(t):
                                td = t.detach()
                                if td.device != target_dev or td.dtype != target_dt:
                                    td = td.to(device=target_dev, dtype=target_dt)
                                buf[cur_r : cur_r + int(td.shape[0])].copy_(td)
                                has_dict[k] = True
                                self.has_previous_state[k] = True
                            cur_r += rc_i

            _bulk_copy_map(self._conv_pools, self._has_conv_state, 0)
            _bulk_copy_map(self._rec_pools, self._has_rec_state, 1)
            row += total_rb
        else:
            for c_leaves, r_leaves, sc in extracted:
                rb = 1
                for k, t in c_leaves.items():
                    if torch.is_tensor(t) and k in self._conv_pools:
                        rb = int(t.shape[0])
                        buf = self._conv_pools[k]
                        td = t.detach()
                        if td.device != buf.device or td.dtype != buf.dtype:
                            td = td.to(device=buf.device, dtype=buf.dtype)
                        buf[row : row + rb].copy_(td)
                        self._has_conv_state[k] = True
                        self.has_previous_state[k] = True
                for k, t in r_leaves.items():
                    if torch.is_tensor(t) and k in self._rec_pools:
                        rb = int(t.shape[0])
                        buf = self._rec_pools[k]
                        td = t.detach()
                        if td.device != buf.device or td.dtype != buf.dtype:
                            td = td.to(device=buf.device, dtype=buf.dtype)
                        buf[row : row + rb].copy_(td)
                        self._has_rec_state[k] = True
                        self.has_previous_state[k] = True
                self._mark_empty_schemas_populated(sc)
                row += rb

        self._active_b = row
        self._pad_needs_zero = True
        self.bind_bucket(max(self._active_b, self._bucket_b if self._bucket_b <= self._cap_b else self._active_b))
        return grew

    def ingest_batched(
        self,
        start_row: int,
        src_layer: Any,
        n_rows: int,
        *,
        src_start_row: int = 0,
        min_cap_b: int = 0,
    ) -> bool:
        """Copy `[src_start_row : src_start_row + n_rows]` from a contiguous batched `src_layer` in 1 copy per leaf."""
        torch = _torch
        if torch is None:
            import torch  # type: ignore[import-not-found]

        n = int(n_rows)
        if n <= 0 or src_layer is None:
            return False

        if (
            isinstance(src_layer, tuple)
            and len(src_layer) == 3
            and isinstance(src_layer[0], dict)
            and isinstance(src_layer[1], dict)
            and isinstance(src_layer[2], dict)
        ):
            c_leaves, r_leaves, sc = src_layer
        else:
            c_leaves, r_leaves, _attn, sc = extract_layer_leaves_from_layer(src_layer)

        self._apply_schemas(sc)
        row = int(start_row)
        s0 = int(src_start_row)
        s1 = s0 + n
        need_b = row + n
        alloc_b = max(need_b, int(min_cap_b or 0))
        grew = False

        missing_conv = [(k, t) for k, t in c_leaves.items() if torch.is_tensor(t) and k not in self._conv_pools]
        missing_rec = [(k, t) for k, t in r_leaves.items() if torch.is_tensor(t) and k not in self._rec_pools]

        if alloc_b > self._cap_b:
            if self._conv_pools or self._rec_pools:
                grew = self._ensure_capacity(alloc_b) or grew
            else:
                self._cap_b = alloc_b
        if missing_conv or missing_rec:
            grew = self._alloc_missing_leaf_pools(missing_conv, missing_rec, max(self._cap_b, alloc_b)) or grew

        for k, t in c_leaves.items():
            if torch.is_tensor(t) and k in self._conv_pools:
                src_slice = t[s0:s1]
                self._conv_pools[k][row : row + n].copy_(
                    src_slice.detach().to(device=self.device, dtype=self._conv_pools[k].dtype)
                )
                self._has_conv_state[k] = True
                self.has_previous_state[k] = True
        for k, t in r_leaves.items():
            if torch.is_tensor(t) and k in self._rec_pools:
                src_slice = t[s0:s1]
                self._rec_pools[k][row : row + n].copy_(
                    src_slice.detach().to(device=self.device, dtype=self._rec_pools[k].dtype)
                )
                self._has_rec_state[k] = True
                self.has_previous_state[k] = True
        self._mark_empty_schemas_populated(sc)

        self._active_b = max(self._active_b, row + n)
        self._pad_needs_zero = True
        self.bind_bucket(max(self._active_b, self._bucket_b if self._bucket_b <= self._cap_b else self._active_b))
        return grew

    def bind_bucket(self, pad_b: int) -> bool:
        """Bind pointer-invariant `[:pad_b]` views; zero padded `[active_b : pad_b]` ONLY on boundary changes."""
        p_b = max(1, int(pad_b))
        grew = self._ensure_capacity(p_b)
        if (
            (not grew)
            and (not self._pad_needs_zero)
            and p_b == self._bound_bucket_b
            and self._active_b == self._bound_active_b
        ):
            return False
        need_zero = (
            grew
            or self._pad_needs_zero
            or (p_b > self._bound_bucket_b)
            or (self._active_b < self._bound_active_b)
        )
        act_b = self._active_b
        for k, pool in self._conv_pools.items():
            if need_zero and p_b > act_b:
                pool[act_b:p_b].zero_()
            self.conv_states[k] = pool[:p_b]
        for k, pool in self._rec_pools.items():
            if need_zero and p_b > act_b:
                pool[act_b:p_b].zero_()
            self.recurrent_states[k] = pool[:p_b]
        self._bucket_b = p_b
        self._bound_bucket_b = p_b
        self._bound_active_b = act_b
        self._pad_needs_zero = False
        return grew

    def shrink_inplace(self, keep_py: list[int]) -> None:
        """Compact surviving rows in-place via coalesced contiguous slice copies (zero reallocation)."""
        n_keep = len(keep_py)
        for pools_d in (self._conv_pools, self._rec_pools):
            for pool in pools_d.values():
                if not compact_rows_inplace(pool, keep_py):
                    torch = _torch
                    if torch is None:
                        import torch  # type: ignore[import-not-found]
                    idx_t = torch.tensor(keep_py, dtype=torch.long, device=self.device)
                    tmp = pool.index_select(0, idx_t).clone()
                    pool[:n_keep].copy_(tmp)
        self._active_b = n_keep
        self._pad_needs_zero = True
        if n_keep > 0:
            self.bind_bucket(n_keep)

    def prepare_shrink_capacity(
        self,
        new_cap: int,
    ) -> tuple[int, dict[Any, Any], dict[Any, Any]] | None:
        """Phase 1 of atomic two-phase shrink: stage resized pools without mutating live layer state."""
        target_cap = max(1, int(self._active_b), int(new_cap))
        if target_cap >= int(self._cap_b) or (not self._conv_pools and not self._rec_pools):
            return None
        torch = _torch
        if torch is None:
            import torch  # type: ignore[import-not-found]
        new_conv: dict[Any, Any] = {}
        new_rec: dict[Any, Any] = {}
        for k, old_p in self._conv_pools.items():
            if int(old_p.shape[0]) <= target_cap:
                new_conv[k] = old_p
            elif self._active_b > 0:
                new_conv[k] = old_p[:target_cap].detach().clone().contiguous()
            else:
                new_conv[k] = torch.zeros((target_cap, *old_p.shape[1:]), dtype=old_p.dtype, device=self.device)
        for k, old_p in self._rec_pools.items():
            if int(old_p.shape[0]) <= target_cap:
                new_rec[k] = old_p
            elif self._active_b > 0:
                new_rec[k] = old_p[:target_cap].detach().clone().contiguous()
            else:
                new_rec[k] = torch.zeros((target_cap, *old_p.shape[1:]), dtype=old_p.dtype, device=self.device)
        return target_cap, new_conv, new_rec

    def commit_pool_replacement(
        self,
        target_cap: int,
        new_conv: dict[Any, Any],
        new_rec: dict[Any, Any],
        *,
        schemas: dict[str, Any] | None = None,
    ) -> None:
        """Phase 2 (no-alloc, cannot OOM): swap staged pools into this layer atomically."""
        act_b = int(self._active_b)
        eff_bucket = max(1, min(int(self._bucket_b) if self._bucket_b > 0 else target_cap, target_cap))
        self._conv_pools = new_conv
        self._rec_pools = new_rec
        for k, new_p in new_conv.items():
            self.conv_states[k] = new_p[:eff_bucket]
            self.is_conv_states_initialized[k] = True
            self._has_conv_state.setdefault(k, False)
            self.has_previous_state.setdefault(k, False)
            self.conv_kernel_size[k] = int(new_p.shape[-1])
            self.dtype = new_p.dtype
        for k, new_p in new_rec.items():
            self.recurrent_states[k] = new_p[:eff_bucket]
            self.is_recurrent_states_initialized[k] = True
            self._has_rec_state.setdefault(k, False)
            self.has_previous_state.setdefault(k, False)
        if schemas is not None:
            self._apply_schemas(schemas)
        self._cap_b = int(target_cap)
        self._bucket_b = eff_bucket
        self._bound_bucket_b = -1
        self._bound_active_b = -1
        self._pad_needs_zero = True
        self.capture_specs()
        self._notify_realloc()
        if act_b > 0:
            self.bind_bucket(max(act_b, min(self._bucket_b, target_cap)))

    def shrink_capacity(self, new_cap: int) -> bool:
        """Atomically shrink preallocated GPU recurrent/conv pool rows to `max(1, active_b, new_cap)`.

        - When active (`_active_b > 0`): two-phase stage-then-commit so an OOM leaves existing pools intact.
        - When idle (`_active_b == 0`): captures specs, releases old pools BEFORE reallocating `new_cap`
          to minimize VRAM peak; on OOM leaves layer cleanly released (`_cap_b == 0`, specs preserved).
        """
        target_cap = max(1, int(self._active_b), int(new_cap))
        if target_cap >= int(self._cap_b) or (not self._conv_pools and not self._rec_pools):
            return False
        if self._active_b > 0:
            staged = self.prepare_shrink_capacity(target_cap)
            if staged is None:
                return False
            self.commit_pool_replacement(staged[0], staged[1], staged[2])
            return True

        # Idle layer: free old VRAM BEFORE allocating smaller pools
        torch = _torch
        if torch is None:
            import torch  # type: ignore[import-not-found]
        specs = self.capture_specs()
        if specs is None:
            return False
        conv_specs, rec_specs, schemas = specs
        self.release()
        if getattr(self.device, "type", str(self.device)).lower().startswith("cuda") and torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
        new_conv: dict[Any, Any] = {}
        new_rec: dict[Any, Any] = {}
        for k, (shape_tail, dt) in conv_specs.items():
            new_conv[k] = torch.zeros((target_cap, *shape_tail), dtype=dt, device=self.device)
        for k, (shape_tail, dt) in rec_specs.items():
            new_rec[k] = torch.zeros((target_cap, *shape_tail), dtype=dt, device=self.device)
        self.commit_pool_replacement(target_cap, new_conv, new_rec, schemas=schemas)
        return True

    def snapshot_bytes(self, cur_b: int) -> int:
        n = max(0, int(cur_b))
        if n <= 0:
            return 0
        total = 0
        for pools_d in (self._conv_pools, self._rec_pools):
            for pool in pools_d.values():
                if hasattr(pool, "numel") and hasattr(pool, "element_size") and int(pool.shape[0]) > 0:
                    total += (int(pool.numel()) // int(pool.shape[0])) * min(n, int(pool.shape[0])) * int(pool.element_size())
        return total

    def snapshot_real(self, cur_b: int, *, stage_cpu: bool = True) -> tuple[dict[Any, Any], dict[Any, Any]]:
        n = max(0, int(cur_b))
        if stage_cpu:
            cs = {k: pool[:n].detach().to(device="cpu", copy=True) for k, pool in self._conv_pools.items()}
            rs = {k: pool[:n].detach().to(device="cpu", copy=True) for k, pool in self._rec_pools.items()}
        else:
            cs = {k: pool[:n].detach().clone() for k, pool in self._conv_pools.items()}
            rs = {k: pool[:n].detach().clone() for k, pool in self._rec_pools.items()}
        return cs, rs

    def restore_real_inplace(self, snap: tuple[dict[Any, Any], dict[Any, Any]]) -> None:
        cs, rs = snap
        for k, v in cs.items():
            if k in self._conv_pools:
                self._conv_pools[k][: int(v.shape[0])].copy_(v, non_blocking=False)
        for k, v in rs.items():
            if k in self._rec_pools:
                self._rec_pools[k][: int(v.shape[0])].copy_(v, non_blocking=False)

    def extract_slot_state_value(
        self,
        kind: str,
        slot_idx: int,
        *,
        target_device: Any | None = None,
        layer_snap: tuple[dict[Any, Any], dict[Any, Any]] | None = None,
    ) -> Any:
        """Extract a standalone `B=1` deep copy of `conv` | `ffn` | `rec` state for `slot_idx`.

        When `layer_snap` is supplied (from `RecurrentStateSnapshot.layer_states[li]`), slices the
        snapshot instead of live GPU pools while reusing the exact same schema reconstruction.
        """
        torch = _torch
        if torch is None:
            import torch  # type: ignore[import-not-found]

        si = int(slot_idx)
        tdev = torch.device(target_device) if target_device is not None else None
        if layer_snap is not None:
            conv_src, rec_src = layer_snap
            has_conv = lambda k: k in conv_src
            has_rec = lambda k: k in rec_src
        else:
            conv_src, rec_src = self._conv_pools, self._rec_pools
            has_conv = lambda k: self._has_conv_state.get(k, False) and k in conv_src
            has_rec = lambda k: self._has_rec_state.get(k, False) and k in rec_src

        def _slice_one(pool: Any) -> Any:
            if si < 0 or si >= int(pool.shape[0]):
                raise IndexError(f"slot_idx={si} out of range for state tensor of size {int(pool.shape[0])}")
            row = pool[si : si + 1].detach()
            if tdev is not None and row.device != tdev:
                return row.to(device=tdev, copy=True).contiguous()
            return row.clone().contiguous()

        if kind == "rec":
            sc = self._rec_schema
            if sc is not None:
                keys = self._rec_keys
                if not keys:
                    return reconstruct_state_value(sc, ()) if self._has_empty_rec_schema else None
                if sc is _TENSOR_SCHEMA:
                    k0 = keys[0]
                    return _slice_one(rec_src[k0]) if has_rec(k0) else None
                if not all(has_rec(k) for k in keys):
                    return None
                return reconstruct_state_value(sc, [_slice_one(rec_src[k]) for k in keys])
            return _slice_one(rec_src[0]) if has_rec(0) else None

        if kind == "conv":
            sc = self._conv_schema
            if sc is not None:
                keys = self._conv_keys
                if not keys:
                    return reconstruct_state_value(sc, ()) if self._has_empty_conv_schema else None
                if sc is _TENSOR_SCHEMA:
                    k0 = keys[0]
                    return _slice_one(conv_src[k0]) if has_conv(k0) else None
                if not all(has_conv(k) for k in keys):
                    return None
                return reconstruct_state_value(sc, [_slice_one(conv_src[k]) for k in keys])
            return _slice_one(conv_src[0]) if has_conv(0) else None

        if kind == "ffn":
            sc = self._ffn_schema
            if sc is not None:
                keys = self._ffn_keys
                if not keys:
                    return reconstruct_state_value(sc, ()) if self._has_empty_ffn_schema else None
                if sc is _TENSOR_SCHEMA:
                    k0 = keys[0]
                    return _slice_one(conv_src[k0]) if has_conv(k0) else None
                if not all(has_conv(k) for k in keys):
                    return None
                return reconstruct_state_value(sc, [_slice_one(conv_src[k]) for k in keys])
            return _slice_one(conv_src[1]) if has_conv(1) else None

        raise ValueError(f"Unknown state kind={kind!r}; expected 'conv', 'ffn', or 'rec'")

    def extract_hf_layer(
        self,
        slot_idx: int,
        *,
        seq_len: int = 0,
        target_device: Any | None = None,
        layer_snap: tuple[dict[Any, Any], dict[Any, Any]] | None = None,
    ) -> Any:
        """Extract a standalone `B=1` HF `LinearAttentionLayer` for `slot_idx` (live pool or `layer_snap`)."""
        torch = _torch
        if torch is None:
            import torch  # type: ignore[import-not-found]
        from transformers.cache_utils import LinearAttentionLayer  # type: ignore[import-not-found]

        si = int(slot_idx)
        tdev = torch.device(target_device) if target_device is not None else self.device
        out = LinearAttentionLayer(number_of_states=self.number_of_states)
        out.device = tdev
        out.dtype = self.dtype
        out.record_past = False
        out.cumulative_length_linear = torch.tensor(int(seq_len), dtype=torch.long, device=tdev)

        if layer_snap is not None:
            conv_src, rec_src = layer_snap
            conv_items = list(conv_src.items())
            rec_items = list(rec_src.items())
        else:
            conv_items = [(k, pool) for k, pool in self._conv_pools.items() if self._has_conv_state.get(k, False)]
            rec_items = [(k, pool) for k, pool in self._rec_pools.items() if self._has_rec_state.get(k, False)]

        def _slice_one(pool: Any) -> Any:
            if si < 0 or si >= int(pool.shape[0]):
                raise IndexError(f"slot_idx={si} out of range for state tensor of size {int(pool.shape[0])}")
            row = pool[si : si + 1].detach()
            if row.device != tdev:
                return row.to(device=tdev, copy=True).contiguous()
            return row.clone().contiguous()

        for k, pool in conv_items:
            t_c = _slice_one(pool)
            out.conv_states[k] = t_c
            out.is_conv_states_initialized[k] = True
            out.has_previous_state[k] = True
            out.conv_kernel_size[k] = self.conv_kernel_size.get(k, int(t_c.shape[-1]))
            if out.dtype is None:
                out.dtype = t_c.dtype
        for k, pool in rec_items:
            t_r = _slice_one(pool)
            out.recurrent_states[k] = t_r
            out.is_recurrent_states_initialized[k] = True
            out.has_previous_state[k] = True
            if out.dtype is None:
                out.dtype = t_r.dtype
        return out

    def extract_batch_state_value(
        self,
        kind: str,
        slot_indices: Sequence[int],
        *,
        target_device: Any | None = None,
        layer_snap: tuple[dict[Any, Any], dict[Any, Any]] | None = None,
    ) -> Any:
        """Extract a standalone `B=len(slot_indices)` deep copy of `conv` | `ffn` | `rec` state via vectorized gather."""
        torch = _torch
        if torch is None:
            import torch  # type: ignore[import-not-found]

        idxs = [int(x) for x in slot_indices]
        tdev = torch.device(target_device) if target_device is not None else None
        if layer_snap is not None:
            conv_src, rec_src = layer_snap
            has_conv = lambda k: k in conv_src
            has_rec = lambda k: k in rec_src
        else:
            conv_src, rec_src = self._conv_pools, self._rec_pools
            has_conv = lambda k: self._has_conv_state.get(k, False) and k in conv_src
            has_rec = lambda k: self._has_rec_state.get(k, False) and k in rec_src

        idx_by_dev: dict[Any, Any] = {}

        def _gather_batch(pool: Any) -> Any:
            n_p = int(pool.shape[0])
            for si in idxs:
                if si < 0 or si >= n_p:
                    raise IndexError(f"slot_idx={si} out of range for state tensor of size {n_p}")
            dev = pool.device
            idx_t = idx_by_dev.get(dev)
            if idx_t is None:
                idx_t = torch.tensor(idxs, dtype=torch.long, device=dev)
                idx_by_dev[dev] = idx_t
            rows = pool.index_select(0, idx_t).detach()
            if tdev is not None and rows.device != tdev:
                return rows.to(device=tdev, copy=True).contiguous()
            return rows.contiguous()

        if kind == "rec":
            sc = self._rec_schema
            if sc is not None:
                keys = self._rec_keys
                if not keys:
                    return reconstruct_state_value(sc, ()) if self._has_empty_rec_schema else None
                if sc is _TENSOR_SCHEMA:
                    k0 = keys[0]
                    return _gather_batch(rec_src[k0]) if has_rec(k0) else None
                if not all(has_rec(k) for k in keys):
                    return None
                return reconstruct_state_value(sc, [_gather_batch(rec_src[k]) for k in keys])
            return _gather_batch(rec_src[0]) if has_rec(0) else None

        if kind == "conv":
            sc = self._conv_schema
            if sc is not None:
                keys = self._conv_keys
                if not keys:
                    return reconstruct_state_value(sc, ()) if self._has_empty_conv_schema else None
                if sc is _TENSOR_SCHEMA:
                    k0 = keys[0]
                    return _gather_batch(conv_src[k0]) if has_conv(k0) else None
                if not all(has_conv(k) for k in keys):
                    return None
                return reconstruct_state_value(sc, [_gather_batch(conv_src[k]) for k in keys])
            return _gather_batch(conv_src[0]) if has_conv(0) else None

        if kind == "ffn":
            sc = self._ffn_schema
            if sc is not None:
                keys = self._ffn_keys
                if not keys:
                    return reconstruct_state_value(sc, ()) if self._has_empty_ffn_schema else None
                if sc is _TENSOR_SCHEMA:
                    k0 = keys[0]
                    return _gather_batch(conv_src[k0]) if has_conv(k0) else None
                if not all(has_conv(k) for k in keys):
                    return None
                return reconstruct_state_value(sc, [_gather_batch(conv_src[k]) for k in keys])
            return _gather_batch(conv_src[1]) if has_conv(1) else None

        raise ValueError(f"Unknown state kind={kind!r}; expected 'conv', 'ffn', or 'rec'")

    def extract_hf_layer_batch(
        self,
        slot_indices: Sequence[int],
        *,
        seq_len: int = 0,
        target_device: Any | None = None,
        layer_snap: tuple[dict[Any, Any], dict[Any, Any]] | None = None,
    ) -> Any:
        """Extract a standalone `B=len(slot_indices)` HF `LinearAttentionLayer` via vectorized gather."""
        torch = _torch
        if torch is None:
            import torch  # type: ignore[import-not-found]
        from transformers.cache_utils import LinearAttentionLayer  # type: ignore[import-not-found]

        idxs = [int(x) for x in slot_indices]
        tdev = torch.device(target_device) if target_device is not None else self.device
        out = LinearAttentionLayer(number_of_states=self.number_of_states)
        out.device = tdev
        out.dtype = self.dtype
        out.record_past = False
        out.cumulative_length_linear = torch.tensor(int(seq_len), dtype=torch.long, device=tdev)

        if layer_snap is not None:
            conv_src, rec_src = layer_snap
            conv_items = list(conv_src.items())
            rec_items = list(rec_src.items())
        else:
            conv_items = [(k, pool) for k, pool in self._conv_pools.items() if self._has_conv_state.get(k, False)]
            rec_items = [(k, pool) for k, pool in self._rec_pools.items() if self._has_rec_state.get(k, False)]

        idx_by_dev: dict[Any, Any] = {}

        def _gather_batch(pool: Any) -> Any:
            n_p = int(pool.shape[0])
            for si in idxs:
                if si < 0 or si >= n_p:
                    raise IndexError(f"slot_idx={si} out of range for state tensor of size {n_p}")
            dev = pool.device
            idx_t = idx_by_dev.get(dev)
            if idx_t is None:
                idx_t = torch.tensor(idxs, dtype=torch.long, device=dev)
                idx_by_dev[dev] = idx_t
            rows = pool.index_select(0, idx_t).detach()
            if rows.device != tdev:
                return rows.to(device=tdev, copy=True).contiguous()
            return rows.contiguous()

        for k, pool in conv_items:
            t_c = _gather_batch(pool)
            out.conv_states[k] = t_c
            out.is_conv_states_initialized[k] = True
            out.has_previous_state[k] = True
            out.conv_kernel_size[k] = self.conv_kernel_size.get(k, int(t_c.shape[-1]))
            if out.dtype is None:
                out.dtype = t_c.dtype
        for k, pool in rec_items:
            t_r = _gather_batch(pool)
            out.recurrent_states[k] = t_r
            out.is_recurrent_states_initialized[k] = True
            out.has_previous_state[k] = True
            if out.dtype is None:
                out.dtype = t_r.dtype
        return out

    def pool_ptrs(self) -> list[int]:
        ptrs: list[int] = []
        for k in sorted(self._conv_pools.keys(), key=str):
            ptrs.append(int(self._conv_pools[k].data_ptr()))
        for k in sorted(self._rec_pools.keys(), key=str):
            ptrs.append(int(self._rec_pools[k].data_ptr()))
        return ptrs

    def update_state_value(self, kind: str, val: Any) -> Any:
        """Copy single `Tensor` OR nested `tuple`/`list`/`@dataclass` state in-place into static pool slices."""
        if val is None:
            return None
        torch = _torch
        if torch is None:
            import torch  # type: ignore[import-not-found]

        is_rec = kind == "rec"
        if is_rec:
            pools = self._rec_pools
            views = self.recurrent_states
            has_flags = self._has_rec_state
            prefix = "rec"
            single_key: Any = 0
        elif kind == "conv":
            pools = self._conv_pools
            views = self.conv_states
            has_flags = self._has_conv_state
            prefix = "conv"
            single_key = 0
        elif kind == "ffn":
            pools = self._conv_pools
            views = self.conv_states
            has_flags = self._has_conv_state
            prefix = "ffn"
            single_key = 1
        else:
            raise ValueError(f"Unknown state kind={kind!r}; expected 'conv', 'ffn', or 'rec'")

        if torch.is_tensor(val):
            k = single_key
            if is_rec:
                if self._rec_schema is None:
                    self._rec_schema = _TENSOR_SCHEMA
                    self._rec_keys = (k,)
            elif kind == "conv":
                if self._conv_schema is None:
                    self._conv_schema = _TENSOR_SCHEMA
                    self._conv_keys = (k,)
            else:
                if self._ffn_schema is None:
                    self._ffn_schema = _TENSOR_SCHEMA
                    self._ffn_keys = (k,)

            if k not in pools:
                if is_rec:
                    self.lazy_initialization(recurrent_states=val, state_idx=k)
                else:
                    self.lazy_initialization(conv_states=val, state_idx=k)
            target = views.get(k)
            if target is None or int(target.shape[0]) != int(val.shape[0]):
                bsz = int(val.shape[0])
                if bsz > self._cap_b:
                    self._ensure_capacity(bsz)
                target = pools[k][:bsz]
                views[k] = target
            if val.data_ptr() != target.data_ptr():
                target.copy_(val)
            has_flags[k] = True
            self.has_previous_state[k] = True
            return target

        flat, schema = flatten_state_value(val)
        leaf_keys = tuple((prefix, *p) for p, _ in flat)
        if is_rec:
            self._rec_schema = schema
            self._rec_keys = leaf_keys
            if not flat:
                self._has_empty_rec_schema = True
                return val
        elif kind == "conv":
            self._conv_schema = schema
            self._conv_keys = leaf_keys
            if not flat:
                self._has_empty_conv_schema = True
                return val
        else:
            self._ffn_schema = schema
            self._ffn_keys = leaf_keys
            if not flat:
                self._has_empty_ffn_schema = True
                return val

        missing = [(k, t) for k, (_, t) in zip(leaf_keys, flat) if k not in pools]
        if missing:
            max_b = max(self._cap_b, max(int(t.shape[0]) for _, t in missing))
            if is_rec:
                self._alloc_missing_leaf_pools([], missing, max_b)
            else:
                self._alloc_missing_leaf_pools(missing, [], max_b)

        out_views: list[Any] = []
        for k, (_, leaf_t) in zip(leaf_keys, flat):
            target = views.get(k)
            if target is None or int(target.shape[0]) != int(leaf_t.shape[0]):
                bsz = int(leaf_t.shape[0])
                if bsz > self._cap_b:
                    self._ensure_capacity(bsz)
                target = pools[k][:bsz]
                views[k] = target
            if leaf_t.data_ptr() != target.data_ptr():
                target.copy_(leaf_t)
            has_flags[k] = True
            self.has_previous_state[k] = True
            out_views.append(target)
        return reconstruct_state_value(schema, out_views)

    def update_conv_state(
        self, conv_states: Any, state_idx: int = 0, conv_kernel_size: int | None = None, **kwargs: Any
    ) -> Any:
        torch = _torch
        if torch is None:
            import torch  # type: ignore[import-not-found]

        if not self.is_conv_states_initialized.get(state_idx, False):
            self.lazy_initialization(conv_states=conv_states, state_idx=state_idx, conv_kernel_size=conv_kernel_size)
        if state_idx == 0:
            inc = int(conv_states.shape[-1])
            self.cumulative_length_linear.add_(inc)
            self._seq_len_py += inc
        if not self._has_conv_state.get(state_idx, False):
            full_s = conv_states
            self._has_conv_state[state_idx] = True
            self.has_previous_state[state_idx] = True
            k_sz = int(self.conv_kernel_size[state_idx] or conv_states.shape[-1])
            if int(full_s.shape[-1]) < k_sz:
                full_s = torch.nn.functional.pad(full_s, (k_sz - int(full_s.shape[-1]), 0), value=0)
        else:
            full_s = torch.cat([self.conv_states[state_idx], conv_states], dim=-1)
        k_sz = int(self.conv_kernel_size[state_idx] or full_s.shape[-1])
        self.conv_states[state_idx].copy_(full_s[..., -k_sz:])
        self._has_conv_state[state_idx] = True
        self.has_previous_state[state_idx] = True
        return full_s

    def update_direct_conv_state(self, state: Any, state_idx: Any = 0) -> Any:
        """Direct in-place copy for FLA `token_shift` (`conv_state` / `ffn_state`) without sliding-window concat."""
        if state_idx == 0:
            return self.update_state_value("conv", state)
        if state_idx == 1:
            return self.update_state_value("ffn", state)
        if not self.is_conv_states_initialized.get(state_idx, False):
            self.lazy_initialization(conv_states=state, state_idx=state_idx)
        target = self.conv_states[state_idx]
        if state.data_ptr() != target.data_ptr():
            target.copy_(state)
        self._has_conv_state[state_idx] = True
        self.has_previous_state[state_idx] = True
        return target

    def update_recurrent_state(self, recurrent_states: Any, state_idx: int = 0, **kwargs: Any) -> Any:
        torch = _torch
        if torch is None:
            import torch  # type: ignore[import-not-found]

        if state_idx == 0 and not torch.is_tensor(recurrent_states) and self._rec_schema is not None:
            return self.update_state_value("rec", recurrent_states)
        if not self.is_recurrent_states_initialized.get(state_idx, False):
            self.lazy_initialization(recurrent_states=recurrent_states, state_idx=state_idx)
        last_state = recurrent_states if torch.is_tensor(recurrent_states) else recurrent_states[-1]
        target = self.recurrent_states[state_idx]
        if last_state.data_ptr() != target.data_ptr():
            target.copy_(last_state)
        self._has_rec_state[state_idx] = True
        self.has_previous_state[state_idx] = True
        return target

    def increase_count(self, state_idx: int = 0) -> None:
        if state_idx == 0:
            self.cumulative_length_linear.add_(1)
            self._seq_len_py += 1

    def get_seq_length(self) -> int:
        return int(self._seq_len_py)

    def get_max_length(self) -> int:
        return -1

    def reset_empty(self) -> None:
        """Reset active slot count & populated flags to empty while retaining capacity pools."""
        self.cumulative_length_linear.zero_()
        self._seq_len_py = 0
        self._active_b = 0
        for k in list(self._has_conv_state.keys()):
            self._has_conv_state[k] = False
        for k in list(self._has_rec_state.keys()):
            self._has_rec_state[k] = False
        for k in list(self.has_previous_state.keys()):
            self.has_previous_state[k] = False
        self._has_empty_conv_schema = False
        self._has_empty_ffn_schema = False
        self._has_empty_rec_schema = False
        self._pad_needs_zero = True

    def release(self) -> None:
        """Deterministically free all GPU conv/recurrent capacity pools (preserving lightweight `_saved_specs`)."""
        if self._conv_pools or self._rec_pools:
            self.capture_specs()
        self.cumulative_length_linear.zero_()
        self._seq_len_py = 0
        had_pools = bool(self._conv_pools or self._rec_pools)
        self._conv_pools.clear()
        self._rec_pools.clear()
        self.conv_states = dict.fromkeys(range(self.number_of_states))
        self.recurrent_states = dict.fromkeys(range(self.number_of_states))
        self.is_conv_states_initialized = dict.fromkeys(range(self.number_of_states), False)
        self.is_recurrent_states_initialized = dict.fromkeys(range(self.number_of_states), False)
        self._has_conv_state = dict.fromkeys(range(self.number_of_states), False)
        self._has_rec_state = dict.fromkeys(range(self.number_of_states), False)
        self.has_previous_state = dict.fromkeys(range(self.number_of_states), False)
        self._conv_schema = None
        self._conv_keys = ()
        self._ffn_schema = None
        self._ffn_keys = ()
        self._rec_schema = None
        self._rec_keys = ()
        self._has_empty_conv_schema = False
        self._has_empty_ffn_schema = False
        self._has_empty_rec_schema = False
        self._cap_b = 0
        self._active_b = 0
        self._bucket_b = 0
        self._bound_active_b = -1
        self._bound_bucket_b = -1
        self._pad_needs_zero = True
        if had_pools:
            self._notify_realloc()

    def reset(self) -> None:
        self.cumulative_length_linear.zero_()
        self._seq_len_py = 0
        for pool in self._conv_pools.values():
            pool.zero_()
        for pool in self._rec_pools.values():
            pool.zero_()
        for k in list(self._has_conv_state.keys()):
            self._has_conv_state[k] = False
        for k in list(self._has_rec_state.keys()):
            self._has_rec_state[k] = False
        for k in list(self.has_previous_state.keys()):
            self.has_previous_state[k] = False
        self._has_empty_conv_schema = False
        self._has_empty_ffn_schema = False
        self._has_empty_rec_schema = False
        self._active_b = 0
        self._pad_needs_zero = True


class _HybridParallelLayer(_HybridStaticRecurrentLayer):
    """Dual Paged-KV + Static-Address Recurrent layer for Parallel Hybrid blocks (e.g. Falcon-H1)."""

    is_sliding = False

    def __init__(
        self,
        cache: PagedRadixCache,
        pool_layer_idx: int,
        number_of_states: int = 1,
        *,
        on_realloc: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(cache.pool.device, number_of_states=number_of_states, on_realloc=on_realloc)
        self._paged_layer = _PagedRadixLayer(cache, pool_layer_idx)
        self.is_sliding = False
        self.is_initialized = True
        self.dtype = cache.pool.dtype

    def lazy_initialization(self, *args: Any, **kwargs: Any) -> None:
        if len(args) == 2 and not kwargs:
            self._paged_layer.lazy_initialization(*args)
            return
        super().lazy_initialization(*args, **kwargs)

    @property
    def keys(self) -> Any:
        return self._paged_layer.keys

    @property
    def values(self) -> Any:
        return self._paged_layer.values

    def update(self, key_states: Any, value_states: Any, *args: Any, **kwargs: Any) -> tuple[Any, Any]:
        return self._paged_layer.update(key_states, value_states, *args, **kwargs)

    def get_seq_length(self) -> int:
        return self._paged_layer.get_seq_length()

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        return self._paged_layer.get_mask_sizes(query_length)

    def get_max_cache_shape(self) -> int:
        return -1

    def crop(self, max_length: int) -> None:
        self._paged_layer.crop(max_length)

    def batch_select_indices(self, indices: Any) -> None:
        self._paged_layer.batch_select_indices(indices)


class _DummyEmptyCacheLayer:
    """No-op cache slot for MLP-only layers in hybrid models (e.g. Nemotron-H `-` blocks)."""

    is_sliding = False
    is_initialized = False
    keys = None
    values = None

    def get_seq_length(self) -> int:
        return 0

    def reset(self) -> None:
        return None

    def extract_hf_layer(
        self,
        slot_idx: int,
        *,
        seq_len: int = 0,
        target_device: Any | None = None,
        layer_snap: tuple[dict[Any, Any], dict[Any, Any]] | None = None,
    ) -> Any:
        _ = (slot_idx, seq_len, target_device, layer_snap)
        from transformers.cache_utils import DynamicLayer  # type: ignore[import-not-found]

        return DynamicLayer()


class RecurrentPoolMixin:
    """Single Source of Truth for recurrent pool capacity, snapshot/restore, reset, and preallocation.

    Shared by `HybridPagedRecurrentCache`/`HybridPagedRecurrentBackend` and
    `PureRecurrentStaticCache`/`PureRecurrentStaticBackend`.
    """

    def _rec_device(self) -> Any:
        pool = getattr(self, "pool", None)
        if pool is not None:
            return pool.device
        return getattr(self, "device", None)

    def _allow_low_vram_shrink(self) -> bool:
        pool = getattr(self, "pool", None)
        if pool is not None:
            return bool(getattr(pool, "allow_grow", True))
        return not bool(getattr(self, "strict_fixed_slots", False))

    def current_rec_capacity(self) -> int:
        """Return currently allocated batch-slot capacity across recurrent state pools (0 if unallocated)."""
        rec_idxs = getattr(self, "recurrent_layer_indices", ())
        layers = getattr(self, "layers", ())
        if not rec_idxs:
            return 0
        li0 = rec_idxs[0]
        if li0 >= len(layers):
            return 0
        return int(getattr(layers[li0], "_cap_b", 0) or 0)

    def recurrent_snapshot_bytes(self, cur_b: int | None = None) -> int:
        n = len(self.seq_lens) if cur_b is None else int(cur_b)  # type: ignore[attr-defined]
        rec_idxs = getattr(self, "recurrent_layer_indices", ())
        if n <= 0 or not rec_idxs:
            return 0
        return int(sum(self.layers[li].snapshot_bytes(n) for li in rec_idxs))  # type: ignore[attr-defined]

    def would_snapshot_spill_cpu(self, cur_b: int | None = None) -> tuple[bool, int]:
        """Return `(stage_cpu, snap_bytes)` using the exact VRAM headroom rule of `snapshot_recurrent`."""
        n = len(self.seq_lens) if cur_b is None else int(cur_b)  # type: ignore[attr-defined]
        snap_b = self.recurrent_snapshot_bytes(n)
        if snap_b <= 0:
            return False, 0
        stage_cpu = True
        queried = _query_cuda_effective_vram_bytes(self._rec_device())
        if queried is not None:
            eff_free_b, eff_tot_b = queried
            if n == 1 and 0 < snap_b <= 64 * 1024 * 1024 and eff_free_b >= max(256 * 1024 * 1024, snap_b * 6):
                stage_cpu = False
            elif eff_free_b >= max(4 * 1024**3, int(eff_tot_b * 0.15), int(snap_b * 3)):
                stage_cpu = False
        return stage_cpu, snap_b

    def snapshot_recurrent(self, cur_b: int | None = None) -> dict[int, tuple[dict[Any, Any], dict[Any, Any]]]:
        """Take a VRAM-aware snapshot of all recurrent & conv states for exact rollback."""
        n = len(self.seq_lens) if cur_b is None else int(cur_b)  # type: ignore[attr-defined]
        rec_idxs = self.recurrent_layer_indices  # type: ignore[attr-defined]
        layers = self.layers  # type: ignore[attr-defined]
        stage_cpu, _snap_b = self.would_snapshot_spill_cpu(n)
        if stage_cpu and _snap_b > 0:
            from celeris.memory import get_memory_arena

            get_memory_arena().reclaim_for(_snap_b)
        if n == 1 and not stage_cpu:
            buf = self._b1_rec_snap_buf  # type: ignore[attr-defined]
            if buf is not None:
                valid = True
                for li in rec_idxs:
                    pair = buf.get(li)
                    lyr = layers[li]
                    if (
                        pair is None
                        or set(pair[0].keys()) != set(lyr._conv_pools.keys())
                        or set(pair[1].keys()) != set(lyr._rec_pools.keys())
                    ):
                        valid = False
                        break
                if valid:
                    for li in rec_idxs:
                        lyr = layers[li]
                        cs_b, rs_b = buf[li]
                        for k, pool in lyr._conv_pools.items():
                            cs_b[k].copy_(pool[:1])
                        for k, pool in lyr._rec_pools.items():
                            rs_b[k].copy_(pool[:1])
                    return buf
            fresh = {li: layers[li].snapshot_real(1, stage_cpu=False) for li in rec_idxs}
            self._b1_rec_snap_buf = fresh  # type: ignore[attr-defined]
            return fresh
        return {li: layers[li].snapshot_real(n, stage_cpu=stage_cpu) for li in rec_idxs}

    def snapshot_recurrent_states(
        self,
        *,
        target_device: Any | None = None,
        slot_indices: Sequence[int] | None = None,
        out: RecurrentStateSnapshot | None = None,
        pin_memory: bool | None = None,
        non_blocking: bool = False,
    ) -> RecurrentStateSnapshot:
        """Capture an immutable O(1) snapshot of recurrent & conv states ONLY (ZERO FullAttn KV copy).

        Pass `out=prev_snap` to reuse buffers in-place across decode steps (zero per-step allocation)
        for ping-pong 1-step rollback rings. Pass `slot_indices=range(old_b, new_b)` on refill to
        snapshot only newly spliced rows and append via `cur_snap.concat(new_snap)`.

        Performance modes:
          - `target_device=None` or `"auto"`: keeps the snapshot resident on GPU (HBM copy ~1-5 ms)
            when VRAM headroom suffices (or when reusing an existing GPU `out` buffer at 0 extra VRAM),
            and automatically falls back to pinned Host RAM when VRAM is tight.
          - `pin_memory=None` (default): automatically pins CPU snapshot buffers on CUDA hosts (2-3x
            faster PCIe D2H DMA, with safe fallback to pageable RAM if OS pin limit is reached).
          - `non_blocking=True`: issues stream-ordered async copies on the current CUDA stream (strictly
            ordered before subsequent decode kernels) and records a CUDA Event; call `snap.sync()`
            (automatically invoked by `extract_slot_cache`/`extract_batch_cache`/`clone`/`select`/`concat`)
            before reading CPU buffers.
        """
        torch = _torch
        if torch is None:
            import torch  # type: ignore[import-not-found]

        seq_lens_all: list[int] = list(getattr(self, "seq_lens", ()))
        n_total = len(seq_lens_all)
        rec_idxs: tuple[int, ...] = tuple(getattr(self, "recurrent_layer_indices", ()))
        layers = getattr(self, "layers", ())

        idx_list: list[int] | None = None
        if slot_indices is None:
            n_out = n_total
            seq_lens_out = list(seq_lens_all)
            contig_start = 0
            is_contig = True
        else:
            idx_list = (
                [int(x) for x in slot_indices.tolist()]
                if hasattr(slot_indices, "tolist")
                else [int(x) for x in slot_indices]
            )
            for i in idx_list:
                if i < 0 or i >= n_total:
                    raise IndexError(f"slot_index={i} out of range for cache with {n_total} active slots")
            n_out = len(idx_list)
            seq_lens_out = [int(seq_lens_all[i]) for i in idx_list]
            is_contig = bool(idx_list) and all(idx_list[j] == idx_list[0] + j for j in range(1, n_out))
            contig_start = idx_list[0] if is_contig else 0

        is_auto_dev = target_device is None or (isinstance(target_device, str) and target_device.strip().lower() == "auto")
        if not is_auto_dev:
            tdev = torch.device(target_device)
        else:
            # Reusing an already-allocated GPU `out` buffer costs 0 extra VRAM — keep it on GPU!
            if out is not None and out.n_slots == n_out and str(out.device).startswith("cuda"):
                tdev = torch.device(out.device)
            else:
                stage_cpu, _ = self.would_snapshot_spill_cpu(n_out)
                rec_dev = self._rec_device()
                tdev = torch.device("cpu") if (stage_cpu or rec_dev is None) else torch.device(rec_dev)
        tdev_str = str(tdev)

        if n_out <= 0 or not rec_idxs:
            if out is not None and out.n_slots == n_out and out.device == tdev_str and not out.layer_states:
                out.seq_lens = seq_lens_out
                out._copy_event = None
                return out
            return RecurrentStateSnapshot(
                layer_states={},
                seq_lens=seq_lens_out,
                n_slots=n_out,
                device=tdev_str,
            )

        idx_by_dev: dict[Any, Any] = {}

        def _row_view(pool: Any) -> Any:
            if is_contig:
                return pool[contig_start : contig_start + n_out].detach()
            dev = pool.device
            idx_t = idx_by_dev.get(dev)
            if idx_t is None:
                idx_t = torch.tensor(idx_list, dtype=torch.long, device=dev)
                idx_by_dev[dev] = idx_t
            return pool.index_select(0, idx_t).detach()

        active_spec: list[tuple[int, list[tuple[Any, Any]], list[tuple[Any, Any]]]] = []
        for li in rec_idxs:
            lyr = layers[li]
            c_pairs = [(k, pool) for k, pool in lyr._conv_pools.items() if lyr._has_conv_state.get(k, False)]
            r_pairs = [(k, pool) for k, pool in lyr._rec_pools.items() if lyr._has_rec_state.get(k, False)]
            active_spec.append((li, c_pairs, r_pairs))

        can_reuse = (
            out is not None
            and out.n_slots == n_out
            and out.device == tdev_str
            and len(out.layer_states) == len(active_spec)
        )
        if can_reuse and out is not None:
            for li, c_pairs, r_pairs in active_spec:
                pair = out.layer_states.get(li)
                if pair is None:
                    can_reuse = False
                    break
                out_cs, out_rs = pair
                if len(out_cs) != len(c_pairs) or len(out_rs) != len(r_pairs):
                    can_reuse = False
                    break
                for k, pool in c_pairs:
                    dst = out_cs.get(k)
                    if (
                        dst is None
                        or tuple(dst.shape) != (n_out, *pool.shape[1:])
                        or dst.dtype != pool.dtype
                        or dst.device != tdev
                    ):
                        can_reuse = False
                        break
                if not can_reuse:
                    break
                for k, pool in r_pairs:
                    dst = out_rs.get(k)
                    if (
                        dst is None
                        or tuple(dst.shape) != (n_out, *pool.shape[1:])
                        or dst.dtype != pool.dtype
                        or dst.device != tdev
                    ):
                        can_reuse = False
                        break
                if not can_reuse:
                    break

        want_nb = bool(non_blocking and torch.cuda.is_available())
        if can_reuse and out is not None:
            did_async = False
            for li, c_pairs, r_pairs in active_spec:
                out_cs, out_rs = out.layer_states[li]
                for k, pool in c_pairs:
                    dst = out_cs[k]
                    nb = bool(want_nb and (dst.device.type == "cuda" or bool(dst.is_pinned())))
                    dst.copy_(_row_view(pool), non_blocking=nb)
                    if nb:
                        did_async = True
                for k, pool in r_pairs:
                    dst = out_rs[k]
                    nb = bool(want_nb and (dst.device.type == "cuda" or bool(dst.is_pinned())))
                    dst.copy_(_row_view(pool), non_blocking=nb)
                    if nb:
                        did_async = True
            out.seq_lens = seq_lens_out
            if did_async:
                ev = torch.cuda.Event()
                ev.record()
                out._copy_event = ev
            else:
                out._copy_event = None
            return out

        # Default pin_memory=None -> True on Linux CUDA (2-3x faster DMA + async safe);
        # False on Windows WDDM to avoid locking non-pageable host RAM on desktop/laptop GPUs.
        want_pin = (not sys.platform.startswith("win")) if (pin_memory is None) else bool(pin_memory)
        use_pin = bool(want_pin and tdev.type == "cpu" and torch.cuda.is_available())
        new_layers: dict[int, tuple[dict[Any, Any], dict[Any, Any]]] = {}
        did_async_new = False

        def _alloc_copy(src: Any) -> Any:
            nonlocal use_pin, did_async_new
            if use_pin:
                try:
                    buf = torch.empty(tuple(src.shape), dtype=src.dtype, device="cpu", pin_memory=True)
                    buf.copy_(src, non_blocking=want_nb)
                    if want_nb:
                        did_async_new = True
                    return buf
                except RuntimeError:
                    use_pin = False
            if tdev.type == "cuda" and src.device == tdev:
                buf = torch.empty(tuple(src.shape), dtype=src.dtype, device=tdev)
                buf.copy_(src, non_blocking=want_nb)
                if want_nb:
                    did_async_new = True
                return buf
            if src.device != tdev:
                return src.to(device=tdev, copy=True).contiguous()
            return src.clone().contiguous()

        for li, c_pairs, r_pairs in active_spec:
            cs_out = {k: _alloc_copy(_row_view(pool)) for k, pool in c_pairs}
            rs_out = {k: _alloc_copy(_row_view(pool)) for k, pool in r_pairs}
            new_layers[li] = (cs_out, rs_out)

        ev_new = None
        if did_async_new:
            ev_new = torch.cuda.Event()
            ev_new.record()
        return RecurrentStateSnapshot(
            layer_states=new_layers,
            seq_lens=seq_lens_out,
            n_slots=n_out,
            device=tdev_str,
            _copy_event=ev_new,
        )

    def restore_recurrent_inplace(self, rec_snap: dict[int, tuple[dict[Any, Any], dict[Any, Any]]] | None) -> None:
        if not rec_snap:
            return
        layers = self.layers  # type: ignore[attr-defined]
        for li, l_snap in rec_snap.items():
            layers[li].restore_real_inplace(l_snap)

    def shrink_rec_capacity(self, new_cap: int) -> bool:
        """Atomically shrink preallocated GPU recurrent/conv pool rows across ALL recurrent layers.

        Guarantees zero cross-layer tearing (`0..k-1` vs `k..L-1`) if an OOM occurs mid-loop:
          - Active (`len(seq_lens) > 0`): stages every layer's replacement pools before swapping any layer;
            on OOM discards staged buffers and leaves all layers untouched at their original capacity.
          - Idle (`len(seq_lens) == 0`): captures specs, frees all old pools across all layers BEFORE
            allocating smaller `eff_cap` pools to avoid 2x VRAM peak; on OOM leaves all layers uniformly
            released (`_cap_b == 0`) with specs preserved for future `ensure_rec_capacity()`.
        """
        cur_b = len(self.seq_lens)  # type: ignore[attr-defined]
        eff_cap = max(1, cur_b, int(new_cap))
        rec_idxs = getattr(self, "recurrent_layer_indices", ())
        layers = getattr(self, "layers", ())
        rec_layers = [layers[li] for li in rec_idxs if li < len(layers)]
        if not rec_layers:
            return False
        needs_shrink = any(
            int(lyr._cap_b) > eff_cap and (lyr._conv_pools or lyr._rec_pools) for lyr in rec_layers
        )
        if not needs_shrink:
            return False

        dev = self._rec_device()
        is_cuda = getattr(dev, "type", str(dev)).lower().startswith("cuda")

        if cur_b > 0:
            staged: list[tuple[_HybridStaticRecurrentLayer, tuple[int, dict[Any, Any], dict[Any, Any]] | None]] = []
            try:
                for lyr in rec_layers:
                    staged.append((lyr, lyr.prepare_shrink_capacity(eff_cap)))
            except BaseException:
                staged.clear()
                if is_cuda and _torch is not None and _torch.cuda.is_available():
                    try:
                        _torch.cuda.empty_cache()
                    except Exception:
                        pass
                return False
            any_committed = False
            for lyr, st in staged:
                if st is not None:
                    lyr.commit_pool_replacement(st[0], st[1], st[2])
                    any_committed = True
            if any_committed:
                self._b1_rec_snap_buf = None  # type: ignore[attr-defined]
                self.version += 1  # type: ignore[attr-defined]
            return any_committed

        # Idle shrink: free old pools BEFORE allocating smaller replacements so tight VRAM never spikes 2x!
        torch = _torch
        if torch is None:
            import torch  # type: ignore[import-not-found]
        layer_specs = [(lyr, lyr.capture_specs()) for lyr in rec_layers]
        for lyr in rec_layers:
            lyr.release()
        if is_cuda and torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
        staged_idle: list[tuple[_HybridStaticRecurrentLayer, dict[Any, Any], dict[Any, Any], dict[str, Any]]] = []
        try:
            for lyr, sp in layer_specs:
                if sp is None:
                    continue
                conv_specs, rec_specs, schemas = sp
                if not conv_specs and not rec_specs:
                    continue
                nc = {k: torch.zeros((eff_cap, *st), dtype=dt, device=lyr.device) for k, (st, dt) in conv_specs.items()}
                nr = {k: torch.zeros((eff_cap, *st), dtype=dt, device=lyr.device) for k, (st, dt) in rec_specs.items()}
                staged_idle.append((lyr, nc, nr, schemas))
        except BaseException:
            staged_idle.clear()
            if is_cuda and torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
            # All layers remain uniformly released (`_cap_b == 0`) with `_saved_specs` intact — zero tearing!
            self._b1_rec_snap_buf = None  # type: ignore[attr-defined]
            self.version += 1  # type: ignore[attr-defined]
            return False
        for lyr, nc, nr, schemas in staged_idle:
            lyr.commit_pool_replacement(eff_cap, nc, nr, schemas=schemas)
        self._b1_rec_snap_buf = None  # type: ignore[attr-defined]
        self.version += 1  # type: ignore[attr-defined]
        return bool(staged_idle)

    def ensure_rec_capacity(self, target_cap: int, *, safety_frac: float = 0.88) -> bool:
        """Symmetrically restore/grow recurrent pool capacity when idle (`len(seq_lens) == 0`).

        Allows `PoolCapacityController` to cleanly recover pool capacity across `.generate()` calls
        after an earlier OOM shrink without tearing layers if headroom is insufficient.
        """
        if len(self.seq_lens) != 0:  # type: ignore[attr-defined]
            return False
        tgt = max(1, int(target_cap))
        rec_idxs = getattr(self, "recurrent_layer_indices", ())
        layers = getattr(self, "layers", ())
        rec_layers = [layers[li] for li in rec_idxs if li < len(layers)]
        if not rec_layers:
            return False

        layer_specs = [(lyr, lyr.capture_specs()) for lyr in rec_layers]
        has_any_spec = any(sp is not None and (sp[0] or sp[1]) for _, sp in layer_specs)
        if not has_any_spec:
            return False

        all_sufficient = all(
            (sp is None or (not sp[0] and not sp[1]) or int(lyr._cap_b) >= tgt)
            for lyr, sp in layer_specs
        )
        if all_sufficient:
            return True

        total_new_bytes = 0
        total_old_bytes = 0
        for lyr, sp in layer_specs:
            if sp is None:
                continue
            conv_specs, rec_specs, _schemas = sp
            total_new_bytes += _spec_bytes(conv_specs, rec_specs, tgt)
            if lyr._conv_pools or lyr._rec_pools:
                total_old_bytes += _spec_bytes(conv_specs, rec_specs, int(lyr._cap_b))

        dev = self._rec_device()
        is_cuda = getattr(dev, "type", str(dev)).lower().startswith("cuda")
        stage_before_free = True
        if is_cuda:
            from celeris.token_budget import TokenBudgetBatcher

            queried = TokenBudgetBatcher._query_cuda_vram(dev)
            if queried is not None:
                avail_gib, _tot_gib = queried
                avail_bytes = int(max(0.0, avail_gib) * (1024 ** 3))
                if total_new_bytes > int((avail_bytes + total_old_bytes) * float(safety_frac)):
                    return False
                if total_old_bytes > 0 and total_new_bytes > int(avail_bytes * float(safety_frac)):
                    stage_before_free = False

        torch = _torch
        if torch is None:
            import torch  # type: ignore[import-not-found]

        if not stage_before_free:
            for lyr in rec_layers:
                lyr.release()
            if is_cuda and torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass

        staged: list[tuple[_HybridStaticRecurrentLayer, dict[Any, Any], dict[Any, Any], dict[str, Any]]] = []
        try:
            for lyr, sp in layer_specs:
                if sp is None:
                    continue
                conv_specs, rec_specs, schemas = sp
                if not conv_specs and not rec_specs:
                    continue
                nc = {k: torch.zeros((tgt, *st), dtype=dt, device=lyr.device) for k, (st, dt) in conv_specs.items()}
                nr = {k: torch.zeros((tgt, *st), dtype=dt, device=lyr.device) for k, (st, dt) in rec_specs.items()}
                staged.append((lyr, nc, nr, schemas))
        except BaseException:
            staged.clear()
            if is_cuda and torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
            return False

        for lyr, nc, nr, schemas in staged:
            lyr.commit_pool_replacement(tgt, nc, nr, schemas=schemas)
        self._b1_rec_snap_buf = None  # type: ignore[attr-defined]
        self.version += 1  # type: ignore[attr-defined]
        return True

    def reset_empty(self, *, shrink_if_low_vram: bool = False) -> None:
        parent_reset = getattr(super(), "reset_empty", None)
        if callable(parent_reset):
            parent_reset()
        should_shrink = False
        if shrink_if_low_vram and self._allow_low_vram_shrink() and self.current_rec_capacity() > 4:
            queried = _query_cuda_effective_vram_bytes(self._rec_device())
            if queried is not None:
                eff_free_b, eff_tot_b = queried
                if eff_free_b < max(1536 * 1024 * 1024, int(eff_tot_b * 0.10)):
                    should_shrink = True
        layers = getattr(self, "layers", ())
        for li in getattr(self, "recurrent_layer_indices", ()):
            if li < len(layers):
                if should_shrink:
                    layers[li].release()
                else:
                    layers[li].reset_empty()

    def extra_graph_ptrs(self) -> tuple[int, ...]:
        ptrs: list[int] = []
        layers = getattr(self, "layers", ())
        for li in getattr(self, "recurrent_layer_indices", ()):
            if li < len(layers):
                ptrs.extend(layers[li].pool_ptrs())
        return tuple(ptrs)

    def _create_empty_cache(self) -> Any:
        raise NotImplementedError

    def preallocate_empty_cache(
        self,
        rec_state_specs: dict[int, Any],
        *,
        cap_b: int | None = None,
    ) -> Any | None:
        """vLLM-style `t=0` eager allocation of all recurrent/conv static pools before first decode."""
        eff_cap = (
            int(cap_b)
            if (cap_b is not None and int(cap_b) > 0)
            else int(getattr(self, "preallocate_rec_slots", 0))
        )
        rec_idxs = getattr(self, "recurrent_layer_indices", ())
        if eff_cap <= 0 or not rec_state_specs or not rec_idxs:
            return None
        cache = self._create_empty_cache()
        try:
            any_pre = False
            for li in rec_idxs:
                spec = rec_state_specs.get(li)
                if spec is None:
                    continue
                if len(spec) >= 3:
                    conv_specs, rec_specs, schemas = spec[0], spec[1], spec[2]
                else:
                    conv_specs, rec_specs = spec[0], spec[1]
                    schemas = None
                if conv_specs or rec_specs:
                    cache.layers[li].preallocate_from_spec(eff_cap, conv_specs, rec_specs, schemas=schemas)
                    any_pre = True
            if not any_pre:
                cache.release_all()
                return None
            return cache
        except BaseException:
            cache.release_all()
            return None


__all__ = [
    "RecurrentPoolMixin",
    "RecurrentStateSnapshot",
    "_DummyEmptyCacheLayer",
    "_HybridParallelLayer",
    "_HybridStaticRecurrentLayer",
    "_LinearLayerBase",
    "_query_cuda_effective_vram_bytes",
]
