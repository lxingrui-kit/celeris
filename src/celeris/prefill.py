"""Chunked Prefill (Universal Batched LLM/Hybrid/M-RoPE + Radix/Hybrid Prefix Cache) & Async Prefetch Pipeline.

1. `ChunkedPrefillRunner`:
   - Streams embeddings per chunk (`emb_layer(input_ids[:, cur:end])`) to avoid full-sequence `[B, S, D]` spikes.
   - `prefill_batch()` supports ALL architectures:
     * Standard dense LLMs (including `PagedRadixBackend` batched uncached prefill + direct pool scatter + Radix insert).
     * Text-only 3D M-RoPE models (e.g. Qwen3.5).
     * Variable-length Hybrid models (Qwen3.5, OLMo-Hybrid with `conv1d.bias`, Granite-4.0-h, Mamba2) via
       **Zero-Pad Staircase Batched Prefill** (`pad_left == 0` for every item, 100% bit-exact, capped depth <= 8).
     * Automatic shared-prefix detection (`HybridPrefixCache.auto_detect_shared_prefixes`) + prefill-once +
       batched staircase suffix prefill.
2. `AsyncPrefillPipeline`: overlaps CPU tokenization/image patching and CUDA `copy_stream` H2D staging
   with active GPU decode, calling `record_stream(cur_stream)` on all returned CUDA tensors to prevent UAF.
"""
from __future__ import annotations

from collections import OrderedDict, deque
from concurrent.futures import Future, ThreadPoolExecutor
import copy
from dataclasses import dataclass
import importlib.util
from typing import Any, Callable, Iterable, Iterator, Sequence

from celeris.kv_utils import extract_kv_pairs, has_recurrent_layers
from celeris.model_adapter import CausalLMAdapter, auto_model_adapter
from celeris.paged_radix import HybridPagedRecurrentBackend, PagedRadixBackend, PagedRadixCache, PrefixToken
from celeris.strict_guard import celeris_engine_scope, install_strict_guards

# Keyed by `id(importlib.util.find_spec)` so hot paths are O(1) while test monkeypatches refresh cleanly.
_HAS_FLA_CACHE: tuple[int, bool] | None = None
_GUARDS_INSTALLED_ONCE: bool = False


def _has_fla() -> bool:
    global _HAS_FLA_CACHE
    fn = importlib.util.find_spec
    fn_id = id(fn)
    if _HAS_FLA_CACHE is not None and _HAS_FLA_CACHE[0] == fn_id:
        return _HAS_FLA_CACHE[1]
    try:
        ok = fn("fla") is not None
    except Exception:
        ok = False
    _HAS_FLA_CACHE = (fn_id, ok)
    return ok


def _ensure_guards_once() -> None:
    global _GUARDS_INSTALLED_ONCE
    if not _GUARDS_INSTALLED_ONCE:
        install_strict_guards()
        _GUARDS_INSTALLED_ONCE = True


def _is_fla_cache_obj(cache: Any) -> bool:
    if cache is None:
        return False
    cls_mod = str(type(cache).__module__ or "")
    if cls_mod.startswith("fla."):
        return True
    layers = getattr(cache, "layers", None)
    if layers and isinstance(getattr(layers[0], "state", None), dict):
        return True
    return False


def _make_empty_like_cache(cache: Any) -> Any:
    if _is_fla_cache_obj(cache):
        return type(cache)()
    from transformers.cache_utils import DynamicCache  # type: ignore[import-not-found]

    return DynamicCache()


def _hybrid_cache_nbytes(cache: Any) -> int:
    """Estimate total tensor bytes stored inside a `B=1` hybrid DynamicCache or FLA Cache."""
    if cache is None:
        return 0
    import torch  # type: ignore[import-not-found]

    tot = 0
    for lyr in getattr(cache, "layers", ()):
        for attr in ("keys", "values"):
            t = getattr(lyr, attr, None)
            if torch.is_tensor(t):
                tot += int(t.numel()) * int(t.element_size())
        for d_attr in ("conv_states", "recurrent_states"):
            st_d = getattr(lyr, d_attr, None)
            if isinstance(st_d, dict):
                for v in st_d.values():
                    if torch.is_tensor(v):
                        tot += int(v.numel()) * int(v.element_size())
        st = getattr(lyr, "state", None)
        if isinstance(st, dict):
            for v in st.values():
                if torch.is_tensor(v):
                    tot += int(v.numel()) * int(v.element_size())
                elif isinstance(v, (tuple, list)):
                    for item in v:
                        if torch.is_tensor(item):
                            tot += int(item.numel()) * int(item.element_size())
    return tot


def _clone_hybrid_cache(cache: Any, *, device: Any | None = None, pin_memory: bool = False) -> Any:
    """Deep-clone a `B=1` hybrid DynamicCache or FLA Cache (single-copy direct device transfer + optional pin_memory)."""
    if cache is None:
        return None
    import torch  # type: ignore[import-not-found]

    out = _make_empty_like_cache(cache)
    new_layers: list[Any] = []
    target_dev = torch.device(device) if device is not None else None
    use_pin = bool(pin_memory) and target_dev is not None and target_dev.type == "cpu" and torch.cuda.is_available()

    def _copy_t(t: Any) -> Any:
        td = t.detach()
        if target_dev is None:
            return td.clone()
        if td.device == target_dev:
            res = td.clone()
        elif use_pin:
            res = torch.empty(td.shape, dtype=td.dtype, device="cpu", pin_memory=True)
            res.copy_(td, non_blocking=False)
            return res
        else:
            res = td.to(device=target_dev, copy=True, non_blocking=(td.is_pinned() and target_dev.type == "cuda"))
        return res

    for lyr in getattr(cache, "layers", ()):
        cl = copy.copy(lyr)
        if target_dev is not None and getattr(cl, "device", None) is not None:
            cl.device = target_dev
        for attr in ("keys", "values"):
            t = getattr(lyr, attr, None)
            if torch.is_tensor(t):
                setattr(cl, attr, _copy_t(t))
        for d_attr in ("conv_states", "recurrent_states"):
            st_d = getattr(lyr, d_attr, None)
            if isinstance(st_d, dict):
                setattr(
                    cl,
                    d_attr,
                    {k: (_copy_t(v) if torch.is_tensor(v) else v) for k, v in st_d.items()},
                )
        st = getattr(lyr, "state", None)
        if isinstance(st, dict):
            cl.state = {
                k: (
                    _copy_t(v)
                    if torch.is_tensor(v)
                    else (tuple(_copy_t(x) if torch.is_tensor(x) else x for x in v) if isinstance(v, tuple) else v)
                )
                for k, v in st.items()
            }
        for b_attr in (
            "is_conv_states_initialized",
            "is_recurrent_states_initialized",
            "has_previous_state",
            "conv_kernel_size",
        ):
            v = getattr(lyr, b_attr, None)
            if isinstance(v, dict):
                setattr(cl, b_attr, dict(v))
        cl_lin = getattr(lyr, "cumulative_length_linear", None)
        if torch.is_tensor(cl_lin):
            cl.cumulative_length_linear = _copy_t(cl_lin)
        new_layers.append(cl)
    out.layers = new_layers
    if hasattr(out, "layer_class_to_replicate") and not _is_fla_cache_obj(cache):
        out.layer_class_to_replicate = None
    return out


def _expand_hybrid_cache(cache_b1: Any, bsz: int, *, device: Any | None = None) -> Any:
    """Expand a `B=1` hybrid DynamicCache or FLA Cache into a fresh contiguous `B=bsz` batch Cache."""
    if cache_b1 is None:
        return None
    if int(bsz) <= 1:
        return _clone_hybrid_cache(cache_b1, device=device)
    import torch  # type: ignore[import-not-found]

    b = int(bsz)
    out = _make_empty_like_cache(cache_b1)
    new_layers: list[Any] = []
    target_dev = torch.device(device) if device is not None else None

    def _rep(t: Any) -> Any:
        td = t.detach()
        if target_dev is not None and td.device != target_dev:
            td = td.to(target_dev, non_blocking=(td.is_pinned() and target_dev.type == "cuda"))
        return td.expand(b, *td.shape[1:]).clone().contiguous()

    for lyr in getattr(cache_b1, "layers", ()):
        cl = copy.copy(lyr)
        if target_dev is not None and getattr(cl, "device", None) is not None:
            cl.device = target_dev
        for attr in ("keys", "values"):
            t = getattr(lyr, attr, None)
            if torch.is_tensor(t) and t.numel() > 0:
                setattr(cl, attr, _rep(t))
        for d_attr in ("conv_states", "recurrent_states"):
            st_d = getattr(lyr, d_attr, None)
            if isinstance(st_d, dict):
                setattr(
                    cl,
                    d_attr,
                    {k: (_rep(v) if torch.is_tensor(v) else v) for k, v in st_d.items()},
                )
        st = getattr(lyr, "state", None)
        if isinstance(st, dict):
            cl.state = {
                k: (
                    _rep(v)
                    if (torch.is_tensor(v) and v.numel() > 0)
                    else (tuple(_rep(x) if (torch.is_tensor(x) and x.numel() > 0) else x for x in v) if isinstance(v, tuple) else v)
                )
                for k, v in st.items()
            }
        for b_attr in (
            "is_conv_states_initialized",
            "is_recurrent_states_initialized",
            "has_previous_state",
            "conv_kernel_size",
        ):
            v = getattr(lyr, b_attr, None)
            if isinstance(v, dict):
                setattr(cl, b_attr, dict(v))
        cl_lin = getattr(lyr, "cumulative_length_linear", None)
        if torch.is_tensor(cl_lin):
            cl.cumulative_length_linear = (
                cl_lin.detach().clone().to(target_dev) if target_dev is not None else cl_lin.detach().clone()
            )
        new_layers.append(cl)
    out.layers = new_layers
    if hasattr(out, "layer_class_to_replicate") and not _is_fla_cache_obj(cache_b1):
        out.layer_class_to_replicate = None
    return out


def _compact_hybrid_cache(cache: Any, keep_rows: Sequence[int]) -> Any:
    """Select batch rows `keep_rows` from an active hybrid/dense DynamicCache or FLA Cache into a compact batch cache."""
    if cache is None:
        return None
    import torch  # type: ignore[import-not-found]

    rows = [int(r) for r in keep_rows]
    if len(rows) == 1:
        return _slice_hybrid_cache_item(cache, rows[0], pad_left=0)

    out = _make_empty_like_cache(cache)
    new_layers: list[Any] = []
    idx_by_dev: dict[Any, Any] = {}

    def _sel(t: Any) -> Any:
        dev = t.device
        idx_t = idx_by_dev.get(dev)
        if idx_t is None:
            idx_t = torch.tensor(rows, dtype=torch.long, device=dev)
            idx_by_dev[dev] = idx_t
        return t.index_select(0, idx_t).detach().contiguous()

    for lyr in getattr(cache, "layers", ()):
        cl = copy.copy(lyr)
        for attr in ("keys", "values"):
            t = getattr(lyr, attr, None)
            if torch.is_tensor(t) and t.numel() > 0:
                setattr(cl, attr, _sel(t))
        for d_attr in ("conv_states", "recurrent_states"):
            st_d = getattr(lyr, d_attr, None)
            if isinstance(st_d, dict):
                setattr(
                    cl,
                    d_attr,
                    {k: (_sel(v) if torch.is_tensor(v) else v) for k, v in st_d.items()},
                )
        st = getattr(lyr, "state", None)
        if isinstance(st, dict):
            cl.state = {
                k: (
                    _sel(v)
                    if (torch.is_tensor(v) and v.numel() > 0)
                    else (tuple(_sel(x) if (torch.is_tensor(x) and x.numel() > 0) else x for x in v) if isinstance(v, tuple) else v)
                )
                for k, v in st.items()
            }
        for b_attr in (
            "is_conv_states_initialized",
            "is_recurrent_states_initialized",
            "has_previous_state",
            "conv_kernel_size",
        ):
            v = getattr(lyr, b_attr, None)
            if isinstance(v, dict):
                setattr(cl, b_attr, dict(v))
        cl_lin = getattr(lyr, "cumulative_length_linear", None)
        if torch.is_tensor(cl_lin):
            cl.cumulative_length_linear = cl_lin.detach().clone()
        new_layers.append(cl)
    out.layers = new_layers
    if hasattr(out, "layer_class_to_replicate") and not _is_fla_cache_obj(cache):
        out.layer_class_to_replicate = None
    return out


def _slice_hybrid_cache_item(cache: Any, row_idx: int, *, pad_left: int = 0) -> Any:
    """Extract a single `B=1` hybrid DynamicCache or FLA Cache from batch row `row_idx`, stripping `pad_left` FullAttn cols."""
    if cache is None:
        return None
    import torch  # type: ignore[import-not-found]

    out = _make_empty_like_cache(cache)
    new_layers: list[Any] = []
    ri = int(row_idx)
    pl = max(0, int(pad_left))
    for lyr in getattr(cache, "layers", ()):
        cl = copy.copy(lyr)
        for attr in ("keys", "values"):
            t = getattr(lyr, attr, None)
            if torch.is_tensor(t) and t.numel() > 0:
                sl = t[ri : ri + 1, :, pl:, :].detach().contiguous()
                setattr(cl, attr, sl)
        for d_attr in ("conv_states", "recurrent_states"):
            st_d = getattr(lyr, d_attr, None)
            if isinstance(st_d, dict):
                setattr(
                    cl,
                    d_attr,
                    {
                        k: (v[ri : ri + 1].detach().contiguous() if torch.is_tensor(v) else v)
                        for k, v in st_d.items()
                    },
                )
        st = getattr(lyr, "state", None)
        if isinstance(st, dict):
            cl.state = {
                k: (
                    v[ri : ri + 1].detach().contiguous()
                    if (torch.is_tensor(v) and v.numel() > 0)
                    else (
                        tuple(
                            x[ri : ri + 1, :, pl:, :].detach().contiguous()
                            if (torch.is_tensor(x) and x.ndim >= 4 and x.numel() > 0)
                            else (x[ri : ri + 1].detach().contiguous() if (torch.is_tensor(x) and x.numel() > 0) else x)
                            for x in v
                        )
                        if isinstance(v, tuple)
                        else v
                    )
                )
                for k, v in st.items()
            }
        for b_attr in (
            "is_conv_states_initialized",
            "is_recurrent_states_initialized",
            "has_previous_state",
            "conv_kernel_size",
        ):
            v = getattr(lyr, b_attr, None)
            if isinstance(v, dict):
                setattr(cl, b_attr, dict(v))
        cl_lin = getattr(lyr, "cumulative_length_linear", None)
        if torch.is_tensor(cl_lin):
            cl.cumulative_length_linear = cl_lin.detach().clone()
        new_layers.append(cl)
    out.layers = new_layers
    if hasattr(out, "layer_class_to_replicate") and not _is_fla_cache_obj(cache):
        out.layer_class_to_replicate = None
    return out


def _prefix_fp(seq: Sequence[int], kl: int) -> tuple[int, int, int]:
    """O(1) 3-point sentinel fingerprint avoiding full prefix tuple slicing on cache misses."""
    return (int(seq[0]), int(seq[kl >> 1]), int(seq[kl - 1]))


class HybridPrefixCache:
    """Fast length-bucketed LRU prefix snapshot cache for hybrid recurrent + FullAttn models.

    Stores `(conv_states, recurrent_states, FullAttn KV)` snapshots keyed by exact prefix token
    tuples (offloaded to CPU by default to keep GPU VRAM free), with O(1) length-bucketed
    fingerprint lookup and automatic batch shared-prefix discovery (`auto_detect_shared_prefixes`).
    """

    def __init__(self, *, max_entries: int = 16, offload_cpu: bool | str = True, max_gpu_mb: float = 256.0) -> None:
        self.max_entries = max(1, int(max_entries))
        self.offload_cpu: bool | str = offload_cpu if isinstance(offload_cpu, str) else bool(offload_cpu)
        self.max_gpu_bytes = max(0, int(float(max_gpu_mb) * (1024.0 ** 2)))
        self._entries: "OrderedDict[tuple[int, ...], Any]" = OrderedDict()
        self._entry_gpu_bytes: dict[tuple[int, ...], int] = {}
        self._total_gpu_bytes: int = 0
        self._len_fp_index: dict[int, dict[tuple[int, int, int], set[tuple[int, ...]]]] = {}
        self._sorted_lens: list[int] = []
        self.hits: int = 0
        self.misses: int = 0

    def _index_add(self, key: tuple[int, ...]) -> None:
        kl = len(key)
        fp = _prefix_fp(key, kl)
        fp_map = self._len_fp_index.get(kl)
        if fp_map is None:
            fp_map = {}
            self._len_fp_index[kl] = fp_map
            self._sorted_lens = sorted(self._len_fp_index.keys(), reverse=True)
        bucket = fp_map.get(fp)
        if bucket is None:
            bucket = set()
            fp_map[fp] = bucket
        bucket.add(key)

    def _index_remove(self, key: tuple[int, ...]) -> None:
        kl = len(key)
        fp_map = self._len_fp_index.get(kl)
        if fp_map is None:
            return
        fp = _prefix_fp(key, kl)
        bucket = fp_map.get(fp)
        if bucket is not None:
            bucket.discard(key)
            if not bucket:
                fp_map.pop(fp, None)
        if not fp_map:
            self._len_fp_index.pop(kl, None)
            self._sorted_lens = sorted(self._len_fp_index.keys(), reverse=True)

    def match_key(self, token_ids: Sequence[int]) -> tuple[int, tuple[int, ...] | None]:
        """Find longest strictly-shorter cached prefix key in O(#unique cached lengths) without cloning."""
        n = len(token_ids)
        if n <= 1 or not self._sorted_lens:
            self.misses += 1
            return 0, None
        for kl in self._sorted_lens:
            if kl >= n:
                continue
            fp_map = self._len_fp_index.get(kl)
            if not fp_map:
                continue
            cands = fp_map.get(_prefix_fp(token_ids, kl))
            if not cands:
                continue
            cand_key = tuple(int(x) for x in token_ids[:kl])
            if cand_key in cands:
                self._entries.move_to_end(cand_key)
                self.hits += 1
                return kl, cand_key
        self.misses += 1
        return 0, None

    def get_cloned(self, key: tuple[int, ...], *, device: Any) -> Any:
        return _clone_hybrid_cache(self._entries[key], device=device)

    def get_expanded(self, key: tuple[int, ...], bsz: int, *, device: Any) -> Any:
        return _expand_hybrid_cache(self._entries[key], bsz, device=device)

    def match(self, token_ids: Sequence[int], *, device: Any) -> tuple[int, Any | None]:
        """Find the longest strictly-shorter cached prefix of `token_ids` and return `(prefix_len, cloned_cache)`."""
        hit_len, key = self.match_key(token_ids)
        if key is None:
            return 0, None
        return hit_len, _clone_hybrid_cache(self._entries[key], device=device)

    def _should_keep_on_gpu(self, cache: Any, est_bytes: int) -> bool:
        if self.offload_cpu is False:
            return True
        if self.offload_cpu is True or str(self.offload_cpu).lower() != "auto":
            return False
        if est_bytes <= 0 or (self._total_gpu_bytes + est_bytes) > self.max_gpu_bytes:
            return False
        try:
            import torch  # type: ignore[import-not-found]

            if not torch.cuda.is_available():
                return False
            free_b, tot_b = torch.cuda.mem_get_info()
            cached_free_b = max(0, int(torch.cuda.memory_reserved()) - int(torch.cuda.memory_allocated()))
            eff_free_b = int(free_b) + cached_free_b
            return eff_free_b >= max(2 * 1024**3, int(tot_b * 0.25), est_bytes * 6)
        except Exception:
            return False

    def insert(self, prefix_tokens: Sequence[int], cache: Any) -> None:
        """Snapshot a `B=1` hybrid cache for `prefix_tokens` into the LRU (GPU hot pool or pinned CPU)."""
        key = tuple(int(t) for t in prefix_tokens)
        if not key or cache is None:
            return
        est_b = _hybrid_cache_nbytes(cache)
        keep_gpu = self._should_keep_on_gpu(cache, est_b)
        store_dev = None if keep_gpu else "cpu"
        is_new = key not in self._entries
        old_gb = self._entry_gpu_bytes.pop(key, 0)
        self._total_gpu_bytes = max(0, self._total_gpu_bytes - old_gb)
        self._entries[key] = _clone_hybrid_cache(cache, device=store_dev, pin_memory=(not keep_gpu))
        if keep_gpu:
            self._entry_gpu_bytes[key] = est_b
            self._total_gpu_bytes += est_b
        self._entries.move_to_end(key)
        if is_new:
            self._index_add(key)
        while len(self._entries) > self.max_entries:
            evicted_key, _ = self._entries.popitem(last=False)
            ev_gb = self._entry_gpu_bytes.pop(evicted_key, 0)
            self._total_gpu_bytes = max(0, self._total_gpu_bytes - ev_gb)
            self._index_remove(evicted_key)

    def clear(self) -> None:
        self._entries.clear()
        self._entry_gpu_bytes.clear()
        self._total_gpu_bytes = 0
        self._len_fp_index.clear()
        self._sorted_lens.clear()

    @staticmethod
    def auto_detect_shared_prefixes(
        token_id_lists: Sequence[Sequence[int]],
        min_prefix_len: int = 64,
    ) -> dict[int, int]:
        """Fast O(N log N) LCP scan finding longest prefixes (>= `min_prefix_len`) shared by >= 2 items.

        Returns `{item_idx: shared_prefix_len}` where every returned `shared_prefix_len < len(seq)`.
        """
        n = len(token_id_lists)
        min_pl = max(1, int(min_prefix_len))
        if n < 2:
            return {}
        seqs = [[int(x) for x in s] for s in token_id_lists]
        order = sorted(range(n), key=seqs.__getitem__)

        def _lcp(a: list[int], b: list[int]) -> int:
            lim = min(len(a), len(b)) - 1
            if lim < min_pl:
                return 0
            if a[0] != b[0] or a[min_pl - 1] != b[min_pl - 1]:
                return 0
            k = 0
            while k + 64 <= lim and a[k : k + 64] == b[k : k + 64]:
                k += 64
            while k < lim and a[k] == b[k]:
                k += 1
            return k if k >= min_pl else 0

        adj = [_lcp(seqs[order[i]], seqs[order[i + 1]]) for i in range(n - 1)]
        out: dict[int, int] = {}
        i = 0
        while i < n - 1:
            if adj[i] < min_pl:
                i += 1
                continue
            lo = i
            run_min = adj[i]
            while i < n - 1 and adj[i] >= min_pl:
                if adj[i] < run_min:
                    run_min = adj[i]
                i += 1
            hi = i  # inclusive in `order`
            if run_min >= min_pl and (hi - lo + 1) >= 2:
                for pos in range(lo, hi + 1):
                    out[order[pos]] = run_min
        return out


@dataclass
class ChunkedPrefillResult:
    """Output of `ChunkedPrefillRunner.prefill(...)` ready to wrap into `PrefilledSlot`."""

    h_last: Any  # [1, 1, D_model]
    kv_payload: Any  # `(block_ids, seq_len)` if paged_backend else `list[(K, V)]` or hybrid `DynamicCache`
    prompt_len: int
    prefix_hit_tokens: int
    chunks_run: int
    rope_delta: int = 0


class ChunkedPrefillRunner:
    """Memory-bounded chunked prefill with Radix/Hybrid prefix skip & universal batched prefill."""

    def __init__(
        self,
        model: Any,
        *,
        device: Any,
        chunk_size: int = 4096,
        model_adapter: CausalLMAdapter | None = None,
        paged_backend: PagedRadixBackend | None = None,
        hybrid_prefix_cache: HybridPrefixCache | None = None,
    ) -> None:
        self.adapter = model_adapter or auto_model_adapter(model)
        self.device = device
        self.chunk_size = max(1, int(chunk_size))
        self.paged_backend = (
            None if isinstance(paged_backend, HybridPagedRecurrentBackend) else paged_backend
        )
        self.hybrid_prefix_cache = hybrid_prefix_cache
        self._hybrid_left_pad_safe: bool | None = None

    def _effective_chunk_size(self) -> int:
        eff = self.chunk_size
        if bool(getattr(self.adapter, "is_hybrid_attn", False)) and eff > 2048:
            if not _has_fla():
                eff = 2048
        return eff

    def _make_position_ids(self, pos_2d: Any) -> Any:
        if bool(getattr(self.adapter, "is_mrope", False)):
            return pos_2d.unsqueeze(0).expand(3, -1, -1).contiguous()
        return pos_2d

    def _is_left_pad_batch_prefill_safe(self) -> bool:
        """Verify whether left-padded batched prefill is mathematically identical to `B=1` prefill."""
        if not bool(getattr(self.adapter, "is_hybrid_attn", False)):
            return True
        if bool(getattr(self.adapter, "is_fla_cache_model", False)):
            self._hybrid_left_pad_safe = False
            return False
        if self._hybrid_left_pad_safe is not None:
            return self._hybrid_left_pad_safe
        safe = True
        for lyr in getattr(self.adapter, "layers", ()):
            sub = (
                getattr(lyr, "linear_attn", None)
                or getattr(lyr, "mamba", None)
                or getattr(lyr, "ssm", None)
                or getattr(lyr, "mixer", None)
            )
            if sub is None:
                continue
            conv = getattr(sub, "conv1d", None)
            if conv is not None and getattr(conv, "bias", None) is not None:
                safe = False
                break
            for proj_nm in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "in_proj"):
                proj = getattr(sub, proj_nm, None)
                if proj is not None and getattr(proj, "bias", None) is not None:
                    safe = False
                    break
            if not safe:
                break
        self._hybrid_left_pad_safe = safe
        return safe

    def prefill(
        self,
        *,
        input_ids: Any | None = None,
        inputs_embeds: Any | None = None,
        position_ids: Any | None = None,
        rope_delta: int = 0,
        prefix_key: Sequence[PrefixToken] | None = None,
        cache_prefix_len: int = 0,
        on_chunk: Callable[[int, int, int, Any, Any], None] | None = None,
        _prematched: tuple[int, list[int]] | None = None,
    ) -> ChunkedPrefillResult:
        """Prefill a single `B=1` request in chunks of `self.chunk_size` tokens.

        Streams embeddings per chunk (`emb_layer(input_ids[:, cur:end])`) instead of materializing
        full `[1, S, D]` upfront. Supports 1D/3D M-RoPE `position_ids` and Radix/Hybrid prefix skipping.
        """
        import torch  # type: ignore[import-not-found]

        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("ChunkedPrefillRunner.prefill requires `input_ids` or `inputs_embeds`")
            if input_ids.ndim == 1:
                input_ids = input_ids.unsqueeze(0)
            seq_len = int(input_ids.shape[1])
            src_embeds = None
        else:
            if inputs_embeds.ndim == 2:
                inputs_embeds = inputs_embeds.unsqueeze(0)
            seq_len = int(inputs_embeds.shape[1])
            src_embeds = inputs_embeds

        if seq_len <= 0:
            raise ValueError("ChunkedPrefillRunner.prefill requires non-empty sequence")

        pos_ids_dev = position_ids.to(self.device) if position_ids is not None else None

        # Check Radix Prefix Tree for already-cached prefix blocks (keep >=1 suffix token to produce `h_last`).
        prefix_hit = 0
        cache: Any
        prev_had_susp = False
        prev_susp = False
        prev_bound_cache: Any = None
        if self.paged_backend is not None:
            matched_bids: list[int] = []
            if _prematched is not None:
                prefix_hit, matched_bids = int(_prematched[0]), list(_prematched[1])
            elif prefix_key is not None and seq_len > self.paged_backend.block_size:
                raw_hit, matched_bids = self.paged_backend.match_prefix(prefix_key)
                max_usable = ((seq_len - 1) // self.paged_backend.block_size) * self.paged_backend.block_size
                if raw_hit > max_usable:
                    drop_blks = (raw_hit - max_usable) // self.paged_backend.block_size
                    if drop_blks > 0:
                        self.paged_backend.block_pool.release(matched_bids[-drop_blks:])
                        matched_bids = matched_bids[:-drop_blks]
                    raw_hit = max_usable
                prefix_hit = raw_hit
            bound_mods = getattr(self.paged_backend, "_bound_modules", None)
            if bound_mods:
                prev_bound_cache = getattr(bound_mods[0], "_celeris_paged_cache", None)
            prev_had_susp = hasattr(self.paged_backend, "_hooks_suspended")
            prev_susp = bool(getattr(self.paged_backend, "_hooks_suspended", False))
            cache = PagedRadixCache(
                self.paged_backend.block_pool,
                block_tables=[matched_bids],
                seq_lens=[prefix_hit],
            )
            self.paged_backend.bind(cache)
            if prev_had_susp:
                self.paged_backend._hooks_suspended = False
        else:
            cache = None
            if (
                self.hybrid_prefix_cache is not None
                and input_ids is not None
                and inputs_embeds is None
                and bool(getattr(self.adapter, "is_hybrid_attn", False))
            ):
                tok_list = [int(t) for t in input_ids[0].tolist()]
                hit_len, cached_hyb = self.hybrid_prefix_cache.match(tok_list, device=self.device)
                if hit_len > 0 and cached_hyb is not None:
                    prefix_hit = hit_len
                    cache = cached_hyb

        h_last = None
        chunks_run = 0
        cur = prefix_hit
        save_prefix_at = (
            int(cache_prefix_len)
            if (
                self.hybrid_prefix_cache is not None
                and input_ids is not None
                and inputs_embeds is None
                and 0 < int(cache_prefix_len) < seq_len
                and prefix_hit < int(cache_prefix_len)
                and bool(getattr(self.adapter, "is_hybrid_attn", False))
            )
            else 0
        )
        eff_chunk_size = self._effective_chunk_size()
        _ensure_guards_once()
        try:
            with torch.no_grad(), celeris_engine_scope():
                while cur < seq_len:
                    end = min(seq_len, cur + eff_chunk_size)
                    if save_prefix_at > cur and end > save_prefix_at:
                        end = save_prefix_at
                    if src_embeds is None:
                        assert input_ids is not None
                        emb_c = self.adapter.emb_layer(input_ids[:, cur:end].to(self.device))
                    else:
                        emb_c = src_embeds[:, cur:end, :].to(self.device)
                    if pos_ids_dev is None:
                        pos_1d_c = torch.arange(cur, end, dtype=torch.long, device=self.device)[None, :]
                        pos_c = self._make_position_ids(pos_1d_c)
                    elif pos_ids_dev.ndim == 3:
                        pos_c = pos_ids_dev[:, :, cur:end]
                    else:
                        pos_c = pos_ids_dev[:, cur:end]
                    cpos_c = torch.arange(cur, end, dtype=torch.long, device=self.device)
                    if isinstance(cache, PagedRadixCache):
                        cache.begin_step([True], step_len=end - cur)
                    h_chunk, cache = self.adapter.forward_decode(
                        inputs_embeds=emb_c,
                        attention_mask=None,
                        position_ids=pos_c,
                        past_key_values=cache,
                        cache_position=cpos_c,
                    )
                    if save_prefix_at > 0 and end == save_prefix_at and has_recurrent_layers(cache):
                        assert input_ids is not None
                        tok_prefix = [int(t) for t in input_ids[0, :save_prefix_at].tolist()]
                        self.hybrid_prefix_cache.insert(tok_prefix, cache)
                        save_prefix_at = 0
                    if on_chunk is not None:
                        on_chunk(chunks_run, cur, end, h_chunk, cache)
                    h_last = h_chunk[:, -1:, :].detach()
                    chunks_run += 1
                    cur = end
        finally:
            if self.paged_backend is not None:
                self.paged_backend.bind(prev_bound_cache)
                if prev_had_susp:
                    self.paged_backend._hooks_suspended = prev_susp

        assert h_last is not None
        if self.paged_backend is not None and isinstance(cache, PagedRadixCache):
            bids = list(cache.block_tables[0])
            if prefix_key is not None and bids:
                self.paged_backend.radix_tree.insert_prefix(prefix_key, bids)
            kv_payload: Any = (bids, seq_len)
        elif has_recurrent_layers(cache):
            kv_payload = cache
        else:
            kv_payload = extract_kv_pairs(cache)

        return ChunkedPrefillResult(
            h_last=h_last,
            kv_payload=kv_payload,
            prompt_len=seq_len,
            prefix_hit_tokens=prefix_hit,
            chunks_run=chunks_run,
            rope_delta=int(rope_delta),
        )

    def _prefill_prefix_only_b1(self, prefix_tokens: Sequence[int]) -> Any:
        """Prefill a `B=1` shared prefix `[0 : len(prefix_tokens)]` and return its live hybrid cache."""
        import torch  # type: ignore[import-not-found]

        ids = torch.tensor([list(prefix_tokens)], dtype=torch.long)
        seq_len = int(ids.shape[1])
        eff_chunk_size = self._effective_chunk_size()
        cache: Any = None
        cur = 0
        _ensure_guards_once()
        with torch.no_grad(), celeris_engine_scope():
            while cur < seq_len:
                end = min(seq_len, cur + eff_chunk_size)
                emb_c = self.adapter.emb_layer(ids[:, cur:end].to(self.device))
                pos_1d_c = torch.arange(cur, end, dtype=torch.long, device=self.device)[None, :]
                pos_c = self._make_position_ids(pos_1d_c)
                cpos_c = torch.arange(cur, end, dtype=torch.long, device=self.device)
                _h, cache = self.adapter.forward_decode(
                    inputs_embeds=emb_c,
                    attention_mask=None,
                    position_ids=pos_c,
                    past_key_values=cache,
                    cache_position=cpos_c,
                )
                cur = end
        return cache

    def _run_chunked_unpadded_span(
        self,
        span_rows: list[Any],
        c_start: int,
        c_end: int,
        cache: Any,
        eff_chunk_size: int,
    ) -> tuple[Any, Any, int]:
        """Run a zero-padded batched chunked forward across `[c_start : c_end]` for `span_rows`."""
        import torch  # type: ignore[import-not-found]

        bsz = len(span_rows)
        cur = c_start
        h_last_b: Any = None
        chunks_run = 0
        while cur < c_end:
            end = min(c_end, cur + eff_chunk_size)
            chunk_ids = torch.stack([r[cur:end] for r in span_rows], dim=0).to(self.device)
            emb_c = self.adapter.emb_layer(chunk_ids)
            pos_2d = torch.arange(cur, end, dtype=torch.long, device=self.device)[None, :].expand(bsz, end - cur)
            pos_c = self._make_position_ids(pos_2d)
            cpos_c = torch.arange(cur, end, dtype=torch.long, device=self.device)
            h_chunk, cache = self.adapter.forward_decode(
                inputs_embeds=emb_c,
                attention_mask=None,
                position_ids=pos_c,
                past_key_values=cache,
                cache_position=cpos_c,
            )
            h_last_b = h_chunk[:, -1:, :].detach()
            chunks_run += 1
            cur = end
        return h_last_b, cache, chunks_run

    def _extract_item_result(
        self,
        *,
        cache: Any,
        row_idx: int,
        h_last_row: Any,
        prompt_len: int,
        prefix_hit_len: int,
        chunks_run: int,
    ) -> ChunkedPrefillResult:
        if cache is None:
            kv_p: Any = []
        elif has_recurrent_layers(cache):
            kv_p = _slice_hybrid_cache_item(cache, row_idx, pad_left=0)
        else:
            pairs = extract_kv_pairs(cache)
            kv_p = [
                (
                    k[row_idx : row_idx + 1, :, :, :].detach().contiguous(),
                    v[row_idx : row_idx + 1, :, :, :].detach().contiguous(),
                )
                for k, v in pairs
            ]
        return ChunkedPrefillResult(
            h_last=h_last_row.contiguous(),
            kv_payload=kv_p,
            prompt_len=prompt_len,
            prefix_hit_tokens=prefix_hit_len,
            chunks_run=chunks_run,
            rope_delta=0,
        )

    def _prefill_zero_pad_staircase(
        self,
        rows_1d: list[Any],
        *,
        start_pos: int = 0,
        init_cache: Any | None = None,
        prefix_hit_len: int = 0,
        max_staircase_steps: int = 8,
    ) -> list[ChunkedPrefillResult]:
        """Zero-Pad Staircase Batched Prefill (`pad_left == 0` for every item, bit-exact even with `conv1d.bias`).

        Sorts items by length `L_0 <= L_1 <= ... <= L_{B-1}`, batches `[start_pos : L_0]` at full `B`,
        extracts finished items, compacts the active batch cache, and steps through longer lengths
        (capping total staircase compactions at `max_staircase_steps <= 8`).
        """
        import torch  # type: ignore[import-not-found]

        n_items = len(rows_1d)
        lens = [int(t.numel()) for t in rows_1d]
        active = sorted(range(n_items), key=lambda i: lens[i])
        cur_pos = int(start_pos)
        cache = init_cache
        results: list[ChunkedPrefillResult | None] = [None] * n_items
        chunks_by_item = [0] * n_items
        eff_chunk_size = self._effective_chunk_size()
        steps_done = 0

        _ensure_guards_once()
        with torch.no_grad(), celeris_engine_scope():
            while active:
                uniq = sorted({lens[i] for i in active})
                rem_budget = max(1, int(max_staircase_steps) - steps_done)

                # Always batch [start_pos : L_0] at full B on step 0, and exact steps when <= remaining budget.
                if steps_done == 0 or len(uniq) <= rem_budget:
                    target_len = uniq[0]
                else:
                    stride = max(1, len(uniq) // rem_budget)
                    target_len = uniq[min(stride, len(uniq) - 1)]
                    peel_pos = [p for p, idx in enumerate(active) if lens[idx] < target_len]
                    keep_pos = [p for p, idx in enumerate(active) if lens[idx] >= target_len]

                    # Group peeled short tails by exact length so equal-length tails still run batched!
                    by_peel_len: dict[int, list[int]] = {}
                    for p in peel_pos:
                        by_peel_len.setdefault(lens[active[p]], []).append(p)
                    for g_len, g_pos in by_peel_len.items():
                        sub_cache = _compact_hybrid_cache(cache, g_pos)
                        sub_rows = [rows_1d[active[p]] for p in g_pos]
                        h_sub, sub_cache, ch_sub = self._run_chunked_unpadded_span(
                            sub_rows, cur_pos, g_len, sub_cache, eff_chunk_size
                        )
                        for local_r, p in enumerate(g_pos):
                            orig_i = active[p]
                            chunks_by_item[orig_i] += ch_sub
                            results[orig_i] = self._extract_item_result(
                                cache=sub_cache,
                                row_idx=local_r,
                                h_last_row=h_sub[local_r : local_r + 1],
                                prompt_len=g_len,
                                prefix_hit_len=prefix_hit_len,
                                chunks_run=chunks_by_item[orig_i],
                            )
                        del sub_cache, h_sub
                    old_cache = cache
                    cache = _compact_hybrid_cache(old_cache, keep_pos)
                    del old_cache
                    active = [active[p] for p in keep_pos]
                    if not active:
                        break

                span_rows = [rows_1d[i] for i in active]
                h_last_b, cache, ch_n = self._run_chunked_unpadded_span(
                    span_rows, cur_pos, target_len, cache, eff_chunk_size
                )
                for idx in active:
                    chunks_by_item[idx] += ch_n
                cur_pos = target_len
                steps_done += 1

                done_pos = [p for p, idx in enumerate(active) if lens[idx] == target_len]
                cont_pos = [p for p, idx in enumerate(active) if lens[idx] > target_len]
                for p in done_pos:
                    orig_i = active[p]
                    results[orig_i] = self._extract_item_result(
                        cache=cache,
                        row_idx=p,
                        h_last_row=h_last_b[p : p + 1],
                        prompt_len=target_len,
                        prefix_hit_len=prefix_hit_len,
                        chunks_run=chunks_by_item[orig_i],
                    )
                if cont_pos:
                    old_cache = cache
                    cache = _compact_hybrid_cache(old_cache, cont_pos)
                    del old_cache
                    active = [active[p] for p in cont_pos]
                else:
                    cache = None
                    active = []

        return [r for r in results if r is not None]

    def _prefill_dense_left_padded(
        self,
        rows_1d: list[Any],
        lens: list[int],
        *,
        pad_id: int,
    ) -> tuple[Any, Any, list[int], int]:
        """Left-padded chunked dense prefill (streams embeddings per chunk, supports text-only M-RoPE)."""
        import torch  # type: ignore[import-not-found]

        max_len = max(lens)
        bsz = len(rows_1d)
        padded_ids = torch.full((bsz, max_len), int(pad_id), dtype=torch.long)
        attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=self.device)
        pad_lefts: list[int] = []
        for bi, (t1, slen) in enumerate(zip(rows_1d, lens)):
            pl = max_len - slen
            pad_lefts.append(pl)
            padded_ids[bi, pl:] = t1.to("cpu") if t1.device.type != "cpu" else t1
            attn_mask[bi, pl:] = 1

        has_pad = any(pl > 0 for pl in pad_lefts)
        pos_2d_all = (attn_mask.cumsum(dim=-1) - 1).clamp_min(0)
        eff_chunk_size = self._effective_chunk_size()

        cache: Any = None
        h_last_batch: Any = None
        chunks_run = 0
        cur = 0
        _ensure_guards_once()
        with torch.no_grad(), celeris_engine_scope():
            while cur < max_len:
                end = min(max_len, cur + eff_chunk_size)
                emb_c = self.adapter.emb_layer(padded_ids[:, cur:end].to(self.device))
                pos_c = self._make_position_ids(pos_2d_all[:, cur:end])
                cpos_c = torch.arange(cur, end, dtype=torch.long, device=self.device)
                mask_c = attn_mask[:, :end] if has_pad else None
                h_chunk, cache = self.adapter.forward_decode(
                    inputs_embeds=emb_c,
                    attention_mask=mask_c,
                    position_ids=pos_c,
                    past_key_values=cache,
                    cache_position=cpos_c,
                )
                h_last_batch = h_chunk[:, -1:, :].detach()
                chunks_run += 1
                cur = end
        assert h_last_batch is not None
        return h_last_batch, cache, pad_lefts, chunks_run

    def prefill_batch(
        self,
        input_ids_list: Sequence[Any],
        *,
        pad_id: int = 0,
        prefix_keys: Sequence[Sequence[PrefixToken] | None] | None = None,
    ) -> list[ChunkedPrefillResult]:
        """Universal batched prefill for Dense, PagedRadix, text-only M-RoPE, and Hybrid models.

        - Dense + `PagedRadixBackend`: checks Radix prefix per item; runs `prefix_hit == 0` items in a
          single left-padded batched forward, scatters unpadded KV directly into `block_pool`, and
          inserts into `radix_tree`; finishes `prefix_hit > 0` suffixes via `prefill()`.
        - Hybrid (`Qwen3.5`, `OLMo-Hybrid`, `Granite`, `Mamba2`): automatically discovers shared prefixes
          via `HybridPrefixCache.auto_detect_shared_prefixes()`, prefills each shared prefix ONCE, and
          runs **Zero-Pad Staircase Batched Prefill** on suffixes (100% bit-exact even with `conv1d.bias`).
        - Dense without `PagedRadixBackend`: streams per-chunk left-padded batched prefill (incl. M-RoPE).
        """
        import torch  # type: ignore[import-not-found]

        n_items = len(input_ids_list)
        if n_items == 0:
            return []
        if n_items == 1:
            ids0 = input_ids_list[0]
            t0 = ids0 if torch.is_tensor(ids0) else torch.tensor([list(ids0)], dtype=torch.long)
            pkey0 = prefix_keys[0] if (prefix_keys is not None and len(prefix_keys) > 0) else None
            return [self.prefill(input_ids=t0, prefix_key=pkey0)]

        rows_1d: list[Any] = []
        lens: list[int] = []
        for ids in input_ids_list:
            t = ids if torch.is_tensor(ids) else torch.tensor(list(ids), dtype=torch.long)
            t1 = t.reshape(-1).to(dtype=torch.long)
            if int(t1.numel()) <= 0:
                raise ValueError("ChunkedPrefillRunner.prefill_batch requires non-empty sequences")
            rows_1d.append(t1)
            lens.append(int(t1.numel()))

        # Path 1: Dense PagedRadixBackend batched prefill + direct pool scatter + Radix insert
        if self.paged_backend is not None:
            bs = self.paged_backend.block_size
            pkeys: list[Sequence[PrefixToken]] = []
            hits: list[int] = []
            matched_bids_list: list[list[int]] = []
            for i in range(n_items):
                pk = (
                    prefix_keys[i]
                    if (prefix_keys is not None and i < len(prefix_keys) and prefix_keys[i] is not None)
                    else [int(x) for x in rows_1d[i].tolist()]
                )
                pkeys.append(pk)
                if lens[i] > bs:
                    raw_hit, mbids = self.paged_backend.match_prefix(pk)
                    max_usable = ((lens[i] - 1) // bs) * bs
                    if raw_hit > max_usable:
                        drop_blks = (raw_hit - max_usable) // bs
                        if drop_blks > 0:
                            self.paged_backend.block_pool.release(mbids[-drop_blks:])
                            mbids = mbids[:-drop_blks]
                        raw_hit = max_usable
                    hits.append(raw_hit)
                    matched_bids_list.append(mbids)
                else:
                    hits.append(0)
                    matched_bids_list.append([])

            out_paged: list[ChunkedPrefillResult | None] = [None] * n_items
            zero_idxs = [i for i in range(n_items) if hits[i] == 0]
            hit_idxs = [i for i in range(n_items) if hits[i] > 0]

            if len(zero_idxs) >= 2:
                prev_had_susp = hasattr(self.paged_backend, "_hooks_suspended")
                prev_susp = bool(getattr(self.paged_backend, "_hooks_suspended", False))
                self.paged_backend._hooks_suspended = True
                pool = self.paged_backend.block_pool
                eff_chunk_size = self._effective_chunk_size()
                sub_rows = [rows_1d[i] for i in zero_idxs]
                sub_lens = [lens[i] for i in zero_idxs]
                use_staircase_dense = (max(sub_lens) > eff_chunk_size) and (
                    (max(sub_lens) - min(sub_lens)) >= eff_chunk_size
                )
                try:
                    if use_staircase_dense:
                        # Zero-Pad Staircase avoids all-zero left-pad chunks (SDPA NaN) and wasted pad FLOPs!
                        stair_res = self._prefill_zero_pad_staircase(
                            sub_rows, start_pos=0, init_cache=None, prefix_hit_len=0
                        )
                    else:
                        h_last_b, tmp_cache, pad_lefts, chunks_run = self._prefill_dense_left_padded(
                            sub_rows, sub_lens, pad_id=pad_id
                        )
                        all_pairs = extract_kv_pairs(tmp_cache)
                finally:
                    if prev_had_susp:
                        self.paged_backend._hooks_suspended = prev_susp
                    else:
                        try:
                            delattr(self.paged_backend, "_hooks_suspended")
                        except Exception:
                            self.paged_backend._hooks_suspended = False

                if use_staircase_dense:
                    for bi, orig_i in enumerate(zero_idxs):
                        sr = stair_res[bi]
                        slen = lens[orig_i]
                        total_blks = (slen + bs - 1) // bs
                        bids = pool.alloc(total_blks)
                        try:
                            for l_i, (k_l, v_l) in enumerate(sr.kv_payload):
                                pool.write_slot_tokens(
                                    l_i,
                                    bids,
                                    0,
                                    k_l[0].to(device=self.device, dtype=pool.dtype),
                                    v_l[0].to(device=self.device, dtype=pool.dtype),
                                )
                        except BaseException:
                            pool.release(bids)
                            raise
                        if pkeys[orig_i] and bids:
                            self.paged_backend.radix_tree.insert_prefix(pkeys[orig_i], bids)
                        out_paged[orig_i] = ChunkedPrefillResult(
                            h_last=sr.h_last,
                            kv_payload=(bids, slen),
                            prompt_len=slen,
                            prefix_hit_tokens=0,
                            chunks_run=sr.chunks_run,
                            rope_delta=sr.rope_delta,
                        )
                    del stair_res
                else:
                    for bi, orig_i in enumerate(zero_idxs):
                        slen = lens[orig_i]
                        pl = pad_lefts[bi]
                        total_blks = (slen + bs - 1) // bs
                        bids = pool.alloc(total_blks)
                        try:
                            for l_i, (k_l, v_l) in enumerate(all_pairs):
                                pool.write_slot_tokens(
                                    l_i,
                                    bids,
                                    0,
                                    k_l[bi, :, pl:, :].to(device=self.device, dtype=pool.dtype),
                                    v_l[bi, :, pl:, :].to(device=self.device, dtype=pool.dtype),
                                )
                        except BaseException:
                            pool.release(bids)
                            raise
                        if pkeys[orig_i] and bids:
                            self.paged_backend.radix_tree.insert_prefix(pkeys[orig_i], bids)
                        out_paged[orig_i] = ChunkedPrefillResult(
                            h_last=h_last_b[bi : bi + 1, :, :].contiguous(),
                            kv_payload=(bids, slen),
                            prompt_len=slen,
                            prefix_hit_tokens=0,
                            chunks_run=chunks_run,
                            rope_delta=0,
                        )
                    del tmp_cache, all_pairs
            elif len(zero_idxs) == 1:
                i0 = zero_idxs[0]
                out_paged[i0] = self.prefill(
                    input_ids=rows_1d[i0].unsqueeze(0),
                    prefix_key=pkeys[i0],
                    _prematched=(0, []),
                )

            for orig_i in hit_idxs:
                out_paged[orig_i] = self.prefill(
                    input_ids=rows_1d[orig_i].unsqueeze(0),
                    prefix_key=pkeys[orig_i],
                    _prematched=(hits[orig_i], matched_bids_list[orig_i]),
                )
            return [r for r in out_paged if r is not None]

        # Path 2: Hybrid models (automatic shared-prefix cache + Zero-Pad Staircase batched prefill)
        if bool(getattr(self.adapter, "is_hybrid_attn", False)):
            if self.hybrid_prefix_cache is not None:
                tok_lists = [[int(x) for x in r.tolist()] for r in rows_1d]
                matched_keys: list[tuple[int, ...] | None] = [None] * n_items
                matched_lens: list[int] = [0] * n_items
                live_prefix_caches: dict[tuple[int, ...], Any] = {}

                unmatched_idxs: list[int] = []
                for i in range(n_items):
                    h_len, h_key = self.hybrid_prefix_cache.match_key(tok_lists[i])
                    if h_len > 0 and h_key is not None:
                        matched_lens[i] = h_len
                        matched_keys[i] = h_key
                    else:
                        unmatched_idxs.append(i)

                if len(unmatched_idxs) >= 2:
                    shared_map = HybridPrefixCache.auto_detect_shared_prefixes(
                        [tok_lists[i] for i in unmatched_idxs],
                        min_prefix_len=64,
                    )
                    if shared_map:
                        prefix_groups: dict[tuple[int, ...], list[int]] = {}
                        for local_pos, plen in shared_map.items():
                            orig_i = unmatched_idxs[local_pos]
                            pkey_t = tuple(tok_lists[orig_i][:plen])
                            prefix_groups.setdefault(pkey_t, []).append(orig_i)
                        for pkey_t, grp_idxs in prefix_groups.items():
                            if len(grp_idxs) < 2:
                                continue
                            p_cache = self._prefill_prefix_only_b1(pkey_t)
                            if p_cache is not None and has_recurrent_layers(p_cache):
                                self.hybrid_prefix_cache.insert(pkey_t, p_cache)
                                live_prefix_caches[pkey_t] = p_cache
                                plen = len(pkey_t)
                                for orig_i in grp_idxs:
                                    matched_keys[orig_i] = pkey_t
                                    matched_lens[orig_i] = plen

                # Group by matched prefix key (None = uncached from pos 0)
                groups: dict[tuple[int, ...] | None, list[int]] = {}
                for i in range(n_items):
                    groups.setdefault(matched_keys[i], []).append(i)

                out_hyb: list[ChunkedPrefillResult | None] = [None] * n_items
                for pkey_t, grp_idxs in groups.items():
                    grp_rows = [rows_1d[i] for i in grp_idxs]
                    if pkey_t is None:
                        if len(grp_idxs) == 1:
                            i0 = grp_idxs[0]
                            out_hyb[i0] = self.prefill(input_ids=rows_1d[i0].unsqueeze(0))
                        else:
                            sub_res = self._prefill_zero_pad_staircase(
                                grp_rows, start_pos=0, init_cache=None, prefix_hit_len=0
                            )
                            for i0, r0 in zip(grp_idxs, sub_res):
                                out_hyb[i0] = r0
                    else:
                        plen = len(pkey_t)
                        live_c = live_prefix_caches.get(pkey_t)
                        if live_c is not None:
                            batch_init = _expand_hybrid_cache(live_c, len(grp_idxs), device=self.device)
                        else:
                            batch_init = self.hybrid_prefix_cache.get_expanded(
                                pkey_t, len(grp_idxs), device=self.device
                            )
                        sub_res = self._prefill_zero_pad_staircase(
                            grp_rows,
                            start_pos=plen,
                            init_cache=batch_init,
                            prefix_hit_len=plen,
                        )
                        for i0, r0 in zip(grp_idxs, sub_res):
                            out_hyb[i0] = r0
                return [r for r in out_hyb if r is not None]

            return self._prefill_zero_pad_staircase(
                rows_1d, start_pos=0, init_cache=None, prefix_hit_len=0
            )

        # Path 3: Dense non-paged models (zero-pad staircase when multi-chunk spread >= chunk_size; else left-padded)
        eff_chunk_size = self._effective_chunk_size()
        if (max(lens) > eff_chunk_size) and ((max(lens) - min(lens)) >= eff_chunk_size):
            return self._prefill_zero_pad_staircase(
                rows_1d, start_pos=0, init_cache=None, prefix_hit_len=0
            )
        h_last_batch, cache, pad_lefts, chunks_run = self._prefill_dense_left_padded(
            rows_1d, lens, pad_id=pad_id
        )
        all_pairs = extract_kv_pairs(cache)
        results: list[ChunkedPrefillResult] = []
        for bi, (slen, pl) in enumerate(zip(lens, pad_lefts)):
            h_i = h_last_batch[bi : bi + 1, :, :].contiguous()
            kv_p = [
                (
                    k[bi : bi + 1, :, pl:, :].detach().contiguous(),
                    v[bi : bi + 1, :, pl:, :].detach().contiguous(),
                )
                for k, v in all_pairs
            ]
            results.append(
                ChunkedPrefillResult(
                    h_last=h_i,
                    kv_payload=kv_p,
                    prompt_len=slen,
                    prefix_hit_tokens=0,
                    chunks_run=chunks_run,
                    rope_delta=0,
                )
            )
        return results


def _move_tensors_async(obj: Any, device: Any) -> Any:
    """Recursively transfer CPU tensors in `obj` to `device` with `non_blocking=True`."""
    try:
        import torch  # type: ignore[import-not-found]
    except Exception:
        return obj
    if isinstance(obj, torch.Tensor):
        if obj.device == device:
            return obj
        t = obj.pin_memory() if (device.type == "cuda" and obj.device.type == "cpu" and not obj.is_pinned()) else obj
        return t.to(device=device, non_blocking=True)
    if isinstance(obj, dict):
        return {k: _move_tensors_async(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_move_tensors_async(v, device) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_move_tensors_async(v, device) for v in obj)
    return obj


def _record_stream_recursive(obj: Any, stream: Any) -> None:
    """Recursively mark CUDA tensors produced on `_copy_stream` as in-use by `stream` (prevents UAF)."""
    try:
        import torch  # type: ignore[import-not-found]
    except Exception:
        return
    if isinstance(obj, torch.Tensor):
        if obj.is_cuda:
            obj.record_stream(stream)
        return
    if isinstance(obj, dict):
        for v in obj.values():
            _record_stream_recursive(v, stream)
        return
    if isinstance(obj, (list, tuple)):
        for v in obj:
            _record_stream_recursive(v, stream)


class AsyncPrefillPipeline:
    """Background CPU prep (tokenize / VLM image processor) + optional CUDA copy_stream H2D overlap.

    Keeps up to `prefetch_depth` items prepared ahead of the GPU decode loop so heavy CPU
    tokenization or VLM image patching never creates GPU idle bubbles.
    """

    def __init__(
        self,
        items: Iterable[Any],
        prepare_fn: Callable[[Any], Any],
        *,
        prefetch_depth: int = 4,
        device: Any | None = None,
        stage_h2d: bool = False,
    ) -> None:
        self._items = iter(items)
        self._prepare_fn = prepare_fn
        self._depth = max(1, int(prefetch_depth))
        self._device = device
        self._stage_h2d = bool(stage_h2d)
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cr-prefetch")
        self._inflight: deque[tuple[Any, Future[Any]]] = deque()
        self._exhausted = False
        self._copy_stream: Any | None = None
        if self._stage_h2d and self._device is not None:
            try:
                import torch  # type: ignore[import-not-found]

                if getattr(self._device, "type", str(self._device)) == "cuda" and torch.cuda.is_available():
                    self._copy_stream = torch.cuda.Stream(device=self._device)
            except Exception:
                self._copy_stream = None
        self._fill()

    def _run_one(self, item: Any) -> Any:
        prepared = self._prepare_fn(item)
        if self._stage_h2d and self._device is not None:
            if self._copy_stream is not None:
                import torch  # type: ignore[import-not-found]

                with torch.cuda.stream(self._copy_stream):
                    prepared = _move_tensors_async(prepared, self._device)
            else:
                prepared = _move_tensors_async(prepared, self._device)
        return prepared

    def _fill(self) -> None:
        while not self._exhausted and len(self._inflight) < self._depth:
            try:
                it = next(self._items)
            except StopIteration:
                self._exhausted = True
                break
            fut = self._pool.submit(self._run_one, it)
            self._inflight.append((it, fut))

    def next_prepared(self) -> tuple[Any, Any] | None:
        """Return `(orig_item, prepared_result)` for the next item, synchronizing H2D copy stream."""
        if not self._inflight:
            return None
        it, fut = self._inflight.popleft()
        self._fill()
        res = fut.result()
        if self._copy_stream is not None:
            import torch  # type: ignore[import-not-found]

            cur_stream = torch.cuda.current_stream(self._device)
            cur_stream.wait_stream(self._copy_stream)
            _record_stream_recursive(res, cur_stream)
        return it, res

    def __iter__(self) -> Iterator[tuple[Any, Any]]:
        try:
            while True:
                nxt = self.next_prepared()
                if nxt is None:
                    break
                yield nxt
        finally:
            self.close()

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
