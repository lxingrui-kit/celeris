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
from dataclasses import dataclass
import importlib.util
import time
from typing import Any, Callable, Iterable, Iterator, Sequence

from celeris.capacity.vram_probe import VramProbe
from celeris.kv_utils import extract_kv_pairs, has_recurrent_layers
from celeris.model_adapter import CausalLMAdapter, auto_model_adapter
from celeris.paged_radix import HybridPagedRecurrentBackend, PagedRadixBackend, PagedRadixCache, PrefixToken
from celeris.runtime_hooks import is_cuda_driver_oom, is_cuda_oom
from celeris.state_tree import (
    BatchedCacheSlice,
    cache_nbytes,
    is_fla_cache_obj,
    make_empty_like_cache,
    map_cache_tensors,
)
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
    return is_fla_cache_obj(cache)


def _make_empty_like_cache(cache: Any) -> Any:
    return make_empty_like_cache(cache)


def _hybrid_cache_nbytes(cache: Any) -> int:
    """Estimate total tensor bytes stored inside a `B=1` hybrid DynamicCache or FLA Cache."""
    return cache_nbytes(cache)


def _clone_hybrid_cache(cache: Any, *, device: Any | None = None, pin_memory: bool = False) -> Any:
    """Deep-clone a `B=1` hybrid DynamicCache or FLA Cache (single-copy direct device transfer + optional pin_memory)."""
    if cache is None:
        return None
    import torch  # type: ignore[import-not-found]

    target_dev = torch.device(device) if device is not None else None
    use_pin = bool(pin_memory) and target_dev is not None and target_dev.type == "cpu" and torch.cuda.is_available()

    def _copy_t(t: Any) -> Any:
        td = t.detach()
        if target_dev is None or td.device == target_dev:
            return td.clone()
        if use_pin:
            res = torch.empty(td.shape, dtype=td.dtype, device="cpu", pin_memory=True)
            res.copy_(td, non_blocking=False)
            return res
        return td.to(device=target_dev, copy=True, non_blocking=(td.is_pinned() and target_dev.type == "cuda"))

    return map_cache_tensors(cache, _copy_t, target_device=target_dev)


def _expand_hybrid_cache(cache_b1: Any, bsz: int, *, device: Any | None = None) -> Any:
    """Expand a `B=1` hybrid DynamicCache or FLA Cache into a fresh contiguous `B=bsz` batch Cache."""
    if cache_b1 is None:
        return None
    if int(bsz) <= 1:
        return _clone_hybrid_cache(cache_b1, device=device)
    import torch  # type: ignore[import-not-found]

    b = int(bsz)
    target_dev = torch.device(device) if device is not None else None

    def _rep(t: Any) -> Any:
        td = t.detach()
        if target_dev is not None and td.device != target_dev:
            td = td.to(target_dev, non_blocking=(td.is_pinned() and target_dev.type == "cuda"))
        if td.numel() == 0:
            return td.clone()
        return td.expand(b, *td.shape[1:]).clone().contiguous()

    return map_cache_tensors(cache_b1, _rep, target_device=target_dev)


def _compact_hybrid_cache(cache: Any, keep_rows: Sequence[int]) -> Any:
    """Select batch rows `keep_rows` from an active hybrid/dense DynamicCache or FLA Cache into a compact batch cache."""
    if cache is None:
        return None
    import torch  # type: ignore[import-not-found]

    rows = [int(r) for r in keep_rows]
    if len(rows) == 1:
        return _slice_hybrid_cache_item(cache, rows[0], pad_left=0)

    idx_by_dev: dict[Any, Any] = {}

    def _sel(t: Any) -> Any:
        if t.numel() == 0:
            return t.detach().clone()
        dev = t.device
        idx_t = idx_by_dev.get(dev)
        if idx_t is None:
            idx_t = torch.tensor(rows, dtype=torch.long, device=dev)
            idx_by_dev[dev] = idx_t
        return t.index_select(0, idx_t).detach().contiguous()

    return map_cache_tensors(cache, _sel)


def _slice_hybrid_cache_item(cache: Any, row_idx: int, *, pad_left: int = 0) -> Any:
    """Extract a single `B=1` hybrid DynamicCache or FLA Cache from batch row `row_idx`, stripping `pad_left` attn cols."""
    if cache is None:
        return None
    ri = int(row_idx)
    return map_cache_tensors(
        cache,
        lambda t: (t[ri : ri + 1].detach().contiguous() if t.numel() > 0 else t.detach().clone()),
        pad_left=pad_left,
    )


def _prefix_fp(seq: Sequence[int], kl: int) -> tuple[int, int, int]:
    """O(1) 3-point sentinel fingerprint avoiding full prefix tuple slicing on cache misses."""
    return (int(seq[0]), int(seq[kl >> 1]), int(seq[kl - 1]))


class HybridPrefixCache:
    """Fast length-bucketed LRU prefix snapshot cache for hybrid recurrent + FullAttn models.

    Stores `(conv_states, recurrent_states, FullAttn KV)` snapshots keyed by exact prefix token
    tuples (offloaded to CPU by default to keep GPU VRAM free), with O(1) length-bucketed
    fingerprint lookup and automatic batch shared-prefix discovery (`auto_detect_shared_prefixes`).
    """

    def __init__(
        self,
        *,
        max_entries: int = 32,
        offload_cpu: bool | str = True,
        max_gpu_mb: float = 256.0,
        max_cpu_mb: float | None = None,
    ) -> None:
        self.max_entries = max(1, int(max_entries))
        self.offload_cpu: bool | str = offload_cpu if isinstance(offload_cpu, str) else bool(offload_cpu)
        self.max_gpu_bytes = max(0, int(float(max_gpu_mb) * (1024.0 ** 2)))
        if max_cpu_mb is None:
            from celeris.memory import host_ram_stats_bytes

            _tot_b, _avail_b = host_ram_stats_bytes()
            if _avail_b > 0:
                eff_cpu_mb = min(4096.0, max(256.0, (float(_avail_b) / (1024.0 ** 2)) * 0.15))
            else:
                eff_cpu_mb = 1024.0
        else:
            eff_cpu_mb = float(max_cpu_mb)
        self.max_cpu_bytes = max(0, int(eff_cpu_mb * (1024.0 ** 2)))
        self._entries: "OrderedDict[tuple[int, ...], Any]" = OrderedDict()
        self._entry_gpu_bytes: dict[tuple[int, ...], int] = {}
        self._entry_cpu_bytes: dict[tuple[int, ...], int] = {}
        self._entry_ts: dict[tuple[int, ...], int] = {}
        self._total_gpu_bytes: int = 0
        self._total_cpu_bytes: int = 0
        self._len_fp_index: dict[int, dict[tuple[int, int, int], set[tuple[int, ...]]]] = {}
        self._sorted_lens: list[int] = []
        self.hits: int = 0
        self.misses: int = 0
        from celeris.memory import get_memory_arena

        self._arena = get_memory_arena()
        self._arena.register_cache(self)

    @property
    def cpu_bytes(self) -> int:
        return int(self._total_cpu_bytes)

    def _arena_oldest_ts(self) -> int | None:
        for k in self._entries:
            if self._entry_cpu_bytes.get(k, 0) > 0:
                return self._entry_ts.get(k, 0)
        return None

    def _arena_can_evict_self(self) -> bool:
        return len(self._entries) > 1

    def _arena_evict_one(self) -> int:
        for k in list(self._entries.keys()):
            if self._entry_cpu_bytes.get(k, 0) > 0:
                self._entries.pop(k, None)
                ev_gb = self._entry_gpu_bytes.pop(k, 0)
                ev_cb = self._entry_cpu_bytes.pop(k, 0)
                self._entry_ts.pop(k, None)
                self._total_gpu_bytes = max(0, self._total_gpu_bytes - ev_gb)
                self._total_cpu_bytes = max(0, self._total_cpu_bytes - ev_cb)
                self._index_remove(k)
                return int(ev_cb)
        return 0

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
                self._entry_ts[cand_key] = time.monotonic_ns()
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

    @staticmethod
    def _infer_cache_device(cache: Any) -> Any | None:
        if cache is None:
            return None
        layers = getattr(cache, "layers", None)
        if isinstance(layers, (list, tuple)):
            for lyr in layers:
                dev = getattr(lyr, "device", None)
                if dev is not None and getattr(dev, "type", str(dev)).lower().startswith("cuda"):
                    return dev
                for attr in ("keys", "values"):
                    t = getattr(lyr, attr, None)
                    if t is not None and hasattr(t, "device") and getattr(t.device, "type", "") == "cuda":
                        return t.device
                for attr in ("conv_states", "recurrent_states", "state"):
                    d = getattr(lyr, attr, None)
                    if isinstance(d, dict):
                        for v in d.values():
                            if hasattr(v, "device") and getattr(v.device, "type", "") == "cuda":
                                return v.device
                            if isinstance(v, (list, tuple)):
                                for x in v:
                                    if hasattr(x, "device") and getattr(x.device, "type", "") == "cuda":
                                        return x.device
        for attr in ("conv_states", "ssm_states"):
            lst = getattr(cache, attr, None)
            if isinstance(lst, (list, tuple)):
                for t in lst:
                    if t is not None and hasattr(t, "device") and getattr(t.device, "type", "") == "cuda":
                        return t.device
        return None

    def _should_keep_on_gpu(self, cache: Any, est_bytes: int) -> bool:
        if self.offload_cpu is False:
            return True
        if self.offload_cpu is True or str(self.offload_cpu).lower() != "auto":
            return False
        if est_bytes <= 0 or (self._total_gpu_bytes + est_bytes) > self.max_gpu_bytes:
            return False
        dev = self._infer_cache_device(cache)
        snap = VramProbe.snapshot(dev)
        if snap is None or snap.total_gib <= 0.0:
            return False
        gib = float(1024 ** 3)
        eff_free_b = int(snap.raw_free_gib * gib)
        tot_b = int(snap.total_gib * gib)
        return eff_free_b >= max(2 * (1024 ** 3), int(tot_b * 0.25), est_bytes * 6)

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
        old_cb = self._entry_cpu_bytes.pop(key, 0)
        self._total_gpu_bytes = max(0, self._total_gpu_bytes - old_gb)
        self._total_cpu_bytes = max(0, self._total_cpu_bytes - old_cb)
        if not keep_gpu and est_b > 0:
            self._arena.reclaim_for(est_b, exclude=self)
        # Avoid per-tensor `pin_memory=True` (`cudaHostAlloc` per layer tensor stalls Windows/Linux
        # by ~30-50ms per insert!); pageable CPU RAM `.to("cpu", copy=True)` is 20x faster to stage.
        self._entries[key] = _clone_hybrid_cache(cache, device=store_dev, pin_memory=False)
        self._entry_ts[key] = time.monotonic_ns()
        if keep_gpu:
            self._entry_gpu_bytes[key] = est_b
            self._total_gpu_bytes += est_b
        else:
            self._entry_cpu_bytes[key] = est_b
            self._total_cpu_bytes += est_b
        self._entries.move_to_end(key)
        if is_new:
            self._index_add(key)
        while len(self._entries) > self.max_entries or (
            self.max_cpu_bytes > 0 and len(self._entries) > 1 and self._total_cpu_bytes > self.max_cpu_bytes
        ):
            evicted_key, _ = self._entries.popitem(last=False)
            ev_gb = self._entry_gpu_bytes.pop(evicted_key, 0)
            ev_cb = self._entry_cpu_bytes.pop(evicted_key, 0)
            self._entry_ts.pop(evicted_key, None)
            self._total_gpu_bytes = max(0, self._total_gpu_bytes - ev_gb)
            self._total_cpu_bytes = max(0, self._total_cpu_bytes - ev_cb)
            self._index_remove(evicted_key)

    def clear(self) -> None:
        self._entries.clear()
        self._entry_gpu_bytes.clear()
        self._entry_cpu_bytes.clear()
        self._entry_ts.clear()
        self._total_gpu_bytes = 0
        self._total_cpu_bytes = 0
        self._len_fp_index.clear()
        self._sorted_lens.clear()

    @staticmethod
    def auto_detect_shared_prefixes(
        token_id_lists: Sequence[Sequence[int]],
        min_prefix_len: int = 64,
        *,
        align: int = 1,
    ) -> dict[int, int]:
        """Fast O(N log N) LCP scan finding longest prefixes (>= `min_prefix_len`) shared by >= 2 items.

        Returns `{item_idx: shared_prefix_len}` where every returned `shared_prefix_len < len(seq)`.
        """
        n = len(token_id_lists)
        min_pl = max(1, int(min_prefix_len))
        step_align = max(1, int(align))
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
                aligned = (run_min // step_align) * step_align if step_align > 1 else run_min
                if aligned >= min_pl:
                    for pos in range(lo, hi + 1):
                        out[order[pos]] = aligned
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
        chunk_size: int | str = "auto",
        model_adapter: CausalLMAdapter | None = None,
        paged_backend: PagedRadixBackend | None = None,
        hybrid_prefix_cache: HybridPrefixCache | None = None,
    ) -> None:
        self.adapter = model_adapter or auto_model_adapter(model)
        self.device = device
        self._auto_chunk: bool = chunk_size is None or (isinstance(chunk_size, str) and chunk_size.strip().lower() == "auto")
        self.chunk_size = 4096 if self._auto_chunk else max(1, int(chunk_size))
        self._oom_chunk_cap: int = 0
        self._clean_prefills_since_oom: int = 0
        self._clean_prefills_for_recovery: int = 8
        self.paged_backend = (
            None if isinstance(paged_backend, HybridPagedRecurrentBackend) else paged_backend
        )
        self.hybrid_prefix_cache = hybrid_prefix_cache
        self._cu_seqlens_failed: bool = False
        self._cached_packed_varlen_cap: int | None = None

    def _record_clean_prefill(self) -> None:
        """Bounded AIMD recovery so `_oom_chunk_cap` never latches permanently at `64`."""
        if self._oom_chunk_cap <= 0:
            return
        self._clean_prefills_since_oom += 1
        if self._clean_prefills_since_oom >= self._clean_prefills_for_recovery:
            self._clean_prefills_since_oom = 0
            doubled = self._oom_chunk_cap * 2
            base = 4096 if self._auto_chunk else self.chunk_size
            self._oom_chunk_cap = 0 if doubled >= base else doubled

    def on_new_generate_call(self) -> None:
        """Gently relax `_oom_chunk_cap` across `.generate()` calls (zero cross-call latch)."""
        self._clean_prefills_since_oom = 0
        if self._oom_chunk_cap > 0:
            doubled = self._oom_chunk_cap * 2
            base = 4096 if self._auto_chunk else self.chunk_size
            self._oom_chunk_cap = 0 if doubled >= base else doubled

    def _resolve_packed_varlen_cap(self) -> int:
        """Continuous VRAM-proportional packed `cu_seqlens` token cap (honors `VR_VRAM_BUDGET_GB`)."""
        if self._cached_packed_varlen_cap is not None:
            return self._cached_packed_varlen_cap
        base = max(self._effective_chunk_size() * 2, 8192)
        cap = base
        snap = VramProbe.snapshot(self.device)
        if snap is not None and snap.total_gib > 0.0:
            scaled = (int(snap.total_gib * 768.0) // 1024) * 1024
            cap = max(base, min(32768, scaled))
        self._cached_packed_varlen_cap = int(cap)
        return self._cached_packed_varlen_cap

    @property
    def uses_packed_varlen(self) -> bool:
        """True when native packed `cu_seqlens` varlen prefill is active for batched prefill."""
        return (
            bool(getattr(self.adapter, "supports_cu_seqlens_prefill", False))
            and self.paged_backend is None
            and (not self._cu_seqlens_failed)
        )

    def _effective_chunk_size(self) -> int:
        if self._auto_chunk:
            from celeris.model_spec import recommended_prefill_chunk_size

            eff = recommended_prefill_chunk_size(self.adapter, device=self.device, default_chunk=4096)
        else:
            eff = self.chunk_size
        if self._oom_chunk_cap > 0:
            eff = min(eff, self._oom_chunk_cap)
        if bool(getattr(self.adapter, "is_hybrid_attn", False)) and eff > 2048:
            if not _has_fla():
                eff = 2048
        return max(64, int(eff))

    def _reclaim_after_prefill_oom(self) -> None:
        import gc

        try:
            from celeris.memory import get_memory_arena

            get_memory_arena().reclaim_for(256 * 1024 * 1024)
        except Exception:
            pass
        gc.collect()
        try:
            import torch  # type: ignore[import-not-found]

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _make_position_ids(self, pos_2d: Any) -> Any:
        if bool(getattr(self.adapter, "is_mrope", False)):
            return pos_2d.unsqueeze(0).expand(3, -1, -1).contiguous()
        return pos_2d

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
            can_chunk_cont = bool(getattr(self.adapter, "supports_chunked_continuation", True))
            if (
                can_chunk_cont
                and self.hybrid_prefix_cache is not None
                and input_ids is not None
                and inputs_embeds is None
                and bool(getattr(self.adapter, "is_hybrid_attn", False))
            ):
                tok_list = [int(t) for t in input_ids[0].tolist()]
                hit_len, cached_hyb = self.hybrid_prefix_cache.match(tok_list, device=self.device)
                if hit_len > 0 and cached_hyb is not None:
                    prefix_hit = hit_len
                    cache = cached_hyb

        can_chunk_cont = bool(getattr(self.adapter, "supports_chunked_continuation", True))
        h_last = None
        chunks_run = 0
        cur = prefix_hit
        save_prefix_at = (
            int(cache_prefix_len)
            if (
                can_chunk_cont
                and self.hybrid_prefix_cache is not None
                and input_ids is not None
                and inputs_embeds is None
                and 0 < int(cache_prefix_len) < seq_len
                and prefix_hit < int(cache_prefix_len)
                and bool(getattr(self.adapter, "is_hybrid_attn", False))
            )
            else 0
        )
        eff_chunk_size = self._effective_chunk_size() if can_chunk_cont else seq_len
        init_matched_bids: list[int] = list(matched_bids) if self.paged_backend is not None else []
        driver_oom_retried = False
        _ensure_guards_once()
        try:
            with torch.no_grad(), celeris_engine_scope():
                while True:
                    try:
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
                            del h_chunk, emb_c
                            chunks_run += 1
                            cur = end
                        break
                    except Exception as exc:
                        is_drv_oom = is_cuda_driver_oom(exc)
                        can_drv_retry = is_drv_oom and (not driver_oom_retried)
                        if (not is_cuda_oom(exc)) or ((not can_drv_retry) and ((not can_chunk_cont) or eff_chunk_size <= 64)):
                            raise
                        if can_drv_retry:
                            # Driver-level OOM (e.g. Triton `.cubin` load when PyTorch allocator holds cached blocks):
                            # flush caching allocator back to CUDA driver and retry once without shrinking chunk size.
                            driver_oom_retried = True
                        else:
                            # Cleanly rollback partially mutated cache and retry from `prefix_hit` with halved chunk!
                            eff_chunk_size = max(64, eff_chunk_size // 2)
                            self._oom_chunk_cap = (
                                min(self._oom_chunk_cap, eff_chunk_size) if self._oom_chunk_cap > 0 else eff_chunk_size
                            )
                            self._clean_prefills_since_oom = 0
                        if self.paged_backend is not None and isinstance(cache, PagedRadixCache):
                            extra_bids = cache.block_tables[0][len(init_matched_bids) :]
                            if extra_bids:
                                self.paged_backend.block_pool.release(extra_bids)
                            cache = PagedRadixCache(
                                self.paged_backend.block_pool,
                                block_tables=[list(init_matched_bids)],
                                seq_lens=[prefix_hit],
                            )
                            self.paged_backend.bind(cache)
                        else:
                            del cache
                            cache = None
                            if (
                                prefix_hit > 0
                                and self.hybrid_prefix_cache is not None
                                and input_ids is not None
                                and inputs_embeds is None
                            ):
                                tok_list = [int(t) for t in input_ids[0].tolist()]
                                hit_len, cached_hyb = self.hybrid_prefix_cache.match(tok_list, device=self.device)
                                prefix_hit = hit_len if cached_hyb is not None else 0
                                cache = cached_hyb
                            else:
                                prefix_hit = 0
                        h_last = None
                        chunks_run = 0
                        cur = prefix_hit
                        self._reclaim_after_prefill_oom()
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

        self._record_clean_prefill()
        return ChunkedPrefillResult(
            h_last=h_last,
            kv_payload=kv_payload,
            prompt_len=seq_len,
            prefix_hit_tokens=prefix_hit,
            chunks_run=chunks_run,
            rope_delta=int(rope_delta),
        )

    def prefill_continuation(
        self,
        *,
        input_ids: Any | None = None,
        inputs_embeds: Any | None = None,
        start_pos: int,
        init_cache: Any,
        position_ids: Any | None = None,
        rope_delta: int = 0,
        clone_init_cache: bool = True,
        on_chunk: Callable[[int, int, int, Any, Any], None] | None = None,
    ) -> ChunkedPrefillResult:
        """Incrementally prefill tokens `[start_pos : seq_len)` continuing from a `B=1` `init_cache`.

        Accepts the full `input_ids` / `inputs_embeds` sequence (`seq_len > start_pos >= 0`) and
        streams only `[start_pos : seq_len)` in `chunk_size` steps, preserving 100% bit-exact parity
        with full-sequence prefill for Hybrid (Qwen3.5/OLMo/Granite) and Pure-Linear (RWKV-7) models.
        """
        import torch  # type: ignore[import-not-found]

        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("ChunkedPrefillRunner.prefill_continuation requires `input_ids` or `inputs_embeds`")
            if not torch.is_tensor(input_ids):
                input_ids = torch.tensor(list(input_ids), dtype=torch.long)
            if input_ids.ndim == 1:
                input_ids = input_ids.unsqueeze(0)
            seq_len = int(input_ids.shape[1])
            src_embeds = None
        else:
            if inputs_embeds.ndim == 2:
                inputs_embeds = inputs_embeds.unsqueeze(0)
            seq_len = int(inputs_embeds.shape[1])
            src_embeds = inputs_embeds

        sp = int(start_pos)
        if sp < 0 or sp >= seq_len:
            raise ValueError(f"prefill_continuation requires 0 <= start_pos < seq_len (got start_pos={sp}, seq_len={seq_len})")

        if init_cache is None or sp == 0:
            return self.prefill(
                input_ids=input_ids,
                inputs_embeds=src_embeds,
                position_ids=position_ids,
                rope_delta=rope_delta,
                on_chunk=on_chunk,
            )

        cache = _clone_hybrid_cache(init_cache, device=self.device) if clone_init_cache else init_cache
        pos_ids_dev = position_ids.to(self.device) if position_ids is not None else None
        can_chunk_cont = bool(getattr(self.adapter, "supports_chunked_continuation", True))
        eff_chunk_size = self._effective_chunk_size() if can_chunk_cont else (seq_len - sp)

        h_last = None
        chunks_run = 0
        cur = sp
        driver_oom_retried = False
        _ensure_guards_once()
        with torch.no_grad(), celeris_engine_scope():
            while True:
                try:
                    while cur < seq_len:
                        end = min(seq_len, cur + eff_chunk_size)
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
                        h_chunk, cache = self.adapter.forward_decode(
                            inputs_embeds=emb_c,
                            attention_mask=None,
                            position_ids=pos_c,
                            past_key_values=cache,
                            cache_position=cpos_c,
                        )
                        if on_chunk is not None:
                            on_chunk(chunks_run, cur, end, h_chunk, cache)
                        h_last = h_chunk[:, -1:, :].detach()
                        del h_chunk, emb_c
                        chunks_run += 1
                        cur = end
                    break
                except Exception as exc:
                    can_drv_retry = is_cuda_driver_oom(exc) and (not driver_oom_retried) and clone_init_cache
                    if (not is_cuda_oom(exc)) or ((not can_drv_retry) and ((not can_chunk_cont) or (not clone_init_cache) or eff_chunk_size <= 64)):
                        raise
                    if can_drv_retry:
                        driver_oom_retried = True
                    else:
                        eff_chunk_size = max(64, eff_chunk_size // 2)
                        self._oom_chunk_cap = (
                            min(self._oom_chunk_cap, eff_chunk_size) if self._oom_chunk_cap > 0 else eff_chunk_size
                        )
                        self._clean_prefills_since_oom = 0
                    del cache
                    self._reclaim_after_prefill_oom()
                    cache = _clone_hybrid_cache(init_cache, device=self.device)
                    h_last = None
                    chunks_run = 0
                    cur = sp

        assert h_last is not None
        kv_payload: Any = cache if has_recurrent_layers(cache) else extract_kv_pairs(cache)
        self._record_clean_prefill()
        return ChunkedPrefillResult(
            h_last=h_last,
            kv_payload=kv_payload,
            prompt_len=seq_len,
            prefix_hit_tokens=sp,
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
        can_split = bool(getattr(self.adapter, "supports_chunked_continuation", True))
        # Bound total batched tokens `bsz * step_len <= eff_chunk_size` so batched prefill
        # (e.g. B=4 long rubric judge prompts) never spikes activations `B`-fold above the
        # `B=1` profiled prefill budget while retaining full batched GEMM saturation.
        step_len = (
            max(64, int(eff_chunk_size) // max(1, bsz))
            if (bsz > 1 and can_split)
            else max(1, int(eff_chunk_size))
        )
        cur = c_start
        h_last_b: Any = None
        chunks_run = 0
        while cur < c_end:
            end = min(c_end, cur + step_len)
            chunk_ids = torch.stack(
                [r[cur:end].to(self.device, non_blocking=True) for r in span_rows],
                dim=0,
            )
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

    def _prefill_packed_cu_seqlens_once(
        self,
        rows_1d: list[Any],
        *,
        start_pos: int = 0,
        init_cache: Any | None = None,
        prefix_hit_len: int = 0,
    ) -> list[ChunkedPrefillResult]:
        """Single-pass native packed `cu_seqlens` varlen prefill returning `BatchedCacheSlice` payloads."""
        import torch  # type: ignore[import-not-found]

        n_items = len(rows_1d)
        sp = int(start_pos)
        sufs = [r[sp:] if sp > 0 else r for r in rows_1d]
        suf_lens = [int(s.numel()) for s in sufs]
        if any(l <= 0 for l in suf_lens):
            raise ValueError("Packed cu_seqlens prefill requires non-empty suffixes")

        cu_list = [0]
        acc = 0
        for l_i in suf_lens:
            acc += l_i
            cu_list.append(acc)

        packed_ids = torch.cat(
            [s.to(self.device, non_blocking=True) for s in sufs],
            dim=0,
        ).unsqueeze(0)
        cu_seqlens = torch.tensor(cu_list, dtype=torch.long, device=self.device)

        _ensure_guards_once()
        with torch.no_grad(), celeris_engine_scope():
            emb_packed = self.adapter.emb_layer(packed_ids)
            h_packed, out_cache = self.adapter.forward_decode(
                inputs_embeds=emb_packed,
                attention_mask=None,
                position_ids=None,
                past_key_values=init_cache,
                cache_position=None,
                cu_seqlens=cu_seqlens,
            )

        out_res: list[ChunkedPrefillResult] = []
        for i in range(n_items):
            end_pos = cu_list[i + 1] - 1
            h_i = h_packed[:, end_pos : end_pos + 1, :].detach().contiguous()
            kv_p = BatchedCacheSlice(out_cache, row_idx=i, batch_size=n_items, pad_left=0)
            out_res.append(
                ChunkedPrefillResult(
                    h_last=h_i,
                    kv_payload=kv_p,
                    prompt_len=int(rows_1d[i].numel()),
                    prefix_hit_tokens=int(prefix_hit_len),
                    chunks_run=1,
                    rope_delta=0,
                )
            )
        return out_res

    def _prefill_packed_cu_seqlens_group(
        self,
        rows_1d: list[Any],
        *,
        start_pos: int = 0,
        init_cache_factory: Callable[[int], Any] | None = None,
        prefix_hit_len: int = 0,
    ) -> list[ChunkedPrefillResult]:
        """Run native packed `cu_seqlens` varlen prefill (partitioned if huge), with Staircase fallback."""
        n_items = len(rows_1d)
        if n_items <= 1:
            init_c = init_cache_factory(n_items) if init_cache_factory is not None else None
            return self._prefill_zero_pad_staircase(
                rows_1d, start_pos=start_pos, init_cache=init_c, prefix_hit_len=prefix_hit_len
            )
        sp = int(start_pos)
        suf_lens = [max(0, int(r.numel()) - sp) for r in rows_1d]
        packed_cap = self._resolve_packed_varlen_cap()
        if sum(suf_lens) <= packed_cap:
            partitions = [sorted(range(n_items), key=lambda i: suf_lens[i])]
        else:
            # Length-clustered packing: group similar-length suffixes into the same Triton varlen
            # partition to eliminate CTA wave imbalance while preserving exact caller output order.
            order = sorted(range(n_items), key=lambda i: suf_lens[i])
            partitions = []
            cur_part: list[int] = []
            cur_sum = 0
            for idx_i in order:
                sl = suf_lens[idx_i]
                if cur_part and (cur_sum + sl) > packed_cap:
                    partitions.append(cur_part)
                    cur_part = [idx_i]
                    cur_sum = sl
                else:
                    cur_part.append(idx_i)
                    cur_sum += sl
            if cur_part:
                partitions.append(cur_part)

        results: list[ChunkedPrefillResult | None] = [None] * n_items
        for part in partitions:
            sub_rows = [rows_1d[i] for i in part]
            if len(part) == 1:
                if sp == 0 and init_cache_factory is None:
                    results[part[0]] = self.prefill(input_ids=sub_rows[0].unsqueeze(0))
                else:
                    init_c = init_cache_factory(1) if init_cache_factory is not None else None
                    sub_r = self._prefill_zero_pad_staircase(
                        sub_rows, start_pos=sp, init_cache=init_c, prefix_hit_len=prefix_hit_len
                    )
                    results[part[0]] = sub_r[0]
                continue
            if self._cu_seqlens_failed:
                init_c = init_cache_factory(len(part)) if init_cache_factory is not None else None
                sub_r = self._prefill_zero_pad_staircase(
                    sub_rows, start_pos=sp, init_cache=init_c, prefix_hit_len=prefix_hit_len
                )
                for orig_i, r0 in zip(part, sub_r):
                    results[orig_i] = r0
                continue
            try:
                init_c = init_cache_factory(len(part)) if init_cache_factory is not None else None
                sub_r = self._prefill_packed_cu_seqlens_once(
                    sub_rows,
                    start_pos=sp,
                    init_cache=init_c,
                    prefix_hit_len=prefix_hit_len,
                )
                for orig_i, r0 in zip(part, sub_r):
                    results[orig_i] = r0
            except Exception as exc:
                if is_cuda_oom(exc):
                    raise
                self._cu_seqlens_failed = True
                init_c = init_cache_factory(len(part)) if init_cache_factory is not None else None
                sub_r = self._prefill_zero_pad_staircase(
                    sub_rows, start_pos=sp, init_cache=init_c, prefix_hit_len=prefix_hit_len
                )
                for orig_i, r0 in zip(part, sub_r):
                    results[orig_i] = r0
        return [r for r in results if r is not None]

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
        step_len = max(64, int(eff_chunk_size) // max(1, bsz)) if bsz > 1 else max(1, int(eff_chunk_size))

        cache: Any = None
        h_last_batch: Any = None
        chunks_run = 0
        cur = 0
        _ensure_guards_once()
        with torch.no_grad(), celeris_engine_scope():
            while cur < max_len:
                end = min(max_len, cur + step_len)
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

        # Path 1: Dense PagedRadixBackend batched prefill + shared-prefix auto-sharing + batched suffix prefill
        if self.paged_backend is not None:
            bs = self.paged_backend.block_size
            pool = self.paged_backend.block_pool
            eff_chunk_size = self._effective_chunk_size()
            pkeys: list[Sequence[PrefixToken]] = []
            hits: list[int] = []
            matched_bids_list: list[list[int]] = []
            auto_pk_eligible: list[bool] = []
            for i in range(n_items):
                has_custom_pk = prefix_keys is not None and i < len(prefix_keys) and prefix_keys[i] is not None
                pk = prefix_keys[i] if has_custom_pk else [int(x) for x in rows_1d[i].tolist()]
                pkeys.append(pk)
                auto_pk_eligible.append(not has_custom_pk)
                if lens[i] > bs:
                    raw_hit, mbids = self.paged_backend.match_prefix(pk)
                    max_usable = ((lens[i] - 1) // bs) * bs
                    if raw_hit > max_usable:
                        drop_blks = (raw_hit - max_usable) // bs
                        if drop_blks > 0:
                            pool.release(mbids[-drop_blks:])
                            mbids = mbids[:-drop_blks]
                        raw_hit = max_usable
                    hits.append(raw_hit)
                    matched_bids_list.append(mbids)
                else:
                    hits.append(0)
                    matched_bids_list.append([])

            out_paged: list[ChunkedPrefillResult | None] = [None] * n_items
            zero_idxs = [i for i in range(n_items) if hits[i] == 0]

            # 1a. Cold shared-prefix auto-discovery (block-aligned): prefill shared prefix ONCE at B=1,
            #     insert into RadixPrefixTree, and promote all matching cold items into `hit_idxs`.
            auto_zero = [i for i in zero_idxs if auto_pk_eligible[i] and lens[i] > max(32, 2 * bs)]
            if len(auto_zero) >= 2:
                min_pl = max(32, 2 * bs)
                shared_map = HybridPrefixCache.auto_detect_shared_prefixes(
                    [pkeys[i] for i in auto_zero],
                    min_prefix_len=min_pl,
                    align=bs,
                )
                shared_groups: dict[tuple[int, tuple[int, ...]], list[int]] = {}
                for local_idx, plen in shared_map.items():
                    orig_i = auto_zero[local_idx]
                    if plen >= min_pl and (plen % bs) == 0 and plen < lens[orig_i]:
                        gkey = (plen, tuple(int(x) for x in pkeys[orig_i][:plen]))
                        shared_groups.setdefault(gkey, []).append(orig_i)
                for (plen, pkey_tup), grp_orig in shared_groups.items():
                    if len(grp_orig) < 2:
                        continue
                    need_pf_blks = plen // bs
                    if (not pool.allow_grow) and pool.num_free_blocks < (need_pf_blks + 2):
                        continue
                    pf_res = self.prefill(
                        input_ids=rows_1d[grp_orig[0]][:plen].unsqueeze(0),
                        prefix_key=list(pkey_tup),
                        _prematched=(0, []),
                    )
                    pf_bids, _ = pf_res.kv_payload
                    try:
                        for orig_i in grp_orig:
                            raw_hit, mbids = self.paged_backend.match_prefix(pkeys[orig_i])
                            max_usable = ((lens[orig_i] - 1) // bs) * bs
                            if raw_hit > max_usable:
                                drop_blks = (raw_hit - max_usable) // bs
                                if drop_blks > 0:
                                    pool.release(mbids[-drop_blks:])
                                    mbids = mbids[:-drop_blks]
                                raw_hit = max_usable
                            if raw_hit > 0:
                                hits[orig_i] = raw_hit
                                matched_bids_list[orig_i] = mbids
                    finally:
                        # Radix tree + matched items retain their own refs; drop temporary B=1 prefill ref.
                        pool.release(pf_bids)

            zero_idxs = [i for i in range(n_items) if hits[i] == 0]
            hit_idxs = [i for i in range(n_items) if hits[i] > 0]

            def _hoist_bids_gpu(bids_seq: Sequence[int]) -> Any | None:
                if not bids_seq:
                    return None
                return torch.tensor(
                    [int(b) for b in bids_seq],
                    dtype=torch.int32,
                    device=pool.device,
                )

            # 1b. Cold items (`hits[i] == 0`): batched left-padded or staircase prefill -> direct pool scatter
            if len(zero_idxs) >= 2:
                prev_had_susp = hasattr(self.paged_backend, "_hooks_suspended")
                prev_susp = bool(getattr(self.paged_backend, "_hooks_suspended", False))
                self.paged_backend._hooks_suspended = True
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
                        bids_g = _hoist_bids_gpu(bids)
                        try:
                            for l_i, (k_l, v_l) in enumerate(sr.kv_payload):
                                k_sl = k_l[0] if k_l.device == self.device else k_l[0].to(device=self.device)
                                v_sl = v_l[0] if v_l.device == self.device else v_l[0].to(device=self.device)
                                pool.write_slot_tokens(
                                    l_i,
                                    bids,
                                    0,
                                    k_sl,
                                    v_sl,
                                    bids_gpu=bids_g,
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
                        bids_g = _hoist_bids_gpu(bids)
                        try:
                            for l_i, (k_l, v_l) in enumerate(all_pairs):
                                k_sl = k_l[bi, :, pl:, :]
                                v_sl = v_l[bi, :, pl:, :]
                                if k_sl.device != self.device:
                                    k_sl = k_sl.to(device=self.device)
                                if v_sl.device != self.device:
                                    v_sl = v_sl.to(device=self.device)
                                pool.write_slot_tokens(
                                    l_i,
                                    bids,
                                    0,
                                    k_sl,
                                    v_sl,
                                    bids_gpu=bids_g,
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

            # 1c. Warm radix-hit items (`hits[i] > 0`):
            #     (i) Identical shared prefix `(hit_len, matched_bids)` with long suffix (`max_rem > 16`, non-SWA):
            #         gather prefix KV ONCE -> expand DynamicCache -> batched `_prefill_zero_pad_staircase` -> scatter suffix.
            #     (ii) Equal remaining suffix length `rem_len = lens[i] - hits[i]` (`len >= 2`, e.g. warm cache `rem <= 16`):
            #          ONE batched `PagedRadixCache` forward (zero-copy Triton Paged-GQA for `rem <= 16`!).
            #     (iii) Any leftover singletons -> `self.prefill(...)`.
            if hit_idxs:
                rem_hit_idxs: list[int] = []
                text_cfg = getattr(self.adapter, "text_config", None)
                has_swa = bool(
                    getattr(self.adapter, "has_sliding_window", False)
                    or (text_cfg is not None and getattr(text_cfg, "sliding_window", None) is not None)
                )
                by_shared_pf: dict[tuple[int, tuple[int, ...]], list[int]] = {}
                for orig_i in hit_idxs:
                    by_shared_pf.setdefault((hits[orig_i], tuple(matched_bids_list[orig_i])), []).append(orig_i)

                model_dt = getattr(self.adapter, "model_dtype", pool.dtype)
                dyn_tok_budget = max(8192, int(eff_chunk_size) * 4)

                for (hit_len, mbids_tup), grp in by_shared_pf.items():
                    max_rem = max(lens[i] - hit_len for i in grp)
                    if (not has_swa) and len(grp) >= 2 and max_rem > 16:
                        max_slen = max(lens[i] for i in grp)
                        max_sub_b = max(2, dyn_tok_budget // max(1, max_slen))
                        for off_g in range(0, len(grp), max_sub_b):
                            sub_grp = grp[off_g : off_g + max_sub_b]
                            if len(sub_grp) < 2:
                                rem_hit_idxs.extend(sub_grp)
                                continue
                            from transformers.cache_utils import DynamicCache  # type: ignore[import-not-found]

                            mbids_list = list(mbids_tup)
                            n_pf_blks = (hit_len + bs - 1) // bs
                            pf_bids_gpu = (
                                torch.tensor(mbids_list[:n_pf_blks], dtype=torch.long, device=pool.device)
                                if n_pf_blks > 1
                                else None
                            )
                            prefix_cache = DynamicCache()
                            b_sub = len(sub_grp)
                            for l_i in range(pool.n_layers):
                                k1, v1 = pool.gather_slot_kv(
                                    l_i,
                                    mbids_list,
                                    hit_len,
                                    out_dtype=model_dt,
                                    bids_gpu=pf_bids_gpu,
                                )
                                prefix_cache.update(
                                    k1.expand(b_sub, -1, -1, -1),
                                    v1.expand(b_sub, -1, -1, -1),
                                    l_i,
                                )

                            prev_had_susp = hasattr(self.paged_backend, "_hooks_suspended")
                            prev_susp = bool(getattr(self.paged_backend, "_hooks_suspended", False))
                            self.paged_backend._hooks_suspended = True
                            try:
                                stair_res = self._prefill_zero_pad_staircase(
                                    [rows_1d[i] for i in sub_grp],
                                    start_pos=hit_len,
                                    init_cache=prefix_cache,
                                    prefix_hit_len=hit_len,
                                )
                            finally:
                                if prev_had_susp:
                                    self.paged_backend._hooks_suspended = prev_susp
                                else:
                                    try:
                                        delattr(self.paged_backend, "_hooks_suspended")
                                    except Exception:
                                        self.paged_backend._hooks_suspended = False
                                del prefix_cache

                            for bi, orig_i in enumerate(sub_grp):
                                sr = stair_res[bi]
                                slen = lens[orig_i]
                                mbids = matched_bids_list[orig_i]
                                total_blks = (slen + bs - 1) // bs
                                extra_blks = max(0, total_blks - len(mbids))
                                suffix_bids = pool.alloc(extra_blks) if extra_blks > 0 else []
                                bids = list(mbids) + suffix_bids
                                bids_g = _hoist_bids_gpu(bids)
                                try:
                                    for l_i, (k_l, v_l) in enumerate(sr.kv_payload):
                                        k_sl = k_l[0, :, hit_len:, :]
                                        v_sl = v_l[0, :, hit_len:, :]
                                        if k_sl.device != self.device:
                                            k_sl = k_sl.to(device=self.device)
                                        if v_sl.device != self.device:
                                            v_sl = v_sl.to(device=self.device)
                                        pool.write_slot_tokens(
                                            l_i,
                                            bids,
                                            hit_len,
                                            k_sl,
                                            v_sl,
                                            bids_gpu=bids_g,
                                        )
                                except BaseException:
                                    if suffix_bids:
                                        pool.release(suffix_bids)
                                    raise
                                if pkeys[orig_i] and bids:
                                    self.paged_backend.radix_tree.insert_prefix(pkeys[orig_i], bids)
                                out_paged[orig_i] = ChunkedPrefillResult(
                                    h_last=sr.h_last,
                                    kv_payload=(bids, slen),
                                    prompt_len=slen,
                                    prefix_hit_tokens=hit_len,
                                    chunks_run=sr.chunks_run,
                                    rope_delta=sr.rope_delta,
                                )
                            del stair_res
                    else:
                        rem_hit_idxs.extend(grp)

                # Group remaining hit_idxs by exact `rem_len = lens[i] - hits[i]` for batched PagedRadixCache forward
                by_rem_len: dict[int, list[int]] = {}
                for orig_i in rem_hit_idxs:
                    by_rem_len.setdefault(lens[orig_i] - hits[orig_i], []).append(orig_i)

                single_hit_idxs: list[int] = []
                for rem_len, grp in by_rem_len.items():
                    if len(grp) < 2 or rem_len <= 0:
                        single_hit_idxs.extend(grp)
                        continue
                    b_g = len(grp)
                    step_cap = max(1, int(eff_chunk_size) // b_g)
                    # Keep warm suffix chunks <= 16 when rem_len <= 16 so path 1d Triton Paged-GQA runs in 1 step!
                    step_len = rem_len if (rem_len <= 16 and b_g * rem_len <= eff_chunk_size) else min(rem_len, step_cap)
                    init_bids_rows = [list(matched_bids_list[i]) for i in grp]
                    init_hits_rows = [hits[i] for i in grp]
                    b_cache = PagedRadixCache(
                        pool,
                        block_tables=[list(b) for b in init_bids_rows],
                        seq_lens=list(init_hits_rows),
                    )
                    bound_mods = getattr(self.paged_backend, "_bound_modules", None)
                    prev_bound = getattr(bound_mods[0], "_celeris_paged_cache", None) if bound_mods else None
                    prev_had_susp = hasattr(self.paged_backend, "_hooks_suspended")
                    prev_susp = bool(getattr(self.paged_backend, "_hooks_suspended", False))
                    self.paged_backend.bind(b_cache)
                    if prev_had_susp:
                        self.paged_backend._hooks_suspended = False
                    h_last_b: Any = None
                    chunks_run = 0
                    _ensure_guards_once()
                    try:
                        with torch.no_grad(), celeris_engine_scope():
                            off = 0
                            while off < rem_len:
                                step = min(rem_len - off, step_len)
                                chunk_ids = torch.stack(
                                    [
                                        rows_1d[orig_i][hits[orig_i] + off : hits[orig_i] + off + step].to(
                                            self.device, non_blocking=True
                                        )
                                        for orig_i in grp
                                    ],
                                    dim=0,
                                )
                                emb_c = self.adapter.emb_layer(chunk_ids)
                                pos_2d = torch.stack(
                                    [
                                        torch.arange(
                                            hits[orig_i] + off,
                                            hits[orig_i] + off + step,
                                            dtype=torch.long,
                                            device=self.device,
                                        )
                                        for orig_i in grp
                                    ],
                                    dim=0,
                                )
                                pos_c = self._make_position_ids(pos_2d)
                                max_cur = max(hits[orig_i] + off for orig_i in grp)
                                cpos_c = torch.arange(max_cur, max_cur + step, dtype=torch.long, device=self.device)
                                b_cache.begin_step([True] * b_g, step_len=step)
                                h_chunk, b_cache = self.adapter.forward_decode(
                                    inputs_embeds=emb_c,
                                    attention_mask=None,
                                    position_ids=pos_c,
                                    past_key_values=b_cache,
                                    cache_position=cpos_c,
                                )
                                h_last_b = h_chunk[:, -1:, :].detach()
                                del h_chunk, emb_c
                                chunks_run += 1
                                off += step
                    except BaseException:
                        for bi in range(b_g):
                            extra = b_cache.block_tables[bi][len(init_bids_rows[bi]) :]
                            if extra:
                                pool.release(extra)
                        raise
                    finally:
                        self.paged_backend.bind(prev_bound)
                        if prev_had_susp:
                            self.paged_backend._hooks_suspended = prev_susp

                    assert h_last_b is not None
                    for bi, orig_i in enumerate(grp):
                        bids = list(b_cache.block_tables[bi])
                        if pkeys[orig_i] and bids:
                            self.paged_backend.radix_tree.insert_prefix(pkeys[orig_i], bids)
                        out_paged[orig_i] = ChunkedPrefillResult(
                            h_last=h_last_b[bi : bi + 1, :, :].contiguous(),
                            kv_payload=(bids, lens[orig_i]),
                            prompt_len=lens[orig_i],
                            prefix_hit_tokens=hits[orig_i],
                            chunks_run=chunks_run,
                            rope_delta=0,
                        )

                for orig_i in single_hit_idxs:
                    out_paged[orig_i] = self.prefill(
                        input_ids=rows_1d[orig_i].unsqueeze(0),
                        prefix_key=pkeys[orig_i],
                        _prematched=(hits[orig_i], matched_bids_list[orig_i]),
                    )
            return [r for r in out_paged if r is not None]

        # Path 2: Hybrid & pure-recurrent models
        if bool(getattr(self.adapter, "is_hybrid_attn", False)):
            can_chunk_cont = bool(getattr(self.adapter, "supports_chunked_continuation", True))
            if not can_chunk_cont:
                # Models whose cached forward forbids `T > 1` continuation (e.g. FLA Mamba/Mamba2/Mamba3):
                # run single-shot unchunked prefill grouped by exact prompt length (zero multi-step continuation).
                by_len: dict[int, list[int]] = {}
                for i, l_i in enumerate(lens):
                    by_len.setdefault(l_i, []).append(i)
                out_nc: list[ChunkedPrefillResult | None] = [None] * n_items
                _ensure_guards_once()
                with torch.no_grad(), celeris_engine_scope():
                    for g_len, grp_idxs in by_len.items():
                        if len(grp_idxs) == 1:
                            i0 = grp_idxs[0]
                            out_nc[i0] = self.prefill(input_ids=rows_1d[i0].unsqueeze(0))
                        else:
                            grp_rows = [rows_1d[i] for i in grp_idxs]
                            h_last_b, g_cache, ch_n = self._run_chunked_unpadded_span(
                                grp_rows, 0, g_len, None, g_len
                            )
                            for local_r, orig_i in enumerate(grp_idxs):
                                out_nc[orig_i] = self._extract_item_result(
                                    cache=g_cache,
                                    row_idx=local_r,
                                    h_last_row=h_last_b[local_r : local_r + 1],
                                    prompt_len=g_len,
                                    prefix_hit_len=0,
                                    chunks_run=ch_n,
                                )
                            del g_cache, h_last_b
                return [r for r in out_nc if r is not None]

            use_packed = self.uses_packed_varlen
            can_packed_cont = use_packed and bool(
                getattr(self.adapter, "supports_cu_seqlens_continuation", False)
            )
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

                # Group by matched prefix key (None = uncached from pos 0).
                # When multiple items hit DIFFERENT short cached prefixes (<1024 tok or <60% of prompt),
                # avoid shattering a batched prefill into serial B=1 forwards + CPU->GPU clones; keep cached
                # continuation whenever the hit is shared (>=2 items) OR saves substantial context (>=1024 tok & >=60%).
                groups: dict[tuple[int, ...] | None, list[int]] = {}
                for i in range(n_items):
                    groups.setdefault(matched_keys[i], []).append(i)
                if len(groups) > 1:
                    demoted: list[int] = []
                    for pk_c in list(groups.keys()):
                        if pk_c is None:
                            continue
                        g_c = groups[pk_c]
                        if len(g_c) == 1:
                            i0 = g_c[0]
                            hl = len(pk_c)
                            if hl < 1024 or hl * 100 < lens[i0] * 60:
                                demoted.append(i0)
                                groups.pop(pk_c)
                    if demoted:
                        groups.setdefault(None, []).extend(demoted)

                out_hyb: list[ChunkedPrefillResult | None] = [None] * n_items
                for pkey_t, grp_idxs in groups.items():
                    grp_rows = [rows_1d[i] for i in grp_idxs]
                    if pkey_t is None:
                        if len(grp_idxs) == 1:
                            i0 = grp_idxs[0]
                            out_hyb[i0] = self.prefill(input_ids=rows_1d[i0].unsqueeze(0))
                        elif self.uses_packed_varlen:
                            sub_res = self._prefill_packed_cu_seqlens_group(
                                grp_rows, start_pos=0, init_cache_factory=None, prefix_hit_len=0
                            )
                            for i0, r0 in zip(grp_idxs, sub_res):
                                out_hyb[i0] = r0
                        else:
                            sub_res = self._prefill_zero_pad_staircase(
                                grp_rows, start_pos=0, init_cache=None, prefix_hit_len=0
                            )
                            for i0, r0 in zip(grp_idxs, sub_res):
                                out_hyb[i0] = r0
                    else:
                        plen = len(pkey_t)
                        live_c = live_prefix_caches.get(pkey_t)

                        def _make_init(bsz_n: int, _lc: Any = live_c, _pk: tuple[int, ...] = pkey_t) -> Any:
                            if _lc is not None:
                                return _expand_hybrid_cache(_lc, bsz_n, device=self.device)
                            assert self.hybrid_prefix_cache is not None
                            return self.hybrid_prefix_cache.get_expanded(_pk, bsz_n, device=self.device)

                        if can_packed_cont and self.uses_packed_varlen and len(grp_idxs) >= 2:
                            sub_res = self._prefill_packed_cu_seqlens_group(
                                grp_rows,
                                start_pos=plen,
                                init_cache_factory=_make_init,
                                prefix_hit_len=plen,
                            )
                        else:
                            sub_res = self._prefill_zero_pad_staircase(
                                grp_rows,
                                start_pos=plen,
                                init_cache=_make_init(len(grp_idxs)),
                                prefix_hit_len=plen,
                            )
                        for i0, r0 in zip(grp_idxs, sub_res):
                            out_hyb[i0] = r0
                return [r for r in out_hyb if r is not None]

            if use_packed:
                return self._prefill_packed_cu_seqlens_group(
                    rows_1d, start_pos=0, init_cache_factory=None, prefix_hit_len=0
                )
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


def fuse_prefill_dispatch(
    arm_to_prefill_fn: dict[str, Callable[[Any], Any]],
    *,
    arm_key: str = "arm",
) -> Callable[[Any], Any]:
    """Fuse multiple per-arm `prefill_fn` callables into one single-pool continuous-batch dispatcher.

    Eliminates serial `for arm in arms: engine.generate(...)` drain tails and wave-0 restarts:
    pass ALL arms' entries into a single `engine.generate(..., prefill_fn=fuse_prefill_dispatch(arm_fns))`.
    Micro-batches are automatically grouped by `entry[arm_key]`, dispatched to each arm's
    `.prefill_batch_fn` (when present) or single-item `prefill_fn`, and reassembled in exact input order.
    """
    if not isinstance(arm_to_prefill_fn, dict) or not arm_to_prefill_fn:
        raise ValueError("arm_to_prefill_fn must be a non-empty {arm_name: prefill_fn} dict")
    arm_map = {str(k): fn for k, fn in arm_to_prefill_fn.items()}

    def _resolve_arm(entry: Any) -> str:
        if isinstance(entry, dict) and arm_key in entry:
            return str(entry[arm_key])
        if hasattr(entry, arm_key):
            return str(getattr(entry, arm_key))
        raise KeyError(f"fuse_prefill_dispatch: entry missing arm key {arm_key!r}")

    def _prefill_one(entry: Any) -> Any:
        arm = _resolve_arm(entry)
        fn = arm_map.get(arm)
        if fn is None:
            raise KeyError(f"fuse_prefill_dispatch: unknown arm {arm!r} (registered: {sorted(arm_map)})")
        return fn(entry)

    batch_fns = {k: getattr(fn, "prefill_batch_fn", None) for k, fn in arm_map.items()}
    if any(callable(bf) for bf in batch_fns.values()):

        def _prefill_batch(entries: list[Any]) -> list[Any]:
            if not entries:
                return []
            groups: dict[str, list[tuple[int, Any]]] = {}
            for idx, e in enumerate(entries):
                arm = _resolve_arm(e)
                if arm not in arm_map:
                    raise KeyError(f"fuse_prefill_dispatch: unknown arm {arm!r} (registered: {sorted(arm_map)})")
                groups.setdefault(arm, []).append((idx, e))
            out: list[Any] = [None] * len(entries)
            for arm, pairs in groups.items():
                bf = batch_fns.get(arm)
                if callable(bf) and len(pairs) > 1:
                    sub_res = bf([e for _, e in pairs])
                    for (orig_idx, _), slot in zip(pairs, sub_res):
                        out[orig_idx] = slot
                else:
                    fn1 = arm_map[arm]
                    for orig_idx, e in pairs:
                        out[orig_idx] = fn1(e)
            return out

        if all(callable(bf) and bool(getattr(bf, "_celeris_packed_varlen", False)) for bf in batch_fns.values()):
            _prefill_batch._celeris_packed_varlen = True  # type: ignore[attr-defined]
        _prefill_one.prefill_batch_fn = _prefill_batch  # type: ignore[attr-defined]

    return _prefill_one
