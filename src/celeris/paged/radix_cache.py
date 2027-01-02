"""PagedRadixCache and PagedRadixBackend with pinned async metadata staging."""
from __future__ import annotations

from collections import OrderedDict
from typing import Any, Sequence
import weakref

try:
    import torch as _torch  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional dependency
    _torch = None  # type: ignore[assignment]

from celeris.kv_utils import _DynLayerBase, extract_kv_pairs
from celeris.paged.attention import register_paged_attention
from celeris.paged.block_pool import (
    KVBlockPool,
    KVBlockPoolExhaustedError,
    PrefixToken,
    RadixPrefixTree,
    resolve_kv_dtype,
)
from celeris.triton_paged_attn import FlashInferBatchedPagedRunner, flashinfer_available


class _PagedRadixLayer(_DynLayerBase):  # type: ignore[valid-type, misc]
    """HF `DynamicCache`-compatible layer backed by vectorized `KVBlockPool` scatter."""

    is_sliding = False

    def __init__(self, cache: "PagedRadixCache", layer_idx: int) -> None:
        self._cache_ref = weakref.ref(cache)
        self._layer_idx = int(layer_idx)
        self.is_sliding = False
        self.is_initialized = True
        self.dtype = cache.pool.dtype
        self.device = cache.pool.device

    @property
    def _cache(self) -> "PagedRadixCache":
        c = self._cache_ref()
        if c is None:
            raise RuntimeError("PagedRadixCache has already been released")
        return c

    def lazy_initialization(self, key_states: Any, value_states: Any) -> None:
        self.dtype = key_states.dtype
        self.device = key_states.device
        self.is_initialized = True

    def get_max_cache_shape(self) -> int:
        return -1

    @property
    def keys(self) -> Any:
        if len(self._cache.block_tables) == 1:
            return self._cache.pool.gather_slot_kv(
                self._layer_idx, self._cache.block_tables[0], self._cache.seq_lens[0]
            )[0]
        return self._cache.pool.k_pool[self._layer_idx][:1, :, :1, :]

    @property
    def values(self) -> Any:
        if len(self._cache.block_tables) == 1:
            return self._cache.pool.gather_slot_kv(
                self._layer_idx, self._cache.block_tables[0], self._cache.seq_lens[0]
            )[1]
        return self._cache.pool.v_pool[self._layer_idx][:1, :, :1, :]

    def update(self, key_states: Any, value_states: Any, *args: Any, **kwargs: Any) -> tuple[Any, Any]:
        self._cache._append_layer_kv(self._layer_idx, key_states, value_states)
        return key_states, value_states

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        return self.get_seq_length() + int(query_length), 0

    def get_seq_length(self) -> int:
        return max(self._cache.seq_lens) if self._cache.seq_lens else 0

    def crop(self, max_length: int) -> None:
        if self._layer_idx == 0:
            self._cache.crop_all(max_length)

    def batch_repeat_interleave(self, repeats: int) -> None:
        raise NotImplementedError("PagedRadixCache does not support beam repeat_interleave")

    def batch_select_indices(self, indices: Any) -> None:
        if self._layer_idx == 0:
            self._cache.shrink(indices)


class PagedRadixCache:
    """HF `DynamicCache`-compatible paged KV cache with pre-materialized GPU step tables & vectorized scatter."""

    def __init__(
        self,
        pool: KVBlockPool,
        *,
        block_tables: list[list[int]] | None = None,
        seq_lens: list[int] | None = None,
    ) -> None:
        self.pool = pool
        self.block_tables: list[list[int]] = [list(bt) for bt in (block_tables or [])]
        self.seq_lens: list[int] = [int(s) for s in (seq_lens or [])]
        self._step_start_lens: list[int] = list(self.seq_lens)
        self.layer_seq_lens: list[list[int]] | None = None
        self._step_start_layer_lens: list[list[int]] | None = None
        self._step_active: list[bool] | None = None
        self.version: int = 0
        self.layers = [_PagedRadixLayer(self, l_i) for l_i in range(pool.n_layers)]
        self.layer_class_to_replicate = None

        # Pre-materialized GPU tensors for CUDA Graph capture & batched Triton/FlashInfer kernels
        self._step_preallocated: bool = False
        self._step_bucket_b: int = 0
        self._step_len_planned: int = 1
        self.write_bids_gpu: Any | None = None
        self.write_offs_gpu: Any | None = None
        self.block_table_gpu: Any | None = None
        self.seq_lens_gpu: Any | None = None
        self.layer_write_bids_gpu: Any | None = None
        self.layer_write_offs_gpu: Any | None = None
        self.layer_seq_lens_gpu: Any | None = None
        self.kv_indptr_gpu: Any | None = None
        self.kv_indices_gpu: Any | None = None
        self.kv_last_page_len_gpu: Any | None = None
        self._fi_plan_sig: tuple[Any, ...] = ()
        self._fi_runner: FlashInferBatchedPagedRunner | None = None
        self._skip_flashinfer: bool = False

        # Persistent per-shape GPU buffers + event-guarded pinned CPU staging rings (zero sync, zero race!)
        self.addr_version: int = 0
        self._ring_idx: int = 0
        self._layer_ring_idx: int = 0
        self._bt_ring_idx: int = 0
        self._ktok_ring_idx: int = 0
        self._layer_ktok_ring_idx: int = 0
        self._static_meta_bufs: dict[int, tuple[Any, Any, Any, Any]] = {}
        self._meta_pin_bufs: "OrderedDict[int, tuple[Any, Any, list[Any]]]" = OrderedDict()
        self._static_layer_meta_bufs: dict[int, tuple[Any, Any, Any, Any]] = {}
        self._layer_meta_pin_bufs: "OrderedDict[int, tuple[Any, Any, list[Any]]]" = OrderedDict()
        self._static_layer_ktok_bufs: dict[tuple[int, int], tuple[Any, Any]] = {}
        self._layer_ktok_pin_bufs: "OrderedDict[tuple[int, int], tuple[Any, Any, list[Any]]]" = OrderedDict()
        self._bt_pin_bufs: "OrderedDict[tuple[int, int], tuple[Any, Any, Any, Any, list[Any]]]" = OrderedDict()
        self._static_write_bufs: dict[int, tuple[Any, Any]] = {}
        self._static_ktok_bufs: dict[tuple[int, int], tuple[Any, Any]] = {}
        self._ktok_pin_bufs: "OrderedDict[tuple[int, int], tuple[Any, Any, list[Any]]]" = OrderedDict()
        self._max_pin_shapes: int = 4
        self._static_table_bufs: dict[tuple[int, int], tuple[Any, Any]] = {}
        self._bt_version: int = 0
        self._bt_last_internal_ver: int = 0
        self._bt_dirty_rows: set[int] = set()
        self._bt_full_dirty: bool = True
        self._bt_last_synced_tkey: tuple[int, int] | None = None
        self._static_table_ver: dict[tuple[int, int], int] = {}
        self._hwm_max_blks: int = 8

    def _bump_addr_version(self) -> None:
        self.addr_version += 1

    def __len__(self) -> int:
        return len(self.layers)

    def pool_layer_index(self, layer_idx: int) -> int:
        return int(layer_idx)

    def enable_hetero_layer_lens(self) -> list[list[int]]:
        """Materialize per-pool-layer sequence length rows (`[n_pool_layers][B]`) for heterogeneous-length KV."""
        if self.layer_seq_lens is None:
            n_pl = int(self.pool.n_layers)
            self.layer_seq_lens = [list(self.seq_lens) for _ in range(n_pl)]
            self._step_start_layer_lens = [list(self.seq_lens) for _ in range(n_pl)]
        return self.layer_seq_lens

    def slot_layer_seq_len(self, pool_idx: int, slot_idx: int) -> int:
        """Return exact KV length for `(pool_idx, slot_idx)` (supports both uniform and heterogeneous layers)."""
        if self.layer_seq_lens is not None and 0 <= pool_idx < len(self.layer_seq_lens):
            row = self.layer_seq_lens[pool_idx]
            if 0 <= slot_idx < len(row):
                return int(row[slot_idx])
        return int(self.seq_lens[slot_idx])

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if self.layer_seq_lens is not None:
            pidx = self.pool_layer_index(layer_idx)
            if 0 <= pidx < len(self.layer_seq_lens) and self.layer_seq_lens[pidx]:
                return max(self.layer_seq_lens[pidx])
        return max(self.seq_lens) if self.seq_lens else 0

    def get_query_offset(self, layer_idx: int = 0) -> int:
        """Transformers v5 `Cache` protocol: query start offset for causal mask preprocessing."""
        return self.get_seq_length(layer_idx)

    def get_mask_sizes(self, query_length: Any, layer_idx: int = 0) -> tuple[int, int]:
        """Transformers v4/v5 `Cache` protocol: `(kv_length, kv_offset)`."""
        q_len = int(query_length.shape[0]) if hasattr(query_length, "shape") else int(query_length)
        return self.get_seq_length(layer_idx) + q_len, 0

    def get_max_cache_shape(self) -> int:
        return -1

    def update(
        self,
        key_states: Any,
        value_states: Any,
        layer_idx: int,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[Any, Any]:
        return self.layers[layer_idx].update(key_states, value_states)

    def _ensure_slot_blocks_for_step(self, active: Sequence[bool], step_len: int) -> bool:
        """Atomically allocate tail blocks + apply Copy-on-Write BEFORE graph replay."""
        bs = self.pool.block_size
        n_slots = len(self.seq_lens)
        total_need = 0
        cow_dec: dict[int, int] = {}
        for bi in range(n_slots):
            if not active[bi]:
                continue
            cur = self.seq_lens[bi]
            new_len = cur + step_len
            if cur > 0 and (cur % bs) != 0:
                tail_blk_idx = cur // bs
                if tail_blk_idx < len(self.block_tables[bi]):
                    old_bid = self.block_tables[bi][tail_blk_idx]
                    eff_ref = self.pool.ref_counts[old_bid] - cow_dec.get(old_bid, 0)
                    if eff_ref > 1:
                        total_need += 1
                        cow_dec[old_bid] = cow_dec.get(old_bid, 0) + 1
            need_blks = (new_len + bs - 1) // bs
            cur_blks = len(self.block_tables[bi])
            if need_blks > cur_blks:
                total_need += need_blks - cur_blks
        if (not self.pool.allow_grow) and total_need > self.pool.num_free_blocks:
            if self.pool._evict_cb is not None:
                self.pool._evict_cb(total_need - self.pool.num_free_blocks)
            if total_need > self.pool.num_free_blocks:
                raise KVBlockPoolExhaustedError(
                    f"KVBlockPool exhausted: need {total_need} blocks, only "
                    f"{self.pool.num_free_blocks}/{self.pool.num_blocks} free"
                )

        if len(self._step_start_lens) == n_slots:
            self._step_start_lens[:] = self.seq_lens
        else:
            self._step_start_lens = list(self.seq_lens)
        if self.layer_seq_lens is not None:
            self._step_start_layer_lens = [list(row) for row in self.layer_seq_lens]
        bt_mutated = False
        dirty_rows = self._bt_dirty_rows
        for bi in range(n_slots):
            if not active[bi]:
                continue
            cur = self.seq_lens[bi]
            new_len = cur + step_len
            if cur > 0 and (cur % bs) != 0:
                tail_blk_idx = cur // bs
                if tail_blk_idx < len(self.block_tables[bi]):
                    old_bid = self.block_tables[bi][tail_blk_idx]
                    if self.pool.ref_counts[old_bid] > 1:
                        self.block_tables[bi][tail_blk_idx] = self.pool.copy_on_write_block(old_bid, cur % bs)
                        dirty_rows.add(bi)
                        bt_mutated = True
            need_blks = (new_len + bs - 1) // bs
            cur_blks = len(self.block_tables[bi])
            if need_blks > cur_blks:
                self.block_tables[bi].extend(self.pool.alloc(need_blks - cur_blks))
                dirty_rows.add(bi)
                bt_mutated = True
            self.seq_lens[bi] = new_len
            if self.layer_seq_lens is not None:
                for l_row in self.layer_seq_lens:
                    l_row[bi] += step_len
        if bt_mutated:
            self._bt_version += 1
            self._bt_last_internal_ver = self._bt_version
        return bt_mutated

    def _evict_pin_lru(self, cache: "OrderedDict[Any, Any]", *, is_cuda_dev: bool) -> None:
        """Bound pinned non-pageable Host RAM by evicting oldest staging ring shapes once `len > _max_pin_shapes`."""
        cap = max(1, int(getattr(self, "_max_pin_shapes", 4)))
        while len(cache) > cap:
            _, evicted = cache.popitem(last=False)
            if is_cuda_dev and isinstance(evicted, tuple) and evicted:
                evs = evicted[-1]
                if isinstance(evs, list):
                    for ev in evs:
                        if ev is not None:
                            try:
                                if not ev.query():
                                    ev.synchronize()
                            except Exception:
                                pass

    def _get_or_alloc_meta_slab(
        self, pad_b: int, dev: Any, is_cuda_dev: bool
    ) -> tuple[Any, Any, Any, Any, Any, Any, list[Any]]:
        torch = _torch
        if torch is None:
            import torch  # type: ignore[import-not-found]
        meta_entry = self._static_meta_bufs.get(pad_b)
        if meta_entry is None:
            meta_gpu = torch.empty((3, pad_b), dtype=torch.int32, device=dev)
            wb_v = meta_gpu[0]
            wo_v = meta_gpu[1]
            sl_v = meta_gpu[2]
            meta_entry = (meta_gpu, wb_v, wo_v, sl_v)
            self._static_meta_bufs[pad_b] = meta_entry
            self._static_write_bufs[pad_b] = (wb_v, wo_v)
        pin_entry = self._meta_pin_bufs.get(pad_b)
        if pin_entry is None:
            n_slots = 32
            pin_ring = torch.empty((n_slots, 3, pad_b), dtype=torch.int32, pin_memory=is_cuda_dev)
            try:
                pin_np = pin_ring.numpy()
            except Exception:
                pin_np = None
            ev_list: list[Any] = [None] * n_slots
            pin_entry = (pin_ring, pin_np, ev_list)
            self._meta_pin_bufs[pad_b] = pin_entry
            self._evict_pin_lru(self._meta_pin_bufs, is_cuda_dev=is_cuda_dev)
        else:
            self._meta_pin_bufs.move_to_end(pad_b)
        return meta_entry[0], meta_entry[1], meta_entry[2], meta_entry[3], pin_entry[0], pin_entry[1], pin_entry[2]

    def _get_or_alloc_ktok_slab(
        self, k_key: tuple[int, int], dev: Any, is_cuda_dev: bool
    ) -> tuple[Any, Any, Any, Any, list[Any]]:
        """Allocate static GPU `(wb_g, wo_g)` + reusable event-guarded pinned host ring for `k > 1` spec-verify."""
        torch = _torch
        if torch is None:
            import torch  # type: ignore[import-not-found]
        pad_b, k = k_key
        kt_pair = self._static_ktok_bufs.get(k_key)
        if kt_pair is None:
            wb_g = torch.empty((pad_b, k), dtype=torch.long, device=dev)
            wo_g = torch.empty((pad_b, k), dtype=torch.long, device=dev)
            kt_pair = (wb_g, wo_g)
            self._static_ktok_bufs[k_key] = kt_pair
        pin_entry = self._ktok_pin_bufs.get(k_key)
        if pin_entry is None:
            n_slots = 8
            pin_ring = torch.empty((n_slots, 2, pad_b, k), dtype=torch.long, pin_memory=is_cuda_dev)
            try:
                pin_np = pin_ring.numpy()
            except Exception:
                pin_np = None
            ev_list: list[Any] = [None] * n_slots
            pin_entry = (pin_ring, pin_np, ev_list)
            self._ktok_pin_bufs[k_key] = pin_entry
            self._evict_pin_lru(self._ktok_pin_bufs, is_cuda_dev=is_cuda_dev)
        else:
            self._ktok_pin_bufs.move_to_end(k_key)
        return kt_pair[0], kt_pair[1], pin_entry[0], pin_entry[1], pin_entry[2]

    def _get_or_alloc_layer_meta_slab(
        self, pad_b: int, dev: Any, is_cuda_dev: bool
    ) -> tuple[Any, Any, Any, Any, Any, Any, list[Any]]:
        torch = _torch
        if torch is None:
            import torch  # type: ignore[import-not-found]
        n_pl = int(self.pool.n_layers)
        meta_entry = self._static_layer_meta_bufs.get(pad_b)
        if meta_entry is None:
            slab = torch.empty((n_pl, 3, pad_b), dtype=torch.int32, device=dev)
            wb_v = slab[:, 0, :]
            wo_v = slab[:, 1, :]
            sl_v = slab[:, 2, :]
            meta_entry = (slab, wb_v, wo_v, sl_v)
            self._static_layer_meta_bufs[pad_b] = meta_entry
            self.addr_version += 1
        pin_entry = self._layer_meta_pin_bufs.get(pad_b)
        if pin_entry is None:
            n_slots = 16
            pin_ring = torch.empty((n_slots, n_pl, 3, pad_b), dtype=torch.int32, pin_memory=is_cuda_dev)
            try:
                pin_np = pin_ring.numpy()
            except Exception:
                pin_np = None
            ev_list: list[Any] = [None] * n_slots
            pin_entry = (pin_ring, pin_np, ev_list)
            self._layer_meta_pin_bufs[pad_b] = pin_entry
            self._evict_pin_lru(self._layer_meta_pin_bufs, is_cuda_dev=is_cuda_dev)
        else:
            self._layer_meta_pin_bufs.move_to_end(pad_b)
        return meta_entry[0], meta_entry[1], meta_entry[2], meta_entry[3], pin_entry[0], pin_entry[1], pin_entry[2]

    def _get_or_alloc_layer_ktok_slab(
        self, lk_key: tuple[int, int], dev: Any, is_cuda_dev: bool
    ) -> tuple[Any, Any, Any, Any, list[Any]]:
        torch = _torch
        if torch is None:
            import torch  # type: ignore[import-not-found]
        pad_b, k = lk_key
        n_pl = int(self.pool.n_layers)
        lkt_pair = self._static_layer_ktok_bufs.get(lk_key)
        if lkt_pair is None:
            lkt_pair = (
                torch.empty((n_pl, pad_b, k), dtype=torch.long, device=dev),
                torch.empty((n_pl, pad_b, k), dtype=torch.long, device=dev),
            )
            self._static_layer_ktok_bufs[lk_key] = lkt_pair
            self.addr_version += 1
        pin_entry = self._layer_ktok_pin_bufs.get(lk_key)
        if pin_entry is None:
            n_slots = 8
            pin_ring = torch.empty((n_slots, 2, n_pl, pad_b, k), dtype=torch.long, pin_memory=is_cuda_dev)
            try:
                pin_np = pin_ring.numpy()
            except Exception:
                pin_np = None
            ev_list: list[Any] = [None] * n_slots
            pin_entry = (pin_ring, pin_np, ev_list)
            self._layer_ktok_pin_bufs[lk_key] = pin_entry
            self._evict_pin_lru(self._layer_ktok_pin_bufs, is_cuda_dev=is_cuda_dev)
        else:
            self._layer_ktok_pin_bufs.move_to_end(lk_key)
        return lkt_pair[0], lkt_pair[1], pin_entry[0], pin_entry[1], pin_entry[2]

    def _get_or_alloc_bt_slab(
        self,
        tkey: tuple[int, int],
        dev: Any,
        dummy: int,
        is_cuda_dev: bool,
        seq_lens_view: Any,
    ) -> tuple[Any, Any, Any, Any, Any, list[Any], bool]:
        torch = _torch
        if torch is None:
            import torch  # type: ignore[import-not-found]
        pad_b, max_blks = tkey
        prev_t = self._static_table_bufs.get(tkey)
        created = False
        if prev_t is None:
            bt_gpu = torch.full((pad_b, max_blks), dummy, dtype=torch.int32, device=dev)
            self._static_table_bufs[tkey] = (bt_gpu, seq_lens_view)
            created = True
        else:
            bt_gpu = prev_t[0]
            if int(prev_t[1].data_ptr()) != int(seq_lens_view.data_ptr()):
                self._static_table_bufs[tkey] = (bt_gpu, seq_lens_view)
                self.addr_version += 1
        pin_entry = self._bt_pin_bufs.get(tkey)
        if pin_entry is None:
            n_bt_slots = 8
            bt_cpu = torch.full((pad_b, max_blks), dummy, dtype=torch.int32)
            bt_pin = torch.full((n_bt_slots, pad_b, max_blks), dummy, dtype=torch.int32, pin_memory=is_cuda_dev)
            try:
                bt_cpu_np = bt_cpu.numpy()
                bt_pin_np = bt_pin.numpy()
            except Exception:
                bt_cpu_np = None
                bt_pin_np = None
            bt_evs: list[Any] = [None] * n_bt_slots
            pin_entry = (bt_cpu, bt_cpu_np, bt_pin, bt_pin_np, bt_evs)
            self._bt_pin_bufs[tkey] = pin_entry
            self._evict_pin_lru(self._bt_pin_bufs, is_cuda_dev=is_cuda_dev)
        else:
            self._bt_pin_bufs.move_to_end(tkey)
        return bt_gpu, pin_entry[0], pin_entry[1], pin_entry[2], pin_entry[3], pin_entry[4], created

    def _stage_uniform_meta(
        self,
        active: Sequence[bool],
        bsz: int,
        pad_b: int,
        bs: int,
        dev: Any,
        dummy: int,
        is_cuda_dev: bool,
    ) -> Any:
        """Stage uniform `write_bids_gpu`, `write_offs_gpu`, and `seq_lens_gpu` via pinned async DMA."""
        torch = _torch
        if torch is None:
            import torch  # type: ignore[import-not-found]

        meta_gpu, wb_view, wo_view, sl_view, pin_ring, pin_np, meta_evs = self._get_or_alloc_meta_slab(
            pad_b, dev, is_cuda_dev
        )
        n_meta_slots = len(meta_evs)
        ring = self._ring_idx % n_meta_slots
        self._ring_idx = (ring + 1) % n_meta_slots
        if is_cuda_dev:
            prev_ev = meta_evs[ring]
            if prev_ev is not None and not prev_ev.query():
                prev_ev.synchronize()
        bt_all = self.block_tables
        start_lens = self._step_start_lens
        cur_lens = self.seq_lens

        if self._step_len_planned == 1:
            if pin_np is not None:
                slab = pin_np[ring]
                w_b, w_o, s_l = slab[0], slab[1], slab[2]
                for bi in range(bsz):
                    if active[bi]:
                        pos = start_lens[bi]
                        w_b[bi] = bt_all[bi][pos // bs]
                        w_o[bi] = pos % bs
                    else:
                        w_b[bi] = dummy
                        w_o[bi] = 0
                    sl = cur_lens[bi]
                    s_l[bi] = sl if sl > 0 else 1
                if pad_b > bsz:
                    w_b[bsz:pad_b] = dummy
                    w_o[bsz:pad_b] = 0
                    s_l[bsz:pad_b] = 1
            else:
                slab_t = pin_ring[ring]
                for bi in range(bsz):
                    if active[bi]:
                        pos = start_lens[bi]
                        slab_t[0, bi] = bt_all[bi][pos // bs]
                        slab_t[1, bi] = pos % bs
                    else:
                        slab_t[0, bi] = dummy
                        slab_t[1, bi] = 0
                    sl = cur_lens[bi]
                    slab_t[2, bi] = sl if sl > 0 else 1
                if pad_b > bsz:
                    slab_t[0, bsz:pad_b].fill_(dummy)
                    slab_t[1, bsz:pad_b].zero_()
                    slab_t[2, bsz:pad_b].fill_(1)
            meta_gpu.copy_(pin_ring[ring], non_blocking=is_cuda_dev)
            if is_cuda_dev:
                ev = meta_evs[ring]
                if ev is None:
                    ev = torch.cuda.Event()
                    meta_evs[ring] = ev
                ev.record()
            self.write_bids_gpu = wb_view
            self.write_offs_gpu = wo_view
            self.seq_lens_gpu = sl_view
            return sl_view

        # Multi-token spec-verify (`k > 1`): stage through reusable event-guarded pinned host buffers
        # so `non_blocking=True` is genuinely async with zero pageable temp allocations!
        k = self._step_len_planned
        wb_g, wo_g, kt_pin_ring, kt_pin_np, kt_evs = self._get_or_alloc_ktok_slab((pad_b, k), dev, is_cuda_dev)
        kt_ring = self._ktok_ring_idx % len(kt_evs)
        self._ktok_ring_idx = (kt_ring + 1) % len(kt_evs)
        if is_cuda_dev:
            prev_kev = kt_evs[kt_ring]
            if prev_kev is not None and not prev_kev.query():
                prev_kev.synchronize()
        if kt_pin_np is not None:
            wb_dst = kt_pin_np[kt_ring, 0]
            wo_dst = kt_pin_np[kt_ring, 1]
            for bi in range(bsz):
                if active[bi]:
                    base_p = start_lens[bi]
                    bt = bt_all[bi]
                    for j in range(k):
                        p = base_p + j
                        wb_dst[bi, j] = bt[p // bs]
                        wo_dst[bi, j] = p % bs
                else:
                    wb_dst[bi, :] = dummy
                    wo_dst[bi, :] = 0
            if pad_b > bsz:
                wb_dst[bsz:pad_b, :] = dummy
                wo_dst[bsz:pad_b, :] = 0
        else:
            wb_dst_t = kt_pin_ring[kt_ring, 0]
            wo_dst_t = kt_pin_ring[kt_ring, 1]
            for bi in range(bsz):
                if active[bi]:
                    base_p = start_lens[bi]
                    bt = bt_all[bi]
                    for j in range(k):
                        p = base_p + j
                        wb_dst_t[bi, j] = bt[p // bs]
                        wo_dst_t[bi, j] = p % bs
                else:
                    wb_dst_t[bi].fill_(dummy)
                    wo_dst_t[bi].zero_()
            if pad_b > bsz:
                wb_dst_t[bsz:pad_b].fill_(dummy)
                wo_dst_t[bsz:pad_b].zero_()
        wb_g.copy_(kt_pin_ring[kt_ring, 0], non_blocking=is_cuda_dev)
        wo_g.copy_(kt_pin_ring[kt_ring, 1], non_blocking=is_cuda_dev)
        if is_cuda_dev:
            ev_k = kt_evs[kt_ring]
            if ev_k is None:
                ev_k = torch.cuda.Event()
                kt_evs[kt_ring] = ev_k
            ev_k.record()
        self.write_bids_gpu = wb_g
        self.write_offs_gpu = wo_g

        if pin_np is not None:
            s_l = pin_np[ring, 2]
            for bi in range(bsz):
                sl = cur_lens[bi]
                s_l[bi] = sl if sl > 0 else 1
            if pad_b > bsz:
                s_l[bsz:pad_b] = 1
        else:
            slab_sl = pin_ring[ring, 2]
            for bi in range(bsz):
                sl = cur_lens[bi]
                slab_sl[bi] = sl if sl > 0 else 1
            if pad_b > bsz:
                slab_sl[bsz:pad_b].fill_(1)
        sl_view.copy_(pin_ring[ring, 2], non_blocking=is_cuda_dev)
        if is_cuda_dev:
            ev = meta_evs[ring]
            if ev is None:
                ev = torch.cuda.Event()
                meta_evs[ring] = ev
            ev.record()
        self.seq_lens_gpu = sl_view
        return sl_view

    def _stage_hetero_layer_meta(
        self,
        active: Sequence[bool],
        bsz: int,
        pad_b: int,
        bs: int,
        dev: Any,
        dummy: int,
        is_cuda_dev: bool,
    ) -> None:
        """Stage heterogeneous per-layer KV metadata (`FastV` / `PyramidDrop`) via pinned async DMA."""
        if self.layer_seq_lens is None or self._step_start_layer_lens is None:
            self.layer_write_bids_gpu = None
            self.layer_write_offs_gpu = None
            self.layer_seq_lens_gpu = None
            return

        torch = _torch
        if torch is None:
            import torch  # type: ignore[import-not-found]

        bt_all = self.block_tables
        n_pl = int(self.pool.n_layers)
        l_slab, l_wb, l_wo, l_sl, l_pin_ring, l_pin_np, l_evs = self._get_or_alloc_layer_meta_slab(
            pad_b, dev, is_cuda_dev
        )
        l_ring = self._layer_ring_idx % len(l_evs)
        self._layer_ring_idx = (l_ring + 1) % len(l_evs)
        if is_cuda_dev:
            prev_lev = l_evs[l_ring]
            if prev_lev is not None and not prev_lev.query():
                prev_lev.synchronize()

        if self._step_len_planned == 1:
            if l_pin_np is not None:
                l_dst = l_pin_np[l_ring]
                for li in range(n_pl):
                    st_l = self._step_start_layer_lens[li]
                    cu_l = self.layer_seq_lens[li]
                    for bi in range(bsz):
                        if active[bi]:
                            p_li = st_l[bi]
                            l_dst[li, 0, bi] = bt_all[bi][p_li // bs]
                            l_dst[li, 1, bi] = p_li % bs
                        else:
                            l_dst[li, 0, bi] = dummy
                            l_dst[li, 1, bi] = 0
                        sl_li = cu_l[bi]
                        l_dst[li, 2, bi] = sl_li if sl_li > 0 else 1
                    if pad_b > bsz:
                        l_dst[li, 0, bsz:pad_b] = dummy
                        l_dst[li, 1, bsz:pad_b] = 0
                        l_dst[li, 2, bsz:pad_b] = 1
            else:
                l_dst_t = l_pin_ring[l_ring]
                for li in range(n_pl):
                    st_l = self._step_start_layer_lens[li]
                    cu_l = self.layer_seq_lens[li]
                    for bi in range(bsz):
                        if active[bi]:
                            p_li = st_l[bi]
                            l_dst_t[li, 0, bi] = bt_all[bi][p_li // bs]
                            l_dst_t[li, 1, bi] = p_li % bs
                        else:
                            l_dst_t[li, 0, bi] = dummy
                            l_dst_t[li, 1, bi] = 0
                        sl_li = cu_l[bi]
                        l_dst_t[li, 2, bi] = sl_li if sl_li > 0 else 1
                    if pad_b > bsz:
                        l_dst_t[li, 0, bsz:pad_b].fill_(dummy)
                        l_dst_t[li, 1, bsz:pad_b].zero_()
                        l_dst_t[li, 2, bsz:pad_b].fill_(1)
            l_slab.copy_(l_pin_ring[l_ring], non_blocking=is_cuda_dev)
            if is_cuda_dev:
                ev_l = l_evs[l_ring]
                if ev_l is None:
                    ev_l = torch.cuda.Event()
                    l_evs[l_ring] = ev_l
                ev_l.record()
            self.layer_write_bids_gpu = l_wb
            self.layer_write_offs_gpu = l_wo
            self.layer_seq_lens_gpu = l_sl
            return

        k = self._step_len_planned
        lwb_g, lwo_g, lkt_pin, lkt_np, lkt_evs = self._get_or_alloc_layer_ktok_slab((pad_b, k), dev, is_cuda_dev)
        lk_ring = self._layer_ktok_ring_idx % len(lkt_evs)
        self._layer_ktok_ring_idx = (lk_ring + 1) % len(lkt_evs)
        if is_cuda_dev:
            prev_lkev = lkt_evs[lk_ring]
            if prev_lkev is not None and not prev_lkev.query():
                prev_lkev.synchronize()
        for li in range(n_pl):
            st_l = self._step_start_layer_lens[li]
            cu_l = self.layer_seq_lens[li]
            for bi in range(pad_b):
                if bi < bsz and active[bi]:
                    bp_li = st_l[bi]
                    bt = bt_all[bi]
                    if lkt_np is not None:
                        for j in range(k):
                            p_j = bp_li + j
                            lkt_np[lk_ring, 0, li, bi, j] = bt[p_j // bs]
                            lkt_np[lk_ring, 1, li, bi, j] = p_j % bs
                    else:
                        for j in range(k):
                            p_j = bp_li + j
                            lkt_pin[lk_ring, 0, li, bi, j] = bt[p_j // bs]
                            lkt_pin[lk_ring, 1, li, bi, j] = p_j % bs
                else:
                    if lkt_np is not None:
                        lkt_np[lk_ring, 0, li, bi, :] = dummy
                        lkt_np[lk_ring, 1, li, bi, :] = 0
                    else:
                        lkt_pin[lk_ring, 0, li, bi].fill_(dummy)
                        lkt_pin[lk_ring, 1, li, bi].zero_()
                sl_val = cu_l[bi] if (bi < bsz and cu_l[bi] > 0) else 1
                if l_pin_np is not None:
                    l_pin_np[l_ring, li, 2, bi] = sl_val
                else:
                    l_pin_ring[l_ring, li, 2, bi] = sl_val
        lwb_g.copy_(lkt_pin[lk_ring, 0], non_blocking=is_cuda_dev)
        lwo_g.copy_(lkt_pin[lk_ring, 1], non_blocking=is_cuda_dev)
        l_sl.copy_(l_pin_ring[l_ring, :, 2, :], non_blocking=is_cuda_dev)
        if is_cuda_dev:
            ev_lk = lkt_evs[lk_ring]
            if ev_lk is None:
                ev_lk = torch.cuda.Event()
                lkt_evs[lk_ring] = ev_lk
            ev_lk.record()
            ev_l = l_evs[l_ring]
            if ev_l is None:
                ev_l = torch.cuda.Event()
                l_evs[l_ring] = ev_l
            ev_l.record()
        self.layer_write_bids_gpu = lwb_g
        self.layer_write_offs_gpu = lwo_g
        self.layer_seq_lens_gpu = l_sl

    def _sync_block_table(
        self,
        bsz: int,
        pad_b: int,
        bs: int,
        dev: Any,
        dummy: int,
        is_cuda_dev: bool,
        sl_view: Any,
        need_fi: bool,
    ) -> bool:
        """Build or incrementally sync `block_table_gpu`; returns True if steady-state fast-exit succeeded."""
        torch = _torch
        if torch is None:
            import torch  # type: ignore[import-not-found]

        bt_all = self.block_tables
        cur_lens = self.seq_lens
        raw_max_blks = max(1, max((len(bt) for bt in bt_all), default=1))
        if is_cuda_dev:
            pow2_blks = max(8, 1 << (raw_max_blks - 1).bit_length())
            if pow2_blks > self._hwm_max_blks:
                self._hwm_max_blks = pow2_blks
            max_blks = self._hwm_max_blks
        else:
            max_blks = raw_max_blks
        tkey = (pad_b, max_blks)
        prev_t = self._static_table_bufs.get(tkey)
        bt_up_to_date = (prev_t is not None) and (self._static_table_ver.get(tkey) == self._bt_version)

        if bt_up_to_date and not need_fi:
            self.block_table_gpu = prev_t[0]
            self.kv_indptr_gpu = None
            self.kv_indices_gpu = None
            self.kv_last_page_len_gpu = None
            self._fi_plan_sig = ()
            return True

        bt_gpu, bt_cpu, bt_cpu_np, bt_pin, _bt_pin_np, bt_evs, created_bt = self._get_or_alloc_bt_slab(
            tkey, dev, dummy, is_cuda_dev, sl_view
        )
        if not bt_up_to_date:
            bt_ring = self._bt_ring_idx % len(bt_evs)
            self._bt_ring_idx = (bt_ring + 1) % len(bt_evs)
            if is_cuda_dev:
                prev_bt_ev = bt_evs[bt_ring]
                if prev_bt_ev is not None and not prev_bt_ev.query():
                    prev_bt_ev.synchronize()
            can_incremental = (
                (not created_bt)
                and (not self._bt_full_dirty)
                and (tkey == self._bt_last_synced_tkey)
                and bool(self._bt_dirty_rows)
            )
            if can_incremental:
                dirty = self._bt_dirty_rows
                r_lo = pad_b
                r_hi = -1
                if bt_cpu_np is not None:
                    for bi in dirty:
                        if 0 <= bi < bsz:
                            sl = cur_lens[bi]
                            if sl > 0:
                                n_used = (sl + bs - 1) // bs
                                bt_used = bt_all[bi][:n_used]
                                n_u = len(bt_used)
                                bt_cpu_np[bi, :n_u] = bt_used
                                if n_u < max_blks:
                                    bt_cpu_np[bi, n_u:] = dummy
                            else:
                                bt_cpu_np[bi, :] = dummy
                            if bi < r_lo:
                                r_lo = bi
                            if bi > r_hi:
                                r_hi = bi
                else:
                    for bi in dirty:
                        if 0 <= bi < bsz:
                            sl = cur_lens[bi]
                            if sl > 0:
                                n_used = (sl + bs - 1) // bs
                                bt_used = bt_all[bi][:n_used]
                                for ci, bid in enumerate(bt_used):
                                    bt_cpu[bi, ci] = bid
                                if len(bt_used) < max_blks:
                                    bt_cpu[bi, len(bt_used) :].fill_(dummy)
                            else:
                                bt_cpu[bi].fill_(dummy)
                            if bi < r_lo:
                                r_lo = bi
                            if bi > r_hi:
                                r_hi = bi
                if r_lo <= r_hi:
                    bt_pin[bt_ring, r_lo : r_hi + 1].copy_(bt_cpu[r_lo : r_hi + 1])
                    bt_gpu[r_lo : r_hi + 1].copy_(bt_pin[bt_ring, r_lo : r_hi + 1], non_blocking=is_cuda_dev)
                    if is_cuda_dev:
                        ev_b = bt_evs[bt_ring]
                        if ev_b is None:
                            ev_b = torch.cuda.Event()
                            bt_evs[bt_ring] = ev_b
                        ev_b.record()
            else:
                if bt_cpu_np is not None:
                    for bi in range(pad_b):
                        if bi < bsz and cur_lens[bi] > 0:
                            sl = cur_lens[bi]
                            n_used = (sl + bs - 1) // bs
                            bt_used = bt_all[bi][:n_used]
                            n_u = len(bt_used)
                            bt_cpu_np[bi, :n_u] = bt_used
                            if n_u < max_blks:
                                bt_cpu_np[bi, n_u:] = dummy
                        else:
                            bt_cpu_np[bi, :] = dummy
                else:
                    for bi in range(pad_b):
                        if bi < bsz and cur_lens[bi] > 0:
                            sl = cur_lens[bi]
                            n_used = (sl + bs - 1) // bs
                            bt_used = bt_all[bi][:n_used]
                            for ci, bid in enumerate(bt_used):
                                bt_cpu[bi, ci] = bid
                            if len(bt_used) < max_blks:
                                bt_cpu[bi, len(bt_used) :].fill_(dummy)
                        else:
                            bt_cpu[bi].fill_(dummy)
                bt_pin[bt_ring].copy_(bt_cpu)
                bt_gpu.copy_(bt_pin[bt_ring], non_blocking=is_cuda_dev)
                if is_cuda_dev:
                    ev_b = bt_evs[bt_ring]
                    if ev_b is None:
                        ev_b = torch.cuda.Event()
                        bt_evs[bt_ring] = ev_b
                    ev_b.record()
            self._static_table_ver[tkey] = self._bt_version
            self._bt_last_synced_tkey = tkey
            self._bt_full_dirty = False
            self._bt_dirty_rows.clear()

        self.block_table_gpu = bt_gpu
        return False

    def _stage_flashinfer_csr(
        self,
        bsz: int,
        pad_b: int,
        bs: int,
        dev: Any,
        dummy: int,
        need_fi: bool,
    ) -> None:
        """Build FlashInfer CSR page descriptors when enabled, else clear CSR references."""
        if not need_fi:
            self.kv_indptr_gpu = None
            self.kv_indices_gpu = None
            self.kv_last_page_len_gpu = None
            self._fi_plan_sig = ()
            return

        torch = _torch
        if torch is None:
            import torch  # type: ignore[import-not-found]

        bt_all = self.block_tables
        cur_lens = self.seq_lens
        sl_sig: list[int] = []
        indptr: list[int] = [0]
        indices: list[int] = []
        last_page: list[int] = []
        for bi in range(pad_b):
            if bi < bsz and cur_lens[bi] > 0:
                sl = cur_lens[bi]
                sl_sig.append(sl)
                n_used = (sl + bs - 1) // bs
                indices.extend(bt_all[bi][:n_used])
                indptr.append(len(indices))
                rem = sl % bs
                last_page.append(bs if rem == 0 else rem)
            else:
                sl_sig.append(1)
                indices.append(dummy)
                indptr.append(len(indices))
                last_page.append(1)
        self.kv_indptr_gpu = torch.tensor(indptr, dtype=torch.int32, device=dev)
        self.kv_indices_gpu = torch.tensor(indices, dtype=torch.int32, device=dev)
        self.kv_last_page_len_gpu = torch.tensor(last_page, dtype=torch.int32, device=dev)
        self._fi_plan_sig = (pad_b, tuple(sl_sig), len(indices))

    def begin_step(
        self,
        active_mask: Sequence[bool] | None = None,
        *,
        step_len: int = 1,
        bucket_b: int | None = None,
    ) -> list[int]:
        """Pre-allocate blocks and stage GPU step metadata via a zero-sync pinned ring buffer."""
        bsz = len(self.seq_lens)
        if active_mask is None:
            active: Sequence[bool] = [True] * bsz
        elif isinstance(active_mask, list):
            active = active_mask
        else:
            active = [bool(x) for x in active_mask]
        snapshot = list(self.seq_lens)
        eff_step_len = max(1, int(step_len))
        self._ensure_slot_blocks_for_step(active, eff_step_len)
        self._step_active = list(active)
        self._step_len_planned = eff_step_len
        if self._bt_version != self._bt_last_internal_ver:
            self._bt_full_dirty = True
            self._bt_last_internal_ver = self._bt_version

        pad_b = max(bsz, int(bucket_b or bsz))
        self._step_bucket_b = pad_b
        bs = self.pool.block_size
        dev = self.pool.device
        dummy = self.pool.dummy_block_id
        is_cuda_dev = getattr(dev, "type", str(dev)).lower().startswith("cuda")

        sl_view = self._stage_uniform_meta(active, bsz, pad_b, bs, dev, dummy, is_cuda_dev)
        self._stage_hetero_layer_meta(active, bsz, pad_b, bs, dev, dummy, is_cuda_dev)
        need_fi = (
            (self.layer_seq_lens is None)
            and (not self._skip_flashinfer)
            and ((not is_cuda_dev) or flashinfer_available())
        )
        fast_exit = self._sync_block_table(bsz, pad_b, bs, dev, dummy, is_cuda_dev, sl_view, need_fi)
        if not fast_exit:
            self._stage_flashinfer_csr(bsz, pad_b, bs, dev, dummy, need_fi)
        self._step_preallocated = True
        return snapshot

    def _append_layer_kv(self, layer_idx: int, key_states: Any, value_states: Any) -> None:
        bsz = int(key_states.shape[0])
        step_len = int(key_states.shape[-2])

        if (
            self._step_preallocated
            and self.write_bids_gpu is not None
            and self.write_offs_gpu is not None
            and bsz == self._step_bucket_b
            and step_len == self._step_len_planned
        ):
            wb_g = self.layer_write_bids_gpu[layer_idx] if self.layer_write_bids_gpu is not None else self.write_bids_gpu
            wo_g = self.layer_write_offs_gpu[layer_idx] if self.layer_write_offs_gpu is not None else self.write_offs_gpu
            if step_len == 1:
                self.pool.scatter_batch_1tok(layer_idx, wb_g, wo_g, key_states, value_states)
            else:
                self.pool.scatter_batch_ktok(layer_idx, wb_g, wo_g, key_states, value_states)
            return

        if self._step_preallocated:
            raise RuntimeError(
                f"PagedRadixCache._append_layer_kv step shape mismatch: "
                f"key_states bsz={bsz}, step_len={step_len} vs "
                f"_step_bucket_b={self._step_bucket_b}, _step_len_planned={self._step_len_planned} "
                f"(n_real={len(self.block_tables)})"
            )

        n_real = len(self.block_tables)
        n_eff = min(bsz, n_real)
        active = [True] * n_eff
        if layer_idx == 0:
            self._ensure_slot_blocks_for_step(active, step_len)
        for bi in range(n_eff):
            start_pos = (
                self._step_start_layer_lens[layer_idx][bi]
                if (self._step_start_layer_lens is not None and layer_idx < len(self._step_start_layer_lens))
                else self._step_start_lens[bi]
            )
            self.pool.write_slot_tokens(
                layer_idx,
                self.block_tables[bi],
                start_pos,
                key_states[bi],
                value_states[bi],
            )

    def rollback_to(self, target_lens: Sequence[int]) -> None:
        """O(1) rollback of per-slot lengths (uniform or heterogeneous per-layer) and tail block release."""
        bs = self.pool.block_size
        old_max = list(self.seq_lens)
        for bi, tgt in enumerate(target_lens):
            tgt_i = max(0, int(tgt))
            delta = tgt_i - old_max[bi]
            self.seq_lens[bi] = tgt_i
            if self.layer_seq_lens is not None:
                for l_row in self.layer_seq_lens:
                    l_row[bi] = max(0, min(tgt_i, l_row[bi] + delta))
            keep_blks = (tgt_i + bs - 1) // bs if tgt_i > 0 else 0
            if len(self.block_tables[bi]) > keep_blks:
                drop = self.block_tables[bi][keep_blks:]
                del self.block_tables[bi][keep_blks:]
                self.pool.release(drop)
        self._step_start_lens = list(self.seq_lens)
        if self.layer_seq_lens is not None:
            self._step_start_layer_lens = [list(row) for row in self.layer_seq_lens]
        self._step_preallocated = False
        self._bt_full_dirty = True
        self._bt_dirty_rows.clear()
        self._bt_version += 1
        self._bt_last_internal_ver = self._bt_version

    def crop_all(self, max_length: int) -> None:
        new_lens = []
        for cur in self.seq_lens:
            tgt = (cur - abs(max_length)) if max_length < 0 else min(cur, int(max_length))
            new_lens.append(max(0, tgt))
        self.rollback_to(new_lens)

    def shrink(self, keep_idx: Any) -> None:
        keep_list = keep_idx.tolist() if hasattr(keep_idx, "tolist") else [int(x) for x in keep_idx]
        keep_set = set(keep_list)
        for bi, bt in enumerate(self.block_tables):
            if bi not in keep_set:
                self.pool.release(bt)
        self.block_tables = [self.block_tables[bi] for bi in keep_list]
        self.seq_lens = [self.seq_lens[bi] for bi in keep_list]
        self._step_start_lens = list(self.seq_lens)
        if self.layer_seq_lens is not None:
            self.layer_seq_lens = [[row[bi] for bi in keep_list] for row in self.layer_seq_lens]
            self._step_start_layer_lens = [list(row) for row in self.layer_seq_lens]
        self._step_preallocated = False
        self._bt_full_dirty = True
        self._bt_dirty_rows.clear()
        self._bt_version += 1
        self._bt_last_internal_ver = self._bt_version
        self.version += 1

    def reset_empty(self) -> None:
        """Release all KV blocks and clear active slots while keeping static GPU buffers for graph reuse."""
        for bt in self.block_tables:
            self.pool.release(bt)
        self.block_tables.clear()
        self.seq_lens.clear()
        self._step_start_lens.clear()
        self.layer_seq_lens = None
        self._step_start_layer_lens = None
        self.layer_write_bids_gpu = None
        self.layer_write_offs_gpu = None
        self.layer_seq_lens_gpu = None
        self._step_preallocated = False
        self._bt_full_dirty = True
        self._bt_dirty_rows.clear()
        self._bt_version += 1
        self._bt_last_internal_ver = self._bt_version

    def release_all(self) -> None:
        """Release all KV blocks and drop all GPU step buffers/runners deterministically (zero cycle leak)."""
        self.reset_empty()
        self._static_meta_bufs.clear()
        self._meta_pin_bufs.clear()
        self._static_layer_meta_bufs.clear()
        self._layer_meta_pin_bufs.clear()
        self._static_layer_ktok_bufs.clear()
        self._layer_ktok_pin_bufs.clear()
        self._bt_pin_bufs.clear()
        self._static_write_bufs.clear()
        self._static_ktok_bufs.clear()
        self._ktok_pin_bufs.clear()
        self._static_table_bufs.clear()
        self._static_table_ver.clear()
        self._hwm_max_blks = 8
        self._bt_last_synced_tkey = None
        self.write_bids_gpu = None
        self.write_offs_gpu = None
        self.block_table_gpu = None
        self.seq_lens_gpu = None
        self.kv_indptr_gpu = None
        self.kv_indices_gpu = None
        self.kv_last_page_len_gpu = None
        self._fi_runner = None
        self.layers.clear()
        self._bt_version += 1
        self._bt_last_internal_ver = self._bt_version
        self.addr_version += 1
        self.version += 1

    def _materialize_slot_kv(
        self,
        pool_idx: int,
        bids: Sequence[int],
        eff_seq: int,
        tdev: Any | None,
    ) -> tuple[Any, Any]:
        """Gather `[1, H_kv, eff_seq, D]` for one slot and return independent contiguous copies on `tdev`."""
        k_one, v_one = self.pool.gather_slot_kv(pool_idx, bids, eff_seq)
        if tdev is not None and k_one.device != tdev:
            return (
                k_one.detach().to(device=tdev, copy=True).contiguous(),
                v_one.detach().to(device=tdev, copy=True).contiguous(),
            )
        return (
            k_one.detach().clone().contiguous(),
            v_one.detach().clone().contiguous(),
        )

    def _resolve_rollback_trim(
        self,
        slot_idx: int,
        *,
        rec_snapshot: Any | None,
        rollback_tokens: int | None,
        snapshot_slot_idx: int | None,
    ) -> int:
        si = int(slot_idx)
        if si < 0 or si >= len(self.seq_lens):
            raise IndexError(f"slot_idx={si} out of range for {type(self).__name__}(n_slots={len(self.seq_lens)})")
        if rollback_tokens is not None:
            trim = int(rollback_tokens)
            if trim < 0:
                raise ValueError(f"rollback_tokens must be >= 0, got {trim}")
            return trim
        if rec_snapshot is not None:
            rec_si = si if snapshot_slot_idx is None else int(snapshot_slot_idx)
            snap_lens = getattr(rec_snapshot, "seq_lens", None)
            if snap_lens is not None and 0 <= rec_si < len(snap_lens):
                return max(0, int(self.seq_lens[si]) - int(snap_lens[rec_si]))
        return 1

    def snapshot_recurrent_states(
        self,
        *,
        target_device: Any | None = None,
        slot_indices: Sequence[int] | None = None,
        out: Any | None = None,
        pin_memory: bool | None = None,
        non_blocking: bool = False,
    ) -> Any:
        """Dense-cache uniform companion: returns a zero-byte `RecurrentStateSnapshot` recording `seq_lens`."""
        _ = (pin_memory, non_blocking)
        torch = _torch
        if torch is None:
            import torch  # type: ignore[import-not-found]
        from celeris.paged.recurrent_pool import RecurrentStateSnapshot

        n_total = len(self.seq_lens)
        if slot_indices is None:
            seq_out = list(self.seq_lens)
            n_out = n_total
        else:
            idx_list = (
                [int(x) for x in slot_indices.tolist()]
                if hasattr(slot_indices, "tolist")
                else [int(x) for x in slot_indices]
            )
            for i in idx_list:
                if i < 0 or i >= n_total:
                    raise IndexError(f"slot_index={i} out of range for PagedRadixCache(n_slots={n_total})")
            seq_out = [int(self.seq_lens[i]) for i in idx_list]
            n_out = len(idx_list)
        is_auto = target_device is None or (isinstance(target_device, str) and target_device.strip().lower() == "auto")
        tdev = self.pool.device if is_auto else torch.device(target_device)
        tdev_str = str(tdev)
        if out is not None and out.n_slots == n_out and out.device == tdev_str and not out.layer_states:
            out.seq_lens = seq_out
            out._copy_event = None
            return out
        return RecurrentStateSnapshot(layer_states={}, seq_lens=seq_out, n_slots=n_out, device=tdev_str)

    def _materialize_batch_kv(
        self,
        pool_idx: int,
        slot_indices: Sequence[int],
        eff_lens: Sequence[int],
        max_kv_len: int,
        tdev: Any | None,
    ) -> tuple[Any, Any]:
        """Gather right-padded `[K, H_kv, max_kv_len, D]` KV tensors for `slot_indices` on `tdev`."""
        torch = _torch
        if torch is None:
            import torch  # type: ignore[import-not-found]
        bsz = len(slot_indices)
        mlen = max(0, int(max_kv_len))
        dev = torch.device(tdev) if tdev is not None else self.pool.device
        if bsz == 0:
            z = torch.empty((0, self.pool.n_kv_heads, mlen, self.pool.head_dim), dtype=self.pool.dtype, device=dev)
            return z, z.clone()
        k_rows: list[Any] = []
        v_rows: list[Any] = []
        for si, l_i in zip(slot_indices, eff_lens):
            k_one, v_one = self.pool.gather_slot_kv(pool_idx, self.block_tables[si], int(l_i))
            if k_one.device != dev:
                k_one = k_one.detach().to(device=dev, copy=True)
                v_one = v_one.detach().to(device=dev, copy=True)
            k_rows.append(k_one)
            v_rows.append(v_one)
        dtype_k = k_rows[0].dtype
        n_h = int(k_rows[0].shape[1])
        h_d = int(k_rows[0].shape[3])
        if all(int(l_i) == mlen for l_i in eff_lens):
            return torch.cat(k_rows, dim=0).contiguous(), torch.cat(v_rows, dim=0).contiguous()
        k_out = torch.zeros((bsz, n_h, mlen, h_d), dtype=dtype_k, device=dev)
        v_out = torch.zeros((bsz, n_h, mlen, h_d), dtype=dtype_k, device=dev)
        for bi, (k_one, v_one, l_i) in enumerate(zip(k_rows, v_rows, eff_lens)):
            li_int = int(l_i)
            if li_int > 0:
                k_out[bi, :, :li_int, :].copy_(k_one[0])
                v_out[bi, :, :li_int, :].copy_(v_one[0])
        return k_out, v_out

    def _normalize_batch_slots_and_trims(
        self,
        slot_indices: Sequence[int] | Any,
        trim_tokens: int | Sequence[int],
    ) -> tuple[list[int], list[int]]:
        idxs = (
            [int(x) for x in slot_indices.tolist()]
            if hasattr(slot_indices, "tolist")
            else [int(x) for x in slot_indices]
        )
        n_total = len(self.seq_lens)
        for si in idxs:
            if si < 0 or si >= n_total:
                raise IndexError(f"slot_idx={si} out of range for {type(self).__name__}(n_slots={n_total})")
        if isinstance(trim_tokens, int):
            if trim_tokens < 0:
                raise ValueError(f"trim_tokens must be >= 0, got {trim_tokens}")
            trims = [int(trim_tokens)] * len(idxs)
        else:
            trims = [int(t) for t in trim_tokens]
            if len(trims) != len(idxs):
                raise ValueError(f"trim_tokens length {len(trims)} != len(slot_indices) {len(idxs)}")
            for t in trims:
                if t < 0:
                    raise ValueError(f"trim_tokens entries must be >= 0, got {t}")
        return idxs, trims

    def extract_batch_cache(
        self,
        slot_indices: Sequence[int] | Any,
        *,
        target_device: Any | None = None,
        trim_tokens: int | Sequence[int] = 0,
    ) -> Any:
        """Extract a single right-padded `B=K` HF `DynamicCache` + decode masks for `slot_indices`."""
        torch = _torch
        if torch is None:
            import torch  # type: ignore[import-not-found]
        from transformers.cache_utils import DynamicCache, DynamicLayer  # type: ignore[import-not-found]
        from celeris.paged.recurrent_pool import BatchedExtractedCache, _build_batched_decode_masks

        idxs, trims = self._normalize_batch_slots_and_trims(slot_indices, trim_tokens)
        if not idxs:
            raise ValueError("slot_indices must be non-empty")
        tdev = torch.device(target_device) if target_device is not None else self.pool.device
        eff_seq_lens = [max(0, int(self.seq_lens[si]) - tr) for si, tr in zip(idxs, trims)]
        max_kv_len = max(eff_seq_lens) if eff_seq_lens else 0

        out = DynamicCache()
        new_layers: list[Any] = []
        for pool_idx in range(self.pool.n_layers):
            layer_lens = [max(0, self.slot_layer_seq_len(pool_idx, si) - tr) for si, tr in zip(idxs, trims)]
            l_max = max(layer_lens) if layer_lens else 0
            k_b, v_b = self._materialize_batch_kv(pool_idx, idxs, layer_lens, l_max, tdev)
            dl = DynamicLayer()
            dl.keys = k_b
            dl.values = v_b
            dl.dtype = k_b.dtype
            dl.device = k_b.device
            dl.is_initialized = True
            new_layers.append(dl)
        out.layers = new_layers
        attn_2d, cpos, pos_1d = _build_batched_decode_masks(eff_seq_lens, max_kv_len, tdev)
        return BatchedExtractedCache(
            cache=out,
            seq_lens=eff_seq_lens,
            max_kv_len=max_kv_len,
            attention_mask_2d=attn_2d,
            cache_position=cpos,
            position_ids_1d=pos_1d,
        )

    def extract_batch_rollback_cache(
        self,
        slot_indices: Sequence[int] | Any,
        *,
        rec_snapshot: Any | None = None,
        rollback_tokens: int | Sequence[int] | None = None,
        snapshot_slot_indices: Sequence[int] | None = None,
        target_device: Any | None = None,
    ) -> Any:
        """Extract a single right-padded `B=K` rolled-back `DynamicCache` + decode masks for `slot_indices`."""
        idxs = (
            [int(x) for x in slot_indices.tolist()]
            if hasattr(slot_indices, "tolist")
            else [int(x) for x in slot_indices]
        )
        if not idxs:
            raise ValueError("slot_indices must be non-empty")
        snap_idxs = list(idxs) if snapshot_slot_indices is None else [int(x) for x in snapshot_slot_indices]
        if len(snap_idxs) != len(idxs):
            raise ValueError(f"snapshot_slot_indices length {len(snap_idxs)} != len(slot_indices) {len(idxs)}")
        if rollback_tokens is None:
            trims = [
                self._resolve_rollback_trim(si, rec_snapshot=rec_snapshot, rollback_tokens=None, snapshot_slot_idx=ssi)
                for si, ssi in zip(idxs, snap_idxs)
            ]
        elif isinstance(rollback_tokens, int):
            trims = [int(rollback_tokens)] * len(idxs)
        else:
            trims = [int(x) for x in rollback_tokens]
        return self.extract_batch_cache(idxs, target_device=target_device, trim_tokens=trims)

    def extract_slot_cache(
        self,
        slot_idx: int,
        *,
        target_device: Any | None = None,
        trim_tokens: int = 0,
    ) -> Any:
        """Extract a standalone `B=1` HF `DynamicCache` for `slot_idx` directly from paged GPU KV blocks.

        Set `trim_tokens > 0` to slice off the last `trim_tokens` KV positions on-demand (e.g. 1-step
        rollback/steering trials without ever staging historical KV in Host RAM).
        """
        torch = _torch
        if torch is None:
            import torch  # type: ignore[import-not-found]
        from transformers.cache_utils import DynamicCache, DynamicLayer  # type: ignore[import-not-found]

        si = int(slot_idx)
        if si < 0 or si >= len(self.seq_lens):
            raise IndexError(f"slot_idx={si} out of range for PagedRadixCache(n_slots={len(self.seq_lens)})")
        trim = int(trim_tokens)
        if trim < 0:
            raise ValueError(f"trim_tokens must be >= 0, got {trim}")
        bids = self.block_tables[si]
        tdev = torch.device(target_device) if target_device is not None else None

        out = DynamicCache()
        new_layers: list[Any] = []
        for pool_idx in range(self.pool.n_layers):
            eff_seq = max(0, self.slot_layer_seq_len(pool_idx, si) - trim)
            k_one, v_one = self._materialize_slot_kv(pool_idx, bids, eff_seq, tdev)
            dl = DynamicLayer()
            dl.keys = k_one
            dl.values = v_one
            dl.dtype = k_one.dtype
            dl.device = k_one.device
            dl.is_initialized = True
            new_layers.append(dl)
        out.layers = new_layers
        return out

    def extract_slot_rollback_cache(
        self,
        slot_idx: int,
        *,
        rec_snapshot: Any | None = None,
        rollback_tokens: int | None = None,
        snapshot_slot_idx: int | None = None,
        target_device: Any | None = None,
    ) -> Any:
        """Extract a standalone `B=1` rollback `DynamicCache` for `slot_idx` directly on `target_device`."""
        eff_trim = self._resolve_rollback_trim(
            slot_idx,
            rec_snapshot=rec_snapshot,
            rollback_tokens=rollback_tokens,
            snapshot_slot_idx=snapshot_slot_idx,
        )
        return self.extract_slot_cache(slot_idx, target_device=target_device, trim_tokens=eff_trim)


class PagedRadixBackend:
    """`CacheBackend` over `KVBlockPool` + `RadixPrefixTree` (zero-copy eviction, prefix sharing, FP8 KV)."""

    def __init__(
        self,
        model_adapter: Any,
        *,
        device: Any,
        dtype: Any | None = None,
        kv_dtype: str | Any | None = None,
        block_size: int = 16,
        num_blocks: int = 256,
        allow_grow: bool = True,
        preallocate_rec_slots: int = 0,
        strict_fixed_slots: bool | None = None,
    ) -> None:
        self.adapter = model_adapter
        self.device = device
        self.block_size = max(1, int(block_size))
        self.preallocate_rec_slots = max(0, int(preallocate_rec_slots))
        self.strict_fixed_slots = (
            bool(strict_fixed_slots)
            if strict_fixed_slots is not None
            else bool((not allow_grow) and self.preallocate_rec_slots > 0)
        )
        model_dtype = dtype if dtype is not None else next(model_adapter.inner.parameters()).dtype
        eff_kv_dtype = resolve_kv_dtype(kv_dtype, model_dtype)
        self.block_pool = KVBlockPool(
            n_layers=model_adapter.n_layers,
            n_kv_heads=model_adapter.n_kv_heads,
            head_dim=model_adapter.head_dim,
            block_size=self.block_size,
            num_blocks=num_blocks,
            dtype=eff_kv_dtype,
            device=device,
            allow_grow=allow_grow,
        )
        self.radix_tree = RadixPrefixTree(self.block_pool)
        self._orig_attn_impls: list[tuple[Any, Any]] = []
        self._bound_modules: list[Any] = []
        self._fi_runner: FlashInferBatchedPagedRunner | None = None
        register_paged_attention()

    def match_prefix(self, prefix_key: Sequence[PrefixToken]) -> tuple[int, list[int]]:
        return self.radix_tree.match_prefix(prefix_key)

    def _ingest_slot(self, slot: Any) -> tuple[list[int], int, list[int] | None]:
        payload = slot.payload
        bs = self.block_size
        if isinstance(payload, tuple) and len(payload) == 2 and isinstance(payload[0], list):
            bids, seq_l = list(payload[0]), int(payload[1])
            pkey = slot.aux.get("prefix_key") or slot.aux.get("prompt_ids")
            if pkey is not None and len(bids) > 0:
                self.radix_tree.insert_prefix(pkey, bids)
            return bids, seq_l, None

        pairs = payload if isinstance(payload, list) else extract_kv_pairs(payload)
        layer_lens = [int(k_l.shape[2]) for k_l, _ in pairs] if pairs else []
        is_hetero = len(set(layer_lens)) > 1
        seq_l = max(layer_lens) if layer_lens else 0
        pkey = (slot.aux.get("prefix_key") or slot.aux.get("prompt_ids")) if not is_hetero else None
        matched_toks = 0
        matched_bids: list[int] = []
        if pkey is not None and seq_l >= bs:
            matched_toks, matched_bids = self.radix_tree.match_prefix(pkey)
            max_toks = (seq_l // bs) * bs
            if matched_toks > max_toks:
                keep_n = max_toks // bs
                drop_bids = matched_bids[keep_n:]
                if drop_bids:
                    self.block_pool.release(drop_bids)
                matched_bids = matched_bids[:keep_n]
                matched_toks = max_toks

        total_blks = (seq_l + bs - 1) // bs if seq_l > 0 else 0
        rem_blks = max(0, total_blks - len(matched_bids))
        new_bids: list[int] = []
        try:
            import torch  # type: ignore[import-not-found]

            new_bids = self.block_pool.alloc(rem_blks) if rem_blks > 0 else []
            all_bids = matched_bids + new_bids
            bids_gpu = (
                torch.tensor(all_bids, dtype=torch.int32, device=self.device)
                if all_bids
                else None
            )
            for l_i, (k_l, v_l) in enumerate(pairs):
                l_seq = layer_lens[l_i]
                if matched_toks < l_seq:
                    k_sl = k_l[0, :, matched_toks:l_seq, :]
                    v_sl = v_l[0, :, matched_toks:l_seq, :]
                    if k_sl.device != self.device:
                        k_sl = k_sl.to(device=self.device)
                    if v_sl.device != self.device:
                        v_sl = v_sl.to(device=self.device)
                    self.block_pool.write_slot_tokens(
                        l_i,
                        all_bids,
                        matched_toks,
                        k_sl,
                        v_sl,
                        bids_gpu=bids_gpu,
                    )
        except BaseException:
            if matched_bids:
                self.block_pool.release(matched_bids)
            if new_bids:
                self.block_pool.release(new_bids)
            raise
        if pkey is not None and len(all_bids) > 0:
            self.radix_tree.insert_prefix(pkey, all_bids)
        return all_bids, seq_l, (layer_lens if is_hetero else None)

    def splice(
        self,
        cache: PagedRadixCache | None,
        new_slots: list[Any],
        *,
        flush_tail: bool,
        max_tail_extra: int,
    ) -> tuple[PagedRadixCache, int]:
        _ = (flush_tail, max_tail_extra)
        created_cache = cache is None
        if cache is None:
            cache = PagedRadixCache(self.block_pool)
        orig_len = len(cache.seq_lens)
        try:
            for slot in new_slots:
                bids, seq_l, per_layer_lens = self._ingest_slot(slot)
                if per_layer_lens is not None or cache.layer_seq_lens is not None:
                    l_rows = cache.enable_hetero_layer_lens()
                    for l_i in range(len(l_rows)):
                        l_val = per_layer_lens[l_i] if (per_layer_lens is not None and l_i < len(per_layer_lens)) else seq_l
                        l_rows[l_i].append(int(l_val))
                cache.block_tables.append(bids)
                cache.seq_lens.append(seq_l)
        except BaseException:
            if created_cache:
                cache.release_all()
            else:
                for bt in cache.block_tables[orig_len:]:
                    self.block_pool.release(bt)
                del cache.block_tables[orig_len:]
                del cache.seq_lens[orig_len:]
                if cache.layer_seq_lens is not None:
                    for l_row in cache.layer_seq_lens:
                        del l_row[orig_len:]
                    cache._step_start_layer_lens = [list(r) for r in cache.layer_seq_lens]
                cache._step_start_lens = list(cache.seq_lens)
            raise
        cache._step_start_lens = list(cache.seq_lens)
        if cache.layer_seq_lens is not None:
            cache._step_start_layer_lens = [list(r) for r in cache.layer_seq_lens]
        cache._step_preallocated = False
        cache._bt_full_dirty = True
        cache._bt_dirty_rows.clear()
        cache._bt_version += 1
        cache._bt_last_internal_ver = cache._bt_version
        cache.version += 1
        self.bind(cache)
        return cache, 0

    def shrink(self, cache: PagedRadixCache, keep_idx: Any) -> PagedRadixCache:
        cache.shrink(keep_idx)
        return cache

    def prepare_step(
        self,
        cache: PagedRadixCache,
        active_t: Any,
        *,
        step_len: int = 1,
        bucket_b: int | None = None,
    ) -> tuple[int, list[int]]:
        active_py = [bool(x) for x in active_t.tolist()] if hasattr(active_t, "tolist") else [bool(x) for x in active_t]
        snap = cache.begin_step(active_py, step_len=step_len, bucket_b=bucket_b)
        return cache.get_seq_length(), snap

    def rollback_step(self, cache: PagedRadixCache, snapshot: list[int]) -> None:
        cache.rollback_to(snapshot)

    def mean_kv_per_head(self, cache: PagedRadixCache, tail_real_lens: Any) -> Any:
        import torch  # type: ignore[import-not-found]

        n_real = len(cache.seq_lens)
        if (
            cache.seq_lens_gpu is not None
            and int(cache.seq_lens_gpu.shape[0]) >= n_real
            and (0 not in cache.seq_lens)
        ):
            return cache.seq_lens_gpu[:n_real].to(dtype=torch.float32)
        return torch.tensor([float(s) for s in cache.seq_lens], dtype=torch.float32, device=self.device)

    def bind(self, cache: PagedRadixCache | None) -> None:
        if cache is None:
            self.clear()
            return
        from celeris.model_spec import bind_paged_attention_modules

        full_idx = getattr(self.adapter, "full_attn_layer_indices", None)
        idxs = list(full_idx) if full_idx else None
        bind_paged_attention_modules(
            self.adapter.layers,
            idxs,
            cache,
            self,
            self._bound_modules,
            self._orig_attn_impls,
        )

    def clear(self, *, release_pools: bool = False) -> None:
        for sa in self._bound_modules:
            if hasattr(sa, "_celeris_paged_cache"):
                delattr(sa, "_celeris_paged_cache")
            if hasattr(sa, "_celeris_paged_backend"):
                delattr(sa, "_celeris_paged_backend")
        for cfg, orig in reversed(self._orig_attn_impls):
            try:
                cfg._attn_implementation = orig
            except Exception:
                pass
        self._orig_attn_impls.clear()
        self._bound_modules.clear()
        if release_pools:
            self._fi_runner = None

    def attention_mask(self, cache: PagedRadixCache, active_t: Any) -> None:
        return None


__all__ = [
    "PagedRadixBackend",
    "PagedRadixCache",
    "_PagedRadixLayer",
]
