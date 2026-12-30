"""vLLM-style Paged KV Block Pool + SGLang-style Multimodal Radix Prefix Tree + Batched Triton/FlashInfer Adapter.

v2.4 last-mile GPU upgrades:
  - **Vectorized GPU Scatter KV Write**: single scatter per layer (`k_pool[l][bids, :, offs, :] = k_in`)
    replacing `B * L` Python loops — 32x fewer kernel launches at B=32 and 100% CUDA Graph capturable!
  - **GPU-Resident Block Tables & Slot Mapping**: `block_table_gpu [B_cap, max_blocks]`,
    `seq_lens_gpu [B_cap]`, `slot_mapping_gpu [B_cap]`, plus CSR `(kv_indptr, kv_indices, kv_last_page_len)`
    updated once in `prepare_step()` before graph replay.
  - **Dummy Pad Block**: reserved permanently at block 0 so Bucket-Padded CUDA Graphs (`cur_b -> bucket_b`)
    write padded slots safely without mutating any real slot's KV or refcount.
  - **True Batched Zero-Copy Paged Attention**: CUDA routes `BatchDecodeWithPagedKVCacheWrapper` (FlashInfer)
    -> `triton_paged_gqa_decode` (1 Triton kernel, zero gather) -> exact GQA SDPA (CPU/multi-token fallback).
  - **Optional FP8 E4M3 KV Pool**: `kv_dtype="fp8_e4m3"` halves KV VRAM & HBM decode traffic on Ada/Hopper/Blackwell.
"""
from __future__ import annotations

from collections import deque
import hashlib
import heapq
import time
from typing import Any, Callable, Sequence
import weakref

try:
    import torch as _torch  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional dependency
    _torch = None  # type: ignore[assignment]

from celeris.kv_utils import _DynLayerBase, compact_rows_inplace, extract_kv_pairs
from celeris.model_adapter import install_fla_sdpa_fallback
from celeris.state_tree import (
    BatchedCacheSlice,
    _TENSOR_SCHEMA,
    extract_layer_leaves,
    extract_layer_leaves_from_layer,
    flatten_state_value,
    reconstruct_state_value,
)
from celeris.triton_paged_attn import (
    FlashInferBatchedPagedRunner,
    flashinfer_available,
    pytorch_paged_gqa_decode,
    triton_paged_gqa_decode,
)

PrefixToken = int | str
BlockKey = tuple[PrefixToken, ...]


def resolve_kv_dtype(kv_dtype: str | Any | None, fallback_dtype: Any) -> Any:
    """Resolve optional `kv_dtype` (`'fp8_e4m3'`, `'bf16'`, `'fp16'`, or torch.dtype) cleanly."""
    if kv_dtype is None:
        return fallback_dtype
    if not isinstance(kv_dtype, str):
        return kv_dtype
    import torch  # type: ignore[import-not-found]

    low = kv_dtype.strip().lower()
    if low in ("", "auto", "native"):
        return fallback_dtype
    if low in ("fp8", "fp8_e4m3", "float8_e4m3fn"):
        return getattr(torch, "float8_e4m3fn", fallback_dtype)
    if low in ("bf16", "bfloat16"):
        return torch.bfloat16
    if low in ("fp16", "float16"):
        return torch.float16
    if low in ("fp32", "float32"):
        return torch.float32
    return fallback_dtype


def make_multimodal_prefix_key(
    token_ids: Sequence[int],
    *,
    media_spans: Sequence[tuple[int, int, str]] | None = None,
) -> tuple[PrefixToken, ...]:
    """Build a collision-free Radix prefix key replacing media placeholder spans with content hashes."""
    out: list[PrefixToken] = [int(t) for t in token_ids]
    if media_spans:
        n = len(out)
        for start, end, mhash in media_spans:
            lo = max(0, int(start))
            hi = min(n, int(end))
            tag = str(mhash)
            for idx in range(lo, hi):
                out[idx] = f"mm:{tag}:{idx - lo}"
    return tuple(out)


def hash_media_tensor(tensor_or_bytes: Any, *, grid_thw: Any | None = None) -> str:
    """Compute a fast deterministic 16-hex content digest for an image/video tensor or bytes."""
    h = hashlib.sha256()
    if isinstance(tensor_or_bytes, (bytes, bytearray, memoryview)):
        h.update(bytes(tensor_or_bytes))
    else:
        try:
            arr = tensor_or_bytes.detach().cpu().contiguous()
            h.update(str(tuple(arr.shape)).encode("utf-8"))
            h.update(str(arr.dtype).encode("utf-8"))
            h.update(arr.numpy().tobytes())
        except Exception:
            h.update(repr(tensor_or_bytes).encode("utf-8"))
    if grid_thw is not None:
        h.update(str(grid_thw).encode("utf-8"))
    return h.hexdigest()[:16]


class _RadixNode:
    """Block-aligned Radix Tree node holding one immutable shared KV block (`block_size` tokens)."""

    __slots__ = ("key", "block_id", "parent", "children", "last_access")

    def __init__(self, key: BlockKey, block_id: int, parent: _RadixNode | None = None) -> None:
        self.key = key
        self.block_id = int(block_id)
        self.parent = parent
        self.children: dict[BlockKey, _RadixNode] = {}
        self.last_access = time.monotonic()


class KVBlockPoolExhaustedError(RuntimeError):
    """Raised when a fixed-size `KVBlockPool` (`allow_grow=False`) has insufficient free blocks."""


class KVBlockPool:
    """Reference-counted per-layer paged KV block pool (`[num_blocks, H_kv, block_size, D_h]`).

    Block 0 is permanently reserved as `dummy_block_id` for Bucket-Padded CUDA Graph scratch writes.
    """

    def __init__(
        self,
        *,
        n_layers: int,
        n_kv_heads: int,
        head_dim: int,
        v_head_dim: int | None = None,
        block_size: int = 16,
        num_blocks: int = 256,
        dtype: Any,
        device: Any,
        allow_grow: bool = True,
    ) -> None:
        import torch  # type: ignore[import-not-found]

        self.n_layers = int(n_layers)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.v_head_dim = int(v_head_dim or head_dim)
        self.block_size = max(1, int(block_size))
        self.dtype = dtype
        self.device = device
        self.allow_grow = bool(allow_grow)

        # Reserve block 0 permanently as dummy pad sink for Bucket-Padded CUDA Graphs!
        nb = max(5, int(num_blocks) + 1)
        self.k_pool = [
            torch.zeros((nb, self.n_kv_heads, self.block_size, self.head_dim), dtype=dtype, device=device)
            for _ in range(self.n_layers)
        ]
        self.v_pool = [
            torch.zeros((nb, self.n_kv_heads, self.block_size, self.v_head_dim), dtype=dtype, device=device)
            for _ in range(self.n_layers)
        ]
        self.dummy_block_id = 0
        self.version: int = 0
        self.ref_counts: list[int] = [1] + [0] * (nb - 1)
        self.free_list: deque[int] = deque(range(1, nb))
        self._evict_cb: Any | None = None

    @property
    def num_blocks(self) -> int:
        return len(self.ref_counts) - 1  # excluding dummy block 0

    @property
    def num_free_blocks(self) -> int:
        return len(self.free_list)

    @property
    def bytes_per_block(self) -> int:
        elem_b = int(getattr(self.dtype, "itemsize", 2) or 2)
        return int(self.n_layers * self.n_kv_heads * self.block_size * (self.head_dim + self.v_head_dim) * elem_b)

    def ensure_min_blocks(
        self,
        min_blocks: int,
        *,
        allow_idle_expand: bool = True,
        safety_frac: float = 0.88,
    ) -> tuple[bool, int, int]:
        """Ensure pool has at least `min_blocks` usable blocks before decode starts.

        Safe on-demand expansion:
          - If `min_blocks <= self.num_blocks`: no-op `(True, cur, cur)`.
          - If `self.allow_grow` OR (`allow_idle_expand` and pool is currently idle): checks live
            available VRAM (respecting `VR_VRAM_BUDGET_GB`) and expands safely if headroom permits.
          - Returns `(ok, old_num_blocks, new_or_cur_num_blocks)`.
        """
        need_nb = max(1, int(min_blocks))
        cur_nb = self.num_blocks
        if need_nb <= cur_nb:
            return True, cur_nb, cur_nb
        is_idle = self.num_free_blocks == cur_nb
        if not (self.allow_grow or (allow_idle_expand and is_idle)):
            return False, cur_nb, cur_nb

        delta_nb = need_nb - cur_nb
        delta_bytes = delta_nb * max(1, self.bytes_per_block)
        dev_type = getattr(self.device, "type", str(self.device)).lower()
        if dev_type.startswith("cuda"):
            from celeris.token_budget import TokenBudgetBatcher

            queried = TokenBudgetBatcher._query_cuda_vram(self.device)
            if queried is not None:
                avail_gib, _tot_gib = queried
                avail_bytes = int(max(0.0, avail_gib) * (1024 ** 3))
                if delta_bytes > int(avail_bytes * float(safety_frac)):
                    return False, cur_nb, cur_nb
        try:
            self._grow(delta_nb)
        except BaseException:
            return False, cur_nb, self.num_blocks
        return True, cur_nb, self.num_blocks

    def _grow(self, min_extra: int) -> None:
        torch = _torch
        if torch is None:
            import torch  # type: ignore[import-not-found]

        old_n = len(self.ref_counts)
        add_n = max(min_extra, max(16, old_n))
        new_n = old_n + add_n
        old_k_list = list(self.k_pool)
        old_v_list = list(self.v_pool)
        try:
            for l_i in range(self.n_layers):
                nk = torch.empty((new_n, self.n_kv_heads, self.block_size, self.head_dim), dtype=self.dtype, device=self.device)
                nv = torch.empty((new_n, self.n_kv_heads, self.block_size, self.v_head_dim), dtype=self.dtype, device=self.device)
                nk[:old_n].copy_(old_k_list[l_i][:old_n])
                nv[:old_n].copy_(old_v_list[l_i][:old_n])
                self.k_pool[l_i] = nk
                self.v_pool[l_i] = nv
        except BaseException:
            # Restore original tensor references (never `[:old_n]` views that pin 2x VRAM!).
            self.k_pool = old_k_list
            self.v_pool = old_v_list
            raise
        self.ref_counts.extend([0] * add_n)
        self.free_list.extend(range(old_n, new_n))
        self.version += 1

    def alloc(self, count: int = 1) -> list[int]:
        need = max(0, int(count))
        if need == 0:
            return []
        if len(self.free_list) < need and self._evict_cb is not None:
            self._evict_cb(need - len(self.free_list))
        if len(self.free_list) < need:
            if not self.allow_grow:
                raise KVBlockPoolExhaustedError(
                    f"KVBlockPool exhausted: need {need} blocks, only {len(self.free_list)}/{self.num_blocks} free"
                )
            self._grow(need - len(self.free_list))
        out: list[int] = []
        for _ in range(need):
            bid = self.free_list.popleft()
            self.ref_counts[bid] = 1
            out.append(bid)
        return out

    def retain(self, block_ids: Sequence[int]) -> None:
        for bid in block_ids:
            b = int(bid)
            if b != self.dummy_block_id:
                self.ref_counts[b] += 1

    def release(self, block_ids: Sequence[int]) -> None:
        for bid in block_ids:
            b = int(bid)
            if b == self.dummy_block_id:
                continue
            if self.ref_counts[b] > 0:
                self.ref_counts[b] -= 1
                if self.ref_counts[b] == 0:
                    self.free_list.append(b)

    def copy_on_write_block(self, old_bid: int, valid_tokens: int) -> int:
        if self.ref_counts[old_bid] <= 1:
            return old_bid
        new_bid = self.alloc(1)[0]
        if valid_tokens > 0:
            for l_i in range(self.n_layers):
                self.k_pool[l_i][new_bid, :, :valid_tokens, :].copy_(self.k_pool[l_i][old_bid, :, :valid_tokens, :])
                self.v_pool[l_i][new_bid, :, :valid_tokens, :].copy_(self.v_pool[l_i][old_bid, :, :valid_tokens, :])
        self.release([old_bid])
        return new_bid

    def write_slot_tokens(
        self,
        layer_idx: int,
        block_ids: Sequence[int],
        start_pos: int,
        k_slot: Any,
        v_slot: Any,
    ) -> None:
        """Write `[H_kv, S, D_h]` into `block_ids` starting at logical token `start_pos`."""
        s = int(k_slot.shape[-2])
        if s <= 0:
            return
        bs = self.block_size
        k_p = self.k_pool[layer_idx]
        v_p = self.v_pool[layer_idx]
        if k_slot.dtype != self.dtype:
            k_slot = k_slot.to(self.dtype)
        if v_slot.dtype != self.dtype:
            v_slot = v_slot.to(self.dtype)
        pos = int(start_pos)
        src_off = 0
        if (pos % bs) == 0 and s >= bs:
            import torch  # type: ignore[import-not-found]

            n_full = s // bs
            full_toks = n_full * bs
            blk_start = pos // bs
            full_bids = torch.tensor(
                [int(b) for b in block_ids[blk_start : blk_start + n_full]],
                dtype=torch.long,
                device=k_p.device,
            )
            k_blk = k_slot[:, :full_toks, :].reshape(self.n_kv_heads, n_full, bs, self.head_dim).permute(1, 0, 2, 3).contiguous()
            v_blk = v_slot[:, :full_toks, :].reshape(self.n_kv_heads, n_full, bs, self.v_head_dim).permute(1, 0, 2, 3).contiguous()
            k_p.index_copy_(0, full_bids, k_blk)
            v_p.index_copy_(0, full_bids, v_blk)
            pos += full_toks
            src_off += full_toks
        while src_off < s:
            blk_idx = pos // bs
            in_blk = pos % bs
            take = min(bs - in_blk, s - src_off)
            bid = int(block_ids[blk_idx])
            k_p[bid, :, in_blk : in_blk + take, :].copy_(k_slot[:, src_off : src_off + take, :])
            v_p[bid, :, in_blk : in_blk + take, :].copy_(v_slot[:, src_off : src_off + take, :])
            pos += take
            src_off += take

    def scatter_batch_1tok(
        self,
        layer_idx: int,
        block_ids_t: Any,  # [B_pad] long
        offsets_t: Any,    # [B_pad] long
        k_batch: Any,      # [B_pad, H_kv, 1, D_k]
        v_batch: Any,      # [B_pad, H_kv, 1, D_v]
    ) -> None:
        """Single vectorized GPU scatter writing all `B_pad` slots' 1-token KV in ONE op (CUDA Graph safe!)."""
        k_in = k_batch[:, :, 0, :]
        v_in = v_batch[:, :, 0, :]
        if k_in.dtype != self.dtype:
            k_in = k_in.to(self.dtype)
        if v_in.dtype != self.dtype:
            v_in = v_in.to(self.dtype)
        # k_pool[layer_idx] has shape [num_blocks, H_kv, block_size, D]
        # Advanced index `[block_ids_t, :, offsets_t, :]` yields [B_pad, H_kv, D] in 1 vectorized kernel!
        self.k_pool[layer_idx][block_ids_t, :, offsets_t, :] = k_in
        self.v_pool[layer_idx][block_ids_t, :, offsets_t, :] = v_in

    def scatter_batch_ktok(
        self,
        layer_idx: int,
        block_ids_2d: Any,  # [B, K] long
        offsets_2d: Any,    # [B, K] long
        k_batch: Any,       # [B, H_kv, K, D_k]
        v_batch: Any,       # [B, H_kv, K, D_v]
    ) -> None:
        """Single vectorized scatter writing `[B, H_kv, K, D]` for multi-token verify/prefill."""
        k_in = k_batch.transpose(1, 2).reshape(-1, self.n_kv_heads, self.head_dim)
        v_in = v_batch.transpose(1, 2).reshape(-1, self.n_kv_heads, self.v_head_dim)
        if k_in.dtype != self.dtype:
            k_in = k_in.to(self.dtype)
        if v_in.dtype != self.dtype:
            v_in = v_in.to(self.dtype)
        self.k_pool[layer_idx][block_ids_2d.reshape(-1), :, offsets_2d.reshape(-1), :] = k_in
        self.v_pool[layer_idx][block_ids_2d.reshape(-1), :, offsets_2d.reshape(-1), :] = v_in

    def gather_slot_kv(
        self,
        layer_idx: int,
        block_ids: Sequence[int],
        seq_len: int,
        *,
        out_dtype: Any | None = None,
    ) -> tuple[Any, Any]:
        """Gather `[1, H_kv, seq_len, D_h]` for one slot directly from paged blocks."""
        import torch  # type: ignore[import-not-found]

        n_tok = int(seq_len)
        tgt_dt = out_dtype if out_dtype is not None else self.dtype
        if n_tok <= 0:
            z_k = torch.empty((1, self.n_kv_heads, 0, self.head_dim), dtype=tgt_dt, device=self.device)
            z_v = torch.empty((1, self.n_kv_heads, 0, self.v_head_dim), dtype=tgt_dt, device=self.device)
            return z_k, z_v
        bs = self.block_size
        n_full_or_part = (n_tok + bs - 1) // bs
        bids = list(block_ids[:n_full_or_part])
        if len(bids) == 1:
            k_one = self.k_pool[layer_idx][bids[0], :, :n_tok, :].unsqueeze(0)
            v_one = self.v_pool[layer_idx][bids[0], :, :n_tok, :].unsqueeze(0)
        else:
            idx_t = torch.tensor(bids, dtype=torch.long, device=self.device)
            k_one = (
                self.k_pool[layer_idx]
                .index_select(0, idx_t)
                .transpose(0, 1)
                .reshape(self.n_kv_heads, -1, self.head_dim)[:, :n_tok, :]
                .unsqueeze(0)
            )
            v_one = (
                self.v_pool[layer_idx]
                .index_select(0, idx_t)
                .transpose(0, 1)
                .reshape(self.n_kv_heads, -1, self.v_head_dim)[:, :n_tok, :]
                .unsqueeze(0)
            )
        if out_dtype is not None and k_one.dtype != out_dtype:
            k_one = k_one.to(out_dtype)
            v_one = v_one.to(out_dtype)
        return k_one, v_one


class RadixPrefixTree:
    """SGLang-style block-aligned Radix Prefix Tree with O(log N) min-heap LRU eviction."""

    def __init__(self, pool: KVBlockPool) -> None:
        self.pool = pool
        self.block_size = pool.block_size
        self.root = _RadixNode(key=(), block_id=-1, parent=None)
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self._heap_seq: int = 0
        self._leaf_heap: list[tuple[float, int, _RadixNode]] = []
        pool._evict_cb = self.evict_lru

    def _push_leaf(self, nd: _RadixNode) -> None:
        self._heap_seq += 1
        heapq.heappush(self._leaf_heap, (nd.last_access, self._heap_seq, nd))

    def _chunk_key(self, prefix_key: Sequence[PrefixToken]) -> list[BlockKey]:
        bs = self.block_size
        n_full = len(prefix_key) // bs
        return [tuple(prefix_key[i * bs : (i + 1) * bs]) for i in range(n_full)]

    def match_prefix(self, prefix_key: Sequence[PrefixToken]) -> tuple[int, list[int]]:
        chunks = self._chunk_key(prefix_key)
        node = self.root
        matched_blocks: list[int] = []
        now = time.monotonic()
        for ck in chunks:
            nxt = node.children.get(ck)
            if nxt is None:
                break
            nxt.last_access = now
            matched_blocks.append(nxt.block_id)
            node = nxt
        if matched_blocks:
            if not node.children:
                self._push_leaf(node)
            self.pool.retain(matched_blocks)
            self.hits += 1
        else:
            self.misses += 1
        return len(matched_blocks) * self.block_size, matched_blocks

    def insert_prefix(self, prefix_key: Sequence[PrefixToken], block_ids: Sequence[int]) -> int:
        chunks = self._chunk_key(prefix_key)
        n_ins = min(len(chunks), len(block_ids))
        node = self.root
        now = time.monotonic()
        added = 0
        for i in range(n_ins):
            ck = chunks[i]
            nxt = node.children.get(ck)
            if nxt is None:
                bid = int(block_ids[i])
                self.pool.retain([bid])
                nxt = _RadixNode(key=ck, block_id=bid, parent=node)
                node.children[ck] = nxt
                added += 1
            nxt.last_access = now
            node = nxt
        if node is not self.root and not node.children:
            self._push_leaf(node)
        return added

    def evict_lru(self, need_blocks: int) -> int:
        need = int(need_blocks)
        if need <= 0:
            return 0
        freed = 0
        pinned_repush: list[_RadixNode] = []
        heap = self._leaf_heap
        try:
            while freed < need and heap:
                ts, _seq, victim = heapq.heappop(heap)
                parent = victim.parent
                if parent is None or parent.children.get(victim.key) is not victim:
                    continue
                if victim.children:
                    continue
                if ts != victim.last_access:
                    continue
                if self.pool.ref_counts[victim.block_id] > 1:
                    pinned_repush.append(victim)
                    continue
                parent.children.pop(victim.key, None)
                self.pool.release([victim.block_id])
                freed += 1
                self.evictions += 1
                if parent is not self.root and not parent.children:
                    self._push_leaf(parent)
        finally:
            for nd in pinned_repush:
                if nd.parent is not None and not nd.children:
                    self._push_leaf(nd)
        return freed

    def cached_blocks_count(self) -> int:
        cnt = 0
        stack = list(self.root.children.values())
        while stack:
            nd = stack.pop()
            cnt += 1
            stack.extend(nd.children.values())
        return cnt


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
        # Optional heterogeneous per-pool-layer sequence lengths (`[n_pool_layers][B]`), lazily enabled
        # ONLY when a slot has non-uniform KV lengths across layers (e.g. FastV / PyramidDrop VLM pruning).
        self.layer_seq_lens: list[list[int]] | None = None
        self._step_start_layer_lens: list[list[int]] | None = None
        self._step_active: list[bool] | None = None
        self.version: int = 0
        self.layers = [_PagedRadixLayer(self, l_i) for l_i in range(pool.n_layers)]
        self.layer_class_to_replicate = None

        # Pre-materialized GPU tensors for CUDA Graph capture & batched Triton/FlashInfer kernels!
        self._step_preallocated: bool = False
        self._step_bucket_b: int = 0
        self._step_len_planned: int = 1
        self.write_bids_gpu: Any | None = None   # [B_pad] int32 or [B, K] long
        self.write_offs_gpu: Any | None = None   # [B_pad] int32 or [B, K] long
        self.block_table_gpu: Any | None = None  # [B_pad, max_blocks] int32
        self.seq_lens_gpu: Any | None = None     # [B_pad] int32
        self.layer_write_bids_gpu: Any | None = None  # [L_pool, B_pad] int32 or [L_pool, B_pad, K] long
        self.layer_write_offs_gpu: Any | None = None  # [L_pool, B_pad] int32 or [L_pool, B_pad, K] long
        self.layer_seq_lens_gpu: Any | None = None    # [L_pool, B_pad] int32
        self.kv_indptr_gpu: Any | None = None    # [B_pad + 1] int32 (FlashInfer CSR)
        self.kv_indices_gpu: Any | None = None   # [total_pages] int32 (FlashInfer CSR)
        self.kv_last_page_len_gpu: Any | None = None  # [B_pad] int32 (FlashInfer CSR)
        self._fi_plan_sig: tuple[Any, ...] = ()
        self._fi_runner: FlashInferBatchedPagedRunner | None = None
        self._skip_flashinfer: bool = False
        # Persistent per-shape GPU buffers + event-guarded pinned CPU staging rings (zero sync, zero race!)
        self.addr_version: int = 0
        self._ring_idx: int = 0
        self._layer_ring_idx: int = 0
        self._bt_ring_idx: int = 0
        self._static_meta_bufs: dict[int, tuple[Any, Any, Any, Any]] = {}  # pad_b -> (slab, wb, wo, sl) int32
        self._meta_pin_bufs: dict[int, tuple[Any, Any, list[Any]]] = {}  # pad_b -> (CPU pin [32, 3, pad_b], np, events)
        self._static_layer_meta_bufs: dict[int, tuple[Any, Any, Any, Any]] = {}  # pad_b -> (slab [L,3,B], wb, wo, sl)
        self._layer_meta_pin_bufs: dict[int, tuple[Any, Any, list[Any]]] = {}  # pad_b -> (pin [16,L,3,B], np, events)
        self._static_layer_ktok_bufs: dict[tuple[int, int], tuple[Any, Any]] = {}
        self._bt_pin_bufs: dict[tuple[int, int], tuple[Any, Any, Any, Any, list[Any]]] = {}  # tkey -> (bt_cpu, cpu_np, bt_pin[8], pin_np, events)
        self._static_write_bufs: dict[int, tuple[Any, Any]] = {}
        self._static_ktok_bufs: dict[tuple[int, int], tuple[Any, Any]] = {}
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
        """Atomically allocate tail blocks + apply Copy-on-Write BEFORE graph replay (keeps graph 100% static!)."""
        bs = self.pool.block_size
        n_slots = len(self.seq_lens)
        # Atomic pre-flight block check: compute exact total_need across all active slots BEFORE mutating
        # any `block_tables`, `seq_lens`, or dirty flags so fixed-pool exhaustion raises cleanly for soft preemption!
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
            # 32-slot event-guarded ring (> check_every=16): zero sync in steady state AND
            # mathematically impossible for CPU to overwrite an in-flight async DMA slot!
            n_slots = 32
            pin_ring = torch.empty((n_slots, 3, pad_b), dtype=torch.int32, pin_memory=is_cuda_dev)
            try:
                pin_np = pin_ring.numpy()
            except Exception:
                pin_np = None
            ev_list: list[Any] = [None] * n_slots
            pin_entry = (pin_ring, pin_np, ev_list)
            self._meta_pin_bufs[pad_b] = pin_entry
        return meta_entry[0], meta_entry[1], meta_entry[2], meta_entry[3], pin_entry[0], pin_entry[1], pin_entry[2]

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
        return meta_entry[0], meta_entry[1], meta_entry[2], meta_entry[3], pin_entry[0], pin_entry[1], pin_entry[2]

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
        return bt_gpu, pin_entry[0], pin_entry[1], pin_entry[2], pin_entry[3], pin_entry[4], created

    def begin_step(
        self,
        active_mask: Sequence[bool] | None = None,
        *,
        step_len: int = 1,
        bucket_b: int | None = None,
    ) -> list[int]:
        """Pre-allocate blocks and stage GPU step metadata via a zero-sync pinned ring buffer."""
        torch = _torch
        if torch is None:
            import torch  # type: ignore[import-not-found]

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

        # Single packed `[3, pad_b]` int32 static GPU slab + 32-slot event-guarded pinned CPU ring:
        # transfers `write_bids`, `write_offs`, AND `seq_lens` in ONE `non_blocking=True` DMA with
        # zero risk of CPU lapping an in-flight GPU DMA!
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
                w_b = slab[0]
                w_o = slab[1]
                s_l = slab[2]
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
        else:
            k = self._step_len_planned
            wb_2d: list[list[int]] = []
            wo_2d: list[list[int]] = []
            for bi in range(pad_b):
                row_b: list[int] = []
                row_o: list[int] = []
                if bi < bsz and active[bi]:
                    base_p = start_lens[bi]
                    bt = bt_all[bi]
                    for j in range(k):
                        p = base_p + j
                        row_b.append(bt[p // bs])
                        row_o.append(p % bs)
                else:
                    row_b.extend([dummy] * k)
                    row_o.extend([0] * k)
                wb_2d.append(row_b)
                wo_2d.append(row_o)
            # Reuse static per-(pad_b, k) GPU buffers so multi-token spec verify (`B=1, K=2..8`)
            # keeps 100% constant addresses for Full CUDA Graph capture (zero allocs per step!).
            k_key = (pad_b, k)
            kt_pair = self._static_ktok_bufs.get(k_key)
            if kt_pair is None:
                wb_g = torch.empty((pad_b, k), dtype=torch.long, device=dev)
                wo_g = torch.empty((pad_b, k), dtype=torch.long, device=dev)
                kt_pair = (wb_g, wo_g)
                self._static_ktok_bufs[k_key] = kt_pair
            kt_pair[0].copy_(torch.tensor(wb_2d, dtype=torch.long), non_blocking=is_cuda_dev)
            kt_pair[1].copy_(torch.tensor(wo_2d, dtype=torch.long), non_blocking=is_cuda_dev)
            self.write_bids_gpu = kt_pair[0]
            self.write_offs_gpu = kt_pair[1]
            # Update `seq_lens_gpu` via the pinned slab row 2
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

        # Heterogeneous per-layer KV metadata (`FastV` / `PyramidDrop`): 1 packed `[L_pool, 3, pad_b]`
        # async DMA with constant GPU addresses -> 100% Full CUDA Graph compatible!
        if self.layer_seq_lens is not None and self._step_start_layer_lens is not None:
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
            else:
                k = self._step_len_planned
                wb_3d: list[list[list[int]]] = []
                wo_3d: list[list[list[int]]] = []
                for li in range(n_pl):
                    st_l = self._step_start_layer_lens[li]
                    cu_l = self.layer_seq_lens[li]
                    wb_l: list[list[int]] = []
                    wo_l: list[list[int]] = []
                    for bi in range(pad_b):
                        rb_i: list[int] = []
                        ro_i: list[int] = []
                        if bi < bsz and active[bi]:
                            bp_li = st_l[bi]
                            bt = bt_all[bi]
                            for j in range(k):
                                p_j = bp_li + j
                                rb_i.append(bt[p_j // bs])
                                ro_i.append(p_j % bs)
                        else:
                            rb_i.extend([dummy] * k)
                            ro_i.extend([0] * k)
                        wb_l.append(rb_i)
                        wo_l.append(ro_i)
                        if l_pin_np is not None:
                            l_pin_np[l_ring, li, 2, bi] = (cu_l[bi] if (bi < bsz and cu_l[bi] > 0) else 1)
                        else:
                            l_pin_ring[l_ring, li, 2, bi] = (cu_l[bi] if (bi < bsz and cu_l[bi] > 0) else 1)
                    wb_3d.append(wb_l)
                    wo_3d.append(wo_l)
                lk_key = (pad_b, k)
                lkt_pair = self._static_layer_ktok_bufs.get(lk_key)
                if lkt_pair is None:
                    lkt_pair = (
                        torch.empty((n_pl, pad_b, k), dtype=torch.long, device=dev),
                        torch.empty((n_pl, pad_b, k), dtype=torch.long, device=dev),
                    )
                    self._static_layer_ktok_bufs[lk_key] = lkt_pair
                    self.addr_version += 1
                lkt_pair[0].copy_(torch.tensor(wb_3d, dtype=torch.long), non_blocking=is_cuda_dev)
                lkt_pair[1].copy_(torch.tensor(wo_3d, dtype=torch.long), non_blocking=is_cuda_dev)
                l_sl.copy_(l_pin_ring[l_ring, :, 2, :], non_blocking=is_cuda_dev)
                if is_cuda_dev:
                    ev_l = l_evs[l_ring]
                    if ev_l is None:
                        ev_l = torch.cuda.Event()
                        l_evs[l_ring] = ev_l
                    ev_l.record()
                self.layer_write_bids_gpu = lkt_pair[0]
                self.layer_write_offs_gpu = lkt_pair[1]
                self.layer_seq_lens_gpu = l_sl
        else:
            self.layer_write_bids_gpu = None
            self.layer_write_offs_gpu = None
            self.layer_seq_lens_gpu = None

        # Build/update GPU-resident block_table_gpu [pad_b, bt_cap_blks].
        # On CUDA, quantize `bt_cap_blks` to powers of 2 (>= 8) so long decodes cross column
        # boundaries at most O(log L) times instead of recapturing a CUDA Graph every `block_size` tokens!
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
        need_fi = (
            (self.layer_seq_lens is None)
            and (not self._skip_flashinfer)
            and ((not is_cuda_dev) or flashinfer_available())
        )

        if bt_up_to_date and not need_fi:
            # Hot steady-state FULL CUDA Graph path (15/16 decode tokens): block_table_gpu is unchanged
            # and seq_lens_gpu was ALREADY updated in the single packed async `meta_gpu.copy_` above!
            self.block_table_gpu = prev_t[0]
            self.kv_indptr_gpu = None
            self.kv_indices_gpu = None
            self.kv_last_page_len_gpu = None
            self._fi_plan_sig = ()
            self._step_preallocated = True
            return snapshot

        bt_gpu, bt_cpu, bt_cpu_np, bt_pin, bt_pin_np, bt_evs, created_bt = self._get_or_alloc_bt_slab(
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

        if need_fi:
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
        else:
            self.kv_indptr_gpu = None
            self.kv_indices_gpu = None
            self.kv_last_page_len_gpu = None
            self._fi_plan_sig = ()
        self._step_preallocated = True
        return snapshot

    def _append_layer_kv(self, layer_idx: int, key_states: Any, value_states: Any) -> None:
        bsz = int(key_states.shape[0])
        step_len = int(key_states.shape[-2])

        # Fast path: `begin_step` pre-materialized GPU scatter indices -> 1 vectorized op, 100% CUDA Graph safe!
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

        # Fallback if caller invoked `model(...)` directly without `begin_step()`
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
        self._bt_pin_bufs.clear()
        self._static_write_bufs.clear()
        self._static_ktok_bufs.clear()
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


def _sdpa_gqa(q: Any, k: Any, v: Any, *, attn_mask: Any | None, scale: float | None, is_causal: bool) -> Any:
    import torch.nn.functional as F  # type: ignore[import-not-found]

    hq, hk = int(q.shape[1]), int(k.shape[1])
    if hq != hk:
        g = hq // hk
        k = k.repeat_interleave(g, dim=1)
        v = v.repeat_interleave(g, dim=1)
    return F.scaled_dot_product_attention(
        q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=is_causal, scale=scale
    )


def _celeris_paged_attention_forward(
    module: Any,
    query: Any,
    key: Any,
    value: Any,
    attention_mask: Any | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    is_causal: bool | None = None,
    **kwargs: Any,
) -> tuple[Any, None]:
    """HF `ALL_ATTENTION_FUNCTIONS` kernel over `PagedRadixCache`:
    CUDA decode (`q_len==1`): Batched FlashInfer CSR -> Batched Triton Paged-GQA -> exact GQA SDPA.
    """
    import torch  # type: ignore[import-not-found]

    cache: PagedRadixCache | None = getattr(module, "_celeris_paged_cache", None)
    backend_ref = getattr(module, "_celeris_paged_backend", None)
    layer_idx = getattr(module, "layer_idx", None)
    n_real = len(cache.block_tables) if cache is not None else 0
    bsz_q = int(query.shape[0])
    pool_idx = (
        cache.pool_layer_index(int(layer_idx))
        if (cache is not None and layer_idx is not None)
        else -1
    )
    # Accept both exact `bsz_q == n_real` AND bucket-padded `bsz_q == cache._step_bucket_b >= n_real`!
    if (
        cache is None
        or getattr(backend_ref, "_hooks_suspended", False)
        or layer_idx is None
        or pool_idx < 0
        or pool_idx >= cache.pool.n_layers
        or not (bsz_q == n_real or (cache._step_preallocated and bsz_q == cache._step_bucket_b))
    ):
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS  # type: ignore[import-not-found]

        orig = getattr(module, "_celeris_orig_attn_impl", None) or "sdpa"
        if orig == "celeris_paged":
            orig = "sdpa"
        fb = ALL_ATTENTION_FUNCTIONS.get(orig) or ALL_ATTENTION_FUNCTIONS.get("sdpa")
        return fb(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, is_causal=is_causal, **kwargs)

    bsz, h_q, q_len, d_h = query.shape
    scale = float(scaling) if scaling is not None else (d_h ** -0.5)

    # Extract per-layer sliding window (Gemma2/Gemma3/OLMo3/Mistral-SWA) so SWA layers never
    # attend past `[seq_len - sliding_window, seq_len)` while full_attention layers keep `None`.
    sw_val: Any = getattr(module, "sliding_window", None)
    if sw_val is None:
        cfg_m = getattr(module, "config", None)
        if cfg_m is not None:
            lt_m = getattr(cfg_m, "layer_types", None)
            if isinstance(lt_m, (list, tuple)) and layer_idx is not None and int(layer_idx) < len(lt_m):
                if "sliding" in str(lt_m[int(layer_idx)]).lower():
                    sw_val = getattr(cfg_m, "sliding_window", None)
            elif getattr(module, "is_sliding", False):
                sw_val = getattr(cfg_m, "sliding_window", None)
            elif lt_m is None:
                sw_val = getattr(cfg_m, "sliding_window", None)
    sw_i: int | None = int(sw_val) if (sw_val is not None and int(sw_val) > 0) else None

    # 0. Native faithful decode-time AttentionIntervention hook (PASTA / SpotLight / ACT)
    # Intercepts ONLY targeted FullAttn layers while non-intervened layers stay on FlashInfer/Triton!
    attn_interv = getattr(backend_ref, "_attn_intervention", None) if backend_ref is not None else None
    if attn_interv is not None and layer_idx is not None and attn_interv.applies_to(int(layer_idx)):
        from celeris.attn_intervention import run_intervened_paged_attention

        active_items = getattr(backend_ref, "_active_items_ref", ()) if backend_ref is not None else ()
        out_iv = run_intervened_paged_attention(
            intervention=attn_interv,
            cache=cache,
            pool_idx=pool_idx,
            layer_idx=int(layer_idx),
            query=query,
            scale=scale,
            sliding_window=sw_i,
            n_real=n_real,
            active_items=active_items,
        )
        return out_iv, None

    # 1. Batched Zero-Copy CUDA Decode Fast Paths (1 kernel for entire batch B_pad, ZERO gather copy!)
    if q_len == 1 and query.is_cuda and cache._step_preallocated and not getattr(cache, "_force_reference_sdpa", False):
        k_p = cache.pool.k_pool[pool_idx]
        v_p = cache.pool.v_pool[pool_idx]
        # 1a. True Batched FlashInfer CSR wrapper (reads directly from k_pool/v_pool in HND layout).
        # Skipped in Full CUDA Graph mode (`_skip_flashinfer=True`) so warmup & capture run the exact
        # same Triton Paged-GQA kernel without wasting a 128 MiB workspace or JIT-compiling FlashInfer.
        if (
            not getattr(cache, "_skip_flashinfer", False)
            and flashinfer_available()
            and cache.kv_indptr_gpu is not None
        ):
            runner = getattr(backend_ref, "_fi_runner", None) if backend_ref is not None else cache._fi_runner
            if runner is None:
                runner = FlashInferBatchedPagedRunner(query.device)
                if backend_ref is not None:
                    backend_ref._fi_runner = runner
                else:
                    cache._fi_runner = runner
            try:
                fi_out = runner.decode(
                    query,
                    k_p,
                    v_p,
                    kv_indptr=cache.kv_indptr_gpu,
                    kv_indices=cache.kv_indices_gpu,
                    kv_last_page_len=cache.kv_last_page_len_gpu,
                    plan_sig=cache._fi_plan_sig,
                    scale=scale,
                    sliding_window=sw_i,
                )
            except TypeError:
                fi_out = (
                    runner.decode(
                        query,
                        k_p,
                        v_p,
                        kv_indptr=cache.kv_indptr_gpu,
                        kv_indices=cache.kv_indices_gpu,
                        kv_last_page_len=cache.kv_last_page_len_gpu,
                        plan_sig=cache._fi_plan_sig,
                        scale=scale,
                    )
                    if sw_i is None
                    else None
                )
            if fi_out is not None:
                return fi_out, None
        # 1b. True Batched Triton Paged-GQA Decode Kernel (1 kernel, zero copy, CUDA Graph capturable!)
        eff_sl_gpu = cache.layer_seq_lens_gpu[pool_idx] if cache.layer_seq_lens_gpu is not None else cache.seq_lens_gpu
        if cache.block_table_gpu is not None and eff_sl_gpu is not None:
            try:
                tr_out = triton_paged_gqa_decode(
                    query,
                    k_p,
                    v_p,
                    cache.block_table_gpu,
                    eff_sl_gpu,
                    scale=scale,
                    sliding_window=sw_i,
                )
            except TypeError:
                tr_out = (
                    triton_paged_gqa_decode(
                        query,
                        k_p,
                        v_p,
                        cache.block_table_gpu,
                        eff_sl_gpu,
                        scale=scale,
                    )
                    if sw_i is None
                    else None
                )
            if tr_out is not None:
                return tr_out, None
            # 1c. Pure-PyTorch GPU-indirect Batched Paged-GQA SDPA (zero CPU copies, 100% CUDA Graph safe!)
            try:
                return (
                    pytorch_paged_gqa_decode(
                        query,
                        k_p,
                        v_p,
                        cache.block_table_gpu,
                        eff_sl_gpu,
                        scale=scale,
                        sliding_window=sw_i,
                    ),
                    None,
                )
            except TypeError:
                if sw_i is None:
                        return (
                            pytorch_paged_gqa_decode(
                                query,
                                k_p,
                                v_p,
                                cache.block_table_gpu,
                                eff_sl_gpu,
                                scale=scale,
                            ),
                            None,
                        )

    # 1d. CUDA Graph-safe Multi-Token Paged-GQA Verify Fast Path (`2 <= q_len <= 8`):
    # Zero `gather_slot_kv` copies, zero dynamic shapes, 100% causally exact (`seq_len_j = S_end - (q_len - 1 - j)`),
    # and 100% capturable inside Full CUDA Graph for `B=1` speculative verification!
    eff_sl_gpu_v = cache.layer_seq_lens_gpu[pool_idx] if cache.layer_seq_lens_gpu is not None else cache.seq_lens_gpu
    if (
        1 < q_len <= 8
        and query.is_cuda
        and cache._step_preallocated
        and cache.block_table_gpu is not None
        and eff_sl_gpu_v is not None
        and not getattr(cache, "_force_reference_sdpa", False)
    ):
        k_p = cache.pool.k_pool[pool_idx]
        v_p = cache.pool.v_pool[pool_idx]
        q_outs: list[Any] = []
        tr_all_ok = True
        for j_q in range(q_len):
            q_j = query[:, :, j_q : j_q + 1, :]
            off_j = q_len - 1 - j_q
            sl_j = (eff_sl_gpu_v - off_j).clamp_min(1) if off_j > 0 else eff_sl_gpu_v
            try:
                o_j = triton_paged_gqa_decode(
                    q_j,
                    k_p,
                    v_p,
                    cache.block_table_gpu,
                    sl_j,
                    scale=scale,
                    sliding_window=sw_i,
                )
            except TypeError:
                o_j = (
                    triton_paged_gqa_decode(
                        q_j, k_p, v_p, cache.block_table_gpu, sl_j, scale=scale
                    )
                    if sw_i is None
                    else None
                )
            if o_j is None:
                tr_all_ok = False
                break
            q_outs.append(o_j)
        if tr_all_ok and len(q_outs) == q_len:
            return torch.cat(q_outs, dim=1), None

    # 2. Exact heterogeneous-length GQA SDPA (CPU / multi-token verify / chunked prefill / SWA fallback)
    outs = []
    for bi in range(bsz):
        if bi < n_real:
            seq_l = cache.slot_layer_seq_len(pool_idx, bi)
            k_bi, v_bi = cache.pool.gather_slot_kv(
                pool_idx, cache.block_tables[bi], seq_l, out_dtype=query.dtype
            )
        else:
            # Bucket-padded dummy slot: 1-token dummy attention (result discarded by StepExecutor)
            seq_l = 1
            k_bi, v_bi = cache.pool.gather_slot_kv(
                pool_idx, [cache.pool.dummy_block_id], 1, out_dtype=query.dtype
            )
        q_bi = query[bi : bi + 1]
        if q_len == 1 or seq_l <= 1 or seq_l < q_len:
            if sw_i is not None and seq_l > sw_i:
                k_bi = k_bi[:, :, seq_l - sw_i :, :]
                v_bi = v_bi[:, :, seq_l - sw_i :, :]
            o_bi = _sdpa_gqa(q_bi, k_bi, v_bi, attn_mask=None, scale=scale, is_causal=False)
        elif q_len == seq_l and (sw_i is None or seq_l <= sw_i):
            o_bi = _sdpa_gqa(q_bi, k_bi, v_bi, attn_mask=None, scale=scale, is_causal=True)
        else:
            q_pos = torch.arange(seq_l - q_len, seq_l, device=query.device)[:, None]
            k_pos = torch.arange(seq_l, device=query.device)[None, :]
            cmask = k_pos <= q_pos
            if sw_i is not None:
                cmask = cmask & (k_pos > (q_pos - sw_i))
            o_bi = _sdpa_gqa(q_bi, k_bi, v_bi, attn_mask=cmask, scale=scale, is_causal=False)
        outs.append(o_bi)
    out_t = torch.cat(outs, dim=0).transpose(1, 2).contiguous()  # [B, q_len, H_q, D]
    return out_t, None


def _celeris_paged_mask_interface(*args: Any, **kwargs: Any) -> Any:
    """Mask builder for `_attn_implementation='celeris_paged'`:
    - Fast-paths 1-token unmasked decode (`q_length == 1, attention_mask is None`) to `None` with
      zero allocation (safe for Full CUDA Graph capture!).
    - Delegates multi-token prefill (`DynamicCache` / staircase / chunked prefill) to HF's native
      `sdpa` mask builder so causal & sliding-window masks stay 100% exact!
    """
    if kwargs.get("q_length") == 1 and kwargs.get("attention_mask") is None:
        return None
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS  # type: ignore[import-not-found]

    sdpa_fn = ALL_MASK_ATTENTION_FUNCTIONS.get("sdpa")
    if sdpa_fn is None:
        return None
    return sdpa_fn(*args, **kwargs)


def register_paged_attention() -> bool:
    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS  # type: ignore[import-not-found]

        if "celeris_paged" not in ALL_ATTENTION_FUNCTIONS:
            ALL_ATTENTION_FUNCTIONS.register("celeris_paged", _celeris_paged_attention_forward)
        # Also register in transformers v5 `ALL_MASK_ATTENTION_FUNCTIONS` so multi-chunk / staircase
        # prefill while `_attn_implementation == "celeris_paged"` generates exact SDPA causal masks!
        try:
            from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS  # type: ignore[import-not-found]

            if "celeris_paged" not in ALL_MASK_ATTENTION_FUNCTIONS and "sdpa" in ALL_MASK_ATTENTION_FUNCTIONS:
                ALL_MASK_ATTENTION_FUNCTIONS.register("celeris_paged", _celeris_paged_mask_interface)
        except Exception:
            pass
        return True
    except Exception:
        return False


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
            new_bids = self.block_pool.alloc(rem_blks) if rem_blks > 0 else []
            all_bids = matched_bids + new_bids
            for l_i, (k_l, v_l) in enumerate(pairs):
                l_seq = layer_lens[l_i]
                if matched_toks < l_seq:
                    self.block_pool.write_slot_tokens(
                        l_i,
                        all_bids,
                        matched_toks,
                        k_l[0, :, matched_toks:l_seq, :].to(device=self.device, dtype=self.block_pool.dtype),
                        v_l[0, :, matched_toks:l_seq, :].to(device=self.device, dtype=self.block_pool.dtype),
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


try:
    from transformers.cache_utils import LinearAttentionCacheLayerMixin as _LinearLayerBase  # type: ignore[import-not-found]
except Exception:
    _LinearLayerBase = object  # type: ignore[assignment, misc]


class _HybridStaticRecurrentLayer(_LinearLayerBase):  # type: ignore[valid-type, misc]
    """Static-address capacity-pooled recurrent/conv layer for Hybrid & Pure-Linear Full CUDA Graph decode.

    Stores per-leaf capacity pools `[cap_b, ...]` (supporting arbitrary int/tuple leaf keys for
    HF single-tensor states, FLA heterogeneous `conv_state=(q, k, v)` tuples with optional `None`
    placeholders, `ffn_state`, and tuple/dataclass `recurrent_state` like MesaNet/Mamba3/PrecondGDN)
    and exposes pointer-invariant `[:pad_b]` views so CUDA Graph addresses stay 100% constant across
    bucket bounces, refills, and in-place shrinks.
    """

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
        # Independent conv vs recurrent populated flags (eliminates shared `has_previous_state[0]` collision!).
        self._has_conv_state: dict[Any, bool] = dict.fromkeys(range(self.number_of_states), False)
        self._has_rec_state: dict[Any, bool] = dict.fromkeys(range(self.number_of_states), False)
        self.has_previous_state: dict[Any, bool] = dict.fromkeys(range(self.number_of_states), False)
        self.conv_kernel_size: dict[Any, int | None] = dict.fromkeys(range(self.number_of_states))
        self.cumulative_length_linear = torch.tensor(0, dtype=torch.long, device=device)
        self._seq_len_py: int = 0
        self.record_past = False

        # Lightweight pytree schemas for zero-allocation container reconstruction inside CUDA Graph.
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
        # Two-phase OOM-atomic allocation: build all resized pools in temporary dicts first
        # and swap ONLY after every allocation succeeds (zero cross-pool shape corruption on OOM!).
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
        for c_leaves, r_leaves, sc in extracted:
            rb = 1
            for k, t in c_leaves.items():
                if torch.is_tensor(t) and k in self._conv_pools:
                    rb = int(t.shape[0])
                    self._conv_pools[k][row : row + rb].copy_(
                        t.detach().to(device=self.device, dtype=self._conv_pools[k].dtype)
                    )
                    self._has_conv_state[k] = True
                    self.has_previous_state[k] = True
            for k, t in r_leaves.items():
                if torch.is_tensor(t) and k in self._rec_pools:
                    rb = int(t.shape[0])
                    self._rec_pools[k][row : row + rb].copy_(
                        t.detach().to(device=self.device, dtype=self._rec_pools[k].dtype)
                    )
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

    def shrink_capacity(self, new_cap: int) -> bool:
        """Physically shrink preallocated GPU recurrent/conv pool rows to `max(1, active_b, new_cap)` on OOM.

        Frees real VRAM immediately (unlike `shrink_inplace`, which preserves capacity for zero-recapture
        CUDA Graph reuse) and bumps `addr_version` via `_on_realloc` so graphs recapture cleanly.
        """
        target_cap = max(1, int(self._active_b), int(new_cap))
        if target_cap >= int(self._cap_b) or (not self._conv_pools and not self._rec_pools):
            return False
        act_b = int(self._active_b)
        for pools_d, views_d in ((self._conv_pools, self.conv_states), (self._rec_pools, self.recurrent_states)):
            for k in list(pools_d.keys()):
                old_p = pools_d[k]
                if int(old_p.shape[0]) <= target_cap:
                    continue
                new_p = old_p[:target_cap].detach().clone().contiguous()
                pools_d[k] = new_p
                views_d[k] = new_p[: max(1, min(int(self._bucket_b), target_cap))]
                del old_p
        self._cap_b = target_cap
        self._bucket_b = max(1, min(int(self._bucket_b), target_cap))
        self._bound_bucket_b = -1
        self._bound_active_b = -1
        self._pad_needs_zero = True
        if self._on_realloc is not None:
            self._on_realloc()
        if act_b > 0:
            self.bind_bucket(max(act_b, min(self._bucket_b, target_cap)))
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
        # Use fast on-GPU clone (~3ms) when ample free VRAM exists, or spill to CPU RAM on tight cards
        # (e.g. 22 GiB L4) so multi-GB FP32 recurrent states never cause CUDA Graph capture OOM.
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
    ) -> Any:
        """Extract a standalone `B=1` deep copy of `conv` | `ffn` | `rec` state for `slot_idx`."""
        torch = _torch
        if torch is None:
            import torch  # type: ignore[import-not-found]

        si = int(slot_idx)
        tdev = torch.device(target_device) if target_device is not None else None

        def _slice_one(pool: Any) -> Any:
            row = pool[si : si + 1].detach()
            if tdev is not None and row.device != tdev:
                return row.to(device=tdev, copy=True)
            return row.clone().contiguous()

        if kind == "rec":
            sc = self._rec_schema
            if sc is not None:
                keys = self._rec_keys
                if not keys:
                    return reconstruct_state_value(sc, ()) if self._has_empty_rec_schema else None
                if sc is _TENSOR_SCHEMA:
                    k0 = keys[0]
                    return _slice_one(self._rec_pools[k0]) if (self._has_rec_state.get(k0, False) and k0 in self._rec_pools) else None
                if not all(self._has_rec_state.get(k, False) and k in self._rec_pools for k in keys):
                    return None
                return reconstruct_state_value(sc, [_slice_one(self._rec_pools[k]) for k in keys])
            return _slice_one(self._rec_pools[0]) if (self._has_rec_state.get(0, False) and 0 in self._rec_pools) else None

        if kind == "conv":
            sc = self._conv_schema
            if sc is not None:
                keys = self._conv_keys
                if not keys:
                    return reconstruct_state_value(sc, ()) if self._has_empty_conv_schema else None
                if sc is _TENSOR_SCHEMA:
                    k0 = keys[0]
                    return _slice_one(self._conv_pools[k0]) if (self._has_conv_state.get(k0, False) and k0 in self._conv_pools) else None
                if not all(self._has_conv_state.get(k, False) and k in self._conv_pools for k in keys):
                    return None
                return reconstruct_state_value(sc, [_slice_one(self._conv_pools[k]) for k in keys])
            return _slice_one(self._conv_pools[0]) if (self._has_conv_state.get(0, False) and 0 in self._conv_pools) else None

        if kind == "ffn":
            sc = self._ffn_schema
            if sc is not None:
                keys = self._ffn_keys
                if not keys:
                    return reconstruct_state_value(sc, ()) if self._has_empty_ffn_schema else None
                if sc is _TENSOR_SCHEMA:
                    k0 = keys[0]
                    return _slice_one(self._conv_pools[k0]) if (self._has_conv_state.get(k0, False) and k0 in self._conv_pools) else None
                if not all(self._has_conv_state.get(k, False) and k in self._conv_pools for k in keys):
                    return None
                return reconstruct_state_value(sc, [_slice_one(self._conv_pools[k]) for k in keys])
            return _slice_one(self._conv_pools[1]) if (self._has_conv_state.get(1, False) and 1 in self._conv_pools) else None

        raise ValueError(f"Unknown state kind={kind!r}; expected 'conv', 'ffn', or 'rec'")

    def extract_hf_layer(
        self,
        slot_idx: int,
        *,
        seq_len: int = 0,
        target_device: Any | None = None,
    ) -> Any:
        """Extract a standalone `B=1` HF `LinearAttentionLayer` snapshot for `slot_idx`."""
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

        def _slice_one(pool: Any) -> Any:
            row = pool[si : si + 1].detach()
            if row.device != tdev:
                return row.to(device=tdev, copy=True)
            return row.clone().contiguous()

        for k, pool in self._conv_pools.items():
            if self._has_conv_state.get(k, False):
                t_c = _slice_one(pool)
                out.conv_states[k] = t_c
                out.is_conv_states_initialized[k] = True
                out.has_previous_state[k] = True
                out.conv_kernel_size[k] = self.conv_kernel_size.get(k, int(t_c.shape[-1]))
                if out.dtype is None:
                    out.dtype = t_c.dtype
        for k, pool in self._rec_pools.items():
            if self._has_rec_state.get(k, False):
                t_r = _slice_one(pool)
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

        # Ultra-fast single-tensor path (zero tuple/list overhead inside CUDA Graph capture!)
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

        # Generalized pytree path: tuple, list, dict, @dataclass (including None placeholders)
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
        # Zero-copy fast path when FLA / in-place SSM kernel already updated `target` in-place!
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
        # Never call `.item()` inside CUDA Graph capture — return Python-tracked count!
        return int(self._seq_len_py)

    def get_max_length(self) -> int:
        return -1

    def reset_empty(self) -> None:
        """Reset active slot count & populated flags to empty while retaining capacity pools for zero-recapture reuse."""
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
        """Deterministically free all GPU conv/recurrent capacity pools."""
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
    """Dual Paged-KV + Static-Address Recurrent layer for Parallel Hybrid blocks (e.g. Falcon-H1).

    Hosts BOTH `self_attn` (paged KV scatter into `KVBlockPool`) AND `mamba`/`linear_attn`
    (static-address capacity-pooled `conv_states` + `recurrent_states`) on the EXACT same `layer_idx`,
    enabling Full CUDA Graph capture (`graph=full`) with zero batch-dim mismatch and zero leaks.
    """

    is_sliding = False

    def __init__(
        self,
        cache: "PagedRadixCache",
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


class HybridPagedRecurrentCache(PagedRadixCache):
    """Unified Hybrid FullAttn-Paged + Static-Address Recurrent Cache enabling Hybrid Full CUDA Graphs.

    Allocates `KVBlockPool` ONLY for the `n_full_attn` FullAttn layers (75% KV pool VRAM savings
    on 3:1 hybrid architectures like Qwen3.5) while keeping all GDN/Linear/SSM conv & recurrent
    states in static-address capacity pools with zero-realloc bucket slicing and in-place compaction.
    """

    def __init__(
        self,
        pool: KVBlockPool,
        *,
        n_total_layers: int,
        full_attn_layer_indices: Sequence[int],
        recurrent_layer_indices: Sequence[int],
        block_tables: list[list[int]] | None = None,
        seq_lens: list[int] | None = None,
    ) -> None:
        super().__init__(pool, block_tables=block_tables, seq_lens=seq_lens)
        self.n_total_layers = int(n_total_layers)
        self.full_attn_layer_indices: tuple[int, ...] = tuple(int(i) for i in full_attn_layer_indices)
        self.recurrent_layer_indices: tuple[int, ...] = tuple(int(i) for i in recurrent_layer_indices)
        self._full_layer_to_pool: dict[int, int] = {
            li: idx for idx, li in enumerate(self.full_attn_layer_indices)
        }
        self._rec_set: frozenset[int] = frozenset(self.recurrent_layer_indices)
        layers: list[Any] = []
        self_wref = weakref.ref(self)

        def _on_rec_realloc() -> None:
            c = self_wref()
            if c is not None:
                c.addr_version += 1

        for li in range(self.n_total_layers):
            in_full = li in self._full_layer_to_pool
            in_rec = li in self._rec_set
            if in_full and in_rec:
                layers.append(_HybridParallelLayer(self, self._full_layer_to_pool[li], on_realloc=_on_rec_realloc))
            elif in_full:
                layers.append(_PagedRadixLayer(self, self._full_layer_to_pool[li]))
            elif in_rec:
                layers.append(_HybridStaticRecurrentLayer(pool.device, on_realloc=_on_rec_realloc))
            else:
                layers.append(_DummyEmptyCacheLayer())
        self.layers = layers
        self._b1_rec_snap_buf: dict[int, tuple[dict[Any, Any], dict[Any, Any]]] | None = None

    def pool_layer_index(self, layer_idx: int) -> int:
        return self._full_layer_to_pool.get(int(layer_idx), -1)

    def current_rec_capacity(self) -> int:
        """Return currently allocated batch-slot capacity across recurrent state pools (0 if unallocated)."""
        if not self.recurrent_layer_indices:
            return 0
        li0 = self.recurrent_layer_indices[0]
        if li0 >= len(self.layers):
            return 0
        return int(getattr(self.layers[li0], "_cap_b", 0) or 0)

    def get_conv_state(self, layer_idx: int, state_idx: int = 0) -> Any | None:
        lyr = self.layers[layer_idx]
        if state_idx == 0 and hasattr(lyr, "get_state_value"):
            return lyr.get_state_value("conv")
        has_c = getattr(lyr, "_has_conv_state", None)
        if isinstance(has_c, dict):
            return lyr.conv_states.get(state_idx) if has_c.get(state_idx, False) else None
        if getattr(lyr, "has_previous_state", {}).get(state_idx, False):
            return lyr.conv_states.get(state_idx)
        return None

    def update_conv_state(self, conv_states: Any, layer_idx: int, state_idx: int = 0, **kwargs: Any) -> Any:
        return self.layers[layer_idx].update_conv_state(conv_states, state_idx=state_idx, **kwargs)

    def get_recurrent_state(self, layer_idx: int, state_idx: int = 0) -> Any | None:
        lyr = self.layers[layer_idx]
        if state_idx == 0 and hasattr(lyr, "get_state_value"):
            return lyr.get_state_value("rec")
        has_r = getattr(lyr, "_has_rec_state", None)
        if isinstance(has_r, dict):
            return lyr.recurrent_states.get(state_idx) if has_r.get(state_idx, False) else None
        if getattr(lyr, "has_previous_state", {}).get(state_idx, False):
            return lyr.recurrent_states.get(state_idx)
        return None

    def update_recurrent_state(self, recurrent_states: Any, layer_idx: int, state_idx: int = 0, **kwargs: Any) -> Any:
        return self.layers[layer_idx].update_recurrent_state(recurrent_states, state_idx=state_idx, **kwargs)

    def is_recording_past(self, layer_idx: int) -> bool:
        return bool(getattr(self.layers[layer_idx], "record_past", False))

    def get_recurrent_states_to_keep(self, layer_idx: int | None = None) -> int:
        return 0

    def increase_count(self, layer_idx: int, state_idx: int = 0) -> None:
        lyr = self.layers[layer_idx]
        if hasattr(lyr, "increase_count"):
            lyr.increase_count(state_idx)

    def has_previous_state(self, layer_idx: int | None = None, state_idx: int | None = None) -> bool:
        if layer_idx is None:
            if not self.recurrent_layer_indices:
                return False
            layer_idx = self.recurrent_layer_indices[-1]
        lyr = self.layers[layer_idx]
        hp = getattr(lyr, "has_previous_state", None)
        if not isinstance(hp, dict):
            return False
        if state_idx is None:
            return all(hp.values()) if hp else False
        return bool(hp.get(state_idx, False))

    def recurrent_snapshot_bytes(self, cur_b: int | None = None) -> int:
        n = len(self.seq_lens) if cur_b is None else int(cur_b)
        if n <= 0 or not self.recurrent_layer_indices:
            return 0
        return int(sum(self.layers[li].snapshot_bytes(n) for li in self.recurrent_layer_indices))

    def would_snapshot_spill_cpu(self, cur_b: int | None = None) -> tuple[bool, int]:
        """Return `(stage_cpu, snap_bytes)` using the exact VRAM headroom rule of `snapshot_recurrent`."""
        n = len(self.seq_lens) if cur_b is None else int(cur_b)
        snap_b = self.recurrent_snapshot_bytes(n)
        if snap_b <= 0:
            return False, 0
        stage_cpu = True
        dev = self.pool.device
        if getattr(dev, "type", str(dev)).lower().startswith("cuda"):
            try:
                import torch  # type: ignore[import-not-found]

                if torch.cuda.is_available():
                    free_b, tot_b = torch.cuda.mem_get_info(dev)
                    cached_free_b = max(
                        0,
                        int(torch.cuda.memory_reserved(dev)) - int(torch.cuda.memory_allocated(dev)),
                    )
                    eff_free_b = int(free_b) + cached_free_b
                    if n == 1 and 0 < snap_b <= 64 * 1024 * 1024 and eff_free_b >= max(256 * 1024 * 1024, snap_b * 6):
                        stage_cpu = False
                    else:
                        min_headroom = max(4 * 1024**3, int(tot_b * 0.15), int(snap_b * 3))
                        if eff_free_b >= min_headroom:
                            stage_cpu = False
            except Exception:
                stage_cpu = True
        return stage_cpu, snap_b

    def snapshot_recurrent(self, cur_b: int | None = None) -> dict[int, tuple[dict[Any, Any], dict[Any, Any]]]:
        """Take a VRAM-aware snapshot of all recurrent & conv states for exact rollback.

        For `B == 1` speculative verification (`snap_b <= 64 MiB`), reuses a pre-allocated on-GPU
        scratch buffer (`_b1_rec_snap_buf`) via in-place `.copy_()` — zero CUDA allocations and
        zero PCIe D2H/H2D stalls (< 0.05 ms!).
        """
        n = len(self.seq_lens) if cur_b is None else int(cur_b)
        stage_cpu, _snap_b = self.would_snapshot_spill_cpu(n)
        if stage_cpu and _snap_b > 0:
            from celeris.memory import get_memory_arena

            get_memory_arena().reclaim_for(_snap_b)
        if n == 1 and not stage_cpu:
            buf = self._b1_rec_snap_buf
            if buf is not None:
                valid = True
                for li in self.recurrent_layer_indices:
                    pair = buf.get(li)
                    lyr = self.layers[li]
                    if pair is None or set(pair[0].keys()) != set(lyr._conv_pools.keys()) or set(pair[1].keys()) != set(lyr._rec_pools.keys()):
                        valid = False
                        break
                if valid:
                    for li in self.recurrent_layer_indices:
                        lyr = self.layers[li]
                        cs_b, rs_b = buf[li]
                        for k, pool in lyr._conv_pools.items():
                            cs_b[k].copy_(pool[:1])
                        for k, pool in lyr._rec_pools.items():
                            rs_b[k].copy_(pool[:1])
                    return buf
            fresh = {
                li: self.layers[li].snapshot_real(1, stage_cpu=False)
                for li in self.recurrent_layer_indices
            }
            self._b1_rec_snap_buf = fresh
            return fresh
        return {
            li: self.layers[li].snapshot_real(n, stage_cpu=stage_cpu)
            for li in self.recurrent_layer_indices
        }

    def restore_recurrent_inplace(self, rec_snap: dict[int, tuple[dict[Any, Any], dict[Any, Any]]] | None) -> None:
        if not rec_snap:
            return
        for li, l_snap in rec_snap.items():
            self.layers[li].restore_real_inplace(l_snap)

    def begin_step(
        self,
        active_mask: Sequence[bool] | None = None,
        *,
        step_len: int = 1,
        bucket_b: int | None = None,
        need_rec_snapshot: bool = False,
    ) -> tuple[list[int], dict[int, tuple[dict[Any, Any], dict[Any, Any]]] | None]:
        kv_snap = super().begin_step(active_mask, step_len=step_len, bucket_b=bucket_b)
        pad_b = self._step_bucket_b
        cur_b = len(self.seq_lens)
        any_grew = False
        for li in self.recurrent_layer_indices:
            if self.layers[li].bind_bucket(pad_b):
                any_grew = True
        if any_grew:
            self.version += 1
        rec_snap = self.snapshot_recurrent(cur_b) if need_rec_snapshot else None
        return kv_snap, rec_snap

    def rollback_to(self, snapshot: Any) -> None:
        if isinstance(snapshot, tuple) and len(snapshot) == 2 and isinstance(snapshot[0], list):
            kv_snap, rec_snap = snapshot
            super().rollback_to(kv_snap)
            self.restore_recurrent_inplace(rec_snap)
            return
        super().rollback_to(snapshot)

    def shrink(self, keep_idx: Any) -> None:
        keep_py = keep_idx.tolist() if hasattr(keep_idx, "tolist") else [int(x) for x in keep_idx]
        super().shrink(keep_idx)
        for li in self.recurrent_layer_indices:
            self.layers[li].shrink_inplace(keep_py)

    def shrink_rec_capacity(self, new_cap: int) -> bool:
        """Physically shrink preallocated GPU recurrent/conv pool rows across all recurrent layers."""
        eff_cap = max(1, len(self.seq_lens), int(new_cap))
        any_shrank = False
        for li in self.recurrent_layer_indices:
            if li < len(self.layers) and self.layers[li].shrink_capacity(eff_cap):
                any_shrank = True
        if any_shrank:
            self._b1_rec_snap_buf = None
            self.version += 1
        return any_shrank

    def reset_empty(self, *, shrink_if_low_vram: bool = False) -> None:
        super().reset_empty()
        should_shrink = False
        # Never tear down a vLLM-style fixed pool (`allow_grow=False`) between calls!
        if shrink_if_low_vram and bool(getattr(self.pool, "allow_grow", True)) and self.current_rec_capacity() > 4:
            dev = self.pool.device
            if getattr(dev, "type", str(dev)).lower().startswith("cuda"):
                try:
                    torch = _torch
                    if torch is None:
                        import torch  # type: ignore[import-not-found]
                    if torch.cuda.is_available():
                        free_b, tot_b = torch.cuda.mem_get_info(dev)
                        cached_free_b = max(
                            0,
                            int(torch.cuda.memory_reserved(dev)) - int(torch.cuda.memory_allocated(dev)),
                        )
                        if (int(free_b) + cached_free_b) < max(1536 * 1024 * 1024, int(tot_b * 0.10)):
                            should_shrink = True
                except Exception:
                    should_shrink = False
        for li in self.recurrent_layer_indices:
            if li < len(self.layers):
                if should_shrink:
                    self.layers[li].release()
                else:
                    self.layers[li].reset_empty()

    def release_all(self) -> None:
        self._b1_rec_snap_buf = None
        for li in self.recurrent_layer_indices:
            if li < len(self.layers):
                self.layers[li].release()
        super().release_all()

    def extract_slot_cache(self, slot_idx: int, *, target_device: Any | None = None) -> Any:
        """Extract a standalone `B=1` HF `DynamicCache` for `slot_idx` (FullAttn KV + recurrent/conv states).

        Enables zero-recomputation multi-turn incremental continuation via `HybridPrefixCache` or
        `ChunkedPrefillRunner.prefill_continuation(...)` with 100% bit-exact state preservation.
        """
        torch = _torch
        if torch is None:
            import torch  # type: ignore[import-not-found]
        from transformers.cache_utils import DynamicCache, DynamicLayer  # type: ignore[import-not-found]

        si = int(slot_idx)
        if si < 0 or si >= len(self.seq_lens):
            raise IndexError(f"slot_idx={si} out of range for HybridPagedRecurrentCache(n_slots={len(self.seq_lens)})")
        seq_l = int(self.seq_lens[si])
        bids = self.block_tables[si]
        tdev = torch.device(target_device) if target_device is not None else None

        out = DynamicCache()
        new_layers: list[Any] = []
        for li in range(self.n_total_layers):
            pool_idx = self._full_layer_to_pool.get(li, -1)
            in_rec = li in self._rec_set
            if pool_idx >= 0 and in_rec:
                # Parallel Hybrid layer (e.g. Falcon-H1): reconstruct `LinearAttentionAndFullAttentionLayer`
                # holding BOTH FullAttn KV tensors AND recurrent/conv states on the same layer index!
                l_seq = self.slot_layer_seq_len(pool_idx, si)
                k_one, v_one = self.pool.gather_slot_kv(pool_idx, bids, l_seq)
                if tdev is not None and k_one.device != tdev:
                    k_one = k_one.detach().to(device=tdev, copy=True)
                    v_one = v_one.detach().to(device=tdev, copy=True)
                else:
                    k_one = k_one.detach().clone().contiguous()
                    v_one = v_one.detach().clone().contiguous()
                rec_lyr = self.layers[li].extract_hf_layer(si, seq_len=seq_l, target_device=tdev)
                try:
                    from transformers.cache_utils import LinearAttentionAndFullAttentionLayer as _LAFALayer  # type: ignore[import-not-found]

                    pl = _LAFALayer(number_of_states=self.layers[li].number_of_states)
                    pl.keys = k_one
                    pl.values = v_one
                    pl.dtype = k_one.dtype
                    pl.device = k_one.device
                    pl.is_initialized = True
                    pl.conv_states = rec_lyr.conv_states
                    pl.recurrent_states = rec_lyr.recurrent_states
                    pl.is_conv_states_initialized = rec_lyr.is_conv_states_initialized
                    pl.is_recurrent_states_initialized = rec_lyr.is_recurrent_states_initialized
                    pl.has_previous_state = rec_lyr.has_previous_state
                    pl.conv_kernel_size = rec_lyr.conv_kernel_size
                    pl.cumulative_length_linear = rec_lyr.cumulative_length_linear
                    new_layers.append(pl)
                except Exception:
                    rec_lyr.keys = k_one
                    rec_lyr.values = v_one
                    rec_lyr.is_initialized = True
                    new_layers.append(rec_lyr)
            elif pool_idx >= 0:
                l_seq = self.slot_layer_seq_len(pool_idx, si)
                k_one, v_one = self.pool.gather_slot_kv(pool_idx, bids, l_seq)
                if tdev is not None and k_one.device != tdev:
                    k_one = k_one.detach().to(device=tdev, copy=True)
                    v_one = v_one.detach().to(device=tdev, copy=True)
                else:
                    k_one = k_one.detach().clone().contiguous()
                    v_one = v_one.detach().clone().contiguous()
                dl = DynamicLayer()
                dl.keys = k_one
                dl.values = v_one
                dl.dtype = k_one.dtype
                dl.device = k_one.device
                dl.is_initialized = True
                new_layers.append(dl)
            else:
                new_layers.append(self.layers[li].extract_hf_layer(si, seq_len=seq_l, target_device=tdev))
        out.layers = new_layers
        return out

    def extra_graph_ptrs(self) -> tuple[int, ...]:
        ptrs: list[int] = []
        for li in self.recurrent_layer_indices:
            ptrs.extend(self.layers[li].pool_ptrs())
        return tuple(ptrs)


class HybridPagedRecurrentBackend(PagedRadixBackend):
    """`CacheBackend` combining Paged FullAttn KV + Static-Address Recurrent Pool for Hybrid Full CUDA Graphs."""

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
        self.full_attn_layer_indices: tuple[int, ...] = tuple(
            getattr(model_adapter, "full_attn_layer_indices", ())
        )
        self.recurrent_layer_indices: tuple[int, ...] = tuple(
            getattr(model_adapter, "recurrent_layer_indices", ())
        )
        if not self.full_attn_layer_indices:
            raise ValueError("HybridPagedRecurrentBackend requires at least one FullAttn layer")
        model_dtype = dtype if dtype is not None else next(model_adapter.inner.parameters()).dtype
        eff_kv_dtype = resolve_kv_dtype(kv_dtype, model_dtype)
        # Allocate KVBlockPool ONLY for FullAttn layers (75% VRAM reduction on 3:1 hybrid models!).
        self.block_pool = KVBlockPool(
            n_layers=len(self.full_attn_layer_indices),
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
        self._hooks_suspended: bool = False
        register_paged_attention()

    def preallocate_empty_cache(
        self,
        rec_state_specs: dict[int, Any],
        *,
        cap_b: int | None = None,
    ) -> HybridPagedRecurrentCache | None:
        """vLLM-style `t=0` eager allocation of all recurrent/conv static pools before first decode."""
        eff_cap = int(cap_b) if (cap_b is not None and int(cap_b) > 0) else int(self.preallocate_rec_slots)
        if eff_cap <= 0 or not rec_state_specs or not self.recurrent_layer_indices:
            return None
        cache = HybridPagedRecurrentCache(
            self.block_pool,
            n_total_layers=self.adapter.n_layers,
            full_attn_layer_indices=self.full_attn_layer_indices,
            recurrent_layer_indices=self.recurrent_layer_indices,
        )
        try:
            any_pre = False
            for li in self.recurrent_layer_indices:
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

    def splice(
        self,
        cache: HybridPagedRecurrentCache | None,
        new_slots: list[Any],
        *,
        flush_tail: bool,
        max_tail_extra: int,
        min_rec_cap: int = 0,
    ) -> tuple[HybridPagedRecurrentCache, int]:
        _ = (flush_tail, max_tail_extra)
        created_cache = cache is None
        if cache is None:
            cache = HybridPagedRecurrentCache(
                self.block_pool,
                n_total_layers=self.adapter.n_layers,
                full_attn_layer_indices=self.full_attn_layer_indices,
                recurrent_layer_indices=self.recurrent_layer_indices,
            )
        existing_b = len(cache.seq_lens)
        if self.strict_fixed_slots and self.preallocate_rec_slots > 0:
            if existing_b + len(new_slots) > self.preallocate_rec_slots:
                raise RuntimeError(
                    f"Fixed recurrent slot pool full: {existing_b}+{len(new_slots)} > "
                    f"preallocate_rec_slots={self.preallocate_rec_slots} (strict fixed-pool forbids growth)"
                )
        bs = self.block_size
        slot_caches: list[Any] = []
        any_grew = False
        try:
            for slot in new_slots:
                sc = slot.payload
                slot_caches.append(sc)
                sc_layers = getattr(sc, "layers", None)
                if sc_layers is None:
                    raise TypeError("HybridPagedRecurrentBackend expects each PrefilledSlot.payload to be a hybrid Cache")
                layer_lens = [int(sc_layers[li].keys.shape[2]) for li in self.full_attn_layer_indices]
                is_hetero = len(set(layer_lens)) > 1
                seq_l = max(layer_lens) if layer_lens else 0
                total_blks = (seq_l + bs - 1) // bs if seq_l > 0 else 0
                bids = self.block_pool.alloc(total_blks) if total_blks > 0 else []
                try:
                    for pool_idx, li in enumerate(self.full_attn_layer_indices):
                        k_l = sc_layers[li].keys
                        v_l = sc_layers[li].values
                        l_seq = layer_lens[pool_idx]
                        if l_seq > 0:
                            self.block_pool.write_slot_tokens(
                                pool_idx,
                                bids,
                                0,
                                k_l[0, :, :l_seq, :].to(device=self.device, dtype=self.block_pool.dtype),
                                v_l[0, :, :l_seq, :].to(device=self.device, dtype=self.block_pool.dtype),
                            )
                except BaseException:
                    if bids:
                        self.block_pool.release(bids)
                    raise
                if is_hetero or cache.layer_seq_lens is not None:
                    l_rows = cache.enable_hetero_layer_lens()
                    for pool_idx, l_seq in enumerate(layer_lens):
                        l_rows[pool_idx].append(int(l_seq))
                cache.block_tables.append(bids)
                cache.seq_lens.append(seq_l)

            if self.strict_fixed_slots and self.preallocate_rec_slots > 0:
                eff_min_cap = int(self.preallocate_rec_slots)
            else:
                eff_min_cap = max(int(min_rec_cap or 0), int(getattr(self, "preallocate_rec_slots", 0)))
            for li in self.recurrent_layer_indices:
                src_lyrs = [sc.layers[li] for sc in slot_caches]
                if cache.layers[li].ingest_slots(existing_b, src_lyrs, min_cap_b=eff_min_cap):
                    any_grew = True
        except BaseException:
            if created_cache:
                cache.release_all()
            else:
                for bt in cache.block_tables[existing_b:]:
                    self.block_pool.release(bt)
                del cache.block_tables[existing_b:]
                del cache.seq_lens[existing_b:]
                if cache.layer_seq_lens is not None:
                    for l_row in cache.layer_seq_lens:
                        del l_row[existing_b:]
                    cache._step_start_layer_lens = [list(r) for r in cache.layer_seq_lens]
                cache._step_start_lens = list(cache.seq_lens)
                for li in self.recurrent_layer_indices:
                    lyr = cache.layers[li]
                    lyr._active_b = existing_b
                    lyr._pad_needs_zero = True
                    if existing_b > 0 and lyr._cap_b >= existing_b:
                        lyr.bind_bucket(existing_b)
            raise
        cache._step_start_lens = list(cache.seq_lens)
        if cache.layer_seq_lens is not None:
            cache._step_start_layer_lens = [list(r) for r in cache.layer_seq_lens]
        cache._step_preallocated = False
        cache._bt_full_dirty = True
        cache._bt_dirty_rows.clear()
        cache._bt_version += 1
        cache._bt_last_internal_ver = cache._bt_version
        if any_grew:
            cache.version += 1
        self.bind(cache)
        return cache, 0

    def prepare_step(
        self,
        cache: HybridPagedRecurrentCache,
        active_t: Any,
        *,
        step_len: int = 1,
        bucket_b: int | None = None,
        need_rec_snapshot: bool = False,
    ) -> tuple[int, Any]:
        active_py = [bool(x) for x in active_t.tolist()] if hasattr(active_t, "tolist") else [bool(x) for x in active_t]
        eff_bucket_b = bucket_b
        if self.strict_fixed_slots and self.preallocate_rec_slots > 0 and eff_bucket_b is not None:
            eff_bucket_b = min(int(eff_bucket_b), int(self.preallocate_rec_slots))
        snap = cache.begin_step(
            active_py,
            step_len=step_len,
            bucket_b=eff_bucket_b,
            need_rec_snapshot=need_rec_snapshot,
        )
        return cache.get_seq_length(), snap

    def rollback_step(self, cache: HybridPagedRecurrentCache, snapshot: Any) -> None:
        cache.rollback_to(snapshot)

    def bind(self, cache: HybridPagedRecurrentCache | None) -> None:
        if cache is None:
            self.clear()
            return
        from celeris.model_spec import bind_paged_attention_modules

        bind_paged_attention_modules(
            self.adapter.layers,
            self.full_attn_layer_indices,
            cache,
            self,
            self._bound_modules,
            self._orig_attn_impls,
        )


class _LayerStateListProxy:
    """List-like view over `PureRecurrentStaticCache.layers[*].(conv_states|recurrent_states)[0]`.

    Provides 100% compatibility with legacy transformers v4 `Mamba2Cache` callers indexing
    `cache.conv_states[layer_idx]` / `cache.ssm_states[layer_idx]` while keeping all storage
    inside the static-address `_HybridStaticRecurrentLayer` pools!
    """

    __slots__ = ("_layers", "_attr")

    def __init__(self, layers: list[_HybridStaticRecurrentLayer], attr: str) -> None:
        self._layers = layers
        self._attr = attr

    def __len__(self) -> int:
        return len(self._layers)

    def __getitem__(self, idx: int) -> Any:
        st_d = getattr(self._layers[idx], self._attr, None)
        return st_d.get(0) if isinstance(st_d, dict) else None

    def __setitem__(self, idx: int, val: Any) -> None:
        lyr = self._layers[idx]
        if self._attr == "conv_states":
            cur = lyr.conv_states.get(0)
            if cur is not None and hasattr(cur, "copy_") and tuple(cur.shape) == tuple(val.shape):
                if cur.data_ptr() != val.data_ptr():
                    cur.copy_(val)
            else:
                lyr.lazy_initialization(conv_states=val, state_idx=0)
                lyr.conv_states[0].copy_(val)
                lyr._has_conv_state[0] = True
                lyr.has_previous_state[0] = True
        else:
            lyr.update_recurrent_state(val, state_idx=0)

    def __iter__(self) -> Any:
        for i in range(len(self._layers)):
            yield self[i]


class _ListStyleSrcLayerShim:
    """Adapter exposing a v4 list-style `Mamba2Cache` or FLA `FLALayer.state` as a dict-style source for `ingest_slots`."""

    __slots__ = ("conv_states", "recurrent_states")

    def __init__(self, conv_t: Any | None, rec_t: Any | None, ffn_t: Any | None = None) -> None:
        self.conv_states: dict[Any, Any] = {}
        if conv_t is not None:
            self.conv_states[0] = conv_t
        if ffn_t is not None:
            self.conv_states[1] = ffn_t
        self.recurrent_states = {0: rec_t} if rec_t is not None else {}


class PureRecurrentStaticCache:
    """Zero-KV Static-Address Recurrent Cache enabling Full CUDA Graph on Pure-SSM / Linear / FLA models.

    Supports HuggingFace transformers v5 `DynamicCache` / `LinearAttention` methods (`layers[li]`,
    `get_conv_state`, `update_conv_state`, `get_recurrent_state`, `update_recurrent_state`),
    FLA `FLACache` dict-style access (`cache[li]['recurrent_state'|'conv_state'|'ffn_state']` with
    arbitrary tuple/list/dataclass state trees), AND legacy transformers v4 `Mamba2Cache` list-style
    attributes (`conv_states[li]`, `ssm_states[li]`, `update_ssm_state`).
    """

    def __init__(
        self,
        *,
        device: Any,
        n_total_layers: int,
        recurrent_layer_indices: Sequence[int] | None = None,
        seq_lens: list[int] | None = None,
        strict_fixed_slots: bool = False,
        fla_compat: bool = False,
    ) -> None:
        self.device = device
        self.n_total_layers = int(n_total_layers)
        self.recurrent_layer_indices: tuple[int, ...] = (
            tuple(int(i) for i in recurrent_layer_indices)
            if recurrent_layer_indices is not None
            else tuple(range(self.n_total_layers))
        )
        self._last_rec_layer: int = self.recurrent_layer_indices[-1] if self.recurrent_layer_indices else -1
        self.seq_lens: list[int] = [int(s) for s in (seq_lens or [])]
        self._step_start_lens: list[int] = list(self.seq_lens)
        self._step_in_progress: bool = False
        self._step_preallocated: bool = False
        self._step_bucket_b: int = 0
        self._step_len_planned: int = 1
        self._is_static_graph_cache: bool = True
        self._fla_compat: bool = bool(fla_compat)
        self.strict_fixed_slots: bool = bool(strict_fixed_slots)
        self.version: int = 0
        self.addr_version: int = 0
        self.layer_class_to_replicate = None

        # Static GPU per-slot RoPE offset buffers updated via pinned ring in `begin_step` (0 syncs).
        self.seqlen_offsets_gpu: Any | None = None
        self._static_seqlen_bufs: dict[int, Any] = {}
        self._seqlen_pin_bufs: dict[int, tuple[Any, Any, list[Any]]] = {}
        self._seqlen_ring_idx: int = 0

        self_wref = weakref.ref(self)

        def _on_realloc() -> None:
            c = self_wref()
            if c is not None:
                c.addr_version += 1

        self.layers: list[_HybridStaticRecurrentLayer] = [
            _HybridStaticRecurrentLayer(device, on_realloc=_on_realloc)
            for _ in range(self.n_total_layers)
        ]
        self._conv_proxy = _LayerStateListProxy(self.layers, "conv_states")
        self._ssm_proxy = _LayerStateListProxy(self.layers, "recurrent_states")
        self._fla_layer_views: list[dict[str, Any]] = [
            {"recurrent_state": None, "conv_state": None, "ffn_state": None, "attn_state": None}
            for _ in range(self.n_total_layers)
        ]
        self._b1_rec_snap_buf: dict[int, tuple[dict[Any, Any], dict[Any, Any]]] | None = None

    def __len__(self) -> int:
        return len(self.layers)

    def __getitem__(self, layer_idx: int) -> dict[str, Any]:
        """FLA `FLACache` dict-style layer protocol with generalized StateTree reconstruction."""
        li = int(layer_idx)
        lyr = self.layers[li]
        v = self._fla_layer_views[li]
        v["recurrent_state"] = lyr.get_state_value("rec")
        v["conv_state"] = lyr.get_state_value("conv")
        v["ffn_state"] = lyr.get_state_value("ffn")
        v["attn_state"] = None
        return v

    def __iter__(self) -> Any:
        for i in range(len(self.layers)):
            yield self[i]

    def update(
        self,
        *,
        recurrent_state: Any | None = None,
        attn_state: Any | None = None,
        conv_state: Any | None = None,
        ffn_state: Any | None = None,
        layer_idx: int = 0,
        offset: int | None = 1,
        cache_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """FLA `FLACache.update(...)` protocol copying recurrent/conv/ffn state trees in-place into static pools."""
        _ = (attn_state, cache_kwargs, kwargs)
        li = int(layer_idx)
        lyr = self.layers[li]
        if recurrent_state is not None:
            lyr.update_state_value("rec", recurrent_state)
        if conv_state is not None:
            lyr.update_state_value("conv", conv_state)
        if ffn_state is not None:
            lyr.update_state_value("ffn", ffn_state)
        if li == self._last_rec_layer:
            if self._step_in_progress:
                self._step_in_progress = False
            elif (not self._step_preallocated) and offset:
                inc = int(offset)
                if self.seq_lens:
                    for bi in range(len(self.seq_lens)):
                        self.seq_lens[bi] += inc
                    self._step_start_lens = list(self.seq_lens)
        return self[li]

    def finish_step(self) -> None:
        """Mark the current decode step complete so `get_seq_length()` reflects post-step lengths."""
        self._step_in_progress = False

    @property
    def conv_states(self) -> _LayerStateListProxy:
        return self._conv_proxy

    @property
    def ssm_states(self) -> _LayerStateListProxy:
        return self._ssm_proxy

    def get_seq_length(self, layer_idx: int = 0) -> int:
        # During a forward step (`_step_in_progress=True`), return pre-step seen tokens (`_step_start_lens`)
        # so RoPE `seqlen_offset` & `cache_position` never suffer an off-by-+1 shift!
        _ = layer_idx
        lens = self._step_start_lens if (self._step_in_progress and self._step_start_lens) else self.seq_lens
        return max(lens) if lens else 0

    def get_query_offset(self, layer_idx: int = 0) -> int:
        """Transformers v5 `Cache` protocol: query start offset for causal mask preprocessing."""
        return self.get_seq_length(layer_idx)

    def get_mask_sizes(self, query_length: Any, layer_idx: int = 0) -> tuple[int, int]:
        """Transformers v4/v5 `Cache` protocol: `(kv_length, kv_offset)`."""
        q_len = int(query_length.shape[0]) if hasattr(query_length, "shape") else int(query_length)
        return self.get_seq_length(layer_idx) + q_len, 0

    def get_max_cache_shape(self) -> int:
        return -1

    def current_rec_capacity(self) -> int:
        if not self.recurrent_layer_indices:
            return 0
        li0 = self.recurrent_layer_indices[0]
        if li0 >= len(self.layers):
            return 0
        return int(getattr(self.layers[li0], "_cap_b", 0) or 0)

    def get_conv_state(self, layer_idx: int, state_idx: int = 0) -> Any | None:
        lyr = self.layers[layer_idx]
        if state_idx == 0:
            return lyr.get_state_value("conv")
        if state_idx == 1 and lyr._ffn_schema is not None:
            return lyr.get_state_value("ffn")
        if lyr._has_conv_state.get(state_idx, False):
            return lyr.conv_states.get(state_idx)
        return None

    def update_conv_state(
        self,
        conv_states: Any,
        layer_idx: Any = 0,
        state_idx: int = 0,
        **kwargs: Any,
    ) -> Any:
        # Disambiguate legacy v4 `update_conv_state(layer_idx: int, new_conv_state: Tensor, cache_init=...)`
        # from v5 `update_conv_state(conv_states: Tensor, layer_idx: int, state_idx=0, ...)`.
        if isinstance(conv_states, int):
            li = int(conv_states)
            new_st = layer_idx
            return self.layers[li].update_conv_state(new_st, state_idx=state_idx, **kwargs)
        return self.layers[int(layer_idx)].update_conv_state(conv_states, state_idx=state_idx, **kwargs)

    def get_recurrent_state(self, layer_idx: int, state_idx: int = 0) -> Any | None:
        lyr = self.layers[layer_idx]
        if state_idx == 0:
            return lyr.get_state_value("rec")
        if lyr._has_rec_state.get(state_idx, False):
            return lyr.recurrent_states.get(state_idx)
        return None

    def update_recurrent_state(self, recurrent_states: Any, layer_idx: int, state_idx: int = 0, **kwargs: Any) -> Any:
        li = int(layer_idx)
        out = self.layers[li].update_recurrent_state(recurrent_states, state_idx=state_idx, **kwargs)
        if self._step_in_progress and li == self._last_rec_layer:
            self._step_in_progress = False
        return out

    def update_ssm_state(self, layer_idx: int, new_ssm_state: Any) -> Any:
        li = int(layer_idx)
        out = self.layers[li].update_recurrent_state(new_ssm_state, state_idx=0)
        if self._step_in_progress and li == self._last_rec_layer:
            self._step_in_progress = False
        return out

    def is_recording_past(self, layer_idx: int) -> bool:
        return bool(getattr(self.layers[layer_idx], "record_past", False))

    def get_recurrent_states_to_keep(self, layer_idx: int | None = None) -> int:
        return 0

    def increase_count(self, layer_idx: int, state_idx: int = 0) -> None:
        self.layers[int(layer_idx)].increase_count(state_idx)

    def has_previous_state(self, layer_idx: int | None = None, state_idx: int | None = None) -> bool:
        if layer_idx is None:
            if not self.recurrent_layer_indices:
                return False
            layer_idx = self.recurrent_layer_indices[-1]
        lyr = self.layers[int(layer_idx)]
        hp = lyr.has_previous_state
        if state_idx is None:
            return all(hp.values()) if hp else False
        return bool(hp.get(state_idx, False))

    def _stage_seqlen_offsets_gpu(self, pad_b: int, start_lens: list[int]) -> None:
        torch = _torch
        if torch is None:
            import torch  # type: ignore[import-not-found]

        dev = self.device
        is_cuda_dev = getattr(dev, "type", str(dev)).lower().startswith("cuda")
        gpu_buf = self._static_seqlen_bufs.get(pad_b)
        if gpu_buf is None:
            gpu_buf = torch.zeros((pad_b,), dtype=torch.long, device=dev)
            self._static_seqlen_bufs[pad_b] = gpu_buf
        pin_entry = self._seqlen_pin_bufs.get(pad_b)
        if pin_entry is None:
            n_slots = 32
            pin_ring = torch.zeros((n_slots, pad_b), dtype=torch.long, pin_memory=is_cuda_dev)
            try:
                pin_np = pin_ring.numpy()
            except Exception:
                pin_np = None
            evs: list[Any] = [None] * n_slots
            pin_entry = (pin_ring, pin_np, evs)
            self._seqlen_pin_bufs[pad_b] = pin_entry

        pin_ring, pin_np, evs = pin_entry
        ring = self._seqlen_ring_idx % len(evs)
        self._seqlen_ring_idx = (ring + 1) % len(evs)
        if is_cuda_dev:
            prev_ev = evs[ring]
            if prev_ev is not None and not prev_ev.query():
                prev_ev.synchronize()

        bsz = len(start_lens)
        if pin_np is not None:
            row_np = pin_np[ring]
            for bi in range(bsz):
                row_np[bi] = int(start_lens[bi])
            if pad_b > bsz:
                row_np[bsz:pad_b] = 0
        else:
            row_t = pin_ring[ring]
            for bi in range(bsz):
                row_t[bi] = int(start_lens[bi])
            if pad_b > bsz:
                row_t[bsz:pad_b].zero_()

        gpu_buf.copy_(pin_ring[ring], non_blocking=is_cuda_dev)
        if is_cuda_dev:
            ev = evs[ring]
            if ev is None:
                ev = torch.cuda.Event()
                evs[ring] = ev
            ev.record()
        self.seqlen_offsets_gpu = gpu_buf

    def ingest_batched(
        self,
        start_row: int,
        src_cache: Any,
        n_rows: int,
        *,
        src_start_row: int = 0,
        prompt_lens: Sequence[int] | None = None,
        min_cap_b: int = 0,
    ) -> bool:
        """Copy `n_rows` contiguous rows from a batched `src_cache` directly into static pools (1 copy/leaf)."""
        n = int(n_rows)
        if n <= 0 or src_cache is None:
            return False
        any_grew = False
        for li in self.recurrent_layer_indices:
            c_leaves, r_leaves, _attn, sc = extract_layer_leaves(src_cache, li)
            if self.layers[li].ingest_batched(
                start_row,
                (c_leaves, r_leaves, sc),
                n,
                src_start_row=src_start_row,
                min_cap_b=min_cap_b,
            ):
                any_grew = True
        if prompt_lens is not None:
            end_row = int(start_row) + n
            if len(self.seq_lens) < end_row:
                self.seq_lens.extend([0] * (end_row - len(self.seq_lens)))
            for idx_i, pl in enumerate(prompt_lens):
                if idx_i < n:
                    self.seq_lens[int(start_row) + idx_i] = int(pl)
            self._step_start_lens = list(self.seq_lens)
        self._step_preallocated = False
        self._step_in_progress = False
        if any_grew:
            self.version += 1
        return any_grew

    def begin_step(
        self,
        active_mask: Sequence[bool] | None = None,
        *,
        step_len: int = 1,
        bucket_b: int | None = None,
        need_rec_snapshot: bool = False,
    ) -> tuple[list[int], dict[int, tuple[dict[Any, Any], dict[Any, Any]]] | None]:
        bsz = len(self.seq_lens)
        active = (
            active_mask
            if isinstance(active_mask, list)
            else ([bool(x) for x in active_mask] if active_mask is not None else [True] * bsz)
        )
        snapshot = list(self.seq_lens)
        self._step_start_lens = list(self.seq_lens)
        self._step_in_progress = True
        s_len = max(1, int(step_len))
        self._step_len_planned = s_len
        for bi in range(bsz):
            if active[bi]:
                self.seq_lens[bi] += s_len

        pad_b = max(bsz, int(bucket_b or bsz))
        self._step_bucket_b = pad_b
        self._stage_seqlen_offsets_gpu(pad_b, self._step_start_lens)

        any_grew = False
        for li in self.recurrent_layer_indices:
            if self.layers[li].bind_bucket(pad_b):
                any_grew = True
        if any_grew:
            self.version += 1

        rec_snap = self.snapshot_recurrent(bsz) if need_rec_snapshot else None
        self._step_preallocated = True
        return snapshot, rec_snap

    def recurrent_snapshot_bytes(self, cur_b: int | None = None) -> int:
        n = len(self.seq_lens) if cur_b is None else int(cur_b)
        if n <= 0 or not self.recurrent_layer_indices:
            return 0
        return int(sum(self.layers[li].snapshot_bytes(n) for li in self.recurrent_layer_indices))

    def would_snapshot_spill_cpu(self, cur_b: int | None = None) -> tuple[bool, int]:
        """Return `(stage_cpu, snap_bytes)` using the exact VRAM headroom rule of `snapshot_recurrent`."""
        n = len(self.seq_lens) if cur_b is None else int(cur_b)
        snap_b = self.recurrent_snapshot_bytes(n)
        if snap_b <= 0:
            return False, 0
        stage_cpu = True
        if getattr(self.device, "type", str(self.device)).lower().startswith("cuda"):
            try:
                torch = _torch
                if torch is None:
                    import torch  # type: ignore[import-not-found]
                if torch.cuda.is_available():
                    free_b, tot_b = torch.cuda.mem_get_info(self.device)
                    cached_free_b = max(
                        0,
                        int(torch.cuda.memory_reserved(self.device))
                        - int(torch.cuda.memory_allocated(self.device)),
                    )
                    eff_free_b = int(free_b) + cached_free_b
                    if n == 1 and 0 < snap_b <= 64 * 1024 * 1024 and eff_free_b >= max(256 * 1024 * 1024, snap_b * 6):
                        stage_cpu = False
                    elif eff_free_b >= max(4 * 1024**3, int(tot_b * 0.15), int(snap_b * 3)):
                        stage_cpu = False
            except Exception:
                stage_cpu = True
        return stage_cpu, snap_b

    def snapshot_recurrent(self, cur_b: int | None = None) -> dict[int, tuple[dict[Any, Any], dict[Any, Any]]]:
        """Take a VRAM-aware snapshot of all pure-recurrent & conv states for exact rollback.

        Reuses a tiny pre-allocated GPU scratch buffer (`_b1_rec_snap_buf`) for `B == 1` speculative
        verification so snapshot/restore incurs 0 CUDA allocs and 0 PCIe copies.
        """
        n = len(self.seq_lens) if cur_b is None else int(cur_b)
        stage_cpu, _snap_b = self.would_snapshot_spill_cpu(n)
        if stage_cpu and _snap_b > 0:
            from celeris.memory import get_memory_arena

            get_memory_arena().reclaim_for(_snap_b)
        if n == 1 and not stage_cpu:
            buf = self._b1_rec_snap_buf
            if buf is not None:
                valid = True
                for li in self.recurrent_layer_indices:
                    pair = buf.get(li)
                    lyr = self.layers[li]
                    if pair is None or set(pair[0].keys()) != set(lyr._conv_pools.keys()) or set(pair[1].keys()) != set(lyr._rec_pools.keys()):
                        valid = False
                        break
                if valid:
                    for li in self.recurrent_layer_indices:
                        lyr = self.layers[li]
                        cs_b, rs_b = buf[li]
                        for k, pool in lyr._conv_pools.items():
                            cs_b[k].copy_(pool[:1])
                        for k, pool in lyr._rec_pools.items():
                            rs_b[k].copy_(pool[:1])
                    return buf
            fresh = {
                li: self.layers[li].snapshot_real(1, stage_cpu=False)
                for li in self.recurrent_layer_indices
            }
            self._b1_rec_snap_buf = fresh
            return fresh
        return {
            li: self.layers[li].snapshot_real(n, stage_cpu=stage_cpu)
            for li in self.recurrent_layer_indices
        }

    def restore_recurrent_inplace(self, rec_snap: dict[int, tuple[dict[Any, Any], dict[Any, Any]]] | None) -> None:
        if not rec_snap:
            return
        for li, l_snap in rec_snap.items():
            self.layers[li].restore_real_inplace(l_snap)

    def rollback_to(self, snapshot: Any) -> None:
        if isinstance(snapshot, tuple) and len(snapshot) == 2 and isinstance(snapshot[0], list):
            lens_snap, rec_snap = snapshot
            self.seq_lens = [int(x) for x in lens_snap]
            self._step_start_lens = list(self.seq_lens)
            self.restore_recurrent_inplace(rec_snap)
        elif isinstance(snapshot, list):
            self.seq_lens = [int(x) for x in snapshot]
            self._step_start_lens = list(self.seq_lens)
        self._step_in_progress = False
        self._step_preallocated = False

    def shrink(self, keep_idx: Any) -> None:
        keep_py = keep_idx.tolist() if hasattr(keep_idx, "tolist") else [int(x) for x in keep_idx]
        self.seq_lens = [self.seq_lens[bi] for bi in keep_py]
        self._step_start_lens = list(self.seq_lens)
        for li in self.recurrent_layer_indices:
            self.layers[li].shrink_inplace(keep_py)
        self._step_in_progress = False
        self._step_preallocated = False
        self.version += 1

    def shrink_rec_capacity(self, new_cap: int) -> bool:
        """Physically shrink preallocated GPU recurrent/conv pool rows across all recurrent layers."""
        eff_cap = max(1, len(self.seq_lens), int(new_cap))
        any_shrank = False
        for li in self.recurrent_layer_indices:
            if li < len(self.layers) and self.layers[li].shrink_capacity(eff_cap):
                any_shrank = True
        if any_shrank:
            self._b1_rec_snap_buf = None
            self.version += 1
        return any_shrank

    def reset_empty(self, *, shrink_if_low_vram: bool = False) -> None:
        self.seq_lens.clear()
        self._step_start_lens.clear()
        self._step_in_progress = False
        self._step_preallocated = False
        should_shrink = False
        # Never tear down a vLLM-style strict fixed pool between waves/calls!
        if shrink_if_low_vram and (not self.strict_fixed_slots) and self.current_rec_capacity() > 4:
            if getattr(self.device, "type", str(self.device)).lower().startswith("cuda"):
                try:
                    torch = _torch
                    if torch is None:
                        import torch  # type: ignore[import-not-found]
                    if torch.cuda.is_available():
                        free_b, tot_b = torch.cuda.mem_get_info(self.device)
                        cached_free_b = max(
                            0,
                            int(torch.cuda.memory_reserved(self.device))
                            - int(torch.cuda.memory_allocated(self.device)),
                        )
                        if (int(free_b) + cached_free_b) < max(1536 * 1024 * 1024, int(tot_b * 0.10)):
                            should_shrink = True
                except Exception:
                    should_shrink = False
        for li in self.recurrent_layer_indices:
            if li < len(self.layers):
                if should_shrink:
                    self.layers[li].release()
                else:
                    self.layers[li].reset_empty()
        for v in self._fla_layer_views:
            v["recurrent_state"] = None
            v["conv_state"] = None
            v["ffn_state"] = None
            v["attn_state"] = None

    def release_all(self) -> None:
        self._b1_rec_snap_buf = None
        self.seq_lens.clear()
        self._step_start_lens.clear()
        self._step_in_progress = False
        self._step_preallocated = False
        self._static_seqlen_bufs.clear()
        self._seqlen_pin_bufs.clear()
        self.seqlen_offsets_gpu = None
        for v in self._fla_layer_views:
            v["recurrent_state"] = None
            v["conv_state"] = None
            v["ffn_state"] = None
            v["attn_state"] = None
        self._fla_layer_views.clear()
        for li in self.recurrent_layer_indices:
            if li < len(self.layers):
                self.layers[li].release()
        self.layers.clear()
        self.addr_version += 1
        self.version += 1

    def extract_slot_cache(self, slot_idx: int, *, target_device: Any | None = None) -> Any:
        """Extract a standalone `B=1` FLA `Cache` or HF `DynamicCache` snapshot for `slot_idx`."""
        torch = _torch
        if torch is None:
            import torch  # type: ignore[import-not-found]

        si = int(slot_idx)
        if si < 0 or si >= len(self.seq_lens):
            raise IndexError(f"slot_idx={si} out of range for PureRecurrentStaticCache(n_slots={len(self.seq_lens)})")
        seq_l = int(self.seq_lens[si])
        tdev = torch.device(target_device) if target_device is not None else None

        if self._fla_compat:
            from fla.models.cache_utils import Cache as _FLACache  # type: ignore[import-not-found]

            out_fla = _FLACache()
            for li in range(self.n_total_layers):
                lyr = self.layers[li]
                rec_v = lyr.extract_slot_state_value("rec", si, target_device=tdev)
                conv_v = lyr.extract_slot_state_value("conv", si, target_device=tdev)
                ffn_v = lyr.extract_slot_state_value("ffn", si, target_device=tdev)
                out_fla.update(
                    recurrent_state=rec_v,
                    conv_state=conv_v,
                    ffn_state=ffn_v,
                    layer_idx=li,
                    offset=(seq_l if li == self._last_rec_layer else 0),
                )
            return out_fla

        from transformers.cache_utils import DynamicCache  # type: ignore[import-not-found]

        out = DynamicCache()
        out.layers = [
            self.layers[li].extract_hf_layer(si, seq_len=seq_l, target_device=tdev)
            for li in range(self.n_total_layers)
        ]
        return out

    def extra_graph_ptrs(self) -> tuple[int, ...]:
        ptrs: list[int] = []
        for li in self.recurrent_layer_indices:
            if li < len(self.layers):
                ptrs.extend(self.layers[li].pool_ptrs())
        return tuple(ptrs)


_FLA_PURE_CACHE_CLS: type | None = None


def _make_pure_recurrent_static_cache(
    *,
    device: Any,
    n_total_layers: int,
    recurrent_layer_indices: Sequence[int] | None = None,
    seq_lens: list[int] | None = None,
    strict_fixed_slots: bool = False,
    fla_compat: bool = False,
) -> PureRecurrentStaticCache:
    """Create a `PureRecurrentStaticCache` (or FLA `Cache` subclass when `fla_compat=True`)."""
    global _FLA_PURE_CACHE_CLS
    if fla_compat:
        if _FLA_PURE_CACHE_CLS is None:
            try:
                from fla.models.cache_utils import Cache as _FLACacheBase  # type: ignore[import-not-found]

                class _FLAPureRecurrentStaticCache(PureRecurrentStaticCache, _FLACacheBase):
                    def __init__(self, **kw: Any) -> None:
                        PureRecurrentStaticCache.__init__(self, **kw)

                _FLA_PURE_CACHE_CLS = _FLAPureRecurrentStaticCache
            except Exception:
                _FLA_PURE_CACHE_CLS = PureRecurrentStaticCache
        return _FLA_PURE_CACHE_CLS(
            device=device,
            n_total_layers=n_total_layers,
            recurrent_layer_indices=recurrent_layer_indices,
            seq_lens=seq_lens,
            strict_fixed_slots=strict_fixed_slots,
            fla_compat=True,
        )
    return PureRecurrentStaticCache(
        device=device,
        n_total_layers=n_total_layers,
        recurrent_layer_indices=recurrent_layer_indices,
        seq_lens=seq_lens,
        strict_fixed_slots=strict_fixed_slots,
        fla_compat=False,
    )


class PureRecurrentStaticBackend:
    """`CacheBackend` backed by `PureRecurrentStaticCache` for Pure-SSM / Linear / FLA Full CUDA Graphs."""

    def __init__(
        self,
        model_adapter: Any,
        *,
        device: Any,
        preallocate_rec_slots: int = 0,
        strict_fixed_slots: bool | None = None,
    ) -> None:
        self.adapter = model_adapter
        self.device = device
        self.preallocate_rec_slots = max(0, int(preallocate_rec_slots))
        self.strict_fixed_slots = (
            bool(strict_fixed_slots)
            if strict_fixed_slots is not None
            else bool(self.preallocate_rec_slots > 0)
        )
        self.fla_compat: bool = bool(getattr(model_adapter, "is_fla_cache_model", False))
        if self.fla_compat:
            install_fla_sdpa_fallback()
        rec_idx = tuple(getattr(model_adapter, "recurrent_layer_indices", ()))
        self.recurrent_layer_indices: tuple[int, ...] = (
            rec_idx if rec_idx else tuple(range(int(model_adapter.n_layers)))
        )
        self._bound_cache: PureRecurrentStaticCache | None = None
        self._rope_hook_handles: list[Any] = []
        self._hooks_suspended: bool = False

    def preallocate_empty_cache(
        self,
        rec_state_specs: dict[int, Any],
        *,
        cap_b: int | None = None,
    ) -> PureRecurrentStaticCache | None:
        """vLLM-style `t=0` eager allocation of all pure-recurrent static pools before first decode."""
        eff_cap = int(cap_b) if (cap_b is not None and int(cap_b) > 0) else int(self.preallocate_rec_slots)
        if eff_cap <= 0 or not rec_state_specs or not self.recurrent_layer_indices:
            return None
        cache = _make_pure_recurrent_static_cache(
            device=self.device,
            n_total_layers=self.adapter.n_layers,
            recurrent_layer_indices=self.recurrent_layer_indices,
            strict_fixed_slots=self.strict_fixed_slots,
            fla_compat=self.fla_compat,
        )
        try:
            any_pre = False
            for li in self.recurrent_layer_indices:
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

    @staticmethod
    def _extract_src_layer(sc: Any, li: int) -> Any:
        if isinstance(sc, BatchedCacheSlice):
            c_l, r_l, _a, s_m = extract_layer_leaves(sc, li)
            return _ListStyleSrcLayerShim(None, None) if (not c_l and not r_l) else (c_l, r_l, s_m)
        layers = getattr(sc, "layers", None)
        if layers is not None and li < len(layers):
            return layers[li]
        fla_states = getattr(sc, "states", None)
        if isinstance(fla_states, (list, tuple)) and li < len(fla_states) and isinstance(fla_states[li], dict):
            return fla_states[li]
        cs_list = getattr(sc, "conv_states", None)
        ss_list = getattr(sc, "ssm_states", None)
        conv_t = cs_list[li] if (cs_list is not None and li < len(cs_list)) else None
        rec_t = ss_list[li] if (ss_list is not None and li < len(ss_list)) else None
        if conv_t is not None or rec_t is not None:
            return _ListStyleSrcLayerShim(conv_t, rec_t)
        raise TypeError("PureRecurrentStaticBackend expects each PrefilledSlot.payload to be a recurrent/SSM Cache")

    def splice(
        self,
        cache: PureRecurrentStaticCache | None,
        new_slots: list[Any],
        *,
        flush_tail: bool,
        max_tail_extra: int,
        min_rec_cap: int = 0,
    ) -> tuple[PureRecurrentStaticCache, int]:
        _ = (flush_tail, max_tail_extra)
        created_cache = cache is None
        if cache is None:
            cache = _make_pure_recurrent_static_cache(
                device=self.device,
                n_total_layers=self.adapter.n_layers,
                recurrent_layer_indices=self.recurrent_layer_indices,
                strict_fixed_slots=self.strict_fixed_slots,
                fla_compat=self.fla_compat,
            )
        existing_b = len(cache.seq_lens)
        if self.strict_fixed_slots and self.preallocate_rec_slots > 0:
            if existing_b + len(new_slots) > self.preallocate_rec_slots:
                raise RuntimeError(
                    f"Fixed pure-recurrent slot pool full: {existing_b}+{len(new_slots)} > "
                    f"preallocate_rec_slots={self.preallocate_rec_slots} (strict fixed-pool forbids growth)"
                )
        any_grew = False
        try:
            for s in new_slots:
                cache.seq_lens.append(int(s.prompt_len))
            if self.strict_fixed_slots and self.preallocate_rec_slots > 0:
                eff_min_cap = int(self.preallocate_rec_slots)
            else:
                eff_min_cap = max(int(min_rec_cap or 0), int(getattr(self, "preallocate_rec_slots", 0)))

            # Fast batched-ingest path: coalesce contiguous `BatchedCacheSlice` runs sharing one batched cache
            # into 1 contiguous copy per leaf (`cache.ingest_batched`) instead of N serial 1-row copies!
            idx = 0
            dst_row = existing_b
            n_slots = len(new_slots)
            while idx < n_slots:
                pl = new_slots[idx].payload
                if isinstance(pl, BatchedCacheSlice):
                    base_c = pl.cache
                    r0 = int(pl.row_idx)
                    run = 1
                    while idx + run < n_slots:
                        nxt_pl = new_slots[idx + run].payload
                        if isinstance(nxt_pl, BatchedCacheSlice) and nxt_pl.cache is base_c and int(nxt_pl.row_idx) == r0 + run:
                            run += 1
                        else:
                            break
                    if cache.ingest_batched(dst_row, base_c, run, src_start_row=r0, min_cap_b=eff_min_cap):
                        any_grew = True
                    dst_row += run
                    idx += run
                else:
                    run_start = idx
                    while idx < n_slots and not isinstance(new_slots[idx].payload, BatchedCacheSlice):
                        idx += 1
                    sub_caches = [new_slots[j].payload for j in range(run_start, idx)]
                    for li in self.recurrent_layer_indices:
                        src_lyrs = [self._extract_src_layer(sc, li) for sc in sub_caches]
                        if cache.layers[li].ingest_slots(dst_row, src_lyrs, min_cap_b=eff_min_cap):
                            any_grew = True
                    dst_row += len(sub_caches)
        except BaseException:
            if created_cache:
                cache.release_all()
            else:
                del cache.seq_lens[existing_b:]
                cache._step_start_lens = list(cache.seq_lens)
                for li in self.recurrent_layer_indices:
                    lyr = cache.layers[li]
                    lyr._active_b = existing_b
                    lyr._pad_needs_zero = True
                    if existing_b > 0 and lyr._cap_b >= existing_b:
                        lyr.bind_bucket(existing_b)
            raise
        cache._step_start_lens = list(cache.seq_lens)
        cache._step_in_progress = False
        cache._step_preallocated = False
        if any_grew:
            cache.version += 1
        return cache, 0

    def shrink(self, cache: PureRecurrentStaticCache, keep_idx: Any) -> PureRecurrentStaticCache:
        cache.shrink(keep_idx)
        return cache

    def prepare_step(
        self,
        cache: PureRecurrentStaticCache,
        active_t: Any,
        *,
        step_len: int = 1,
        bucket_b: int | None = None,
        need_rec_snapshot: bool = False,
    ) -> tuple[int, Any]:
        active_py = [bool(x) for x in active_t.tolist()] if hasattr(active_t, "tolist") else [bool(x) for x in active_t]
        eff_bucket_b = bucket_b
        if self.strict_fixed_slots and self.preallocate_rec_slots > 0 and eff_bucket_b is not None:
            eff_bucket_b = min(int(eff_bucket_b), int(self.preallocate_rec_slots))
        snap = cache.begin_step(
            active_py,
            step_len=step_len,
            bucket_b=eff_bucket_b,
            need_rec_snapshot=need_rec_snapshot,
        )
        return cache.get_seq_length(), snap

    def rollback_step(self, cache: PureRecurrentStaticCache, snapshot: Any) -> None:
        cache.rollback_to(snapshot)

    def mean_kv_per_head(self, cache: PureRecurrentStaticCache, tail_real_lens: Any) -> Any:
        return tail_real_lens.float()

    def bind(self, cache: PureRecurrentStaticCache | None) -> None:
        self._bound_cache = cache
        if cache is None:
            return
        if not bool(getattr(self.adapter, "uses_rope_seqlen_offset", False)):
            return
        if self._rope_hook_handles:
            return
        seen_rot: set[int] = set()
        for lyr in getattr(self.adapter, "layers", ()):
            for attr in ("attn", "mixer", "self_attn", "linear_attn"):
                sub = getattr(lyr, attr, None)
                if sub is None:
                    continue
                rot = getattr(sub, "rotary", None)
                if rot is None or id(rot) in seen_rot:
                    continue
                seen_rot.add(id(rot))
                upd_fn = getattr(rot, "_update_cos_sin_cache", None)
                if callable(upd_fn):
                    try:
                        p0 = next(self.adapter.inner.parameters(), None)
                        dt0 = p0.dtype if (p0 is not None and p0.is_floating_point()) else None
                        max_p = max(
                            4096,
                            min(16384, int(getattr(sub, "max_position_embeddings", 0) or 0)),
                        )
                        if dt0 is not None:
                            upd_fn(max_p, device=self.device, dtype=dt0)
                    except Exception:
                        pass

                def _make_rot_pre(backend_self: "PureRecurrentStaticBackend") -> Any:
                    def _rot_pre(_m: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
                        bc = backend_self._bound_cache
                        if backend_self._hooks_suspended or bc is None or not bc._step_in_progress:
                            return None
                        if kwargs.get("cu_seqlens") is not None:
                            return None
                        q_t = args[0] if args else kwargs.get("q")
                        if q_t is None or getattr(q_t, "ndim", 0) < 2 or int(q_t.shape[1]) != 1:
                            return None
                        offs = bc.seqlen_offsets_gpu
                        if offs is None:
                            return None
                        bsz = int(q_t.shape[0])
                        nk = dict(kwargs)
                        nk["seqlen_offset"] = offs if int(offs.shape[0]) == bsz else offs[:bsz]
                        cur_cached = int(getattr(_m, "_seq_len_cached", 0) or 0)
                        if cur_cached > 0:
                            req_ms = nk.get("max_seqlen")
                            if req_ms is None or int(req_ms) <= cur_cached:
                                nk["max_seqlen"] = cur_cached
                        return args, nk

                    _rot_pre._celeris_graph_safe = True  # type: ignore[attr-defined]
                    return _rot_pre

                self._rope_hook_handles.append(
                    rot.register_forward_pre_hook(_make_rot_pre(self), with_kwargs=True)
                )

    def clear(self, *, release_pools: bool = False) -> None:
        _ = release_pools
        for h in self._rope_hook_handles:
            try:
                h.remove()
            except Exception:
                pass
        self._rope_hook_handles.clear()
        self._bound_cache = None

    def attention_mask(self, cache: PureRecurrentStaticCache, active_t: Any) -> None:
        return None
