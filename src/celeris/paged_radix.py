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
import time
from typing import Any, Sequence
import weakref

from celeris.kv_utils import _DynLayerBase, extract_kv_pairs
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

    def _grow(self, min_extra: int) -> None:
        import torch  # type: ignore[import-not-found]

        old_n = len(self.ref_counts)
        add_n = max(min_extra, max(16, old_n))
        new_n = old_n + add_n
        grown_layers = 0
        try:
            for l_i in range(self.n_layers):
                nk = torch.empty((new_n, self.n_kv_heads, self.block_size, self.head_dim), dtype=self.dtype, device=self.device)
                nv = torch.empty((new_n, self.n_kv_heads, self.block_size, self.v_head_dim), dtype=self.dtype, device=self.device)
                nk[:old_n].copy_(self.k_pool[l_i][:old_n])
                nv[:old_n].copy_(self.v_pool[l_i][:old_n])
                self.k_pool[l_i] = nk
                self.v_pool[l_i] = nv
                grown_layers = l_i + 1
        except BaseException:
            for j in range(grown_layers):
                self.k_pool[j] = self.k_pool[j][:old_n]
                self.v_pool[j] = self.v_pool[j][:old_n]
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
                raise RuntimeError(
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
    """SGLang-style block-aligned Radix Prefix Tree with LRU eviction and multimodal key support."""

    def __init__(self, pool: KVBlockPool) -> None:
        self.pool = pool
        self.block_size = pool.block_size
        self.root = _RadixNode(key=(), block_id=-1, parent=None)
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        pool._evict_cb = self.evict_lru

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
        return added

    def _collect_evictable_leaves(self, node: _RadixNode, out: list[_RadixNode]) -> None:
        for child in node.children.values():
            if not child.children:
                if self.pool.ref_counts[child.block_id] <= 1:
                    out.append(child)
            else:
                self._collect_evictable_leaves(child, out)

    def evict_lru(self, need_blocks: int) -> int:
        freed = 0
        while freed < int(need_blocks):
            leaves: list[_RadixNode] = []
            self._collect_evictable_leaves(self.root, leaves)
            if not leaves:
                break
            leaves.sort(key=lambda nd: nd.last_access)
            victim = leaves[0]
            if victim.parent is not None:
                victim.parent.children.pop(victim.key, None)
            self.pool.release([victim.block_id])
            freed += 1
            self.evictions += 1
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
        self._step_active: list[bool] | None = None
        self.version: int = 0
        self.layers = [_PagedRadixLayer(self, l_i) for l_i in range(pool.n_layers)]
        self.layer_class_to_replicate = None

        # Pre-materialized GPU tensors for CUDA Graph capture & batched Triton/FlashInfer kernels!
        self._step_preallocated: bool = False
        self._step_bucket_b: int = 0
        self._step_len_planned: int = 1
        self.write_bids_gpu: Any | None = None   # [B_pad] or [B, K] long
        self.write_offs_gpu: Any | None = None   # [B_pad] or [B, K] long
        self.block_table_gpu: Any | None = None  # [B_pad, max_blocks] int32
        self.seq_lens_gpu: Any | None = None     # [B_pad] int32
        self.kv_indptr_gpu: Any | None = None    # [B_pad + 1] int32 (FlashInfer CSR)
        self.kv_indices_gpu: Any | None = None   # [total_pages] int32 (FlashInfer CSR)
        self.kv_last_page_len_gpu: Any | None = None  # [B_pad] int32 (FlashInfer CSR)
        self._fi_plan_sig: tuple[Any, ...] = ()
        self._fi_runner: FlashInferBatchedPagedRunner | None = None
        self._skip_flashinfer: bool = False
        # Persistent per-shape GPU buffers so CUDA Graph addresses stay 100% invariant across bucket bounces!
        self._static_write_bufs: dict[int, tuple[Any, Any]] = {}
        self._static_table_bufs: dict[tuple[int, int], tuple[Any, Any]] = {}
        self._bt_version: int = 0
        self._static_table_ver: dict[tuple[int, int], int] = {}

    def __len__(self) -> int:
        return len(self.layers)

    def pool_layer_index(self, layer_idx: int) -> int:
        return int(layer_idx)

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return max(self.seq_lens) if self.seq_lens else 0

    def get_max_cache_shape(self) -> int:
        return -1

    def get_mask_sizes(self, cache_position: Any, layer_idx: int = 0) -> tuple[int, int]:
        q_len = int(cache_position.shape[0]) if hasattr(cache_position, "shape") else int(cache_position)
        return self.get_seq_length(layer_idx) + q_len, 0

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
        """Allocate tail blocks + apply Copy-on-Write BEFORE graph replay (keeps graph 100% static!)."""
        bs = self.pool.block_size
        self._step_start_lens = list(self.seq_lens)
        bt_mutated = False
        for bi in range(len(self.seq_lens)):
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
                        bt_mutated = True
            need_blks = (new_len + bs - 1) // bs
            cur_blks = len(self.block_tables[bi])
            if need_blks > cur_blks:
                self.block_tables[bi].extend(self.pool.alloc(need_blks - cur_blks))
                bt_mutated = True
            self.seq_lens[bi] = new_len
        if bt_mutated:
            self._bt_version += 1
        return bt_mutated

    def begin_step(
        self,
        active_mask: Sequence[bool] | None = None,
        *,
        step_len: int = 1,
        bucket_b: int | None = None,
    ) -> list[int]:
        """Pre-allocate blocks and materialize GPU scatter/block-table tensors BEFORE forward/graph replay."""
        import torch  # type: ignore[import-not-found]

        bsz = len(self.seq_lens)
        active = [bool(x) for x in active_mask] if active_mask is not None else [True] * bsz
        snapshot = list(self.seq_lens)
        self._step_active = active
        self._step_len_planned = max(1, int(step_len))
        self._ensure_slot_blocks_for_step(active, self._step_len_planned)

        pad_b = max(bsz, int(bucket_b or bsz))
        self._step_bucket_b = pad_b
        bs = self.pool.block_size
        dev = self.pool.device
        dummy = self.pool.dummy_block_id

        # Build vectorized scatter indices (inactive & bucket-padded slots write harmlessly into `dummy_block_id`)
        if self._step_len_planned == 1:
            wb: list[int] = [dummy] * pad_b
            wo: list[int] = [0] * pad_b
            for bi in range(bsz):
                if active[bi]:
                    pos = self._step_start_lens[bi]
                    wb[bi] = self.block_tables[bi][pos // bs]
                    wo[bi] = pos % bs
            # Reuse persistent per-bucket GPU buffers so bouncing bucket 4 -> 2 -> 4 preserves CUDA Graph pointers,
            # copying directly from CPU tensors to avoid allocating/freeing temp CUDA tensors every token.
            prev_w = self._static_write_bufs.get(pad_b)
            if prev_w is not None:
                prev_w[0].copy_(torch.tensor(wb, dtype=torch.long))
                prev_w[1].copy_(torch.tensor(wo, dtype=torch.long))
                self.write_bids_gpu, self.write_offs_gpu = prev_w
            else:
                wb_t = torch.tensor(wb, dtype=torch.long, device=dev)
                wo_t = torch.tensor(wo, dtype=torch.long, device=dev)
                self._static_write_bufs[pad_b] = (wb_t, wo_t)
                self.write_bids_gpu, self.write_offs_gpu = wb_t, wo_t
        else:
            k = self._step_len_planned
            wb_2d: list[list[int]] = []
            wo_2d: list[list[int]] = []
            for bi in range(pad_b):
                row_b: list[int] = []
                row_o: list[int] = []
                if bi < bsz and active[bi]:
                    base_p = self._step_start_lens[bi]
                    bt = self.block_tables[bi]
                    for j in range(k):
                        p = base_p + j
                        row_b.append(bt[p // bs])
                        row_o.append(p % bs)
                else:
                    row_b.extend([dummy] * k)
                    row_o.extend([0] * k)
                wb_2d.append(row_b)
                wo_2d.append(row_o)
            self.write_bids_gpu = torch.tensor(wb_2d, dtype=torch.long, device=dev)
            self.write_offs_gpu = torch.tensor(wo_2d, dtype=torch.long, device=dev)

        # Build GPU-resident block_table_gpu [pad_b, bt_cap_blks] & seq_lens_gpu [pad_b].
        # On CUDA, quantize `bt_cap_blks` to powers of 2 (>= 8) so long decodes cross column
        # boundaries at most O(log L) times instead of recapturing a CUDA Graph every `block_size` tokens!
        raw_max_blks = max(1, max((len(bt) for bt in self.block_tables), default=1))
        is_cuda_dev = getattr(dev, "type", str(dev)).lower().startswith("cuda")
        max_blks = max(8, 1 << (raw_max_blks - 1).bit_length()) if is_cuda_dev else raw_max_blks
        tkey = (pad_b, max_blks)
        prev_t = self._static_table_bufs.get(tkey)
        bt_up_to_date = (prev_t is not None) and (self._static_table_ver.get(tkey) == self._bt_version)
        need_fi = (not self._skip_flashinfer) and ((not is_cuda_dev) or flashinfer_available())

        if bt_up_to_date and not need_fi:
            # Hot steady-state FULL CUDA Graph path (15/16 decode tokens): block_table_gpu is unchanged
            # and FlashInfer CSR is unused -> update only the tiny `[pad_b]` seq_lens_gpu vector!
            sl_rows: list[int] = [1] * pad_b
            for bi in range(bsz):
                sl = self.seq_lens[bi]
                if sl > 0:
                    sl_rows[bi] = sl
            prev_t[1].copy_(torch.tensor(sl_rows, dtype=torch.int32))
            self.block_table_gpu, self.seq_lens_gpu = prev_t
            self.kv_indptr_gpu = None
            self.kv_indices_gpu = None
            self.kv_last_page_len_gpu = None
            self._fi_plan_sig = ()
            self._step_preallocated = True
            return snapshot

        bt_rows: list[list[int]] | None = None if bt_up_to_date else []
        sl_rows = []
        indptr: list[int] | None = [0] if need_fi else None
        indices: list[int] | None = [] if need_fi else None
        last_page: list[int] | None = [] if need_fi else None
        for bi in range(pad_b):
            if bi < bsz and self.seq_lens[bi] > 0:
                sl = self.seq_lens[bi]
                sl_rows.append(sl)
                if bt_rows is not None or indices is not None:
                    n_used = (sl + bs - 1) // bs
                    bt_used = self.block_tables[bi][:n_used]
                    if bt_rows is not None:
                        bt_rows.append(bt_used + [dummy] * (max_blks - len(bt_used)))
                    if indices is not None and indptr is not None and last_page is not None:
                        indices.extend(bt_used)
                        indptr.append(len(indices))
                        rem = sl % bs
                        last_page.append(bs if rem == 0 else rem)
            else:
                sl_rows.append(1)
                if bt_rows is not None:
                    bt_rows.append([dummy] * max_blks)
                if indices is not None and indptr is not None and last_page is not None:
                    indices.append(dummy)
                    indptr.append(len(indices))
                    last_page.append(1)

        if prev_t is not None:
            if bt_rows is not None:
                prev_t[0].copy_(torch.tensor(bt_rows, dtype=torch.int32))
                self._static_table_ver[tkey] = self._bt_version
            prev_t[1].copy_(torch.tensor(sl_rows, dtype=torch.int32))
            self.block_table_gpu, self.seq_lens_gpu = prev_t
        else:
            assert bt_rows is not None
            bt_t = torch.tensor(bt_rows, dtype=torch.int32, device=dev)
            sl_t = torch.tensor(sl_rows, dtype=torch.int32, device=dev)
            self._static_table_bufs[tkey] = (bt_t, sl_t)
            self._static_table_ver[tkey] = self._bt_version
            self.block_table_gpu, self.seq_lens_gpu = bt_t, sl_t

        if need_fi and indptr is not None and indices is not None and last_page is not None:
            self.kv_indptr_gpu = torch.tensor(indptr, dtype=torch.int32, device=dev)
            self.kv_indices_gpu = torch.tensor(indices, dtype=torch.int32, device=dev)
            self.kv_last_page_len_gpu = torch.tensor(last_page, dtype=torch.int32, device=dev)
            self._fi_plan_sig = (pad_b, tuple(sl_rows), len(indices))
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
            if step_len == 1:
                self.pool.scatter_batch_1tok(layer_idx, self.write_bids_gpu, self.write_offs_gpu, key_states, value_states)
            else:
                self.pool.scatter_batch_ktok(layer_idx, self.write_bids_gpu, self.write_offs_gpu, key_states, value_states)
            return

        # Fallback if caller invoked `model(...)` directly without `begin_step()`
        active = [True] * bsz
        if layer_idx == 0:
            self._ensure_slot_blocks_for_step(active, step_len)
        for bi in range(bsz):
            self.pool.write_slot_tokens(
                layer_idx,
                self.block_tables[bi],
                self._step_start_lens[bi],
                key_states[bi],
                value_states[bi],
            )

    def rollback_to(self, target_lens: Sequence[int]) -> None:
        """O(1) rollback of per-slot lengths and release of any newly allocated tail blocks."""
        bs = self.pool.block_size
        for bi, tgt in enumerate(target_lens):
            tgt_i = max(0, int(tgt))
            self.seq_lens[bi] = tgt_i
            keep_blks = (tgt_i + bs - 1) // bs if tgt_i > 0 else 0
            if len(self.block_tables[bi]) > keep_blks:
                drop = self.block_tables[bi][keep_blks:]
                del self.block_tables[bi][keep_blks:]
                self.pool.release(drop)
        self._step_start_lens = list(self.seq_lens)
        self._step_preallocated = False
        self._bt_version += 1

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
        self._step_preallocated = False
        self._bt_version += 1
        self.version += 1

    def reset_empty(self) -> None:
        """Release all KV blocks and clear active slots while keeping static GPU buffers for graph reuse."""
        for bt in self.block_tables:
            self.pool.release(bt)
        self.block_tables.clear()
        self.seq_lens.clear()
        self._step_start_lens.clear()
        self._step_preallocated = False
        self._bt_version += 1

    def release_all(self) -> None:
        """Release all KV blocks and drop all GPU step buffers/runners deterministically (zero cycle leak)."""
        self.reset_empty()
        self._static_write_bufs.clear()
        self._static_table_bufs.clear()
        self._static_table_ver.clear()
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
            fi_out = runner.decode(
                query,
                k_p,
                v_p,
                kv_indptr=cache.kv_indptr_gpu,
                kv_indices=cache.kv_indices_gpu,
                kv_last_page_len=cache.kv_last_page_len_gpu,
                plan_sig=cache._fi_plan_sig,
                scale=scale,
            )
            if fi_out is not None:
                return fi_out, None
        # 1b. True Batched Triton Paged-GQA Decode Kernel (1 kernel, zero copy, CUDA Graph capturable!)
        if cache.block_table_gpu is not None and cache.seq_lens_gpu is not None:
            tr_out = triton_paged_gqa_decode(
                query,
                k_p,
                v_p,
                cache.block_table_gpu,
                cache.seq_lens_gpu,
                scale=scale,
            )
            if tr_out is not None:
                return tr_out, None
            # 1c. Pure-PyTorch GPU-indirect Batched Paged-GQA SDPA (zero CPU copies, 100% CUDA Graph safe!)
            return (
                pytorch_paged_gqa_decode(
                    query,
                    k_p,
                    v_p,
                    cache.block_table_gpu,
                    cache.seq_lens_gpu,
                    scale=scale,
                ),
                None,
            )

    # 2. Exact heterogeneous-length GQA SDPA (CPU / multi-token verify / chunked prefill / fallback)
    outs = []
    for bi in range(bsz):
        if bi < n_real:
            seq_l = cache.seq_lens[bi]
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
            o_bi = _sdpa_gqa(q_bi, k_bi, v_bi, attn_mask=None, scale=scale, is_causal=False)
        elif q_len == seq_l:
            o_bi = _sdpa_gqa(q_bi, k_bi, v_bi, attn_mask=None, scale=scale, is_causal=True)
        else:
            q_pos = torch.arange(seq_l - q_len, seq_l, device=query.device)[:, None]
            k_pos = torch.arange(seq_l, device=query.device)[None, :]
            cmask = k_pos <= q_pos
            o_bi = _sdpa_gqa(q_bi, k_bi, v_bi, attn_mask=cmask, scale=scale, is_causal=False)
        outs.append(o_bi)
    out_t = torch.cat(outs, dim=0).transpose(1, 2).contiguous()  # [B, q_len, H_q, D]
    return out_t, None


def register_paged_attention() -> bool:
    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS  # type: ignore[import-not-found]

        if "celeris_paged" not in ALL_ATTENTION_FUNCTIONS:
            ALL_ATTENTION_FUNCTIONS.register("celeris_paged", _celeris_paged_attention_forward)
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
    ) -> None:
        self.adapter = model_adapter
        self.device = device
        self.block_size = max(1, int(block_size))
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

    def _ingest_slot(self, slot: Any) -> tuple[list[int], int]:
        payload = slot.payload
        bs = self.block_size
        if isinstance(payload, tuple) and len(payload) == 2 and isinstance(payload[0], list):
            bids, seq_l = list(payload[0]), int(payload[1])
            pkey = slot.aux.get("prefix_key") or slot.aux.get("prompt_ids")
            if pkey is not None and len(bids) > 0:
                self.radix_tree.insert_prefix(pkey, bids)
            return bids, seq_l

        pairs = payload if isinstance(payload, list) else extract_kv_pairs(payload)
        seq_l = int(pairs[0][0].shape[2]) if pairs else 0
        pkey = slot.aux.get("prefix_key") or slot.aux.get("prompt_ids")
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
        new_bids = self.block_pool.alloc(rem_blks) if rem_blks > 0 else []
        all_bids = matched_bids + new_bids
        if matched_toks < seq_l:
            for l_i, (k_l, v_l) in enumerate(pairs):
                self.block_pool.write_slot_tokens(
                    l_i,
                    all_bids,
                    matched_toks,
                    k_l[0, :, matched_toks:seq_l, :].to(device=self.device, dtype=self.block_pool.dtype),
                    v_l[0, :, matched_toks:seq_l, :].to(device=self.device, dtype=self.block_pool.dtype),
                )
        if pkey is not None and len(all_bids) > 0:
            self.radix_tree.insert_prefix(pkey, all_bids)
        return all_bids, seq_l

    def splice(
        self,
        cache: PagedRadixCache | None,
        new_slots: list[Any],
        *,
        flush_tail: bool,
        max_tail_extra: int,
    ) -> tuple[PagedRadixCache, int]:
        _ = (flush_tail, max_tail_extra)
        if cache is None:
            cache = PagedRadixCache(self.block_pool)
        for slot in new_slots:
            bids, seq_l = self._ingest_slot(slot)
            cache.block_tables.append(bids)
            cache.seq_lens.append(seq_l)
        cache._step_start_lens = list(cache.seq_lens)
        cache._step_preallocated = False
        cache._bt_version += 1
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
        if not self._bound_modules:
            seen_cfg: set[int] = set()
            for lyr in self.adapter.layers:
                sa = getattr(lyr, "self_attn", None)
                if sa is None:
                    continue
                cfg = getattr(sa, "config", None)
                if cfg is not None and id(cfg) not in seen_cfg:
                    seen_cfg.add(id(cfg))
                    orig = getattr(cfg, "_attn_implementation", None)
                    if orig != "celeris_paged":
                        self._orig_attn_impls.append((cfg, orig))
                        cfg._attn_implementation = "celeris_paged"
                sa._celeris_orig_attn_impl = self._orig_attn_impls[0][1] if self._orig_attn_impls else "sdpa"
                self._bound_modules.append(sa)
        for sa in self._bound_modules:
            sa._celeris_paged_cache = cache
            sa._celeris_paged_backend = self

    def clear(self) -> None:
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

    def attention_mask(self, cache: PagedRadixCache, active_t: Any) -> None:
        return None


try:
    from transformers.cache_utils import LinearAttentionCacheLayerMixin as _LinearLayerBase  # type: ignore[import-not-found]
except Exception:
    _LinearLayerBase = object  # type: ignore[assignment, misc]


class _HybridStaticRecurrentLayer(_LinearLayerBase):  # type: ignore[valid-type, misc]
    """Static-address capacity-pooled recurrent/conv layer for Hybrid Full CUDA Graph decode.

    Stores per-state capacity pools `[cap_b, ...]` and exposes pointer-invariant `[:pad_b]` views
    so CUDA Graph addresses stay 100% constant across bucket bounces, refills, and in-place shrinks.
    """

    is_compileable = True
    is_croppable = False
    supports_early_init = False

    def __init__(self, device: Any, number_of_states: int = 1) -> None:
        import torch  # type: ignore[import-not-found]

        self.number_of_states = int(number_of_states)
        self.device = device
        self.dtype: Any | None = None
        self.conv_states: dict[Any, Any] = dict.fromkeys(range(self.number_of_states))
        self.recurrent_states: dict[Any, Any] = dict.fromkeys(range(self.number_of_states))
        self.is_conv_states_initialized: dict[Any, bool] = dict.fromkeys(range(self.number_of_states), False)
        self.is_recurrent_states_initialized: dict[Any, bool] = dict.fromkeys(range(self.number_of_states), False)
        self.has_previous_state: dict[Any, bool] = dict.fromkeys(range(self.number_of_states), False)
        self.conv_kernel_size: dict[Any, int | None] = dict.fromkeys(range(self.number_of_states))
        self.cumulative_length_linear = torch.tensor(0, dtype=torch.long, device=device)
        self.record_past = False

        self._conv_pools: dict[Any, Any] = {}
        self._rec_pools: dict[Any, Any] = {}
        self._cap_b: int = 0
        self._active_b: int = 0
        self._bucket_b: int = 0

    def lazy_initialization(
        self,
        conv_states: Any | None = None,
        recurrent_states: Any | None = None,
        state_idx: int = 0,
        conv_kernel_size: int | None = None,
    ) -> None:
        import torch  # type: ignore[import-not-found]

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
            self.dtype = conv_states.dtype
        if recurrent_states is not None:
            t0 = recurrent_states if torch.is_tensor(recurrent_states) else recurrent_states[0]
            bsz = int(t0.shape[0])
            cap = max(self._cap_b, bsz)
            self._cap_b = cap
            pool = torch.zeros((cap, *t0.shape[1:]), dtype=t0.dtype, device=self.device)
            self._rec_pools[state_idx] = pool
            self.recurrent_states[state_idx] = pool[:bsz]
            self.is_recurrent_states_initialized[state_idx] = True

    def _ensure_capacity(self, min_b: int) -> bool:
        import torch  # type: ignore[import-not-found]

        need = max(1, int(min_b))
        if need <= self._cap_b:
            return False
        # Allocate the exact requested (already bucket-aligned) capacity instead of blindly 2x doubling,
        # which wastes gigabytes of FP32 recurrent state when crossing buckets (e.g. 65 -> 128).
        new_cap = need
        for k, old in list(self._conv_pools.items()):
            nb = torch.zeros((new_cap, *old.shape[1:]), dtype=old.dtype, device=self.device)
            if self._active_b > 0:
                nb[: self._active_b].copy_(old[: self._active_b])
            self._conv_pools[k] = nb
        for k, old in list(self._rec_pools.items()):
            nb = torch.zeros((new_cap, *old.shape[1:]), dtype=old.dtype, device=self.device)
            if self._active_b > 0:
                nb[: self._active_b].copy_(old[: self._active_b])
            self._rec_pools[k] = nb
        self._cap_b = new_cap
        return True

    def ingest_slots(self, start_row: int, src_layers: list[Any], *, min_cap_b: int = 0) -> bool:
        """Copy newly prefilled slots directly into `[start_row : start_row + added]` (zero full-batch cat!)."""
        import torch  # type: ignore[import-not-found]

        if not src_layers:
            return False
        added = 0
        for s_lyr in src_layers:
            cs = getattr(s_lyr, "conv_states", None) or {}
            rs = getattr(s_lyr, "recurrent_states", None) or {}
            t_any = next((v for v in cs.values() if torch.is_tensor(v)), None)
            if t_any is None:
                t_any = next((v for v in rs.values() if torch.is_tensor(v)), None)
            added += int(t_any.shape[0]) if t_any is not None else 1

        need_b = int(start_row) + added
        alloc_b = max(need_b, int(min_cap_b or 0))
        grew = False
        # Initialize missing state keys from first source layer (exact bucket-aligned capacity, zero double realloc!)
        ref = src_layers[0]
        for attr, pools_d, init_d in (
            ("conv_states", self._conv_pools, self.is_conv_states_initialized),
            ("recurrent_states", self._rec_pools, self.is_recurrent_states_initialized),
        ):
            ref_d = getattr(ref, attr, None) or {}
            for k, t in ref_d.items():
                if not torch.is_tensor(t):
                    continue
                if k not in pools_d:
                    new_cap = max(self._cap_b, alloc_b)
                    if new_cap > self._cap_b:
                        grew = self._ensure_capacity(new_cap) or grew
                        self._cap_b = max(self._cap_b, new_cap)
                    pools_d[k] = torch.zeros((self._cap_b, *t.shape[1:]), dtype=t.dtype, device=self.device)
                    init_d[k] = True
                    self.has_previous_state[k] = True
                    if attr == "conv_states":
                        self.conv_kernel_size[k] = int(t.shape[-1])
                        self.dtype = t.dtype
                    grew = True
        if alloc_b > self._cap_b:
            grew = self._ensure_capacity(alloc_b) or grew

        row = int(start_row)
        for s_lyr in src_layers:
            rb = 1
            for attr, pools_d in (("conv_states", self._conv_pools), ("recurrent_states", self._rec_pools)):
                s_d = getattr(s_lyr, attr, None) or {}
                for k, t in s_d.items():
                    if torch.is_tensor(t) and k in pools_d:
                        rb = int(t.shape[0])
                        pools_d[k][row : row + rb].copy_(t.detach().to(device=self.device, dtype=pools_d[k].dtype))
                        self.has_previous_state[k] = True
            row += rb

        self._active_b = row
        self.bind_bucket(max(self._active_b, self._bucket_b if self._bucket_b <= self._cap_b else self._active_b))
        return grew

    def bind_bucket(self, pad_b: int) -> bool:
        """Bind pointer-invariant `[:pad_b]` views and zero padded scratch rows `[active_b : pad_b]`."""
        p_b = max(1, int(pad_b))
        grew = self._ensure_capacity(p_b)
        for k, pool in self._conv_pools.items():
            if p_b > self._active_b:
                pool[self._active_b : p_b].zero_()
            self.conv_states[k] = pool[:p_b]
        for k, pool in self._rec_pools.items():
            if p_b > self._active_b:
                pool[self._active_b : p_b].zero_()
            self.recurrent_states[k] = pool[:p_b]
        self._bucket_b = p_b
        return grew

    def shrink_inplace(self, keep_py: list[int]) -> None:
        """Compact surviving rows in-place with ZERO full-batch reallocation."""
        n_keep = len(keep_py)
        is_sorted_asc = all(keep_py[i] < keep_py[i + 1] for i in range(n_keep - 1))
        for pools_d in (self._conv_pools, self._rec_pools):
            for pool in pools_d.values():
                if is_sorted_asc:
                    for dst, src in enumerate(keep_py):
                        if dst != src:
                            pool[dst].copy_(pool[src])
                else:
                    import torch  # type: ignore[import-not-found]

                    idx_t = torch.tensor(keep_py, dtype=torch.long, device=self.device)
                    tmp = pool.index_select(0, idx_t).clone()
                    pool[:n_keep].copy_(tmp)
        self._active_b = n_keep
        if n_keep > 0:
            self.bind_bucket(n_keep)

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

    def pool_ptrs(self) -> list[int]:
        ptrs: list[int] = []
        for k in sorted(self._conv_pools.keys(), key=str):
            ptrs.append(int(self._conv_pools[k].data_ptr()))
        for k in sorted(self._rec_pools.keys(), key=str):
            ptrs.append(int(self._rec_pools[k].data_ptr()))
        return ptrs

    def update_conv_state(
        self, conv_states: Any, state_idx: int = 0, conv_kernel_size: int | None = None, **kwargs: Any
    ) -> Any:
        import torch  # type: ignore[import-not-found]

        if not self.is_conv_states_initialized.get(state_idx, False):
            self.lazy_initialization(conv_states=conv_states, state_idx=state_idx, conv_kernel_size=conv_kernel_size)
        if state_idx == 0:
            self.cumulative_length_linear.add_(int(conv_states.shape[-1]))
        if not self.has_previous_state.get(state_idx, False):
            full_s = conv_states
            self.has_previous_state[state_idx] = True
            k_sz = int(self.conv_kernel_size[state_idx] or conv_states.shape[-1])
            if int(full_s.shape[-1]) < k_sz:
                full_s = torch.nn.functional.pad(full_s, (k_sz - int(full_s.shape[-1]), 0), value=0)
        else:
            full_s = torch.cat([self.conv_states[state_idx], conv_states], dim=-1)
        k_sz = int(self.conv_kernel_size[state_idx] or full_s.shape[-1])
        self.conv_states[state_idx].copy_(full_s[..., -k_sz:])
        return full_s

    def update_recurrent_state(self, recurrent_states: Any, state_idx: int = 0, **kwargs: Any) -> Any:
        import torch  # type: ignore[import-not-found]

        if not self.is_recurrent_states_initialized.get(state_idx, False):
            self.lazy_initialization(recurrent_states=recurrent_states, state_idx=state_idx)
        last_state = recurrent_states if torch.is_tensor(recurrent_states) else recurrent_states[-1]
        self.recurrent_states[state_idx].copy_(last_state)
        self.has_previous_state[state_idx] = True
        return self.recurrent_states[state_idx]

    def increase_count(self, state_idx: int = 0) -> None:
        if state_idx == 0:
            self.cumulative_length_linear.add_(1)

    def get_seq_length(self) -> int:
        return int(self.cumulative_length_linear.item()) if hasattr(self.cumulative_length_linear, "item") else 0

    def get_max_length(self) -> int:
        return -1

    def reset_empty(self) -> None:
        """Reset active slot count to 0 while retaining capacity pools for zero-recapture graph reuse."""
        self.cumulative_length_linear.zero_()
        self._active_b = 0

    def release(self) -> None:
        """Deterministically free all GPU conv/recurrent capacity pools."""
        self.cumulative_length_linear.zero_()
        self._conv_pools.clear()
        self._rec_pools.clear()
        self.conv_states = dict.fromkeys(range(self.number_of_states))
        self.recurrent_states = dict.fromkeys(range(self.number_of_states))
        self.is_conv_states_initialized = dict.fromkeys(range(self.number_of_states), False)
        self.is_recurrent_states_initialized = dict.fromkeys(range(self.number_of_states), False)
        self.has_previous_state = dict.fromkeys(range(self.number_of_states), False)
        self._cap_b = 0
        self._active_b = 0
        self._bucket_b = 0

    def reset(self) -> None:
        self.cumulative_length_linear.zero_()
        for pool in self._conv_pools.values():
            pool.zero_()
        for pool in self._rec_pools.values():
            pool.zero_()
        for k in list(self.has_previous_state.keys()):
            self.has_previous_state[k] = False
        self._active_b = 0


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
        for li in range(self.n_total_layers):
            if li in self._full_layer_to_pool:
                layers.append(_PagedRadixLayer(self, self._full_layer_to_pool[li]))
            else:
                layers.append(_HybridStaticRecurrentLayer(pool.device))
        self.layers = layers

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
        if getattr(lyr, "has_previous_state", {}).get(state_idx, False):
            return lyr.conv_states.get(state_idx)
        return None

    def update_conv_state(self, conv_states: Any, layer_idx: int, state_idx: int = 0, **kwargs: Any) -> Any:
        return self.layers[layer_idx].update_conv_state(conv_states, state_idx=state_idx, **kwargs)

    def get_recurrent_state(self, layer_idx: int, state_idx: int = 0) -> Any | None:
        lyr = self.layers[layer_idx]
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
        rec_snap: dict[int, tuple[dict[Any, Any], dict[Any, Any]]] | None = None
        if need_rec_snapshot:
            stage_cpu = True
            dev = self.pool.device
            if getattr(dev, "type", str(dev)).lower().startswith("cuda"):
                try:
                    import torch  # type: ignore[import-not-found]

                    if torch.cuda.is_available():
                        snap_b = sum(self.layers[li].snapshot_bytes(cur_b) for li in self.recurrent_layer_indices)
                        free_b, tot_b = torch.cuda.mem_get_info(dev)
                        cached_free_b = max(
                            0,
                            int(torch.cuda.memory_reserved(dev)) - int(torch.cuda.memory_allocated(dev)),
                        )
                        eff_free_b = int(free_b) + cached_free_b
                        min_headroom = max(4 * 1024**3, int(tot_b * 0.15), int(snap_b * 3))
                        if snap_b > 0 and eff_free_b >= min_headroom:
                            stage_cpu = False
                except Exception:
                    stage_cpu = True
            rec_snap = {
                li: self.layers[li].snapshot_real(cur_b, stage_cpu=stage_cpu)
                for li in self.recurrent_layer_indices
            }
        return kv_snap, rec_snap

    def rollback_to(self, snapshot: Any) -> None:
        if isinstance(snapshot, tuple) and len(snapshot) == 2 and isinstance(snapshot[0], list):
            kv_snap, rec_snap = snapshot
            super().rollback_to(kv_snap)
            if rec_snap:
                for li, l_snap in rec_snap.items():
                    self.layers[li].restore_real_inplace(l_snap)
            return
        super().rollback_to(snapshot)

    def shrink(self, keep_idx: Any) -> None:
        keep_py = keep_idx.tolist() if hasattr(keep_idx, "tolist") else [int(x) for x in keep_idx]
        super().shrink(keep_idx)
        for li in self.recurrent_layer_indices:
            self.layers[li].shrink_inplace(keep_py)

    def reset_empty(self) -> None:
        super().reset_empty()
        for li in self.recurrent_layer_indices:
            if li < len(self.layers):
                self.layers[li].reset_empty()

    def release_all(self) -> None:
        for li in self.recurrent_layer_indices:
            if li < len(self.layers):
                self.layers[li].release()
        super().release_all()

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
    ) -> None:
        self.adapter = model_adapter
        self.device = device
        self.block_size = max(1, int(block_size))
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
        if cache is None:
            cache = HybridPagedRecurrentCache(
                self.block_pool,
                n_total_layers=self.adapter.n_layers,
                full_attn_layer_indices=self.full_attn_layer_indices,
                recurrent_layer_indices=self.recurrent_layer_indices,
            )
        existing_b = len(cache.seq_lens)
        bs = self.block_size
        slot_caches: list[Any] = []
        for slot in new_slots:
            sc = slot.payload
            slot_caches.append(sc)
            sc_layers = getattr(sc, "layers", None)
            if sc_layers is None:
                raise TypeError("HybridPagedRecurrentBackend expects each PrefilledSlot.payload to be a hybrid Cache")
            first_full = sc_layers[self.full_attn_layer_indices[0]]
            seq_l = int(first_full.keys.shape[2])
            total_blks = (seq_l + bs - 1) // bs if seq_l > 0 else 0
            bids = self.block_pool.alloc(total_blks) if total_blks > 0 else []
            for pool_idx, li in enumerate(self.full_attn_layer_indices):
                k_l = sc_layers[li].keys
                v_l = sc_layers[li].values
                self.block_pool.write_slot_tokens(
                    pool_idx,
                    bids,
                    0,
                    k_l[0, :, :seq_l, :].to(device=self.device, dtype=self.block_pool.dtype),
                    v_l[0, :, :seq_l, :].to(device=self.device, dtype=self.block_pool.dtype),
                )
            cache.block_tables.append(bids)
            cache.seq_lens.append(seq_l)

        any_grew = False
        for li in self.recurrent_layer_indices:
            src_lyrs = [sc.layers[li] for sc in slot_caches]
            if cache.layers[li].ingest_slots(existing_b, src_lyrs, min_cap_b=int(min_rec_cap or 0)):
                any_grew = True
        cache._step_start_lens = list(cache.seq_lens)
        cache._step_preallocated = False
        cache._bt_version += 1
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
        snap = cache.begin_step(
            active_py,
            step_len=step_len,
            bucket_b=bucket_b,
            need_rec_snapshot=need_rec_snapshot,
        )
        return cache.get_seq_length(), snap

    def rollback_step(self, cache: HybridPagedRecurrentCache, snapshot: Any) -> None:
        cache.rollback_to(snapshot)

    def bind(self, cache: HybridPagedRecurrentCache | None) -> None:
        if cache is None:
            self.clear()
            return
        if not self._bound_modules:
            seen_cfg: set[int] = set()
            for li in self.full_attn_layer_indices:
                sa = getattr(self.adapter.layers[li], "self_attn", None)
                if sa is None:
                    continue
                cfg = getattr(sa, "config", None)
                if cfg is not None and id(cfg) not in seen_cfg:
                    seen_cfg.add(id(cfg))
                    orig = getattr(cfg, "_attn_implementation", None)
                    if orig != "celeris_paged":
                        self._orig_attn_impls.append((cfg, orig))
                        cfg._attn_implementation = "celeris_paged"
                sa._celeris_orig_attn_impl = self._orig_attn_impls[0][1] if self._orig_attn_impls else "sdpa"
                self._bound_modules.append(sa)
        for sa in self._bound_modules:
            sa._celeris_paged_cache = cache
            sa._celeris_paged_backend = self
