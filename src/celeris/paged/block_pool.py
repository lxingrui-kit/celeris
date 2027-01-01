"""Paged KV block pool, Radix prefix tree, and prefix-key helpers."""
from __future__ import annotations

from collections import deque
import hashlib
import heapq
import time
from typing import Any, Sequence

try:
    import torch as _torch  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional dependency
    _torch = None  # type: ignore[assignment]

from celeris.state_tree import BatchedCacheSlice

try:
    import triton as _triton  # type: ignore[import-not-found]
    import triton.language as _tl  # type: ignore[import-not-found]

    _TRITON_KV_WRITE_OK = True
except Exception:  # pragma: no cover - CPU/no-triton fallback
    _triton = None  # type: ignore[assignment]
    _tl = None  # type: ignore[assignment]
    _TRITON_KV_WRITE_OK = False


if _TRITON_KV_WRITE_OK:

    @_triton.jit
    def _paged_kv_write_slot_kernel(
        k_src_ptr,
        v_src_ptr,
        k_pool_ptr,
        v_pool_ptr,
        bids_ptr,
        start_pos,
        s_len,
        bs: _tl.constexpr,
        d_k: _tl.constexpr,
        d_v: _tl.constexpr,
        ks_h,
        ks_t,
        ks_d,
        vs_h,
        vs_t,
        vs_d,
        kp_b,
        kp_h,
        kp_t,
        kp_d,
        vp_b,
        vp_h,
        vp_t,
        vp_d,
        BLOCK_BS: _tl.constexpr,
        BLOCK_DK: _tl.constexpr,
        BLOCK_DV: _tl.constexpr,
    ):
        blk_rel = _tl.program_id(0)
        h_idx = _tl.program_id(1)
        blk_abs = (start_pos // bs) + blk_rel
        bid = _tl.load(bids_ptr + blk_abs).to(_tl.int64)

        t_in_blk = _tl.arange(0, BLOCK_BS)
        tok_abs = blk_abs * bs + t_in_blk
        src_t = tok_abs - start_pos
        valid_t = (t_in_blk < bs) & (src_t >= 0) & (src_t < s_len)

        offs_dk = _tl.arange(0, BLOCK_DK)
        mask_k = valid_t[:, None] & (offs_dk[None, :] < d_k)
        k_src_offs = h_idx * ks_h + src_t[:, None] * ks_t + offs_dk[None, :] * ks_d
        k_vals = _tl.load(k_src_ptr + k_src_offs, mask=mask_k, other=0.0)
        k_dst_offs = bid * kp_b + h_idx * kp_h + t_in_blk[:, None] * kp_t + offs_dk[None, :] * kp_d
        _tl.store(k_pool_ptr + k_dst_offs, k_vals, mask=mask_k)

        offs_dv = _tl.arange(0, BLOCK_DV)
        mask_v = valid_t[:, None] & (offs_dv[None, :] < d_v)
        v_src_offs = h_idx * vs_h + src_t[:, None] * vs_t + offs_dv[None, :] * vs_d
        v_vals = _tl.load(v_src_ptr + v_src_offs, mask=mask_v, other=0.0)
        v_dst_offs = bid * vp_b + h_idx * vp_h + t_in_blk[:, None] * vp_t + offs_dv[None, :] * vp_d
        _tl.store(v_pool_ptr + v_dst_offs, v_vals, mask=mask_v)


def _can_use_triton_kv_write(k_p: Any, k_slot: Any, v_slot: Any, bs: int, d_k: int, d_v: int) -> bool:
    if not _TRITON_KV_WRITE_OK or _torch is None:
        return False
    if k_p.device.type != "cuda" or k_slot.device != k_p.device or v_slot.device != k_p.device:
        return False
    fp8_dt = getattr(_torch, "float8_e4m3fn", None)
    if fp8_dt is not None and (k_p.dtype == fp8_dt or k_slot.dtype == fp8_dt or v_slot.dtype == fp8_dt):
        return False
    return 1 <= bs <= 128 and 1 <= d_k <= 512 and 1 <= d_v <= 512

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
        exact: bool = True,
    ) -> tuple[bool, int, int]:
        """Ensure pool has at least `min_blocks` usable blocks before decode starts.

        Uses exact-delta growth (`exact=True` by default) and accounts for the true atomic copy-peak
        VRAM (`(old_n + add_n) * bytes_per_block` held simultaneously alongside `old_n` during `_grow`)
        so on-demand expansion never underestimates peak VRAM by 2-3x.

        Returns `(ok, old_num_blocks, new_or_cur_num_blocks)`.
        """
        need_nb = max(1, int(min_blocks))
        cur_nb = self.num_blocks
        if need_nb <= cur_nb:
            return True, cur_nb, cur_nb
        is_idle = self.num_free_blocks == cur_nb
        if not (self.allow_grow or (allow_idle_expand and is_idle)):
            return False, cur_nb, cur_nb

        delta_nb = need_nb - cur_nb
        old_total = len(self.ref_counts)
        add_n = delta_nb if exact else max(delta_nb, max(16, old_total))
        new_total = old_total + add_n
        # Atomic `_grow` keeps `old_k_list`/`old_v_list` live until all layers finish allocating `new_total`,
        # so incremental extra VRAM needed during `_grow` is `new_total * bytes_per_block`.
        peak_extra_bytes = new_total * max(1, self.bytes_per_block)
        dev_type = getattr(self.device, "type", str(self.device)).lower()
        if dev_type.startswith("cuda"):
            from celeris.token_budget import TokenBudgetBatcher

            queried = TokenBudgetBatcher._query_cuda_vram(self.device)
            if queried is not None:
                avail_gib, _tot_gib = queried
                avail_bytes = int(max(0.0, avail_gib) * (1024 ** 3))
                if peak_extra_bytes > int(avail_bytes * float(safety_frac)):
                    return False, cur_nb, cur_nb
        try:
            self._grow(delta_nb, exact=exact)
        except BaseException:
            return False, cur_nb, self.num_blocks
        return True, cur_nb, self.num_blocks

    def _grow(self, min_extra: int, *, exact: bool = False) -> None:
        torch = _torch
        if torch is None:
            import torch  # type: ignore[import-not-found]

        old_n = len(self.ref_counts)
        need_extra = max(1, int(min_extra))
        add_n = need_extra if exact else max(need_extra, max(16, old_n))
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
        *,
        full_bids_gpu: Any | None = None,
        bids_gpu: Any | None = None,
    ) -> None:
        """Write `[H_kv, S, D_h]` into `block_ids` starting at logical token `start_pos`.

        Uses a fused zero-temp-allocation Triton kernel on CUDA (1 launch for full + partial
        blocks, arbitrary input strides, in-register dtype cast), falling back cleanly to
        vectorized PyTorch on CPU or FP8 pools.
        """
        s = int(k_slot.shape[-2])
        if s <= 0:
            return
        bs = self.block_size
        k_p = self.k_pool[layer_idx]
        v_p = self.v_pool[layer_idx]
        pos = int(start_pos)

        if _can_use_triton_kv_write(k_p, k_slot, v_slot, bs, self.head_dim, self.v_head_dim):
            import torch  # type: ignore[import-not-found]

            blk_start = pos // bs
            blk_end = (pos + s - 1) // bs
            n_blks = blk_end - blk_start + 1
            if bids_gpu is not None and int(bids_gpu.numel()) > blk_end:
                bt_t = bids_gpu
            elif full_bids_gpu is not None and pos == 0 and int(full_bids_gpu.numel()) >= n_blks:
                bt_t = full_bids_gpu
            else:
                bt_t = torch.tensor(
                    [int(b) for b in block_ids[: blk_end + 1]],
                    dtype=torch.int32,
                    device=k_p.device,
                )
            _paged_kv_write_slot_kernel[(n_blks, self.n_kv_heads)](
                k_slot,
                v_slot,
                k_p,
                v_p,
                bt_t,
                pos,
                s,
                bs=bs,
                d_k=self.head_dim,
                d_v=self.v_head_dim,
                ks_h=k_slot.stride(0),
                ks_t=k_slot.stride(1),
                ks_d=k_slot.stride(2),
                vs_h=v_slot.stride(0),
                vs_t=v_slot.stride(1),
                vs_d=v_slot.stride(2),
                kp_b=k_p.stride(0),
                kp_h=k_p.stride(1),
                kp_t=k_p.stride(2),
                kp_d=k_p.stride(3),
                vp_b=v_p.stride(0),
                vp_h=v_p.stride(1),
                vp_t=v_p.stride(2),
                vp_d=v_p.stride(3),
                BLOCK_BS=_triton.next_power_of_2(bs),
                BLOCK_DK=_triton.next_power_of_2(self.head_dim),
                BLOCK_DV=_triton.next_power_of_2(self.v_head_dim),
                num_warps=4,
            )
            return

        if k_slot.dtype != self.dtype:
            k_slot = k_slot.to(self.dtype)
        if v_slot.dtype != self.dtype:
            v_slot = v_slot.to(self.dtype)
        src_off = 0
        if (pos % bs) == 0 and s >= bs:
            import torch  # type: ignore[import-not-found]

            n_full = s // bs
            full_toks = n_full * bs
            blk_start = pos // bs
            if bids_gpu is not None and int(bids_gpu.numel()) >= blk_start + n_full:
                full_bids = bids_gpu[blk_start : blk_start + n_full].long()
            elif full_bids_gpu is not None and int(full_bids_gpu.numel()) == n_full:
                full_bids = full_bids_gpu
            else:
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
        bids_gpu: Any | None = None,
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
            idx_t = (
                bids_gpu
                if (bids_gpu is not None and int(bids_gpu.numel()) == len(bids))
                else torch.tensor(bids, dtype=torch.long, device=self.device)
            )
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


__all__ = [
    "BatchedCacheSlice",
    "BlockKey",
    "KVBlockPool",
    "KVBlockPoolExhaustedError",
    "PrefixToken",
    "RadixPrefixTree",
    "_RadixNode",
    "hash_media_tensor",
    "make_multimodal_prefix_key",
    "resolve_kv_dtype",
]
