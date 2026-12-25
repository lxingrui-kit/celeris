"""Chunked Prefill (LLM & 3D M-RoPE VLM + Radix Prefix Skip) and Async CPU/H2D Prefetch Pipeline.

1. `ChunkedPrefillRunner`: splits long prompts (32K-128K text or long video/high-res VLM embeddings)
   into `chunk_size` slices to slash peak MLP activation VRAM by 4x-8x. When paired with
   `PagedRadixBackend`, skips prefilling any cached prefix blocks (text or multimodal media hashes)
   and prefills ONLY the uncached suffix!
2. `AsyncPrefillPipeline`: overlaps CPU-bound tokenization / VLM `AutoProcessor` image patching
   and non-blocking H2D staging (on a dedicated CUDA `copy_stream`) with active GPU decode.
"""
from __future__ import annotations

from collections import OrderedDict, deque
from concurrent.futures import Future, ThreadPoolExecutor
import copy
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Iterator, Sequence

from celeris.kv_utils import extract_kv_pairs, has_recurrent_layers
from celeris.model_adapter import CausalLMAdapter, auto_model_adapter
from celeris.paged_radix import HybridPagedRecurrentBackend, PagedRadixBackend, PagedRadixCache, PrefixToken
from celeris.strict_guard import celeris_engine_scope, install_strict_guards


def _clone_hybrid_cache(cache: Any, *, device: Any | None = None) -> Any:
    """Deep-clone a `B=1` hybrid DynamicCache (conv_states + recurrent_states + FullAttn KV)."""
    import torch  # type: ignore[import-not-found]
    from transformers.cache_utils import DynamicCache  # type: ignore[import-not-found]

    out = DynamicCache()
    new_layers: list[Any] = []
    for lyr in getattr(cache, "layers", ()):
        cl = copy.copy(lyr)
        for attr in ("keys", "values"):
            t = getattr(lyr, attr, None)
            if torch.is_tensor(t):
                setattr(cl, attr, t.detach().clone().to(device) if device is not None else t.detach().clone())
        for d_attr in ("conv_states", "recurrent_states"):
            st_d = getattr(lyr, d_attr, None)
            if isinstance(st_d, dict):
                setattr(
                    cl,
                    d_attr,
                    {
                        k: (v.detach().clone().to(device) if (device is not None and torch.is_tensor(v)) else (v.detach().clone() if torch.is_tensor(v) else v))
                        for k, v in st_d.items()
                    },
                )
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
            cl.cumulative_length_linear = cl_lin.detach().clone().to(device) if device is not None else cl_lin.detach().clone()
        new_layers.append(cl)
    out.layers = new_layers
    out.layer_class_to_replicate = None
    return out


def _slice_hybrid_cache_item(cache: Any, row_idx: int, *, pad_left: int = 0) -> Any:
    """Extract a single `B=1` hybrid DynamicCache from batch row `row_idx`, stripping `pad_left` FullAttn cols."""
    import torch  # type: ignore[import-not-found]
    from transformers.cache_utils import DynamicCache  # type: ignore[import-not-found]

    out = DynamicCache()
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
    out.layer_class_to_replicate = None
    return out


class HybridPrefixCache:
    """Opt-in LRU prefix snapshot cache for hybrid recurrent + FullAttn models.

    Stores `(conv_states, recurrent_states, FullAttn KV)` snapshots keyed by exact prefix token
    tuples (offloaded to CPU by default to keep GPU VRAM free), allowing prompts sharing a long
    system/instruction prefix to skip re-prefilling that prefix entirely!
    """

    def __init__(self, *, max_entries: int = 8, offload_cpu: bool = True) -> None:
        self.max_entries = max(1, int(max_entries))
        self.offload_cpu = bool(offload_cpu)
        self._entries: "OrderedDict[tuple[int, ...], Any]" = OrderedDict()
        self.hits: int = 0
        self.misses: int = 0

    def match(self, token_ids: Sequence[int], *, device: Any) -> tuple[int, Any | None]:
        """Find the longest strictly-shorter cached prefix of `token_ids` and return `(prefix_len, cloned_cache)`."""
        n = len(token_ids)
        best_key: tuple[int, ...] | None = None
        best_len = 0
        for key in self._entries.keys():
            kl = len(key)
            if kl < n and kl > best_len and tuple(token_ids[:kl]) == key:
                best_key = key
                best_len = kl
        if best_key is None:
            self.misses += 1
            return 0, None
        self._entries.move_to_end(best_key)
        self.hits += 1
        return best_len, _clone_hybrid_cache(self._entries[best_key], device=device)

    def insert(self, prefix_tokens: Sequence[int], cache: Any) -> None:
        """Snapshot a `B=1` hybrid cache for `prefix_tokens` into the LRU."""
        key = tuple(int(t) for t in prefix_tokens)
        if not key:
            return
        store_dev = "cpu" if self.offload_cpu else None
        self._entries[key] = _clone_hybrid_cache(cache, device=store_dev)
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)

    def clear(self) -> None:
        self._entries.clear()


@dataclass
class ChunkedPrefillResult:
    """Output of `ChunkedPrefillRunner.prefill(...)` ready to wrap into `PrefilledSlot`."""

    h_last: Any  # [1, 1, D_model]
    kv_payload: Any  # `(block_ids, seq_len)` if paged_backend else `list[(K, V)]`
    prompt_len: int
    prefix_hit_tokens: int
    chunks_run: int
    rope_delta: int = 0


class ChunkedPrefillRunner:
    """Memory-bounded chunked prefill with optional Radix Prefix Tree skip & incremental hooks."""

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

    def _is_left_pad_batch_prefill_safe(self) -> bool:
        """Verify whether left-padded batched prefill is mathematically identical to `B=1` prefill."""
        if not bool(getattr(self.adapter, "is_hybrid_attn", False)):
            return True
        if self._hybrid_left_pad_safe is not None:
            return self._hybrid_left_pad_safe
        # For hybrid linear/GDN layers, `apply_mask_to_padding_states` zeroes padded hidden_states.
        # Left-padding is exact iff conv1d & linear input projections have zero bias (true on Qwen3.5).
        safe = True
        for lyr in getattr(self.adapter, "layers", ()):
            sub = getattr(lyr, "linear_attn", None) or getattr(lyr, "mamba", None) or getattr(lyr, "ssm", None)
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
    ) -> ChunkedPrefillResult:
        """Prefill a single `B=1` request in chunks of `self.chunk_size` tokens.

        Supports:
          - `input_ids` `[1, S]` OR pre-merged multimodal `inputs_embeds` `[1, S, D]`.
          - 1D `[1, S]` OR 3D M-RoPE `[3, 1, S]` `position_ids`.
          - Radix prefix skipping when `self.paged_backend` and `prefix_key` are supplied:
            reuses pinned KV blocks for `[0 : matched]` and runs forward ONLY on `[matched : S]`.
        """
        import torch  # type: ignore[import-not-found]
        from transformers import DynamicCache  # type: ignore[import-not-found]

        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("ChunkedPrefillRunner.prefill requires `input_ids` or `inputs_embeds`")
            if input_ids.ndim == 1:
                input_ids = input_ids.unsqueeze(0)
            seq_len = int(input_ids.shape[1])
            full_embeds = self.adapter.emb_layer(input_ids.to(self.device))
        else:
            if inputs_embeds.ndim == 2:
                inputs_embeds = inputs_embeds.unsqueeze(0)
            seq_len = int(inputs_embeds.shape[1])
            full_embeds = inputs_embeds.to(self.device)

        if seq_len <= 0:
            raise ValueError("ChunkedPrefillRunner.prefill requires non-empty sequence")

        if position_ids is None:
            pos_1d = torch.arange(seq_len, dtype=torch.long, device=self.device)[None, :]
            if self.adapter.is_mrope:
                position_ids = pos_1d.unsqueeze(0).expand(3, -1, -1).contiguous()
            else:
                position_ids = pos_1d
        else:
            position_ids = position_ids.to(self.device)

        # Check Radix Prefix Tree for already-cached prefix blocks (keep >=1 suffix token to produce `h_last`).
        prefix_hit = 0
        cache: Any
        if self.paged_backend is not None:
            matched_bids: list[int] = []
            if prefix_key is not None and seq_len > self.paged_backend.block_size:
                raw_hit, matched_bids = self.paged_backend.match_prefix(prefix_key)
                # Leave at least 1 uncached token so forward produces exact `h_last` for token `seq_len - 1`.
                max_usable = ((seq_len - 1) // self.paged_backend.block_size) * self.paged_backend.block_size
                if raw_hit > max_usable:
                    drop_blks = (raw_hit - max_usable) // self.paged_backend.block_size
                    if drop_blks > 0:
                        self.paged_backend.block_pool.release(matched_bids[-drop_blks:])
                        matched_bids = matched_bids[:-drop_blks]
                    raw_hit = max_usable
                prefix_hit = raw_hit
            cache = PagedRadixCache(
                self.paged_backend.block_pool,
                block_tables=[matched_bids],
                seq_lens=[prefix_hit],
            )
            self.paged_backend.bind(cache)
        else:
            # Start with `cache = None` unless an opt-in `HybridPrefixCache` matches a strictly-shorter prefix.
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
        eff_chunk_size = self.chunk_size
        if bool(getattr(self.adapter, "is_hybrid_attn", False)) and eff_chunk_size > 2048:
            try:
                import importlib.util

                if importlib.util.find_spec("fla") is None:
                    eff_chunk_size = 2048
            except Exception:
                eff_chunk_size = 2048
        with torch.no_grad(), celeris_engine_scope():
            install_strict_guards()
            while cur < seq_len:
                end = min(seq_len, cur + eff_chunk_size)
                if save_prefix_at > cur and end > save_prefix_at:
                    end = save_prefix_at
                emb_c = full_embeds[:, cur:end, :]
                if position_ids.ndim == 3:
                    pos_c = position_ids[:, :, cur:end]
                else:
                    pos_c = position_ids[:, cur:end]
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
                    tok_prefix = [int(t) for t in input_ids[0, :save_prefix_at].tolist()]
                    self.hybrid_prefix_cache.insert(tok_prefix, cache)
                    save_prefix_at = 0
                if on_chunk is not None:
                    on_chunk(chunks_run, cur, end, h_chunk, cache)
                h_last = h_chunk[:, -1:, :].detach()
                chunks_run += 1
                cur = end

        assert h_last is not None
        if self.paged_backend is not None and isinstance(cache, PagedRadixCache):
            bids = list(cache.block_tables[0])
            if prefix_key is not None and bids:
                self.paged_backend.radix_tree.insert_prefix(prefix_key, bids)
            kv_payload: Any = (bids, seq_len)
        elif has_recurrent_layers(cache):
            # Preserve full hybrid/SSM cache (conv_states + recurrent_states + full-attn KV layers)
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

    def prefill_batch(
        self,
        input_ids_list: Sequence[Any],
        *,
        pad_id: int = 0,
    ) -> list[ChunkedPrefillResult]:
        """Left-padded micro-batched prefill amortizing weight reads across `B > 1` prompts.

        Returns exact per-item unpadded `ChunkedPrefillResult`s (both standard KV pairs and hybrid
        DynamicCaches). Automatically falls back to sequential `prefill()` if `B <= 1`, M-RoPE,
        PagedRadix prefix sharing is active, or a hybrid model has non-zero conv/linear biases.
        """
        import torch  # type: ignore[import-not-found]

        n_items = len(input_ids_list)
        if n_items == 0:
            return []
        if (
            n_items == 1
            or self.paged_backend is not None
            or self.hybrid_prefix_cache is not None
            or bool(getattr(self.adapter, "is_mrope", False))
        ):
            out_seq: list[ChunkedPrefillResult] = []
            for ids in input_ids_list:
                t = ids if torch.is_tensor(ids) else torch.tensor([list(ids)], dtype=torch.long)
                out_seq.append(self.prefill(input_ids=t))
            return out_seq

        rows_1d: list[Any] = []
        lens: list[int] = []
        for ids in input_ids_list:
            t = ids if torch.is_tensor(ids) else torch.tensor(list(ids), dtype=torch.long)
            t1 = t.reshape(-1).to(dtype=torch.long)
            if int(t1.numel()) <= 0:
                raise ValueError("ChunkedPrefillRunner.prefill_batch requires non-empty sequences")
            rows_1d.append(t1)
            lens.append(int(t1.numel()))

        # For hybrid linear/GDN/SSM models, non-zero left-padding shifts chunked decay cumsums
        # (`g_cumsum` inside 64-token GDN blocks) causing ~1e-3 drift vs B=1. Group strictly by
        # equal length (`pad_left == 0`) so batched hybrid prefill is 100% bit-exact with zero pad waste!
        if bool(getattr(self.adapter, "is_hybrid_attn", False)) and len(set(lens)) > 1:
            by_len: dict[int, list[int]] = {}
            for idx_i, sl in enumerate(lens):
                by_len.setdefault(sl, []).append(idx_i)
            out_hyb: list[ChunkedPrefillResult | None] = [None] * n_items
            for idxs in by_len.values():
                if len(idxs) == 1:
                    i0 = idxs[0]
                    out_hyb[i0] = self.prefill(input_ids=rows_1d[i0].unsqueeze(0))
                else:
                    sub_res = self.prefill_batch([rows_1d[i] for i in idxs], pad_id=pad_id)
                    for i0, r0 in zip(idxs, sub_res):
                        out_hyb[i0] = r0
            return [r for r in out_hyb if r is not None]

        max_len = max(lens)
        bsz = len(rows_1d)
        padded_ids = torch.full((bsz, max_len), int(pad_id), dtype=torch.long, device=self.device)
        attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=self.device)
        pad_lefts: list[int] = []
        for bi, (t1, slen) in enumerate(zip(rows_1d, lens)):
            pl = max_len - slen
            pad_lefts.append(pl)
            padded_ids[bi, pl:] = t1.to(self.device)
            attn_mask[bi, pl:] = 1

        has_pad = any(pl > 0 for pl in pad_lefts)
        pos_ids = (attn_mask.cumsum(dim=-1) - 1).clamp_min(0)
        full_embeds = self.adapter.emb_layer(padded_ids)

        eff_chunk_size = self.chunk_size
        if bool(getattr(self.adapter, "is_hybrid_attn", False)) and eff_chunk_size > 2048:
            try:
                import importlib.util

                if importlib.util.find_spec("fla") is None:
                    eff_chunk_size = 2048
            except Exception:
                eff_chunk_size = 2048

        cache: Any = None
        h_last_batch: Any = None
        chunks_run = 0
        cur = 0
        with torch.no_grad(), celeris_engine_scope():
            install_strict_guards()
            while cur < max_len:
                end = min(max_len, cur + eff_chunk_size)
                emb_c = full_embeds[:, cur:end, :]
                pos_c = pos_ids[:, cur:end]
                cpos_c = torch.arange(cur, end, dtype=torch.long, device=self.device)
                # Always pass cumulative mask `[B, end]` when padding exists so FullAttn masks
                # left-pad columns and GDN/LinearAttention zeroes left-pad hidden_states!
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
        is_hyb = has_recurrent_layers(cache)
        all_pairs = None if is_hyb else extract_kv_pairs(cache)
        results: list[ChunkedPrefillResult] = []
        for bi, (slen, pl) in enumerate(zip(lens, pad_lefts)):
            h_i = h_last_batch[bi : bi + 1, :, :].contiguous()
            if is_hyb:
                kv_p: Any = _slice_hybrid_cache_item(cache, bi, pad_left=pl)
            else:
                assert all_pairs is not None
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

            torch.cuda.current_stream(self._device).wait_stream(self._copy_stream)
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
