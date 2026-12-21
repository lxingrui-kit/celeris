"""Chunked Prefill (LLM & 3D M-RoPE VLM + Radix Prefix Skip) and Async CPU/H2D Prefetch Pipeline.

1. `ChunkedPrefillRunner`: splits long prompts (32K-128K text or long video/high-res VLM embeddings)
   into `chunk_size` slices to slash peak MLP activation VRAM by 4x-8x. When paired with
   `PagedRadixBackend`, skips prefilling any cached prefix blocks (text or multimodal media hashes)
   and prefills ONLY the uncached suffix!
2. `AsyncPrefillPipeline`: overlaps CPU-bound tokenization / VLM `AutoProcessor` image patching
   and non-blocking H2D staging (on a dedicated CUDA `copy_stream`) with active GPU decode.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Iterator, Sequence

from celeris.kv_utils import extract_kv_pairs, has_recurrent_layers
from celeris.model_adapter import CausalLMAdapter, auto_model_adapter
from celeris.paged_radix import PagedRadixBackend, PagedRadixCache, PrefixToken
from celeris.strict_guard import celeris_engine_scope, install_strict_guards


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
    ) -> None:
        self.adapter = model_adapter or auto_model_adapter(model)
        self.device = device
        self.chunk_size = max(1, int(chunk_size))
        self.paged_backend = paged_backend

    def prefill(
        self,
        *,
        input_ids: Any | None = None,
        inputs_embeds: Any | None = None,
        position_ids: Any | None = None,
        rope_delta: int = 0,
        prefix_key: Sequence[PrefixToken] | None = None,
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
            # Start with `cache = None` so HF instantiates its exact native cache (e.g. DynamicCache(config=...)
            # with LinearAttentionLayer + DynamicLayer slots for Qwen3-Next, Qwen3.5, Jamba, Mamba2!).
            cache = None

        h_last = None
        chunks_run = 0
        cur = prefix_hit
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
