"""Declarative Span-Boundary White-Box Prefill Engine for Linear, Hybrid, and Dense LLMs.

100% standalone inside `celeris` (ZERO `velarun` dependency; ZERO paper-specific math).

Replaces thousands of lines of fragile hand-rolled probe prefill code with one verified,
high-throughput primitive plugging directly into `Celeris.generate(..., prefill_fn=runner)`:
  - Splits each prompt along caller-specified token boundaries (`[("sys", s1), ("turn1", h1), ...]`),
    invoking `SpanBoundaryHook.on_before_segment` / `on_after_segment` at exact token positions.
  - Groups items sharing identical boundary positions and runs **Zero-Pad Batched Segment Forward**
    plus **Zero-Pad Staircase Continuation** (or native **Packed `cu_seqlens` Varlen** on pure-linear
    FLA models like RWKV-7!) — ZERO padding corruption, ZERO Mamba2 `update_conv_state` reference cycles!
  - Includes a **hard byte-capped CPU prefix cache** (`max_prefix_cache_mb`, `max_prefix_entries`)
    for Segment-0 shared-prefix reuse (e.g. shared system prompt across hundreds of prompts),
    preventing unbounded Host-RAM blowup.
  - Produces canonical `list[PrefilledSlot]` compatible with Celeris Full CUDA Graph continuous batching.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import gc
from typing import Any, Callable, Mapping, Sequence

from celeris.continuous_batch import PrefilledSlot
from celeris.state_ops import (
    cache_nbytes,
    cache_to_prefilled_kv_payload,
    clone_cache,
    compact_cache,
    expand_cache,
    slice_cache_item,
    stack_caches_left_padded,
    unpack_batch_cache_to_single,
    valid_indices_batch,
)
from celeris.state_tree import BatchedCacheSlice, has_any_recurrent_state
from celeris.strict_guard import celeris_engine_scope


@dataclass
class SegmentedItem:
    """Input item specifying prompt token IDs and ordered named boundary positions."""

    prompt_ids: list[int]
    boundaries: tuple[tuple[str, int], ...] = ()
    item_key: Any = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class SegmentContext:
    """Mutable per-group execution context passed to `SpanBoundaryHook` callbacks."""

    items: list[Any]
    prompt_ids_list: list[list[int]]
    active_indices: list[int]
    device: Any
    engine: Any
    state: dict[str, Any] = field(default_factory=dict)
    prefix_state: Any = None


class SpanBoundaryHook:
    """Base hook interface for paper-specific white-box state inspection & interventions.

    Override only the callbacks you need. All callbacks receive live `cache` (use
    `celeris.state_ops.get_recurrent_state` / `set_recurrent_state` / `get_conv_state`)
    and `SegmentContext`.
    """

    def prefix_cache_key(
        self,
        item: Any,
        seg_name: str,
        prompt_ids: Sequence[int],
        end_pos: int,
    ) -> tuple[Any, ...] | None:
        """Return a hashable key to enable byte-budgeted Segment-0 prefix caching, or `None`."""
        return None

    def snapshot_prefix_state(self, ctx: SegmentContext) -> Any:
        """Return CPU-safe auxiliary state to store alongside a cached Segment-0 prefix."""
        return None

    def restore_prefix_state(self, snapshot: Any, batch_size: int, device: Any, ctx: SegmentContext) -> None:
        """Restore cached Segment-0 auxiliary state into `ctx` on a prefix-cache hit."""
        ctx.prefix_state = snapshot

    def on_before_segment(
        self,
        seg_name: str,
        start_pos: int,
        end_pos: int,
        cache: Any,
        ctx: SegmentContext,
    ) -> Callable[[], None] | None:
        """Called before running `[start_pos : end_pos)`. May return a cleanup callable run in `finally:`."""
        return None

    def on_chunk_start(
        self,
        seg_name: str,
        chunk_start: int,
        chunk_end: int,
        ctx: SegmentContext | None,
    ) -> None:
        """Called immediately before each chunk `[chunk_start : chunk_end)` (enables single-pass kernel hooks)."""
        return None

    def on_after_segment(
        self,
        seg_name: str,
        start_pos: int,
        end_pos: int,
        cache: Any,
        ctx: SegmentContext,
    ) -> Any | None:
        """Called immediately after `[start_pos : end_pos)` finishes. Return modified `cache` or `None`."""
        return None

    def on_after_final_token(
        self,
        h_last: Any,
        cache: Any,
        ctx: SegmentContext,
    ) -> Any | None:
        """Called after the final prompt token `[L - 1 : L)` finishes."""
        return None

    def allows_packed_varlen(self, seg_name: str) -> bool:
        """Return False if `on_before_segment` installs chunk-position hooks incompatible with `cu_seqlens` packing."""
        return type(self).on_before_segment is SpanBoundaryHook.on_before_segment


def _extract_prompt_ids_and_boundaries(
    item: Any,
    boundaries_fn: Callable[[Any], Sequence[tuple[str, int]]] | None,
) -> tuple[list[int], tuple[tuple[str, int], ...], Any]:
    if isinstance(item, SegmentedItem):
        pids = [int(x) for x in item.prompt_ids]
        raw_b = boundaries_fn(item) if boundaries_fn is not None else item.boundaries
        key = item.item_key
    elif isinstance(item, Mapping):
        raw_p = item.get("prompt_ids")
        if raw_p is None:
            raw_p = item.get("input_ids")
        if raw_p is None:
            raise ValueError("SegmentedPrefillRunner dict item requires 'prompt_ids' or 'input_ids'")
        if hasattr(raw_p, "tolist"):
            flat = raw_p.tolist()
            if flat and isinstance(flat[0], list):
                flat = flat[0]
            pids = [int(x) for x in flat]
        else:
            pids = [int(x) for x in raw_p]
        if boundaries_fn is not None:
            raw_b = boundaries_fn(item)
        elif "boundaries" in item:
            raw_b = item["boundaries"]
        else:
            raw_b = ()
        key = item.get("local_idx") if "local_idx" in item else item.get("id")
    elif isinstance(item, (list, tuple)):
        pids = [int(x) for x in item]
        raw_b = boundaries_fn(item) if boundaries_fn is not None else ()
        key = None
    else:
        raise TypeError(f"Unsupported SegmentedPrefillRunner item type: {type(item).__name__}")

    if not pids:
        raise ValueError("SegmentedPrefillRunner requires non-empty prompt_ids")

    # Normalize boundaries to strictly increasing points within (0, len(pids) - 1)
    max_b = len(pids) - 1
    clean: list[tuple[str, int]] = []
    last_pos = 0
    for name, pos in raw_b:
        p = int(pos)
        if p > last_pos and p < max_b:
            clean.append((str(name), p))
            last_pos = p
    return pids, tuple(clean), key


class _BoundedPrefixCache:
    """Internal hard byte-capped + entry-capped CPU LRU prefix cache (zero external deps)."""

    def __init__(self, *, max_mb: float, max_entries: int) -> None:
        self.max_bytes = max(0, int(float(max_mb) * float(1024 ** 2)))
        self.max_entries = max(1, int(max_entries))
        self._entries: "OrderedDict[tuple[Any, ...], tuple[Any, Any, int]]" = OrderedDict()
        self._total_bytes: int = 0
        self.hits: int = 0
        self.misses: int = 0
        self.evictions: int = 0

    def get(self, key: tuple[Any, ...]) -> tuple[Any, Any] | None:
        val = self._entries.get(key)
        if val is None:
            self.misses += 1
            return None
        self.hits += 1
        self._entries.move_to_end(key)
        return val[0], val[1]

    def put(self, key: tuple[Any, ...], cpu_cache: Any, snap: Any) -> bool:
        if self.max_bytes <= 0:
            return False
        nb = cache_nbytes(cpu_cache)
        if nb > self.max_bytes:
            return False
        if key in self._entries:
            _, _, old_nb = self._entries.pop(key)
            self._total_bytes = max(0, self._total_bytes - old_nb)
        while self._entries and (
            len(self._entries) >= self.max_entries or (self._total_bytes + nb) > self.max_bytes
        ):
            _, (_, _, ev_nb) = self._entries.popitem(last=False)
            self._total_bytes = max(0, self._total_bytes - ev_nb)
            self.evictions += 1
        self._entries[key] = (cpu_cache, snap, nb)
        self._total_bytes += nb
        self._entries.move_to_end(key)
        return True

    def clear(self) -> None:
        self._entries.clear()
        self._total_bytes = 0

    def stats(self) -> dict[str, Any]:
        return {
            "entries": len(self._entries),
            "used_mb": round(float(self._total_bytes) / float(1024 ** 2), 3),
            "max_mb": round(float(self.max_bytes) / float(1024 ** 2), 3),
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
        }


class SegmentedPrefillRunner:
    """Declarative white-box span-boundary prefill runner compatible with `Celeris.generate(prefill_fn=...)`."""

    def __init__(
        self,
        engine: Any,
        *,
        hook: SpanBoundaryHook | None = None,
        boundaries_fn: Callable[[Any], Sequence[tuple[str, int]]] | None = None,
        chunk_size: int | str = "auto",
        max_prefix_cache_mb: float | None = None,
        max_prefix_entries: int = 64,
        use_packed_varlen: bool = True,
        allow_hetero_seg0: bool = False,
    ) -> None:
        self.engine = engine
        self.adapter = engine.adapter
        self.device = engine.device
        self.hook = hook if hook is not None else SpanBoundaryHook()
        self.boundaries_fn = boundaries_fn
        self._auto_chunk: bool = chunk_size is None or (
            isinstance(chunk_size, str) and chunk_size.strip().lower() == "auto"
        )
        self.chunk_size = 512 if self._auto_chunk else max(1, int(chunk_size))
        self._oom_chunk_cap: int = 0
        self._clean_spans_since_oom: int = 0
        self._clean_spans_for_recovery: int = 8
        self.use_packed_varlen = bool(use_packed_varlen)
        self.allow_hetero_seg0 = bool(allow_hetero_seg0)
        if max_prefix_cache_mb is None:
            from celeris.memory import host_ram_stats_bytes

            _tot_b, _avail_b = host_ram_stats_bytes()
            eff_pf_mb = (
                min(2048.0, max(256.0, (float(_avail_b) / (1024.0 ** 2)) * 0.12))
                if _avail_b > 0
                else 1024.0
            )
        else:
            eff_pf_mb = float(max_prefix_cache_mb)
        self._prefix_cache = _BoundedPrefixCache(
            max_mb=eff_pf_mb,
            max_entries=max_prefix_entries,
        )
        _sp_bypasses: list[str] = []
        if not self._auto_chunk:
            _sp_bypasses.append(f"prefill_chunk(chunk_size={self.chunk_size} disables VRAM-aware auto sizing)")
        if not self.use_packed_varlen:
            _sp_bypasses.append("packed_varlen(disabled)")
        self.bypassed_components: list[str] = _sp_bypasses
        if _sp_bypasses:
            print(
                f"[celeris][BYPASS] SegmentedPrefillRunner disabled components: {', '.join(_sp_bypasses)}",
                flush=True,
            )

    def _record_clean_span(self) -> None:
        if self._oom_chunk_cap <= 0:
            return
        self._clean_spans_since_oom += 1
        if self._clean_spans_since_oom >= self._clean_spans_for_recovery:
            self._clean_spans_since_oom = 0
            doubled = self._oom_chunk_cap * 2
            base = 2048 if self._auto_chunk else self.chunk_size
            self._oom_chunk_cap = 0 if doubled >= base else doubled

    def on_new_generate_call(self) -> None:
        """Gently relax `_oom_chunk_cap` across `.generate()` calls (zero cross-call latch)."""
        self._clean_spans_since_oom = 0
        if self._oom_chunk_cap > 0:
            doubled = self._oom_chunk_cap * 2
            base = 2048 if self._auto_chunk else self.chunk_size
            self._oom_chunk_cap = 0 if doubled >= base else doubled

    def _effective_chunk_size(self) -> int:
        if self._auto_chunk:
            from celeris.model_spec import recommended_prefill_chunk_size

            eff = recommended_prefill_chunk_size(self.adapter, device=self.device, default_chunk=2048)
        else:
            eff = self.chunk_size
        if self._oom_chunk_cap > 0:
            eff = min(eff, self._oom_chunk_cap)
        return max(64, int(eff))

    def _make_pos(self, pos_2d: Any) -> Any:
        if getattr(self.adapter, "is_mrope", False):
            return pos_2d.unsqueeze(0).expand(3, -1, -1).contiguous()
        return pos_2d

    def _run_chunked_span(
        self,
        ids_rows: list[Any],
        start_pos: int,
        end_pos: int,
        cache: Any,
        *,
        seg_name: str = "",
        ctx: SegmentContext | None = None,
    ) -> tuple[Any, Any]:
        """Run exact zero-padded chunked forward across `[start_pos : end_pos)` with per-chunk auto-sizing & OOM halving."""
        import gc
        import torch  # type: ignore[import-not-found]
        from celeris.runtime_hooks import is_cuda_oom

        bsz = len(ids_rows)
        stop = int(end_pos)
        eff_chunk = self._effective_chunk_size()
        init_empty = cache is None
        cur = int(start_pos)
        h_last = None
        while True:
            try:
                while cur < stop:
                    if self._auto_chunk and cur > int(start_pos):
                        # Re-evaluate live VRAM headroom per chunk so 8K L4 runs stay OOM-free as KV grows
                        eff_chunk = min(eff_chunk, self._effective_chunk_size())
                    nxt = min(stop, cur + eff_chunk)
                    self.hook.on_chunk_start(seg_name, cur, nxt, ctx)
                    chunk_ids = torch.stack([r[cur:nxt] for r in ids_rows], dim=0)
                    emb = self.adapter.emb_layer(chunk_ids)
                    pos_2d = torch.arange(cur, nxt, dtype=torch.long, device=self.device)[None, :].expand(bsz, nxt - cur)
                    pos = self._make_pos(pos_2d)
                    cpos = torch.arange(cur, nxt, dtype=torch.long, device=self.device)
                    h_chunk, cache = self.adapter.forward_decode(
                        inputs_embeds=emb,
                        attention_mask=None,
                        position_ids=pos,
                        past_key_values=cache,
                        cache_position=cpos,
                    )
                    h_last = h_chunk[:, -1:, :].detach()
                    del h_chunk, emb
                    cur = nxt
                self._record_clean_span()
                return h_last, cache
            except Exception as exc:
                if (not is_cuda_oom(exc)) or (not init_empty) or eff_chunk <= 64:
                    raise
                eff_chunk = max(64, eff_chunk // 2)
                self._oom_chunk_cap = min(self._oom_chunk_cap, eff_chunk) if self._oom_chunk_cap > 0 else eff_chunk
                self._clean_spans_since_oom = 0
                del cache
                cache = None
                h_last = None
                cur = int(start_pos)
                self._prefix_cache.clear()
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    def _run_group(
        self,
        group_entries: list[tuple[int, Any, list[int], tuple[tuple[str, int], ...], Any]],
    ) -> list[tuple[int, PrefilledSlot]]:
        """Execute one group sharing identical `(boundary_names, boundary_positions)` with zero padding."""
        import torch  # type: ignore[import-not-found]

        bsz = len(group_entries)
        raw_items = [e[1] for e in group_entries]
        pids_list = [e[2] for e in group_entries]
        boundaries = group_entries[0][3]
        keys = [e[4] for e in group_entries]
        orig_idxs = [e[0] for e in group_entries]
        seq_lens = [len(p) for p in pids_list]

        ids_dev = [torch.tensor(p, dtype=torch.long, device=self.device) for p in pids_list]
        ctx = SegmentContext(
            items=raw_items,
            prompt_ids_list=pids_list,
            active_indices=list(range(bsz)),
            device=self.device,
            engine=self.engine,
        )

        cache: Any = None
        cur_pos = 0

        with torch.no_grad(), celeris_engine_scope():
            # 1) Fixed-end boundary segments `[cur_pos : seg_end)` shared by every item in this group
            for seg_idx, (seg_name, seg_end) in enumerate(boundaries):
                if seg_end <= cur_pos:
                    continue

                # Optional Segment-0 byte-budgeted CPU prefix cache lookup (when all items share same key!)
                seg0_key: tuple[Any, ...] | None = None
                if seg_idx == 0 and cur_pos == 0:
                    cand_keys = [
                        self.hook.prefix_cache_key(raw_items[i], seg_name, pids_list[i], seg_end)
                        for i in range(bsz)
                    ]
                    if cand_keys[0] is not None and all(k == cand_keys[0] for k in cand_keys):
                        seg0_key = cand_keys[0]
                        hit = self._prefix_cache.get(seg0_key)
                        if hit is not None:
                            cpu_c, snap = hit
                            cache = expand_cache(cpu_c, bsz, device=self.device)
                            self.hook.restore_prefix_state(snap, bsz, self.device, ctx)
                            cur_pos = seg_end
                            continue

                cleanup = self.hook.on_before_segment(seg_name, cur_pos, seg_end, cache, ctx)
                try:
                    # If Segment 0 is a cacheable shared prefix across B>1 identical prompts, compute B=1 once!
                    if seg0_key is not None and bsz > 1:
                        ctx_b1 = SegmentContext(
                            items=raw_items[:1],
                            prompt_ids_list=pids_list[:1],
                            active_indices=[0],
                            device=self.device,
                            engine=self.engine,
                            state=ctx.state,
                        )
                        _, c_b1 = self._run_chunked_span(
                            ids_dev[:1], cur_pos, seg_end, cache, seg_name=seg_name, ctx=ctx_b1
                        )
                        mod_c1 = self.hook.on_after_segment(seg_name, cur_pos, seg_end, c_b1, ctx_b1)
                        if mod_c1 is not None:
                            c_b1 = mod_c1
                        snap = self.hook.snapshot_prefix_state(ctx_b1)
                        self._prefix_cache.put(seg0_key, clone_cache(c_b1, device="cpu"), snap)
                        cache = expand_cache(c_b1, bsz, device=self.device)
                        self.hook.restore_prefix_state(snap, bsz, self.device, ctx)
                        del c_b1
                        cur_pos = seg_end
                        continue

                    _, cache = self._run_chunked_span(
                        ids_dev, cur_pos, seg_end, cache, seg_name=seg_name, ctx=ctx
                    )
                finally:
                    if callable(cleanup):
                        cleanup()

                mod_c = self.hook.on_after_segment(seg_name, cur_pos, seg_end, cache, ctx)
                if mod_c is not None:
                    cache = mod_c
                if seg0_key is not None and cache is not None:
                    snap = self.hook.snapshot_prefix_state(ctx)
                    c_b1_cpu = slice_cache_item(cache, 0, device="cpu")
                    self._prefix_cache.put(seg0_key, c_b1_cpu, snap)
                cur_pos = seg_end

            # 2) Variable-length continuation suffix `[cur_pos : seq_len_i - 1)` + Stage-3 final token!
            # Fast Path A: Pure-linear native packed `cu_seqlens` varlen continuation (e.g. RWKV-7 / FLA)
            can_packed = (
                self.use_packed_varlen
                and bsz > 1
                and bool(getattr(self.adapter, "supports_cu_seqlens_prefill", False))
                and self.hook.allows_packed_varlen("suffix")
            )

            out_slots: list[tuple[int, PrefilledSlot]] = []

            if can_packed:
                # Partition rows that still have suffix tokens `[cur_pos : L_i - 1)` vs already at `L_i - 1`
                zero_rows = [i for i in range(bsz) if (seq_lens[i] - 1) <= cur_pos]
                cont_rows = [i for i in range(bsz) if (seq_lens[i] - 1) > cur_pos]

                def _finish_rows(row_indices: list[int], row_cache: Any) -> None:
                    if not row_indices:
                        return
                    sub_ctx = SegmentContext(
                        items=[raw_items[i] for i in row_indices],
                        prompt_ids_list=[pids_list[i] for i in row_indices],
                        active_indices=list(row_indices),
                        device=self.device,
                        engine=self.engine,
                        state=ctx.state,
                        prefix_state=ctx.prefix_state,
                    )
                    mod_post = self.hook.on_after_segment("suffix", cur_pos, -1, row_cache, sub_ctx)
                    if mod_post is not None:
                        row_cache = mod_post
                    last_ids = torch.stack([ids_dev[i][-1:] for i in row_indices], dim=0)
                    emb_last = self.adapter.emb_layer(last_ids)
                    h_last, row_cache = self.adapter.forward_decode(
                        inputs_embeds=emb_last,
                        attention_mask=None,
                        position_ids=None,
                        past_key_values=row_cache,
                        cache_position=None,
                    )
                    self.hook.on_after_final_token(h_last, row_cache, sub_ctx)
                    use_bcs = has_any_recurrent_state(row_cache) and len(row_indices) > 1
                    for loc_r, bi in enumerate(row_indices):
                        kv_p = (
                            BatchedCacheSlice(row_cache, row_idx=loc_r, batch_size=len(row_indices), pad_left=0)
                            if use_bcs
                            else cache_to_prefilled_kv_payload(slice_cache_item(row_cache, loc_r))
                        )
                        out_slots.append(
                            (
                                orig_idxs[bi],
                                PrefilledSlot(
                                    item_key=(keys[bi] if keys[bi] is not None else orig_idxs[bi]),
                                    item=raw_items[bi],
                                    prompt_len=seq_lens[bi],
                                    prompt_kept_kv=float(seq_lens[bi]),
                                    h_last=h_last[loc_r : loc_r + 1, -1:, :].detach().contiguous(),
                                    payload=kv_p,
                                    aux={"prompt_ids": pids_list[bi]},
                                ),
                            )
                        )

                if zero_rows:
                    z_cache = cache if not cont_rows else compact_cache(cache, zero_rows)
                    if cont_rows:
                        cache = compact_cache(cache, cont_rows)
                    _finish_rows(zero_rows, z_cache)

                if cont_rows:
                    suf_slices = [ids_dev[i][cur_pos : seq_lens[i] - 1] for i in cont_rows]
                    cu = [0]
                    acc = 0
                    for s in suf_slices:
                        acc += int(s.numel())
                        cu.append(acc)
                    packed_ids = torch.cat(suf_slices, dim=0).unsqueeze(0)
                    cu_t = torch.tensor(cu, dtype=torch.long, device=self.device)
                    emb_p = self.adapter.emb_layer(packed_ids)
                    _, cont_cache = self.adapter.forward_decode(
                        inputs_embeds=emb_p,
                        attention_mask=None,
                        position_ids=None,
                        past_key_values=cache,
                        cache_position=None,
                        cu_seqlens=cu_t,
                    )
                    _finish_rows(cont_rows, cont_cache)

                return out_slots

            # Universal Path B: Zero-Pad Staircase Continuation (works for ALL Dense / Hybrid / Parallel / Linear!)
            active = list(range(bsz))
            cur_cache = cache
            cur_p = cur_pos
            cleanup_suf = self.hook.on_before_segment("suffix", cur_p, -1, cur_cache, ctx)
            try:
                while active:
                    min_stop = min(seq_lens[i] - 1 for i in active)
                    if min_stop > cur_p:
                        _, cur_cache = self._run_chunked_span(
                            [ids_dev[i] for i in active],
                            cur_p,
                            min_stop,
                            cur_cache,
                            seg_name="suffix",
                            ctx=ctx,
                        )
                        cur_p = min_stop

                    done_pos = [pos for pos, bi in enumerate(active) if (seq_lens[bi] - 1) <= cur_p]
                    keep_pos = [pos for pos, bi in enumerate(active) if (seq_lens[bi] - 1) > cur_p]

                    done_bi = [active[p] for p in done_pos]
                    if not keep_pos:
                        done_cache = cur_cache
                        cur_cache = None
                    else:
                        done_cache = compact_cache(cur_cache, done_pos)
                        old_c = cur_cache
                        cur_cache = compact_cache(old_c, keep_pos)
                        del old_c

                    sub_ctx = SegmentContext(
                        items=[raw_items[bi] for bi in done_bi],
                        prompt_ids_list=[pids_list[bi] for bi in done_bi],
                        active_indices=done_bi,
                        device=self.device,
                        engine=self.engine,
                        state=ctx.state,
                        prefix_state=ctx.prefix_state,
                    )
                    mod_post = self.hook.on_after_segment("suffix", cur_pos, cur_p, done_cache, sub_ctx)
                    if mod_post is not None:
                        done_cache = mod_post

                    # Stage-3 final token `[L - 1 : L)` for all rows finishing at `cur_p`
                    last_ids = torch.stack([ids_dev[bi][-1:] for bi in done_bi], dim=0)
                    emb_last = self.adapter.emb_layer(last_ids)
                    pos_2d = torch.full((len(done_bi), 1), cur_p, dtype=torch.long, device=self.device)
                    pos_last = self._make_pos(pos_2d)
                    cpos_last = torch.tensor([cur_p], dtype=torch.long, device=self.device)
                    h_last, done_cache = self.adapter.forward_decode(
                        inputs_embeds=emb_last,
                        attention_mask=None,
                        position_ids=pos_last,
                        past_key_values=done_cache,
                        cache_position=cpos_last,
                    )
                    self.hook.on_after_final_token(h_last, done_cache, sub_ctx)

                    for loc_r, bi in enumerate(done_bi):
                        row_c = done_cache if len(done_bi) == 1 else slice_cache_item(done_cache, loc_r)
                        kv_p = cache_to_prefilled_kv_payload(row_c)
                        out_slots.append(
                            (
                                orig_idxs[bi],
                                PrefilledSlot(
                                    item_key=(keys[bi] if keys[bi] is not None else orig_idxs[bi]),
                                    item=raw_items[bi],
                                    prompt_len=seq_lens[bi],
                                    prompt_kept_kv=float(seq_lens[bi]),
                                    h_last=h_last[loc_r : loc_r + 1, -1:, :].detach().contiguous(),
                                    payload=kv_p,
                                    aux={"prompt_ids": pids_list[bi]},
                                ),
                            )
                        )
                    del done_cache
                    active = [active[p] for p in keep_pos]
            finally:
                if callable(cleanup_suf):
                    cleanup_suf()

            return out_slots

    def _run_group_adaptive(
        self,
        grp: list[tuple[int, Any, list[int], tuple[tuple[str, int], ...], Any]],
    ) -> list[tuple[int, PrefilledSlot]]:
        """Execute one boundary-aligned group with automatic sub-batch OOM halving (zero hardcoded VRAM caps)."""
        if len(grp) <= 1:
            return self._run_group(grp)
        import torch  # type: ignore[import-not-found]
        from celeris.runtime_hooks import is_cuda_oom

        ordered = sorted(grp, key=lambda e: len(e[2]))
        out: list[tuple[int, PrefilledSlot]] = []
        cap = len(ordered)
        pos = 0
        while pos < len(ordered):
            cur_n = min(cap, len(ordered) - pos)
            sub = ordered[pos : pos + cur_n]
            try:
                out.extend(self._run_group(sub))
            except Exception as exc:
                if (not is_cuda_oom(exc)) or cur_n <= 1:
                    raise
                cap = max(1, cur_n // 2)
                self._prefix_cache.clear()
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue
            pos += cur_n
        return out

    def _run_hetero_seg0_group(
        self,
        grp: list[tuple[int, Any, list[int], tuple[tuple[str, int], ...], Any]],
    ) -> list[tuple[int, PrefilledSlot]]:
        """Run items with a single boundary `(seg0_name, s1_i)` of differing `s1_i` via left-padded stacking + staircase."""
        if len(grp) <= 1 or len({e[3][0][1] for e in grp}) == 1:
            return self._run_group_adaptive(grp)

        import torch  # type: ignore[import-not-found]

        bsz = len(grp)
        orig_idxs = [e[0] for e in grp]
        raw_items = [e[1] for e in grp]
        pids_list = [e[2] for e in grp]
        seg0_name = grp[0][3][0][0]
        s1_vals = [int(e[3][0][1]) for e in grp]
        seq_lens = [len(p) for p in pids_list]
        rem_lens = [seq_lens[i] - 1 - s1_vals[i] for i in range(bsz)]
        keys = [e[4] for e in grp]
        ids_dev = [torch.tensor(p, dtype=torch.long, device=self.device) for p in pids_list]

        # 1) Deduplicate identical Seg-0 prefixes (with bounded prefix cache!)
        uniq_b1: dict[tuple[int, ...], Any] = {}
        row_caches: list[Any] = []
        with torch.no_grad(), celeris_engine_scope():
            for i in range(bsz):
                s1_i = s1_vals[i]
                pk = tuple(pids_list[i][:s1_i])
                c_i = uniq_b1.get(pk)
                if c_i is None:
                    ckey = self.hook.prefix_cache_key(raw_items[i], seg0_name, pids_list[i], s1_i)
                    hit = self._prefix_cache.get(ckey) if ckey is not None else None
                    if hit is not None:
                        c_i = clone_cache(hit[0], device=self.device, detach=True)
                    else:
                        ctx_i = SegmentContext(
                            items=[raw_items[i]],
                            prompt_ids_list=[pids_list[i]],
                            active_indices=[0],
                            device=self.device,
                            engine=self.engine,
                        )
                        cl = self.hook.on_before_segment(seg0_name, 0, s1_i, None, ctx_i)
                        try:
                            _, c_i = self._run_chunked_span(
                                [ids_dev[i]], 0, s1_i, None, seg_name=seg0_name, ctx=ctx_i
                            )
                        finally:
                            if callable(cl):
                                cl()
                        mod_i = self.hook.on_after_segment(seg0_name, 0, s1_i, c_i, ctx_i)
                        if mod_i is not None:
                            c_i = mod_i
                        if ckey is not None and c_i is not None:
                            snap = self.hook.snapshot_prefix_state(ctx_i)
                            self._prefix_cache.put(ckey, clone_cache(c_i, device="cpu"), snap)
                    uniq_b1[pk] = c_i
                row_caches.append(c_i)

            # 2) Stack heterogeneous B=1 caches with left-zero-padding + single valid_mask
            cur_cache, valid_mask = stack_caches_left_padded(row_caches, s1_vals, device=self.device)
            uniq_b1.clear()
            row_caches.clear()
            max_s1 = max(s1_vals)
            has_left_pad = any(s < max_s1 for s in s1_vals)
            attn_mask: Any | None = valid_mask if has_left_pad else None

            active = list(range(bsz))
            offset_t = 0
            out_slots: list[tuple[int, PrefilledSlot]] = []
            ctx = SegmentContext(
                items=raw_items,
                prompt_ids_list=pids_list,
                active_indices=list(active),
                device=self.device,
                engine=self.engine,
            )
            cleanup_suf = self.hook.on_before_segment("suffix", 0, -1, cur_cache, ctx)
            try:
                while active:
                    min_rem = min(rem_lens[bi] for bi in active)
                    eff_ch = max(64, self._effective_chunk_size() // max(1, len(active)))
                    while offset_t < min_rem:
                        nxt_off = min(min_rem, offset_t + eff_ch)
                        clen = nxt_off - offset_t
                        self.hook.on_chunk_start("suffix", offset_t, nxt_off, ctx)
                        chunk_ids = torch.stack(
                            [ids_dev[bi][s1_vals[bi] + offset_t : s1_vals[bi] + nxt_off] for bi in active], dim=0
                        )
                        emb = self.adapter.emb_layer(chunk_ids)
                        pos_2d = torch.stack(
                            [
                                torch.arange(
                                    s1_vals[bi] + offset_t, s1_vals[bi] + nxt_off, dtype=torch.long, device=self.device
                                )
                                for bi in active
                            ],
                            dim=0,
                        )
                        cpos = torch.arange(max_s1 + offset_t, max_s1 + nxt_off, dtype=torch.long, device=self.device)
                        if attn_mask is not None:
                            attn_mask = torch.cat(
                                [attn_mask, torch.ones((len(active), clen), dtype=torch.long, device=self.device)], dim=1
                            )
                        _, cur_cache = self.adapter.forward_decode(
                            inputs_embeds=emb,
                            attention_mask=attn_mask,
                            position_ids=self._make_pos(pos_2d),
                            past_key_values=cur_cache,
                            cache_position=cpos,
                        )
                        offset_t = nxt_off

                    done_pos = [p for p, bi in enumerate(active) if rem_lens[bi] <= offset_t]
                    keep_pos = [p for p, bi in enumerate(active) if rem_lens[bi] > offset_t]
                    done_bi = [active[p] for p in done_pos]

                    if not keep_pos:
                        done_cache = cur_cache
                        done_mask = attn_mask
                        cur_cache = None
                        attn_mask = None
                    else:
                        done_cache = compact_cache(cur_cache, done_pos)
                        old_c = cur_cache
                        cur_cache = compact_cache(old_c, keep_pos)
                        del old_c
                        if attn_mask is not None:
                            d_idx = torch.tensor(done_pos, dtype=torch.long, device=self.device)
                            k_idx = torch.tensor(keep_pos, dtype=torch.long, device=self.device)
                            done_mask = attn_mask.index_select(0, d_idx).contiguous()
                            attn_mask = attn_mask.index_select(0, k_idx).contiguous()
                        else:
                            done_mask = None

                    sub_ctx = SegmentContext(
                        items=[raw_items[bi] for bi in done_bi],
                        prompt_ids_list=[pids_list[bi] for bi in done_bi],
                        active_indices=done_bi,
                        device=self.device,
                        engine=self.engine,
                        state=ctx.state,
                    )
                    mod_post = self.hook.on_after_segment("suffix", 0, offset_t, done_cache, sub_ctx)
                    if mod_post is not None:
                        done_cache = mod_post

                    last_ids = torch.stack([ids_dev[bi][-1:] for bi in done_bi], dim=0)
                    emb_last = self.adapter.emb_layer(last_ids)
                    pos_last_2d = torch.tensor(
                        [[seq_lens[bi] - 1] for bi in done_bi], dtype=torch.long, device=self.device
                    )
                    cpos_last = torch.tensor([max_s1 + offset_t], dtype=torch.long, device=self.device)
                    if done_mask is not None:
                        done_mask = torch.cat(
                            [done_mask, torch.ones((len(done_bi), 1), dtype=torch.long, device=self.device)], dim=1
                        )
                    h_last, done_cache = self.adapter.forward_decode(
                        inputs_embeds=emb_last,
                        attention_mask=done_mask,
                        position_ids=self._make_pos(pos_last_2d),
                        past_key_values=done_cache,
                        cache_position=cpos_last,
                    )
                    self.hook.on_after_final_token(h_last, done_cache, sub_ctx)

                    v_idxs = valid_indices_batch(done_mask) if done_mask is not None else None
                    for loc_r, bi in enumerate(done_bi):
                        if v_idxs is not None:
                            row_c = unpack_batch_cache_to_single(done_cache, loc_r, v_idxs[loc_r], seq_lens[bi])
                        else:
                            row_c = done_cache if len(done_bi) == 1 else slice_cache_item(done_cache, loc_r)
                        kv_p = cache_to_prefilled_kv_payload(row_c)
                        out_slots.append(
                            (
                                orig_idxs[bi],
                                PrefilledSlot(
                                    item_key=(keys[bi] if keys[bi] is not None else orig_idxs[bi]),
                                    item=raw_items[bi],
                                    prompt_len=seq_lens[bi],
                                    prompt_kept_kv=float(seq_lens[bi]),
                                    h_last=h_last[loc_r : loc_r + 1, -1:, :].detach().contiguous(),
                                    payload=kv_p,
                                    aux={"prompt_ids": pids_list[bi]},
                                ),
                            )
                        )
                    del done_cache
                    active = [active[p] for p in keep_pos]
            finally:
                if callable(cleanup_suf):
                    cleanup_suf()

        return out_slots

    def prefill_batch_fn(self, items: Sequence[Any]) -> list[PrefilledSlot]:
        """Batched white-box prefill with automatic OOM sub-batch halving and optional hetero-Seg0 stacking."""
        if not items:
            return []
        parsed = [
            (idx, item, *_extract_prompt_ids_and_boundaries(item, self.boundaries_fn))
            for idx, item in enumerate(items)
        ]
        results: list[PrefilledSlot | None] = [None] * len(items)

        if self.allow_hetero_seg0:
            hetero_groups: dict[tuple[Any, ...], list[tuple[int, Any, list[int], tuple[tuple[str, int], ...], Any]]] = {}
            exact_groups: dict[tuple[Any, ...], list[tuple[int, Any, list[int], tuple[tuple[str, int], ...], Any]]] = {}
            for entry in parsed:
                _, item, pids, bnds, _ = entry
                if len(bnds) == 1:
                    hetero_groups.setdefault((bnds[0][0],), []).append(entry)
                else:
                    seg0_k = self.hook.prefix_cache_key(item, bnds[0][0], pids, bnds[0][1]) if bnds else None
                    exact_groups.setdefault((bnds, seg0_k), []).append(entry)
            for grp in hetero_groups.values():
                for orig_i, slot in self._run_hetero_seg0_group(grp):
                    results[orig_i] = slot
            for grp in exact_groups.values():
                for orig_i, slot in self._run_group_adaptive(grp):
                    results[orig_i] = slot
            return [r for r in results if r is not None]

        # Group items by exact `(boundaries, seg0_prefix_key)` so every group runs zero-padded together!
        groups: dict[tuple[Any, ...], list[tuple[int, Any, list[int], tuple[tuple[str, int], ...], Any]]] = {}
        for entry in parsed:
            _, item, pids, bnds, _ = entry
            seg0_k = (
                self.hook.prefix_cache_key(item, bnds[0][0], pids, bnds[0][1])
                if bnds
                else None
            )
            gkey = (bnds, seg0_k)
            groups.setdefault(gkey, []).append(entry)

        for grp in groups.values():
            for orig_i, slot in self._run_group_adaptive(grp):
                results[orig_i] = slot
        return [r for r in results if r is not None]

    def __call__(self, item: Any) -> PrefilledSlot:
        """Single-item prefill (also exposes `.prefill_batch_fn` for `Celeris.generate`)."""
        return self.prefill_batch_fn([item])[0]

    def prefix_cache_stats(self) -> dict[str, Any]:
        return self._prefix_cache.stats()

    def reset_cache(self) -> None:
        self._prefix_cache.clear()
        gc.collect()

    def close(self) -> None:
        self.reset_cache()

    def __enter__(self) -> "SegmentedPrefillRunner":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


__all__ = [
    "SegmentContext",
    "SegmentedItem",
    "SegmentedPrefillRunner",
    "SpanBoundaryHook",
]
