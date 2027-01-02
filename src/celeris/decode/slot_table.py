"""Active decode slot table, step cursor rollback, and zero-alloc `ReusableStepLease` (`celeris.decode.slot_table`)."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import inspect
from typing import TYPE_CHECKING, Any, Callable, Protocol

from celeris.backends.standard import StandardCacheBackend
from celeris.kv_utils import has_recurrent_layers
from celeris.memory import GlobalMemoryArena, get_memory_arena
from celeris.paged_radix import (
    HybridPagedRecurrentBackend,
    HybridPagedRecurrentCache,
    PagedRadixBackend,
    PagedRadixCache,
    PureRecurrentStaticBackend,
    PureRecurrentStaticCache,
)
from celeris.runtime_hooks import clear_cuda
from celeris.state_tree import BatchedCacheSlice

if TYPE_CHECKING:
    from celeris.capacity.pool_controller import PoolCapacityController
    from celeris.decode.async_flush import AsyncTokenFlusher


@dataclass
class PrefilledSlot:
    """Single-item `B=1` prefilled slot ready to enter `ContinuousBatchDecoder`."""

    item: Any
    item_key: Any
    h_last: Any  # Tensor [1, 1, D_model]
    prompt_len: int
    prompt_kept_kv: float = 0.0
    payload: Any = None
    rng_seed: int | None = None
    max_new_tokens: int | None = None
    aux: dict[str, Any] = field(default_factory=dict)


@dataclass
class FinishedSlot:
    """Completed decode stream emitted immediately by `ContinuousBatchDecoder`."""

    item: Any
    item_key: Any
    gen_ids: list[int]
    hit_cap: bool
    prompt_len: int
    prompt_kept_kv: float
    peak_kv: float
    aux: dict[str, Any] = field(default_factory=dict)


class DecodeHook(Protocol):
    """Optional lifecycle hooks (e.g. rolling KV compaction, rollback snapshots, or telemetry)."""

    def can_refill(self) -> bool: ...
    def on_splice(self, new_slots: list[PrefilledSlot], *, cur_tail: int, cache: Any = None) -> None: ...
    def on_evict(self, evicted_slots: list[FinishedSlot]) -> None: ...
    def on_shrink(self, keep_idx: Any) -> None: ...
    def on_reset(self) -> None: ...
    def on_before_step(self, cur_pos: Any) -> None: ...
    def on_after_step(self, *, cache: Any, active_t: Any, cur_pos: Any, tail_real_lens: Any) -> tuple[Any, Any]: ...
    def on_step_abort(self) -> None: ...


def _hook_accepts_kwarg(fn: Any, kwarg_name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for p in sig.parameters.values():
        if p.kind == inspect.Parameter.VAR_KEYWORD or p.name == kwarg_name:
            return True
    return False


def _call_hook_on_splice(
    step_hook: Any | None,
    new_slots: list[PrefilledSlot],
    *,
    cur_tail: int,
    cache: Any,
    backend: Any,
) -> None:
    if step_hook is None or not hasattr(step_hook, "on_splice"):
        return
    fn = step_hook.on_splice
    prev_susp = getattr(backend, "_hooks_suspended", False)
    if hasattr(backend, "_hooks_suspended"):
        backend._hooks_suspended = True
    try:
        if _hook_accepts_kwarg(fn, "cache"):
            fn(new_slots, cur_tail=cur_tail, cache=cache)
        else:
            fn(new_slots, cur_tail=cur_tail)
    finally:
        if hasattr(backend, "_hooks_suspended"):
            backend._hooks_suspended = prev_susp


def _call_hook_on_evict(
    step_hook: Any | None,
    evicted_slots: list[FinishedSlot],
    *,
    backend: Any,
) -> None:
    if not evicted_slots or step_hook is None or not hasattr(step_hook, "on_evict"):
        return
    prev_susp = getattr(backend, "_hooks_suspended", False)
    if hasattr(backend, "_hooks_suspended"):
        backend._hooks_suspended = True
    try:
        step_hook.on_evict(evicted_slots)
    finally:
        if hasattr(backend, "_hooks_suspended"):
            backend._hooks_suspended = prev_susp


def extract_item_max_new_tokens(slot_or_item: Any, default_cap: int) -> int:
    """Resolve effective per-slot `max_new_tokens` without requiring opt-in flags."""
    cand: Any = None
    if isinstance(slot_or_item, PrefilledSlot):
        cand = slot_or_item.max_new_tokens
        if cand is None and isinstance(slot_or_item.aux, dict):
            cand = slot_or_item.aux.get("max_new_tokens")
        if cand is None:
            raw = slot_or_item.item
            if isinstance(raw, tuple) and len(raw) >= 3 and isinstance(raw[2], dict):
                cand = raw[2].get("max_new_tokens")
            elif isinstance(raw, dict):
                cand = raw.get("max_new_tokens")
            else:
                cand = getattr(raw, "max_new_tokens", None)
    elif isinstance(slot_or_item, tuple) and len(slot_or_item) >= 3 and isinstance(slot_or_item[2], dict):
        cand = slot_or_item[2].get("max_new_tokens")
    elif isinstance(slot_or_item, dict):
        cand = slot_or_item.get("max_new_tokens")
    else:
        cand = getattr(slot_or_item, "max_new_tokens", None)
    if cand is not None:
        try:
            v = int(cand)
            if v > 0:
                return v
        except (TypeError, ValueError):
            pass
    return max(1, int(default_cap))


def extract_item_prefill_group(item: Any) -> Any:
    """Extract optional `prefill_group` clustering key so `prefill_batch_fn` gets homogeneous groups."""
    if isinstance(item, tuple) and len(item) >= 3 and isinstance(item[2], Mapping):
        return item[2].get("prefill_group")
    if isinstance(item, Mapping):
        return item.get("prefill_group")
    return getattr(item, "prefill_group", None)


def extract_item_coupled_group(item: Any) -> Any:
    """Extract optional `coupled_group` atomic co-location key (e.g. CAD `(sys, nosys)` or CFG pairs).

    Items sharing a non-None `coupled_group` key are guaranteed to stay contiguous under sorting,
    admit all-or-nothing into the same decode batch, commit atomically without partial-group
    splices, stay co-located until all members finish, and preempt/rollback together on OOM.
    """
    if isinstance(item, PrefilledSlot):
        if isinstance(item.aux, dict) and item.aux.get("coupled_group") is not None:
            return item.aux.get("coupled_group")
        return extract_item_coupled_group(item.item)
    if isinstance(item, tuple) and len(item) >= 3 and isinstance(item[2], Mapping):
        return item[2].get("coupled_group")
    if isinstance(item, Mapping):
        return item.get("coupled_group")
    return getattr(item, "coupled_group", None)


def order_items_preserving_coupled_groups(
    items: list[Any],
    *,
    sort_key: Callable[[Any], Any] | None = None,
) -> list[Any]:
    """Consolidate and optionally sort items while keeping every `coupled_group` strictly contiguous.

    - Zero overhead fast path when no item declares `coupled_group`.
    - When `coupled_group` is present: members sharing the same hashable key are grouped into a
      single atomic unit preserving their original relative member order (even if interleaved in
      the input). When `sort_key` is provided, atomic units are sorted by `min(sort_key(m))` so
      descending length-sort orders groups by their longest member without splitting pairs.
    """
    if not items:
        return list(items)
    cgs = [extract_item_coupled_group(it) for it in items]
    if all(g is None for g in cgs):
        return sorted(items, key=sort_key) if (sort_key is not None and len(items) > 1) else list(items)

    units: list[list[Any]] = []
    group_pos: dict[Any, int] = {}
    for it, cg in zip(items, cgs):
        if cg is None:
            units.append([it])
            continue
        try:
            pos = group_pos.get(cg)
        except TypeError as exc:
            raise TypeError(f"`coupled_group` key must be hashable; got {type(cg).__name__}: {cg!r}") from exc
        if pos is None:
            group_pos[cg] = len(units)
            units.append([it])
        else:
            units[pos].append(it)

    if sort_key is not None and len(units) > 1:
        units.sort(key=lambda u: min(sort_key(m) for m in u))
    return [m for u in units for m in u]


@dataclass(slots=True)
class StepCursorSnapshot:
    """Immutable pre-step cursor snapshot for deterministic OOM / KV-exhausted rollback."""

    done_gpu: Any
    cnt_gpu: Any
    cap_gpu: Any
    buf_len: int
    u_chunk: Any
    u_pos: int
    step_counter: int


class ReusableStepLease:
    """Pre-allocated single-step RAII lease (zero per-token object or closure allocations)."""

    __slots__ = (
        "_backend",
        "_cache",
        "_snapshot",
        "_has_rec_snap",
        "_reserved_bytes",
        "_arena",
        "_active",
        "rollback",
    )

    def __init__(self, backend: Any, *, arena: GlobalMemoryArena | None = None) -> None:
        self._backend = backend
        self._cache: Any = None
        self._snapshot: Any = None
        self._has_rec_snap: bool = False
        self._reserved_bytes: int = 0
        self._arena: GlobalMemoryArena = arena if arena is not None else get_memory_arena()
        self._active: bool = False

        def _rollback() -> None:
            if self._active and self._cache is not None and self._snapshot is not None:
                self._backend.rollback_step(self._cache, self._snapshot)

        _rollback._celeris_has_rec_snap = False  # type: ignore[attr-defined]
        self.rollback = _rollback

    def acquire(
        self,
        cache: Any,
        snapshot: Any,
        *,
        has_rec_snap: bool = False,
        cpu_bytes: int = 0,
    ) -> "ReusableStepLease":
        self._cache = cache
        self._snapshot = snapshot
        self._has_rec_snap = bool(has_rec_snap)
        self.rollback._celeris_has_rec_snap = self._has_rec_snap  # type: ignore[attr-defined]
        self._reserved_bytes = (
            self._arena.reserve_transient(int(cpu_bytes)) if int(cpu_bytes) > 0 else 0
        )
        self._active = True
        return self

    def release(self) -> None:
        if not self._active and self._reserved_bytes == 0 and self._snapshot is None:
            return
        self._active = False
        self._snapshot = None
        self._cache = None
        self._has_rec_snap = False
        self.rollback._celeris_has_rec_snap = False  # type: ignore[attr-defined]
        if self._reserved_bytes > 0:
            self._arena.release_transient(self._reserved_bytes)
            self._reserved_bytes = 0

    def __enter__(self) -> "ReusableStepLease":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.release()


class ActiveSlotTable:
    """Single owner of all active-slot GPU tensors, CPU parallel arrays, and step token buffers."""

    def __init__(
        self,
        *,
        device: Any,
        pad_id: int,
        max_new_tokens: int,
        adapter: Any,
    ) -> None:
        self.device = device
        self.pad_id = int(pad_id)
        self.max_new_tokens = max(1, int(max_new_tokens))
        self.adapter = adapter

        # GPU state tensors (None when idle)
        self.h: Any | None = None
        self.cur_pos: Any | None = None
        self.rope_deltas: Any | None = None
        self.tail_real_lens: Any | None = None
        self.peak_kv: Any | None = None
        self.done_gpu: Any | None = None
        self.tok_counts_gpu: Any | None = None
        self.slot_max_toks_gpu: Any | None = None
        self.hit_cap_gpu: Any | None = None
        self.pad_t: Any | None = None
        self.u_chunk_gpu: Any | None = None
        self.u_chunk_pos: int = 0

        # Step token staging buffers
        self.step_tok_buf: list[tuple[Any, Any]] = []
        self.step_act_buf: list[Any] = []
        self.step_tok_buf_fwd_ran: int = 0
        self.pending_last_active_for_clean: list[int] | None = None
        self.peak_kv_dirty: bool = False

        # CPU parallel slot arrays
        self.meta: list[PrefilledSlot] = []
        self.tokens: list[list[int]] = []
        self.max_toks: list[int] = []
        self.gens: list[Any | None] = []
        self.spec_idx: list[Any | None] = []
        self.spec_cooldown: list[int] = []
        self.spec_miss_streak: list[int] = []
        self.clean_rec_len: list[int] = []
        self.done: list[bool] = []
        self.hit_cap: list[bool] = []
        self.peak_kv_cpu: list[float] = []
        self.orig_by_slot: dict[int, Any] = {}

    def __len__(self) -> int:
        return len(self.meta)

    @property
    def is_empty(self) -> bool:
        return not self.meta

    def active_tokens_total(self, staged_list: list[PrefilledSlot], *, rec_equiv_tokens: int) -> int:
        gen_res = min(self.max_new_tokens, 256)
        rec_eq = int(rec_equiv_tokens)
        return (
            sum(int(s.prompt_len) + gen_res + rec_eq for s in self.meta)
            + sum(int(s.prompt_len) + gen_res + rec_eq for s in staged_list)
        )

    def draw_uniform_col(self, torch: Any, *, temperature: float, check_every: int) -> Any | None:
        if temperature <= 0.0:
            return None
        if self.u_chunk_gpu is None or self.u_chunk_pos >= int(self.u_chunk_gpu.shape[1]):
            c_len = max(1, int(check_every))
            rows_u = [
                torch.rand((c_len,), device="cpu", dtype=torch.float32, generator=g)
                if g is not None
                else torch.rand((c_len,), device="cpu", dtype=torch.float32)
                for g in self.gens
            ]
            self.u_chunk_gpu = torch.stack(rows_u, dim=0).to(device=self.device)
            self.u_chunk_pos = 0
        col = self.u_chunk_gpu[:, self.u_chunk_pos : self.u_chunk_pos + 1]
        self.u_chunk_pos += 1
        return col

    def build_repetition_penalty_history(self, torch: Any) -> Any | None:
        """Vectorized single-transfer history tensor (zero per-slot H2D tensor allocations)."""
        cur_b = len(self.meta)
        max_hist = max((len(g) for g in self.tokens), default=0)
        pending_len = len(self.step_tok_buf)
        if max_hist + pending_len <= 0 or cur_b <= 0:
            return None
        parts: list[Any] = []
        if max_hist > 0:
            rows = [
                (g if len(g) == max_hist else (g + [-1] * (max_hist - len(g))))
                for g in self.tokens
            ]
            parts.append(torch.tensor(rows, dtype=torch.long, device=self.device))
        if pending_len > 0:
            toks_s = torch.stack([t for t, _ in self.step_tok_buf], dim=1)
            mask_s = torch.stack([m for _, m in self.step_tok_buf], dim=1)
            parts.append(torch.where(mask_s, toks_s, -1))
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)

    def clear_arrays(self) -> None:
        self.h = None
        self.cur_pos = None
        self.rope_deltas = None
        self.tail_real_lens = None
        self.peak_kv = None
        self.done_gpu = None
        self.tok_counts_gpu = None
        self.slot_max_toks_gpu = None
        self.hit_cap_gpu = None
        self.pad_t = None
        self.u_chunk_gpu = None
        self.u_chunk_pos = 0
        self.step_tok_buf.clear()
        self.step_act_buf.clear()
        self.step_tok_buf_fwd_ran = 0
        self.pending_last_active_for_clean = None
        self.peak_kv_dirty = False
        self.meta = []
        self.tokens = []
        self.max_toks = []
        self.gens = []
        self.spec_idx = []
        self.spec_cooldown = []
        self.spec_miss_streak = []
        self.clean_rec_len = []
        self.done = []
        self.hit_cap = []
        self.peak_kv_cpu = []

    def _select_keep_indices(self, torch: Any, keep_py: list[int], keep_idx: Any) -> None:
        self.h = self.h.index_select(0, keep_idx)
        self.cur_pos = self.cur_pos.index_select(0, keep_idx)
        self.rope_deltas = self.rope_deltas.index_select(0, keep_idx)
        self.tail_real_lens = self.tail_real_lens.index_select(0, keep_idx)
        self.peak_kv = self.peak_kv.index_select(0, keep_idx)
        self.done_gpu = self.done_gpu.index_select(0, keep_idx)
        self.tok_counts_gpu = self.tok_counts_gpu.index_select(0, keep_idx)
        self.slot_max_toks_gpu = self.slot_max_toks_gpu.index_select(0, keep_idx)
        self.hit_cap_gpu = self.hit_cap_gpu.index_select(0, keep_idx)
        self.pad_t = torch.full((len(keep_py),), self.pad_id, dtype=torch.long, device=self.device)
        if self.u_chunk_gpu is not None:
            self.u_chunk_gpu = self.u_chunk_gpu.index_select(0, keep_idx)
        self.meta = [self.meta[k] for k in keep_py]
        self.tokens = [self.tokens[k] for k in keep_py]
        self.max_toks = [self.max_toks[k] for k in keep_py]
        self.gens = [self.gens[k] for k in keep_py]
        self.spec_idx = [self.spec_idx[k] for k in keep_py]
        self.spec_cooldown = [self.spec_cooldown[k] for k in keep_py]
        self.spec_miss_streak = [self.spec_miss_streak[k] for k in keep_py]
        self.clean_rec_len = [self.clean_rec_len[k] for k in keep_py]
        self.done = [self.done[k] for k in keep_py]
        self.hit_cap = [self.hit_cap[k] for k in keep_py]
        self.peak_kv_cpu = [self.peak_kv_cpu[k] for k in keep_py]

    def snapshot_step_cursors(self, step_counter: int) -> StepCursorSnapshot:
        return StepCursorSnapshot(
            done_gpu=self.done_gpu,
            cnt_gpu=self.tok_counts_gpu,
            cap_gpu=self.hit_cap_gpu,
            buf_len=len(self.step_tok_buf),
            u_chunk=self.u_chunk_gpu,
            u_pos=self.u_chunk_pos,
            step_counter=int(step_counter),
        )

    def rollback_step_cursors(
        self,
        snap: StepCursorSnapshot,
        *,
        flusher: "AsyncTokenFlusher",
        step_spec_appended: list[int] | None = None,
        step_staged_async: bool = False,
        step_flushed_last_mask: list[int] | None = None,
    ) -> int:
        """Single unified cursor rollback replacing duplicated 28-line rollback blocks."""
        self.done_gpu = snap.done_gpu
        self.tok_counts_gpu = snap.cnt_gpu
        self.hit_cap_gpu = snap.cap_gpu
        if step_spec_appended is not None:
            for bi, n_sp in enumerate(step_spec_appended):
                if n_sp > 0 and len(self.tokens[bi]) >= n_sp:
                    del self.tokens[bi][-n_sp:]
        eff_mask = step_flushed_last_mask
        if step_staged_async and flusher.pending is not None:
            _, staged_mask = flusher.drain_async(self, block=True)
            if staged_mask is not None:
                eff_mask = staged_mask
        if eff_mask is not None:
            for bi, did_app in enumerate(eff_mask):
                if did_app and self.tokens[bi]:
                    self.tokens[bi].pop()
            self.done[:] = [bool(x) for x in snap.done_gpu.cpu().tolist()]
            self.hit_cap[:] = [bool(x) for x in snap.cap_gpu.cpu().tolist()]
        if len(self.step_tok_buf) > snap.buf_len:
            del self.step_tok_buf[snap.buf_len :]
        if len(self.step_act_buf) > snap.buf_len:
            del self.step_act_buf[snap.buf_len :]
        self.step_tok_buf_fwd_ran = min(self.step_tok_buf_fwd_ran, len(self.step_tok_buf))
        self.pending_last_active_for_clean = None
        self.u_chunk_pos = snap.u_pos if (self.u_chunk_gpu is snap.u_chunk) else 0
        return int(snap.step_counter)

    def splice(
        self,
        torch: Any,
        cache: Any | None,
        new_slots: list[PrefilledSlot],
        *,
        backend: Any,
        executor: Any,
        pool_ctl: "PoolCapacityController",
        flusher: "AsyncTokenFlusher",
        step_hook: Any | None,
        hybrid_prefix_cache: Any | None,
        auto_mt_prefix_cache: bool,
        flush_tail_on_refill: bool,
        max_tail_extra: int,
        temperature: float,
    ) -> Any:
        if not new_slots:
            return cache
        flusher.flush_sync(self, cache)
        splice_kw: dict[str, Any] = {
            "flush_tail": flush_tail_on_refill,
            "max_tail_extra": max_tail_extra,
        }
        if type(backend) is StandardCacheBackend and not any(
            isinstance(self.orig_by_slot.get(id(s)), PrefilledSlot) for s in new_slots
        ):
            splice_kw["consume_sources"] = True
        elif isinstance(backend, (HybridPagedRecurrentBackend, PureRecurrentStaticBackend)):
            rec_cap_req = executor.bucket_for(len(self.meta) + len(new_slots))
            if pool_ctl.hard_max_slots > 0:
                rec_cap_req = min(rec_cap_req, pool_ctl.hard_max_slots)
            splice_kw["min_rec_cap"] = rec_cap_req

        cache, cur_tail_before = backend.splice(cache, new_slots, **splice_kw)
        backend.bind(cache)
        _call_hook_on_splice(
            step_hook,
            new_slots,
            cur_tail=(0 if flush_tail_on_refill else cur_tail_before),
            cache=cache,
            backend=backend,
        )

        b_new = len(new_slots)
        h_new = torch.cat([s.h_last for s in new_slots], dim=0)
        pos_new = torch.tensor([int(s.prompt_len) for s in new_slots], dtype=torch.long, device=self.device)
        rdelta_new = torch.tensor(
            [self.adapter.extract_slot_rope_delta(s) for s in new_slots], dtype=torch.long, device=self.device
        )
        trl_new = torch.zeros((b_new,), dtype=torch.long, device=self.device)
        pk_new = torch.tensor([float(s.prompt_kept_kv) for s in new_slots], dtype=torch.float32, device=self.device)
        done_new = torch.zeros((b_new,), dtype=torch.bool, device=self.device)
        cnt_new = torch.zeros((b_new,), dtype=torch.long, device=self.device)
        slot_caps_py = [extract_item_max_new_tokens(s, self.max_new_tokens) for s in new_slots]
        max_toks_new = torch.tensor(slot_caps_py, dtype=torch.long, device=self.device)
        cap_new = torch.zeros((b_new,), dtype=torch.bool, device=self.device)

        if self.h is None:
            self.h = h_new
            self.cur_pos = pos_new
            self.rope_deltas = rdelta_new
            self.tail_real_lens = trl_new
            self.peak_kv = pk_new
            self.done_gpu = done_new
            self.tok_counts_gpu = cnt_new
            self.slot_max_toks_gpu = max_toks_new
            self.hit_cap_gpu = cap_new
        else:
            self.h = torch.cat([self.h, h_new], dim=0)
            self.cur_pos = torch.cat([self.cur_pos, pos_new], dim=0)
            self.rope_deltas = torch.cat([self.rope_deltas, rdelta_new], dim=0)
            if flush_tail_on_refill:
                self.tail_real_lens = torch.zeros((len(self.meta) + b_new,), dtype=torch.long, device=self.device)
            else:
                self.tail_real_lens = torch.cat([self.tail_real_lens, trl_new], dim=0)
            self.peak_kv = torch.cat([self.peak_kv, pk_new], dim=0)
            self.done_gpu = torch.cat([self.done_gpu, done_new], dim=0)
            self.tok_counts_gpu = torch.cat([self.tok_counts_gpu, cnt_new], dim=0)
            self.slot_max_toks_gpu = torch.cat([self.slot_max_toks_gpu, max_toks_new], dim=0)
            self.hit_cap_gpu = torch.cat([self.hit_cap_gpu, cap_new], dim=0)

        self.max_toks.extend(slot_caps_py)
        self.pad_t = torch.full((len(self.meta) + b_new,), self.pad_id, dtype=torch.long, device=self.device)

        new_gens: list[Any | None] = []
        for s in new_slots:
            if auto_mt_prefix_cache and hybrid_prefix_cache is not None and s.payload is not None:
                pids_s = s.aux.get("prompt_ids")
                if isinstance(pids_s, (list, tuple)) and len(pids_s) >= 256 and has_recurrent_layers(s.payload):
                    pk_t = tuple(int(x) for x in pids_s)
                    if pk_t not in hybrid_prefix_cache._entries:
                        raw_c = s.payload.slice_row() if isinstance(s.payload, BatchedCacheSlice) else s.payload
                        hybrid_prefix_cache.insert(pk_t, raw_c)
            if self.orig_by_slot.get(id(s)) is not s:
                s.payload = None
                s.h_last = None
            self.meta.append(s)
            self.tokens.append([])
            self.spec_idx.append(None)
            self.spec_cooldown.append(0)
            self.spec_miss_streak.append(0)
            self.clean_rec_len.append(int(s.prompt_len))
            self.done.append(False)
            self.hit_cap.append(False)
            self.peak_kv_cpu.append(round(float(s.prompt_kept_kv), 2))
            if temperature > 0.0 and s.rng_seed is not None:
                g = torch.Generator(device="cpu")
                g.manual_seed(int(s.rng_seed))
                self.gens.append(g)
                new_gens.append(g)
            else:
                self.gens.append(None)
                new_gens.append(None)

        if temperature > 0.0 and self.u_chunk_gpu is not None:
            rem = int(self.u_chunk_gpu.shape[1]) - self.u_chunk_pos
            if rem > 0:
                add_u = torch.stack(
                    [
                        torch.rand((rem,), device="cpu", dtype=torch.float32, generator=g)
                        if g is not None
                        else torch.rand((rem,), device="cpu", dtype=torch.float32)
                        for g in new_gens
                    ],
                    dim=0,
                ).to(device=self.device)
                self.u_chunk_gpu = torch.cat([self.u_chunk_gpu[:, self.u_chunk_pos :], add_u], dim=0)
                self.u_chunk_pos = 0
            else:
                self.u_chunk_gpu = None
                self.u_chunk_pos = 0
        if getattr(backend, "_attn_intervention", None) is not None:
            backend._active_items_ref = [s.item for s in self.meta]
        return cache

    def release_staged_slots(self, backend: Any, slots: list[PrefilledSlot] | None) -> None:
        if not slots or not isinstance(backend, PagedRadixBackend):
            return
        pool = getattr(backend, "block_pool", None)
        if pool is None:
            return
        for s in slots:
            if self.orig_by_slot.get(id(s)) is s:
                continue
            p = s.payload
            if isinstance(p, tuple) and len(p) == 2 and isinstance(p[0], list):
                pool.release(p[0])
                s.payload = None

    def group_evictable_mask(self) -> list[bool]:
        """Return per-slot eviction readiness: a `coupled_group` is evictable only when ALL siblings are done."""
        n = len(self.meta)
        if n == 0:
            return []
        cgs = [extract_item_coupled_group(s) for s in self.meta]
        if all(g is None for g in cgs):
            return list(self.done)
        group_all_done: dict[Any, bool] = {}
        for idx_s, cg in enumerate(cgs):
            if cg is not None:
                group_all_done[cg] = group_all_done.get(cg, True) and bool(self.done[idx_s])
        return [
            bool(self.done[idx_s]) if cg is None else bool(group_all_done[cg])
            for idx_s, cg in enumerate(cgs)
        ]

    def evict_finished(
        self,
        torch: Any,
        cache: Any | None,
        *,
        backend: Any,
        executor: Any,
        flusher: "AsyncTokenFlusher",
        step_hook: Any | None,
        hybrid_prefix_cache: Any | None,
        auto_mt_prefix_cache: bool,
        paged_cpu_peak_kv: bool,
        keep_executor_open: bool,
        has_pending_fn: Callable[[], bool],
        on_slot_finished: Callable[[FinishedSlot], None],
        on_evicted_hb: Callable[[int, int], None],
    ) -> tuple[Any | None, int]:
        flusher.flush_sync(self, cache)
        if not self.meta or not any(self.done):
            return cache, 0
        evictable = self.group_evictable_mask()
        if not any(evictable):
            return cache, 0
        if self.peak_kv_dirty and (not paged_cpu_peak_kv) and self.peak_kv is not None:
            self.peak_kv_cpu[:] = [round(float(x), 2) for x in self.peak_kv.cpu().tolist()]
            self.peak_kv_dirty = False
        elif paged_cpu_peak_kv and isinstance(cache, (PagedRadixCache, PureRecurrentStaticCache)):
            for bi, sl_v in enumerate(cache.seq_lens):
                if bi < len(self.peak_kv_cpu) and float(sl_v) > self.peak_kv_cpu[bi]:
                    self.peak_kv_cpu[bi] = round(float(sl_v), 2)

        keep_py: list[int] = []
        evicted_finished: list[FinishedSlot] = []
        evicted = 0
        pre_evict_bs = len(self.meta)
        for idx_s, is_ev in enumerate(evictable):
            if is_ev:
                s = self.meta[idx_s]
                if (
                    auto_mt_prefix_cache
                    and hybrid_prefix_cache is not None
                    and isinstance(cache, (HybridPagedRecurrentCache, PureRecurrentStaticCache))
                ):
                    clen = int(self.clean_rec_len[idx_s])
                    pids_s = s.aux.get("prompt_ids")
                    if (
                        clen >= 256
                        and isinstance(pids_s, (list, tuple))
                        and clen > len(pids_s)
                        and idx_s < len(cache.seq_lens)
                        and int(cache.seq_lens[idx_s]) == clen
                    ):
                        full_toks = (list(pids_s) + list(self.tokens[idx_s]))[:clen]
                        if len(full_toks) == clen:
                            try:
                                slot_c = cache.extract_slot_cache(idx_s, target_device="cpu")
                                hybrid_prefix_cache.insert(full_toks, slot_c)
                            except Exception:
                                pass
                fin = FinishedSlot(
                    item=s.item,
                    item_key=s.item_key,
                    gen_ids=self.tokens[idx_s],
                    hit_cap=self.hit_cap[idx_s],
                    prompt_len=s.prompt_len,
                    prompt_kept_kv=s.prompt_kept_kv,
                    peak_kv=self.peak_kv_cpu[idx_s],
                    aux=dict(s.aux),
                )
                self.orig_by_slot.pop(id(s), None)
                evicted += 1
                evicted_finished.append(fin)
                on_slot_finished(fin)
            else:
                keep_py.append(idx_s)

        if evicted > 0:
            on_evicted_hb(pre_evict_bs, evicted)
            _call_hook_on_evict(step_hook, evicted_finished, backend=backend)

        if not keep_py:
            self.clear_arrays()
            if isinstance(cache, (PagedRadixCache, PureRecurrentStaticCache)) and (
                keep_executor_open or has_pending_fn()
            ):
                if isinstance(cache, (HybridPagedRecurrentCache, PureRecurrentStaticCache)):
                    cache.reset_empty(shrink_if_low_vram=True)
                else:
                    cache.reset_empty()
            else:
                if isinstance(cache, (PagedRadixCache, PureRecurrentStaticCache)):
                    cache.release_all()
                cache = None
                if not keep_executor_open:
                    executor.invalidate()
                    backend.clear()
            if step_hook is not None and hasattr(step_hook, "on_reset"):
                step_hook.on_reset()
            return cache, evicted

        keep_idx = torch.tensor(keep_py, dtype=torch.long, device=self.device)
        cache = backend.shrink(cache, keep_idx)
        if step_hook is not None and hasattr(step_hook, "on_shrink"):
            step_hook.on_shrink(keep_idx)
        self._select_keep_indices(torch, keep_py, keep_idx)
        if getattr(backend, "_attn_intervention", None) is not None:
            backend._active_items_ref = [s.item for s in self.meta]
        return cache, evicted

    def soft_preempt(
        self,
        torch: Any,
        target_keep: int,
        cache: Any | None,
        *,
        backend: Any,
        queue: Any,
        step_hook: Any | None,
        paged_cpu_peak_kv: bool,
        on_slot_finished: Callable[[FinishedSlot], None],
        phase: str,
        reason_tag: str = "",
        clear_vram: bool = True,
        on_clear_cuda: Any = None,
    ) -> tuple[Any | None, bool]:
        evictable = self.group_evictable_mask()
        unfinished_idx = [bi for bi, is_ev in enumerate(evictable) if not is_ev]
        if cache is None or target_keep < 1 or target_keep >= len(unfinished_idx):
            return cache, False

        # Group unfinished slots into atomic units so a `coupled_group` is NEVER split on preemption.
        units: list[list[int]] = []
        cg_pos: dict[Any, int] = {}
        for bi in unfinished_idx:
            cg = extract_item_coupled_group(self.meta[bi])
            if cg is None:
                units.append([bi])
            else:
                pos = cg_pos.get(cg)
                if pos is None:
                    cg_pos[cg] = len(units)
                    units.append([bi])
                else:
                    units[pos].append(bi)
        if len(units) <= 1:
            return cache, False

        ranked_units = sorted(
            units,
            key=lambda u: (-max(len(self.tokens[bi]) for bi in u), min(u)),
        )
        keep_units: list[list[int]] = []
        preempt_units: list[list[int]] = []
        kept_slots = 0
        for u in ranked_units:
            if not keep_units or (kept_slots + len(u) <= target_keep):
                keep_units.append(u)
                kept_slots += len(u)
            else:
                preempt_units.append(u)
        if not preempt_units:
            return cache, False

        keep_py = sorted(bi for u in keep_units for bi in u)
        # Keep members of each preempted coupled_group contiguous & in member order on requeue.
        preempt_units_ord = sorted(preempt_units, key=lambda u: min(u))
        preempt_py = [bi for u in preempt_units_ord for bi in sorted(u)]
        keep_idx = torch.tensor(keep_py, dtype=torch.long, device=self.device)
        pk_cpu: list[float] | None = None
        if any(evictable):
            if paged_cpu_peak_kv and isinstance(cache, (PagedRadixCache, PureRecurrentStaticCache)):
                pk_cpu = [
                    max(self.peak_kv_cpu[i], float(cache.seq_lens[i]) if i < len(cache.seq_lens) else 0.0)
                    for i in range(len(self.meta))
                ]
            elif self.peak_kv is not None:
                pk_cpu = self.peak_kv.cpu().tolist()

        cache = backend.shrink(cache, keep_idx)

        evicted_finished: list[FinishedSlot] = []
        if pk_cpu is not None:
            for idx_s, is_ev in enumerate(evictable):
                if is_ev:
                    s = self.meta[idx_s]
                    fin = FinishedSlot(
                        item=s.item,
                        item_key=s.item_key,
                        gen_ids=self.tokens[idx_s],
                        hit_cap=self.hit_cap[idx_s],
                        prompt_len=s.prompt_len,
                        prompt_kept_kv=s.prompt_kept_kv,
                        peak_kv=round(float(pk_cpu[idx_s]), 2),
                        aux=dict(s.aux),
                    )
                    self.orig_by_slot.pop(id(s), None)
                    evicted_finished.append(fin)
                    on_slot_finished(fin)
        if evicted_finished:
            _call_hook_on_evict(step_hook, evicted_finished, backend=backend)
        if step_hook is not None and hasattr(step_hook, "on_shrink"):
            step_hook.on_shrink(keep_idx)

        for pi in reversed(preempt_py):
            s_p = self.meta[pi]
            queue.appendleft(self.orig_by_slot.pop(id(s_p), s_p.item))
        preserved_toks = sum(len(self.tokens[k]) for k in keep_py)
        self._select_keep_indices(torch, keep_py, keep_idx)
        if getattr(backend, "_attn_intervention", None) is not None:
            backend._active_items_ref = [s.item for s in self.meta]
        if clear_vram:
            clear_cuda(self.device, on_clear=on_clear_cuda)
        print(
            f"  [{phase}] [CB soft-preempt{reason_tag}] shed {len(preempt_py)} shortest slots -> "
            f"continuing B={len(keep_py)} in-flight (preserved {preserved_toks} decode tokens)",
            flush=True,
        )
        return cache, True

    def reset_for_oom(
        self,
        cache: Any | None,
        *,
        backend: Any,
        queue: Any,
        executor: Any,
        flusher: "AsyncTokenFlusher",
        pool_ctl: "PoolCapacityController",
        ctl: Any,
        n_done: int,
        phase: str,
        step_hook: Any | None,
        paged_cpu_peak_kv: bool,
        on_slot_finished: Callable[[FinishedSlot], None],
        extra_staged: list[PrefilledSlot] | None = None,
        on_clear_cuda: Any = None,
        shrink_pool: bool = True,
    ) -> None:
        """Flush finished slots, requeue unfinished/staged items, clear arrays & async flusher state."""
        flusher.flush_sync(self, cache)
        evictable = self.group_evictable_mask() if self.meta else []
        evicted_finished: list[FinishedSlot] = []
        if self.meta and any(evictable) and (self.peak_kv is not None or paged_cpu_peak_kv):
            if self.peak_kv_dirty and (not paged_cpu_peak_kv) and self.peak_kv is not None:
                self.peak_kv_cpu[:] = [round(float(x), 2) for x in self.peak_kv.cpu().tolist()]
                self.peak_kv_dirty = False
            elif paged_cpu_peak_kv and isinstance(cache, (PagedRadixCache, PureRecurrentStaticCache)):
                for bi, sl_v in enumerate(cache.seq_lens):
                    if bi < len(self.peak_kv_cpu) and float(sl_v) > self.peak_kv_cpu[bi]:
                        self.peak_kv_cpu[bi] = round(float(sl_v), 2)
            for idx_s, is_ev in enumerate(evictable):
                if is_ev:
                    s = self.meta[idx_s]
                    fin = FinishedSlot(
                        item=s.item,
                        item_key=s.item_key,
                        gen_ids=self.tokens[idx_s],
                        hit_cap=self.hit_cap[idx_s],
                        prompt_len=s.prompt_len,
                        prompt_kept_kv=s.prompt_kept_kv,
                        peak_kv=self.peak_kv_cpu[idx_s],
                        aux=dict(s.aux),
                    )
                    self.orig_by_slot.pop(id(s), None)
                    evicted_finished.append(fin)
                    on_slot_finished(fin)
        if evicted_finished:
            _call_hook_on_evict(step_hook, evicted_finished, backend=backend)
        if extra_staged:
            self.release_staged_slots(backend, extra_staged)
            for s in reversed(extra_staged):
                queue.appendleft(self.orig_by_slot.pop(id(s), s.item))
        for s, is_ev in reversed(list(zip(self.meta, evictable))):
            if not is_ev:
                queue.appendleft(self.orig_by_slot.pop(id(s), s.item))
        if isinstance(cache, (PagedRadixCache, PureRecurrentStaticCache)):
            cache.release_all()
        self.clear_arrays()
        # Explicitly clear async flush state (eliminates the old `nonlocal` bug!)
        flusher.reset()
        executor.invalidate()
        if step_hook is not None and hasattr(step_hook, "on_reset"):
            step_hook.on_reset()
        if hasattr(backend, "_active_items_ref"):
            backend._active_items_ref = ()
        backend.clear()
        if shrink_pool:
            pool_ctl.shrink_rec_slots(active_count=0, ctl=ctl, n_done=n_done, phase=phase)
        clear_cuda(self.device, on_clear=on_clear_cuda)


__all__ = [
    "ActiveSlotTable",
    "DecodeHook",
    "FinishedSlot",
    "PrefilledSlot",
    "ReusableStepLease",
    "StepCursorSnapshot",
    "extract_item_coupled_group",
    "extract_item_max_new_tokens",
    "extract_item_prefill_group",
    "order_items_preserving_coupled_groups",
]
