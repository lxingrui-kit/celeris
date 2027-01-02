"""Async D2H token flusher & background `on_finish` FIFO worker (`celeris.decode.async_flush`)."""
from __future__ import annotations

from collections import deque
import os
import queue as _queue_mod
import threading
import time
from typing import TYPE_CHECKING, Any, Callable

from celeris.decode.slot_table import order_items_preserving_coupled_groups
from celeris.paged_radix import PagedRadixCache, PureRecurrentStaticCache

if TYPE_CHECKING:
    from celeris.decode.slot_table import ActiveSlotTable, FinishedSlot


class AsyncTokenFlusher:
    """Zero-bubble non-blocking GPU->pinned-CPU token D2H flusher with coalesced TPS telemetry."""

    def __init__(
        self,
        torch: Any,
        *,
        device: Any,
        paged_cpu_peak_kv: bool,
        auto_mt_prefix_cache: bool,
    ) -> None:
        self._torch = torch
        self.device = device
        self.paged_cpu_peak_kv = bool(paged_cpu_peak_kv)
        self.auto_mt_prefix_cache = bool(auto_mt_prefix_cache)
        self.is_cuda_async: bool = bool(
            getattr(device, "type", str(device)).lower().startswith("cuda")
            and torch.cuda.is_available()
            and os.environ.get("CELERIS_DISABLE_ASYNC_FLUSH", "0").strip() != "1"
        )
        self._pin_flush_buf: Any | None = None
        self._flush_event: Any | None = torch.cuda.Event() if self.is_cuda_async else None
        self.pending: dict[str, Any] | None = None
        self.just_flushed_window: bool = False
        self.async_flush_count: int = 0

        self.tps_last_ts: float = time.monotonic()
        self.tps_tok_accum: int = 0
        self.total_gen_tokens: int = 0
        self.recent_tps: float = 0.0

    def reset(self) -> None:
        """Deterministically clear pending async flush state (e.g. on OOM reset)."""
        self.pending = None
        self.just_flushed_window = False

    def close(self) -> None:
        self.pending = None
        self.just_flushed_window = False
        self._pin_flush_buf = None
        self._flush_event = None

    def _pack_step_tokens_gpu(
        self,
        slots: "ActiveSlotTable",
        cache: Any | None,
    ) -> tuple[Any, int, int, bool, bool, int, list[int] | None]:
        torch = self._torch
        n_st = len(slots.step_tok_buf)
        n_fwd = min(n_st, int(slots.step_tok_buf_fwd_ran))
        has_act_track = self.auto_mt_prefix_cache and len(slots.step_act_buf) == n_st
        toks_t = torch.stack([t for t, _ in slots.step_tok_buf], dim=0)
        mask_t = torch.stack([m for _, m in slots.step_tok_buf], dim=0).to(dtype=torch.long)
        pack_parts = [
            toks_t,
            mask_t,
            slots.done_gpu.to(dtype=torch.long).unsqueeze(0),
            slots.hit_cap_gpu.to(dtype=torch.long).unsqueeze(0),
        ]
        has_pk = (not self.paged_cpu_peak_kv) and (slots.peak_kv is not None)
        if has_pk:
            pack_parts.append(torch.round(slots.peak_kv * 100.0).to(dtype=torch.long).unsqueeze(0))
        if has_act_track:
            pack_parts.append(torch.stack(slots.step_act_buf, dim=0).to(dtype=torch.long))
        packed_gpu = torch.cat(pack_parts, dim=0)
        seq_lens_snap = (
            list(cache.seq_lens)
            if (self.paged_cpu_peak_kv and isinstance(cache, (PagedRadixCache, PureRecurrentStaticCache)))
            else None
        )
        return packed_gpu, n_st, n_fwd, has_pk, has_act_track, len(slots.meta), seq_lens_snap

    def _apply_packed_flush(
        self,
        slots: "ActiveSlotTable",
        packed: list[list[int]],
        *,
        n_st: int,
        n_fwd: int,
        has_pk: bool,
        has_act_track: bool,
        cur_b_f: int,
        seq_lens_cpu: list[int] | None,
    ) -> list[int]:
        toks_mat = packed[:n_st]
        mask_mat = packed[n_st : 2 * n_st]
        done_cpu = packed[2 * n_st]
        cap_cpu = packed[2 * n_st + 1]
        row_off = 2 * n_st + 2
        pk100_cpu = packed[row_off] if has_pk else None
        if has_pk:
            row_off += 1
        act_mat = packed[row_off : row_off + n_st] if has_act_track else None
        gen_added = 0
        for row_t, row_m in zip(toks_mat, mask_mat):
            for bi in range(cur_b_f):
                if row_m[bi]:
                    slots.tokens[bi].append(int(row_t[bi]))
                    gen_added += 1
        if act_mat is not None:
            for r_i in range(n_fwd):
                a_row = act_mat[r_i]
                for bi in range(cur_b_f):
                    if slots.clean_rec_len[bi] >= 0:
                        if a_row[bi]:
                            slots.clean_rec_len[bi] += 1
                        else:
                            slots.clean_rec_len[bi] = -1
            if n_fwd < n_st:
                slots.pending_last_active_for_clean = [int(x) for x in act_mat[-1]]
            else:
                slots.pending_last_active_for_clean = None
        else:
            slots.pending_last_active_for_clean = None
        if gen_added > 0:
            self.total_gen_tokens += gen_added
            self.tps_tok_accum += gen_added
            now_t = time.monotonic()
            dt_t = now_t - self.tps_last_ts
            if dt_t >= 0.20:
                self.recent_tps = float(self.tps_tok_accum) / dt_t
                self.tps_tok_accum = 0
                self.tps_last_ts = now_t
        for bi in range(cur_b_f):
            slots.done[bi] = bool(done_cpu[bi])
            slots.hit_cap[bi] = bool(cap_cpu[bi])
            if pk100_cpu is not None:
                slots.peak_kv_cpu[bi] = round(float(pk100_cpu[bi]) / 100.0, 2)
            elif seq_lens_cpu is not None and bi < len(seq_lens_cpu):
                sl_v = float(seq_lens_cpu[bi])
                if sl_v > slots.peak_kv_cpu[bi]:
                    slots.peak_kv_cpu[bi] = round(sl_v, 2)
        if has_pk or self.paged_cpu_peak_kv:
            slots.peak_kv_dirty = False
        return mask_mat[-1]

    def drain_async(
        self,
        slots: "ActiveSlotTable",
        *,
        block: bool = True,
    ) -> tuple[bool, list[int] | None]:
        """Consume an in-flight async D2H token flush; returns `(drained, last_mask)`."""
        pf = self.pending
        if pf is None:
            return False, None
        ev = pf["event"]
        if (not block) and (not ev.query()):
            return False, None
        ev.synchronize()
        packed = pf["buf"].tolist()
        self.pending = None
        last_mask = self._apply_packed_flush(
            slots,
            packed,
            n_st=int(pf["n_st"]),
            n_fwd=int(pf["n_fwd"]),
            has_pk=bool(pf["has_pk"]),
            has_act_track=bool(pf["has_act_track"]),
            cur_b_f=int(pf["cur_b"]),
            seq_lens_cpu=pf["seq_lens_snap"],
        )
        return True, last_mask

    def stage_async(
        self,
        slots: "ActiveSlotTable",
        cache: Any | None,
        *,
        step_counter: int,
        lookahead: int,
    ) -> bool:
        """Stage non-blocking GPU->pinned-CPU token D2H so the GPU queue never drains at window boundaries."""
        if (
            (not self.is_cuda_async)
            or self._flush_event is None
            or not slots.step_tok_buf
            or not slots.meta
            or slots.done_gpu is None
            or slots.hit_cap_gpu is None
        ):
            return False
        if self.pending is not None:
            self.drain_async(slots, block=True)
        packed_gpu, n_st, n_fwd, has_pk, has_act_track, cur_b_f, seq_lens_snap = self._pack_step_tokens_gpu(
            slots, cache
        )
        rows = int(packed_gpu.shape[0])
        if (
            self._pin_flush_buf is None
            or int(self._pin_flush_buf.shape[0]) < rows
            or int(self._pin_flush_buf.shape[1]) < cur_b_f
        ):
            new_r = max(rows, 72, int(self._pin_flush_buf.shape[0]) if self._pin_flush_buf is not None else 0)
            new_c = max(cur_b_f, 32, int(self._pin_flush_buf.shape[1]) if self._pin_flush_buf is not None else 0)
            self._pin_flush_buf = self._torch.empty((new_r, new_c), dtype=self._torch.long, pin_memory=True)
        dst_slice = self._pin_flush_buf[:rows, :cur_b_f]
        dst_slice.copy_(packed_gpu, non_blocking=True)
        self._flush_event.record()
        slots.step_tok_buf.clear()
        slots.step_act_buf.clear()
        slots.step_tok_buf_fwd_ran = 0
        self.pending = {
            "buf": dst_slice,
            "event": self._flush_event,
            "n_st": n_st,
            "n_fwd": n_fwd,
            "has_pk": has_pk,
            "has_act_track": has_act_track,
            "cur_b": cur_b_f,
            "staged_at_step": int(step_counter),
            "lookahead": max(1, int(lookahead)),
            "seq_lens_snap": seq_lens_snap,
        }
        self.async_flush_count += 1
        return True

    def flush_sync(self, slots: "ActiveSlotTable", cache: Any | None) -> list[int] | None:
        _, prev_mask = self.drain_async(slots, block=True)
        if not slots.step_tok_buf or not slots.meta or slots.done_gpu is None or slots.hit_cap_gpu is None:
            return prev_mask
        packed_gpu, n_st, n_fwd, has_pk, has_act_track, cur_b_f, seq_lens_snap = self._pack_step_tokens_gpu(
            slots, cache
        )
        packed = packed_gpu.cpu().tolist()
        slots.step_tok_buf.clear()
        slots.step_act_buf.clear()
        slots.step_tok_buf_fwd_ran = 0
        return self._apply_packed_flush(
            slots,
            packed,
            n_st=n_st,
            n_fwd=n_fwd,
            has_pk=has_pk,
            has_act_track=has_act_track,
            cur_b_f=cur_b_f,
            seq_lens_cpu=seq_lens_snap,
        )


class FinishCallbackWorker:
    """Async single-worker FIFO queue for `on_finish` / `on_finish_next` overlapping CPU I/O with GPU decode."""

    def __init__(
        self,
        *,
        on_finish: Callable[["FinishedSlot"], None] | None,
        on_finish_next: Callable[["FinishedSlot"], Any] | None,
        async_enabled: bool,
        queue_sort_key: Callable[[Any], Any] | None = None,
    ) -> None:
        self.on_finish = on_finish
        self.on_finish_next = on_finish_next
        self.queue_sort_key = queue_sort_key
        self._has_cb = (on_finish is not None) or (on_finish_next is not None)

        self._dyn_lock = threading.Lock()
        self._dyn_cv = threading.Condition(self._dyn_lock)
        self.dyn_q: deque[Any] = deque()
        self.inflight: int = 0
        self._err: list[BaseException] = []
        self._drained: bool = False
        self._q: _queue_mod.Queue[Any] | None = None
        self._thr: threading.Thread | None = None

        if self._has_cb and bool(async_enabled):
            self._q = _queue_mod.Queue()
            self._thr = threading.Thread(target=self._worker_loop, name="celeris-on-finish", daemon=True)
            self._thr.start()

    @property
    def has_async_worker(self) -> bool:
        return self._q is not None

    def _worker_loop(self) -> None:
        assert self._q is not None
        while True:
            item_f = self._q.get()
            if item_f is None:
                self._q.task_done()
                break
            nxt_batch: list[Any] = []
            try:
                if not self._err:
                    if self.on_finish is not None:
                        self.on_finish(item_f)
                    if self.on_finish_next is not None:
                        produced = self.on_finish_next(item_f)
                        if produced:
                            nxt_batch = list(produced)
            except BaseException as exc_f:
                if not self._err:
                    self._err.append(exc_f)
            finally:
                with self._dyn_cv:
                    if nxt_batch and not self._err:
                        self.dyn_q.extend(nxt_batch)
                    self.inflight = max(0, self.inflight - 1)
                    self._dyn_cv.notify_all()
                self._q.task_done()

    def dispatch(self, fin: "FinishedSlot", queue: deque[Any]) -> int:
        """Dispatch `fin` and return number of newly added dynamic items (sync path)."""
        if not self._has_cb:
            return 0
        if self._err:
            raise self._err[0]
        if self._q is not None:
            with self._dyn_lock:
                self.inflight += 1
            self._q.put(fin)
            return 0
        added_n = 0
        if self.on_finish is not None:
            self.on_finish(fin)
        if self.on_finish_next is not None:
            produced = self.on_finish_next(fin)
            if produced:
                added = list(produced)
                added_n = len(added)
                queue.extend(added)
                if len(queue) > 1:
                    reordered = order_items_preserving_coupled_groups(list(queue), sort_key=self.queue_sort_key)
                    queue.clear()
                    queue.extend(reordered)
        return added_n

    def drain_dynamic_to_queue(self, queue: deque[Any], *, wait_if_idle: bool) -> int:
        """Drain produced dynamic items into `queue`; returns count of newly added items."""
        with self._dyn_cv:
            if wait_if_idle:
                while (not self.dyn_q) and (self.inflight > 0) and (not self._err):
                    self._dyn_cv.wait(timeout=0.05)
            if self._err:
                raise self._err[0]
            if not self.dyn_q:
                return 0
            added = list(self.dyn_q)
            self.dyn_q.clear()
        queue.extend(added)
        if len(queue) > 1:
            reordered = order_items_preserving_coupled_groups(list(queue), sort_key=self.queue_sort_key)
            queue.clear()
            queue.extend(reordered)
        return len(added)

    def has_dyn_or_error(self) -> bool:
        return bool(self.dyn_q or self._err)

    def close(self, *, rethrow: bool) -> None:
        if self._q is not None and self._thr is not None and not self._drained:
            self._drained = True
            self._q.put(None)
            self._thr.join()
        if rethrow and self._err:
            raise self._err[0]


__all__ = ["AsyncTokenFlusher", "FinishCallbackWorker"]
