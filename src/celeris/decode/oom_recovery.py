"""Unified OOM & KV-pool exhaustion recovery coordinator (`celeris.decode.oom_recovery`).

Replaces all 4 copy-pasted OOM catch blocks in `continuous_batch.py` with one orthogonal coordinator:
  1. `handle_prefill_micro_batch_oom`: **ZERO Prefill-to-Pool Poisoning** — requeues `micro`,
     halves `PrefillBatchRetryController` caps, runs ONE `clear_cuda`, and signals in-place retry
     without EVER touching `PoolCapacityController`, `active_meta`, or `batch_ctl.handle_batch_oom()`.
  2. `handle_prefill_single_oom`: on `len(micro) == 1` prefill OOM, gently shrinks pool capacity
     based on `cur_pre` (`max(len(active_meta), cur_pre * 3 // 4)`, NEVER `len(active_meta) - 1`).
  3. `handle_splice_oom`: handles `KVBlockPoolExhaustedError` and splice CUDA OOM cleanly.
  4. `handle_decode_step_oom`: handles `KVBlockPoolExhaustedError` soft preemption and decode CUDA OOM
     using `ActiveSlotTable.rollback_step_cursors()` and ONE `clear_cuda` (no triple GC/empty_cache).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

from celeris.decode.slot_table import extract_item_coupled_group
from celeris.kv_utils import has_recurrent_layers
from celeris.paged_radix import (
    HybridPagedRecurrentCache,
    KVBlockPoolExhaustedError,
    PagedRadixCache,
    PureRecurrentStaticCache,
)
from celeris.runtime_hooks import clear_cuda, is_cuda_driver_oom, is_cuda_oom

if TYPE_CHECKING:
    from celeris.capacity.pool_controller import PoolCapacityController
    from celeris.capacity.prefill_retry import PrefillBatchRetryController
    from celeris.decode.async_flush import AsyncTokenFlusher
    from celeris.decode.slot_table import ActiveSlotTable, FinishedSlot, PrefilledSlot, StepCursorSnapshot


class OomRecoveryCoordinator:
    """Single clean coordinator unifying prefill, splice, and decode OOM recovery."""

    def __init__(
        self,
        *,
        device: Any,
        backend: Any,
        pool_ctl: "PoolCapacityController",
        prefill_retry: "PrefillBatchRetryController",
        phase: str,
        on_clear_cuda: Any = None,
    ) -> None:
        self.device = device
        self.backend = backend
        self.pool_ctl = pool_ctl
        self.prefill_retry = prefill_retry
        self.phase = str(phase)
        self._on_clear_cuda = on_clear_cuda

        self.prefill_b1_retry_n_done: int = -1
        self.splice_shrink_retry_n_done: int = -1
        self.b1_graph_retried_step: int = -1
        self.prefill_inproc_retried: bool = False

    def clear_cublas_if_cuda(self, torch: Any) -> None:
        if getattr(self.device, "type", str(self.device)) == "cuda" and torch.cuda.is_available():
            try:
                clear_ws = getattr(getattr(torch, "_C", None), "_cuda_clearCublasWorkspaces", None)
                if callable(clear_ws):
                    clear_ws()
                torch.cuda.empty_cache()
            except Exception:
                pass

    def handle_prefill_micro_batch_oom(
        self,
        exc: BaseException,
        *,
        micro: list[tuple[Any, Any, int]],
        micro_max_len: int,
        micro_raw_tok_sum: int,
        is_packed_varlen: bool,
        queue: Any,
        has_async_pipe: bool,
    ) -> bool:
        """Handle `len(micro) > 1` prefill OOM with ZERO pool/decode/batch_ctl poisoning.

        Returns True when handled (caller should `continue` the refill loop to retry in-place
        with the halved micro-batch cap); re-raises non-OOM exceptions.
        """
        for o_it, p_arg, _ in reversed(micro):
            queue.appendleft((o_it, p_arg) if has_async_pipe else o_it)
        if not is_cuda_oom(exc):
            return False
        self.prefill_retry.on_micro_batch_oom(
            micro_len=len(micro),
            micro_max_len=micro_max_len,
            micro_raw_tok_sum=micro_raw_tok_sum,
            is_packed_varlen=is_packed_varlen,
        )
        self.prefill_inproc_retried = True
        clear_cuda(self.device, on_clear=self._on_clear_cuda)
        return True

    def handle_prefill_single_oom(
        self,
        torch: Any,
        exc: BaseException,
        *,
        orig_item: Any,
        prep_arg: Any,
        queue: Any,
        has_async_pipe: bool,
        slots: "ActiveSlotTable",
        staged: list["PrefilledSlot"],
        cache: Any | None,
        executor: Any,
        ctl: Any,
        n_done: int,
        soft_preempt_fn: Callable[[int, str, bool], bool],
    ) -> tuple[bool, Any | None]:
        """Handle `len(micro) == 1` (`prefill_fn`) OOM.

        Gently shrinks pool capacity based on `cur_pre` (`max(len(active_meta), cur_pre * 3 // 4)`),
        NEVER `len(active_meta) - 1`. Only soft-preempts active decode slots when no unused
        preallocated pool headroom remains (`cur_pre <= len(active_meta)`).
        """
        queue.appendleft((orig_item, prep_arg) if has_async_pipe else orig_item)
        act_tot = len(slots.meta) + len(staged) + 1
        is_oom = is_cuda_oom(exc)
        had_graphs_or_cache = bool(getattr(executor, "_graphs", None) or (not slots.meta and cache is not None))
        if is_oom:
            self.pool_ctl.tighten_token_budget(
                slots.active_tokens_total(staged, rec_equiv_tokens=self.pool_ctl.rec_equiv_tokens),
                factor=0.75,
            )
            if not slots.meta and cache is not None:
                if isinstance(cache, (PagedRadixCache, PureRecurrentStaticCache)):
                    cache.release_all()
                cache = None
                executor.invalidate()
                self.backend.clear()
                self.pool_ctl.shrink_rec_slots(active_count=0, ctl=ctl, n_done=n_done, phase=self.phase)
            elif getattr(executor, "_graphs", None):
                executor.invalidate()

        is_driver_oom = is_cuda_driver_oom(exc)
        allow_b1_retry = bool(
            is_oom
            and act_tot <= 1
            and (had_graphs_or_cache or is_driver_oom)
            and self.prefill_b1_retry_n_done != n_done
        )
        fb = self.pool_ctl.notify_ctl_oom(
            ctl,
            step=n_done,
            exc=exc,
            torch_mod=torch,
            phase=self.phase,
            active_batch_size=act_tot,
            allow_min_bs_retry=allow_b1_retry,
        )
        if allow_b1_retry and fb is None:
            fb = 1
        if fb is None:
            return False, cache

        if allow_b1_retry:
            self.prefill_b1_retry_n_done = n_done
            self.prefill_inproc_retried = True
        if is_oom and slots.meta and cache is not None:
            cur_pre = int(getattr(self.backend, "preallocate_rec_slots", 0) or 0)
            if cur_pre > len(slots.meta):
                # Reclaim unused preallocated pool capacity gently from `cur_pre` without dropping active slots!
                self.pool_ctl.shrink_rec_slots(
                    active_count=len(slots.meta),
                    ctl=ctl,
                    n_done=n_done,
                    phase=self.phase,
                    cache=cache,
                    executor=executor,
                    shrink_live_cache=True,
                )
            elif len(slots.meta) > 1:
                # Pool is already 100% occupied; gently shed 25% of active slots (bounded by `fb`).
                tgt_k = max(1, min(int(fb), (len(slots.meta) * 3) // 4))
                if tgt_k < len(slots.meta):
                    try:
                        soft_preempt_fn(tgt_k, ":prefill_oom", False)
                    except Exception:
                        pass
                self.pool_ctl.shrink_rec_slots(
                    active_count=len(slots.meta),
                    ctl=ctl,
                    n_done=n_done,
                    phase=self.phase,
                    cache=cache,
                    executor=executor,
                    shrink_live_cache=True,
                )
        if allow_b1_retry:
            self.clear_cublas_if_cuda(torch)
        else:
            clear_cuda(self.device, on_clear=self._on_clear_cuda)
        return True, cache

    def handle_splice_oom(
        self,
        torch: Any,
        exc: BaseException,
        *,
        batch_to_commit: list["PrefilledSlot"],
        had_existing: bool,
        slots: "ActiveSlotTable",
        queue: Any,
        cache: Any | None,
        executor: Any,
        flusher: "AsyncTokenFlusher",
        ctl: Any,
        n_done: int,
        paged_cpu_peak_kv: bool,
        step_hook: Any | None,
        splice_one_fn: Callable[[list["PrefilledSlot"]], None],
        on_slot_finished: Callable[["FinishedSlot"], None],
        on_watermark_pause: Callable[[], None],
    ) -> tuple[bool, bool, Any | None]:
        """Handle `splice()` KV exhaustion or CUDA OOM.

        Returns `(handled, spliced_any, new_cache)`.
        """
        is_kv_exhausted = isinstance(exc, KVBlockPoolExhaustedError) or ("KVBlockPool exhausted" in str(exc))
        first_unit_len = 1
        if batch_to_commit:
            g0 = extract_item_coupled_group(batch_to_commit[0])
            if g0 is not None:
                while (
                    first_unit_len < len(batch_to_commit)
                    and extract_item_coupled_group(batch_to_commit[first_unit_len]) == g0
                ):
                    first_unit_len += 1
        if is_kv_exhausted and (slots.meta or len(batch_to_commit) > first_unit_len):
            if not slots.meta and len(batch_to_commit) > first_unit_len:
                rest_slots = batch_to_commit[first_unit_len:]
                slots.release_staged_slots(self.backend, rest_slots)
                for s in reversed(rest_slots):
                    queue.appendleft(slots.orig_by_slot.pop(id(s), s.item))
                splice_one_fn(batch_to_commit[:first_unit_len])
                on_watermark_pause()
                self.pool_ctl.tighten_token_budget(
                    slots.active_tokens_total([], rec_equiv_tokens=self.pool_ctl.rec_equiv_tokens),
                    factor=0.90,
                )
                return True, True, cache
            slots.release_staged_slots(self.backend, batch_to_commit)
            for s in reversed(batch_to_commit):
                queue.appendleft(slots.orig_by_slot.pop(id(s), s.item))
            on_watermark_pause()
            self.pool_ctl.tighten_token_budget(
                slots.active_tokens_total([], rec_equiv_tokens=self.pool_ctl.rec_equiv_tokens),
                factor=0.90,
            )
            return True, False, cache

        act_tot = len(slots.meta) + len(batch_to_commit)
        is_oom = is_cuda_oom(exc)
        pre_before = int(getattr(self.backend, "preallocate_rec_slots", 0) or 0)
        shrank_prealloc = False
        if is_oom:
            self.pool_ctl.tighten_token_budget(
                slots.active_tokens_total(batch_to_commit, rec_equiv_tokens=self.pool_ctl.rec_equiv_tokens),
                factor=0.80,
            )
            if pre_before > max(1, act_tot):
                new_pre = self.pool_ctl.shrink_rec_slots(
                    active_count=len(slots.meta),
                    ctl=ctl,
                    n_done=n_done,
                    phase=self.phase,
                    aggressive_empty_halve=(len(slots.meta) == 0),
                )
                shrank_prealloc = new_pre < pre_before

        allow_b1_splice_retry = bool(
            is_oom and act_tot <= 1 and shrank_prealloc and self.splice_shrink_retry_n_done != n_done
        )
        fb = self.pool_ctl.notify_ctl_oom(
            ctl,
            step=n_done,
            exc=exc,
            torch_mod=torch,
            phase=self.phase,
            active_batch_size=act_tot,
            allow_min_bs_retry=allow_b1_splice_retry,
        )
        if allow_b1_splice_retry and fb is None:
            fb = 1
        if fb is None:
            return False, False, cache

        if allow_b1_splice_retry:
            self.splice_shrink_retry_n_done = n_done
            self.prefill_inproc_retried = True
        if had_existing and slots.meta:
            slots.reset_for_oom(
                cache,
                backend=self.backend,
                queue=queue,
                executor=executor,
                flusher=flusher,
                pool_ctl=self.pool_ctl,
                ctl=ctl,
                n_done=n_done,
                phase=self.phase,
                step_hook=step_hook,
                paged_cpu_peak_kv=paged_cpu_peak_kv,
                on_slot_finished=on_slot_finished,
                extra_staged=batch_to_commit,
                on_clear_cuda=self._on_clear_cuda,
                shrink_pool=not shrank_prealloc,
            )
            cache = None
        else:
            slots.release_staged_slots(self.backend, batch_to_commit)
            for s in reversed(batch_to_commit):
                queue.appendleft(slots.orig_by_slot.pop(id(s), s.item))
            if allow_b1_splice_retry:
                self.clear_cublas_if_cuda(torch)
            else:
                clear_cuda(self.device, on_clear=self._on_clear_cuda)
        return True, False, cache

    def handle_decode_step_oom(
        self,
        torch: Any,
        exc: BaseException,
        *,
        cursor_snap: "StepCursorSnapshot",
        step_prepared: bool,
        step_in_hook: bool,
        step_snapshot: Any,
        had_graphs_before_step: bool,
        step_spec_appended: list[int] | None,
        step_staged_async: bool,
        step_flushed_last_mask: list[int] | None,
        slots: "ActiveSlotTable",
        cache: Any | None,
        queue: Any,
        executor: Any,
        flusher: "AsyncTokenFlusher",
        ctl: Any,
        n_done: int,
        paged_cpu_peak_kv: bool,
        step_hook: Any | None,
        evict_fn: Callable[[], None],
        soft_preempt_fn: Callable[[int, str, bool], bool],
        on_slot_finished: Callable[["FinishedSlot"], None],
    ) -> tuple[bool, int, Any | None, bool]:
        """Handle decode-step KV exhaustion or CUDA OOM.

        Returns `(handled, new_step_counter, new_cache, set_kv_cooldown)`.
        """
        if step_hook is not None and hasattr(step_hook, "on_step_abort"):
            step_hook.on_step_abort()

        is_kv_pool_exhausted = isinstance(exc, KVBlockPoolExhaustedError) or ("KVBlockPool exhausted" in str(exc))
        if is_kv_pool_exhausted and (not step_prepared) and (not step_in_hook) and len(slots.meta) > 1:
            restored_step = slots.rollback_step_cursors(
                cursor_snap,
                flusher=flusher,
                step_spec_appended=step_spec_appended,
                step_staged_async=step_staged_async,
                step_flushed_last_mask=step_flushed_last_mask,
            )
            flusher.flush_sync(slots, cache)
            unfinished_idx = [bi for bi, is_d in enumerate(slots.done) if not is_d]
            if len(unfinished_idx) > 1:
                target_keep = max(1, len(unfinished_idx) - max(1, len(unfinished_idx) // 4))
                self.pool_ctl.tighten_token_budget(
                    slots.active_tokens_total([], rec_equiv_tokens=self.pool_ctl.rec_equiv_tokens),
                    factor=0.90,
                )
                if soft_preempt_fn(target_keep, ":kvpool", False):
                    return True, restored_step, cache, True
            elif any(slots.done):
                evict_fn()
                return True, restored_step, cache, True
            return False, restored_step, cache, False

        is_oom = is_cuda_oom(exc)
        if is_oom:
            self.pool_ctl.tighten_token_budget(
                slots.active_tokens_total([], rec_equiv_tokens=self.pool_ctl.rec_equiv_tokens),
                factor=0.80,
            )
        is_driver_oom = is_cuda_driver_oom(exc)
        allow_b1_retry = bool(
            is_oom
            and (had_graphs_before_step or is_driver_oom)
            and len(slots.meta) <= 1
            and self.b1_graph_retried_step != cursor_snap.step_counter
        )
        fb = self.pool_ctl.notify_ctl_oom(
            ctl,
            step=n_done,
            exc=exc,
            torch_mod=torch,
            phase=self.phase,
            active_batch_size=len(slots.meta),
            allow_min_bs_retry=allow_b1_retry,
        )
        if fb is None and allow_b1_retry:
            self.b1_graph_retried_step = cursor_snap.step_counter
            fb = 1
        elif fb is not None and allow_b1_retry:
            self.b1_graph_retried_step = cursor_snap.step_counter

        if fb is None:
            return False, cursor_snap.step_counter, cache, False

        has_rec_snap = (
            (isinstance(step_snapshot, tuple) and len(step_snapshot) >= 4 and bool(step_snapshot[3]))
            or (
                isinstance(cache, (HybridPagedRecurrentCache, PureRecurrentStaticCache))
                and isinstance(step_snapshot, tuple)
                and len(step_snapshot) == 2
                and bool(step_snapshot[1])
            )
        )
        if step_in_hook or (has_recurrent_layers(cache) and not has_rec_snap):
            slots.reset_for_oom(
                cache,
                backend=self.backend,
                queue=queue,
                executor=executor,
                flusher=flusher,
                pool_ctl=self.pool_ctl,
                ctl=ctl,
                n_done=n_done,
                phase=self.phase,
                step_hook=step_hook,
                paged_cpu_peak_kv=paged_cpu_peak_kv,
                on_slot_finished=on_slot_finished,
                on_clear_cuda=self._on_clear_cuda,
            )
            return True, cursor_snap.step_counter, None, False

        restored_step = slots.rollback_step_cursors(
            cursor_snap,
            flusher=flusher,
            step_spec_appended=step_spec_appended,
            step_staged_async=step_staged_async,
            step_flushed_last_mask=step_flushed_last_mask,
        )
        if cache is not None and step_prepared:
            self.backend.rollback_step(cache, step_snapshot)
        flusher.flush_sync(slots, cache)
        unfinished_idx = [bi for bi, is_d in enumerate(slots.done) if not is_d]
        target_keep = min(int(fb), len(unfinished_idx) - 1) if len(unfinished_idx) > 1 else 0
        if cache is not None and target_keep >= 1:
            try:
                if soft_preempt_fn(target_keep, "", False):
                    self.pool_ctl.shrink_rec_slots(
                        active_count=len(slots.meta),
                        ctl=ctl,
                        n_done=n_done,
                        phase=self.phase,
                        cache=cache,
                        executor=executor,
                        shrink_live_cache=True,
                    )
                    clear_cuda(self.device, on_clear=self._on_clear_cuda)
                    return True, restored_step, cache, False
            except Exception:
                pass
        slots.reset_for_oom(
            cache,
            backend=self.backend,
            queue=queue,
            executor=executor,
            flusher=flusher,
            pool_ctl=self.pool_ctl,
            ctl=ctl,
            n_done=n_done,
            phase=self.phase,
            step_hook=step_hook,
            paged_cpu_peak_kv=paged_cpu_peak_kv,
            on_slot_finished=on_slot_finished,
            on_clear_cuda=self._on_clear_cuda,
        )
        return True, restored_step, None, False


__all__ = ["OomRecoveryCoordinator"]
