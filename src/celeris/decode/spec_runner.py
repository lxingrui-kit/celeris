"""Lossless Prompt-Lookup Speculative Verification runner (`celeris.decode.spec_runner`)."""
from __future__ import annotations

from dataclasses import dataclass
import time
from typing import TYPE_CHECKING, Any, Callable

from celeris.backends.standard import StandardCacheBackend
from celeris.paged_radix import (
    HybridPagedRecurrentCache,
    PagedRadixBackend,
    PagedRadixCache,
    PureRecurrentStaticCache,
)

if TYPE_CHECKING:
    from celeris.decode.async_flush import AsyncTokenFlusher
    from celeris.decode.slot_table import ActiveSlotTable
    from celeris.speculative import PromptLookupSpeculator


@dataclass(slots=True)
class SpecStepOutcome:
    """Outcome of a single speculative decode attempt."""

    handled: bool
    all_done_evicted: bool
    step_prepared: bool
    step_snapshot: Any
    step_spec_appended: list[int] | None
    step_flushed_last_mask: list[int] | None
    cache: Any | None
    cpos_all: Any


class SpeculativeStepRunner:
    """Encapsulates dense-batched & hybrid/linear `B=1` lossless prompt-lookup verification."""

    def __init__(
        self,
        speculator: "PromptLookupSpeculator",
        *,
        adapter: Any,
        backend: Any,
        device: Any,
        eos_ids: set[int],
        pad_id: int,
        max_new_tokens: int,
        perf_mode: str,
        paged_cpu_peak_kv: bool,
    ) -> None:
        self.speculator = speculator
        self.adapter = adapter
        self.backend = backend
        self.device = device
        self.eos_ids = eos_ids
        self.pad_id = int(pad_id)
        self.max_new_tokens = int(max_new_tokens)
        self.perf_mode = str(perf_mode)
        self.paged_cpu_peak_kv = bool(paged_cpu_peak_kv)

        self.spec_timing_t: float = 0.0
        self.spec_timing_toks: int = 0
        self.spec_timing_steps: int = 0
        self.graph_b1_t: float = 0.0
        self.graph_b1_steps: int = 0

    def may_run(self, slots: "ActiveSlotTable", cache: Any | None, *, step_hook: Any | None) -> bool:
        if step_hook is not None:
            return False
        cur_b = len(slots.meta)
        if cur_b <= 0:
            return False
        is_rec_spec = isinstance(cache, (HybridPagedRecurrentCache, PureRecurrentStaticCache))
        if is_rec_spec:
            return cur_b == 1 and slots.spec_cooldown[0] == 0
        return (cur_b <= 4) if self.perf_mode == "auto" else True

    def record_b1_graph_step(self, dt_s: float) -> None:
        self.graph_b1_t += float(dt_s)
        self.graph_b1_steps += 1

    def try_step(
        self,
        torch: Any,
        *,
        slots: "ActiveSlotTable",
        cache: Any | None,
        executor: Any,
        flusher: "AsyncTokenFlusher",
        feed_id: Any,
        active_t: Any,
        cpos_all: Any,
        step_hook: Any | None,
        step_flushed_last_mask: list[int] | None,
        evict_fn: Callable[[], None],
    ) -> SpecStepOutcome:
        cur_b = len(slots.meta)
        is_rec_spec = isinstance(cache, (HybridPagedRecurrentCache, PureRecurrentStaticCache))
        if is_rec_spec:
            if cur_b == 1 and slots.spec_cooldown[0] > 0:
                slots.spec_cooldown[0] -= 1
                spec_batch_ok = False
            else:
                spec_batch_ok = cur_b == 1
        else:
            spec_batch_ok = (cur_b <= 4) if self.perf_mode == "auto" else True

        can_batch_spec = isinstance(cache, PagedRadixCache) and (not is_rec_spec)
        if not (
            spec_batch_ok
            and step_hook is None
            and (can_batch_spec or cur_b == 1)
            and any(isinstance(s.aux.get("prompt_ids"), (list, tuple)) for s in slots.meta)
        ):
            return SpecStepOutcome(
                handled=False,
                all_done_evicted=False,
                step_prepared=False,
                step_snapshot=None,
                step_spec_appended=None,
                step_flushed_last_mask=step_flushed_last_mask,
                cache=cache,
                cpos_all=cpos_all,
            )

        spec_flushed = flusher.flush_sync(slots, cache)
        if spec_flushed is not None:
            step_flushed_last_mask = spec_flushed
        if all(slots.done):
            evict_fn()
            return SpecStepOutcome(
                handled=True,
                all_done_evicted=True,
                step_prepared=False,
                step_snapshot=None,
                step_spec_appended=None,
                step_flushed_last_mask=step_flushed_last_mask,
                cache=cache,
                cpos_all=cpos_all,
            )

        drafts_batch: list[list[int]] = []
        n_draft_lim = self.speculator.num_draft_tokens
        for bi, s in enumerate(slots.meta):
            pids = s.aux.get("prompt_ids")
            if (not slots.done[bi]) and isinstance(pids, (list, tuple)):
                rem_c = max(0, slots.max_toks[bi] - len(slots.tokens[bi]))
                if rem_c <= 0:
                    drafts_batch.append([])
                    continue
                s_idx = slots.spec_idx[bi]
                if s_idx is None:
                    s_idx = self.speculator.build_slot_index(pids)
                    slots.spec_idx[bi] = s_idx
                s_idx.sync_generated(slots.tokens[bi], len(pids))
                drafts_batch.append(s_idx.propose(min(n_draft_lim, rem_c)))
            else:
                drafts_batch.append([])

        k_max = max((len(d) for d in drafts_batch), default=0)
        if k_max < 1:
            return SpecStepOutcome(
                handled=False,
                all_done_evicted=False,
                step_prepared=False,
                step_snapshot=None,
                step_spec_appended=None,
                step_flushed_last_mask=step_flushed_last_mask,
                cache=cache,
                cpos_all=cpos_all,
            )

        step_len_v = 1 + k_max
        if is_rec_spec:
            cur_kv_len, step_snapshot = self.backend.prepare_step(
                cache, active_t, step_len=step_len_v, bucket_b=1, need_rec_snapshot=True
            )
        elif isinstance(self.backend, (PagedRadixBackend, StandardCacheBackend)):
            cur_kv_len, step_snapshot = self.backend.prepare_step(cache, active_t, step_len=step_len_v)
        else:
            cur_kv_len, step_snapshot = self.backend.prepare_step(cache, active_t)
        step_prepared = True

        if cur_kv_len + step_len_v >= int(cpos_all.shape[0]):
            cpos_all = torch.arange(
                cur_kv_len + step_len_v + self.max_new_tokens + 2048,
                dtype=torch.long,
                device=self.device,
            )
        feed_cpu = feed_id.tolist()
        rows_v = [
            [int(feed_cpu[bi]), *drafts_batch[bi], *([self.pad_id] * (k_max - len(drafts_batch[bi])))]
            for bi in range(cur_b)
        ]
        verify_ids = torch.tensor(rows_v, dtype=torch.long, device=self.device)
        pos_v = self.adapter.make_decode_position_ids(slots.cur_pos, step_len=step_len_v, rope_deltas=slots.rope_deltas)
        cpos_v = cpos_all[cur_kv_len : cur_kv_len + step_len_v]
        attn_mask_v = self.backend.attention_mask(cache, active_t)

        spec_t0 = time.perf_counter() if is_rec_spec else 0.0
        spec_caps_before = int(executor.stats.captures) if is_rec_spec else 0
        if is_rec_spec:
            def _rb_spec() -> None:
                self.backend.rollback_step(cache, step_snapshot)

            _rb_spec._celeris_has_rec_snap = True  # type: ignore[attr-defined]

            def _reprep_spec() -> None:
                self.backend.prepare_step(cache, active_t, step_len=step_len_v, bucket_b=1, need_rec_snapshot=False)

            h_v, cache = executor.execute_spec_verify(
                feed_ids=verify_ids,
                position_ids=pos_v,
                past_key_values=cache,
                cache_position=cpos_v,
                attention_mask=attn_mask_v,
                rollback_fn=_rb_spec,
                prepare_replay_fn=_reprep_spec,
            )
        else:
            with executor.suspend_piecewise():
                h_v, cache = self.adapter.forward_decode(
                    inputs_embeds=self.adapter.emb_layer(verify_ids),
                    position_ids=pos_v,
                    past_key_values=cache,
                    cache_position=cpos_v,
                    attention_mask=attn_mask_v,
                )

        v_logits = self.adapter.project_logits(h_v)
        n_acc_list = self.speculator.verify_greedy_batch(drafts_per_slot=drafts_batch, verify_logits=v_logits)
        kept_extras: list[int] = []
        step_spec_appended = [0] * cur_b
        next_h_slices: list[Any] = []
        target_lens: list[int] = []
        act_list = active_t.tolist()
        for bi in range(cur_b):
            if not act_list[bi]:
                kept_extras.append(0)
                next_h_slices.append(h_v[bi : bi + 1, 0:1, :])
                if isinstance(cache, PagedRadixCache) and (not is_rec_spec):
                    target_lens.append(int(step_snapshot[bi]))
                continue
            kept_bi = 0
            for j_a in range(n_acc_list[bi]):
                d_tok = int(drafts_batch[bi][j_a])
                if d_tok in self.eos_ids:
                    slots.done_gpu[bi] = True
                    slots.done[bi] = True
                    break
                slots.tokens[bi].append(d_tok)
                step_spec_appended[bi] += 1
                slots.tok_counts_gpu[bi] = slots.tok_counts_gpu[bi] + 1
                kept_bi += 1
                if len(slots.tokens[bi]) >= slots.max_toks[bi]:
                    slots.done_gpu[bi] = True
                    slots.hit_cap_gpu[bi] = True
                    slots.done[bi] = True
                    slots.hit_cap[bi] = True
                    break
            kept_extras.append(kept_bi)
            next_h_slices.append(h_v[bi : bi + 1, kept_bi : kept_bi + 1, :])
            if isinstance(cache, PagedRadixCache) and (not is_rec_spec):
                target_lens.append(int(step_snapshot[bi]) + 1 + kept_bi)

        spec_handled = False
        if is_rec_spec:
            kept_0 = int(kept_extras[0])
            if kept_0 == k_max and (not slots.done[0]):
                slots.h = next_h_slices[0]
                del h_v, v_logits
                slots.spec_miss_streak[0] = 0
                slots.spec_cooldown[0] = 0
                if slots.clean_rec_len[0] >= 0:
                    slots.clean_rec_len[0] += 1 + k_max
                slots.pending_last_active_for_clean = None
                spec_handled = True
            elif slots.done[0]:
                slots.h = next_h_slices[0]
                del h_v, v_logits
                if isinstance(cache, HybridPagedRecurrentCache):
                    PagedRadixCache.rollback_to(cache, [int(step_snapshot[0][0]) + 1 + kept_0])
                elif isinstance(cache, PureRecurrentStaticCache):
                    cache.seq_lens[0] = int(step_snapshot[0][0]) + 1 + kept_0
                    cache._step_start_lens = list(cache.seq_lens)
                slots.clean_rec_len[0] = -1
                slots.pending_last_active_for_clean = None
                spec_handled = True
            elif kept_0 == 0:
                self.backend.rollback_step(cache, step_snapshot)
                step_prepared = False
                step_snapshot = None
                del h_v, v_logits
                slots.spec_miss_streak[0] += 1
                if slots.spec_miss_streak[0] >= 2:
                    slots.spec_cooldown[0] = 16
                spec_handled = False
            else:
                self.backend.rollback_step(cache, step_snapshot)
                del h_v, v_logits
                if kept_0 >= 2:
                    slots.spec_miss_streak[0] = 0
                step_len_e = 1 + kept_0
                cur_kv_e, step_snapshot = self.backend.prepare_step(
                    cache, active_t, step_len=step_len_e, bucket_b=1, need_rec_snapshot=True
                )
                pos_e = self.adapter.make_decode_position_ids(
                    slots.cur_pos, step_len=step_len_e, rope_deltas=slots.rope_deltas
                )
                cpos_e = cpos_all[cur_kv_e : cur_kv_e + step_len_e]

                def _rb_spec_e() -> None:
                    self.backend.rollback_step(cache, step_snapshot)

                _rb_spec_e._celeris_has_rec_snap = True  # type: ignore[attr-defined]

                def _reprep_spec_e() -> None:
                    self.backend.prepare_step(cache, active_t, step_len=step_len_e, bucket_b=1, need_rec_snapshot=False)

                h_e, cache = executor.execute_spec_verify(
                    feed_ids=verify_ids[:, :step_len_e],
                    position_ids=pos_e,
                    past_key_values=cache,
                    cache_position=cpos_e,
                    attention_mask=self.backend.attention_mask(cache, active_t),
                    rollback_fn=_rb_spec_e,
                    prepare_replay_fn=_reprep_spec_e,
                )
                slots.h = h_e[:, kept_0 : kept_0 + 1, :]
                del h_e
                if slots.clean_rec_len[0] >= 0:
                    slots.clean_rec_len[0] += step_len_e
                slots.pending_last_active_for_clean = None
                spec_handled = True

            if int(executor.stats.captures) == spec_caps_before:
                self.spec_timing_steps += 1
                self.spec_timing_t += time.perf_counter() - spec_t0
                self.spec_timing_toks += (1 + kept_0) if spec_handled else 0
                if self.spec_timing_steps >= 8 and self.graph_b1_steps >= 4 and slots.spec_cooldown[0] == 0:
                    g_spt = self.graph_b1_t / float(self.graph_b1_steps)
                    s_spt = self.spec_timing_t / float(max(1, self.spec_timing_toks))
                    if s_spt > g_spt * 1.05:
                        slots.spec_cooldown[0] = 64
                        self.spec_timing_t = 0.0
                        self.spec_timing_toks = 0
                        self.spec_timing_steps = 0
        else:
            if isinstance(cache, PagedRadixCache):
                cache.rollback_to(target_lens)
            elif isinstance(self.backend, StandardCacheBackend):
                self.backend.trim_to_len(cache, cur_kv_len + 1 + kept_extras[0])
            slots.h = torch.cat(next_h_slices, dim=0)
            del h_v, v_logits
            spec_handled = True

        all_done_evicted = False
        if spec_handled:
            step_snapshot = None
            flusher.total_gen_tokens += sum(int(x) for x in kept_extras if x > 0)
            adv_t = torch.tensor(
                [(1 + kept_extras[bi]) if act_list[bi] else 0 for bi in range(cur_b)],
                dtype=torch.long,
                device=self.device,
            )
            slots.cur_pos = slots.cur_pos + adv_t
            slots.tail_real_lens = slots.tail_real_lens + adv_t
            if not self.paged_cpu_peak_kv:
                cur_kv_mean = self.backend.mean_kv_per_head(cache, slots.tail_real_lens)
                slots.peak_kv = torch.where(active_t.bool(), torch.maximum(slots.peak_kv, cur_kv_mean), slots.peak_kv)
                slots.peak_kv_dirty = True
            if all(slots.done):
                evict_fn()
                all_done_evicted = True

        return SpecStepOutcome(
            handled=spec_handled,
            all_done_evicted=all_done_evicted,
            step_prepared=step_prepared,
            step_snapshot=step_snapshot,
            step_spec_appended=step_spec_appended,
            step_flushed_last_mask=step_flushed_last_mask,
            cache=cache,
            cpos_all=cpos_all,
        )


__all__ = ["SpecStepOutcome", "SpeculativeStepRunner"]
