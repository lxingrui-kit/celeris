"""Single Source of Truth for prefill chunking, micro-batch sizing, and OOM AIMD retry (`celeris.capacity.prefill_retry`).

Solves two structural prefill defects:
  1. **No Post-Pool Starvation**: sizes `micro_batch_tok_cap` from `profiled_prefill_gib` and
     `total_vram_gib` (NEVER post-pool `raw_free_gib`, which collapses to 4096 even on 80-96G GPUs).
     Also caps custom `prefill_batch_fn` slot counts conservatively against activation headroom so
     short prompts never pack 60+ items into one OOM spike.
  2. **No One-Way Ratchets**: on `len(micro) > 1` prefill OOM, halves `micro_batch_tok_cap` and
     `micro_batch_slot_cap` (clamped above positive floors, never latching at `0`) so `_refill_to_target`
     retries in-place without poisoning the decode pool or `batch_ctl`. After `K` clean prefill waves,
     applies bounded AIMD recovery so neither `micro_batch_tok_cap` nor `oom_chunk_cap` latches low forever.
"""
from __future__ import annotations

from typing import Any

from celeris.capacity.vram_probe import VramSnapshot


_GIB = float(1024 ** 3)


class PrefillBatchRetryController:
    """Orthogonal controller for prefill chunk size, packed varlen cap, and micro-batch OOM retry."""

    def __init__(
        self,
        *,
        chunk_size: int = 2048,
        explicit_tok_cap: int = 0,
        vram_snap: VramSnapshot | None = None,
        profiled_prefill_gib: float = 0.0,
        is_custom_prefill: bool = False,
        rec_bytes_per_slot: float = 0.0,
        kv_bytes_per_tok: float = 0.0,
        clean_waves_for_recovery: int = 4,
    ) -> None:
        self.initial_chunk_size: int = max(64, int(chunk_size))
        self.chunk_size: int = self.initial_chunk_size
        self.oom_chunk_cap: int = 0
        self.is_custom_prefill: bool = bool(is_custom_prefill)
        self.profiled_prefill_gib: float = max(0.0, float(profiled_prefill_gib))
        self.clean_waves_for_recovery: int = max(1, int(clean_waves_for_recovery))

        tot_gib = float(vram_snap.total_gib) if vram_snap is not None else 0.0
        raw_free_gib = float(vram_snap.raw_free_gib) if vram_snap is not None else 0.0

        # 1) Size `micro_batch_tok_cap` from `total_vram_gib` + `profiled_prefill_gib` (NOT post-pool `raw_free_gib`!).
        if int(explicit_tok_cap) > 0:
            init_tok = max(256, int(explicit_tok_cap))
        elif tot_gib > 0.0:
            # Scales smoothly: 24G -> 9216, 40G -> 15360, 80G -> 30720, 96G -> 32768
            tot_scaled = max(4096, min(32768, (int(tot_gib * 384.0) // 1024) * 1024 or 4096))
            if self.profiled_prefill_gib > 0.0:
                act_headroom = max(raw_free_gib, self.profiled_prefill_gib * 1.35, tot_gib * 0.12)
                prof_tok = int((act_headroom / max(0.05, self.profiled_prefill_gib)) * max(1024, self.initial_chunk_size))
                prof_tok = max(4096, min(32768, (prof_tok // 512) * 512 or 4096))
                init_tok = min(tot_scaled, prof_tok)
            else:
                init_tok = tot_scaled
        else:
            init_tok = 8192

        self.initial_tok_cap: int = int(init_tok)
        self.micro_batch_tok_cap: int = int(init_tok)

        # 2) Size `micro_batch_slot_cap` smoothly with available activation headroom for custom `prefill_batch_fn`:
        #    tight cards stay conservative (<=24), while high-headroom cards (e.g., 1B-3B on A100/80G/96G)
        #    scale up to 64 slots so batched custom prefill saturates SMs; `on_alloc_thrash` + `on_micro_batch_oom`
        #    guard against any transient OOM/thrash spike automatically.
        if self.is_custom_prefill:
            slot_transient_gib = (
                (float(rec_bytes_per_slot) / 1.25) + 512.0 * (float(kv_bytes_per_tok) / 1.25)
            ) / _GIB
            eff_slot_gib = max(0.03, slot_transient_gib + min(0.06, max(0.015, self.profiled_prefill_gib * 0.08)))
            if tot_gib > 0.0:
                act_budget = max(0.5, raw_free_gib * 0.5, self.profiled_prefill_gib * 1.35, tot_gib * 0.06)
                high_cap = 64 if raw_free_gib >= 12.0 else (48 if raw_free_gib >= 6.0 else 24)
                init_slots = max(4, min(high_cap, int(act_budget / eff_slot_gib)))
            else:
                init_slots = 16
        else:
            if tot_gib > 0.0:
                init_slots = max(16, min(64, int(tot_gib * 0.75)))
            else:
                init_slots = 32

        self.initial_slot_cap: int = int(init_slots)
        self.micro_batch_slot_cap: int = int(init_slots)

        # 3) Packed varlen token cap (continuous total-VRAM proportional).
        base_pv = max(self.initial_chunk_size * 2, 8192)
        if tot_gib > 0.0:
            scaled_pv = (int(tot_gib * 768.0) // 1024) * 1024
            self.packed_varlen_cap: int = max(base_pv, min(32768, scaled_pv))
        else:
            self.packed_varlen_cap = base_pv

        self._clean_wave_streak: int = 0
        self.oom_count: int = 0
        self.alloc_thrash_count: int = 0
        self.oom_slot_ceiling: int | None = None
        self.oom_tok_ceiling: int | None = None

    def effective_chunk_size(self, base_chunk: int | None = None) -> int:
        eff = self.initial_chunk_size if base_chunk is None else max(64, int(base_chunk))
        if self.oom_chunk_cap > 0:
            eff = min(eff, self.oom_chunk_cap)
        return max(64, int(eff))

    def max_micro_slots(self, eff_micro_lim: int) -> int:
        lim = max(1, int(eff_micro_lim))
        return max(1, min(lim, int(self.micro_batch_slot_cap)))

    def on_micro_batch_oom(
        self,
        *,
        micro_len: int,
        micro_max_len: int,
        micro_raw_tok_sum: int,
        is_packed_varlen: bool,
    ) -> tuple[int, int]:
        """Halve micro-batch slot & token caps on `len(micro) > 1` CUDA OOM without touching decode pool."""
        failed_slots = max(2, int(micro_len))
        failed_toks = max(
            1,
            int(micro_raw_tok_sum) if is_packed_varlen else (int(micro_max_len) * failed_slots),
        )
        self.oom_count += 1
        self._clean_wave_streak = 0
        self.oom_slot_ceiling = (
            failed_slots if self.oom_slot_ceiling is None else min(self.oom_slot_ceiling, failed_slots)
        )
        self.oom_tok_ceiling = (
            failed_toks if self.oom_tok_ceiling is None else min(self.oom_tok_ceiling, failed_toks)
        )

        # Strictly shrink below `failed_slots` so the in-place retry ALWAYS reduces batch pressure.
        new_slots = max(1, min(self.micro_batch_slot_cap // 2, failed_slots // 2))
        if new_slots >= failed_slots:
            new_slots = max(1, failed_slots - 1)
        self.micro_batch_slot_cap = new_slots

        # Positive floor 256 -> NEVER latches permanently at `0`!
        new_tok = max(256, min(self.micro_batch_tok_cap // 2, failed_toks // 2))
        self.micro_batch_tok_cap = new_tok
        return self.micro_batch_slot_cap, self.micro_batch_tok_cap

    def on_alloc_thrash(
        self,
        *,
        micro_len: int,
        micro_max_len: int,
        micro_raw_tok_sum: int,
        is_packed_varlen: bool,
        retry_delta: int = 1,
    ) -> tuple[int, int]:
        """Shrink micro-batch caps when PyTorch CUDACachingAllocator thrashed (`num_alloc_retries`/`num_ooms` > 0).

        Handles two silent-thrash failure modes where `prefill_batch_fn` returns without raising:
          1. C++ `CUDACachingAllocator` hit `free=1MB`, ran synchronous full-device defrag+retry,
             and stalled GPU utilization to 0% without throwing a Python exception.
          2. A custom `prefill_batch_fn` caught & swallowed a CUDA OOM internally (halving on its
             own without reporting back to Celeris), which would otherwise re-trigger on every wave.
        """
        self.alloc_thrash_count += max(1, int(retry_delta))
        self._clean_wave_streak = 0
        thrashed_slots = max(1, int(micro_len))
        if thrashed_slots <= 1:
            return self.micro_batch_slot_cap, self.micro_batch_tok_cap
        thrashed_toks = max(
            1,
            int(micro_raw_tok_sum) if is_packed_varlen else (int(micro_max_len) * thrashed_slots),
        )
        self.oom_slot_ceiling = (
            thrashed_slots if self.oom_slot_ceiling is None else min(self.oom_slot_ceiling, thrashed_slots)
        )
        self.oom_tok_ceiling = (
            thrashed_toks if self.oom_tok_ceiling is None else min(self.oom_tok_ceiling, thrashed_toks)
        )
        new_slots = max(1, min(self.micro_batch_slot_cap // 2, thrashed_slots // 2))
        if new_slots >= thrashed_slots:
            new_slots = max(1, thrashed_slots - 1)
        self.micro_batch_slot_cap = new_slots
        new_tok = max(256, min(self.micro_batch_tok_cap // 2, thrashed_toks // 2))
        self.micro_batch_tok_cap = new_tok
        return self.micro_batch_slot_cap, self.micro_batch_tok_cap

    def on_chunk_oom(self, failed_chunk_size: int) -> int:
        """Halve chunk size on single-item chunked prefill OOM (floor 64)."""
        self.oom_count += 1
        self._clean_wave_streak = 0
        halved = max(64, int(failed_chunk_size) // 2)
        self.oom_chunk_cap = min(self.oom_chunk_cap, halved) if self.oom_chunk_cap > 0 else halved
        self.chunk_size = self.effective_chunk_size()
        return self.oom_chunk_cap

    def on_clean_wave(self) -> bool:
        """Record a clean prefill wave and apply bounded AIMD recovery every `K` clean waves."""
        self._clean_wave_streak += 1
        if self._clean_wave_streak < self.clean_waves_for_recovery:
            return False
        self._clean_wave_streak = 0
        recovered = False

        # 1) Bounded AIMD recovery for `micro_batch_slot_cap`
        slot_upper = self.initial_slot_cap
        if self.oom_slot_ceiling is not None:
            slot_upper = min(slot_upper, max(1, self.oom_slot_ceiling - 1))
        if self.micro_batch_slot_cap < slot_upper:
            step = max(1, min(4, (slot_upper - self.micro_batch_slot_cap + 1) // 2))
            self.micro_batch_slot_cap = min(slot_upper, self.micro_batch_slot_cap + step)
            recovered = True

        # 2) Bounded AIMD recovery for `micro_batch_tok_cap`
        tok_upper = self.initial_tok_cap
        if self.oom_tok_ceiling is not None:
            tok_upper = min(tok_upper, max(256, int(self.oom_tok_ceiling * 0.85)))
        if self.micro_batch_tok_cap < tok_upper:
            step_t = max(512, (tok_upper - self.micro_batch_tok_cap) // 2)
            self.micro_batch_tok_cap = min(tok_upper, self.micro_batch_tok_cap + step_t)
            recovered = True

        # 3) Bounded AIMD recovery for `oom_chunk_cap`
        if self.oom_chunk_cap > 0:
            next_c = min(self.initial_chunk_size, self.oom_chunk_cap * 2)
            if next_c >= self.initial_chunk_size:
                self.oom_chunk_cap = 0
            else:
                self.oom_chunk_cap = next_c
            self.chunk_size = self.effective_chunk_size()
            recovered = True

        return recovered

    def on_new_call(self) -> None:
        """Gently relax stale cross-call chunk caps so prior call OOMs never permanently latch `64`."""
        self.oom_slot_ceiling = None
        self.oom_tok_ceiling = None
        self._clean_wave_streak = 0
        self.micro_batch_slot_cap = self.initial_slot_cap
        self.micro_batch_tok_cap = self.initial_tok_cap
        if self.oom_chunk_cap > 0:
            doubled = self.oom_chunk_cap * 2
            self.oom_chunk_cap = 0 if doubled >= self.initial_chunk_size else doubled
            self.chunk_size = self.effective_chunk_size()


__all__ = ["PrefillBatchRetryController"]
