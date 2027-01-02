"""Single Source of Truth for pool capacity & batch controller sync (`celeris.capacity.pool_controller`).

Owns:
  - `is_fixed_pool`
  - `initial_rec_slots` / `active_rec_slots` / `hard_max_slots`
  - `kv_blocks`
  - `max_active_tokens` (with bounded recovery & OOM tightening)
  - Clean `BatchControlProtocol` sync (zero multi-level `TypeError` pyramids or `inspect.signature` probes)
  - Cross-call idle capacity restoration (eliminating cross-call ratchets when `_persistent_cache` is retained)
"""
from __future__ import annotations

import os
from typing import Any

from celeris.capacity.vram_probe import VramProbe
from celeris.paged_radix import (
    HybridPagedRecurrentCache,
    PagedRadixBackend,
    PureRecurrentStaticBackend,
    PureRecurrentStaticCache,
)
from celeris.runtime_hooks import clear_cuda
from celeris.token_budget import estimate_token_budget


class PoolCapacityController:
    """Authoritative capacity state machine for KV + recurrent pools and `BatchControlProtocol` sync."""

    def __init__(
        self,
        backend: Any,
        *,
        device: Any,
        vram_probe: VramProbe,
        kv_bytes_per_tok: float,
        rec_bytes_per_slot: float,
        decode_act_bytes_per_slot: float,
        max_new_tokens: int,
        explicit_token_cap: int = 0,
        auto_token_budget: bool = True,
        vram_watermark_frac: float = 0.92,
        vram_headroom_gb: float = 4.0,
        initial_rec_slots: int | None = None,
        on_clear_cuda: Any = None,
    ) -> None:
        self.backend = backend
        self.device = device
        self.vram_probe = vram_probe
        self.kv_bytes_per_tok = float(kv_bytes_per_tok)
        self.rec_bytes_per_slot = float(rec_bytes_per_slot)
        self.decode_act_bytes_per_slot = float(decode_act_bytes_per_slot)
        self.max_new_tokens = max(1, int(max_new_tokens))
        self.explicit_token_cap = max(0, int(explicit_token_cap))
        self.vram_watermark_frac = min(0.99, max(0.50, float(vram_watermark_frac)))
        self.vram_headroom_gb = max(0.0, float(vram_headroom_gb))
        self._on_clear_cuda = on_clear_cuda

        slot_fixed_bytes = (
            (self.rec_bytes_per_slot * 1.8 + self.decode_act_bytes_per_slot)
            if self.rec_bytes_per_slot > 0.0
            else self.decode_act_bytes_per_slot
        )
        self.rec_equiv_tokens = (
            int(slot_fixed_bytes / max(64.0, self.kv_bytes_per_tok))
            if self.kv_bytes_per_tok > 0.0
            else 0
        )

        self.is_fixed_pool: bool = bool(
            (isinstance(backend, PagedRadixBackend) and (not bool(backend.block_pool.allow_grow)))
            or bool(getattr(backend, "strict_fixed_slots", False))
        )
        cur_pre = int(getattr(backend, "preallocate_rec_slots", 0) or 0)
        self.initial_rec_slots: int = (
            max(cur_pre, int(initial_rec_slots))
            if (initial_rec_slots is not None and int(initial_rec_slots) > 0)
            else cur_pre
        )
        self.active_rec_slots: int = cur_pre

        # Honor fixed slot limits for ALL fixed-pool backends, including pure `PagedRadixBackend`.
        self.hard_max_slots: int = (
            cur_pre
            if (
                self.is_fixed_pool
                and cur_pre > 0
                and isinstance(backend, (PagedRadixBackend, PureRecurrentStaticBackend))
            )
            else 0
        )

        self.max_active_tokens: int = self.explicit_token_cap
        if self.max_active_tokens == 0 and bool(auto_token_budget):
            if self.is_fixed_pool:
                # Fixed-pool backends (`PagedRadixBackend(allow_grow=False)`, `HybridPagedRecurrentBackend`,
                # `PureRecurrentStaticBackend(strict_fixed_slots=True)`) ALREADY enforce exact integer
                # `prealloc_slots` and exact integer `block_pool.num_free_blocks` inside `AdmissionGate`.
                # Computing a coarse heuristic `max_active_tokens` from `rec_equiv_tokens` + `gen_res`
                # double-throttles fixed-pool admission even when slots and KV blocks have headroom.
                # Explicit caller `max_active_tokens > 0` or `VR_WARM_MAX_ACTIVE_TOKENS` still applies.
                self.max_active_tokens = 0
            elif isinstance(backend, PureRecurrentStaticBackend) and self.kv_bytes_per_tok <= 0.0:
                self.max_active_tokens = 0
            else:
                snap = self.vram_probe.query()
                if snap is not None:
                    eff_res = min(max(1.5, self.vram_headroom_gb), max(1.5, snap.total_gib * 0.11))
                    self.max_active_tokens = estimate_token_budget(
                        snap.effective_free_gib,
                        self.kv_bytes_per_tok,
                        reserve_gb=eff_res,
                        utilization=min(0.82, self.vram_watermark_frac - 0.10),
                        min_tokens=max(2048, self.max_new_tokens * 2),
                    )
            warm_tok_raw = os.environ.get("VR_WARM_MAX_ACTIVE_TOKENS", "").strip()
            if warm_tok_raw.isdigit() and int(warm_tok_raw) > 0:
                wt = int(warm_tok_raw)
                self.max_active_tokens = min(self.max_active_tokens, wt) if self.max_active_tokens > 0 else wt

        self.initial_max_active_tokens: int = self.max_active_tokens
        self.token_budget_adjustments: int = 0
        self._clean_refills_since_oom: int = 0
        self._applied_hard_cap: bool = False

    @property
    def kv_blocks(self) -> int:
        if isinstance(self.backend, PagedRadixBackend):
            bp = getattr(self.backend, "block_pool", None)
            if bp is not None:
                return int(bp.num_blocks)
        return 0

    def shrink_rec_slots(
        self,
        *,
        active_count: int = 0,
        ctl: Any | None = None,
        n_done: int = 0,
        phase: str = "",
        cache: Any | None = None,
        executor: Any | None = None,
        shrink_live_cache: bool = False,
        aggressive_empty_halve: bool = False,
    ) -> int:
        """Gently shrink preallocated recurrent slot capacity on genuine `B=1` / decode OOM.

        Target is ALWAYS derived from `cur_pre`:
          - When active slots exist (`active_count > 0`): `max(active_count, cur_pre * 3 // 4)`
            (NEVER `len(active_meta) - 1`!).
          - When empty (`active_count == 0`) on initial pool alloc OOM (`aggressive_empty_halve=True`):
            halves `cur_pre // 2` so oversized initial pools recover in a single retry.
          - Otherwise: `max(1, cur_pre * 3 // 4)` (or `cur_pre - 1` when `cur_pre <= 3`).
        """
        cur_pre = int(getattr(self.backend, "preallocate_rec_slots", 0) or 0)
        if cur_pre <= 1:
            self.active_rec_slots = cur_pre
            return cur_pre

        act_n = max(0, int(active_count))
        if aggressive_empty_halve and act_n == 0:
            new_pre = max(1, cur_pre // 2)
        else:
            gentle = (cur_pre * 3) // 4 if cur_pre >= 4 else (cur_pre - 1)
            new_pre = max(1, gentle)
            if act_n > 0:
                new_pre = max(new_pre, act_n)

        if new_pre < cur_pre:
            self.backend.preallocate_rec_slots = new_pre
            self.active_rec_slots = new_pre
            if self.hard_max_slots > 0:
                self.hard_max_slots = new_pre
                if ctl is not None:
                    self.sync_hard_max_to_ctl(ctl, new_pre, step=n_done, phase=phase)
            if self.max_active_tokens > 0 and isinstance(self.backend, PagedRadixBackend):
                bp = self.backend.block_pool
                cap_tok = max(
                    2048,
                    int(bp.num_blocks) * int(bp.block_size) + new_pre * int(self.rec_equiv_tokens),
                )
                self.max_active_tokens = min(self.max_active_tokens, cap_tok)
            if (
                shrink_live_cache
                and cache is not None
                and isinstance(cache, (HybridPagedRecurrentCache, PureRecurrentStaticCache))
                and cache.current_rec_capacity() > new_pre
            ):
                if executor is not None:
                    executor.invalidate()
                if cache.shrink_rec_capacity(new_pre):
                    clear_cuda(self.device, on_clear=self._on_clear_cuda)
        return int(getattr(self.backend, "preallocate_rec_slots", 0) or 0)

    def tighten_token_budget(self, cur_tok_est: int, factor: float = 0.80) -> None:
        if self.max_active_tokens <= 0:
            return
        floor_tok = max(1024, self.max_new_tokens)
        ref_tok = min(self.max_active_tokens, max(1, int(cur_tok_est))) if cur_tok_est > 0 else self.max_active_tokens
        new_bud = max(floor_tok, int(ref_tok * float(factor)))
        if new_bud < self.max_active_tokens:
            self.max_active_tokens = new_bud
            self.token_budget_adjustments += 1
        self._clean_refills_since_oom = 0

    def maybe_expand_token_budget(self, hit_tok_pause: bool) -> None:
        if self.max_active_tokens <= 0 or not hit_tok_pause:
            return
        if (
            self.is_fixed_pool
            and self.initial_max_active_tokens > 0
            and self.max_active_tokens >= self.initial_max_active_tokens
        ):
            return
        if self.explicit_token_cap > 0 and self.max_active_tokens >= self.explicit_token_cap:
            return
        self._clean_refills_since_oom += 1
        if self._clean_refills_since_oom < 4:
            return
        snap = self.vram_probe.query()
        if snap is None or snap.total_gib <= 0.0:
            return
        if snap.effective_free_gib >= max(self.vram_headroom_gb * 1.5, snap.total_gib * 0.30):
            if self.explicit_token_cap > 0:
                cap_tok = self.explicit_token_cap
            else:
                cap_tok = (
                    max(self.initial_max_active_tokens * 2, self.max_active_tokens)
                    if self.initial_max_active_tokens > 0
                    else self.max_active_tokens * 2
                )
            grown = min(cap_tok, int(self.max_active_tokens * 1.20))
            if grown > self.max_active_tokens:
                self.max_active_tokens = grown
                self.token_budget_adjustments += 1
                self._clean_refills_since_oom = 0

    @staticmethod
    def restore_idle_capacity(
        *,
        backend: Any,
        initial_rec_slots: int,
        persistent_cache: Any | None,
        persistent_executor: Any | None,
        release_persistent_fn: Any,
    ) -> bool:
        """Restore `preallocate_rec_slots` back to `initial_rec_slots` when starting idle `.generate()`.

        Fixes cross-call ratchet: works even when `persistent_cache` is non-None!
          1. Restores `backend.preallocate_rec_slots = initial_rec_slots`.
          2. If `persistent_cache` exists and its physical recurrent capacity was shrunk below
             `initial_rec_slots`, calls `cache.ensure_rec_capacity(initial_rec_slots)` (invalidating
             cached graphs on resize), or releases persistent cache & executor cleanly if unavailable
             so the next call rebuilds at full capacity.
        Returns True if capacity was restored/rebuilt.
        """
        init_slots = int(initial_rec_slots or 0)
        if init_slots <= 0 or not hasattr(backend, "preallocate_rec_slots"):
            return False
        # Only restore when cache is idle/empty (`len(active) == 0`)
        if persistent_cache is not None and len(getattr(persistent_cache, "seq_lens", ())) > 0:
            return False

        cur_slots = int(getattr(backend, "preallocate_rec_slots", 0) or 0)
        cur_phys_cap: int | None = None
        if persistent_cache is not None and callable(getattr(persistent_cache, "current_rec_capacity", None)):
            try:
                cur_phys_cap = int(persistent_cache.current_rec_capacity())
            except Exception:
                cur_phys_cap = None

        needs_slot_restore = cur_slots < init_slots
        needs_cache_restore = (
            persistent_cache is not None
            and (
                (cur_phys_cap is not None and cur_phys_cap < init_slots)
                or (cur_phys_cap is None and needs_slot_restore)
            )
        )
        if not needs_slot_restore and not needs_cache_restore:
            return False

        backend.preallocate_rec_slots = init_slots
        if needs_cache_restore and persistent_cache is not None:
            ensure_fn = getattr(persistent_cache, "ensure_rec_capacity", None)
            ensured = False
            if callable(ensure_fn):
                try:
                    res = ensure_fn(init_slots)
                    ensured = True if res is None else bool(res)
                except Exception:
                    ensured = False
            if ensured:
                if persistent_executor is not None and hasattr(persistent_executor, "invalidate"):
                    try:
                        persistent_executor.invalidate()
                    except Exception:
                        pass
            else:
                release_persistent_fn()
        return True

    def sync_hard_max_to_ctl(
        self,
        ctl: Any | None,
        cap_slots: int,
        *,
        step: int = 0,
        phase: str = "",
        is_fixed: bool | None = None,
    ) -> None:
        """Single clean `BatchControlProtocol.set_hard_max_batch` sync (zero TypeError pyramids)."""
        if ctl is None:
            return
        set_hard = getattr(ctl, "set_hard_max_batch", None)
        if not callable(set_hard):
            return
        cap_i = max(0, int(cap_slots))
        if cap_i > 0:
            self._applied_hard_cap = True
        fp_flag = bool(self.is_fixed_pool) if is_fixed is None else bool(is_fixed)
        try:
            set_hard(cap_i, step=int(step), phase=str(phase), fixed_pool=fp_flag)
        except Exception:
            pass

    @staticmethod
    def poll_ctl(
        ctl: Any,
        *,
        step: int,
        phase: str,
        live_bs: int,
        remaining_items: int,
        active_tokens: int,
        token_budget_pauses: int,
        watermark_pauses: int,
        prompt_len_hint: int,
        tokens_per_sec: float,
        gen_tokens: int,
        decode_steps: int,
        fixed_pool: bool,
    ) -> int:
        """Single clean `BatchControlProtocol.poll_batch` dispatch (zero 6-level TypeError pyramid)."""
        try:
            return int(
                ctl.poll_batch(
                    int(step),
                    phase=str(phase),
                    live_bs=int(live_bs),
                    remaining_items=int(remaining_items),
                    active_tokens=int(active_tokens),
                    token_budget_pauses=int(token_budget_pauses),
                    watermark_pauses=int(watermark_pauses),
                    prompt_len_hint=int(prompt_len_hint),
                    tokens_per_sec=float(tokens_per_sec),
                    gen_tokens=int(gen_tokens),
                    decode_steps=int(decode_steps),
                    fixed_pool=bool(fixed_pool),
                )
            )
        except TypeError:
            return int(ctl.poll_batch(int(step), phase=str(phase)))

    @staticmethod
    def notify_ctl_oom(
        ctl: Any,
        *,
        step: int,
        exc: BaseException,
        torch_mod: Any,
        phase: str,
        active_batch_size: int,
        allow_min_bs_retry: bool = False,
    ) -> int | None:
        """Single clean `BatchControlProtocol.handle_batch_oom` dispatch."""
        try:
            return ctl.handle_batch_oom(
                int(step),
                exc=exc,
                torch_mod=torch_mod,
                phase=str(phase),
                active_batch_size=int(active_batch_size),
                allow_min_bs_retry=bool(allow_min_bs_retry),
            )
        except TypeError:
            return ctl.handle_batch_oom(
                int(step),
                exc=exc,
                torch_mod=torch_mod,
                phase=str(phase),
                active_batch_size=int(active_batch_size),
            )


__all__ = ["PoolCapacityController"]
