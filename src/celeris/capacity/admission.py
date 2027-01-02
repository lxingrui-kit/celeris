"""Single pure admission decision gate (`celeris.capacity.admission`).

Unifies:
  1. **Fixed-pool integer admission** (ZERO per-slot `mem_get_info` calls in fixed-pool mode!):
     pure O(1) integer slot limit + integer KV block availability checks.
  2. **Dynamic headroom & projected-bucket admission** for dynamic (`allow_grow=True` / standard) backends.
  3. **Token-budget admission** when `max_active_tokens > 0`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from celeris.capacity.pool_controller import PoolCapacityController
from celeris.capacity.vram_probe import VramSnapshot
from celeris.paged_radix import (
    HybridPagedRecurrentBackend,
    HybridPagedRecurrentCache,
    PagedRadixBackend,
    PureRecurrentStaticBackend,
    PureRecurrentStaticCache,
)


_GIB = float(1024 ** 3)


@dataclass(frozen=True, slots=True)
class AdmissionDecision:
    """Result of a single admission check."""

    allowed: bool
    reason: str = ""


class AdmissionGate:
    """Pure decision gate for admitting new slots into continuous-batching decode."""

    def __init__(
        self,
        pool_ctl: PoolCapacityController,
        *,
        has_custom_vram_fn: bool = False,
    ) -> None:
        self.pool_ctl = pool_ctl
        self.has_custom_vram_fn = bool(has_custom_vram_fn)

    def has_vram_headroom(self, vram_snap: VramSnapshot | tuple[float, float, float] | None) -> bool:
        """Check whether current VRAM headroom permits admitting another slot."""
        return self.check_vram_headroom_for(
            self.pool_ctl.backend,
            vram_snap,
            vram_watermark_frac=self.pool_ctl.vram_watermark_frac,
            vram_headroom_gb=self.pool_ctl.vram_headroom_gb,
            kv_bytes_per_tok=self.pool_ctl.kv_bytes_per_tok,
            has_custom_vram_fn=self.has_custom_vram_fn,
        )

    @staticmethod
    def check_vram_headroom_for(
        backend: Any,
        vram_snap: VramSnapshot | tuple[float, float, float] | None,
        *,
        vram_watermark_frac: float = 0.92,
        vram_headroom_gb: float = 4.0,
        kv_bytes_per_tok: float = 1.0,
        has_custom_vram_fn: bool = False,
    ) -> bool:
        """Pure stateless VRAM headroom decision usable by both `AdmissionGate` and unit tests."""
        is_fixed_paged = isinstance(backend, PagedRadixBackend) and (not bool(backend.block_pool.allow_grow))
        is_fixed_pure = isinstance(backend, PureRecurrentStaticBackend) and bool(
            getattr(backend, "strict_fixed_slots", False)
        )
        if is_fixed_paged or is_fixed_pure:
            if is_fixed_paged and int(backend.block_pool.num_free_blocks) <= 0:
                return False
            if vram_snap is not None and (not has_custom_vram_fn):
                raw_free_gib = (
                    float(vram_snap.raw_free_gib)
                    if isinstance(vram_snap, VramSnapshot)
                    else float(vram_snap[0])
                )
                if raw_free_gib < 0.25:
                    return False
            return True

        if vram_snap is None:
            return True
        if isinstance(vram_snap, VramSnapshot):
            raw_free_gib = float(vram_snap.raw_free_gib)
            pool_free_gib = float(vram_snap.pool_free_gib)
            tot_gib = float(vram_snap.total_gib)
        else:
            raw_free_gib, pool_free_gib, tot_gib = (
                float(vram_snap[0]),
                float(vram_snap[1]),
                float(vram_snap[2]),
            )

        free_gib = raw_free_gib + pool_free_gib
        wm = float(vram_watermark_frac)
        eff_headroom = min(float(vram_headroom_gb), max(0.75, tot_gib * (1.0 - wm)))
        if float(kv_bytes_per_tok) <= 0.0 and isinstance(backend, PureRecurrentStaticBackend):
            eff_headroom = min(eff_headroom, max(0.55, tot_gib * 0.08))
        min_free = max(eff_headroom, tot_gib * (1.0 - wm))
        if free_gib < min_free:
            return False
        if isinstance(backend, PagedRadixBackend) and (not has_custom_vram_fn):
            if raw_free_gib < min(0.5, eff_headroom):
                return False
        return True

    def can_admit(
        self,
        *,
        n_total_after: int,
        extra_staged: int,
        next_prompt_toks: int,
        staged_prompt_lens: list[int],
        cur_active_tokens: int,
        next_slot_token_cost: int,
        executor: Any,
        cache: Any | None,
        vram_snap: VramSnapshot | None = None,
        pending_micro_blks: int = 0,
        next_prompt_lens: list[int] | None = None,
    ) -> AdmissionDecision:
        """Pure unified admission decision for single-slot, atomic `coupled_group`, or micro-batch growth."""
        ctl = self.pool_ctl
        backend = ctl.backend

        # 1) Hard slot cap (covers PagedRadixBackend, HybridPagedRecurrentBackend, PureRecurrentStaticBackend)
        if ctl.hard_max_slots > 0 and n_total_after > ctl.hard_max_slots:
            return AdmissionDecision(False, "hard_slot_cap")

        if n_total_after <= 1:
            return AdmissionDecision(True, "")

        # 2) Fixed-pool integer admission (ZERO per-slot mem_get_info!)
        is_fixed_paged = isinstance(backend, PagedRadixBackend) and (not bool(backend.block_pool.allow_grow))
        is_fixed_pure = isinstance(backend, PureRecurrentStaticBackend) and bool(
            getattr(backend, "strict_fixed_slots", False)
        )
        if is_fixed_paged or is_fixed_pure:
            prealloc_slots = int(getattr(backend, "preallocate_rec_slots", 0) or 0)
            if prealloc_slots > 0 and n_total_after > prealloc_slots:
                return AdmissionDecision(False, "hard_slot_cap")
            if is_fixed_paged:
                bp = backend.block_pool
                if int(bp.num_free_blocks) <= 0:
                    return AdmissionDecision(False, "kv_blocks")
                bs_blk = max(1, int(bp.block_size))
                staged_blks = sum((max(1, int(pl)) + bs_blk - 1) // bs_blk for pl in staged_prompt_lens)
                if next_prompt_lens is not None:
                    next_blks = sum((max(1, int(pl)) + bs_blk - 1) // bs_blk for pl in next_prompt_lens)
                else:
                    next_blks = (max(1, int(next_prompt_toks)) + bs_blk - 1) // bs_blk
                need_blks = staged_blks + max(0, int(pending_micro_blks)) + next_blks
                per_slot_gen_blks = max(1, min(4, (min(ctl.max_new_tokens, 64) + bs_blk - 1) // bs_blk))
                decode_reserve_blks = min(
                    max(2, int(bp.num_blocks) // 8),
                    n_total_after * per_slot_gen_blks,
                )
                if int(bp.num_free_blocks) < need_blks + decode_reserve_blks:
                    return AdmissionDecision(False, "kv_blocks")
            if ctl.max_active_tokens > 0 and (cur_active_tokens + next_slot_token_cost) > ctl.max_active_tokens:
                return AdmissionDecision(False, "token_budget")
            return AdmissionDecision(True, "")

        # 3) Dynamic backend: live VRAM headroom + projected bucket growth
        if not self.has_vram_headroom(vram_snap):
            return AdmissionDecision(False, "vram_headroom")

        if vram_snap is not None:
            raw_free_b = float(vram_snap.raw_free_gib) * _GIB
            tot_gib = float(vram_snap.total_gib)
            reserve_b = min(max(0.65, ctl.vram_headroom_gb), max(0.65, tot_gib * 0.09)) * _GIB
            rec_raw_b = ctl.rec_bytes_per_slot / 1.25 if ctl.rec_bytes_per_slot > 0.0 else 0.0
            kv_raw_b = ctl.kv_bytes_per_tok / 1.25 if ctl.kv_bytes_per_tok > 0.0 else 0.0
            if next_prompt_lens is not None:
                n_grp = max(1, len(next_prompt_lens))
                tot_kv_toks = float(sum(max(0, int(pl)) for pl in next_prompt_lens))
                # Account for all pending micro slots (`extra_staged` may exceed `n_grp` during micro-batch packing)
                avg_tok = tot_kv_toks / float(n_grp)
                proj_new_b = float(max(0, extra_staged)) * rec_raw_b + (
                    tot_kv_toks + float(max(0, extra_staged - n_grp)) * avg_tok
                ) * kv_raw_b
            else:
                proj_new_b = float(max(0, extra_staged)) * (rec_raw_b + float(max(0, next_prompt_toks)) * kv_raw_b)
            bucket_b = executor.bucket_for(n_total_after)
            prealloc_slots = int(getattr(backend, "preallocate_rec_slots", 0) or 0)
            if rec_raw_b > 0.0 and isinstance(backend, (HybridPagedRecurrentBackend, PureRecurrentStaticBackend)):
                cur_cap = (
                    cache.current_rec_capacity()
                    if isinstance(cache, (HybridPagedRecurrentCache, PureRecurrentStaticCache))
                    else 0
                )
                target_cap = max(bucket_b, prealloc_slots)
                if target_cap > cur_cap:
                    proj_new_b += float(target_cap) * rec_raw_b
            if getattr(executor.stats, "active_mode", "eager") == "full":
                graphs_map = getattr(executor, "_graphs", None)
                already_cap = isinstance(graphs_map, dict) and any(k[0] == bucket_b for k in graphs_map)
                if not already_cap:
                    graph_base_b = min(384.0 * (1024.0 ** 2), max(32.0 * (1024.0 ** 2), tot_gib * 0.02 * _GIB))
                    proj_new_b += graph_base_b + float(bucket_b) * ctl.decode_act_bytes_per_slot * 1.25
            if (raw_free_b - proj_new_b) < reserve_b:
                return AdmissionDecision(False, "projected_bucket")

        # 4) Token budget check
        if ctl.max_active_tokens > 0 and (cur_active_tokens + next_slot_token_cost) > ctl.max_active_tokens:
            return AdmissionDecision(False, "token_budget")

        return AdmissionDecision(True, "")


__all__ = ["AdmissionDecision", "AdmissionGate"]
