"""HybridPagedRecurrentCache and HybridPagedRecurrentBackend."""
from __future__ import annotations

from typing import Any, Sequence
import weakref

try:
    import torch as _torch  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional dependency
    _torch = None  # type: ignore[assignment]

from celeris.paged.attention import register_paged_attention
from celeris.paged.block_pool import KVBlockPool, RadixPrefixTree, resolve_kv_dtype
from celeris.paged.radix_cache import PagedRadixBackend, PagedRadixCache, _PagedRadixLayer
from celeris.paged.recurrent_pool import (
    RecurrentPoolMixin,
    _DummyEmptyCacheLayer,
    _HybridParallelLayer,
    _HybridStaticRecurrentLayer,
)
from celeris.state_tree import BatchedCacheSlice, extract_layer_leaves
from celeris.triton_paged_attn import FlashInferBatchedPagedRunner


class HybridPagedRecurrentCache(RecurrentPoolMixin, PagedRadixCache):
    """Unified Hybrid FullAttn-Paged + Static-Address Recurrent Cache enabling Hybrid Full CUDA Graphs."""

    def __init__(
        self,
        pool: KVBlockPool,
        *,
        n_total_layers: int,
        full_attn_layer_indices: Sequence[int],
        recurrent_layer_indices: Sequence[int],
        block_tables: list[list[int]] | None = None,
        seq_lens: list[int] | None = None,
    ) -> None:
        super().__init__(pool, block_tables=block_tables, seq_lens=seq_lens)
        self.n_total_layers = int(n_total_layers)
        self.full_attn_layer_indices: tuple[int, ...] = tuple(int(i) for i in full_attn_layer_indices)
        self.recurrent_layer_indices: tuple[int, ...] = tuple(int(i) for i in recurrent_layer_indices)
        self._full_layer_to_pool: dict[int, int] = {
            li: idx for idx, li in enumerate(self.full_attn_layer_indices)
        }
        self._rec_set: frozenset[int] = frozenset(self.recurrent_layer_indices)
        layers: list[Any] = []
        self_wref = weakref.ref(self)

        def _on_rec_realloc() -> None:
            c = self_wref()
            if c is not None:
                c.addr_version += 1

        for li in range(self.n_total_layers):
            in_full = li in self._full_layer_to_pool
            in_rec = li in self._rec_set
            if in_full and in_rec:
                layers.append(_HybridParallelLayer(self, self._full_layer_to_pool[li], on_realloc=_on_rec_realloc))
            elif in_full:
                layers.append(_PagedRadixLayer(self, self._full_layer_to_pool[li]))
            elif in_rec:
                layers.append(_HybridStaticRecurrentLayer(pool.device, on_realloc=_on_rec_realloc))
            else:
                layers.append(_DummyEmptyCacheLayer())
        self.layers = layers
        self._b1_rec_snap_buf: dict[int, tuple[dict[Any, Any], dict[Any, Any]]] | None = None

    def pool_layer_index(self, layer_idx: int) -> int:
        return self._full_layer_to_pool.get(int(layer_idx), -1)

    def get_conv_state(self, layer_idx: int, state_idx: int = 0) -> Any | None:
        lyr = self.layers[layer_idx]
        if state_idx == 0 and hasattr(lyr, "get_state_value"):
            return lyr.get_state_value("conv")
        has_c = getattr(lyr, "_has_conv_state", None)
        if isinstance(has_c, dict):
            return lyr.conv_states.get(state_idx) if has_c.get(state_idx, False) else None
        if getattr(lyr, "has_previous_state", {}).get(state_idx, False):
            return lyr.conv_states.get(state_idx)
        return None

    def update_conv_state(self, conv_states: Any, layer_idx: int, state_idx: int = 0, **kwargs: Any) -> Any:
        return self.layers[layer_idx].update_conv_state(conv_states, state_idx=state_idx, **kwargs)

    def get_recurrent_state(self, layer_idx: int, state_idx: int = 0) -> Any | None:
        lyr = self.layers[layer_idx]
        if state_idx == 0 and hasattr(lyr, "get_state_value"):
            return lyr.get_state_value("rec")
        has_r = getattr(lyr, "_has_rec_state", None)
        if isinstance(has_r, dict):
            return lyr.recurrent_states.get(state_idx) if has_r.get(state_idx, False) else None
        if getattr(lyr, "has_previous_state", {}).get(state_idx, False):
            return lyr.recurrent_states.get(state_idx)
        return None

    def update_recurrent_state(self, recurrent_states: Any, layer_idx: int, state_idx: int = 0, **kwargs: Any) -> Any:
        return self.layers[layer_idx].update_recurrent_state(recurrent_states, state_idx=state_idx, **kwargs)

    def is_recording_past(self, layer_idx: int) -> bool:
        return bool(getattr(self.layers[layer_idx], "record_past", False))

    def get_recurrent_states_to_keep(self, layer_idx: int | None = None) -> int:
        return 0

    def increase_count(self, layer_idx: int, state_idx: int = 0) -> None:
        lyr = self.layers[layer_idx]
        if hasattr(lyr, "increase_count"):
            lyr.increase_count(state_idx)

    def has_previous_state(self, layer_idx: int | None = None, state_idx: int | None = None) -> bool:
        if layer_idx is None:
            if not self.recurrent_layer_indices:
                return False
            layer_idx = self.recurrent_layer_indices[-1]
        lyr = self.layers[layer_idx]
        hp = getattr(lyr, "has_previous_state", None)
        if not isinstance(hp, dict):
            return False
        if state_idx is None:
            return all(hp.values()) if hp else False
        return bool(hp.get(state_idx, False))

    def begin_step(
        self,
        active_mask: Sequence[bool] | None = None,
        *,
        step_len: int = 1,
        bucket_b: int | None = None,
        need_rec_snapshot: bool = False,
    ) -> tuple[list[int], dict[int, tuple[dict[Any, Any], dict[Any, Any]]] | None]:
        kv_snap = super().begin_step(active_mask, step_len=step_len, bucket_b=bucket_b)
        pad_b = self._step_bucket_b
        cur_b = len(self.seq_lens)
        any_grew = False
        for li in self.recurrent_layer_indices:
            if self.layers[li].bind_bucket(pad_b):
                any_grew = True
        if any_grew:
            self.version += 1
        rec_snap = self.snapshot_recurrent(cur_b) if need_rec_snapshot else None
        return kv_snap, rec_snap

    def rollback_to(self, snapshot: Any) -> None:
        if isinstance(snapshot, tuple) and len(snapshot) == 2 and isinstance(snapshot[0], list):
            kv_snap, rec_snap = snapshot
            super().rollback_to(kv_snap)
            self.restore_recurrent_inplace(rec_snap)
            return
        super().rollback_to(snapshot)

    def shrink(self, keep_idx: Any) -> None:
        keep_py = keep_idx.tolist() if hasattr(keep_idx, "tolist") else [int(x) for x in keep_idx]
        super().shrink(keep_idx)
        for li in self.recurrent_layer_indices:
            self.layers[li].shrink_inplace(keep_py)

    def release_all(self) -> None:
        self._b1_rec_snap_buf = None
        for li in self.recurrent_layer_indices:
            if li < len(self.layers):
                self.layers[li].release()
        super().release_all()

    def extract_slot_cache(
        self,
        slot_idx: int,
        *,
        target_device: Any | None = None,
        trim_tokens: int = 0,
        rec_snapshot: Any | None = None,
        snapshot_slot_idx: int | None = None,
    ) -> Any:
        """Extract a standalone `B=1` HF `DynamicCache` for `slot_idx` (FullAttn KV + recurrent/conv states).

        For lightweight O(1) rollback: pass `rec_snapshot` captured via `snapshot_recurrent_states(...)`
        before the step(s) and `trim_tokens >= 1` — historical FullAttn KV is sliced directly from live
        GPU paged blocks while recurrent/conv states are injected from `rec_snapshot` (ZERO full-KV copy!).
        """
        torch = _torch
        if torch is None:
            import torch  # type: ignore[import-not-found]
        from transformers.cache_utils import DynamicCache, DynamicLayer  # type: ignore[import-not-found]

        si = int(slot_idx)
        if si < 0 or si >= len(self.seq_lens):
            raise IndexError(f"slot_idx={si} out of range for HybridPagedRecurrentCache(n_slots={len(self.seq_lens)})")
        trim = int(trim_tokens)
        if trim < 0:
            raise ValueError(f"trim_tokens must be >= 0, got {trim}")
        if trim > 0 and rec_snapshot is None and self.recurrent_layer_indices:
            raise ValueError(
                "Cannot roll back recurrent/conv layers (trim_tokens > 0) without `rec_snapshot`: "
                "capture an O(1) snapshot via `cache.snapshot_recurrent_states(...)` before the step "
                "and pass `rec_snapshot=snap`."
            )
        rec_si = si
        snap_layers: dict[int, tuple[dict[Any, Any], dict[Any, Any]]] | None = None
        if rec_snapshot is not None:
            if hasattr(rec_snapshot, "sync"):
                rec_snapshot.sync()
            rec_si = si if snapshot_slot_idx is None else int(snapshot_slot_idx)
            if rec_si < 0 or rec_si >= int(rec_snapshot.n_slots):
                raise IndexError(
                    f"snapshot_slot_idx={rec_si} out of range for RecurrentStateSnapshot(n_slots={rec_snapshot.n_slots})"
                )
            snap_layers = rec_snapshot.layer_states

        seq_l = max(0, int(self.seq_lens[si]) - trim)
        bids = self.block_tables[si]
        tdev = torch.device(target_device) if target_device is not None else None

        out = DynamicCache()
        new_layers: list[Any] = []
        for li in range(self.n_total_layers):
            pool_idx = self._full_layer_to_pool.get(li, -1)
            in_rec = li in self._rec_set
            l_snap = snap_layers.get(li) if (in_rec and snap_layers is not None) else None
            if pool_idx >= 0 and in_rec:
                eff_l_seq = max(0, self.slot_layer_seq_len(pool_idx, si) - trim)
                k_one, v_one = self._materialize_slot_kv(pool_idx, bids, eff_l_seq, tdev)
                rec_lyr = self.layers[li].extract_hf_layer(
                    rec_si, seq_len=seq_l, target_device=tdev, layer_snap=l_snap
                )
                try:
                    from transformers.cache_utils import LinearAttentionAndFullAttentionLayer as _LAFALayer  # type: ignore[import-not-found]

                    pl = _LAFALayer(number_of_states=self.layers[li].number_of_states)
                    pl.keys = k_one
                    pl.values = v_one
                    pl.dtype = k_one.dtype
                    pl.device = k_one.device
                    pl.is_initialized = True
                    pl.conv_states = rec_lyr.conv_states
                    pl.recurrent_states = rec_lyr.recurrent_states
                    pl.is_conv_states_initialized = rec_lyr.is_conv_states_initialized
                    pl.is_recurrent_states_initialized = rec_lyr.is_recurrent_states_initialized
                    pl.has_previous_state = rec_lyr.has_previous_state
                    pl.conv_kernel_size = rec_lyr.conv_kernel_size
                    pl.cumulative_length_linear = rec_lyr.cumulative_length_linear
                    new_layers.append(pl)
                except Exception:
                    rec_lyr.keys = k_one
                    rec_lyr.values = v_one
                    rec_lyr.is_initialized = True
                    new_layers.append(rec_lyr)
            elif pool_idx >= 0:
                eff_l_seq = max(0, self.slot_layer_seq_len(pool_idx, si) - trim)
                k_one, v_one = self._materialize_slot_kv(pool_idx, bids, eff_l_seq, tdev)
                dl = DynamicLayer()
                dl.keys = k_one
                dl.values = v_one
                dl.dtype = k_one.dtype
                dl.device = k_one.device
                dl.is_initialized = True
                new_layers.append(dl)
            elif in_rec:
                new_layers.append(
                    self.layers[li].extract_hf_layer(
                        rec_si, seq_len=seq_l, target_device=tdev, layer_snap=l_snap
                    )
                )
            else:
                new_layers.append(DynamicLayer())
        out.layers = new_layers
        return out

    def extract_slot_rollback_cache(
        self,
        slot_idx: int,
        *,
        rec_snapshot: Any | None = None,
        rollback_tokens: int | None = None,
        snapshot_slot_idx: int | None = None,
        target_device: Any | None = None,
    ) -> Any:
        """Extract a standalone `B=1` rolled-back `DynamicCache` combining live trimmed KV + `rec_snapshot`."""
        eff_trim = self._resolve_rollback_trim(
            slot_idx,
            rec_snapshot=rec_snapshot,
            rollback_tokens=rollback_tokens,
            snapshot_slot_idx=snapshot_slot_idx,
        )
        return self.extract_slot_cache(
            slot_idx,
            target_device=target_device,
            trim_tokens=eff_trim,
            rec_snapshot=rec_snapshot,
            snapshot_slot_idx=snapshot_slot_idx,
        )

    def extract_batch_cache(
        self,
        slot_indices: Sequence[int] | Any,
        *,
        target_device: Any | None = None,
        trim_tokens: int | Sequence[int] = 0,
        rec_snapshot: Any | None = None,
        snapshot_slot_indices: Sequence[int] | None = None,
    ) -> Any:
        """Extract a single right-padded `B=K` HF `DynamicCache` + decode masks for `slot_indices`."""
        torch = _torch
        if torch is None:
            import torch  # type: ignore[import-not-found]
        from transformers.cache_utils import DynamicCache, DynamicLayer  # type: ignore[import-not-found]
        from celeris.paged.recurrent_pool import BatchedExtractedCache, _build_batched_decode_masks

        idxs, trims = self._normalize_batch_slots_and_trims(slot_indices, trim_tokens)
        if not idxs:
            raise ValueError("slot_indices must be non-empty")
        if any(tr > 0 for tr in trims) and rec_snapshot is None and self.recurrent_layer_indices:
            raise ValueError(
                "Cannot roll back recurrent/conv layers (trim_tokens > 0) without `rec_snapshot`: "
                "capture an O(1) snapshot via `cache.snapshot_recurrent_states(...)` before the step "
                "and pass `rec_snapshot=snap`."
            )
        rec_idxs_sel = list(idxs)
        snap_layers: dict[int, tuple[dict[Any, Any], dict[Any, Any]]] | None = None
        if rec_snapshot is not None:
            if hasattr(rec_snapshot, "sync"):
                rec_snapshot.sync()
            rec_idxs_sel = list(idxs) if snapshot_slot_indices is None else [int(x) for x in snapshot_slot_indices]
            if len(rec_idxs_sel) != len(idxs):
                raise ValueError(
                    f"snapshot_slot_indices length {len(rec_idxs_sel)} != len(slot_indices) {len(idxs)}"
                )
            for rsi in rec_idxs_sel:
                if rsi < 0 or rsi >= int(rec_snapshot.n_slots):
                    raise IndexError(
                        f"snapshot_slot_idx={rsi} out of range for RecurrentStateSnapshot(n_slots={rec_snapshot.n_slots})"
                    )
            snap_layers = rec_snapshot.layer_states

        tdev = torch.device(target_device) if target_device is not None else self.pool.device
        eff_seq_lens = [max(0, int(self.seq_lens[si]) - tr) for si, tr in zip(idxs, trims)]
        max_kv_len = max(eff_seq_lens) if eff_seq_lens else 0

        out = DynamicCache()
        new_layers: list[Any] = []
        for li in range(self.n_total_layers):
            pool_idx = self._full_layer_to_pool.get(li, -1)
            in_rec = li in self._rec_set
            l_snap = snap_layers.get(li) if (in_rec and snap_layers is not None) else None
            if pool_idx >= 0 and in_rec:
                layer_lens = [max(0, self.slot_layer_seq_len(pool_idx, si) - tr) for si, tr in zip(idxs, trims)]
                l_max = max(layer_lens) if layer_lens else 0
                k_b, v_b = self._materialize_batch_kv(pool_idx, idxs, layer_lens, l_max, tdev)
                rec_lyr = self.layers[li].extract_hf_layer_batch(
                    rec_idxs_sel, seq_len=max_kv_len, target_device=tdev, layer_snap=l_snap
                )
                try:
                    from transformers.cache_utils import LinearAttentionAndFullAttentionLayer as _LAFALayer  # type: ignore[import-not-found]

                    pl = _LAFALayer(number_of_states=self.layers[li].number_of_states)
                    pl.keys = k_b
                    pl.values = v_b
                    pl.dtype = k_b.dtype
                    pl.device = k_b.device
                    pl.is_initialized = True
                    pl.conv_states = rec_lyr.conv_states
                    pl.recurrent_states = rec_lyr.recurrent_states
                    pl.is_conv_states_initialized = rec_lyr.is_conv_states_initialized
                    pl.is_recurrent_states_initialized = rec_lyr.is_recurrent_states_initialized
                    pl.has_previous_state = rec_lyr.has_previous_state
                    pl.conv_kernel_size = rec_lyr.conv_kernel_size
                    pl.cumulative_length_linear = rec_lyr.cumulative_length_linear
                    new_layers.append(pl)
                except Exception:
                    rec_lyr.keys = k_b
                    rec_lyr.values = v_b
                    rec_lyr.is_initialized = True
                    new_layers.append(rec_lyr)
            elif pool_idx >= 0:
                layer_lens = [max(0, self.slot_layer_seq_len(pool_idx, si) - tr) for si, tr in zip(idxs, trims)]
                l_max = max(layer_lens) if layer_lens else 0
                k_b, v_b = self._materialize_batch_kv(pool_idx, idxs, layer_lens, l_max, tdev)
                dl = DynamicLayer()
                dl.keys = k_b
                dl.values = v_b
                dl.dtype = k_b.dtype
                dl.device = k_b.device
                dl.is_initialized = True
                new_layers.append(dl)
            elif in_rec:
                new_layers.append(
                    self.layers[li].extract_hf_layer_batch(
                        rec_idxs_sel, seq_len=max_kv_len, target_device=tdev, layer_snap=l_snap
                    )
                )
            else:
                new_layers.append(DynamicLayer())
        out.layers = new_layers
        attn_2d, cpos, pos_1d = _build_batched_decode_masks(eff_seq_lens, max_kv_len, tdev)
        return BatchedExtractedCache(
            cache=out,
            seq_lens=eff_seq_lens,
            max_kv_len=max_kv_len,
            attention_mask_2d=attn_2d,
            cache_position=cpos,
            position_ids_1d=pos_1d,
        )

    def extract_batch_rollback_cache(
        self,
        slot_indices: Sequence[int] | Any,
        *,
        rec_snapshot: Any | None = None,
        rollback_tokens: int | Sequence[int] | None = None,
        snapshot_slot_indices: Sequence[int] | None = None,
        target_device: Any | None = None,
    ) -> Any:
        """Extract a single right-padded `B=K` rolled-back `DynamicCache` combining live KV + `rec_snapshot`."""
        idxs = (
            [int(x) for x in slot_indices.tolist()]
            if hasattr(slot_indices, "tolist")
            else [int(x) for x in slot_indices]
        )
        if not idxs:
            raise ValueError("slot_indices must be non-empty")
        snap_idxs = list(idxs) if snapshot_slot_indices is None else [int(x) for x in snapshot_slot_indices]
        if len(snap_idxs) != len(idxs):
            raise ValueError(f"snapshot_slot_indices length {len(snap_idxs)} != len(slot_indices) {len(idxs)}")
        if rollback_tokens is None:
            trims = [
                self._resolve_rollback_trim(si, rec_snapshot=rec_snapshot, rollback_tokens=None, snapshot_slot_idx=ssi)
                for si, ssi in zip(idxs, snap_idxs)
            ]
        elif isinstance(rollback_tokens, int):
            trims = [int(rollback_tokens)] * len(idxs)
        else:
            trims = [int(x) for x in rollback_tokens]
        return self.extract_batch_cache(
            idxs,
            target_device=target_device,
            trim_tokens=trims,
            rec_snapshot=rec_snapshot,
            snapshot_slot_indices=snap_idxs,
        )


class HybridPagedRecurrentBackend(RecurrentPoolMixin, PagedRadixBackend):
    """`CacheBackend` combining Paged FullAttn KV + Static-Address Recurrent Pool for Hybrid Full CUDA Graphs."""

    def __init__(
        self,
        model_adapter: Any,
        *,
        device: Any,
        dtype: Any | None = None,
        kv_dtype: str | Any | None = None,
        block_size: int = 16,
        num_blocks: int = 256,
        allow_grow: bool = True,
        preallocate_rec_slots: int = 0,
        strict_fixed_slots: bool | None = None,
    ) -> None:
        self.adapter = model_adapter
        self.device = device
        self.block_size = max(1, int(block_size))
        self.preallocate_rec_slots = max(0, int(preallocate_rec_slots))
        self.strict_fixed_slots = (
            bool(strict_fixed_slots)
            if strict_fixed_slots is not None
            else bool((not allow_grow) and self.preallocate_rec_slots > 0)
        )
        self.full_attn_layer_indices: tuple[int, ...] = tuple(
            getattr(model_adapter, "full_attn_layer_indices", ())
        )
        self.recurrent_layer_indices: tuple[int, ...] = tuple(
            getattr(model_adapter, "recurrent_layer_indices", ())
        )
        if not self.full_attn_layer_indices:
            raise ValueError("HybridPagedRecurrentBackend requires at least one FullAttn layer")
        model_dtype = dtype if dtype is not None else next(model_adapter.inner.parameters()).dtype
        eff_kv_dtype = resolve_kv_dtype(kv_dtype, model_dtype)
        self.block_pool = KVBlockPool(
            n_layers=len(self.full_attn_layer_indices),
            n_kv_heads=model_adapter.n_kv_heads,
            head_dim=model_adapter.head_dim,
            block_size=self.block_size,
            num_blocks=num_blocks,
            dtype=eff_kv_dtype,
            device=device,
            allow_grow=allow_grow,
        )
        self.radix_tree = RadixPrefixTree(self.block_pool)
        self._orig_attn_impls: list[tuple[Any, Any]] = []
        self._bound_modules: list[Any] = []
        self._fi_runner: FlashInferBatchedPagedRunner | None = None
        self._hooks_suspended: bool = False
        register_paged_attention()

    def _create_empty_cache(self) -> HybridPagedRecurrentCache:
        return HybridPagedRecurrentCache(
            self.block_pool,
            n_total_layers=self.adapter.n_layers,
            full_attn_layer_indices=self.full_attn_layer_indices,
            recurrent_layer_indices=self.recurrent_layer_indices,
        )

    @staticmethod
    def _unwrap_slot_payload(payload: Any) -> tuple[Any, int, int]:
        """Unwrap `BatchedCacheSlice` into `(base_cache, row_idx, pad_left)` cleanly."""
        if isinstance(payload, BatchedCacheSlice):
            return payload.cache, int(payload.row_idx), max(0, int(getattr(payload, "pad_left", 0) or 0))
        return payload, 0, 0

    def splice(
        self,
        cache: HybridPagedRecurrentCache | None,
        new_slots: list[Any],
        *,
        flush_tail: bool,
        max_tail_extra: int,
        min_rec_cap: int = 0,
    ) -> tuple[HybridPagedRecurrentCache, int]:
        _ = (flush_tail, max_tail_extra)
        created_cache = cache is None
        if cache is None:
            cache = self._create_empty_cache()
        existing_b = len(cache.seq_lens)
        if self.strict_fixed_slots and self.preallocate_rec_slots > 0:
            if existing_b + len(new_slots) > self.preallocate_rec_slots:
                raise RuntimeError(
                    f"Fixed recurrent slot pool full: {existing_b}+{len(new_slots)} > "
                    f"preallocate_rec_slots={self.preallocate_rec_slots} (strict fixed-pool forbids growth)"
                )
        bs = self.block_size
        slot_payloads: list[Any] = []
        any_grew = False
        try:
            for slot in new_slots:
                raw_pl = slot.payload
                slot_payloads.append(raw_pl)
                base_c, row_i, pad_l = self._unwrap_slot_payload(raw_pl)
                sc_layers = getattr(base_c, "layers", None)
                if sc_layers is None:
                    raise TypeError(
                        "HybridPagedRecurrentBackend expects each PrefilledSlot.payload to be a hybrid Cache or BatchedCacheSlice"
                    )
                layer_lens = [
                    max(0, int(sc_layers[li].keys.shape[2]) - pad_l) for li in self.full_attn_layer_indices
                ]
                is_hetero = len(set(layer_lens)) > 1
                seq_l = max(layer_lens) if layer_lens else 0
                total_blks = (seq_l + bs - 1) // bs if seq_l > 0 else 0
                bids = self.block_pool.alloc(total_blks) if total_blks > 0 else []
                import torch  # type: ignore[import-not-found]

                bids_gpu = (
                    torch.tensor(bids, dtype=torch.int32, device=self.device)
                    if bids
                    else None
                )
                try:
                    for pool_idx, li in enumerate(self.full_attn_layer_indices):
                        k_l = sc_layers[li].keys
                        v_l = sc_layers[li].values
                        l_seq = layer_lens[pool_idx]
                        if l_seq > 0:
                            k_sl = k_l[row_i, :, pad_l : pad_l + l_seq, :]
                            v_sl = v_l[row_i, :, pad_l : pad_l + l_seq, :]
                            if k_sl.device != self.device:
                                k_sl = k_sl.to(device=self.device)
                            if v_sl.device != self.device:
                                v_sl = v_sl.to(device=self.device)
                            self.block_pool.write_slot_tokens(
                                pool_idx,
                                bids,
                                0,
                                k_sl,
                                v_sl,
                                bids_gpu=bids_gpu,
                            )
                except BaseException:
                    if bids:
                        self.block_pool.release(bids)
                    raise
                if is_hetero or cache.layer_seq_lens is not None:
                    l_rows = cache.enable_hetero_layer_lens()
                    for pool_idx, l_seq in enumerate(layer_lens):
                        l_rows[pool_idx].append(int(l_seq))
                cache.block_tables.append(bids)
                cache.seq_lens.append(seq_l)

            if self.strict_fixed_slots and self.preallocate_rec_slots > 0:
                eff_min_cap = int(self.preallocate_rec_slots)
            else:
                eff_min_cap = max(int(min_rec_cap or 0), int(getattr(self, "preallocate_rec_slots", 0)))
            for li in self.recurrent_layer_indices:
                src_lyrs: list[Any] = []
                for pl in slot_payloads:
                    if isinstance(pl, BatchedCacheSlice):
                        c_l, r_l, _a, s_m = extract_layer_leaves(pl, li)
                        src_lyrs.append((c_l, r_l, s_m))
                    else:
                        src_lyrs.append(pl.layers[li])
                if cache.layers[li].ingest_slots(existing_b, src_lyrs, min_cap_b=eff_min_cap):
                    any_grew = True
        except BaseException:
            if created_cache:
                cache.release_all()
            else:
                for bt in cache.block_tables[existing_b:]:
                    self.block_pool.release(bt)
                del cache.block_tables[existing_b:]
                del cache.seq_lens[existing_b:]
                if cache.layer_seq_lens is not None:
                    for l_row in cache.layer_seq_lens:
                        del l_row[existing_b:]
                    cache._step_start_layer_lens = [list(r) for r in cache.layer_seq_lens]
                cache._step_start_lens = list(cache.seq_lens)
                for li in self.recurrent_layer_indices:
                    lyr = cache.layers[li]
                    lyr._active_b = existing_b
                    lyr._pad_needs_zero = True
                    if existing_b > 0 and lyr._cap_b >= existing_b:
                        lyr.bind_bucket(existing_b)
            raise
        cache._step_start_lens = list(cache.seq_lens)
        if cache.layer_seq_lens is not None:
            cache._step_start_layer_lens = [list(r) for r in cache.layer_seq_lens]
        cache._step_preallocated = False
        cache._bt_full_dirty = True
        cache._bt_dirty_rows.clear()
        cache._bt_version += 1
        cache._bt_last_internal_ver = cache._bt_version
        if any_grew:
            cache.version += 1
        self.bind(cache)
        return cache, 0

    def prepare_step(
        self,
        cache: HybridPagedRecurrentCache,
        active_t: Any,
        *,
        step_len: int = 1,
        bucket_b: int | None = None,
        need_rec_snapshot: bool = False,
    ) -> tuple[int, Any]:
        active_py = [bool(x) for x in active_t.tolist()] if hasattr(active_t, "tolist") else [bool(x) for x in active_t]
        eff_bucket_b = bucket_b
        if self.strict_fixed_slots and self.preallocate_rec_slots > 0 and eff_bucket_b is not None:
            eff_bucket_b = min(int(eff_bucket_b), int(self.preallocate_rec_slots))
        snap = cache.begin_step(
            active_py,
            step_len=step_len,
            bucket_b=eff_bucket_b,
            need_rec_snapshot=need_rec_snapshot,
        )
        return cache.get_seq_length(), snap

    def rollback_step(self, cache: HybridPagedRecurrentCache, snapshot: Any) -> None:
        cache.rollback_to(snapshot)

    def bind(self, cache: HybridPagedRecurrentCache | None) -> None:
        if cache is None:
            self.clear()
            return
        from celeris.model_spec import bind_paged_attention_modules

        bind_paged_attention_modules(
            self.adapter.layers,
            self.full_attn_layer_indices,
            cache,
            self,
            self._bound_modules,
            self._orig_attn_impls,
        )


__all__ = [
    "HybridPagedRecurrentBackend",
    "HybridPagedRecurrentCache",
]
