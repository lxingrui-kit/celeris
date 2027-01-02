"""PureRecurrentStaticCache and PureRecurrentStaticBackend."""
from __future__ import annotations

from typing import Any, Sequence
import weakref

try:
    import torch as _torch  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional dependency
    _torch = None  # type: ignore[assignment]

from celeris.model_adapter import install_fla_sdpa_fallback
from celeris.paged.recurrent_pool import RecurrentPoolMixin, _HybridStaticRecurrentLayer
from celeris.state_tree import BatchedCacheSlice, extract_layer_leaves


class _LayerStateListProxy:
    """List-like view over `PureRecurrentStaticCache.layers[*].(conv_states|recurrent_states)[0]`."""

    __slots__ = ("_layers", "_attr")

    def __init__(self, layers: list[_HybridStaticRecurrentLayer], attr: str) -> None:
        self._layers = layers
        self._attr = attr

    def __len__(self) -> int:
        return len(self._layers)

    def __getitem__(self, idx: int) -> Any:
        st_d = getattr(self._layers[idx], self._attr, None)
        return st_d.get(0) if isinstance(st_d, dict) else None

    def __setitem__(self, idx: int, val: Any) -> None:
        lyr = self._layers[idx]
        if self._attr == "conv_states":
            cur = lyr.conv_states.get(0)
            if cur is not None and hasattr(cur, "copy_") and tuple(cur.shape) == tuple(val.shape):
                if cur.data_ptr() != val.data_ptr():
                    cur.copy_(val)
            else:
                lyr.lazy_initialization(conv_states=val, state_idx=0)
                lyr.conv_states[0].copy_(val)
                lyr._has_conv_state[0] = True
                lyr.has_previous_state[0] = True
        else:
            lyr.update_recurrent_state(val, state_idx=0)

    def __iter__(self) -> Any:
        for i in range(len(self._layers)):
            yield self[i]


class _ListStyleSrcLayerShim:
    """Adapter exposing a v4 list-style `Mamba2Cache` or FLA `FLALayer.state` as a dict-style source for `ingest_slots`."""

    __slots__ = ("conv_states", "recurrent_states")

    def __init__(self, conv_t: Any | None, rec_t: Any | None, ffn_t: Any | None = None) -> None:
        self.conv_states: dict[Any, Any] = {}
        if conv_t is not None:
            self.conv_states[0] = conv_t
        if ffn_t is not None:
            self.conv_states[1] = ffn_t
        self.recurrent_states = {0: rec_t} if rec_t is not None else {}


class PureRecurrentStaticCache(RecurrentPoolMixin):
    """Zero-KV Static-Address Recurrent Cache enabling Full CUDA Graph on Pure-SSM / Linear / FLA models."""

    def __init__(
        self,
        *,
        device: Any,
        n_total_layers: int,
        recurrent_layer_indices: Sequence[int] | None = None,
        seq_lens: list[int] | None = None,
        strict_fixed_slots: bool = False,
        fla_compat: bool = False,
    ) -> None:
        self.device = device
        self.n_total_layers = int(n_total_layers)
        self.recurrent_layer_indices: tuple[int, ...] = (
            tuple(int(i) for i in recurrent_layer_indices)
            if recurrent_layer_indices is not None
            else tuple(range(self.n_total_layers))
        )
        self._last_rec_layer: int = self.recurrent_layer_indices[-1] if self.recurrent_layer_indices else -1
        self.seq_lens: list[int] = [int(s) for s in (seq_lens or [])]
        self._step_start_lens: list[int] = list(self.seq_lens)
        self._step_in_progress: bool = False
        self._step_preallocated: bool = False
        self._step_bucket_b: int = 0
        self._step_len_planned: int = 1
        self._is_static_graph_cache: bool = True
        self._fla_compat: bool = bool(fla_compat)
        self.strict_fixed_slots: bool = bool(strict_fixed_slots)
        self.version: int = 0
        self.addr_version: int = 0
        self.layer_class_to_replicate = None

        self.seqlen_offsets_gpu: Any | None = None
        self._static_seqlen_bufs: dict[int, Any] = {}
        self._seqlen_pin_bufs: dict[int, tuple[Any, Any, list[Any]]] = {}
        self._seqlen_ring_idx: int = 0

        self_wref = weakref.ref(self)

        def _on_realloc() -> None:
            c = self_wref()
            if c is not None:
                c.addr_version += 1

        self.layers: list[_HybridStaticRecurrentLayer] = [
            _HybridStaticRecurrentLayer(device, on_realloc=_on_realloc)
            for _ in range(self.n_total_layers)
        ]
        self._conv_proxy = _LayerStateListProxy(self.layers, "conv_states")
        self._ssm_proxy = _LayerStateListProxy(self.layers, "recurrent_states")
        self._fla_layer_views: list[dict[str, Any]] = [
            {"recurrent_state": None, "conv_state": None, "ffn_state": None, "attn_state": None}
            for _ in range(self.n_total_layers)
        ]
        self._b1_rec_snap_buf: dict[int, tuple[dict[Any, Any], dict[Any, Any]]] | None = None

    def __len__(self) -> int:
        return len(self.layers)

    def __getitem__(self, layer_idx: int) -> dict[str, Any]:
        """FLA `FLACache` dict-style layer protocol with generalized StateTree reconstruction."""
        li = int(layer_idx)
        lyr = self.layers[li]
        v = self._fla_layer_views[li]
        v["recurrent_state"] = lyr.get_state_value("rec")
        v["conv_state"] = lyr.get_state_value("conv")
        v["ffn_state"] = lyr.get_state_value("ffn")
        v["attn_state"] = None
        return v

    def __iter__(self) -> Any:
        for i in range(len(self.layers)):
            yield self[i]

    def update(
        self,
        *,
        recurrent_state: Any | None = None,
        attn_state: Any | None = None,
        conv_state: Any | None = None,
        ffn_state: Any | None = None,
        layer_idx: int = 0,
        offset: int | None = 1,
        cache_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """FLA `FLACache.update(...)` protocol copying recurrent/conv/ffn state trees in-place into static pools."""
        _ = (attn_state, cache_kwargs, kwargs)
        li = int(layer_idx)
        lyr = self.layers[li]
        if recurrent_state is not None:
            lyr.update_state_value("rec", recurrent_state)
        if conv_state is not None:
            lyr.update_state_value("conv", conv_state)
        if ffn_state is not None:
            lyr.update_state_value("ffn", ffn_state)
        if li == self._last_rec_layer:
            if self._step_in_progress:
                self._step_in_progress = False
            elif (not self._step_preallocated) and offset:
                inc = int(offset)
                if self.seq_lens:
                    for bi in range(len(self.seq_lens)):
                        self.seq_lens[bi] += inc
                    self._step_start_lens = list(self.seq_lens)
        return self[li]

    def finish_step(self) -> None:
        self._step_in_progress = False

    @property
    def conv_states(self) -> _LayerStateListProxy:
        return self._conv_proxy

    @property
    def ssm_states(self) -> _LayerStateListProxy:
        return self._ssm_proxy

    def get_seq_length(self, layer_idx: int = 0) -> int:
        _ = layer_idx
        lens = self._step_start_lens if (self._step_in_progress and self._step_start_lens) else self.seq_lens
        return max(lens) if lens else 0

    def get_query_offset(self, layer_idx: int = 0) -> int:
        return self.get_seq_length(layer_idx)

    def get_mask_sizes(self, query_length: Any, layer_idx: int = 0) -> tuple[int, int]:
        q_len = int(query_length.shape[0]) if hasattr(query_length, "shape") else int(query_length)
        return self.get_seq_length(layer_idx) + q_len, 0

    def get_max_cache_shape(self) -> int:
        return -1

    def get_conv_state(self, layer_idx: int, state_idx: int = 0) -> Any | None:
        lyr = self.layers[layer_idx]
        if state_idx == 0:
            return lyr.get_state_value("conv")
        if state_idx == 1 and lyr._ffn_schema is not None:
            return lyr.get_state_value("ffn")
        if lyr._has_conv_state.get(state_idx, False):
            return lyr.conv_states.get(state_idx)
        return None

    def update_conv_state(
        self,
        conv_states: Any,
        layer_idx: Any = 0,
        state_idx: int = 0,
        **kwargs: Any,
    ) -> Any:
        if isinstance(conv_states, int):
            li = int(conv_states)
            new_st = layer_idx
            return self.layers[li].update_conv_state(new_st, state_idx=state_idx, **kwargs)
        return self.layers[int(layer_idx)].update_conv_state(conv_states, state_idx=state_idx, **kwargs)

    def get_recurrent_state(self, layer_idx: int, state_idx: int = 0) -> Any | None:
        lyr = self.layers[layer_idx]
        if state_idx == 0:
            return lyr.get_state_value("rec")
        if lyr._has_rec_state.get(state_idx, False):
            return lyr.recurrent_states.get(state_idx)
        return None

    def update_recurrent_state(self, recurrent_states: Any, layer_idx: int, state_idx: int = 0, **kwargs: Any) -> Any:
        li = int(layer_idx)
        out = self.layers[li].update_recurrent_state(recurrent_states, state_idx=state_idx, **kwargs)
        if self._step_in_progress and li == self._last_rec_layer:
            self._step_in_progress = False
        return out

    def update_ssm_state(self, layer_idx: int, new_ssm_state: Any) -> Any:
        li = int(layer_idx)
        out = self.layers[li].update_recurrent_state(new_ssm_state, state_idx=0)
        if self._step_in_progress and li == self._last_rec_layer:
            self._step_in_progress = False
        return out

    def is_recording_past(self, layer_idx: int) -> bool:
        return bool(getattr(self.layers[layer_idx], "record_past", False))

    def get_recurrent_states_to_keep(self, layer_idx: int | None = None) -> int:
        return 0

    def increase_count(self, layer_idx: int, state_idx: int = 0) -> None:
        self.layers[int(layer_idx)].increase_count(state_idx)

    def has_previous_state(self, layer_idx: int | None = None, state_idx: int | None = None) -> bool:
        if layer_idx is None:
            if not self.recurrent_layer_indices:
                return False
            layer_idx = self.recurrent_layer_indices[-1]
        lyr = self.layers[int(layer_idx)]
        hp = lyr.has_previous_state
        if state_idx is None:
            return all(hp.values()) if hp else False
        return bool(hp.get(state_idx, False))

    def _stage_seqlen_offsets_gpu(self, pad_b: int, start_lens: list[int]) -> None:
        torch = _torch
        if torch is None:
            import torch  # type: ignore[import-not-found]

        dev = self.device
        is_cuda_dev = getattr(dev, "type", str(dev)).lower().startswith("cuda")
        gpu_buf = self._static_seqlen_bufs.get(pad_b)
        if gpu_buf is None:
            gpu_buf = torch.zeros((pad_b,), dtype=torch.long, device=dev)
            self._static_seqlen_bufs[pad_b] = gpu_buf
        pin_entry = self._seqlen_pin_bufs.get(pad_b)
        if pin_entry is None:
            n_slots = 32
            pin_ring = torch.zeros((n_slots, pad_b), dtype=torch.long, pin_memory=is_cuda_dev)
            try:
                pin_np = pin_ring.numpy()
            except Exception:
                pin_np = None
            evs: list[Any] = [None] * n_slots
            pin_entry = (pin_ring, pin_np, evs)
            self._seqlen_pin_bufs[pad_b] = pin_entry

        pin_ring, pin_np, evs = pin_entry
        ring = self._seqlen_ring_idx % len(evs)
        self._seqlen_ring_idx = (ring + 1) % len(evs)
        if is_cuda_dev:
            prev_ev = evs[ring]
            if prev_ev is not None and not prev_ev.query():
                prev_ev.synchronize()

        bsz = len(start_lens)
        if pin_np is not None:
            row_np = pin_np[ring]
            for bi in range(bsz):
                row_np[bi] = int(start_lens[bi])
            if pad_b > bsz:
                row_np[bsz:pad_b] = 0
        else:
            row_t = pin_ring[ring]
            for bi in range(bsz):
                row_t[bi] = int(start_lens[bi])
            if pad_b > bsz:
                row_t[bsz:pad_b].zero_()

        gpu_buf.copy_(pin_ring[ring], non_blocking=is_cuda_dev)
        if is_cuda_dev:
            ev = evs[ring]
            if ev is None:
                ev = torch.cuda.Event()
                evs[ring] = ev
            ev.record()
        self.seqlen_offsets_gpu = gpu_buf

    def ingest_batched(
        self,
        start_row: int,
        src_cache: Any,
        n_rows: int,
        *,
        src_start_row: int = 0,
        prompt_lens: Sequence[int] | None = None,
        min_cap_b: int = 0,
    ) -> bool:
        """Copy `n_rows` contiguous rows from a batched `src_cache` directly into static pools."""
        n = int(n_rows)
        if n <= 0 or src_cache is None:
            return False
        any_grew = False
        for li in self.recurrent_layer_indices:
            c_leaves, r_leaves, _attn, sc = extract_layer_leaves(src_cache, li)
            if self.layers[li].ingest_batched(
                start_row,
                (c_leaves, r_leaves, sc),
                n,
                src_start_row=src_start_row,
                min_cap_b=min_cap_b,
            ):
                any_grew = True
        if prompt_lens is not None:
            end_row = int(start_row) + n
            if len(self.seq_lens) < end_row:
                self.seq_lens.extend([0] * (end_row - len(self.seq_lens)))
            for idx_i, pl in enumerate(prompt_lens):
                if idx_i < n:
                    self.seq_lens[int(start_row) + idx_i] = int(pl)
            self._step_start_lens = list(self.seq_lens)
        self._step_preallocated = False
        self._step_in_progress = False
        if any_grew:
            self.version += 1
        return any_grew

    def begin_step(
        self,
        active_mask: Sequence[bool] | None = None,
        *,
        step_len: int = 1,
        bucket_b: int | None = None,
        need_rec_snapshot: bool = False,
    ) -> tuple[list[int], dict[int, tuple[dict[Any, Any], dict[Any, Any]]] | None]:
        bsz = len(self.seq_lens)
        active = (
            active_mask
            if isinstance(active_mask, list)
            else ([bool(x) for x in active_mask] if active_mask is not None else [True] * bsz)
        )
        snapshot = list(self.seq_lens)
        self._step_start_lens = list(self.seq_lens)
        self._step_in_progress = True
        s_len = max(1, int(step_len))
        self._step_len_planned = s_len
        for bi in range(bsz):
            if active[bi]:
                self.seq_lens[bi] += s_len

        pad_b = max(bsz, int(bucket_b or bsz))
        self._step_bucket_b = pad_b
        self._stage_seqlen_offsets_gpu(pad_b, self._step_start_lens)

        any_grew = False
        for li in self.recurrent_layer_indices:
            if self.layers[li].bind_bucket(pad_b):
                any_grew = True
        if any_grew:
            self.version += 1

        rec_snap = self.snapshot_recurrent(bsz) if need_rec_snapshot else None
        self._step_preallocated = True
        return snapshot, rec_snap

    def rollback_to(self, snapshot: Any) -> None:
        if isinstance(snapshot, tuple) and len(snapshot) == 2 and isinstance(snapshot[0], list):
            lens_snap, rec_snap = snapshot
            self.seq_lens = [int(x) for x in lens_snap]
            self._step_start_lens = list(self.seq_lens)
            self.restore_recurrent_inplace(rec_snap)
        elif isinstance(snapshot, list):
            self.seq_lens = [int(x) for x in snapshot]
            self._step_start_lens = list(self.seq_lens)
        self._step_in_progress = False
        self._step_preallocated = False

    def shrink(self, keep_idx: Any) -> None:
        keep_py = keep_idx.tolist() if hasattr(keep_idx, "tolist") else [int(x) for x in keep_idx]
        self.seq_lens = [self.seq_lens[bi] for bi in keep_py]
        self._step_start_lens = list(self.seq_lens)
        for li in self.recurrent_layer_indices:
            self.layers[li].shrink_inplace(keep_py)
        self._step_in_progress = False
        self._step_preallocated = False
        self.version += 1

    def reset_empty(self, *, shrink_if_low_vram: bool = False) -> None:
        self.seq_lens.clear()
        self._step_start_lens.clear()
        self._step_in_progress = False
        self._step_preallocated = False
        super().reset_empty(shrink_if_low_vram=shrink_if_low_vram)
        for v in self._fla_layer_views:
            v["recurrent_state"] = None
            v["conv_state"] = None
            v["ffn_state"] = None
            v["attn_state"] = None

    def release_all(self) -> None:
        self._b1_rec_snap_buf = None
        self.seq_lens.clear()
        self._step_start_lens.clear()
        self._step_in_progress = False
        self._step_preallocated = False
        self._static_seqlen_bufs.clear()
        self._seqlen_pin_bufs.clear()
        self.seqlen_offsets_gpu = None
        for v in self._fla_layer_views:
            v["recurrent_state"] = None
            v["conv_state"] = None
            v["ffn_state"] = None
            v["attn_state"] = None
        self._fla_layer_views.clear()
        for li in self.recurrent_layer_indices:
            if li < len(self.layers):
                self.layers[li].release()
        self.layers.clear()
        self.addr_version += 1
        self.version += 1

    def extract_slot_cache(
        self,
        slot_idx: int,
        *,
        target_device: Any | None = None,
        trim_tokens: int = 0,
        rec_snapshot: Any | None = None,
        snapshot_slot_idx: int | None = None,
    ) -> Any:
        """Extract a standalone `B=1` FLA `Cache` or HF `DynamicCache` for `slot_idx` (live pool or `rec_snapshot`)."""
        torch = _torch
        if torch is None:
            import torch  # type: ignore[import-not-found]

        si = int(slot_idx)
        if si < 0 or si >= len(self.seq_lens):
            raise IndexError(f"slot_idx={si} out of range for PureRecurrentStaticCache(n_slots={len(self.seq_lens)})")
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
        tdev = torch.device(target_device) if target_device is not None else None

        if self._fla_compat:
            from fla.models.cache_utils import Cache as _FLACache  # type: ignore[import-not-found]

            out_fla = _FLACache()
            for li in range(self.n_total_layers):
                lyr = self.layers[li]
                l_snap = snap_layers.get(li) if snap_layers is not None else None
                rec_v = lyr.extract_slot_state_value("rec", rec_si, target_device=tdev, layer_snap=l_snap)
                conv_v = lyr.extract_slot_state_value("conv", rec_si, target_device=tdev, layer_snap=l_snap)
                ffn_v = lyr.extract_slot_state_value("ffn", rec_si, target_device=tdev, layer_snap=l_snap)
                out_fla.update(
                    recurrent_state=rec_v,
                    conv_state=conv_v,
                    ffn_state=ffn_v,
                    layer_idx=li,
                    offset=(seq_l if li == self._last_rec_layer else 0),
                )
            return out_fla

        from transformers.cache_utils import DynamicCache  # type: ignore[import-not-found]

        out = DynamicCache()
        out.layers = [
            self.layers[li].extract_hf_layer(
                rec_si,
                seq_len=seq_l,
                target_device=tdev,
                layer_snap=(snap_layers.get(li) if snap_layers is not None else None),
            )
            for li in range(self.n_total_layers)
        ]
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
        """Extract a standalone `B=1` rolled-back FLA `Cache` or HF `DynamicCache` from `rec_snapshot`."""
        si = int(slot_idx)
        if si < 0 or si >= len(self.seq_lens):
            raise IndexError(f"slot_idx={si} out of range for PureRecurrentStaticCache(n_slots={len(self.seq_lens)})")
        if rollback_tokens is not None:
            eff_trim = int(rollback_tokens)
            if eff_trim < 0:
                raise ValueError(f"rollback_tokens must be >= 0, got {eff_trim}")
        elif rec_snapshot is not None:
            rec_si = si if snapshot_slot_idx is None else int(snapshot_slot_idx)
            snap_lens = getattr(rec_snapshot, "seq_lens", None)
            if snap_lens is not None and 0 <= rec_si < len(snap_lens):
                eff_trim = max(0, int(self.seq_lens[si]) - int(snap_lens[rec_si]))
            else:
                eff_trim = 1
        else:
            eff_trim = 1
        return self.extract_slot_cache(
            si,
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
        """Extract a standalone `B=K` FLA `Cache` or HF `DynamicCache` + decode masks for `slot_indices`."""
        torch = _torch
        if torch is None:
            import torch  # type: ignore[import-not-found]
        from celeris.paged.recurrent_pool import BatchedExtractedCache, _build_batched_decode_masks

        idxs = (
            [int(x) for x in slot_indices.tolist()]
            if hasattr(slot_indices, "tolist")
            else [int(x) for x in slot_indices]
        )
        if not idxs:
            raise ValueError("slot_indices must be non-empty")
        n_total = len(self.seq_lens)
        for si in idxs:
            if si < 0 or si >= n_total:
                raise IndexError(f"slot_idx={si} out of range for PureRecurrentStaticCache(n_slots={n_total})")
        if isinstance(trim_tokens, int):
            if trim_tokens < 0:
                raise ValueError(f"trim_tokens must be >= 0, got {trim_tokens}")
            trims = [int(trim_tokens)] * len(idxs)
        else:
            trims = [int(t) for t in trim_tokens]
            if len(trims) != len(idxs):
                raise ValueError(f"trim_tokens length {len(trims)} != len(slot_indices) {len(idxs)}")
            for t in trims:
                if t < 0:
                    raise ValueError(f"trim_tokens entries must be >= 0, got {t}")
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

        tdev = torch.device(target_device) if target_device is not None else self.device
        eff_seq_lens = [max(0, int(self.seq_lens[si]) - tr) for si, tr in zip(idxs, trims)]
        max_kv_len = max(eff_seq_lens) if eff_seq_lens else 0

        if self._fla_compat:
            from fla.models.cache_utils import Cache as _FLACache  # type: ignore[import-not-found]

            out_fla = _FLACache()
            for li in range(self.n_total_layers):
                lyr = self.layers[li]
                l_snap = snap_layers.get(li) if snap_layers is not None else None
                rec_v = lyr.extract_batch_state_value("rec", rec_idxs_sel, target_device=tdev, layer_snap=l_snap)
                conv_v = lyr.extract_batch_state_value("conv", rec_idxs_sel, target_device=tdev, layer_snap=l_snap)
                ffn_v = lyr.extract_batch_state_value("ffn", rec_idxs_sel, target_device=tdev, layer_snap=l_snap)
                out_fla.update(
                    recurrent_state=rec_v,
                    conv_state=conv_v,
                    ffn_state=ffn_v,
                    layer_idx=li,
                    offset=(max_kv_len if li == self._last_rec_layer else 0),
                )
            cache_obj: Any = out_fla
        else:
            from transformers.cache_utils import DynamicCache  # type: ignore[import-not-found]

            out_hf = DynamicCache()
            out_hf.layers = [
                self.layers[li].extract_hf_layer_batch(
                    rec_idxs_sel,
                    seq_len=max_kv_len,
                    target_device=tdev,
                    layer_snap=(snap_layers.get(li) if snap_layers is not None else None),
                )
                for li in range(self.n_total_layers)
            ]
            cache_obj = out_hf

        attn_2d, cpos, pos_1d = _build_batched_decode_masks(eff_seq_lens, max_kv_len, tdev)
        return BatchedExtractedCache(
            cache=cache_obj,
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
        """Extract a standalone `B=K` rolled-back FLA `Cache` or HF `DynamicCache` from `rec_snapshot`."""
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
        if rollback_tokens is not None:
            trims = [int(rollback_tokens)] * len(idxs) if isinstance(rollback_tokens, int) else [int(x) for x in rollback_tokens]
        elif rec_snapshot is not None:
            snap_lens = getattr(rec_snapshot, "seq_lens", None)
            trims = [
                max(0, int(self.seq_lens[si]) - int(snap_lens[ssi]))
                if (snap_lens is not None and 0 <= ssi < len(snap_lens))
                else 1
                for si, ssi in zip(idxs, snap_idxs)
            ]
        else:
            trims = [1] * len(idxs)
        return self.extract_batch_cache(
            idxs,
            target_device=target_device,
            trim_tokens=trims,
            rec_snapshot=rec_snapshot,
            snapshot_slot_indices=snap_idxs,
        )


_FLA_PURE_CACHE_CLS: type | None = None


def _make_pure_recurrent_static_cache(
    *,
    device: Any,
    n_total_layers: int,
    recurrent_layer_indices: Sequence[int] | None = None,
    seq_lens: list[int] | None = None,
    strict_fixed_slots: bool = False,
    fla_compat: bool = False,
) -> PureRecurrentStaticCache:
    """Create a `PureRecurrentStaticCache` (or FLA `Cache` subclass when `fla_compat=True`)."""
    global _FLA_PURE_CACHE_CLS
    if fla_compat:
        if _FLA_PURE_CACHE_CLS is None:
            try:
                from fla.models.cache_utils import Cache as _FLACacheBase  # type: ignore[import-not-found]

                class _FLAPureRecurrentStaticCache(PureRecurrentStaticCache, _FLACacheBase):
                    def __init__(self, **kw: Any) -> None:
                        PureRecurrentStaticCache.__init__(self, **kw)

                _FLA_PURE_CACHE_CLS = _FLAPureRecurrentStaticCache
            except Exception:
                _FLA_PURE_CACHE_CLS = PureRecurrentStaticCache
        return _FLA_PURE_CACHE_CLS(
            device=device,
            n_total_layers=n_total_layers,
            recurrent_layer_indices=recurrent_layer_indices,
            seq_lens=seq_lens,
            strict_fixed_slots=strict_fixed_slots,
            fla_compat=True,
        )
    return PureRecurrentStaticCache(
        device=device,
        n_total_layers=n_total_layers,
        recurrent_layer_indices=recurrent_layer_indices,
        seq_lens=seq_lens,
        strict_fixed_slots=strict_fixed_slots,
        fla_compat=False,
    )


class PureRecurrentStaticBackend(RecurrentPoolMixin):
    """`CacheBackend` backed by `PureRecurrentStaticCache` for Pure-SSM / Linear / FLA Full CUDA Graphs."""

    def __init__(
        self,
        model_adapter: Any,
        *,
        device: Any,
        preallocate_rec_slots: int = 0,
        strict_fixed_slots: bool | None = None,
    ) -> None:
        self.adapter = model_adapter
        self.device = device
        self.preallocate_rec_slots = max(0, int(preallocate_rec_slots))
        self.strict_fixed_slots = (
            bool(strict_fixed_slots)
            if strict_fixed_slots is not None
            else bool(self.preallocate_rec_slots > 0)
        )
        self.fla_compat: bool = bool(getattr(model_adapter, "is_fla_cache_model", False))
        if self.fla_compat:
            install_fla_sdpa_fallback()
        rec_idx = tuple(getattr(model_adapter, "recurrent_layer_indices", ()))
        self.recurrent_layer_indices: tuple[int, ...] = (
            rec_idx if rec_idx else tuple(range(int(model_adapter.n_layers)))
        )
        self._bound_cache: PureRecurrentStaticCache | None = None
        self._rope_hook_handles: list[Any] = []
        self._hooks_suspended: bool = False

    def _create_empty_cache(self) -> PureRecurrentStaticCache:
        return _make_pure_recurrent_static_cache(
            device=self.device,
            n_total_layers=self.adapter.n_layers,
            recurrent_layer_indices=self.recurrent_layer_indices,
            strict_fixed_slots=self.strict_fixed_slots,
            fla_compat=self.fla_compat,
        )

    @staticmethod
    def _extract_src_layer(sc: Any, li: int) -> Any:
        if isinstance(sc, BatchedCacheSlice):
            c_l, r_l, _a, s_m = extract_layer_leaves(sc, li)
            return _ListStyleSrcLayerShim(None, None) if (not c_l and not r_l) else (c_l, r_l, s_m)
        layers = getattr(sc, "layers", None)
        if layers is not None and li < len(layers):
            return layers[li]
        fla_states = getattr(sc, "states", None)
        if isinstance(fla_states, (list, tuple)) and li < len(fla_states) and isinstance(fla_states[li], dict):
            return fla_states[li]
        cs_list = getattr(sc, "conv_states", None)
        ss_list = getattr(sc, "ssm_states", None)
        conv_t = cs_list[li] if (cs_list is not None and li < len(cs_list)) else None
        rec_t = ss_list[li] if (ss_list is not None and li < len(ss_list)) else None
        if conv_t is not None or rec_t is not None:
            return _ListStyleSrcLayerShim(conv_t, rec_t)
        raise TypeError("PureRecurrentStaticBackend expects each PrefilledSlot.payload to be a recurrent/SSM Cache")

    def splice(
        self,
        cache: PureRecurrentStaticCache | None,
        new_slots: list[Any],
        *,
        flush_tail: bool,
        max_tail_extra: int,
        min_rec_cap: int = 0,
    ) -> tuple[PureRecurrentStaticCache, int]:
        _ = (flush_tail, max_tail_extra)
        created_cache = cache is None
        if cache is None:
            cache = self._create_empty_cache()
        existing_b = len(cache.seq_lens)
        if self.strict_fixed_slots and self.preallocate_rec_slots > 0:
            if existing_b + len(new_slots) > self.preallocate_rec_slots:
                raise RuntimeError(
                    f"Fixed pure-recurrent slot pool full: {existing_b}+{len(new_slots)} > "
                    f"preallocate_rec_slots={self.preallocate_rec_slots} (strict fixed-pool forbids growth)"
                )
        any_grew = False
        try:
            for s in new_slots:
                cache.seq_lens.append(int(s.prompt_len))
            if self.strict_fixed_slots and self.preallocate_rec_slots > 0:
                eff_min_cap = int(self.preallocate_rec_slots)
            else:
                eff_min_cap = max(int(min_rec_cap or 0), int(getattr(self, "preallocate_rec_slots", 0)))

            idx = 0
            dst_row = existing_b
            n_slots = len(new_slots)
            while idx < n_slots:
                pl = new_slots[idx].payload
                if isinstance(pl, BatchedCacheSlice):
                    base_c = pl.cache
                    r0 = int(pl.row_idx)
                    run = 1
                    while idx + run < n_slots:
                        nxt_pl = new_slots[idx + run].payload
                        if isinstance(nxt_pl, BatchedCacheSlice) and nxt_pl.cache is base_c and int(nxt_pl.row_idx) == r0 + run:
                            run += 1
                        else:
                            break
                    if cache.ingest_batched(dst_row, base_c, run, src_start_row=r0, min_cap_b=eff_min_cap):
                        any_grew = True
                    dst_row += run
                    idx += run
                else:
                    run_start = idx
                    while idx < n_slots and not isinstance(new_slots[idx].payload, BatchedCacheSlice):
                        idx += 1
                    sub_caches = [new_slots[j].payload for j in range(run_start, idx)]
                    for li in self.recurrent_layer_indices:
                        src_lyrs = [self._extract_src_layer(sc, li) for sc in sub_caches]
                        if cache.layers[li].ingest_slots(dst_row, src_lyrs, min_cap_b=eff_min_cap):
                            any_grew = True
                    dst_row += len(sub_caches)
        except BaseException:
            if created_cache:
                cache.release_all()
            else:
                del cache.seq_lens[existing_b:]
                cache._step_start_lens = list(cache.seq_lens)
                for li in self.recurrent_layer_indices:
                    lyr = cache.layers[li]
                    lyr._active_b = existing_b
                    lyr._pad_needs_zero = True
                    if existing_b > 0 and lyr._cap_b >= existing_b:
                        lyr.bind_bucket(existing_b)
            raise
        cache._step_start_lens = list(cache.seq_lens)
        cache._step_in_progress = False
        cache._step_preallocated = False
        if any_grew:
            cache.version += 1
        return cache, 0

    def shrink(self, cache: PureRecurrentStaticCache, keep_idx: Any) -> PureRecurrentStaticCache:
        cache.shrink(keep_idx)
        return cache

    def prepare_step(
        self,
        cache: PureRecurrentStaticCache,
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

    def rollback_step(self, cache: PureRecurrentStaticCache, snapshot: Any) -> None:
        cache.rollback_to(snapshot)

    def mean_kv_per_head(self, cache: PureRecurrentStaticCache, tail_real_lens: Any) -> Any:
        return tail_real_lens.float()

    def bind(self, cache: PureRecurrentStaticCache | None) -> None:
        self._bound_cache = cache
        if cache is None:
            return
        if not bool(getattr(self.adapter, "uses_rope_seqlen_offset", False)):
            return
        if self._rope_hook_handles:
            return
        seen_rot: set[int] = set()
        for lyr in getattr(self.adapter, "layers", ()):
            for attr in ("attn", "mixer", "self_attn", "linear_attn"):
                sub = getattr(lyr, attr, None)
                if sub is None:
                    continue
                rot = getattr(sub, "rotary", None)
                if rot is None or id(rot) in seen_rot:
                    continue
                seen_rot.add(id(rot))
                upd_fn = getattr(rot, "_update_cos_sin_cache", None)
                if callable(upd_fn):
                    try:
                        p0 = next(self.adapter.inner.parameters(), None)
                        dt0 = p0.dtype if (p0 is not None and p0.is_floating_point()) else None
                        max_p = max(
                            4096,
                            min(16384, int(getattr(sub, "max_position_embeddings", 0) or 0)),
                        )
                        if dt0 is not None:
                            upd_fn(max_p, device=self.device, dtype=dt0)
                    except Exception:
                        pass

                def _make_rot_pre(backend_self: "PureRecurrentStaticBackend") -> Any:
                    def _rot_pre(_m: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
                        bc = backend_self._bound_cache
                        if backend_self._hooks_suspended or bc is None or not bc._step_in_progress:
                            return None
                        if kwargs.get("cu_seqlens") is not None:
                            return None
                        q_t = args[0] if args else kwargs.get("q")
                        if q_t is None or getattr(q_t, "ndim", 0) < 2 or int(q_t.shape[1]) != 1:
                            return None
                        offs = bc.seqlen_offsets_gpu
                        if offs is None:
                            return None
                        bsz = int(q_t.shape[0])
                        nk = dict(kwargs)
                        nk["seqlen_offset"] = offs if int(offs.shape[0]) == bsz else offs[:bsz]
                        cur_cached = int(getattr(_m, "_seq_len_cached", 0) or 0)
                        if cur_cached > 0:
                            req_ms = nk.get("max_seqlen")
                            if req_ms is None or int(req_ms) <= cur_cached:
                                nk["max_seqlen"] = cur_cached
                        return args, nk

                    _rot_pre._celeris_graph_safe = True  # type: ignore[attr-defined]
                    return _rot_pre

                self._rope_hook_handles.append(
                    rot.register_forward_pre_hook(_make_rot_pre(self), with_kwargs=True)
                )

    def clear(self, *, release_pools: bool = False) -> None:
        _ = release_pools
        for h in self._rope_hook_handles:
            try:
                h.remove()
            except Exception:
                pass
        self._rope_hook_handles.clear()
        self._bound_cache = None

    def attention_mask(self, cache: PureRecurrentStaticCache, active_t: Any) -> None:
        return None


__all__ = [
    "PureRecurrentStaticBackend",
    "PureRecurrentStaticCache",
    "_LayerStateListProxy",
    "_ListStyleSrcLayerShim",
    "_make_pure_recurrent_static_cache",
]
