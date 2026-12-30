"""Standard & Hybrid non-uniform `CacheBackend` implementations (`celeris.backends.standard`)."""
from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from celeris.kv_utils import (
    PreallocatedDynamicLayer,
    build_preallocated_cache,
    compact_rows_inplace,
    extract_kv_pairs,
    has_recurrent_layers,
    unwrap_inner_and_layers,
)
from celeris.state_tree import (
    BatchedCacheSlice,
    flatten_state_value,
    is_fla_cache_obj,
    make_empty_like_cache,
    map_state_value,
    reconstruct_state_value,
)

if TYPE_CHECKING:
    from celeris.continuous_batch import PrefilledSlot


@runtime_checkable
class CacheBackend(Protocol):
    """Protocol decoupling `ContinuousBatchDecoder` from the underlying KV-cache format."""

    def splice(
        self,
        cache: Any | None,
        new_slots: list[PrefilledSlot],
        *,
        flush_tail: bool,
        max_tail_extra: int,
    ) -> tuple[Any, int]:
        """Splice `new_slots` into `cache` (creating `cache` if None). Returns `(cache, cur_tail_before)`."""
        ...

    def shrink(self, cache: Any, keep_idx: Any) -> Any:
        """Physically drop evicted/preempted batch rows keeping `keep_idx`."""
        ...

    def prepare_step(self, cache: Any, active_t: Any) -> tuple[int, Any]:
        """Prepare cache for a 1-token decode step; returns `(cur_kv_len, rollback_snapshot)`."""
        ...

    def rollback_step(self, cache: Any, snapshot: Any) -> None:
        """Revert partial layer mutations from an OOMed decode step."""
        ...

    def mean_kv_per_head(self, cache: Any, tail_real_lens: Any) -> Any:
        """Return `[B]` float tensor of mean KV entries per head for telemetry."""
        ...

    def bind(self, cache: Any | None) -> None:
        """Bind active `cache` to any attention controller (no-op for standard caches)."""
        ...

    def clear(self) -> None:
        """Release any controller/attention-hook state on reset or exit."""
        ...

    def attention_mask(self, cache: Any, active_t: Any) -> Any | None:
        """Return optional attention mask for `inner(...)` forward (None for ragged/unmasked backends)."""
        ...


def _leading_zero_cols(mask_2d: Any) -> int:
    """Count leading columns where EVERY row in `mask_2d` is 0/False (dead left-padding)."""
    if mask_2d is None or int(mask_2d.numel()) == 0:
        return 0
    import torch  # type: ignore[import-not-found]

    col_any = (mask_2d != 0).any(dim=0)
    nz = torch.nonzero(col_any, as_tuple=False)
    return int(nz[0].item()) if nz.numel() > 0 else int(mask_2d.shape[1])


class StandardCacheBackend:
    """Built-in `CacheBackend` over preallocated padded HF `DynamicCache` for zero-setup continuous batching.

    Expects each `PrefilledSlot.payload` to be `list[tuple[Tensor, Tensor]]` of per-layer `(K, V)`
    shaped `[1, H_kv, S_i, D_h]`. Automatically left-pads shorter items with an explicit 2D attention
    mask when items of different prompt lengths are spliced together.
    """

    def __init__(self, device: Any) -> None:
        self.device = device
        self._attn_mask_buf: Any | None = None
        self._attn_mask_len: int = 0
        self._mask_has_zeros: bool = False
        self._is_pure_ssm: bool = False

    @property
    def _attn_mask(self) -> Any | None:
        if self._attn_mask_buf is None:
            return None
        return self._attn_mask_buf[:, : self._attn_mask_len]

    @_attn_mask.setter
    def _attn_mask(self, val: Any | None) -> None:
        if val is None:
            self._attn_mask_buf = None
            self._attn_mask_len = 0
        else:
            self._attn_mask_buf = val
            self._attn_mask_len = int(val.shape[1])

    def _splice_hybrid(
        self,
        cache: Any | None,
        new_slots: list[PrefilledSlot],
        *,
        max_tail_extra: int,
    ) -> tuple[Any, int]:
        import torch  # type: ignore[import-not-found]
        from transformers.cache_utils import DynamicCache  # type: ignore[import-not-found]

        if isinstance(cache, BatchedCacheSlice):
            cache = cache.slice_row()
        slot_caches = [
            (s.payload.slice_row() if isinstance(s.payload, BatchedCacheSlice) else s.payload)
            for s in new_slots
        ]
        ref_cache = cache if cache is not None else slot_caches[0]
        src_caches = ([cache] if cache is not None else []) + slot_caches
        extra = max(16, int(max_tail_extra))

        # --- Branch A: Legacy transformers v4 list-style MambaCache / Mamba2Cache (no `.layers`) ---
        if getattr(ref_cache, "layers", None) is None and (
            getattr(ref_cache, "conv_states", None) is not None
            or getattr(ref_cache, "ssm_states", None) is not None
        ):
            self._is_pure_ssm = True
            new_cache = copy.copy(ref_cache)
            cs_ref = getattr(ref_cache, "conv_states", None)
            if isinstance(cs_ref, (list, tuple)):
                merged_cs: list[Any] = []
                for l_i in range(len(cs_ref)):
                    parts = [getattr(sc, "conv_states")[l_i] for sc in src_caches]
                    if all(p is None for p in parts):
                        merged_cs.append(None)
                    else:
                        merged_cs.append(
                            torch.cat([p.detach().to(self.device) for p in parts], dim=0).contiguous()
                        )
                new_cache.conv_states = merged_cs
            ss_ref = getattr(ref_cache, "ssm_states", None)
            if isinstance(ss_ref, (list, tuple)):
                merged_ss: list[Any] = []
                for l_i in range(len(ss_ref)):
                    parts = [getattr(sc, "ssm_states")[l_i] for sc in src_caches]
                    if all(p is None for p in parts):
                        merged_ss.append(None)
                    else:
                        merged_ss.append(
                            torch.cat([p.detach().to(self.device) for p in parts], dim=0).contiguous()
                        )
                new_cache.ssm_states = merged_ss
            self._attn_mask_buf = None
            self._attn_mask_len = 0
            self._mask_has_zeros = False
            return new_cache, 0

        # --- Branch B: FLA `FLACache` / `FLALayer` (and `LegacyFLACache`) ---
        if is_fla_cache_obj(ref_cache):
            def _cat_state_trees(vals: list[Any]) -> Any:
                if all(v is None for v in vals):
                    return None
                flats_all: list[list[tuple[tuple[Any, ...], Any]]] = []
                schema_ref: Any = None
                for v in vals:
                    fl, sc = flatten_state_value(v)
                    flats_all.append(fl)
                    if schema_ref is None and v is not None:
                        schema_ref = sc
                if schema_ref is None:
                    return None
                n_leaves = len(flats_all[0])
                merged_leaves = [
                    torch.cat(
                        [fl[j][1].detach().to(self.device) for fl in flats_all], dim=0
                    ).contiguous()
                    for j in range(n_leaves)
                ]
                return reconstruct_state_value(schema_ref, merged_leaves)

            def _get_fla_layer_dicts(c: Any) -> list[dict[str, Any]]:
                lyrs = getattr(c, "layers", None)
                if isinstance(lyrs, (list, tuple)) and lyrs:
                    return [getattr(ly, "state", None) or {} for ly in lyrs]
                sts = getattr(c, "states", None)
                if isinstance(sts, (list, tuple)) and sts:
                    return [st or {} for st in sts]
                return []

            existing_b = 0
            existing_len = 0
            has_kv_layer = False
            if cache is not None:
                c_dicts = _get_fla_layer_dicts(cache)
                for st in c_dicts:
                    av = st.get("attn_state")
                    if av is not None:
                        fl_a, _ = flatten_state_value(av)
                        if fl_a and fl_a[0][1].numel() > 0:
                            existing_b = int(fl_a[0][1].shape[0])
                            existing_len = int(fl_a[0][1].shape[1])
                            has_kv_layer = True
                            break
                if existing_b == 0:
                    for st in c_dicts:
                        for k_rec in ("recurrent_state", "conv_state", "ffn_state"):
                            rv = st.get(k_rec)
                            if rv is not None:
                                fl_r, _ = flatten_state_value(rv)
                                if fl_r and fl_r[0][1].numel() > 0:
                                    existing_b = int(fl_r[0][1].shape[0])
                                    existing_len = self._attn_mask_len
                                    break
                        if existing_b > 0:
                            break

            slot_lens: list[int] = []
            for s, sc in zip(new_slots, slot_caches):
                sl = int(s.prompt_len)
                for st in _get_fla_layer_dicts(sc):
                    av = st.get("attn_state")
                    if av is not None:
                        fl_a, _ = flatten_state_value(av)
                        if fl_a and fl_a[0][1].numel() > 0:
                            sl = int(fl_a[0][1].shape[1])
                            has_kv_layer = True
                            break
                slot_lens.append(sl)

            self._is_pure_ssm = not has_kv_layer
            lead_trim = 0
            if cache is not None and existing_b > 0 and has_kv_layer and self._attn_mask is not None:
                lead_trim = min(_leading_zero_cols(self._attn_mask), max(0, existing_len - 1))
            eff_existing_len = existing_len - lead_trim
            max_len = max([eff_existing_len] + slot_lens) if (eff_existing_len or slot_lens) else 0

            def _cat_fla_attn_state(vals: list[Any]) -> Any:
                if all(v is None for v in vals):
                    return None
                flats_all: list[list[tuple[tuple[Any, ...], Any]]] = []
                schema_ref: Any = None
                for v in vals:
                    fl, sc = flatten_state_value(v)
                    flats_all.append(fl)
                    if schema_ref is None and v is not None:
                        schema_ref = sc
                if schema_ref is None:
                    return None
                n_leaves = len(flats_all[0])
                merged_leaves: list[Any] = []
                for j in range(n_leaves):
                    parts: list[Any] = []
                    for src_idx, fl in enumerate(flats_all):
                        t = fl[j][1].detach().to(self.device)
                        if src_idx == 0 and cache is not None and lead_trim > 0 and int(t.shape[1]) > lead_trim:
                            t = t[:, lead_trim:]
                        cur_t = int(t.shape[1])
                        pad_n = max_len - cur_t
                        if pad_n > 0:
                            z_pad = torch.zeros(
                                (int(t.shape[0]), pad_n, *t.shape[2:]),
                                dtype=t.dtype,
                                device=self.device,
                            )
                            t = torch.cat([z_pad, t], dim=1)
                        parts.append(t)
                    merged_leaves.append(torch.cat(parts, dim=0).contiguous())
                return reconstruct_state_value(schema_ref, merged_leaves)

            new_cache = make_empty_like_cache(ref_cache)
            ref_layers = getattr(ref_cache, "layers", None)
            if isinstance(ref_layers, (list, tuple)) and ref_layers:
                new_layers: list[Any] = []
                for l_i, ref_lyr in enumerate(ref_layers):
                    merged_lyr = copy.copy(ref_lyr)
                    ref_st = getattr(ref_lyr, "state", None)
                    if isinstance(ref_st, dict):
                        src_sts = [getattr(sc.layers[l_i], "state", None) or {} for sc in src_caches]
                        merged_st: dict[str, Any] = {}
                        for k_s in ref_st.keys():
                            vals_k = [st.get(k_s) for st in src_sts]
                            if k_s == "attn_state":
                                merged_st[k_s] = _cat_fla_attn_state(vals_k)
                            else:
                                merged_st[k_s] = _cat_state_trees(vals_k)
                        merged_lyr.state = merged_st
                        if hasattr(merged_lyr, "_seen_tokens"):
                            merged_lyr._seen_tokens = max_len
                        merged_lyr.device = self.device
                        merged_lyr.is_initialized = True
                    new_layers.append(merged_lyr)
                new_cache.layers = new_layers
            else:
                ref_states = getattr(ref_cache, "states", ())
                new_states: list[Any] = []
                for l_i, ref_st in enumerate(ref_states):
                    if not isinstance(ref_st, dict):
                        new_states.append(ref_st)
                        continue
                    src_sts = [sc.states[l_i] or {} for sc in src_caches]
                    merged_st = {}
                    for k_s in ref_st.keys():
                        vals_k = [st.get(k_s) for st in src_sts]
                        if k_s == "attn_state":
                            merged_st[k_s] = _cat_fla_attn_state(vals_k)
                        else:
                            merged_st[k_s] = _cat_state_trees(vals_k)
                    new_states.append(merged_st)
                new_cache.states = new_states
            if hasattr(new_cache, "_seen_tokens"):
                new_cache._seen_tokens = max_len

            masks: list[Any] = []
            if existing_b > 0:
                if self._attn_mask is not None:
                    m_ex = self._attn_mask[:, lead_trim:] if lead_trim > 0 else self._attn_mask
                    if int(m_ex.shape[1]) < max_len:
                        pad_m = torch.zeros(
                            (existing_b, max_len - int(m_ex.shape[1])),
                            dtype=torch.long,
                            device=self.device,
                        )
                        m_ex = torch.cat([pad_m, m_ex], dim=1)
                    masks.append(m_ex)
                else:
                    m_ex = torch.zeros((existing_b, max_len), dtype=torch.long, device=self.device)
                    m_ex[:, max_len - eff_existing_len :] = 1
                    masks.append(m_ex)
            for slen in slot_lens:
                m = torch.zeros((1, max_len), dtype=torch.long, device=self.device)
                m[:, max_len - slen :] = 1
                masks.append(m)
            init_mask = torch.cat(masks, dim=0)
            cap_cols = max_len + max(64, extra)
            buf = torch.zeros((int(init_mask.shape[0]), cap_cols), dtype=torch.long, device=self.device)
            buf[:, :max_len].copy_(init_mask)
            self._attn_mask_buf = buf
            self._attn_mask_len = max_len
            self._mask_has_zeros = (not self._is_pure_ssm) and bool((init_mask == 0).any().item())
            return new_cache, 0

        # --- Branch C: HF Hybrid DynamicCache (`layers[i].keys/values` + `conv_states/recurrent_states`) ---
        n_layers = len(ref_cache.layers)
        existing_b = 0
        existing_len = 0
        has_kv_layer = False

        if cache is not None:
            for lyr in cache.layers:
                k = getattr(lyr, "keys", None)
                if k is not None and torch.is_tensor(k) and k.numel() > 0:
                    existing_b = int(k.shape[0])
                    existing_len = int(k.shape[2])
                    has_kv_layer = True
                    break
            if existing_b == 0:
                for lyr in cache.layers:
                    for d_attr in ("conv_states", "recurrent_states"):
                        st_d = getattr(lyr, d_attr, None)
                        if isinstance(st_d, dict) and st_d:
                            t0 = next(iter(st_d.values()))
                            if torch.is_tensor(t0):
                                existing_b = int(t0.shape[0])
                                existing_len = self._attn_mask_len
                                break
                    if existing_b > 0:
                        break

        slot_lens = []
        for s, sc in zip(new_slots, slot_caches):
            sl = int(s.prompt_len)
            for lyr in sc.layers:
                k = getattr(lyr, "keys", None)
                if k is not None and torch.is_tensor(k) and k.numel() > 0:
                    sl = int(k.shape[2])
                    has_kv_layer = True
                    break
            slot_lens.append(sl)

        self._is_pure_ssm = not has_kv_layer
        lead_trim = 0
        if cache is not None and existing_b > 0 and has_kv_layer and self._attn_mask is not None:
            lead_trim = min(_leading_zero_cols(self._attn_mask), max(0, existing_len - 1))
        eff_existing_len = existing_len - lead_trim
        max_len = max([eff_existing_len] + slot_lens) if (eff_existing_len or slot_lens) else 0

        new_cache = DynamicCache()
        new_layers = []
        total_b = existing_b + len(slot_caches)

        for l_i in range(n_layers):
            ref_lyr = ref_cache.layers[l_i]
            has_rec = hasattr(ref_lyr, "conv_states") or hasattr(ref_lyr, "recurrent_states")
            ref_k_cand = getattr(ref_lyr, "keys", None)
            ref_v_cand = getattr(ref_lyr, "values", None)
            has_kv = torch.is_tensor(ref_k_cand) and torch.is_tensor(ref_v_cand) and ref_k_cand.numel() > 0
            if has_rec:
                merged_lyr = copy.copy(ref_lyr)
                for d_attr in ("conv_states", "recurrent_states"):
                    if hasattr(ref_lyr, d_attr):
                        merged_dict: dict[Any, Any] = {}
                        ref_dict = getattr(ref_lyr, d_attr) or {}
                        for st_k in ref_dict.keys():
                            parts = []
                            for sc in src_caches:
                                t = getattr(sc.layers[l_i], d_attr)[st_k]
                                parts.append(t.detach().to(self.device))
                            merged_dict[st_k] = torch.cat(parts, dim=0).contiguous()
                        setattr(merged_lyr, d_attr, merged_dict)
                for b_attr in (
                    "is_conv_states_initialized",
                    "is_recurrent_states_initialized",
                    "has_previous_state",
                    "conv_kernel_size",
                ):
                    if hasattr(ref_lyr, b_attr):
                        v = getattr(ref_lyr, b_attr)
                        if isinstance(v, dict):
                            setattr(merged_lyr, b_attr, dict(v))
                if has_kv:
                    h_kv = int(ref_k_cand.shape[1])
                    d_k = int(ref_k_cand.shape[3])
                    d_v = int(ref_v_cand.shape[3])
                    k_cat = torch.zeros((total_b, h_kv, max_len, d_k), dtype=ref_k_cand.dtype, device=self.device)
                    v_cat = torch.zeros((total_b, h_kv, max_len, d_v), dtype=ref_v_cand.dtype, device=self.device)
                    row_kv = 0
                    for src_idx, sc in enumerate(src_caches):
                        lyr_s = sc.layers[l_i]
                        k_t = getattr(lyr_s, "keys").detach()
                        v_t = getattr(lyr_s, "values").detach()
                        if src_idx == 0 and cache is not None and lead_trim > 0:
                            k_t = k_t[:, :, lead_trim:, :]
                            v_t = v_t[:, :, lead_trim:, :]
                        rb = int(k_t.shape[0])
                        slen = int(k_t.shape[2])
                        pad_n = max_len - slen
                        k_cat[row_kv : row_kv + rb, :, pad_n:max_len, :].copy_(k_t.to(self.device))
                        v_cat[row_kv : row_kv + rb, :, pad_n:max_len, :].copy_(v_t.to(self.device))
                        row_kv += rb
                    merged_lyr.keys = k_cat
                    merged_lyr.values = v_cat
                    merged_lyr.is_initialized = True
                    merged_lyr.device = self.device
                    merged_lyr.dtype = ref_k_cand.dtype
                new_layers.append(merged_lyr)
            elif not has_kv:
                new_layers.append(copy.copy(ref_lyr))
            else:
                ref_k = ref_k_cand
                ref_v = ref_v_cand
                h_kv = int(ref_k.shape[1])
                d_k = int(ref_k.shape[3])
                d_v = int(ref_v.shape[3])
                raw_cap = max_len + extra
                cap = ((raw_cap + 255) // 256) * 256 if max_len >= 512 else raw_cap
                k_buf = torch.empty((total_b, h_kv, cap, d_k), dtype=ref_k.dtype, device=self.device)
                v_buf = torch.empty((total_b, h_kv, cap, d_v), dtype=ref_v.dtype, device=self.device)
                row = 0
                for src_idx, sc in enumerate(src_caches):
                    lyr_s = sc.layers[l_i]
                    k_t = getattr(lyr_s, "keys").detach()
                    v_t = getattr(lyr_s, "values").detach()
                    if src_idx == 0 and cache is not None and lead_trim > 0:
                        k_t = k_t[:, :, lead_trim:, :]
                        v_t = v_t[:, :, lead_trim:, :]
                    rb = int(k_t.shape[0])
                    slen = int(k_t.shape[2])
                    pad_n = max_len - slen
                    if pad_n > 0:
                        k_buf[row : row + rb, :, :pad_n, :].zero_()
                        v_buf[row : row + rb, :, :pad_n, :].zero_()
                    k_buf[row : row + rb, :, pad_n:max_len, :].copy_(k_t.to(self.device))
                    v_buf[row : row + rb, :, pad_n:max_len, :].copy_(v_t.to(self.device))
                    row += rb
                new_layers.append(PreallocatedDynamicLayer(k_buf, v_buf, max_len))

        new_cache.layers = new_layers
        new_cache.layer_class_to_replicate = None

        masks: list[Any] = []
        if existing_b > 0:
            if self._attn_mask is not None:
                m_ex = self._attn_mask[:, lead_trim:] if lead_trim > 0 else self._attn_mask
                if int(m_ex.shape[1]) < max_len:
                    pad_m = torch.zeros((existing_b, max_len - int(m_ex.shape[1])), dtype=torch.long, device=self.device)
                    m_ex = torch.cat([pad_m, m_ex], dim=1)
                masks.append(m_ex)
            else:
                m_ex = torch.zeros((existing_b, max_len), dtype=torch.long, device=self.device)
                m_ex[:, max_len - eff_existing_len :] = 1
                masks.append(m_ex)
        for slen in slot_lens:
            m = torch.zeros((1, max_len), dtype=torch.long, device=self.device)
            m[:, max_len - slen :] = 1
            masks.append(m)
        init_mask = torch.cat(masks, dim=0)
        cap_cols = max_len + max(64, extra)
        buf = torch.zeros((int(init_mask.shape[0]), cap_cols), dtype=torch.long, device=self.device)
        buf[:, :max_len].copy_(init_mask)
        self._attn_mask_buf = buf
        self._attn_mask_len = max_len
        self._mask_has_zeros = (not self._is_pure_ssm) and bool((init_mask == 0).any().item())
        return new_cache, 0

    def splice(
        self,
        cache: Any | None,
        new_slots: list[PrefilledSlot],
        *,
        flush_tail: bool,
        max_tail_extra: int,
        consume_sources: bool = False,
    ) -> tuple[Any, int]:
        import torch  # type: ignore[import-not-found]

        if (new_slots and has_recurrent_layers(new_slots[0].payload)) or has_recurrent_layers(cache):
            return self._splice_hybrid(cache, new_slots, max_tail_extra=max_tail_extra)

        self._is_pure_ssm = False
        existing_pairs: list[Any] = list(extract_kv_pairs(cache)) if cache is not None else []
        existing_b = int(existing_pairs[0][0].shape[0]) if existing_pairs else 0
        existing_len = int(existing_pairs[0][0].shape[2]) if existing_pairs else 0
        lead_trim = 0
        if existing_pairs and self._attn_mask is not None:
            lead_trim = min(_leading_zero_cols(self._attn_mask), max(0, existing_len - 1))
        eff_existing_len = existing_len - lead_trim
        slot_pairs_list = [s.payload for s in new_slots]
        slot_lens = [int(p[0][0].shape[2]) for p in slot_pairs_list]
        n_layers = len(existing_pairs) if existing_pairs else len(slot_pairs_list[0])
        max_len = max([eff_existing_len] + slot_lens)
        total_b = existing_b + len(slot_pairs_list)

        new_cache: Any | None = None
        try:
            from transformers.cache_utils import DynamicCache  # type: ignore[import-not-found]

            cand_cache = DynamicCache()
            if hasattr(cand_cache, "layers") and hasattr(cand_cache, "layer_class_to_replicate"):
                new_cache = cand_cache
        except Exception:
            new_cache = None

        if new_cache is not None:
            ref_k, ref_v = existing_pairs[0] if existing_pairs else slot_pairs_list[0][0]
            h_kv = int(ref_k.shape[1])
            d_k = int(ref_k.shape[3])
            d_v = int(ref_v.shape[3])
            k_dtype = ref_k.dtype
            v_dtype = ref_v.dtype
            raw_cap = max_len + max(1, int(max_tail_extra))
            cap = ((raw_cap + 255) // 256) * 256 if max_len >= 512 else raw_cap
            old_layers = getattr(cache, "layers", None) if (consume_sources and cache is not None) else None
            new_layers: list[Any] = []
            for l_i in range(n_layers):
                k_buf = torch.empty((total_b, h_kv, cap, d_k), dtype=k_dtype, device=self.device)
                v_buf = torch.empty((total_b, h_kv, cap, d_v), dtype=v_dtype, device=self.device)
                row = 0
                if existing_pairs:
                    ek, ev = existing_pairs[l_i]
                    if lead_trim > 0:
                        ek = ek[:, :, lead_trim:, :]
                        ev = ev[:, :, lead_trim:, :]
                    e_len = int(ek.shape[2])
                    pad_n = max_len - e_len
                    if pad_n > 0:
                        k_buf[row : row + existing_b, :, :pad_n, :].zero_()
                        v_buf[row : row + existing_b, :, :pad_n, :].zero_()
                    k_buf[row : row + existing_b, :, pad_n:max_len, :].copy_(ek.to(self.device))
                    v_buf[row : row + existing_b, :, pad_n:max_len, :].copy_(ev.to(self.device))
                    row += existing_b
                    if consume_sources:
                        existing_pairs[l_i] = None
                        if old_layers is not None and l_i < len(old_layers):
                            old_lyr = old_layers[l_i]
                            if hasattr(old_lyr, "_k_buf"):
                                old_lyr._k_buf = None
                                old_lyr._v_buf = None
                for sp in slot_pairs_list:
                    sk, sv = sp[l_i]
                    s_len = int(sk.shape[2])
                    pad_n = max_len - s_len
                    if pad_n > 0:
                        k_buf[row : row + 1, :, :pad_n, :].zero_()
                        v_buf[row : row + 1, :, :pad_n, :].zero_()
                    k_buf[row : row + 1, :, pad_n:max_len, :].copy_(sk.to(self.device))
                    v_buf[row : row + 1, :, pad_n:max_len, :].copy_(sv.to(self.device))
                    row += 1
                    if consume_sources and isinstance(sp, list):
                        sp[l_i] = None
                new_layers.append(PreallocatedDynamicLayer(k_buf, v_buf, max_len))
            new_cache.layers = new_layers
            new_cache.layer_class_to_replicate = None
        else:
            def _pad_left(t: Any, target_len: int) -> Any:
                pad_n = target_len - int(t.shape[2])
                if pad_n <= 0:
                    return t
                z = torch.zeros((t.shape[0], t.shape[1], pad_n, t.shape[3]), dtype=t.dtype, device=t.device)
                return torch.cat([z, t], dim=2)

            merged_pairs: list[tuple[Any, Any]] = []
            for l_i in range(n_layers):
                ks: list[Any] = []
                vs: list[Any] = []
                if existing_pairs:
                    ek, ev = existing_pairs[l_i]
                    if lead_trim > 0:
                        ek = ek[:, :, lead_trim:, :]
                        ev = ev[:, :, lead_trim:, :]
                    ks.append(_pad_left(ek, max_len))
                    vs.append(_pad_left(ev, max_len))
                for sp in slot_pairs_list:
                    ks.append(_pad_left(sp[l_i][0].to(self.device), max_len))
                    vs.append(_pad_left(sp[l_i][1].to(self.device), max_len))
                merged_pairs.append((torch.cat(ks, dim=0), torch.cat(vs, dim=0)))
            new_cache = build_preallocated_cache(merged_pairs, max_extra=max_tail_extra)

        masks: list[Any] = []
        ex_has_zeros = False
        ex_needs_sync = False
        ex_mask_ref = None
        if existing_b > 0:
            if self._attn_mask is not None:
                m_ex = self._attn_mask[:, lead_trim:] if lead_trim > 0 else self._attn_mask
                if int(m_ex.shape[1]) < max_len:
                    ex_has_zeros = True
                    pad_m = torch.zeros((existing_b, max_len - int(m_ex.shape[1])), dtype=torch.long, device=self.device)
                    m_ex = torch.cat([pad_m, m_ex], dim=1)
                elif lead_trim == 0:
                    ex_has_zeros = bool(self._mask_has_zeros)
                else:
                    ex_needs_sync = True
                    ex_mask_ref = m_ex
                masks.append(m_ex)
            else:
                ex_has_zeros = eff_existing_len < max_len
                m_ex = torch.zeros((existing_b, max_len), dtype=torch.long, device=self.device)
                m_ex[:, max_len - eff_existing_len :] = 1
                masks.append(m_ex)
        for slen in slot_lens:
            m = torch.zeros((1, max_len), dtype=torch.long, device=self.device)
            m[:, max_len - slen :] = 1
            masks.append(m)
        init_mask = torch.cat(masks, dim=0)
        cap_cols = max_len + max(64, int(max_tail_extra))
        buf = torch.zeros((int(init_mask.shape[0]), cap_cols), dtype=torch.long, device=self.device)
        buf[:, :max_len].copy_(init_mask)
        self._attn_mask_buf = buf
        self._attn_mask_len = max_len
        if any(slen < max_len for slen in slot_lens) or ex_has_zeros:
            self._mask_has_zeros = True
        elif ex_needs_sync and ex_mask_ref is not None:
            self._mask_has_zeros = bool((ex_mask_ref == 0).any().item())
        else:
            self._mask_has_zeros = False
        return new_cache, 0

    def shrink(self, cache: Any, keep_idx: Any) -> Any:
        layers = getattr(cache, "layers", None)
        if layers is not None and len(layers) > 0:
            for lyr in layers:
                if hasattr(lyr, "batch_select_indices"):
                    lyr.batch_select_indices(keep_idx)
                elif isinstance(getattr(lyr, "state", None), dict):
                    lyr.state = map_state_value(
                        lyr.state,
                        lambda t: t.index_select(0, keep_idx.to(t.device)).contiguous(),
                    )
                if hasattr(lyr, "conv_states") or hasattr(lyr, "recurrent_states"):
                    for d_attr in ("conv_states", "recurrent_states"):
                        st_d = getattr(lyr, d_attr, None)
                        if isinstance(st_d, dict):
                            for k, v in list(st_d.items()):
                                if v is not None and hasattr(v, "index_select"):
                                    st_d[k] = v.index_select(0, keep_idx).contiguous()
        elif isinstance(getattr(cache, "states", None), list):
            cache.states = [
                map_state_value(
                    st,
                    lambda t: t.index_select(0, keep_idx.to(t.device)).contiguous(),
                )
                if isinstance(st, dict)
                else st
                for st in cache.states
            ]
        elif getattr(cache, "conv_states", None) is not None or getattr(cache, "ssm_states", None) is not None:
            for list_attr in ("conv_states", "ssm_states"):
                lst = getattr(cache, list_attr, None)
                if isinstance(lst, list):
                    for idx_l, t in enumerate(lst):
                        if t is not None and hasattr(t, "index_select"):
                            lst[idx_l] = t.index_select(0, keep_idx.to(t.device)).contiguous()
        if self._attn_mask_buf is not None:
            self._attn_mask_buf = self._attn_mask_buf.index_select(0, keep_idx)
            if self._attn_mask_len > 0 and self._mask_has_zeros and not self._is_pure_ssm:
                self._mask_has_zeros = bool(
                    (self._attn_mask_buf[:, : self._attn_mask_len] == 0).any().item()
                )
        return cache

    def prepare_step(
        self,
        cache: Any,
        active_t: Any,
        *,
        step_len: int = 1,
        need_rec_snapshot: bool = False,
    ) -> tuple[int, Any]:
        import torch  # type: ignore[import-not-found]

        layers = getattr(cache, "layers", None)
        cur_len = self._attn_mask_len
        rec_snap: Any = None
        if is_fla_cache_obj(cache):
            if isinstance(layers, (list, tuple)) and layers:
                for lyr in layers:
                    st = getattr(lyr, "state", None)
                    if isinstance(st, dict) and st.get("attn_state") is not None:
                        fl_a, _ = flatten_state_value(st["attn_state"])
                        if fl_a and fl_a[0][1].numel() > 0:
                            cur_len = int(fl_a[0][1].shape[1])
                            break
                if need_rec_snapshot:
                    fla_snap: list[tuple[int, dict[str, Any], int]] = []
                    for idx_l, lyr in enumerate(layers):
                        st = getattr(lyr, "state", None)
                        prev_seen = int(getattr(lyr, "_seen_tokens", 0) or 0)
                        if isinstance(st, dict):
                            saved_k: dict[str, Any] = {}
                            for k_rec in ("recurrent_state", "conv_state", "ffn_state"):
                                rv = st.get(k_rec)
                                if rv is not None:
                                    saved_k[k_rec] = map_state_value(rv, lambda t: t.detach().clone())
                            if saved_k:
                                fla_snap.append((idx_l, saved_k, prev_seen))
                    if fla_snap:
                        rec_snap = ("fla", fla_snap)
            elif isinstance(getattr(cache, "states", None), list):
                for st in cache.states:
                    if isinstance(st, dict) and st.get("attn_state") is not None:
                        fl_a, _ = flatten_state_value(st["attn_state"])
                        if fl_a and fl_a[0][1].numel() > 0:
                            cur_len = int(fl_a[0][1].shape[1])
                            break
                if need_rec_snapshot:
                    leg_snap: list[tuple[int, dict[str, Any]]] = []
                    for idx_l, st in enumerate(cache.states):
                        if isinstance(st, dict):
                            saved_k = {
                                k_rec: map_state_value(st[k_rec], lambda t: t.detach().clone())
                                for k_rec in ("recurrent_state", "conv_state", "ffn_state")
                                if st.get(k_rec) is not None
                            }
                            if saved_k:
                                leg_snap.append((idx_l, saved_k))
                    if leg_snap:
                        rec_snap = ("fla_legacy", leg_snap, int(getattr(cache, "_seen_tokens", 0) or 0))
        elif layers:
            for lyr in layers:
                k_cand = getattr(lyr, "keys", None)
                if hasattr(lyr, "_k_buf") or (torch.is_tensor(k_cand) and k_cand.numel() > 0):
                    cur_len = int(lyr.get_seq_length())
                    break
            if need_rec_snapshot:
                for idx_l, lyr in enumerate(layers):
                    if hasattr(lyr, "conv_states") or hasattr(lyr, "recurrent_states"):
                        if rec_snap is None:
                            rec_snap = []
                        cs = {k: v.detach().clone() for k, v in (getattr(lyr, "conv_states", None) or {}).items() if torch.is_tensor(v)}
                        rs = {k: v.detach().clone() for k, v in (getattr(lyr, "recurrent_states", None) or {}).items() if torch.is_tensor(v)}
                        rec_snap.append((idx_l, cs, rs))
        elif need_rec_snapshot and (
            getattr(cache, "conv_states", None) is not None or getattr(cache, "ssm_states", None) is not None
        ):
            cs_l = [t.detach().clone() if torch.is_tensor(t) else t for t in (getattr(cache, "conv_states", None) or ())]
            ss_l = [t.detach().clone() if torch.is_tensor(t) else t for t in (getattr(cache, "ssm_states", None) or ())]
            rec_snap = ("mamba_v4", cs_l, ss_l)

        prev_mlen = self._attn_mask_len
        prev_has_zeros = self._mask_has_zeros
        if self._attn_mask_buf is not None:
            s_len = int(step_len)
            end_mlen = prev_mlen + s_len
            cap = int(self._attn_mask_buf.shape[1])
            if end_mlen > cap:
                new_cap = max(end_mlen + 128, cap * 2)
                new_buf = torch.zeros(
                    (int(self._attn_mask_buf.shape[0]), new_cap),
                    dtype=self._attn_mask_buf.dtype,
                    device=self._attn_mask_buf.device,
                )
                if prev_mlen > 0:
                    new_buf[:, :prev_mlen].copy_(self._attn_mask_buf[:, :prev_mlen])
                self._attn_mask_buf = new_buf
            act_col = active_t.long()[:, None].expand(-1, s_len)
            self._attn_mask_buf[:, prev_mlen:end_mlen].copy_(act_col)
            self._attn_mask_len = end_mlen
        return cur_len, (cur_len, prev_mlen, prev_has_zeros, rec_snap)

    def rollback_step(self, cache: Any, snapshot: Any) -> None:
        prev_len = int(snapshot[0])
        prev_mlen = int(snapshot[1])
        prev_has_zeros = snapshot[2] if len(snapshot) > 2 else self._mask_has_zeros
        rec_snap = snapshot[3] if len(snapshot) > 3 else None
        if is_fla_cache_obj(cache):
            layers = getattr(cache, "layers", None)
            if isinstance(layers, (list, tuple)) and layers:
                for lyr in layers:
                    st = getattr(lyr, "state", None)
                    if isinstance(st, dict) and st.get("attn_state") is not None:
                        st["attn_state"] = map_state_value(
                            st["attn_state"],
                            lambda t: t[:, :prev_len].contiguous(),
                        )
                        if hasattr(lyr, "_seen_tokens"):
                            lyr._seen_tokens = prev_len
                if isinstance(rec_snap, tuple) and len(rec_snap) == 2 and rec_snap[0] == "fla":
                    for idx_l, saved_k, prev_seen in rec_snap[1]:
                        lyr = layers[idx_l]
                        st = getattr(lyr, "state", None)
                        if isinstance(st, dict):
                            for k_rec, v_saved in saved_k.items():
                                st[k_rec] = map_state_value(v_saved, lambda t: t.clone())
                        if hasattr(lyr, "_seen_tokens"):
                            lyr._seen_tokens = prev_seen
            elif isinstance(getattr(cache, "states", None), list):
                for st in cache.states:
                    if isinstance(st, dict) and st.get("attn_state") is not None:
                        st["attn_state"] = map_state_value(
                            st["attn_state"],
                            lambda t: t[:, :prev_len].contiguous(),
                        )
                if isinstance(rec_snap, tuple) and len(rec_snap) == 3 and rec_snap[0] == "fla_legacy":
                    for idx_l, saved_k in rec_snap[1]:
                        st = cache.states[idx_l]
                        if isinstance(st, dict):
                            for k_rec, v_saved in saved_k.items():
                                st[k_rec] = map_state_value(v_saved, lambda t: t.clone())
                    if hasattr(cache, "_seen_tokens"):
                        cache._seen_tokens = int(rec_snap[2])
            if hasattr(cache, "_seen_tokens"):
                cache._seen_tokens = prev_len
        else:
            layers = getattr(cache, "layers", None)
            if layers is not None:
                for lyr in layers:
                    if hasattr(lyr, "recurrent_states"):
                        k_cand = getattr(lyr, "keys", None)
                        v_cand = getattr(lyr, "values", None)
                        if hasattr(k_cand, "ndim") and k_cand.ndim >= 3 and int(k_cand.shape[-2]) > prev_len:
                            lyr.keys = k_cand[..., :prev_len, :].contiguous()
                        if hasattr(v_cand, "ndim") and v_cand.ndim >= 3 and int(v_cand.shape[-2]) > prev_len:
                            lyr.values = v_cand[..., :prev_len, :].contiguous()
                    elif hasattr(lyr, "crop"):
                        lyr.crop(prev_len)
                if isinstance(rec_snap, list):
                    for idx_l, cs, rs in rec_snap:
                        lyr = layers[idx_l]
                        if hasattr(lyr, "conv_states") and cs:
                            for k, v in cs.items():
                                lyr.conv_states[k] = v.clone()
                        if hasattr(lyr, "recurrent_states") and rs:
                            for k, v in rs.items():
                                lyr.recurrent_states[k] = v.clone()
            elif isinstance(rec_snap, tuple) and len(rec_snap) == 3 and rec_snap[0] == "mamba_v4":
                if getattr(cache, "conv_states", None) is not None and rec_snap[1]:
                    cache.conv_states = [t.clone() if hasattr(t, "clone") else t for t in rec_snap[1]]
                if getattr(cache, "ssm_states", None) is not None and rec_snap[2]:
                    cache.ssm_states = [t.clone() if hasattr(t, "clone") else t for t in rec_snap[2]]
        if self._attn_mask_buf is not None:
            self._attn_mask_len = prev_mlen
            self._mask_has_zeros = bool(prev_has_zeros)

    def trim_to_len(self, cache: Any, target_len: int) -> None:
        """Trim KV layers and attention mask to exact `target_len` (used after speculative verify)."""
        tgt = int(target_len)
        if is_fla_cache_obj(cache):
            for lyr in getattr(cache, "layers", ()) or ():
                st = getattr(lyr, "state", None)
                if isinstance(st, dict) and st.get("attn_state") is not None:
                    st["attn_state"] = map_state_value(st["attn_state"], lambda t: t[:, :tgt].contiguous())
                    if hasattr(lyr, "_seen_tokens"):
                        lyr._seen_tokens = tgt
            if hasattr(cache, "_seen_tokens"):
                cache._seen_tokens = tgt
        else:
            layers = getattr(cache, "layers", None)
            if layers is not None:
                for lyr in layers:
                    if hasattr(lyr, "crop"):
                        lyr.crop(tgt)
        if self._attn_mask_buf is not None and self._attn_mask_len > tgt:
            self._attn_mask_len = tgt

    def mean_kv_per_head(self, cache: Any, tail_real_lens: Any) -> Any:
        if self._attn_mask is not None:
            return self._attn_mask.float().sum(dim=1)
        return tail_real_lens.float()

    def bind(self, cache: Any | None) -> None:
        return None

    def clear(self) -> None:
        self._attn_mask = None
        self._mask_has_zeros = False

    def attention_mask(self, cache: Any, active_t: Any) -> Any | None:
        if self._attn_mask_buf is None or not self._mask_has_zeros:
            return None
        return self._attn_mask


class HybridNonUniformCacheBackend(StandardCacheBackend):
    """`CacheBackend` for hybrid Linear/GDN + FullAttn models with per-layer non-uniform KV lengths."""

    def __init__(self, device: Any, model: Any | None = None) -> None:
        super().__init__(device)
        self._model = model
        self._layer_mask_bufs: dict[int, Any] = {}
        self._layer_mask_lens: dict[int, int] = {}
        self._layer_has_zeros: dict[int, bool] = {}
        self._hook_handles: list[Any] = []
        self._bound_cache: Any | None = None
        self._hooks_suspended: bool = False
        self._rec_pools: dict[tuple[int, str, Any], Any] = {}

    def splice(
        self,
        cache: Any | None,
        new_slots: list[PrefilledSlot],
        *,
        flush_tail: bool,
        max_tail_extra: int,
    ) -> tuple[Any, int]:
        import torch  # type: ignore[import-not-found]
        from transformers.cache_utils import DynamicCache  # type: ignore[import-not-found]

        if not ((new_slots and has_recurrent_layers(new_slots[0].payload)) or has_recurrent_layers(cache)):
            return super().splice(cache, new_slots, flush_tail=flush_tail, max_tail_extra=max_tail_extra)

        if isinstance(cache, BatchedCacheSlice):
            cache = cache.slice_row()
        slot_caches = [
            (s.payload.slice_row() if isinstance(s.payload, BatchedCacheSlice) else s.payload)
            for s in new_slots
        ]
        ref_cache = cache if cache is not None else slot_caches[0]
        if is_fla_cache_obj(ref_cache) or getattr(ref_cache, "layers", None) is None:
            return super()._splice_hybrid(cache, new_slots, max_tail_extra=max_tail_extra)
        n_layers = len(ref_cache.layers)
        src_caches = ([cache] if cache is not None else []) + slot_caches
        extra = max(16, int(max_tail_extra))

        existing_b = 0
        if cache is not None:
            for lyr in cache.layers:
                k = getattr(lyr, "keys", None)
                if k is not None and torch.is_tensor(k) and k.numel() > 0:
                    existing_b = int(k.shape[0])
                    break
            if existing_b == 0:
                for lyr in cache.layers:
                    for d_attr in ("conv_states", "recurrent_states"):
                        st_d = getattr(lyr, d_attr, None)
                        if isinstance(st_d, dict) and st_d:
                            t0 = next((v for v in st_d.values() if torch.is_tensor(v)), None)
                            if t0 is not None:
                                existing_b = int(t0.shape[0])
                                break
                    if existing_b > 0:
                        break
        total_b = existing_b + len(slot_caches)

        lead_trims: dict[int, int] = {}
        if existing_b > 0 and self._layer_mask_bufs:
            trim_layers: list[int] = []
            trim_tensors: list[Any] = []
            for l_i, mbuf in self._layer_mask_bufs.items():
                ml = int(self._layer_mask_lens.get(l_i, 0))
                if ml <= 1 or not self._layer_has_zeros.get(l_i, False):
                    lead_trims[l_i] = 0
                    continue
                col_any = (mbuf[:, :ml] != 0).any(dim=0)
                has_any = col_any.any()
                first_nz = col_any.to(torch.int32).argmax()
                trim_layers.append(l_i)
                trim_tensors.append(
                    torch.where(has_any, first_nz, torch.tensor(ml, dtype=torch.int32, device=mbuf.device))
                )
            if trim_tensors:
                vals = torch.stack(trim_tensors, dim=0).cpu().tolist()
                for l_i, v in zip(trim_layers, vals):
                    lead_trims[l_i] = int(v)

        new_cache = DynamicCache()
        new_layers: list[Any] = []
        new_mask_bufs: dict[int, Any] = {}
        new_mask_lens: dict[int, int] = {}
        new_has_zeros: dict[int, bool] = {}
        any_zeros = False

        for l_i in range(n_layers):
            ref_lyr = ref_cache.layers[l_i]
            if hasattr(ref_lyr, "conv_states") or hasattr(ref_lyr, "recurrent_states"):
                merged_lyr = copy.copy(ref_lyr)
                for d_attr in ("conv_states", "recurrent_states"):
                    if hasattr(ref_lyr, d_attr):
                        merged_dict: dict[Any, Any] = {}
                        ref_dict = getattr(ref_lyr, d_attr) or {}
                        for st_k, ref_t in ref_dict.items():
                            if not torch.is_tensor(ref_t):
                                merged_dict[st_k] = ref_t
                                continue
                            pkey = (l_i, d_attr, st_k)
                            pool = self._rec_pools.get(pkey)
                            tail_shape = tuple(ref_t.shape[1:])
                            need_alloc = (
                                pool is None
                                or int(pool.shape[0]) < total_b
                                or tuple(pool.shape[1:]) != tail_shape
                                or pool.dtype != ref_t.dtype
                            )
                            if need_alloc:
                                new_cap = max(total_b, max(4, (int(pool.shape[0]) * 2) if pool is not None else 4))
                                new_pool = torch.empty((new_cap, *tail_shape), dtype=ref_t.dtype, device=self.device)
                                if cache is not None and existing_b > 0:
                                    ex_t = getattr(cache.layers[l_i], d_attr)[st_k].detach()
                                    new_pool[:existing_b].copy_(ex_t.to(device=self.device, dtype=ref_t.dtype))
                                pool = new_pool
                                self._rec_pools[pkey] = pool
                            elif cache is not None and existing_b > 0:
                                ex_t = getattr(cache.layers[l_i], d_attr)[st_k].detach()
                                if ex_t.device != self.device or ex_t.data_ptr() != pool.data_ptr():
                                    pool[:existing_b].copy_(ex_t.to(device=self.device, dtype=pool.dtype))
                            row_r = existing_b
                            for sc in slot_caches:
                                st_t = getattr(sc.layers[l_i], d_attr)[st_k].detach()
                                rb = int(st_t.shape[0])
                                pool[row_r : row_r + rb].copy_(st_t.to(device=self.device, dtype=pool.dtype))
                                row_r += rb
                            merged_dict[st_k] = pool[:row_r]
                        setattr(merged_lyr, d_attr, merged_dict)
                for b_attr in (
                    "is_conv_states_initialized",
                    "is_recurrent_states_initialized",
                    "has_previous_state",
                    "conv_kernel_size",
                ):
                    if hasattr(ref_lyr, b_attr):
                        v = getattr(ref_lyr, b_attr)
                        if isinstance(v, dict):
                            setattr(merged_lyr, b_attr, dict(v))
                new_layers.append(merged_lyr)
            else:
                lens_i: list[int] = []
                bsz = 0
                h_kv = d_k = d_v = 0
                k_dtype = v_dtype = None
                for sc in src_caches:
                    lyr_s = sc.layers[l_i]
                    k_ref = getattr(lyr_s, "keys")
                    v_ref = getattr(lyr_s, "values")
                    lens_i.append(int(k_ref.shape[2]))
                    bsz += int(k_ref.shape[0])
                    if k_dtype is None:
                        h_kv = int(k_ref.shape[1])
                        d_k = int(k_ref.shape[-1])
                        d_v = int(v_ref.shape[-1])
                        k_dtype = k_ref.dtype
                        v_dtype = v_ref.dtype
                lead_trim_i = 0
                m_ex_trimmed = None
                if existing_b > 0 and l_i in self._layer_mask_bufs:
                    m_ex_raw = self._layer_mask_bufs[l_i][:, : self._layer_mask_lens[l_i]]
                    lead_trim_i = min(lead_trims.get(l_i, 0), max(0, lens_i[0] - 1))
                    lens_i[0] -= lead_trim_i
                    m_ex_trimmed = m_ex_raw[:, lead_trim_i:] if lead_trim_i > 0 else m_ex_raw
                max_li = max(lens_i)
                init_len = max_li
                cap = init_len + extra
                k_buf = torch.empty((bsz, h_kv, cap, d_k), dtype=k_dtype, device=self.device)
                v_buf = torch.empty((bsz, h_kv, cap, d_v), dtype=v_dtype, device=self.device)
                row_off = 0
                for src_idx, (sc, slen) in enumerate(zip(src_caches, lens_i)):
                    lyr_s = sc.layers[l_i]
                    k_t = getattr(lyr_s, "keys").detach()
                    v_t = getattr(lyr_s, "values").detach()
                    if src_idx == 0 and existing_b > 0 and lead_trim_i > 0:
                        k_t = k_t[:, :, lead_trim_i:, :]
                        v_t = v_t[:, :, lead_trim_i:, :]
                    rb = int(k_t.shape[0])
                    pad_l = max_li - slen
                    if pad_l > 0:
                        k_buf[row_off : row_off + rb, :, :pad_l, :].zero_()
                        v_buf[row_off : row_off + rb, :, :pad_l, :].zero_()
                    k_buf[row_off : row_off + rb, :, pad_l:max_li, :].copy_(k_t.to(self.device))
                    v_buf[row_off : row_off + rb, :, pad_l:max_li, :].copy_(v_t.to(self.device))
                    row_off += rb
                new_layers.append(PreallocatedDynamicLayer(k_buf, v_buf, init_len))

                masks_i: list[Any] = []
                ex_hz_i = False
                ex_need_sync_i = False
                ex_ref_i = None
                if existing_b > 0 and m_ex_trimmed is not None:
                    m_ex = m_ex_trimmed
                    if int(m_ex.shape[1]) < max_li:
                        ex_hz_i = True
                        pad_m = torch.zeros((existing_b, max_li - int(m_ex.shape[1])), dtype=torch.bool, device=self.device)
                        m_ex = torch.cat([pad_m, m_ex], dim=1)
                    elif lead_trim_i == 0:
                        ex_hz_i = bool(self._layer_has_zeros.get(l_i, False))
                    else:
                        ex_need_sync_i = True
                        ex_ref_i = m_ex
                    masks_i.append(m_ex)
                    slot_lens_only = lens_i[1:]
                else:
                    slot_lens_only = lens_i
                for slen in slot_lens_only:
                    m = torch.zeros((1, max_li), dtype=torch.bool, device=self.device)
                    m[:, max_li - slen :] = True
                    masks_i.append(m)
                init_m = torch.cat(masks_i, dim=0)
                m_buf = torch.zeros((int(init_m.shape[0]), max_li + max(64, extra)), dtype=torch.bool, device=self.device)
                m_buf[:, :max_li].copy_(init_m)
                if any(slen < max_li for slen in slot_lens_only) or ex_hz_i:
                    hz = True
                elif ex_need_sync_i and ex_ref_i is not None:
                    hz = bool((~ex_ref_i).any().item())
                else:
                    hz = False
                new_mask_bufs[l_i] = m_buf
                new_mask_lens[l_i] = max_li
                new_has_zeros[l_i] = hz
                any_zeros = any_zeros or hz

        new_cache.layers = new_layers
        new_cache.layer_class_to_replicate = None
        self._layer_mask_bufs = new_mask_bufs
        self._layer_mask_lens = new_mask_lens
        self._layer_has_zeros = new_has_zeros
        self._is_pure_ssm = len(new_mask_bufs) == 0
        self._mask_has_zeros = any_zeros
        self._attn_mask_len = max(new_mask_lens.values()) if new_mask_lens else 0
        self._attn_mask_buf = None
        return new_cache, 0

    def shrink(self, cache: Any, keep_idx: Any) -> Any:
        import torch  # type: ignore[import-not-found]

        keep_py = keep_idx.tolist() if hasattr(keep_idx, "tolist") else [int(x) for x in keep_idx]
        n_keep = len(keep_py)
        layers = getattr(cache, "layers", None)
        if layers is not None:
            for l_i, lyr in enumerate(layers):
                if hasattr(lyr, "batch_select_indices"):
                    lyr.batch_select_indices(keep_idx)
                if hasattr(lyr, "conv_states") or hasattr(lyr, "recurrent_states"):
                    for d_attr in ("conv_states", "recurrent_states"):
                        st_d = getattr(lyr, d_attr, None)
                        if isinstance(st_d, dict):
                            for st_k, v in list(st_d.items()):
                                if v is None or not hasattr(v, "index_select"):
                                    continue
                                pool = self._rec_pools.get((l_i, d_attr, st_k))
                                if pool is not None and v.data_ptr() == pool.data_ptr():
                                    if not compact_rows_inplace(pool, keep_py):
                                        tmp = pool.index_select(0, keep_idx).clone()
                                        pool[:n_keep].copy_(tmp)
                                    st_d[st_k] = pool[:n_keep]
                                else:
                                    st_d[st_k] = v.index_select(0, keep_idx).contiguous()
        if self._attn_mask_buf is not None:
            self._attn_mask_buf = self._attn_mask_buf.index_select(0, keep_idx)
            if self._attn_mask_len > 0 and self._mask_has_zeros and not self._is_pure_ssm:
                self._mask_has_zeros = bool(
                    (self._attn_mask_buf[:, : self._attn_mask_len] == 0).any().item()
                )
        check_layers: list[int] = []
        check_flags: list[Any] = []
        for l_i, buf in list(self._layer_mask_bufs.items()):
            sb = buf.index_select(0, keep_idx)
            self._layer_mask_bufs[l_i] = sb
            if self._layer_has_zeros.get(l_i, True):
                ml = self._layer_mask_lens[l_i]
                check_layers.append(l_i)
                check_flags.append((~sb[:, :ml]).any())
            else:
                self._layer_has_zeros[l_i] = False
        if check_flags:
            vals = torch.stack(check_flags, dim=0).cpu().tolist()
            for l_i, v in zip(check_layers, vals):
                self._layer_has_zeros[l_i] = bool(v)
        self._mask_has_zeros = any(self._layer_has_zeros.values())
        return cache

    def prepare_step(
        self,
        cache: Any,
        active_t: Any,
        *,
        step_len: int = 1,
        need_rec_snapshot: bool = False,
    ) -> tuple[int, Any]:
        import torch  # type: ignore[import-not-found]

        if not self._layer_mask_bufs:
            return super().prepare_step(cache, active_t, step_len=step_len, need_rec_snapshot=need_rec_snapshot)
        layers = getattr(cache, "layers", None)
        rec_snap: list[tuple[int, dict[Any, Any], dict[Any, Any]]] | None = None
        prev_lens: dict[int, int] = {}
        if layers:
            for idx_l, lyr in enumerate(layers):
                if hasattr(lyr, "conv_states") or hasattr(lyr, "recurrent_states"):
                    if need_rec_snapshot:
                        if rec_snap is None:
                            rec_snap = []
                        cs = {k: v.detach().clone() for k, v in (getattr(lyr, "conv_states", None) or {}).items() if torch.is_tensor(v)}
                        rs = {k: v.detach().clone() for k, v in (getattr(lyr, "recurrent_states", None) or {}).items() if torch.is_tensor(v)}
                        rec_snap.append((idx_l, cs, rs))
                elif hasattr(lyr, "get_seq_length"):
                    prev_lens[idx_l] = int(lyr.get_seq_length())

        s_len = int(step_len)
        act_bool = (active_t > 0)[:, None].expand(-1, s_len)
        prev_mlens = dict(self._layer_mask_lens)
        prev_hz = dict(self._layer_has_zeros)
        for l_i, buf in list(self._layer_mask_bufs.items()):
            pml = prev_mlens[l_i]
            eml = pml + s_len
            cap = int(buf.shape[1])
            if eml > cap:
                new_cap = max(eml + 128, cap * 2)
                nb = torch.zeros((int(buf.shape[0]), new_cap), dtype=torch.bool, device=buf.device)
                if pml > 0:
                    nb[:, :pml].copy_(buf[:, :pml])
                buf = nb
                self._layer_mask_bufs[l_i] = buf
            buf[:, pml:eml].copy_(act_bool)
            self._layer_mask_lens[l_i] = eml
        first_len = next(iter(prev_lens.values()), 0)
        return first_len, (prev_lens, prev_mlens, prev_hz, rec_snap)

    def rollback_step(self, cache: Any, snapshot: Any) -> None:
        if not isinstance(snapshot, tuple) or not isinstance(snapshot[0], dict):
            return super().rollback_step(cache, snapshot)
        prev_lens, prev_mlens, prev_hz, rec_snap = snapshot
        layers = getattr(cache, "layers", None)
        if layers is not None:
            for idx_l, plen in prev_lens.items():
                lyr_p = layers[idx_l]
                if hasattr(lyr_p, "recurrent_states"):
                    k_c = getattr(lyr_p, "keys", None)
                    v_c = getattr(lyr_p, "values", None)
                    if hasattr(k_c, "ndim") and k_c.ndim >= 3 and int(k_c.shape[-2]) > int(plen):
                        lyr_p.keys = k_c[..., : int(plen), :].contiguous()
                    if hasattr(v_c, "ndim") and v_c.ndim >= 3 and int(v_c.shape[-2]) > int(plen):
                        lyr_p.values = v_c[..., : int(plen), :].contiguous()
                elif hasattr(lyr_p, "crop"):
                    lyr_p.crop(int(plen))
            if rec_snap:
                for idx_l, cs, rs in rec_snap:
                    lyr = layers[idx_l]
                    for attr, d in (("conv_states", cs), ("recurrent_states", rs)):
                        if hasattr(lyr, attr) and d:
                            for k, v in d.items():
                                getattr(lyr, attr)[k] = v.clone()
        self._layer_mask_lens = dict(prev_mlens)
        self._layer_has_zeros = dict(prev_hz)
        self._mask_has_zeros = any(self._layer_has_zeros.values())

    def bind(self, cache: Any | None) -> None:
        self._bound_cache = cache
        if self._model is None or self._hook_handles:
            return

        _, layers, _, _ = unwrap_inner_and_layers(self._model)
        for idx_l, lyr in enumerate(layers):
            attn = getattr(lyr, "self_attn", None)
            if attn is None:
                continue

            def _make_pre(layer_i: int):
                def _pre(_m: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[Any, dict[str, Any]] | None:
                    if self._hooks_suspended or self._bound_cache is None:
                        return None
                    pkv = kwargs.get("past_key_values")
                    if pkv is None:
                        pkv = kwargs.get("past_key_value")
                    if pkv is None:
                        pkv = kwargs.get("cache")
                    if pkv is not None and pkv is not self._bound_cache:
                        return None
                    if not self._layer_has_zeros.get(layer_i, False):
                        if "attention_mask" in kwargs and kwargs["attention_mask"] is not None:
                            nk = dict(kwargs)
                            nk["attention_mask"] = None
                            return args, nk
                        return None
                    buf = self._layer_mask_bufs.get(layer_i)
                    ml = self._layer_mask_lens.get(layer_i, 0)
                    if buf is None or ml <= 0:
                        return None
                    m4 = buf[:, :ml][:, None, None, :]
                    nk = dict(kwargs)
                    nk["attention_mask"] = m4
                    return args, nk
                return _pre

            self._hook_handles.append(attn.register_forward_pre_hook(_make_pre(idx_l), with_kwargs=True))

    def clear(self) -> None:
        super().clear()
        self._layer_mask_bufs.clear()
        self._layer_mask_lens.clear()
        self._layer_has_zeros.clear()
        self._rec_pools.clear()
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()
        self._bound_cache = None

    def attention_mask(self, cache: Any, active_t: Any) -> Any | None:
        return None


__all__ = [
    "CacheBackend",
    "HybridNonUniformCacheBackend",
    "StandardCacheBackend",
]
