"""Pluggable vLLM-style iteration-level continuous batching decode engine.

Decouples the high-throughput continuous-batching loop (slot eviction, mid-flight splice,
zero-sync GPU state tracking, VRAM watermark admission with cached-free pool, bit-exact
mid-layer OOM soft preemption, and `BatchControlProtocol` dynamic batching) from any specific
KV-cache implementation via the `CacheBackend` and `DecodeHook` protocols.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import os
import queue as _queue_mod
import sys
import threading
import time
from typing import Any, Callable, Protocol, runtime_checkable

from celeris.introspect import (
    ExecutionPlan,
    PerfMode,
    inspect_model,
    negotiate_execution_plan,
)
from celeris.kv_utils import (
    PreallocatedDynamicLayer,
    compact_rows_inplace,
    has_recurrent_layers,
    unwrap_inner_and_layers,
)
from celeris.memory import StepSnapshotLease
from celeris.model_adapter import CausalLMAdapter, auto_model_adapter
from celeris.paged_radix import (
    HybridPagedRecurrentBackend,
    HybridPagedRecurrentCache,
    KVBlockPoolExhaustedError,
    PagedRadixBackend,
    PagedRadixCache,
    PureRecurrentStaticBackend,
    PureRecurrentStaticCache,
)
from celeris.prefill import AsyncPrefillPipeline
from celeris.sampling import apply_repetition_penalty, sample_next_tokens_deterministic
from celeris.speculative import PromptLookupSpeculator
from celeris.state_tree import (
    BatchedCacheSlice,
    flatten_state_value,
    is_fla_cache_obj,
    make_empty_like_cache,
    map_state_value,
    reconstruct_state_value,
)
from celeris.step_executor import (
    AdaptiveStepExecutor,
    DEFAULT_ADAPTIVE_GRAPH_BUCKETS,
    _compute_hook_signature,
)
from celeris.strict_guard import (
    celeris_engine_scope,
    install_strict_guards,
    validate_batch_runtime,
    validate_decode_config,
)
from celeris.runtime_hooks import BatchControlProtocol, OomBackoffController, is_cuda_oom
from celeris.token_budget import (
    estimate_decode_act_bytes_per_slot,
    estimate_kv_bytes_per_token,
    estimate_recurrent_state_bytes_per_slot,
    estimate_token_budget,
)
# Optional external deadline check supported via `deadline_fn` callback (no cloud scheduler coupling)
from celeris.runtime_hooks import clear_cuda


@dataclass
class PrefilledSlot:
    """Single-item `B=1` prefilled slot ready to enter `ContinuousBatchDecoder`."""

    item: Any
    item_key: Any
    h_last: Any  # Tensor [1, 1, D_model]
    prompt_len: int
    prompt_kept_kv: float = 0.0
    payload: Any = None  # Backend-specific KV data (e.g. per-layer K/V tensors or ragged flats)
    rng_seed: int | None = None
    max_new_tokens: int | None = None
    aux: dict[str, Any] = field(default_factory=dict)


def _extract_item_max_new_tokens(slot_or_item: Any, default_cap: int) -> int:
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


def _extract_item_prefill_group(item: Any) -> Any:
    """Extract optional `prefill_group` clustering key so `prefill_batch_fn` gets homogeneous groups."""
    if isinstance(item, tuple) and len(item) >= 3 and isinstance(item[2], dict):
        return item[2].get("prefill_group")
    if isinstance(item, dict):
        return item.get("prefill_group")
    return getattr(item, "prefill_group", None)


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


@dataclass
class DecodeConfig:
    """Parameterizes continuous-batching decode behavior without touching engine internals."""

    max_new_tokens: int
    eos_ids: set[int] = field(default_factory=set)
    pad_id: int = 0
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    logits_processor: Callable[[int, Any, list[Any]], Any] | None = None
    check_every: int = 16
    refill_min_free: int = 1
    max_tail_extra: int | None = None
    flush_tail_on_refill: bool = True
    phase: str = "decode"
    vram_watermark_frac: float = 0.92
    vram_headroom_gb: float = 4.0
    max_active_tokens: int = 0
    auto_token_budget: bool = True
    on_clear_cuda: Callable[[], None] | None = None
    vram_free_total_fn: Callable[[], tuple[float, float] | None] | None = None
    # v2.3 unified zero-manual-bool execution intent & knobs
    perf_mode: PerfMode = "auto"
    use_paged_cache: bool = False
    paged_block_size: int = 16
    paged_num_blocks: int = 256
    kv_dtype: str | Any | None = None
    cuda_graph_buckets: tuple[int, ...] = DEFAULT_ADAPTIVE_GRAPH_BUCKETS
    verify_parity: bool = True
    parity_atol: float = 1e-2
    forbid_math_sdpa: bool = True
    speculative_max_ngram: int = 4
    speculative_draft_tokens: int = 4
    chunked_prefill_size: int = 4096
    prefetch_depth: int = 4
    async_on_finish: bool = True
    wave0_ramp_cap: int = 0
    wave0_ramp_steps: int = 2
    profiled_prefill_gib: float = 0.0
    log_plan: bool = False

    def __post_init__(self) -> None:
        validate_decode_config(self)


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


class DecodeHook(Protocol):
    """Optional lifecycle hooks (e.g. rolling KV compaction or telemetry capture)."""

    def can_refill(self) -> bool: ...
    def on_splice(self, new_slots: list[PrefilledSlot], *, cur_tail: int) -> None: ...
    def on_shrink(self, keep_idx: Any) -> None: ...
    def on_reset(self) -> None: ...
    def on_before_step(self, cur_pos: Any) -> None: ...
    def on_after_step(self, *, cache: Any, active_t: Any, cur_pos: Any, tail_real_lens: Any) -> tuple[Any, Any]: ...
    def on_step_abort(self) -> None: ...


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
        import copy
        import torch  # type: ignore[import-not-found]
        from transformers.cache_utils import DynamicCache  # type: ignore[import-not-found]
        from celeris.kv_utils import PreallocatedDynamicLayer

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
                            existing_len = int(fl_a[0][1].shape[1])  # FLA attn_state seq_dim == 1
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

        # Determine existing batch size & KV sequence length from first attention layer (or recurrent state)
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
            # Trim dead leading all-zero left-padding columns left behind by evicted slots so
            # KV sequence length stays strictly bounded across infinite continuous-batching waves!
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
                for b_attr in ("is_conv_states_initialized", "is_recurrent_states_initialized", "has_previous_state", "conv_kernel_size"):
                    if hasattr(ref_lyr, b_attr):
                        v = getattr(ref_lyr, b_attr)
                        if isinstance(v, dict):
                            setattr(merged_lyr, b_attr, dict(v))
                if has_kv:
                    # Parallel Hybrid layer (e.g. Falcon-H1 `LinearAttentionAndFullAttentionLayer`):
                    # merge BOTH recurrent/conv states AND left-padded KV tensors on the same layer!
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
                # MLP-only / DummyLayer (e.g. Nemotron-H `-` block with keys=None and no recurrent state)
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
        from celeris.kv_utils import (
            PreallocatedDynamicLayer,
            build_preallocated_cache,
            extract_kv_pairs,
            has_recurrent_layers,
        )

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

        # Direct layer-by-layer splice into PreallocatedDynamicLayer avoids holding 3x simultaneous
        # full-model KV copies (`existing + staged + torch.cat(merged_pairs) + new_cache`) and
        # quantizes long-context capacity to 256-token buckets to prevent allocator fragmentation.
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
        # Track whether any padding zeros actually exist; when False, `attention_mask()` returns None
        # so unmasked FLASH/cuDNN SDPA runs directly without materializing a 4D mask!
        # Compute purely on CPU whenever possible to avoid a blocking GPU->CPU sync on every splice.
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
            # Active rows never gain padding zeros after splice; finished rows are discarded,
            # so `_mask_has_zeros` only updates at splice/shrink (zero per-token CUDA sync!).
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
                        # Parallel Hybrid (`LinearAttentionAndFullAttentionLayer`): `lyr.crop()` raises
                        # in `LinearAttentionLayer.crop` without `activate_past_recording`; crop KV directly
                        # and restore `conv_states`/`recurrent_states` from `rec_snap` below.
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
    """`CacheBackend` for hybrid Linear/GDN + FullAttn models with per-layer non-uniform KV lengths.

    Pads each FullAttn layer `l_i` ONLY to `max_len[l_i]` across the batch (preserving physical
    memory savings of non-uniform cross-layer KV eviction), skips per-token recurrent-state cloning
    during steady-state decode, and binds per-layer 4D boolean mask pre-hooks only when padding exists.
    """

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
        import copy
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

        # Single coalesced GPU->CPU sync for dead left-padding trimming across ALL FullAttn layers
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
        is_sorted_asc = all(keep_py[i] < keep_py[i + 1] for i in range(n_keep - 1))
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
        from celeris.kv_utils import PreallocatedDynamicLayer, has_recurrent_layers, unwrap_inner_and_layers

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


def _velarun_owns_heartbeat(ctl: Any) -> bool:
    """Return True when VelaRun manages this process/controller so VelaRun owns `[step-hb]` exclusively.

    Celeris activates its own `[step-hb]` progress heartbeat ONLY when running standalone.
    Whenever combined with VelaRun (`EvalBatchClient`, `velarun.Scheduler`, or `run_resumable_eval`),
    VelaRun has sole ownership of `[step-hb]` emission so outer resumable totals and inner batch
    counts never interleave or oscillate.
    """
    if ctl is not None:
        if callable(getattr(ctl, "report_progress", None)):
            return True
        mod_name = str(getattr(type(ctl), "__module__", "") or "")
        if mod_name == "velarun" or mod_name.startswith("velarun."):
            return True
    if (
        os.environ.get("VR_SCHED_PID")
        or os.environ.get("VR_EVAL_BS_CTRL")
        or os.environ.get("VR_EVAL_BS_CTRL_FILE")
        or os.environ.get("VR_SCHED_HANDSHAKE")
    ):
        return True
    eval_mod = sys.modules.get("velarun.pipeline.eval_runner")
    if eval_mod is not None:
        try:
            if int(getattr(eval_mod, "_ACTIVE_RESUMABLE_DEPTH", 0) or 0) > 0:
                return True
        except Exception:
            pass
    return False


class ContinuousBatchDecoder:
    """Iteration-level continuous batching decode engine over any `CacheBackend` + `BatchControlProtocol`."""

    def __init__(
        self,
        model: Any,
        *,
        config: DecodeConfig,
        device: Any,
        backend: CacheBackend | None = None,
        batch_ctl: BatchControlProtocol | Any | None = None,
        model_adapter: CausalLMAdapter | None = None,
        accel_step_fn: Callable[..., tuple[Any, Any]] | None = None,
        deadline_fn: Callable[..., bool] | None = None,
        executor: AdaptiveStepExecutor | Any | None = None,
        keep_executor_open: bool = False,
        initial_cache: Any | None = None,
        hybrid_prefix_cache: Any | None = None,
    ) -> None:
        self.model = model
        self.config = config
        self.device = device
        self.adapter = model_adapter if model_adapter is not None else auto_model_adapter(model)
        self.inner = self.adapter.inner
        self.layers_mod = self.adapter.layers
        self.emb_layer = self.adapter.emb_layer
        self.lm_head = self.adapter.lm_head
        self.n_layers = len(self.layers_mod)
        if backend is not None:
            self.backend: CacheBackend = backend
        elif config.use_paged_cache and bool(getattr(self.adapter, "supports_paged_radix", True)):
            self.backend = PagedRadixBackend(
                self.adapter,
                device=device,
                kv_dtype=config.kv_dtype,
                block_size=config.paged_block_size,
                num_blocks=config.paged_num_blocks,
            )
        elif (
            config.use_paged_cache
            and bool(getattr(self.adapter, "supports_hybrid_paged", False))
            and getattr(device, "type", str(device)).lower().startswith("cuda")
        ):
            self.backend = HybridPagedRecurrentBackend(
                self.adapter,
                device=device,
                kv_dtype=config.kv_dtype,
                block_size=config.paged_block_size,
                num_blocks=config.paged_num_blocks,
            )
        elif (
            config.use_paged_cache
            and bool(getattr(self.adapter, "is_hybrid_attn", False))
            and not bool(getattr(self.adapter, "full_attn_layer_indices", ()))
            and getattr(device, "type", str(device)).lower().startswith("cuda")
        ):
            self.backend = PureRecurrentStaticBackend(self.adapter, device=device)
        else:
            self.backend = StandardCacheBackend(device)
        self.batch_ctl = batch_ctl
        self._accel_step_fn = accel_step_fn
        self._deadline_fn = deadline_fn
        self._provided_executor = executor
        self._keep_executor_open = bool(keep_executor_open)
        self._initial_cache = initial_cache
        self.hybrid_prefix_cache = hybrid_prefix_cache
        self.last_cache: Any | None = None

        self.eos_ids = {int(x) for x in config.eos_ids}
        raw_pad = int(config.pad_id)
        emb_lim = getattr(self.emb_layer, "num_embeddings", None)
        if raw_pad < 0 or (isinstance(emb_lim, int) and emb_lim > 0 and raw_pad >= emb_lim):
            raw_pad = 0
        self.pad_id = raw_pad
        self.max_new_tokens = max(1, int(config.max_new_tokens))
        self.temperature = float(config.temperature)
        self.top_p = float(config.top_p)
        self.top_k = max(0, int(getattr(config, "top_k", 0) or 0))
        self.min_p = max(0.0, float(getattr(config, "min_p", 0.0) or 0.0))
        self.repetition_penalty = float(getattr(config, "repetition_penalty", 1.0) or 1.0)
        self.logits_processor = getattr(config, "logits_processor", None)
        self.check_every = max(1, int(config.check_every))
        self.refill_min_free = max(1, int(config.refill_min_free))
        if config.max_tail_extra is not None:
            self.max_tail_extra = max(16, int(config.max_tail_extra))
        else:
            slack = max(16, int(self.check_every) + max(0, int(config.speculative_draft_tokens)))
            self.max_tail_extra = min(2048, self.max_new_tokens + slack)
        self.flush_tail_on_refill = bool(config.flush_tail_on_refill)
        self.phase = str(config.phase)
        self.vram_watermark_frac = min(0.99, max(0.50, float(config.vram_watermark_frac)))
        self.vram_headroom_gb = max(0.0, float(config.vram_headroom_gb))
        self._vram_free_total_fn = config.vram_free_total_fn
        self._on_clear_cuda = config.on_clear_cuda
        self._kv_bytes_per_tok = estimate_kv_bytes_per_token(
            self.adapter, kv_dtype=config.kv_dtype
        )
        self._rec_bytes_per_slot = estimate_recurrent_state_bytes_per_slot(self.adapter)
        self._decode_act_bytes_per_slot = estimate_decode_act_bytes_per_slot(self.adapter)
        slot_fixed_bytes = (
            (self._rec_bytes_per_slot * 1.8 + self._decode_act_bytes_per_slot)
            if self._rec_bytes_per_slot > 0.0
            else self._decode_act_bytes_per_slot
        )
        self._rec_equiv_tokens = (
            int(slot_fixed_bytes / max(64.0, self._kv_bytes_per_tok))
            if self._kv_bytes_per_tok > 0.0
            else 0
        )
        self._explicit_token_cap = max(0, int(config.max_active_tokens))
        self._profiled_prefill_gib = max(0.0, float(getattr(config, "profiled_prefill_gib", 0.0) or 0.0))
        self._is_fixed_pool = bool(
            (isinstance(self.backend, PagedRadixBackend) and (not bool(self.backend.block_pool.allow_grow)))
            or bool(getattr(self.backend, "strict_fixed_slots", False))
        )
        self._hard_max_slots = (
            int(getattr(self.backend, "preallocate_rec_slots", 0) or 0)
            if (self._is_fixed_pool and isinstance(self.backend, (HybridPagedRecurrentBackend, PureRecurrentStaticBackend)))
            else 0
        )
        self.max_active_tokens = self._explicit_token_cap
        if self.max_active_tokens == 0 and bool(config.auto_token_budget):
            if self._is_fixed_pool and isinstance(self.backend, PagedRadixBackend):
                bp = self.backend.block_pool
                pre_slots = int(getattr(self.backend, "preallocate_rec_slots", 0) or 0)
                self.max_active_tokens = max(
                    2048,
                    int(bp.num_blocks) * int(bp.block_size) + pre_slots * int(self._rec_equiv_tokens),
                )
            elif isinstance(self.backend, PureRecurrentStaticBackend) and (
                self._is_fixed_pool or self._kv_bytes_per_tok <= 0.0
            ):
                # Pure-recurrent models carry 0 O(T) KV bytes/token; slot concurrency is governed
                # directly by `_hard_max_slots` + bucket VRAM admission, so keep token cap uncapped.
                self.max_active_tokens = 0
            else:
                vinfo = self._query_vram_gb()
                if vinfo is not None:
                    eff_res = min(max(1.5, self.vram_headroom_gb), max(1.5, vinfo[1] * 0.11))
                    self.max_active_tokens = estimate_token_budget(
                        vinfo[0],
                        self._kv_bytes_per_tok,
                        reserve_gb=eff_res,
                        utilization=min(0.82, self.vram_watermark_frac - 0.10),
                        min_tokens=max(2048, self.max_new_tokens * 2),
                    )
            warm_tok_raw = os.environ.get("VR_WARM_MAX_ACTIVE_TOKENS", "").strip()
            if warm_tok_raw.isdigit() and int(warm_tok_raw) > 0:
                wt = int(warm_tok_raw)
                self.max_active_tokens = min(self.max_active_tokens, wt) if self.max_active_tokens > 0 else wt

        self.soft_preempt_count = 0
        self.watermark_pause_count = 0
        self.token_budget_pause_count = 0
        self.token_budget_adjustments = 0
        self.token_budget_blind_alerted = False
        self.dynamo_recompile_alerted = False
        self.alerts_emitted: list[str] = []
        self._initial_max_active_tokens = self.max_active_tokens
        self._clean_refills_since_oom = 0
        self.last_plan: ExecutionPlan | None = None
        self.executor: AdaptiveStepExecutor | None = None
        self.speculator: PromptLookupSpeculator | None = None
        self.last_run_stats: dict[str, Any] = {}

    def _paged_pool_free_bytes(self) -> int:
        if not isinstance(self.backend, PagedRadixBackend):
            return 0
        pool = getattr(self.backend, "block_pool", None)
        if pool is None:
            return 0
        try:
            elem_b = int(pool.dtype.itemsize)
            bytes_per_blk = int(pool.n_layers) * int(pool.n_kv_heads) * int(pool.block_size) * (
                int(pool.head_dim) + int(pool.v_head_dim)
            ) * elem_b
            return max(0, int(pool.num_free_blocks) * bytes_per_blk)
        except Exception:
            return 0

    def _query_vram_pair_gib(self) -> tuple[float, float, float] | None:
        """Query `(raw_free_gib, pool_free_gib, total_gib)` in ONE CUDA driver call (binary GiB)."""
        if self._vram_free_total_fn is not None:
            res = self._vram_free_total_fn()
            if res is None:
                return None
            return float(res[0]), 0.0, float(res[1])
        import torch  # type: ignore[import-not-found]

        if getattr(self.device, "type", str(self.device)) != "cuda" or not torch.cuda.is_available():
            return None
        try:
            gib = float(1024 ** 3)
            free_b, tot_b = torch.cuda.mem_get_info(self.device)
            cached_free_b = max(
                0,
                int(torch.cuda.memory_reserved(self.device)) - int(torch.cuda.memory_allocated(self.device)),
            )
            pool_free_b = self._paged_pool_free_bytes()
            return float(free_b + cached_free_b) / gib, float(pool_free_b) / gib, float(tot_b) / gib
        except Exception:
            return None

    def _query_vram_gb(self, *, include_paged_pool: bool = True) -> tuple[float, float] | None:
        pair = self._query_vram_pair_gib()
        if pair is None:
            return None
        raw_free, pool_free, tot = pair
        return (raw_free + pool_free if include_paged_pool else raw_free), tot

    def _has_admission_headroom(self, vram_pair: tuple[float, float, float] | None = None) -> bool:
        pair = vram_pair if vram_pair is not None else self._query_vram_pair_gib()
        if pair is None:
            return True
        raw_free_gib, pool_free_gib, tot_gib = pair
        # In vLLM-style fixed-pool mode (`allow_grow=False` or `PureRecurrentStaticBackend.strict_fixed_slots`),
        # KV + recurrent memory is already pre-paid inside the fixed pool; only verify raw CUDA scratch headroom.
        is_fixed_paged = isinstance(self.backend, PagedRadixBackend) and (not bool(self.backend.block_pool.allow_grow))
        is_fixed_pure = isinstance(self.backend, PureRecurrentStaticBackend) and bool(
            getattr(self.backend, "strict_fixed_slots", False)
        )
        if is_fixed_paged or is_fixed_pure:
            # Single-Authority Fixed-Pool Admission (vLLM-style): KV + recurrent pools are already
            # pre-allocated at t=0. NEVER gate admission on high `raw_free_gib` thresholds (which
            # silently starve B=8..16 down to B=1 once the fixed pool + CUDA Graphs fill ~88-93% VRAM).
            # Check integer KV block availability plus a minimal 0.25 GiB catastrophic-OOM guard only.
            if is_fixed_paged and int(self.backend.block_pool.num_free_blocks) <= 0:
                return False
            if self._vram_free_total_fn is None and raw_free_gib < 0.25:
                return False
            return True
        free_gib = raw_free_gib + pool_free_gib
        # Scale headroom continuously with total VRAM so small cards (e.g. 8 GiB RTX 5070) never
        # reserve 4.0 GiB (50% of VRAM) and falsely lock pure-recurrent models (RWKV-7) to B=1!
        eff_headroom = min(self.vram_headroom_gb, max(0.75, tot_gib * (1.0 - self.vram_watermark_frac)))
        if self._kv_bytes_per_tok <= 0.0 and isinstance(self.backend, PureRecurrentStaticBackend):
            eff_headroom = min(eff_headroom, max(0.55, tot_gib * 0.08))
        min_free = max(eff_headroom, tot_gib * (1.0 - self.vram_watermark_frac))
        if free_gib < min_free:
            return False
        if isinstance(self.backend, PagedRadixBackend) and self._vram_free_total_fn is None:
            if raw_free_gib < min(0.5, eff_headroom):
                return False
        return True

    def run(
        self,
        items: list[Any],
        *,
        prefill_fn: Callable[[Any], PrefilledSlot],
        prefill_batch_fn: Callable[[list[Any]], list[PrefilledSlot]] | None = None,
        prefill_batch_max_tokens: int = 0,
        on_finish: Callable[[FinishedSlot], None] | None = None,
        on_finish_next: Callable[[FinishedSlot], Any] | None = None,
        queue_sort_key: Callable[[Any], Any] | None = None,
        step_hook: Any | None = None,
        initial_done: int = 0,
        init_batch_size: int = 4,
        prepare_fn: Callable[[Any], Any] | None = None,
    ) -> list[FinishedSlot]:
        """Run all `items` to completion with continuous slot eviction, dynamic refill, and OOM self-healing."""
        import torch  # type: ignore[import-not-found]

        install_strict_guards()
        validate_batch_runtime(
            device=self.device,
            items_len=len(items),
            batch_ctl=self.batch_ctl,
            init_batch_size=init_batch_size,
        )
        with torch.no_grad(), celeris_engine_scope():
            return self._run_impl(
                torch,
                items,
                prefill_fn=prefill_fn,
                prefill_batch_fn=prefill_batch_fn,
                prefill_batch_max_tokens=prefill_batch_max_tokens,
                on_finish=on_finish,
                on_finish_next=on_finish_next,
                queue_sort_key=queue_sort_key,
                step_hook=step_hook,
                initial_done=initial_done,
                init_batch_size=init_batch_size,
                prepare_fn=prepare_fn,
            )

    def _run_impl(
        self,
        torch: Any,
        items: list[Any],
        *,
        prefill_fn: Callable[[Any], PrefilledSlot],
        prefill_batch_fn: Callable[[list[Any]], list[PrefilledSlot]] | None = None,
        prefill_batch_max_tokens: int = 0,
        on_finish: Callable[[FinishedSlot], None] | None = None,
        on_finish_next: Callable[[FinishedSlot], Any] | None = None,
        queue_sort_key: Callable[[Any], Any] | None = None,
        step_hook: Any | None = None,
        initial_done: int = 0,
        init_batch_size: int = 4,
        prepare_fn: Callable[[Any], Any] | None = None,
    ) -> list[FinishedSlot]:
        # Zero-manual-bool structural introspection & capability negotiation
        from celeris.introspect import install_sdpa_gqa_repeat_kv_guard

        install_sdpa_gqa_repeat_kv_guard(self.adapter, self.device)
        has_attn_interv = getattr(self.backend, "_attn_intervention", None) is not None
        insp = inspect_model(self.adapter, device=self.device, backend=self.backend, step_hook=step_hook)
        plan = negotiate_execution_plan(
            insp,
            perf_mode=("piecewise" if (has_attn_interv and self.config.perf_mode not in ("eager", "piecewise")) else self.config.perf_mode),
            temperature=self.temperature,
            enable_speculative=(False if has_attn_interv else None),
            chunked_prefill_size=self.config.chunked_prefill_size,
            async_prefetch=(prepare_fn is not None),
        )
        self.last_plan = plan
        req_graph = plan.graph_mode
        if (
            isinstance(self.backend, PureRecurrentStaticBackend)
            and self.config.perf_mode not in ("eager", "piecewise")
            and not has_attn_interv
            and insp.is_cuda
            and not (
                insp.has_attn_hooks
                or insp.has_non_attn_hooks
                or insp.is_custom_attn_impl
                or insp.hook_intercepts_before_step
            )
        ):
            req_graph = "full"
        if self._accel_step_fn is not None and req_graph == "eager" and self.config.perf_mode not in ("eager", "piecewise") and not has_attn_interv:
            req_graph = "full"
        from celeris.step_executor import paint_mode_log

        cur_hook_sig = _compute_hook_signature(self.adapter.inner)
        reused_executor = False
        if (
            self._provided_executor is not None
            and not getattr(self._provided_executor, "_closed", False)
            and getattr(self._provided_executor.stats, "requested_mode", None) == req_graph
            and getattr(self._provided_executor, "_hook_sig", None) == cur_hook_sig
            and getattr(self._provided_executor, "_custom_accel_fn", None) is self._accel_step_fn
        ):
            executor = self._provided_executor
            reused_executor = True
        else:
            if self._provided_executor is not None and self._keep_executor_open:
                try:
                    self._provided_executor.close()
                except Exception:
                    pass
            if self.config.log_plan:
                print(paint_mode_log(req_graph, plan.format_summary()), flush=True)
            elif str(getattr(self.device, "type", self.device)).startswith("cuda"):
                # Dark Cockpit: healthy `full` mode stays quiet when `log_plan=False`;
                # always print degraded modes (`piecewise`/`eager`) or when `CELERIS_VERBOSE_LOGS=1`.
                _verbose_c = os.environ.get("CELERIS_VERBOSE_LOGS", "").strip().lower() in ("1", "true", "yes")
                if req_graph != "full" or _verbose_c:
                    print(paint_mode_log(req_graph, f"[celeris] active_mode={req_graph}"), flush=True)
            executor = AdaptiveStepExecutor(
                self.adapter,
                requested_mode=req_graph,
                device=self.device,
                buckets=self.config.cuda_graph_buckets,
                verify_parity=self.config.verify_parity,
                parity_atol=self.config.parity_atol,
                forbid_math_sdpa=self.config.forbid_math_sdpa,
                accel_step_fn=self._accel_step_fn,
                backend=self.backend,
                kv_dtype=self.config.kv_dtype,
            )
        self.executor = executor
        _est0 = executor.stats
        _start_captures = int(_est0.captures)
        _start_replays = int(_est0.graph_replays)
        _start_eager = int(_est0.eager_steps)
        _start_padded = int(_est0.bucket_padded_steps)
        _start_parity_ok = int(_est0.parity_checks_passed)
        _start_parity_fail = int(_est0.parity_checks_failed)
        _start_radix_hits = 0
        _start_radix_lookups = 0
        if isinstance(self.backend, PagedRadixBackend):
            _r0 = getattr(self.backend, "radix_tree", None)
            if _r0 is not None:
                _start_radix_hits = int(getattr(_r0, "hits", getattr(_r0, "prefix_hits", 0)) or 0)
                _start_radix_lookups = int(getattr(_r0, "prefix_lookups", 0) or 0)
                if _start_radix_lookups == 0 and (_start_radix_hits > 0 or hasattr(_r0, "misses")):
                    _start_radix_lookups = _start_radix_hits + int(getattr(_r0, "misses", 0) or 0)

        speculator: PromptLookupSpeculator | None = None
        if (
            plan.speculative_mode == "prompt_lookup"
            and self.config.speculative_draft_tokens > 0
            and self.logits_processor is None
            and self.repetition_penalty == 1.0
        ):
            speculator = PromptLookupSpeculator(
                max_ngram=self.config.speculative_max_ngram,
                num_draft_tokens=self.config.speculative_draft_tokens,
            )
        self.speculator = speculator

        async_pipe: AsyncPrefillPipeline | None = None
        if prepare_fn is not None and plan.use_async_prefetch:
            async_pipe = AsyncPrefillPipeline(
                items,
                prepare_fn,
                prefetch_depth=self.config.prefetch_depth,
                device=self.device,
                stage_h2d=(getattr(self.device, "type", str(self.device)) == "cuda"),
            )
            queue: deque[Any] = deque()
        else:
            init_items = sorted(items, key=queue_sort_key) if (queue_sort_key is not None and len(items) > 1) else items
            queue = deque(init_items)

        total_expected = int(initial_done) + len(items)
        _dyn_lock = threading.Lock()
        _dyn_cv = threading.Condition(_dyn_lock)
        _dyn_q: deque[Any] = deque()
        _inflight_finish = 0

        # Async single-worker FIFO background queue for `on_finish` / `on_finish_next` so CPU
        # tokenization, grading, tool execution, and JSONL I/O overlap 100% asynchronously with
        # GPU decode while preserving strict deterministic finish order and thread-safety.
        _finish_q: _queue_mod.Queue[Any] | None = None
        _finish_thr: threading.Thread | None = None
        _finish_err: list[BaseException] = []
        _finish_drained = False
        _has_cb = (on_finish is not None) or (on_finish_next is not None)
        if _has_cb and bool(getattr(self.config, "async_on_finish", True)):
            _finish_q = _queue_mod.Queue()

            def _finish_worker() -> None:
                nonlocal _inflight_finish
                assert _finish_q is not None
                while True:
                    item_f = _finish_q.get()
                    if item_f is None:
                        _finish_q.task_done()
                        break
                    nxt_batch: list[Any] = []
                    try:
                        if not _finish_err:
                            if on_finish is not None:
                                on_finish(item_f)
                            if on_finish_next is not None:
                                produced = on_finish_next(item_f)
                                if produced:
                                    nxt_batch = list(produced)
                    except BaseException as exc_f:
                        if not _finish_err:
                            _finish_err.append(exc_f)
                    finally:
                        with _dyn_cv:
                            if nxt_batch and not _finish_err:
                                _dyn_q.extend(nxt_batch)
                            _inflight_finish = max(0, _inflight_finish - 1)
                            _dyn_cv.notify_all()
                        _finish_q.task_done()

            _finish_thr = threading.Thread(target=_finish_worker, name="celeris-on-finish", daemon=True)
            _finish_thr.start()

        def _drain_dyn_to_queue(*, wait_if_idle: bool) -> bool:
            nonlocal total_expected
            with _dyn_cv:
                if wait_if_idle:
                    while (not _dyn_q) and (_inflight_finish > 0) and (not _finish_err):
                        _dyn_cv.wait(timeout=0.05)
                if _finish_err:
                    raise _finish_err[0]
                if not _dyn_q:
                    return bool(queue)
                added = list(_dyn_q)
                _dyn_q.clear()
            total_expected += len(added)
            queue.extend(added)
            if queue_sort_key is not None and len(queue) > 1:
                reordered = sorted(queue, key=queue_sort_key)
                queue.clear()
                queue.extend(reordered)
            return bool(queue)

        def _has_pending() -> bool:
            if _dyn_q or _finish_err:
                _drain_dyn_to_queue(wait_if_idle=False)
            if queue:
                return True
            if async_pipe is not None:
                nxt_p = async_pipe.next_prepared()
                if nxt_p is not None:
                    queue.append(nxt_p)
                    return True
            if (not active_meta) and (_finish_q is not None) and (on_finish_next is not None):
                return _drain_dyn_to_queue(wait_if_idle=True)
            return False

        def _pop_next_item() -> tuple[Any, Any]:
            """Return `(orig_item, arg_for_prefill_fn)`."""
            if _dyn_q or _finish_err:
                _drain_dyn_to_queue(wait_if_idle=False)
            if not queue and async_pipe is not None:
                nxt_p = async_pipe.next_prepared()
                if nxt_p is not None:
                    queue.append(nxt_p)
            raw = queue.popleft()
            if async_pipe is not None and isinstance(raw, tuple) and len(raw) == 2:
                return raw[0], raw[1]
            if prepare_fn is not None:
                return raw, prepare_fn(raw)
            return raw, raw

        ctl = (
            self.batch_ctl
            if self.batch_ctl is not None
            else OomBackoffController(max(1, int(init_batch_size)), min_batch_size=1, tag=f"[{self.phase}]")
        )
        finished: list[FinishedSlot] = []
        n_done = int(initial_done)
        orig_by_slot: dict[int, Any] = {}

        eos_sorted = sorted(self.eos_ids)
        eos_ids_t = torch.tensor(eos_sorted, dtype=torch.long, device=self.device) if len(eos_sorted) > 1 else None
        eos_single = eos_sorted[0] if len(eos_sorted) == 1 else None

        cache: Any | None = None
        if (
            self._initial_cache is not None
            and isinstance(self._initial_cache, (PagedRadixCache, PureRecurrentStaticCache))
            and len(getattr(self._initial_cache, "seq_lens", ())) == 0
        ):
            cache = self._initial_cache
        h: Any | None = None
        cur_pos: Any | None = None
        rope_deltas: Any | None = None
        tail_real_lens: Any | None = None
        peak_kv: Any | None = None
        done_gpu: Any | None = None
        tok_counts_gpu: Any | None = None
        slot_max_toks_gpu: Any | None = None
        hit_cap_gpu: Any | None = None
        pad_t: Any | None = None
        u_chunk_gpu: Any | None = None
        u_chunk_pos = 0
        step_tok_buf: list[tuple[Any, Any]] = []
        step_act_buf: list[Any] = []
        step_tok_buf_fwd_ran = 0
        pending_last_active_for_clean: list[int] | None = None
        base_check_every = max(1, int(self.check_every))
        is_cuda_async_flush = bool(
            getattr(self.device, "type", str(self.device)).lower().startswith("cuda")
            and torch.cuda.is_available()
            and os.environ.get("CELERIS_DISABLE_ASYNC_FLUSH", "0").strip() != "1"
        )
        _pin_flush_buf: Any | None = None
        _flush_event: Any | None = torch.cuda.Event() if is_cuda_async_flush else None
        pending_async_flush: dict[str, Any] | None = None
        async_flush_count = 0
        just_flushed_window = False
        cpos_all = torch.arange(max(4096, self.max_new_tokens + 2048), dtype=torch.long, device=self.device)
        active_meta: list[PrefilledSlot] = []
        active_tokens: list[list[int]] = []
        active_max_toks: list[int] = []
        active_gens: list[Any | None] = []
        active_spec_idx: list[Any | None] = []
        active_spec_cooldown: list[int] = []
        active_spec_miss_streak: list[int] = []
        active_clean_rec_len: list[int] = []
        spec_timing_t = 0.0
        spec_timing_toks = 0
        spec_timing_steps = 0
        graph_b1_t = 0.0
        graph_b1_steps = 0
        active_done: list[bool] = []
        active_hit_cap: list[bool] = []
        active_peak_kv: list[float] = []
        peak_kv_dirty = False
        paged_cpu_peak_kv = isinstance(self.backend, (PagedRadixBackend, PureRecurrentStaticBackend)) and step_hook is None
        auto_mt_prefix_cache = bool(
            self.hybrid_prefix_cache is not None
            and on_finish_next is not None
            and bool(getattr(self.adapter, "supports_chunked_continuation", True))
            and bool(getattr(prefill_fn, "_celeris_default_prefill", False))
        )
        tps_last_ts = time.monotonic()
        tps_tok_accum = 0
        total_gen_tokens = 0
        recent_tps = 0.0
        step_counter = 0
        _last_decode_ack_ts = 0.0

        def _dispatch_finish(fin: FinishedSlot) -> None:
            nonlocal _inflight_finish, total_expected
            if not _has_cb:
                return
            if _finish_err:
                raise _finish_err[0]
            if _finish_q is not None:
                with _dyn_lock:
                    _inflight_finish += 1
                _finish_q.put(fin)
            else:
                if on_finish is not None:
                    on_finish(fin)
                if on_finish_next is not None:
                    produced = on_finish_next(fin)
                    if produced:
                        added = list(produced)
                        total_expected += len(added)
                        queue.extend(added)
                        if queue_sort_key is not None and len(queue) > 1:
                            reordered = sorted(queue, key=queue_sort_key)
                            queue.clear()
                            queue.extend(reordered)

        def _drain_finish_worker(*, rethrow: bool) -> None:
            nonlocal _finish_drained
            if _finish_q is not None and _finish_thr is not None and not _finish_drained:
                _finish_drained = True
                _finish_q.put(None)
                _finish_thr.join()
            if rethrow and _finish_err:
                raise _finish_err[0]

        def _current_check_every() -> int:
            """Adaptive coalesced D2H interval: steps up 16 -> 32 in steady-state high-B long Full-Graph decode."""
            if (
                base_check_every == 16
                and self.max_new_tokens >= 128
                and step_hook is None
                and len(active_meta) >= 8
                and executor.stats.active_mode == "full"
            ):
                return 32
            return base_check_every

        def _pack_step_tokens_gpu() -> tuple[Any, int, int, bool, bool, int, list[int] | None]:
            n_st = len(step_tok_buf)
            n_fwd = min(n_st, int(step_tok_buf_fwd_ran))
            has_act_track = auto_mt_prefix_cache and len(step_act_buf) == n_st
            toks_t = torch.stack([t for t, _ in step_tok_buf], dim=0)
            mask_t = torch.stack([m for _, m in step_tok_buf], dim=0).to(dtype=torch.long)
            pack_parts = [
                toks_t,
                mask_t,
                done_gpu.to(dtype=torch.long).unsqueeze(0),
                hit_cap_gpu.to(dtype=torch.long).unsqueeze(0),
            ]
            has_pk = (not paged_cpu_peak_kv) and (peak_kv is not None)
            if has_pk:
                pack_parts.append(torch.round(peak_kv * 100.0).to(dtype=torch.long).unsqueeze(0))
            if has_act_track:
                pack_parts.append(torch.stack(step_act_buf, dim=0).to(dtype=torch.long))
            packed_gpu = torch.cat(pack_parts, dim=0)
            seq_lens_snap = (
                list(cache.seq_lens)
                if (paged_cpu_peak_kv and isinstance(cache, (PagedRadixCache, PureRecurrentStaticCache)))
                else None
            )
            return packed_gpu, n_st, n_fwd, has_pk, has_act_track, len(active_meta), seq_lens_snap

        def _apply_packed_flush(
            packed: list[list[int]],
            *,
            n_st: int,
            n_fwd: int,
            has_pk: bool,
            has_act_track: bool,
            cur_b_f: int,
            seq_lens_cpu: list[int] | None,
        ) -> list[int]:
            nonlocal peak_kv_dirty, tps_last_ts, tps_tok_accum, total_gen_tokens, recent_tps
            nonlocal pending_last_active_for_clean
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
                        active_tokens[bi].append(int(row_t[bi]))
                        gen_added += 1
            if act_mat is not None:
                for r_i in range(n_fwd):
                    a_row = act_mat[r_i]
                    for bi in range(cur_b_f):
                        if active_clean_rec_len[bi] >= 0:
                            if a_row[bi]:
                                active_clean_rec_len[bi] += 1
                            else:
                                active_clean_rec_len[bi] = -1
                if n_fwd < n_st:
                    pending_last_active_for_clean = [int(x) for x in act_mat[-1]]
                else:
                    pending_last_active_for_clean = None
            else:
                pending_last_active_for_clean = None
            if gen_added > 0:
                total_gen_tokens += gen_added
                tps_tok_accum += gen_added
                now_t = time.monotonic()
                dt_t = now_t - tps_last_ts
                if dt_t >= 0.20:
                    recent_tps = float(tps_tok_accum) / dt_t
                    tps_tok_accum = 0
                    tps_last_ts = now_t
            for bi in range(cur_b_f):
                active_done[bi] = bool(done_cpu[bi])
                active_hit_cap[bi] = bool(cap_cpu[bi])
                if pk100_cpu is not None:
                    active_peak_kv[bi] = round(float(pk100_cpu[bi]) / 100.0, 2)
                elif seq_lens_cpu is not None and bi < len(seq_lens_cpu):
                    sl_v = float(seq_lens_cpu[bi])
                    if sl_v > active_peak_kv[bi]:
                        active_peak_kv[bi] = round(sl_v, 2)
            if has_pk or paged_cpu_peak_kv:
                peak_kv_dirty = False
            return mask_mat[-1]

        def _drain_async_token_flush(*, block: bool = True) -> tuple[bool, list[int] | None]:
            """Consume an in-flight async D2H token flush; returns `(drained, last_mask)`."""
            nonlocal pending_async_flush
            pf = pending_async_flush
            if pf is None:
                return False, None
            ev = pf["event"]
            if (not block) and (not ev.query()):
                return False, None
            ev.synchronize()
            packed = pf["buf"].tolist()
            pending_async_flush = None
            last_mask = _apply_packed_flush(
                packed,
                n_st=int(pf["n_st"]),
                n_fwd=int(pf["n_fwd"]),
                has_pk=bool(pf["has_pk"]),
                has_act_track=bool(pf["has_act_track"]),
                cur_b_f=int(pf["cur_b"]),
                seq_lens_cpu=pf["seq_lens_snap"],
            )
            return True, last_mask

        def _stage_async_token_flush(*, lookahead: int) -> bool:
            """Stage non-blocking GPU->pinned-CPU token D2H so the GPU queue never drains at window boundaries."""
            nonlocal _pin_flush_buf, pending_async_flush, step_tok_buf_fwd_ran, async_flush_count
            if (not is_cuda_async_flush) or _flush_event is None or not step_tok_buf or not active_meta or done_gpu is None or hit_cap_gpu is None:
                return False
            if pending_async_flush is not None:
                _drain_async_token_flush(block=True)
            packed_gpu, n_st, n_fwd, has_pk, has_act_track, cur_b_f, seq_lens_snap = _pack_step_tokens_gpu()
            rows = int(packed_gpu.shape[0])
            if (
                _pin_flush_buf is None
                or int(_pin_flush_buf.shape[0]) < rows
                or int(_pin_flush_buf.shape[1]) < cur_b_f
            ):
                new_r = max(rows, 72, int(_pin_flush_buf.shape[0]) if _pin_flush_buf is not None else 0)
                new_c = max(cur_b_f, 32, int(_pin_flush_buf.shape[1]) if _pin_flush_buf is not None else 0)
                _pin_flush_buf = torch.empty((new_r, new_c), dtype=torch.long, pin_memory=True)
            dst_slice = _pin_flush_buf[:rows, :cur_b_f]
            dst_slice.copy_(packed_gpu, non_blocking=True)
            _flush_event.record()
            step_tok_buf.clear()
            step_act_buf.clear()
            step_tok_buf_fwd_ran = 0
            pending_async_flush = {
                "buf": dst_slice,
                "event": _flush_event,
                "n_st": n_st,
                "n_fwd": n_fwd,
                "has_pk": has_pk,
                "has_act_track": has_act_track,
                "cur_b": cur_b_f,
                "staged_at_step": int(step_counter),
                "lookahead": max(1, int(lookahead)),
                "seq_lens_snap": seq_lens_snap,
            }
            async_flush_count += 1
            return True

        def _flush_step_tokens() -> list[int] | None:
            nonlocal step_tok_buf_fwd_ran
            _, prev_mask = _drain_async_token_flush(block=True)
            if not step_tok_buf or not active_meta or done_gpu is None or hit_cap_gpu is None:
                return prev_mask
            packed_gpu, n_st, n_fwd, has_pk, has_act_track, cur_b_f, seq_lens_snap = _pack_step_tokens_gpu()
            packed = packed_gpu.cpu().tolist()
            step_tok_buf.clear()
            step_act_buf.clear()
            step_tok_buf_fwd_ran = 0
            return _apply_packed_flush(
                packed,
                n_st=n_st,
                n_fwd=n_fwd,
                has_pk=has_pk,
                has_act_track=has_act_track,
                cur_b_f=cur_b_f,
                seq_lens_cpu=seq_lens_snap,
            )

        def _draw_uniform_col() -> Any | None:
            nonlocal u_chunk_gpu, u_chunk_pos
            if self.temperature <= 0.0:
                return None
            if u_chunk_gpu is None or u_chunk_pos >= int(u_chunk_gpu.shape[1]):
                c_len = max(1, int(self.check_every))
                rows_u = [
                    torch.rand((c_len,), device="cpu", dtype=torch.float32, generator=g)
                    if g is not None
                    else torch.rand((c_len,), device="cpu", dtype=torch.float32)
                    for g in active_gens
                ]
                u_chunk_gpu = torch.stack(rows_u, dim=0).to(device=self.device)
                u_chunk_pos = 0
            col = u_chunk_gpu[:, u_chunk_pos : u_chunk_pos + 1]
            u_chunk_pos += 1
            return col

        def _splice_slots(new_slots: list[PrefilledSlot]) -> None:
            nonlocal cache, h, cur_pos, rope_deltas, tail_real_lens, peak_kv
            nonlocal done_gpu, tok_counts_gpu, slot_max_toks_gpu, hit_cap_gpu, pad_t, u_chunk_gpu, u_chunk_pos
            if not new_slots:
                return
            _flush_step_tokens()
            splice_kw: dict[str, Any] = {
                "flush_tail": self.flush_tail_on_refill,
                "max_tail_extra": self.max_tail_extra,
            }
            if type(self.backend) is StandardCacheBackend and not any(
                isinstance(orig_by_slot.get(id(s)), PrefilledSlot) for s in new_slots
            ):
                splice_kw["consume_sources"] = True
            elif isinstance(self.backend, (HybridPagedRecurrentBackend, PureRecurrentStaticBackend)):
                rec_cap_req = executor.bucket_for(len(active_meta) + len(new_slots))
                if self._hard_max_slots > 0:
                    rec_cap_req = min(rec_cap_req, self._hard_max_slots)
                splice_kw["min_rec_cap"] = rec_cap_req
            cache, cur_tail_before = self.backend.splice(cache, new_slots, **splice_kw)
            self.backend.bind(cache)
            if step_hook is not None and hasattr(step_hook, "on_splice"):
                step_hook.on_splice(new_slots, cur_tail=(0 if self.flush_tail_on_refill else cur_tail_before))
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
            slot_caps_py = [_extract_item_max_new_tokens(s, self.max_new_tokens) for s in new_slots]
            max_toks_new = torch.tensor(slot_caps_py, dtype=torch.long, device=self.device)
            cap_new = torch.zeros((b_new,), dtype=torch.bool, device=self.device)
            if h is None:
                h = h_new
                cur_pos = pos_new
                rope_deltas = rdelta_new
                tail_real_lens = trl_new
                peak_kv = pk_new
                done_gpu = done_new
                tok_counts_gpu = cnt_new
                slot_max_toks_gpu = max_toks_new
                hit_cap_gpu = cap_new
            else:
                h = torch.cat([h, h_new], dim=0)
                cur_pos = torch.cat([cur_pos, pos_new], dim=0)
                rope_deltas = torch.cat([rope_deltas, rdelta_new], dim=0)
                if self.flush_tail_on_refill:
                    tail_real_lens = torch.zeros((len(active_meta) + b_new,), dtype=torch.long, device=self.device)
                else:
                    tail_real_lens = torch.cat([tail_real_lens, trl_new], dim=0)
                peak_kv = torch.cat([peak_kv, pk_new], dim=0)
                done_gpu = torch.cat([done_gpu, done_new], dim=0)
                tok_counts_gpu = torch.cat([tok_counts_gpu, cnt_new], dim=0)
                slot_max_toks_gpu = torch.cat([slot_max_toks_gpu, max_toks_new], dim=0)
                hit_cap_gpu = torch.cat([hit_cap_gpu, cap_new], dim=0)
            active_max_toks.extend(slot_caps_py)
            pad_t = torch.full((len(active_meta) + b_new,), self.pad_id, dtype=torch.long, device=self.device)

            new_gens: list[Any | None] = []
            for s in new_slots:
                # Auto-cache clean multi-turn prompt prefixes into `HybridPrefixCache` BEFORE releasing
                # `s.payload` so even if a slot later finishes mid-`check_every` window, its next turn
                # still skips 100% of `prompt_ids` with 0 recomputation and 100% bit-exactness!
                if auto_mt_prefix_cache and self.hybrid_prefix_cache is not None and s.payload is not None:
                    pids_s = s.aux.get("prompt_ids")
                    if isinstance(pids_s, (list, tuple)) and len(pids_s) >= 256 and has_recurrent_layers(s.payload):
                        pk_t = tuple(int(x) for x in pids_s)
                        if pk_t not in self.hybrid_prefix_cache._entries:
                            raw_c = s.payload.slice_row() if isinstance(s.payload, BatchedCacheSlice) else s.payload
                            self.hybrid_prefix_cache.insert(pk_t, raw_c)
                # Immediately release per-slot prefill KV payload & h_last now that splice() copied them
                # into the active batch cache — EXCEPT when caller passed a raw `PrefilledSlot` directly
                # (`orig_by_slot[id(s)] is s`), which must remain intact if re-queued on OOM!
                if orig_by_slot.get(id(s)) is not s:
                    s.payload = None
                    s.h_last = None
                active_meta.append(s)
                active_tokens.append([])
                active_spec_idx.append(None)
                active_spec_cooldown.append(0)
                active_spec_miss_streak.append(0)
                active_clean_rec_len.append(int(s.prompt_len))
                active_done.append(False)
                active_hit_cap.append(False)
                active_peak_kv.append(round(float(s.prompt_kept_kv), 2))
                if self.temperature > 0.0 and s.rng_seed is not None:
                    g = torch.Generator(device="cpu")
                    g.manual_seed(int(s.rng_seed))
                    active_gens.append(g)
                    new_gens.append(g)
                else:
                    active_gens.append(None)
                    new_gens.append(None)

            if self.temperature > 0.0 and u_chunk_gpu is not None:
                rem = int(u_chunk_gpu.shape[1]) - u_chunk_pos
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
                    u_chunk_gpu = torch.cat([u_chunk_gpu[:, u_chunk_pos:], add_u], dim=0)
                    u_chunk_pos = 0
                else:
                    u_chunk_gpu = None
                    u_chunk_pos = 0
            if getattr(self.backend, "_attn_intervention", None) is not None:
                self.backend._active_items_ref = [s.item for s in active_meta]

        def _release_staged_slots(slots: list[PrefilledSlot] | None) -> None:
            """Release any PagedRadix KV blocks held by staged slots being discarded on OOM."""
            if not slots or not isinstance(self.backend, PagedRadixBackend):
                return
            pool = getattr(self.backend, "block_pool", None)
            if pool is None:
                return
            for s in slots:
                if orig_by_slot.get(id(s)) is s:
                    continue
                p = s.payload
                if isinstance(p, tuple) and len(p) == 2 and isinstance(p[0], list):
                    pool.release(p[0])
                    s.payload = None

        def _reset_active_state_for_oom(extra_staged: list[PrefilledSlot] | None = None) -> None:
            nonlocal cache, h, cur_pos, rope_deltas, tail_real_lens, peak_kv, n_done
            nonlocal done_gpu, tok_counts_gpu, slot_max_toks_gpu, hit_cap_gpu, pad_t, u_chunk_gpu, u_chunk_pos
            nonlocal active_meta, active_tokens, active_max_toks, active_gens, active_spec_idx, active_done, active_hit_cap
            nonlocal active_spec_cooldown, active_spec_miss_streak, active_clean_rec_len
            nonlocal active_peak_kv, peak_kv_dirty, step_tok_buf_fwd_ran, pending_last_active_for_clean
            _flush_step_tokens()
            if active_meta and any(active_done) and (peak_kv is not None or paged_cpu_peak_kv):
                if peak_kv_dirty and (not paged_cpu_peak_kv) and peak_kv is not None:
                    active_peak_kv[:] = [round(float(x), 2) for x in peak_kv.cpu().tolist()]
                    peak_kv_dirty = False
                elif paged_cpu_peak_kv and isinstance(cache, (PagedRadixCache, PureRecurrentStaticCache)):
                    for bi, sl_v in enumerate(cache.seq_lens):
                        if bi < len(active_peak_kv) and float(sl_v) > active_peak_kv[bi]:
                            active_peak_kv[bi] = round(float(sl_v), 2)
                for idx_s, is_d in enumerate(active_done):
                    if is_d:
                        s = active_meta[idx_s]
                        fin = FinishedSlot(
                            item=s.item,
                            item_key=s.item_key,
                            gen_ids=active_tokens[idx_s],
                            hit_cap=active_hit_cap[idx_s],
                            prompt_len=s.prompt_len,
                            prompt_kept_kv=s.prompt_kept_kv,
                            peak_kv=active_peak_kv[idx_s],
                            aux=dict(s.aux),
                        )
                        finished.append(fin)
                        orig_by_slot.pop(id(s), None)
                        n_done += 1
                        _dispatch_finish(fin)
            if extra_staged:
                _release_staged_slots(extra_staged)
                for s in reversed(extra_staged):
                    queue.appendleft(orig_by_slot.pop(id(s), s.item))
            for s, is_d in reversed(list(zip(active_meta, active_done))):
                if not is_d:
                    queue.appendleft(orig_by_slot.pop(id(s), s.item))
            if isinstance(cache, (PagedRadixCache, PureRecurrentStaticCache)):
                cache.release_all()
            cache = None
            h = None
            cur_pos = None
            rope_deltas = None
            tail_real_lens = None
            peak_kv = None
            done_gpu = None
            tok_counts_gpu = None
            slot_max_toks_gpu = None
            hit_cap_gpu = None
            pad_t = None
            u_chunk_gpu = None
            u_chunk_pos = 0
            step_tok_buf.clear()
            step_act_buf.clear()
            step_tok_buf_fwd_ran = 0
            pending_last_active_for_clean = None
            pending_async_flush = None
            just_flushed_window = False
            active_meta = []
            active_tokens = []
            active_max_toks = []
            active_gens = []
            active_spec_idx = []
            active_spec_cooldown = []
            active_spec_miss_streak = []
            active_clean_rec_len = []
            active_done = []
            active_hit_cap = []
            active_peak_kv = []
            peak_kv_dirty = False
            executor.invalidate()
            if step_hook is not None and hasattr(step_hook, "on_reset"):
                step_hook.on_reset()
            if hasattr(self.backend, "_active_items_ref"):
                self.backend._active_items_ref = ()
            self.backend.clear()
            _shrink_prealloc_rec_slots(max(1, int(getattr(ctl, "batch_size", 1) or 1)))
            clear_cuda(self.device, on_clear=self._on_clear_cuda)

        def _est_item_tokens(raw_entry: Any) -> int:
            """Best-effort prompt token count for proactive token-budget admission (0 if unknown)."""
            obj = raw_entry[1] if (async_pipe is not None and isinstance(raw_entry, tuple) and len(raw_entry) == 2) else raw_entry
            if isinstance(obj, dict):
                plen = obj.get("prompt_len")
                if isinstance(plen, int) and plen > 0:
                    return plen
                pids = obj.get("prompt_ids")
                if pids is not None:
                    return len(pids)
                inp = obj.get("input_ids")
                if inp is not None and hasattr(inp, "shape") and len(inp.shape) >= 1:
                    return int(inp.shape[-1])
                emb = obj.get("inputs_embeds")
                if emb is not None and hasattr(emb, "shape") and len(emb.shape) >= 2:
                    return int(emb.shape[-2])
            if isinstance(obj, tuple) and len(obj) == 3 and obj[1] == "ids" and isinstance(obj[2], (list, tuple)):
                return len(obj[2])
            return 0

        def _peek_next_tokens() -> int:
            if not queue and async_pipe is not None:
                nxt_p = async_pipe.next_prepared()
                if nxt_p is not None:
                    queue.append(nxt_p)
            return _est_item_tokens(queue[0]) if queue else 0

        def _active_tokens_total(staged_list: list[PrefilledSlot]) -> int:
            gen_res = min(self.max_new_tokens, 256)
            rec_eq = self._rec_equiv_tokens
            return (
                sum(int(s.prompt_len) + gen_res + rec_eq for s in active_meta)
                + sum(int(s.prompt_len) + gen_res + rec_eq for s in staged_list)
            )

        def _tighten_token_budget(cur_tok_est: int, factor: float = 0.80) -> None:
            if self.max_active_tokens <= 0:
                return
            floor_tok = max(1024, self.max_new_tokens)
            ref_tok = min(self.max_active_tokens, max(1, int(cur_tok_est))) if cur_tok_est > 0 else self.max_active_tokens
            new_bud = max(floor_tok, int(ref_tok * float(factor)))
            if new_bud < self.max_active_tokens:
                self.max_active_tokens = new_bud
                self.token_budget_adjustments += 1
            self._clean_refills_since_oom = 0

        def _maybe_expand_token_budget(hit_tok_pause: bool) -> None:
            if self.max_active_tokens <= 0 or not hit_tok_pause:
                return
            # Fixed-pool budgets match physical KV + SSM pool capacity; never expand beyond initial cap.
            if self._is_fixed_pool and self._initial_max_active_tokens > 0 and self.max_active_tokens >= self._initial_max_active_tokens:
                return
            # Respect explicit user ceiling: only recover back toward it after an OOM drop,
            # whereas auto-derived budgets may expand up to 2x when VRAM headroom is ample.
            if self._explicit_token_cap > 0 and self.max_active_tokens >= self._explicit_token_cap:
                return
            self._clean_refills_since_oom += 1
            if self._clean_refills_since_oom < 4:
                return
            info = self._query_vram_gb()
            if info is None:
                return
            free_gb, tot_gb = info
            if tot_gb <= 0.0:
                return
            if free_gb >= max(self.vram_headroom_gb * 1.5, tot_gb * 0.30):
                if self._explicit_token_cap > 0:
                    cap_tok = self._explicit_token_cap
                else:
                    cap_tok = (
                        max(self._initial_max_active_tokens * 2, self.max_active_tokens)
                        if self._initial_max_active_tokens > 0
                        else self.max_active_tokens * 2
                    )
                grown = min(cap_tok, int(self.max_active_tokens * 1.20))
                if grown > self.max_active_tokens:
                    self.max_active_tokens = grown
                    self.token_budget_adjustments += 1
                    self._clean_refills_since_oom = 0

        if int(prefill_batch_max_tokens) > 0:
            pf_batch_tok_cap = int(prefill_batch_max_tokens)
        else:
            _pf_vp = self._query_vram_pair_gib()
            if _pf_vp is not None and float(_pf_vp[0]) > 0.0:
                pf_batch_tok_cap = max(4096, min(32768, int(float(_pf_vp[0]) * 512.0)))
            else:
                pf_batch_tok_cap = 8192
        _refill_hb_ts = [0.0]
        _refill_t0 = time.monotonic()
        is_custom_prefill = not bool(getattr(prefill_fn, "_celeris_default_prefill", False))
        prefill_b1_retry_n_done = -1
        splice_shrink_retry_n_done = -1
        prefill_inproc_retried = False
        wave0_ramp_pending = False
        wave0_ramp_target_step = -1
        notified_resident_active = False

        _hard_cap_scoped_unwind = False
        _applied_hard_cap = False
        _set_hard_fn = getattr(ctl, "set_hard_max_batch", None)
        if callable(_set_hard_fn):
            if callable(getattr(ctl, "scoped_engine_cap", None)) or hasattr(ctl, "_engine_max_batch_size"):
                _hard_cap_scoped_unwind = True
            else:
                try:
                    import inspect as _insp

                    _sh_params = _insp.signature(_set_hard_fn).parameters
                    _hard_cap_scoped_unwind = (
                        "step" in _sh_params
                        or any(p.kind == _insp.Parameter.VAR_KEYWORD for p in _sh_params.values())
                    )
                except Exception:
                    _hard_cap_scoped_unwind = False

        def _sync_hard_max_to_ctl(cap_slots: int, *, is_fixed: bool | None = None) -> None:
            nonlocal _applied_hard_cap
            set_hard = getattr(ctl, "set_hard_max_batch", None)
            if callable(set_hard):
                cap_i = int(cap_slots)
                if cap_i > 0:
                    _applied_hard_cap = True
                fp_flag = bool(self._is_fixed_pool) if is_fixed is None else bool(is_fixed)
                try:
                    set_hard(cap_i, step=int(n_done), phase=self.phase, fixed_pool=fp_flag)
                except TypeError:
                    try:
                        set_hard(cap_i, step=int(n_done), phase=self.phase)
                    except TypeError:
                        try:
                            set_hard(cap_i, phase=self.phase)
                        except TypeError:
                            try:
                                set_hard(cap_i)
                            except Exception:
                                pass
                except Exception:
                    pass

        if self._hard_max_slots > 0 or self._is_fixed_pool or _hard_cap_scoped_unwind:
            _sync_hard_max_to_ctl(self._hard_max_slots, is_fixed=self._is_fixed_pool)

        def _shrink_prealloc_rec_slots(cap_hint: int, *, shrink_live_cache: bool = False) -> int:
            """Shrink fixed-pool recurrent slot preallocation on OOM so retries never re-hit the same cap."""
            if not isinstance(self.backend, (HybridPagedRecurrentBackend, PureRecurrentStaticBackend)):
                return 0
            cur_pre = int(getattr(self.backend, "preallocate_rec_slots", 0) or 0)
            if cur_pre <= 1:
                return cur_pre
            hint = max(1, int(cap_hint))
            new_pre = max(1, min(cur_pre // 2, hint) if hint < cur_pre else (cur_pre // 2))
            if shrink_live_cache and len(active_meta) > 0:
                new_pre = max(new_pre, len(active_meta))
            if new_pre < cur_pre:
                self.backend.preallocate_rec_slots = new_pre
                if self._hard_max_slots > 0:
                    self._hard_max_slots = new_pre
                    _sync_hard_max_to_ctl(new_pre)
                if self.max_active_tokens > 0 and isinstance(self.backend, PagedRadixBackend):
                    bp = self.backend.block_pool
                    cap_tok = max(
                        2048,
                        int(bp.num_blocks) * int(bp.block_size) + new_pre * int(self._rec_equiv_tokens),
                    )
                    self.max_active_tokens = min(self.max_active_tokens, cap_tok)
                if (
                    shrink_live_cache
                    and cache is not None
                    and isinstance(cache, (HybridPagedRecurrentCache, PureRecurrentStaticCache))
                    and cache.current_rec_capacity() > new_pre
                ):
                    executor.invalidate()
                    if cache.shrink_rec_capacity(new_pre):
                        clear_cuda(self.device, on_clear=self._on_clear_cuda)
            return int(self.backend.preallocate_rec_slots)

        def _clear_cublas_if_cuda() -> None:
            if getattr(self.device, "type", str(self.device)) == "cuda" and torch.cuda.is_available():
                try:
                    clear_ws = getattr(getattr(torch, "_C", None), "_cuda_clearCublasWorkspaces", None)
                    if callable(clear_ws):
                        clear_ws()
                    torch.cuda.empty_cache()
                except Exception:
                    pass

        def _refill_to_target(target_bs: int) -> None:
            nonlocal cache, refill_wave, pf_batch_tok_cap
            nonlocal prefill_b1_retry_n_done, splice_shrink_retry_n_done, prefill_inproc_retried
            nonlocal wave0_ramp_pending, wave0_ramp_target_step
            prefill_inproc_retried = False
            eff_target_bs = int(target_bs)
            if self._hard_max_slots > 0:
                eff_target_bs = min(eff_target_bs, self._hard_max_slots)
            want = max(0, eff_target_bs - len(active_meta))
            if want <= 0 or not _has_pending():
                return
            ramp_cap = int(getattr(self.config, "wave0_ramp_cap", 0) or 0)
            eff_ramp_cap = max(8, ramp_cap) if ramp_cap > 0 else 0
            rem_pending = max(len(queue), total_expected - n_done - len(active_meta))
            did_wave0_cap = False
            if (
                refill_wave == 0
                and len(active_meta) == 0
                and eff_ramp_cap > 0
                and want > eff_ramp_cap
                and rem_pending > eff_ramp_cap
                and (is_custom_prefill or eff_target_bs >= 32)
            ):
                want = min(want, eff_ramp_cap)
                did_wave0_cap = True
            refill_target_n = len(active_meta) + want
            can_incr_splice = isinstance(self.backend, (PagedRadixBackend, PureRecurrentStaticBackend))
            incr_flush_every = 1 if self._rec_bytes_per_slot > 0.0 else 4
            staged: list[PrefilledSlot] = []
            spliced_any = False
            gen_res = min(self.max_new_tokens, 256)
            rec_eq = self._rec_equiv_tokens
            hit_tok_pause = False
            try:
                blind_prompt_min = max(1, int(os.environ.get("CELERIS_ALERT_BLIND_PROMPT_LEN", "2048")))
            except ValueError:
                blind_prompt_min = 2048

            def _commit_staged_batch() -> bool:
                """Splice `staged` into active cache (releasing slot payloads immediately). Returns False on OOM abort."""
                nonlocal spliced_any, splice_shrink_retry_n_done, prefill_inproc_retried
                if not staged:
                    return True
                had_existing = cache is not None
                batch_to_commit = list(staged)
                staged.clear()
                try:
                    _splice_slots(batch_to_commit)
                    spliced_any = True
                    _now_rf = time.monotonic()
                    if (
                        total_expected > 0
                        and _velarun_owns_heartbeat(ctl)
                        and (_now_rf - _refill_hb_ts[0]) >= 5.0
                    ):
                        _rep_rf = getattr(ctl, "report_progress", None)
                        if callable(_rep_rf):
                            _refill_hb_ts[0] = _now_rf
                            try:
                                _rep_rf(
                                    phase=self.phase,
                                    done=n_done,
                                    total=total_expected,
                                    initial_done=int(initial_done),
                                    cur_bs=len(active_meta),
                                    elapsed_s=max(1e-6, _now_rf - _refill_t0),
                                    force=False,
                                )
                            except Exception:
                                pass
                    return True
                except Exception as exc:
                    is_kv_exhausted = isinstance(exc, KVBlockPoolExhaustedError) or (
                        "KVBlockPool exhausted" in str(exc)
                    )
                    if is_kv_exhausted and (active_meta or len(batch_to_commit) > 1):
                        if not active_meta and len(batch_to_commit) > 1:
                            # Re-queue all but the first slot so at least B=1 proceeds cleanly.
                            rest_slots = batch_to_commit[1:]
                            _release_staged_slots(rest_slots)
                            for s in reversed(rest_slots):
                                queue.appendleft(orig_by_slot.pop(id(s), s.item))
                            _splice_slots(batch_to_commit[:1])
                            spliced_any = True
                            self.watermark_pause_count += 1
                            _tighten_token_budget(_active_tokens_total([]), factor=0.90)
                            return False
                        _release_staged_slots(batch_to_commit)
                        for s in reversed(batch_to_commit):
                            queue.appendleft(orig_by_slot.pop(id(s), s.item))
                        self.watermark_pause_count += 1
                        _tighten_token_budget(_active_tokens_total([]), factor=0.90)
                        return False
                    act_tot = len(active_meta) + len(batch_to_commit)
                    is_oom = is_cuda_oom(exc)
                    pre_before = int(getattr(self.backend, "preallocate_rec_slots", 0) or 0)
                    shrank_prealloc = False
                    if is_oom:
                        _tighten_token_budget(_active_tokens_total(batch_to_commit), factor=0.80)
                        if pre_before > max(1, act_tot):
                            new_pre = _shrink_prealloc_rec_slots(max(1, act_tot))
                            shrank_prealloc = new_pre < pre_before
                    allow_b1_splice_retry = bool(
                        is_oom
                        and act_tot <= 1
                        and shrank_prealloc
                        and splice_shrink_retry_n_done != n_done
                    )
                    try:
                        fb = ctl.handle_batch_oom(
                            n_done,
                            exc=exc,
                            torch_mod=torch,
                            phase=self.phase,
                            active_batch_size=act_tot,
                            allow_min_bs_retry=allow_b1_splice_retry,
                        )
                    except TypeError:
                        fb = ctl.handle_batch_oom(
                            n_done, exc=exc, torch_mod=torch, phase=self.phase, active_batch_size=act_tot
                        )
                    if allow_b1_splice_retry and fb is None:
                        fb = 1
                    if fb is not None:
                        if allow_b1_splice_retry:
                            splice_shrink_retry_n_done = n_done
                            prefill_inproc_retried = True
                        if had_existing and active_meta:
                            _reset_active_state_for_oom(extra_staged=batch_to_commit)
                        else:
                            _release_staged_slots(batch_to_commit)
                            for s in reversed(batch_to_commit):
                                queue.appendleft(orig_by_slot.pop(id(s), s.item))
                            clear_cuda(self.device, on_clear=self._on_clear_cuda)
                            if allow_b1_splice_retry:
                                _clear_cublas_if_cuda()
                        return False
                    raise

            def _has_projected_bucket_headroom(
                n_total_after: int,
                extra_staged: int,
                next_prompt_toks: int,
                vram_pair: tuple[float, float, float] | None = None,
                pending_micro_blks: int = 0,
            ) -> bool:
                """Physics-based admission check projecting staged + padded recurrent pool + uncaptured CUDA Graph bytes."""
                if n_total_after <= 1:
                    return True
                is_fixed_paged = isinstance(self.backend, PagedRadixBackend) and (
                    not bool(self.backend.block_pool.allow_grow)
                )
                is_fixed_pure = isinstance(self.backend, PureRecurrentStaticBackend) and bool(
                    getattr(self.backend, "strict_fixed_slots", False)
                )
                is_fixed_pool = is_fixed_paged or is_fixed_pure
                prealloc_slots = int(getattr(self.backend, "preallocate_rec_slots", 0) or 0)
                if is_fixed_pool:
                    if prealloc_slots > 0 and n_total_after > prealloc_slots:
                        return False
                    if is_fixed_paged:
                        bs_blk = max(1, int(self.backend.block_pool.block_size))
                        staged_blks = sum((max(1, int(s.prompt_len)) + bs_blk - 1) // bs_blk for s in staged)
                        need_blks = (
                            staged_blks
                            + max(0, int(pending_micro_blks))
                            + ((max(1, int(next_prompt_toks)) + bs_blk - 1) // bs_blk)
                        )
                        per_slot_gen_blks = max(
                            1, min(4, (min(self.max_new_tokens, 64) + bs_blk - 1) // bs_blk)
                        )
                        decode_reserve_blks = min(
                            max(2, int(self.backend.block_pool.num_blocks) // 8),
                            n_total_after * per_slot_gen_blks,
                        )
                        if int(self.backend.block_pool.num_free_blocks) < need_blks + decode_reserve_blks:
                            return False
                    # Fixed-pool mode uses deterministic integer pool accounting (slots + KV blocks)
                    # as its single authority — do NOT run dynamic `raw_free_b` subtraction that starves
                    # pre-paid slots down to B=1 when the fixed pool + CUDA Graphs sit near 90% VRAM.
                    return True
                pair = vram_pair if vram_pair is not None else self._query_vram_pair_gib()
                if pair is None:
                    return True
                gib = float(1024 ** 3)
                raw_free_b = float(pair[0]) * gib
                tot_gib = float(pair[2])
                reserve_b = min(max(0.65, self.vram_headroom_gb), max(0.65, tot_gib * 0.09)) * gib
                rec_raw_b = self._rec_bytes_per_slot / 1.25 if self._rec_bytes_per_slot > 0.0 else 0.0
                kv_raw_b = (self._kv_bytes_per_tok / 1.25) if self._kv_bytes_per_tok > 0.0 else 0.0
                proj_new_b = float(max(0, extra_staged)) * (rec_raw_b + float(max(0, next_prompt_toks)) * kv_raw_b)
                bucket_b = executor.bucket_for(n_total_after)
                if rec_raw_b > 0.0 and isinstance(self.backend, (HybridPagedRecurrentBackend, PureRecurrentStaticBackend)):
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
                        graph_base_b = min(384.0 * (1024.0 ** 2), max(32.0 * (1024.0 ** 2), tot_gib * 0.02 * gib))
                        proj_new_b += graph_base_b + float(bucket_b) * self._decode_act_bytes_per_slot * 1.25
                return (raw_free_b - proj_new_b) >= reserve_b

            while (len(active_meta) + len(staged)) < refill_target_n and _has_pending():
                n_cur = len(active_meta) + len(staged)
                if self._hard_max_slots > 0 and n_cur >= self._hard_max_slots:
                    break
                next_is_prefilled = bool(queue and isinstance(queue[0], PrefilledSlot))
                vram_snap = self._query_vram_pair_gib() if (n_cur >= 1 and not next_is_prefilled) else None
                if n_cur >= 1 and not next_is_prefilled:
                    nxt_tok = _peek_next_tokens()
                    if not self._has_admission_headroom(vram_snap) or not _has_projected_bucket_headroom(
                        n_cur + 1, 1, nxt_tok, vram_snap
                    ):
                        self.watermark_pause_count += 1
                        break
                    if self.max_active_tokens > 0:
                        cur_tok = _active_tokens_total(staged)
                        if cur_tok + nxt_tok + (gen_res if nxt_tok > 0 else 0) + rec_eq > self.max_active_tokens:
                            self.token_budget_pause_count += 1
                            hit_tok_pause = True
                            break

                # Micro-batched prefill path when caller supplies `prefill_batch_fn`
                if prefill_batch_fn is not None and not next_is_prefilled and pf_batch_tok_cap > 0:
                    is_packed_varlen_pf = bool(getattr(prefill_batch_fn, "_celeris_packed_varlen", False))
                    micro: list[tuple[Any, Any, int]] = []
                    micro_max_len = 0
                    micro_raw_tok_sum = 0
                    micro_tok_sum = 0
                    micro_blks_sum = 0
                    _micro_bs_blk = (
                        max(1, int(self.backend.block_pool.block_size))
                        if isinstance(self.backend, PagedRadixBackend)
                        else 16
                    )
                    cur_tok_base = _active_tokens_total(staged)
                    micro_vram = vram_snap if vram_snap is not None else self._query_vram_pair_gib()
                    eff_micro_lim = (
                        min(refill_target_n, self._hard_max_slots) if self._hard_max_slots > 0 else refill_target_n
                    )
                    micro_batch_cap = max(32, min(128, eff_micro_lim))
                    _UNSET_PF_GRP = object()
                    micro_pf_grp: Any = _UNSET_PF_GRP
                    while (len(active_meta) + len(staged) + len(micro)) < eff_micro_lim and len(micro) < micro_batch_cap and _has_pending():
                        if queue and isinstance(queue[0], PrefilledSlot):
                            break
                        if queue:
                            _cand_raw = queue[0][0] if (async_pipe is not None and isinstance(queue[0], tuple)) else queue[0]
                            _cand_grp = _extract_item_prefill_group(_cand_raw)
                            if micro_pf_grp is not _UNSET_PF_GRP and _cand_grp != micro_pf_grp:
                                break
                            if micro_pf_grp is _UNSET_PF_GRP:
                                micro_pf_grp = _cand_grp
                        nxt_est = _peek_next_tokens()
                        cand_len = max(1, int(nxt_est)) if nxt_est > 0 else 256
                        cand_max = max(micro_max_len, cand_len)
                        if micro:
                            if is_packed_varlen_pf:
                                if (micro_raw_tok_sum + cand_len) > pf_batch_tok_cap:
                                    break
                            elif cand_max * (len(micro) + 1) > pf_batch_tok_cap:
                                break
                            # Cap transient pre-splice staged bytes continuously as <=35% of live raw free VRAM
                            # (floor 256 MiB) so `prefill_batch_fn` never spikes OOM on tight cards while
                            # scaling freely on large cards (ZERO hardcoded GPU-VRAM tier threshold).
                            if micro_vram is not None and float(micro_vram[0]) > 0.0:
                                est_staged_b = (len(micro) + 1) * (
                                    (self._rec_bytes_per_slot / 1.25)
                                    + float(cand_len if is_packed_varlen_pf else cand_max)
                                    * (self._kv_bytes_per_tok / 1.25)
                                )
                                max_staged_b = max(256.0 * (1024.0 ** 2), float(micro_vram[0]) * 0.35 * float(1024 ** 3))
                                if est_staged_b > max_staged_b:
                                    break
                            if not _has_projected_bucket_headroom(
                                len(active_meta) + len(staged) + len(micro) + 1,
                                len(micro) + 1,
                                (cand_len if is_packed_varlen_pf else cand_max),
                                micro_vram,
                                pending_micro_blks=micro_blks_sum,
                            ):
                                self.watermark_pause_count += 1
                                break
                            if self.max_active_tokens > 0:
                                proj_tok = (
                                    cur_tok_base
                                    + micro_tok_sum
                                    + nxt_est
                                    + (gen_res if nxt_est > 0 else 0)
                                    + rec_eq
                                )
                                if proj_tok > self.max_active_tokens:
                                    hit_tok_pause = True
                                    break
                        o_it, p_arg = _pop_next_item()
                        e_tok = _est_item_tokens(p_arg) if async_pipe is not None else _est_item_tokens(o_it)
                        eff_e_len = max(1, e_tok) if e_tok > 0 else 256
                        micro.append((o_it, p_arg, e_tok))
                        micro_max_len = max(micro_max_len, eff_e_len)
                        micro_raw_tok_sum += eff_e_len
                        micro_blks_sum += (eff_e_len + _micro_bs_blk - 1) // _micro_bs_blk
                        micro_tok_sum += e_tok + (gen_res if e_tok > 0 else 0) + rec_eq

                    if len(micro) > 1:
                        prev_susp = getattr(self.backend, "_hooks_suspended", False)
                        if hasattr(self.backend, "_hooks_suspended"):
                            self.backend._hooks_suspended = True
                        try:
                            with executor.suspend_piecewise():
                                batch_slots = prefill_batch_fn([p for _, p, _ in micro])
                        except Exception as exc:
                            if hasattr(self.backend, "_hooks_suspended"):
                                self.backend._hooks_suspended = prev_susp
                            for o_it, p_arg, _ in reversed(micro):
                                queue.appendleft((o_it, p_arg) if async_pipe is not None else o_it)
                            act_tot = len(active_meta) + len(staged) + len(micro)
                            is_oom = is_cuda_oom(exc)
                            had_graphs_or_cache = bool(
                                getattr(executor, "_graphs", None)
                                or (not active_meta and cache is not None)
                            )
                            if is_oom:
                                pf_batch_tok_cap = pf_batch_tok_cap // 2 if pf_batch_tok_cap >= max(1024, micro_max_len * 2) else 0
                                _tighten_token_budget(_active_tokens_total(staged), factor=0.75)
                                if not active_meta and cache is not None:
                                    if isinstance(cache, (PagedRadixCache, PureRecurrentStaticCache)):
                                        cache.release_all()
                                    cache = None
                                    executor.invalidate()
                                    self.backend.clear()
                                    _shrink_prealloc_rec_slots(max(1, act_tot))
                                elif getattr(executor, "_graphs", None):
                                    executor.invalidate()
                            allow_b1_retry = bool(
                                is_oom
                                and act_tot <= 1
                                and had_graphs_or_cache
                                and prefill_b1_retry_n_done != n_done
                            )
                            try:
                                fb = ctl.handle_batch_oom(
                                    n_done,
                                    exc=exc,
                                    torch_mod=torch,
                                    phase=self.phase,
                                    active_batch_size=act_tot,
                                    allow_min_bs_retry=allow_b1_retry,
                                )
                            except TypeError:
                                fb = ctl.handle_batch_oom(
                                    n_done, exc=exc, torch_mod=torch, phase=self.phase, active_batch_size=act_tot
                                )
                            if allow_b1_retry and fb is None:
                                fb = 1
                            if fb is not None:
                                if allow_b1_retry:
                                    prefill_b1_retry_n_done = n_done
                                    prefill_inproc_retried = True
                                # On fixed-pool prefill OOM with active slots, shed down to `min(fb, cur_pre // 2)` and
                                # physically shrink the pinned recurrent pool + CUDA Graphs so real VRAM is freed immediately!
                                if is_oom and active_meta and cache is not None:
                                    cur_pre_o = int(getattr(self.backend, "preallocate_rec_slots", 0) or 0)
                                    half_pre = max(1, cur_pre_o // 2) if cur_pre_o >= 2 else int(fb)
                                    tgt_k = min(int(fb), half_pre, len(active_meta) - 1) if len(active_meta) > 1 else len(active_meta)
                                    if tgt_k >= 1 and tgt_k < len(active_meta):
                                        try:
                                            _try_soft_preempt(tgt_k, reason_tag=":prefill_oom", clear_vram=True)
                                        except Exception:
                                            pass
                                    _shrink_prealloc_rec_slots(max(1, len(active_meta)), shrink_live_cache=True)
                                clear_cuda(self.device, on_clear=self._on_clear_cuda)
                                if allow_b1_retry:
                                    _clear_cublas_if_cuda()
                                break
                            raise
                        finally:
                            if hasattr(self.backend, "_hooks_suspended"):
                                self.backend._hooks_suspended = prev_susp
                        if len(batch_slots) != len(micro):
                            raise ValueError(
                                f"prefill_batch_fn returned {len(batch_slots)} slots for {len(micro)} items"
                            )
                        for (o_it, p_arg, _), slot in zip(micro, batch_slots):
                            orig_by_slot[id(slot)] = (o_it, p_arg) if async_pipe is not None else o_it
                            staged.append(slot)
                        if can_incr_splice and staged:
                            if not _commit_staged_batch():
                                return
                        if self.max_active_tokens > 0 and _active_tokens_total(staged) >= self.max_active_tokens:
                            hit_tok_pause = True
                            break
                        continue
                    elif len(micro) == 1:
                        orig_item, prep_arg, est_tok_before = micro[0]
                    else:
                        break
                else:
                    orig_item, prep_arg = _pop_next_item()
                    est_tok_before = (
                        0
                        if next_is_prefilled
                        else (_est_item_tokens(prep_arg) if async_pipe is not None else _est_item_tokens(orig_item))
                    )
                prev_susp = getattr(self.backend, "_hooks_suspended", False)
                if hasattr(self.backend, "_hooks_suspended"):
                    self.backend._hooks_suspended = True
                try:
                    with executor.suspend_piecewise():
                        slot = prefill_fn(prep_arg)
                except Exception as exc:
                    if hasattr(self.backend, "_hooks_suspended"):
                        self.backend._hooks_suspended = prev_susp
                    queue.appendleft((orig_item, prep_arg) if async_pipe is not None else orig_item)
                    act_tot = len(active_meta) + len(staged) + 1
                    is_oom = is_cuda_oom(exc)
                    had_graphs_or_cache = bool(
                        getattr(executor, "_graphs", None)
                        or (not active_meta and cache is not None)
                    )
                    if is_oom:
                        _tighten_token_budget(_active_tokens_total(staged), factor=0.75)
                        if not active_meta and cache is not None:
                            if isinstance(cache, (PagedRadixCache, PureRecurrentStaticCache)):
                                cache.release_all()
                            cache = None
                            executor.invalidate()
                            self.backend.clear()
                            _shrink_prealloc_rec_slots(max(1, act_tot))
                        elif getattr(executor, "_graphs", None):
                            executor.invalidate()
                    allow_b1_retry = bool(
                        is_oom
                        and act_tot <= 1
                        and had_graphs_or_cache
                        and prefill_b1_retry_n_done != n_done
                    )
                    try:
                        fb = ctl.handle_batch_oom(
                            n_done,
                            exc=exc,
                            torch_mod=torch,
                            phase=self.phase,
                            active_batch_size=act_tot,
                            allow_min_bs_retry=allow_b1_retry,
                        )
                    except TypeError:
                        fb = ctl.handle_batch_oom(
                            n_done, exc=exc, torch_mod=torch, phase=self.phase, active_batch_size=act_tot
                        )
                    if allow_b1_retry and fb is None:
                        fb = 1
                    if fb is not None:
                        if allow_b1_retry:
                            prefill_b1_retry_n_done = n_done
                            prefill_inproc_retried = True
                        if is_oom and active_meta and cache is not None:
                            cur_pre_o = int(getattr(self.backend, "preallocate_rec_slots", 0) or 0)
                            half_pre = max(1, cur_pre_o // 2) if cur_pre_o >= 2 else int(fb)
                            tgt_k = min(int(fb), half_pre, len(active_meta) - 1) if len(active_meta) > 1 else len(active_meta)
                            if tgt_k >= 1 and tgt_k < len(active_meta):
                                try:
                                    _try_soft_preempt(tgt_k, reason_tag=":prefill_oom", clear_vram=True)
                                except Exception:
                                    pass
                            _shrink_prealloc_rec_slots(max(1, len(active_meta)), shrink_live_cache=True)
                        clear_cuda(self.device, on_clear=self._on_clear_cuda)
                        if allow_b1_retry:
                            _clear_cublas_if_cuda()
                        break
                    raise
                finally:
                    if hasattr(self.backend, "_hooks_suspended"):
                        self.backend._hooks_suspended = prev_susp
                if (
                    (not self.token_budget_blind_alerted)
                    and self.max_active_tokens > 0
                    and (not next_is_prefilled)
                    and est_tok_before == 0
                    and int(slot.prompt_len) >= blind_prompt_min
                ):
                    self.token_budget_blind_alerted = True
                    msg = (
                        f"[ALERT][TOKEN_BUDGET_BLIND] phase={self.phase} prefilled prompt_len={int(slot.prompt_len)} "
                        f"tokens (budget={self.max_active_tokens}), but work item exposed 0 tokens to auto_token_budget! "
                        f"Add 'prompt_len' or 'prompt_ids' to work dicts so celeris can gate admission before OOM."
                    )
                    self.alerts_emitted.append(msg)
                    print(msg, flush=True)
                orig_by_slot[id(slot)] = (orig_item, prep_arg) if async_pipe is not None else orig_item
                staged.append(slot)
                if can_incr_splice and len(staged) >= incr_flush_every:
                    if not _commit_staged_batch():
                        return
                if self.max_active_tokens > 0 and _active_tokens_total(staged) >= self.max_active_tokens:
                    hit_tok_pause = True
                    break
            if staged:
                if not _commit_staged_batch():
                    return
            if spliced_any:
                refill_wave += 1
                if did_wave0_cap and _has_pending():
                    wave0_ramp_pending = True
                    ramp_steps = max(1, int(getattr(self.config, "wave0_ramp_steps", 2) or 2))
                    wave0_ramp_target_step = step_counter + ramp_steps
                storm_msg = executor.check_dynamo_recompile_storm(refill_wave, phase=self.phase)
                if storm_msg:
                    self.dynamo_recompile_alerted = True
                    self.alerts_emitted.append(storm_msg)
            elif cache is not None:
                self.backend.bind(cache)
            _maybe_expand_token_budget(hit_tok_pause)

        _cb_t0 = time.monotonic()
        _cb_last_hb = [0.0]

        def _emit_cb_hb(*, cur_bs: int, force: bool = False) -> None:
            if total_expected <= 0:
                return
            now_m = time.monotonic()
            new_done = max(0, n_done - int(initial_done))
            el = max(1e-6, now_m - _cb_t0)
            is_dyn_stream = bool(on_finish_next is not None)
            cur_tps = round(float(recent_tps), 1)
            if _velarun_owns_heartbeat(ctl):
                # VelaRun owns `[step-hb]` exclusively when combined with Celeris; forward raw
                # decode & multi-round sub-progress to `batch_ctl.report_progress(...)`.
                rep_fn = getattr(ctl, "report_progress", None)
                if callable(rep_fn) and (force or (now_m - _cb_last_hb[0]) >= 5.0):
                    _cb_last_hb[0] = now_m
                    try:
                        rep_fn(
                            phase=self.phase,
                            done=n_done,
                            total=total_expected,
                            initial_done=int(initial_done),
                            cur_bs=int(cur_bs),
                            elapsed_s=el,
                            force=bool(force),
                            dynamic_total=is_dyn_stream,
                            gen_tokens=int(total_gen_tokens),
                            decode_steps=int(step_counter),
                            tokens_per_sec=cur_tps,
                        )
                    except TypeError:
                        try:
                            rep_fn(
                                phase=self.phase,
                                done=n_done,
                                total=total_expected,
                                initial_done=int(initial_done),
                                cur_bs=int(cur_bs),
                                elapsed_s=el,
                                force=bool(force),
                            )
                        except Exception:
                            pass
                    except Exception:
                        pass
                return
            if not force and (now_m - _cb_last_hb[0]) < 5.0:
                return
            _cb_last_hb[0] = now_m
            spd = (el / new_done) if new_done > 0 else 0.0
            rem = max(0, total_expected - n_done)
            eta_m = (rem * spd) / 60.0 if spd > 0 else 0.0
            bs_s = f" bs={int(cur_bs)}" if int(cur_bs) > 0 else ""
            extra_s = ""
            if new_done == 0 and total_gen_tokens > 0:
                tps_s = f" tps={cur_tps:.0f}" if cur_tps >= 1.0 else ""
                extra_s = f"{tps_s} gen={int(total_gen_tokens)}"
            print(
                f"[step-hb] phase={self.phase} done={n_done}/{total_expected} "
                f"spd={spd:.2f}s/item eta={eta_m:.1f}m{bs_s}{extra_s}",
                flush=True,
            )

        if total_expected > 0:
            _emit_cb_hb(cur_bs=init_batch_size, force=True)

        def _evict_finished_slots() -> int:
            nonlocal cache, h, cur_pos, rope_deltas, tail_real_lens, peak_kv, n_done
            nonlocal done_gpu, tok_counts_gpu, slot_max_toks_gpu, hit_cap_gpu, pad_t, u_chunk_gpu, u_chunk_pos
            nonlocal active_meta, active_tokens, active_max_toks, active_gens, active_spec_idx, active_done, active_hit_cap
            nonlocal active_spec_cooldown, active_spec_miss_streak, active_clean_rec_len
            nonlocal active_peak_kv, peak_kv_dirty, pending_last_active_for_clean
            _flush_step_tokens()
            if not active_meta or not any(active_done):
                return 0
            if peak_kv_dirty and (not paged_cpu_peak_kv) and peak_kv is not None:
                active_peak_kv[:] = [round(float(x), 2) for x in peak_kv.cpu().tolist()]
                peak_kv_dirty = False
            elif paged_cpu_peak_kv and isinstance(cache, (PagedRadixCache, PureRecurrentStaticCache)):
                for bi, sl_v in enumerate(cache.seq_lens):
                    if bi < len(active_peak_kv) and float(sl_v) > active_peak_kv[bi]:
                        active_peak_kv[bi] = round(float(sl_v), 2)
            keep_py: list[int] = []
            evicted = 0
            for idx_s, is_d in enumerate(active_done):
                if is_d:
                    s = active_meta[idx_s]
                    # Multi-turn hybrid/linear exact post-generation prefix caching: when zero pad_id
                    # steps polluted slot `idx_s`, extract its exact `B=1` recurrent+KV snapshot directly
                    # to CPU for `HybridPrefixCache` so the next turn skips both prompt AND generated tokens!
                    if (
                        auto_mt_prefix_cache
                        and self.hybrid_prefix_cache is not None
                        and isinstance(cache, (HybridPagedRecurrentCache, PureRecurrentStaticCache))
                    ):
                        clen = int(active_clean_rec_len[idx_s])
                        pids_s = s.aux.get("prompt_ids")
                        if (
                            clen >= 256
                            and isinstance(pids_s, (list, tuple))
                            and clen > len(pids_s)
                            and idx_s < len(cache.seq_lens)
                            and int(cache.seq_lens[idx_s]) == clen
                        ):
                            full_toks = (list(pids_s) + list(active_tokens[idx_s]))[:clen]
                            if len(full_toks) == clen:
                                try:
                                    slot_c = cache.extract_slot_cache(idx_s, target_device="cpu")
                                    self.hybrid_prefix_cache.insert(full_toks, slot_c)
                                except Exception:
                                    pass
                    fin = FinishedSlot(
                        item=s.item,
                        item_key=s.item_key,
                        gen_ids=active_tokens[idx_s],
                        hit_cap=active_hit_cap[idx_s],
                        prompt_len=s.prompt_len,
                        prompt_kept_kv=s.prompt_kept_kv,
                        peak_kv=active_peak_kv[idx_s],
                        aux=dict(s.aux),
                    )
                    finished.append(fin)
                    orig_by_slot.pop(id(s), None)
                    n_done += 1
                    evicted += 1
                    _dispatch_finish(fin)
                else:
                    keep_py.append(idx_s)
            if evicted > 0:
                _emit_cb_hb(
                    cur_bs=len(active_meta),
                    force=(n_done >= total_expected or n_done == int(initial_done) + evicted),
                )
            if not keep_py:
                # Clear `active_meta` BEFORE checking `_has_pending()` so multi-turn `on_finish_next`
                # workers are awaited and CUDA Graphs / static cache pools stay alive between rounds!
                h = None
                cur_pos = None
                rope_deltas = None
                tail_real_lens = None
                peak_kv = None
                done_gpu = None
                tok_counts_gpu = None
                slot_max_toks_gpu = None
                hit_cap_gpu = None
                pad_t = None
                u_chunk_gpu = None
                u_chunk_pos = 0
                active_meta = []
                active_tokens = []
                active_max_toks = []
                active_gens = []
                active_spec_idx = []
                active_spec_cooldown = []
                active_spec_miss_streak = []
                active_clean_rec_len = []
                active_done = []
                active_hit_cap = []
                active_peak_kv = []
                peak_kv_dirty = False
                pending_last_active_for_clean = None
                if isinstance(cache, (PagedRadixCache, PureRecurrentStaticCache)) and (
                    self._keep_executor_open or _has_pending()
                ):
                    # Preserve static GPU buffers & recurrent capacity pools across empty-batch drains
                    # so Full CUDA Graphs replay cleanly on the next wave with ZERO recapture & ZERO leak!
                    if isinstance(cache, (HybridPagedRecurrentCache, PureRecurrentStaticCache)):
                        cache.reset_empty(shrink_if_low_vram=True)
                    else:
                        cache.reset_empty()
                else:
                    if isinstance(cache, (PagedRadixCache, PureRecurrentStaticCache)):
                        cache.release_all()
                    cache = None
                    if not self._keep_executor_open:
                        executor.invalidate()
                        self.backend.clear()
                if step_hook is not None and hasattr(step_hook, "on_reset"):
                    step_hook.on_reset()
                return evicted
            keep_idx = torch.tensor(keep_py, dtype=torch.long, device=self.device)
            cache = self.backend.shrink(cache, keep_idx)
            if step_hook is not None and hasattr(step_hook, "on_shrink"):
                step_hook.on_shrink(keep_idx)
            h = h.index_select(0, keep_idx)
            cur_pos = cur_pos.index_select(0, keep_idx)
            rope_deltas = rope_deltas.index_select(0, keep_idx)
            tail_real_lens = tail_real_lens.index_select(0, keep_idx)
            peak_kv = peak_kv.index_select(0, keep_idx)
            done_gpu = done_gpu.index_select(0, keep_idx)
            tok_counts_gpu = tok_counts_gpu.index_select(0, keep_idx)
            slot_max_toks_gpu = slot_max_toks_gpu.index_select(0, keep_idx)
            hit_cap_gpu = hit_cap_gpu.index_select(0, keep_idx)
            pad_t = torch.full((len(keep_py),), self.pad_id, dtype=torch.long, device=self.device)
            if u_chunk_gpu is not None:
                u_chunk_gpu = u_chunk_gpu.index_select(0, keep_idx)
            active_meta = [active_meta[k] for k in keep_py]
            active_tokens = [active_tokens[k] for k in keep_py]
            active_max_toks = [active_max_toks[k] for k in keep_py]
            active_gens = [active_gens[k] for k in keep_py]
            active_spec_idx = [active_spec_idx[k] for k in keep_py]
            active_spec_cooldown = [active_spec_cooldown[k] for k in keep_py]
            active_spec_miss_streak = [active_spec_miss_streak[k] for k in keep_py]
            active_clean_rec_len = [active_clean_rec_len[k] for k in keep_py]
            active_done = [active_done[k] for k in keep_py]
            active_hit_cap = [active_hit_cap[k] for k in keep_py]
            active_peak_kv = [active_peak_kv[k] for k in keep_py]
            if getattr(self.backend, "_attn_intervention", None) is not None:
                self.backend._active_items_ref = [s.item for s in active_meta]
            return evicted

        def _poll_ctl() -> int:
            nonlocal _last_decode_ack_ts
            _last_decode_ack_ts = time.monotonic()
            rem_n = len(active_meta) + len(queue) + len(_dyn_q) + _inflight_finish
            act_tok = _active_tokens_total([])
            # Pure-linear O(1)-state models (`_kv_bytes_per_tok <= 0`) and vLLM-style fixed pools
            # do not grow decode VRAM linearly with prompt length; pass `prompt_len_hint=0` so
            # EvalBatchClient never slashes BS on phase changes (e.g. RWKV-7 B144 -> B41).
            if self._kv_bytes_per_tok <= 0.0 or self._is_fixed_pool:
                plen_hint = 0
            elif active_meta:
                plen_hint = int(round(sum(int(s.prompt_len) for s in active_meta) / len(active_meta)))
            elif queue:
                plen_hint = int(_est_item_tokens(queue[0]))
            else:
                plen_hint = 0
            cur_tps = round(float(recent_tps), 2)
            try:
                return int(
                    ctl.poll_batch(
                        n_done,
                        phase=self.phase,
                        live_bs=len(active_meta),
                        remaining_items=rem_n,
                        active_tokens=act_tok,
                        token_budget_pauses=self.token_budget_pause_count,
                        watermark_pauses=self.watermark_pause_count,
                        prompt_len_hint=plen_hint,
                        tokens_per_sec=cur_tps,
                        gen_tokens=int(total_gen_tokens),
                        decode_steps=int(step_counter),
                        fixed_pool=bool(self._is_fixed_pool),
                    )
                )
            except TypeError:
                try:
                    return int(
                        ctl.poll_batch(
                            n_done,
                            phase=self.phase,
                            live_bs=len(active_meta),
                            remaining_items=rem_n,
                            active_tokens=act_tok,
                            token_budget_pauses=self.token_budget_pause_count,
                            watermark_pauses=self.watermark_pause_count,
                            prompt_len_hint=plen_hint,
                            tokens_per_sec=cur_tps,
                            fixed_pool=bool(self._is_fixed_pool),
                        )
                    )
                except TypeError:
                    try:
                        return int(
                            ctl.poll_batch(
                                n_done,
                                phase=self.phase,
                                live_bs=len(active_meta),
                                remaining_items=rem_n,
                                active_tokens=act_tok,
                                token_budget_pauses=self.token_budget_pause_count,
                                watermark_pauses=self.watermark_pause_count,
                                prompt_len_hint=plen_hint,
                                tokens_per_sec=cur_tps,
                            )
                        )
                    except TypeError:
                        try:
                            return int(
                                ctl.poll_batch(
                                    n_done,
                                    phase=self.phase,
                                    live_bs=len(active_meta),
                                    remaining_items=rem_n,
                                    active_tokens=act_tok,
                                    token_budget_pauses=self.token_budget_pause_count,
                                    watermark_pauses=self.watermark_pause_count,
                                )
                            )
                        except TypeError:
                            try:
                                return int(
                                    ctl.poll_batch(
                                        n_done,
                                        phase=self.phase,
                                        live_bs=len(active_meta),
                                        remaining_items=rem_n,
                                    )
                                )
                            except TypeError:
                                return int(ctl.poll_batch(n_done, phase=self.phase))

        def _try_soft_preempt(target_keep: int, *, reason_tag: str = "", clear_vram: bool = True) -> bool:
            nonlocal cache, h, cur_pos, rope_deltas, tail_real_lens, peak_kv, n_done
            nonlocal done_gpu, tok_counts_gpu, slot_max_toks_gpu, hit_cap_gpu, pad_t, u_chunk_gpu
            nonlocal active_meta, active_tokens, active_max_toks, active_gens, active_spec_idx, active_done, active_hit_cap
            nonlocal active_spec_cooldown, active_spec_miss_streak, active_clean_rec_len
            nonlocal active_peak_kv
            unfinished_idx = [bi for bi, is_d in enumerate(active_done) if not is_d]
            if cache is None or target_keep < 1 or target_keep >= len(unfinished_idx):
                return False
            ranked = sorted(unfinished_idx, key=lambda bi: (-len(active_tokens[bi]), bi))
            keep_py = sorted(ranked[:target_keep])
            preempt_py = sorted(ranked[target_keep:])
            keep_idx = torch.tensor(keep_py, dtype=torch.long, device=self.device)
            pk_cpu: list[float] | None = None
            if any(active_done):
                if paged_cpu_peak_kv and isinstance(cache, (PagedRadixCache, PureRecurrentStaticCache)):
                    pk_cpu = [
                        max(active_peak_kv[i], float(cache.seq_lens[i]) if i < len(cache.seq_lens) else 0.0)
                        for i in range(len(active_meta))
                    ]
                elif peak_kv is not None:
                    pk_cpu = peak_kv.cpu().tolist()
            cache = self.backend.shrink(cache, keep_idx)
            if step_hook is not None and hasattr(step_hook, "on_shrink"):
                step_hook.on_shrink(keep_idx)
            new_h = h.index_select(0, keep_idx)
            new_cur_pos = cur_pos.index_select(0, keep_idx)
            new_rope_deltas = rope_deltas.index_select(0, keep_idx)
            new_tail_real_lens = tail_real_lens.index_select(0, keep_idx)
            new_peak_kv = peak_kv.index_select(0, keep_idx)
            new_done_gpu = done_gpu.index_select(0, keep_idx)
            new_cnt_gpu = tok_counts_gpu.index_select(0, keep_idx)
            new_max_toks_gpu = slot_max_toks_gpu.index_select(0, keep_idx)
            new_cap_gpu = hit_cap_gpu.index_select(0, keep_idx)
            new_u_chunk = u_chunk_gpu.index_select(0, keep_idx) if u_chunk_gpu is not None else None
            if pk_cpu is not None:
                for idx_s, is_d in enumerate(active_done):
                    if is_d:
                        s = active_meta[idx_s]
                        fin = FinishedSlot(
                            item=s.item,
                            item_key=s.item_key,
                            gen_ids=active_tokens[idx_s],
                            hit_cap=active_hit_cap[idx_s],
                            prompt_len=s.prompt_len,
                            prompt_kept_kv=s.prompt_kept_kv,
                            peak_kv=round(float(pk_cpu[idx_s]), 2),
                            aux=dict(s.aux),
                        )
                        finished.append(fin)
                        orig_by_slot.pop(id(s), None)
                        n_done += 1
                        _dispatch_finish(fin)
            h = new_h
            cur_pos = new_cur_pos
            rope_deltas = new_rope_deltas
            tail_real_lens = new_tail_real_lens
            peak_kv = new_peak_kv
            done_gpu = new_done_gpu
            tok_counts_gpu = new_cnt_gpu
            slot_max_toks_gpu = new_max_toks_gpu
            hit_cap_gpu = new_cap_gpu
            pad_t = torch.full((len(keep_py),), self.pad_id, dtype=torch.long, device=self.device)
            u_chunk_gpu = new_u_chunk
            for pi in reversed(preempt_py):
                s_p = active_meta[pi]
                queue.appendleft(orig_by_slot.pop(id(s_p), s_p.item))
            preserved_toks = sum(len(active_tokens[k]) for k in keep_py)
            active_meta = [active_meta[k] for k in keep_py]
            active_tokens = [active_tokens[k] for k in keep_py]
            active_max_toks = [active_max_toks[k] for k in keep_py]
            active_gens = [active_gens[k] for k in keep_py]
            active_spec_idx = [active_spec_idx[k] for k in keep_py]
            active_spec_cooldown = [active_spec_cooldown[k] for k in keep_py]
            active_spec_miss_streak = [active_spec_miss_streak[k] for k in keep_py]
            active_clean_rec_len = [active_clean_rec_len[k] for k in keep_py]
            active_done = [False] * len(keep_py)
            active_hit_cap = [False] * len(keep_py)
            active_peak_kv = [active_peak_kv[k] for k in keep_py]
            if getattr(self.backend, "_attn_intervention", None) is not None:
                self.backend._active_items_ref = [s.item for s in active_meta]
            self.soft_preempt_count += 1
            if clear_vram:
                clear_cuda(self.device, on_clear=self._on_clear_cuda)
            print(
                f"  [{self.phase}] [CB soft-preempt{reason_tag}] shed {len(preempt_py)} shortest slots -> "
                f"continuing B={len(keep_py)} in-flight (preserved {preserved_toks} decode tokens)",
                flush=True,
            )
            return True

        refill_wave = 0
        b1_graph_retried_step = -1
        kv_preempt_cooldown_step = -1
        _last_preempt_poll_ts = time.monotonic()
        # Hoist step rollback & re-prepare callbacks outside the decode loop (0 closure allocs/token!)
        _step_state_snapshot: Any = None
        _step_state_cur_b: int = 0
        _step_state_bucket_b: int | None = None
        _step_state_active_t: Any = None

        def _rb_step() -> None:
            self.backend.rollback_step(cache, _step_state_snapshot)

        def _reprep_step() -> None:
            if isinstance(self.backend, (HybridPagedRecurrentBackend, PureRecurrentStaticBackend)):
                self.backend.prepare_step(
                    cache,
                    _step_state_active_t,
                    step_len=1,
                    bucket_b=_step_state_bucket_b,
                    need_rec_snapshot=False,
                )
            elif isinstance(self.backend, PagedRadixBackend):
                self.backend.prepare_step(
                    cache, _step_state_active_t, step_len=1, bucket_b=_step_state_bucket_b
                )
            elif isinstance(self.backend, StandardCacheBackend):
                self.backend.prepare_step(cache, _step_state_active_t, need_rec_snapshot=False)
            else:
                self.backend.prepare_step(cache, _step_state_active_t)

        try:
            while _has_pending() or active_meta:
                _drained_async_this_iter = False
                if pending_async_flush is not None and active_meta:
                    _must_drain_async = (
                        (step_counter - int(pending_async_flush["staged_at_step"]))
                        >= int(pending_async_flush["lookahead"])
                        or (wave0_ramp_pending and step_counter >= wave0_ramp_target_step)
                    )
                    _drained_async_this_iter, _ = _drain_async_token_flush(block=_must_drain_async)
                    if _drained_async_this_iter:
                        _hb_now = time.monotonic()
                        if (_hb_now - _cb_last_hb[0]) >= 5.0:
                            _emit_cb_hb(cur_bs=len(active_meta), force=False)
                        if (_hb_now - _last_decode_ack_ts) >= 5.0:
                            _poll_ctl()
                        if any(active_done):
                            _evict_finished_slots()
                if active_meta and pending_async_flush is None and (
                    any(active_done) or just_flushed_window
                ):
                    if any(active_done):
                        _evict_finished_slots()
                _window_boundary = bool(_drained_async_this_iter or just_flushed_window)
                just_flushed_window = False
                if step_counter % base_check_every == 0:
                    if self._deadline_fn is not None:
                        if self._deadline_fn(phase=self.phase, done=n_done, total=total_expected):
                            raise SystemExit(85)
                    now_pr = time.monotonic()
                    if (now_pr - _last_preempt_poll_ts) >= 0.5:
                        _last_preempt_poll_ts = now_pr
                        from celeris.gpu_lock import GPUPreemptedError, check_gpu_preempt_request

                        _pre_req = check_gpu_preempt_request(self.device)
                        if _pre_req is not None:
                            _msg_p = (
                                f"[GPU-LOCK][PREEMPTED] Cooperative yield on {self.device}: "
                                f"requester owner={_pre_req.get('owner')} pid={_pre_req.get('requester_pid')} "
                                f"job={_pre_req.get('label')!r} requested GPU preemption."
                            )
                            print(_msg_p, file=sys.stderr, flush=True)
                            raise GPUPreemptedError(_msg_p, gpu_key=str(_pre_req.get("gpu_key") or ""), requester_info=_pre_req)
                if not active_meta:
                    if not _has_pending():
                        break
                    ooms_before = int(getattr(ctl, "oom_count", 0))
                    target_bs = _poll_ctl()
                    _refill_to_target(target_bs)
                    if active_meta:
                        _poll_ctl()
                    if not active_meta:
                        if _has_pending() and (prefill_inproc_retried or int(getattr(ctl, "oom_count", 0)) > ooms_before):
                            continue
                        break
                elif _has_pending() and step_counter > 0 and step_counter > kv_preempt_cooldown_step and (
                    _window_boundary
                    or (wave0_ramp_pending and step_counter >= wave0_ramp_target_step)
                ):
                    is_ramp_trigger = bool(wave0_ramp_pending and step_counter >= wave0_ramp_target_step)
                    can_refill_now = True if (step_hook is None or not hasattr(step_hook, "can_refill")) else bool(step_hook.can_refill())
                    if is_ramp_trigger and (can_refill_now or step_counter >= wave0_ramp_target_step + base_check_every):
                        wave0_ramp_pending = False
                    if can_refill_now:
                        if is_ramp_trigger and (not _window_boundary):
                            _evict_finished_slots()
                        target_bs = _poll_ctl()
                        if (target_bs - len(active_meta)) >= self.refill_min_free:
                            _refill_to_target(target_bs)
                            if active_meta:
                                _poll_ctl()
                            if not active_meta:
                                continue

                cur_b = len(active_meta)
                # Zero-clone immutable references: `tok_counts_gpu`, `done_gpu`, and `hit_cap_gpu` are
                # always rebound to new tensors (`+` / `|`) below, so pre-step tensors are never mutated!
                pre_step_done_gpu = done_gpu
                pre_step_cnt_gpu = tok_counts_gpu
                pre_step_cap_gpu = hit_cap_gpu
                pre_step_buf_len = len(step_tok_buf)
                pre_step_u_chunk = u_chunk_gpu
                pre_step_u_pos = u_chunk_pos
                pre_step_counter = step_counter
                step_snapshot: Any = None
                step_prepared = False
                step_in_hook = False
                had_graphs_before_step = False
                step_flushed_last_mask: list[int] | None = None
                step_staged_async = False
                step_spec_appended: list[int] | None = None
                try:
                    logits_step = self.adapter.project_logits(h[:, -1, :])
                    if self.repetition_penalty != 1.0:
                        _max_hist = max((len(g) for g in active_tokens), default=0)
                        _pending_len = len(step_tok_buf)
                        _tot_hist = _max_hist + _pending_len
                        if _tot_hist > 0:
                            _hist_t = torch.full((cur_b, _tot_hist), -1, dtype=torch.long, device=self.device)
                            for _bi, _g in enumerate(active_tokens):
                                if _g:
                                    _hist_t[_bi, : len(_g)] = torch.tensor(_g, dtype=torch.long, device=self.device)
                            for _si, (_tok_s, _app_s) in enumerate(step_tok_buf):
                                _hist_t[:, _max_hist + _si] = torch.where(_app_s, _tok_s, torch.full_like(_tok_s, -1))
                            logits_step = apply_repetition_penalty(logits_step, _hist_t, self.repetition_penalty)
                    if self.logits_processor is not None:
                        logits_step = self.logits_processor(step_counter, logits_step, active_meta)
                    u_col = _draw_uniform_col()
                    nxt = sample_next_tokens_deterministic(
                        logits_step,
                        temperature=self.temperature,
                        top_p=self.top_p,
                        top_k=self.top_k,
                        min_p=self.min_p,
                        uniforms=u_col,
                    )
                    if eos_ids_t is not None:
                        is_eos_t = (nxt.unsqueeze(-1) == eos_ids_t.unsqueeze(0)).any(dim=-1)
                    elif eos_single is not None:
                        is_eos_t = nxt == eos_single
                    else:
                        is_eos_t = torch.zeros((cur_b,), dtype=torch.bool, device=self.device)

                    was_done = done_gpu
                    just_eos = (~was_done) & is_eos_t
                    appending = (~was_done) & (~is_eos_t)
                    tok_counts_gpu = tok_counts_gpu + appending.long()
                    just_cap = appending & (tok_counts_gpu >= slot_max_toks_gpu)
                    done_gpu = was_done | just_eos | just_cap
                    hit_cap_gpu = hit_cap_gpu | just_cap
                    active_t = (~done_gpu).long()
                    step_tok_buf.append((nxt, appending))
                    if auto_mt_prefix_cache:
                        step_act_buf.append(active_t)
                    step_counter += 1

                    # Single coalesced D2H boundary per `eff_check_every` steps:
                    # - In steady-state CUDA decode (no per-step hook, no repetition_penalty, no active spec,
                    #   `eff_check_every >= 4`, not all slots guaranteed at cap), stage a non-blocking D2H DMA
                    #   into a reusable pinned CPU buffer + CUDA event and keep launching 2-4 lookahead steps
                    #   so the GPU command queue NEVER drains across window boundaries (zero-bubble flush!).
                    # - Otherwise fall back to immediate synchronous flush & eviction.
                    _eff_ce = _current_check_every()
                    _all_at_cap_now = (
                        pending_async_flush is None
                        and all(
                            (len(active_tokens[_bi]) + len(step_tok_buf)) >= active_max_toks[_bi]
                            for _bi in range(cur_b)
                        )
                    )
                    if len(step_tok_buf) >= _eff_ce or _all_at_cap_now:
                        _is_rec_spec_chk = isinstance(cache, (HybridPagedRecurrentCache, PureRecurrentStaticCache))
                        _spec_may_run = bool(
                            speculator is not None
                            and step_hook is None
                            and (
                                (cur_b == 1 and active_spec_cooldown[0] == 0)
                                if _is_rec_spec_chk
                                else ((cur_b <= 4) if self.config.perf_mode == "auto" else True)
                            )
                        )
                        _can_async_now = bool(
                            is_cuda_async_flush
                            and _eff_ce >= 4
                            and pending_async_flush is None
                            and (not _all_at_cap_now)
                            and (step_hook is None)
                            and (not auto_mt_prefix_cache)
                            and (self.repetition_penalty == 1.0)
                            and (not _spec_may_run)
                        )
                        if _can_async_now and _stage_async_token_flush(lookahead=min(4, max(2, _eff_ce // 4))):
                            step_staged_async = True
                        else:
                            step_flushed_last_mask = _flush_step_tokens()
                            just_flushed_window = True
                            if all(active_done):
                                _evict_finished_slots()
                                just_flushed_window = False
                                continue
                            _hb_now = time.monotonic()
                            if (_hb_now - _cb_last_hb[0]) >= 5.0:
                                _emit_cb_hb(cur_bs=len(active_meta), force=False)
                            if (_hb_now - _last_decode_ack_ts) >= 5.0:
                                _poll_ctl()

                    feed_id = torch.where(active_t.bool(), nxt, pad_t)

                    # Lossless Prompt-Lookup Speculative Verification:
                    # - Dense `PagedRadixCache` (`perf_mode="auto"`): `cur_b <= 4`.
                    # - Hybrid / Pure-Linear (`HybridPagedRecurrentCache` / `PureRecurrentStaticCache`):
                    #   strictly `cur_b == 1` (eliminates straggler tails) with adaptive miss-streak cooldown
                    #   (skips 16 steps after 2 consecutive 0-accept misses -> ~0% overhead on non-repetitive text),
                    #   zero-rollback commit on full accept, and exact rollback+replay on partial accept!
                    spec_handled = False
                    is_rec_spec = isinstance(cache, (HybridPagedRecurrentCache, PureRecurrentStaticCache))
                    if is_rec_spec:
                        if cur_b == 1 and active_spec_cooldown[0] > 0:
                            active_spec_cooldown[0] -= 1
                            spec_batch_ok = False
                        else:
                            spec_batch_ok = cur_b == 1
                    else:
                        spec_batch_ok = (cur_b <= 4) if self.config.perf_mode == "auto" else True
                    can_batch_spec = isinstance(cache, PagedRadixCache) and (not is_rec_spec)
                    if (
                        speculator is not None
                        and spec_batch_ok
                        and step_hook is None
                        and (can_batch_spec or cur_b == 1)
                        and any(
                            isinstance(s.aux.get("prompt_ids"), (list, tuple))
                            for s in active_meta
                        )
                    ):
                        _spec_flushed = _flush_step_tokens()
                        if _spec_flushed is not None:
                            step_flushed_last_mask = _spec_flushed
                        if all(active_done):
                            _evict_finished_slots()
                            continue
                        drafts_batch: list[list[int]] = []
                        n_draft_lim = speculator.num_draft_tokens
                        for bi, s in enumerate(active_meta):
                            pids = s.aux.get("prompt_ids")
                            if (not active_done[bi]) and isinstance(pids, (list, tuple)):
                                rem_c = max(0, active_max_toks[bi] - len(active_tokens[bi]))
                                if rem_c <= 0:
                                    drafts_batch.append([])
                                    continue
                                s_idx = active_spec_idx[bi]
                                if s_idx is None:
                                    s_idx = speculator.build_slot_index(pids)
                                    active_spec_idx[bi] = s_idx
                                s_idx.sync_generated(active_tokens[bi], len(pids))
                                drafts_batch.append(s_idx.propose(min(n_draft_lim, rem_c)))
                            else:
                                drafts_batch.append([])
                        k_max = max((len(d) for d in drafts_batch), default=0)
                        if k_max >= 1:
                            step_len_v = 1 + k_max
                            if is_rec_spec:
                                cur_kv_len, step_snapshot = self.backend.prepare_step(
                                    cache, active_t, step_len=step_len_v, bucket_b=1, need_rec_snapshot=True
                                )
                            elif isinstance(self.backend, PagedRadixBackend):
                                cur_kv_len, step_snapshot = self.backend.prepare_step(
                                    cache, active_t, step_len=step_len_v
                                )
                            elif isinstance(self.backend, StandardCacheBackend):
                                cur_kv_len, step_snapshot = self.backend.prepare_step(
                                    cache, active_t, step_len=step_len_v
                                )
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
                            rows_v: list[list[int]] = []
                            for bi in range(cur_b):
                                dr = drafts_batch[bi]
                                rows_v.append([int(feed_cpu[bi]), *dr, *([self.pad_id] * (k_max - len(dr)))])
                            verify_ids = torch.tensor(rows_v, dtype=torch.long, device=self.device)
                            pos_v = self.adapter.make_decode_position_ids(
                                cur_pos, step_len=step_len_v, rope_deltas=rope_deltas
                            )
                            cpos_v = cpos_all[cur_kv_len : cur_kv_len + step_len_v]
                            attn_mask_v = self.backend.attention_mask(cache, active_t)
                            _spec_t0 = time.perf_counter() if is_rec_spec else 0.0
                            _spec_caps_before = int(executor.stats.captures) if is_rec_spec else 0
                            if is_rec_spec:
                                def _rb_spec() -> None:
                                    self.backend.rollback_step(cache, step_snapshot)

                                _rb_spec._celeris_has_rec_snap = True  # type: ignore[attr-defined]

                                def _reprep_spec() -> None:
                                    self.backend.prepare_step(
                                        cache, active_t, step_len=step_len_v, bucket_b=1, need_rec_snapshot=False
                                    )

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
                                        inputs_embeds=self.emb_layer(verify_ids),
                                        position_ids=pos_v,
                                        past_key_values=cache,
                                        cache_position=cpos_v,
                                        attention_mask=attn_mask_v,
                                    )
                            v_logits = self.adapter.project_logits(h_v)  # [cur_b, 1 + k_max, V]
                            n_acc_list = speculator.verify_greedy_batch(
                                drafts_per_slot=drafts_batch, verify_logits=v_logits
                            )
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
                                        done_gpu[bi] = True
                                        active_done[bi] = True
                                        break
                                    active_tokens[bi].append(d_tok)
                                    step_spec_appended[bi] += 1
                                    tok_counts_gpu[bi] = tok_counts_gpu[bi] + 1
                                    kept_bi += 1
                                    if len(active_tokens[bi]) >= active_max_toks[bi]:
                                        done_gpu[bi] = True
                                        hit_cap_gpu[bi] = True
                                        active_done[bi] = True
                                        active_hit_cap[bi] = True
                                        break
                                kept_extras.append(kept_bi)
                                next_h_slices.append(h_v[bi : bi + 1, kept_bi : kept_bi + 1, :])
                                if isinstance(cache, PagedRadixCache) and (not is_rec_spec):
                                    target_lens.append(int(step_snapshot[bi]) + 1 + kept_bi)
                            if is_rec_spec:
                                kept_0 = int(kept_extras[0])
                                if kept_0 == k_max and (not active_done[0]):
                                    # Full accept: zero rollback, zero replay!
                                    h = next_h_slices[0]
                                    del h_v, v_logits
                                    active_spec_miss_streak[0] = 0
                                    active_spec_cooldown[0] = 0
                                    if active_clean_rec_len[0] >= 0:
                                        active_clean_rec_len[0] += 1 + k_max
                                    pending_last_active_for_clean = None
                                    spec_handled = True
                                elif active_done[0]:
                                    # Slot hit EOS or max_new_tokens during verified drafts -> done!
                                    h = next_h_slices[0]
                                    del h_v, v_logits
                                    if isinstance(cache, HybridPagedRecurrentCache):
                                        PagedRadixCache.rollback_to(cache, [int(step_snapshot[0][0]) + 1 + kept_0])
                                    elif isinstance(cache, PureRecurrentStaticCache):
                                        cache.seq_lens[0] = int(step_snapshot[0][0]) + 1 + kept_0
                                        cache._step_start_lens = list(cache.seq_lens)
                                    active_clean_rec_len[0] = -1
                                    pending_last_active_for_clean = None
                                    spec_handled = True
                                elif kept_0 == 0:
                                    # 0 drafts accepted: exact rollback + fall through to Full CUDA Graph 1-tok step!
                                    self.backend.rollback_step(cache, step_snapshot)
                                    step_prepared = False
                                    del h_v, v_logits
                                    active_spec_miss_streak[0] += 1
                                    if active_spec_miss_streak[0] >= 2:
                                        active_spec_cooldown[0] = 16
                                    spec_handled = False
                                else:
                                    # Partial accept (`1 <= kept_0 < k_max`): exact rollback + short `1 + kept_0` replay!
                                    self.backend.rollback_step(cache, step_snapshot)
                                    del h_v, v_logits
                                    if kept_0 >= 2:
                                        active_spec_miss_streak[0] = 0
                                    step_len_e = 1 + kept_0
                                    cur_kv_e, step_snapshot = self.backend.prepare_step(
                                        cache, active_t, step_len=step_len_e, bucket_b=1, need_rec_snapshot=True
                                    )
                                    pos_e = self.adapter.make_decode_position_ids(
                                        cur_pos, step_len=step_len_e, rope_deltas=rope_deltas
                                    )
                                    cpos_e = cpos_all[cur_kv_e : cur_kv_e + step_len_e]

                                    def _rb_spec_e() -> None:
                                        self.backend.rollback_step(cache, step_snapshot)

                                    _rb_spec_e._celeris_has_rec_snap = True  # type: ignore[attr-defined]

                                    def _reprep_spec_e() -> None:
                                        self.backend.prepare_step(
                                            cache, active_t, step_len=step_len_e, bucket_b=1, need_rec_snapshot=False
                                        )

                                    h_e, cache = executor.execute_spec_verify(
                                        feed_ids=verify_ids[:, :step_len_e],
                                        position_ids=pos_e,
                                        past_key_values=cache,
                                        cache_position=cpos_e,
                                        attention_mask=self.backend.attention_mask(cache, active_t),
                                        rollback_fn=_rb_spec_e,
                                        prepare_replay_fn=_reprep_spec_e,
                                    )
                                    h = h_e[:, kept_0 : kept_0 + 1, :]
                                    del h_e
                                    if active_clean_rec_len[0] >= 0:
                                        active_clean_rec_len[0] += step_len_e
                                    pending_last_active_for_clean = None
                                    spec_handled = True
                                # Self-timing profitability guard: only measure pure graph-replay steps
                                # (never charge one-time CUDA Graph capture time into steady-state sec/tok!).
                                _did_capture_spec = int(executor.stats.captures) > _spec_caps_before
                                if not _did_capture_spec:
                                    spec_timing_steps += 1
                                    spec_timing_t += time.perf_counter() - _spec_t0
                                    spec_timing_toks += (1 + kept_0) if spec_handled else 0
                                    if (
                                        spec_timing_steps >= 8
                                        and graph_b1_steps >= 4
                                        and active_spec_cooldown[0] == 0
                                    ):
                                        g_spt = graph_b1_t / float(graph_b1_steps)
                                        s_spt = spec_timing_t / float(max(1, spec_timing_toks))
                                        if s_spt > g_spt * 1.05:
                                            active_spec_cooldown[0] = 64
                                            spec_timing_t = 0.0
                                            spec_timing_toks = 0
                                            spec_timing_steps = 0
                            else:
                                if isinstance(cache, PagedRadixCache):
                                    cache.rollback_to(target_lens)
                                elif isinstance(self.backend, StandardCacheBackend):
                                    self.backend.trim_to_len(cache, cur_kv_len + 1 + kept_extras[0])
                                h = torch.cat(next_h_slices, dim=0)
                                del h_v, v_logits
                                spec_handled = True

                            if spec_handled:
                                step_snapshot = None
                                total_gen_tokens += sum(int(x) for x in kept_extras if x > 0)
                                adv_t = torch.tensor(
                                    [(1 + kept_extras[bi]) if act_list[bi] else 0 for bi in range(cur_b)],
                                    dtype=torch.long,
                                    device=self.device,
                                )
                                cur_pos = cur_pos + adv_t
                                tail_real_lens = tail_real_lens + adv_t
                                if not paged_cpu_peak_kv:
                                    cur_kv_mean = self.backend.mean_kv_per_head(cache, tail_real_lens)
                                    peak_kv = torch.where(active_t.bool(), torch.maximum(peak_kv, cur_kv_mean), peak_kv)
                                    peak_kv_dirty = True
                                if all(active_done):
                                    _evict_finished_slots()
                                    continue

                    if not spec_handled:
                        if isinstance(self.backend, (HybridPagedRecurrentBackend, PureRecurrentStaticBackend)):
                            bucket_b = executor.resolve_bucket_for(cur_b, cache=cache)
                            need_rec_snap = executor.needs_rec_snapshot(
                                cur_b=cur_b, cache=cache, bucket_b=bucket_b
                            )
                            active_for_prep: Any = active_t if need_rec_snap else [not d for d in active_done]
                            cur_kv_len, step_snapshot = self.backend.prepare_step(
                                cache,
                                active_for_prep,
                                step_len=1,
                                bucket_b=bucket_b,
                                need_rec_snapshot=need_rec_snap,
                            )
                            _step_state_bucket_b = int(getattr(cache, "_step_bucket_b", bucket_b) or bucket_b)
                        elif isinstance(self.backend, PagedRadixBackend):
                            bucket_b = executor.resolve_bucket_for(cur_b, cache=cache)
                            need_rec_snap = executor.needs_rec_snapshot(
                                cur_b=cur_b, cache=cache, bucket_b=bucket_b
                            )
                            active_for_prep = active_t if need_rec_snap else [not d for d in active_done]
                            cur_kv_len, step_snapshot = self.backend.prepare_step(
                                cache, active_for_prep, step_len=1, bucket_b=bucket_b
                            )
                            _step_state_bucket_b = int(getattr(cache, "_step_bucket_b", bucket_b) or bucket_b)
                        elif isinstance(self.backend, StandardCacheBackend):
                            need_rec_snap = executor.needs_rec_snapshot(cur_b=cur_b, cache=cache)
                            cur_kv_len, step_snapshot = self.backend.prepare_step(
                                cache, active_t, need_rec_snapshot=need_rec_snap
                            )
                            _step_state_bucket_b = None
                        else:
                            need_rec_snap = executor.needs_rec_snapshot(cur_b=cur_b, cache=cache)
                            cur_kv_len, step_snapshot = self.backend.prepare_step(cache, active_t)
                            _step_state_bucket_b = None
                        step_prepared = True
                        if cur_kv_len >= int(cpos_all.shape[0]):
                            cpos_all = torch.arange(
                                cur_kv_len + self.max_new_tokens + 2048, dtype=torch.long, device=self.device
                            )
                        cpos_step = cpos_all[cur_kv_len : cur_kv_len + 1]

                        if step_hook is not None and hasattr(step_hook, "on_before_step"):
                            step_hook.on_before_step(cur_pos)
                        attn_mask = self.backend.attention_mask(cache, active_t)
                        pos_step = self.adapter.make_decode_position_ids(
                            cur_pos, step_len=1, rope_deltas=rope_deltas
                        )

                        _step_state_cur_b = cur_b
                        _step_state_active_t = active_t
                        _has_rec_snap_step = bool(
                            need_rec_snap
                            and (
                                (
                                    isinstance(cache, (HybridPagedRecurrentCache, PureRecurrentStaticCache))
                                    and isinstance(step_snapshot, tuple)
                                    and len(step_snapshot) == 2
                                    and bool(step_snapshot[1])
                                )
                                or (
                                    isinstance(step_snapshot, tuple)
                                    and len(step_snapshot) >= 4
                                    and bool(step_snapshot[3])
                                )
                            )
                        )
                        _snap_cpu_b = 0
                        if _has_rec_snap_step and hasattr(cache, "would_snapshot_spill_cpu"):
                            try:
                                _is_cpu_s, _sb_s = cache.would_snapshot_spill_cpu(cur_b)
                                if _is_cpu_s:
                                    _snap_cpu_b = int(_sb_s)
                            except Exception:
                                _snap_cpu_b = 0
                        had_graphs_before_step = bool(getattr(executor, "_graphs", None))

                        _gb1_t0 = time.perf_counter() if (cur_b == 1 and is_rec_spec and graph_b1_steps < 16) else 0.0
                        # Deterministic lexical RAII: `StepSnapshotLease` guarantees snapshot tensors &
                        # Arena transient reservations are ALWAYS released on normal return, OOM, or error!
                        with StepSnapshotLease(
                            restore_fn=lambda sn: self.backend.rollback_step(cache, sn),
                            snapshot=step_snapshot,
                            has_rec_snap=_has_rec_snap_step,
                            cpu_bytes=_snap_cpu_b,
                        ) as step_lease:
                            _step_state_snapshot = step_snapshot
                            _rb_step._celeris_has_rec_snap = _has_rec_snap_step  # type: ignore[attr-defined]
                            try:
                                h, cache = executor.execute_step(
                                    feed_ids=feed_id[:, None],
                                    position_ids=pos_step,
                                    past_key_values=cache,
                                    cache_position=cpos_step,
                                    attention_mask=attn_mask,
                                    cache_version=int(getattr(cache, "version", 0)),
                                    rollback_fn=step_lease.rollback,
                                    prepare_replay_fn=_reprep_step,
                                )
                            except Exception:
                                raise
                            else:
                                step_snapshot = None
                            finally:
                                _step_state_snapshot = None
                                _rb_step._celeris_has_rec_snap = False  # type: ignore[attr-defined]
                        if _gb1_t0 > 0.0 and step_counter > 2:
                            graph_b1_t += time.perf_counter() - _gb1_t0
                            graph_b1_steps += 1
                        if auto_mt_prefix_cache:
                            if step_tok_buf:
                                step_tok_buf_fwd_ran = len(step_tok_buf)
                            elif pending_last_active_for_clean is not None:
                                for bi, a_v in enumerate(pending_last_active_for_clean):
                                    if bi < len(active_clean_rec_len) and active_clean_rec_len[bi] >= 0:
                                        if a_v:
                                            active_clean_rec_len[bi] += 1
                                        else:
                                            active_clean_rec_len[bi] = -1
                                pending_last_active_for_clean = None
                        if not notified_resident_active:
                            notified_resident_active = True
                            try:
                                from velarun.pipeline.resident import notify_resident_compute_active as _vr_notify_active

                                _vr_notify_active()
                            except Exception:
                                pass
                        cur_pos = cur_pos + active_t
                        tail_real_lens = tail_real_lens + active_t
                        if not paged_cpu_peak_kv:
                            cur_kv_mean = self.backend.mean_kv_per_head(cache, tail_real_lens)
                            peak_kv = torch.where(active_t.bool(), torch.maximum(peak_kv, cur_kv_mean), peak_kv)
                        if step_hook is not None and hasattr(step_hook, "on_after_step"):
                            step_in_hook = True
                            cache, tail_real_lens = step_hook.on_after_step(
                                cache=cache, active_t=active_t, cur_pos=cur_pos, tail_real_lens=tail_real_lens
                            )
                            if isinstance(cache, PagedRadixCache):
                                cache._bt_version += 1
                            self.backend.bind(cache)
                            step_in_hook = False
                except Exception as exc:
                    if step_hook is not None and hasattr(step_hook, "on_step_abort"):
                        step_hook.on_step_abort()
                    is_kv_pool_exhausted = isinstance(exc, KVBlockPoolExhaustedError) or (
                        "KVBlockPool exhausted" in str(exc)
                    )
                    if is_kv_pool_exhausted and (not step_prepared) and (not step_in_hook) and len(active_meta) > 1:
                        # vLLM-style soft preemption on fixed KVBlockPool exhaustion: `prepare_step()` is
                        # atomic and `forward()` has not mutated recurrent/conv states, so `backend.shrink()`
                        # works identically for both dense `PagedRadixBackend` and `HybridPagedRecurrentBackend`
                        # without penalizing `batch_ctl` as a CUDA VRAM OOM!
                        step_counter = pre_step_counter
                        done_gpu = pre_step_done_gpu
                        tok_counts_gpu = pre_step_cnt_gpu
                        hit_cap_gpu = pre_step_cap_gpu
                        if step_spec_appended is not None:
                            for bi, n_sp in enumerate(step_spec_appended):
                                if n_sp > 0 and len(active_tokens[bi]) >= n_sp:
                                    del active_tokens[bi][-n_sp:]
                        if step_staged_async and pending_async_flush is not None:
                            _, _staged_mask = _drain_async_token_flush(block=True)
                            if _staged_mask is not None:
                                step_flushed_last_mask = _staged_mask
                        if step_flushed_last_mask is not None:
                            for bi, did_app in enumerate(step_flushed_last_mask):
                                if did_app and active_tokens[bi]:
                                    active_tokens[bi].pop()
                            active_done[:] = [bool(x) for x in pre_step_done_gpu.cpu().tolist()]
                            active_hit_cap[:] = [bool(x) for x in pre_step_cap_gpu.cpu().tolist()]
                        if len(step_tok_buf) > pre_step_buf_len:
                            del step_tok_buf[pre_step_buf_len:]
                        if len(step_act_buf) > pre_step_buf_len:
                            del step_act_buf[pre_step_buf_len:]
                        step_tok_buf_fwd_ran = min(step_tok_buf_fwd_ran, len(step_tok_buf))
                        pending_last_active_for_clean = None
                        u_chunk_pos = pre_step_u_pos if (u_chunk_gpu is pre_step_u_chunk) else 0
                        _flush_step_tokens()
                        unfinished_idx = [bi for bi, is_d in enumerate(active_done) if not is_d]
                        if len(unfinished_idx) > 1:
                            target_keep = max(1, len(unfinished_idx) - max(1, len(unfinished_idx) // 4))
                            _tighten_token_budget(_active_tokens_total([]), factor=0.90)
                            if _try_soft_preempt(target_keep, reason_tag=":kvpool", clear_vram=False):
                                kv_preempt_cooldown_step = step_counter
                                continue
                        elif any(active_done):
                            _evict_finished_slots()
                            kv_preempt_cooldown_step = step_counter
                            continue
                        raise
                    is_oom = is_cuda_oom(exc)
                    if is_oom:
                        _tighten_token_budget(_active_tokens_total([]), factor=0.80)
                    allow_b1_retry = bool(is_oom and had_graphs_before_step and len(active_meta) <= 1 and b1_graph_retried_step != pre_step_counter)
                    try:
                        fb = ctl.handle_batch_oom(
                            n_done,
                            exc=exc,
                            torch_mod=torch,
                            phase=self.phase,
                            active_batch_size=len(active_meta),
                            allow_min_bs_retry=allow_b1_retry,
                        )
                    except TypeError:
                        fb = ctl.handle_batch_oom(
                            n_done, exc=exc, torch_mod=torch, phase=self.phase, active_batch_size=len(active_meta)
                        )
                    if fb is None and allow_b1_retry:
                        b1_graph_retried_step = pre_step_counter
                        fb = 1
                    elif fb is not None and allow_b1_retry:
                        b1_graph_retried_step = pre_step_counter
                    if fb is not None:
                        _has_rec_snap = (
                            (isinstance(step_snapshot, tuple) and len(step_snapshot) >= 4 and bool(step_snapshot[3]))
                            or (
                                isinstance(cache, (HybridPagedRecurrentCache, PureRecurrentStaticCache))
                                and isinstance(step_snapshot, tuple)
                                and len(step_snapshot) == 2
                                and bool(step_snapshot[1])
                            )
                        )
                        if step_in_hook or (has_recurrent_layers(cache) and not _has_rec_snap):
                            _reset_active_state_for_oom()
                            continue
                        step_counter = pre_step_counter
                        done_gpu = pre_step_done_gpu
                        tok_counts_gpu = pre_step_cnt_gpu
                        hit_cap_gpu = pre_step_cap_gpu
                        if step_spec_appended is not None:
                            for bi, n_sp in enumerate(step_spec_appended):
                                if n_sp > 0 and len(active_tokens[bi]) >= n_sp:
                                    del active_tokens[bi][-n_sp:]
                        if step_staged_async and pending_async_flush is not None:
                            _, _staged_mask = _drain_async_token_flush(block=True)
                            if _staged_mask is not None:
                                step_flushed_last_mask = _staged_mask
                        if step_flushed_last_mask is not None:
                            for bi, did_app in enumerate(step_flushed_last_mask):
                                if did_app and active_tokens[bi]:
                                    active_tokens[bi].pop()
                            active_done[:] = [bool(x) for x in pre_step_done_gpu.cpu().tolist()]
                            active_hit_cap[:] = [bool(x) for x in pre_step_cap_gpu.cpu().tolist()]
                        if len(step_tok_buf) > pre_step_buf_len:
                            del step_tok_buf[pre_step_buf_len:]
                        if len(step_act_buf) > pre_step_buf_len:
                            del step_act_buf[pre_step_buf_len:]
                        step_tok_buf_fwd_ran = min(step_tok_buf_fwd_ran, len(step_tok_buf))
                        pending_last_active_for_clean = None
                        u_chunk_pos = pre_step_u_pos if (u_chunk_gpu is pre_step_u_chunk) else 0
                        if cache is not None and step_prepared:
                            self.backend.rollback_step(cache, step_snapshot)
                        step_snapshot = None
                        _step_state_snapshot = None
                        _rb_step._celeris_has_rec_snap = False  # type: ignore[attr-defined]
                        _flush_step_tokens()
                        unfinished_idx = [bi for bi, is_d in enumerate(active_done) if not is_d]
                        target_keep = min(int(fb), len(unfinished_idx) - 1) if len(unfinished_idx) > 1 else 0
                        if cache is not None and target_keep >= 1:
                            try:
                                if _try_soft_preempt(target_keep, reason_tag="", clear_vram=True):
                                    continue
                            except Exception:
                                pass
                        _reset_active_state_for_oom()
                        continue
                    raise
            ctl.poll_batch(n_done, phase=self.phase)
            _drain_finish_worker(rethrow=True)
        finally:
            if _hard_cap_scoped_unwind and (_applied_hard_cap or self._hard_max_slots > 0 or self._is_fixed_pool):
                _sync_hard_max_to_ctl(0, is_fixed=False)
            _drain_finish_worker(rethrow=False)
            est = executor.stats
            d_captures = max(0, int(est.captures) - _start_captures)
            d_replays = max(0, int(est.graph_replays) - _start_replays)
            d_eager = max(0, int(est.eager_steps) - _start_eager)
            d_padded = max(0, int(est.bucket_padded_steps) - _start_padded)
            d_parity_ok = max(0, int(est.parity_checks_passed) - _start_parity_ok)
            d_parity_fail = max(0, int(est.parity_checks_failed) - _start_parity_fail)
            run_stats: dict[str, Any] = {
                "requested_mode": est.requested_mode,
                "active_mode": est.active_mode,
                "captures": d_captures,
                "graph_replays": d_replays,
                "eager_steps": d_eager,
                "bucket_padded_steps": d_padded,
                "piecewise_compiled_modules": int(est.piecewise_compiled_modules),
                "liger_fused_modules": int(est.liger_fused_modules),
                "parity_checks_passed": int(est.parity_checks_passed),
                "parity_checks_failed": int(est.parity_checks_failed),
                "math_sdpa_fallback": bool(est.math_sdpa_fallback),
                "downgrades": list(est.downgrades),
                "soft_preempts": int(self.soft_preempt_count),
                "watermark_pauses": int(self.watermark_pause_count),
                "token_budget_pauses": int(self.token_budget_pause_count),
                "token_budget_adjustments": int(self.token_budget_adjustments),
                "max_active_tokens": int(self.max_active_tokens),
                "recurrent_state_bytes_per_slot": int(self._rec_bytes_per_slot),
                "recurrent_equiv_tokens_per_slot": int(self._rec_equiv_tokens),
                "spec_draft_steps": int(speculator.stats.draft_steps) if speculator is not None else 0,
                "spec_accepted_tokens": int(speculator.stats.draft_tokens_accepted) if speculator is not None else 0,
                "missing_fast_kernels": list(insp.missing_fast_kernels),
                "alerts": list(self.alerts_emitted),
                "async_flushes": int(async_flush_count),
            }
            if isinstance(self.backend, PagedRadixBackend):
                radix = getattr(self.backend, "radix_tree", None)
                if radix is not None:
                    hits_now = int(
                        getattr(radix, "hits", getattr(radix, "prefix_hits", 0)) or 0
                    )
                    lookups_now = int(getattr(radix, "prefix_lookups", 0) or 0)
                    if lookups_now == 0 and (hits_now > 0 or hasattr(radix, "misses")):
                        lookups_now = hits_now + int(getattr(radix, "misses", 0) or 0)
                    run_stats["radix_prefix_hits"] = max(0, hits_now - _start_radix_hits)
                    run_stats["radix_prefix_lookups"] = max(0, lookups_now - _start_radix_lookups)
            self.last_run_stats = run_stats
            try:
                from velarun.profiler import autoprof as _vr_prof  # type: ignore[import-not-found]

                prof_stats = dict(run_stats)
                prof_stats["parity_checks_passed"] = d_parity_ok
                prof_stats["parity_checks_failed"] = d_parity_fail
                _vr_prof.record_metric("celeris", prof_stats)
            except Exception:
                pass
            if async_pipe is not None:
                async_pipe.close()
            if self._keep_executor_open:
                if isinstance(cache, (HybridPagedRecurrentCache, PureRecurrentStaticCache)):
                    cache.reset_empty(shrink_if_low_vram=True)
                    self.last_cache = cache
                elif isinstance(cache, PagedRadixCache):
                    cache.reset_empty()
                    self.last_cache = cache
                else:
                    self.last_cache = None
                # Prevent cross-arm VRAM ratcheting on tight GPUs when reusing one Celeris engine
                # across sequential custom-prefill calls (`allow_grow=True`): flush cached allocator
                # blocks and release idle graph pools only when driver free VRAM is genuinely low.
                if (
                    (not self._is_fixed_pool)
                    and getattr(self.device, "type", str(self.device)).lower().startswith("cuda")
                    and torch.cuda.is_available()
                ):
                    try:
                        free_e, tot_e = torch.cuda.mem_get_info(self.device)
                        if free_e < max(1024 * 1024 * 1024, int(tot_e * 0.15)):
                            torch.cuda.empty_cache()
                            free_e2, _ = torch.cuda.mem_get_info(self.device)
                            if (
                                free_e2 < max(768 * 1024 * 1024, int(tot_e * 0.12))
                                and bool(getattr(executor, "_graphs", None))
                            ):
                                executor.invalidate()
                                torch.cuda.empty_cache()
                    except Exception:
                        pass
            else:
                if isinstance(cache, (PagedRadixCache, PureRecurrentStaticCache)):
                    cache.release_all()
                self.last_cache = None
                if not reused_executor:
                    executor.close()
                self.backend.clear()
            self._initial_cache = None
            cache = None
            pending_async_flush = None
            _pin_flush_buf = None
            _flush_event = None
        return finished
