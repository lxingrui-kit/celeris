"""HF `ALL_ATTENTION_FUNCTIONS` paged-attention dispatch and registration."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from celeris.sdpa_ops import sdpa_gqa_safe, tiled_zero_copy_gqa_causal
from celeris.triton_paged_attn import (
    FlashInferBatchedPagedRunner,
    flashinfer_available,
    pytorch_paged_gqa_decode,
    triton_paged_gqa_decode,
)

if TYPE_CHECKING:
    from celeris.paged.radix_cache import PagedRadixCache


def _sdpa_gqa(q: Any, k: Any, v: Any, *, attn_mask: Any | None, scale: float | None, is_causal: bool) -> Any:
    return sdpa_gqa_safe(q, k, v, is_causal=is_causal, attn_mask=attn_mask, scale=scale)


def _celeris_paged_attention_forward(
    module: Any,
    query: Any,
    key: Any,
    value: Any,
    attention_mask: Any | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    is_causal: bool | None = None,
    **kwargs: Any,
) -> tuple[Any, None]:
    """HF `ALL_ATTENTION_FUNCTIONS` kernel over `PagedRadixCache`:
    CUDA decode (`q_len==1`): Batched FlashInfer CSR -> Batched Triton Paged-GQA -> exact GQA SDPA.
    """
    import torch  # type: ignore[import-not-found]

    cache: PagedRadixCache | None = getattr(module, "_celeris_paged_cache", None)
    backend_ref = getattr(module, "_celeris_paged_backend", None)
    layer_idx = getattr(module, "layer_idx", None)
    n_real = len(cache.block_tables) if cache is not None else 0
    bsz_q = int(query.shape[0])
    pool_idx = (
        cache.pool_layer_index(int(layer_idx))
        if (cache is not None and layer_idx is not None)
        else -1
    )
    # Accept both exact `bsz_q == n_real` AND bucket-padded `bsz_q == cache._step_bucket_b >= n_real`!
    # Also verify `key.shape[-2] == query.shape[-2]` because `_PagedRadixLayer.update` returns raw
    # `(key_states, value_states)` untouched whereas any standalone `DynamicCache` concatenates past KV.
    if (
        cache is None
        or getattr(backend_ref, "_hooks_suspended", False)
        or layer_idx is None
        or pool_idx < 0
        or pool_idx >= cache.pool.n_layers
        or int(key.shape[-2]) != int(query.shape[-2])
        or not (bsz_q == n_real or (cache._step_preallocated and bsz_q == cache._step_bucket_b))
    ):
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS  # type: ignore[import-not-found]

        orig = getattr(module, "_celeris_orig_attn_impl", None) or "sdpa"
        if orig == "celeris_paged":
            orig = "sdpa"
        fb = ALL_ATTENTION_FUNCTIONS.get(orig) or ALL_ATTENTION_FUNCTIONS.get("sdpa")
        return fb(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, is_causal=is_causal, **kwargs)

    bsz, _h_q, q_len, d_h = query.shape
    scale = float(scaling) if scaling is not None else (d_h ** -0.5)

    # Extract per-layer sliding window (Gemma2/Gemma3/OLMo3/Mistral-SWA) so SWA layers never
    # attend past `[seq_len - sliding_window, seq_len)` while full_attention layers keep `None`.
    sw_val: Any = getattr(module, "sliding_window", None)
    if sw_val is None:
        cfg_m = getattr(module, "config", None)
        if cfg_m is not None:
            lt_m = getattr(cfg_m, "layer_types", None)
            if isinstance(lt_m, (list, tuple)) and layer_idx is not None and int(layer_idx) < len(lt_m):
                if "sliding" in str(lt_m[int(layer_idx)]).lower():
                    sw_val = getattr(cfg_m, "sliding_window", None)
            elif getattr(module, "is_sliding", False):
                sw_val = getattr(cfg_m, "sliding_window", None)
            elif lt_m is None:
                sw_val = getattr(cfg_m, "sliding_window", None)
    sw_i: int | None = int(sw_val) if (sw_val is not None and int(sw_val) > 0) else None

    # 0. Native faithful decode-time AttentionIntervention hook (PASTA / SpotLight / ACT)
    attn_interv = getattr(backend_ref, "_attn_intervention", None) if backend_ref is not None else None
    if attn_interv is not None and layer_idx is not None and attn_interv.applies_to(int(layer_idx)):
        from celeris.attn_intervention import run_intervened_paged_attention

        active_items = getattr(backend_ref, "_active_items_ref", ()) if backend_ref is not None else ()
        out_iv = run_intervened_paged_attention(
            intervention=attn_interv,
            cache=cache,
            pool_idx=pool_idx,
            layer_idx=int(layer_idx),
            query=query,
            scale=scale,
            sliding_window=sw_i,
            n_real=n_real,
            active_items=active_items,
        )
        return out_iv, None

    # 1. Batched Zero-Copy CUDA Decode Fast Paths (1 kernel for entire batch B_pad, ZERO gather copy!)
    if q_len == 1 and query.is_cuda and cache._step_preallocated and not getattr(cache, "_force_reference_sdpa", False):
        k_p = cache.pool.k_pool[pool_idx]
        v_p = cache.pool.v_pool[pool_idx]
        # 1a. True Batched FlashInfer CSR wrapper (skipped in Full CUDA Graph mode via `_skip_flashinfer=True`).
        if (
            not getattr(cache, "_skip_flashinfer", False)
            and flashinfer_available()
            and cache.kv_indptr_gpu is not None
        ):
            runner = getattr(backend_ref, "_fi_runner", None) if backend_ref is not None else cache._fi_runner
            if runner is None:
                runner = FlashInferBatchedPagedRunner(query.device)
                if backend_ref is not None:
                    backend_ref._fi_runner = runner
                else:
                    cache._fi_runner = runner
            fi_out = runner.decode(
                query,
                k_p,
                v_p,
                kv_indptr=cache.kv_indptr_gpu,
                kv_indices=cache.kv_indices_gpu,
                kv_last_page_len=cache.kv_last_page_len_gpu,
                plan_sig=cache._fi_plan_sig,
                scale=scale,
                sliding_window=sw_i,
            )
            if fi_out is not None:
                return fi_out, None
        # 1b. True Batched Triton Paged-GQA Decode Kernel (1 kernel, zero copy, CUDA Graph capturable!)
        eff_sl_gpu = cache.layer_seq_lens_gpu[pool_idx] if cache.layer_seq_lens_gpu is not None else cache.seq_lens_gpu
        if cache.block_table_gpu is not None and eff_sl_gpu is not None:
            tr_out = triton_paged_gqa_decode(
                query,
                k_p,
                v_p,
                cache.block_table_gpu,
                eff_sl_gpu,
                scale=scale,
                sliding_window=sw_i,
            )
            if tr_out is not None:
                return tr_out, None
            # 1c. Pure-PyTorch GPU-indirect Batched Paged-GQA SDPA (zero CPU copies, 100% CUDA Graph safe!)
            return (
                pytorch_paged_gqa_decode(
                    query,
                    k_p,
                    v_p,
                    cache.block_table_gpu,
                    eff_sl_gpu,
                    scale=scale,
                    sliding_window=sw_i,
                ),
                None,
            )

    # 1d. CUDA Graph-safe Multi-Token Paged-GQA Verify / Warm-Suffix Fast Path:
    #     - `2 <= q_len <= 8` (speculative decode verify for any B)
    #     - `2 <= q_len <= 16` when `bsz >= 4` (batched warm radix-hit suffix prefill; with block_size=16,
    #       100%-cached prompts always leave `1 <= rem_len <= 16` suffix tokens — zero-copy Triton avoids
    #       `bsz` per-slot `gather_slot_kv` + `torch.tensor` H2D copies per layer!).
    eff_sl_gpu_v = cache.layer_seq_lens_gpu[pool_idx] if cache.layer_seq_lens_gpu is not None else cache.seq_lens_gpu
    if (
        (1 < q_len <= 8 or (1 < q_len <= 16 and bsz >= 4))
        and query.is_cuda
        and cache._step_preallocated
        and cache.block_table_gpu is not None
        and eff_sl_gpu_v is not None
        and not getattr(cache, "_force_reference_sdpa", False)
    ):
        k_p = cache.pool.k_pool[pool_idx]
        v_p = cache.pool.v_pool[pool_idx]
        q_outs: list[Any] = []
        tr_all_ok = True
        for j_q in range(q_len):
            q_j = query[:, :, j_q : j_q + 1, :]
            off_j = q_len - 1 - j_q
            sl_j = (eff_sl_gpu_v - off_j).clamp_min(1) if off_j > 0 else eff_sl_gpu_v
            o_j = triton_paged_gqa_decode(
                q_j,
                k_p,
                v_p,
                cache.block_table_gpu,
                sl_j,
                scale=scale,
                sliding_window=sw_i,
            )
            if o_j is None:
                tr_all_ok = False
                break
            q_outs.append(o_j)
        if tr_all_ok and len(q_outs) == q_len:
            return torch.cat(q_outs, dim=1), None

    # 2. Exact heterogeneous-length GQA SDPA (CPU / multi-token verify / chunked prefill / SWA fallback)
    outs = []
    for bi in range(bsz):
        if bi < n_real:
            seq_l = cache.slot_layer_seq_len(pool_idx, bi)
            k_bi, v_bi = cache.pool.gather_slot_kv(
                pool_idx, cache.block_tables[bi], seq_l, out_dtype=query.dtype
            )
        else:
            seq_l = 1
            k_bi, v_bi = cache.pool.gather_slot_kv(
                pool_idx, [cache.pool.dummy_block_id], 1, out_dtype=query.dtype
            )
        q_bi = query[bi : bi + 1]
        if q_len == 1 or seq_l <= 1 or seq_l < q_len:
            if sw_i is not None and seq_l > sw_i:
                k_bi = k_bi[:, :, seq_l - sw_i :, :]
                v_bi = v_bi[:, :, seq_l - sw_i :, :]
            o_bi = _sdpa_gqa(q_bi, k_bi, v_bi, attn_mask=None, scale=scale, is_causal=False)
        elif q_len == seq_l and (sw_i is None or seq_l <= sw_i):
            o_bi = _sdpa_gqa(q_bi, k_bi, v_bi, attn_mask=None, scale=scale, is_causal=True)
        elif q_len <= 128 and q_bi.is_cuda:
            q_pos_1d = torch.arange(seq_l - q_len, seq_l, dtype=torch.long, device=query.device)
            o_bi = tiled_zero_copy_gqa_causal(
                q_bi, k_bi, v_bi, q_pos_1d, scale=scale, sliding_window=sw_i
            )
        else:
            q_pos = torch.arange(seq_l - q_len, seq_l, device=query.device)[:, None]
            k_pos = torch.arange(seq_l, device=query.device)[None, :]
            cmask = k_pos <= q_pos
            if sw_i is not None:
                cmask = cmask & (k_pos > (q_pos - sw_i))
            o_bi = _sdpa_gqa(q_bi, k_bi, v_bi, attn_mask=cmask, scale=scale, is_causal=False)
        outs.append(o_bi)
    out_t = torch.cat(outs, dim=0).transpose(1, 2).contiguous()  # [B, q_len, H_q, D]
    return out_t, None


def _celeris_paged_mask_interface(*args: Any, **kwargs: Any) -> Any:
    """Mask builder for `_attn_implementation='celeris_paged'`:
    - Fast-paths unmasked `PagedRadixCache` steps (decode or batched suffix prefill) to `None` since
      `_celeris_paged_attention_forward` computes exact per-slot causal/SWA bounds directly from `seq_lens`.
    - Delegates `DynamicCache` / masked fallback prefill to HF's native `sdpa` mask builder.
    """
    if kwargs.get("attention_mask") is None:
        if kwargs.get("q_length") == 1:
            return None
        pkv = kwargs.get("past_key_values")
        if pkv is not None and hasattr(pkv, "block_tables") and hasattr(pkv, "pool"):
            return None
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS  # type: ignore[import-not-found]

    sdpa_fn = ALL_MASK_ATTENTION_FUNCTIONS.get("sdpa")
    if sdpa_fn is None:
        return None
    return sdpa_fn(*args, **kwargs)


def register_paged_attention() -> bool:
    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS  # type: ignore[import-not-found]

        if "celeris_paged" not in ALL_ATTENTION_FUNCTIONS:
            ALL_ATTENTION_FUNCTIONS.register("celeris_paged", _celeris_paged_attention_forward)
        try:
            from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS  # type: ignore[import-not-found]

            if "celeris_paged" not in ALL_MASK_ATTENTION_FUNCTIONS and "sdpa" in ALL_MASK_ATTENTION_FUNCTIONS:
                ALL_MASK_ATTENTION_FUNCTIONS.register("celeris_paged", _celeris_paged_mask_interface)
        except Exception:
            pass
        return True
    except Exception:
        return False


def unregister_paged_attention() -> bool:
    """Remove `'celeris_paged'` from HF attention and mask registries cleanly."""
    removed = False
    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS  # type: ignore[import-not-found]

        if "celeris_paged" in ALL_ATTENTION_FUNCTIONS:
            ALL_ATTENTION_FUNCTIONS.pop("celeris_paged", None)
            removed = True
    except Exception:
        pass
    try:
        from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS  # type: ignore[import-not-found]

        if "celeris_paged" in ALL_MASK_ATTENTION_FUNCTIONS:
            ALL_MASK_ATTENTION_FUNCTIONS.pop("celeris_paged", None)
            removed = True
    except Exception:
        pass
    return removed


__all__ = [
    "_celeris_paged_attention_forward",
    "_celeris_paged_mask_interface",
    "_sdpa_gqa",
    "register_paged_attention",
    "unregister_paged_attention",
]
