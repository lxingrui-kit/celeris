"""Paged KV/Recurrent pool package (`celeris.paged`)."""
from __future__ import annotations

from celeris.paged.attention import (
    _celeris_paged_attention_forward,
    _celeris_paged_mask_interface,
    _sdpa_gqa,
    register_paged_attention,
    unregister_paged_attention,
)
from celeris.paged.block_pool import (
    BatchedCacheSlice,
    BlockKey,
    KVBlockPool,
    KVBlockPoolExhaustedError,
    PrefixToken,
    RadixPrefixTree,
    _RadixNode,
    hash_media_tensor,
    make_multimodal_prefix_key,
    resolve_kv_dtype,
)
from celeris.paged.hybrid_cache import (
    HybridPagedRecurrentBackend,
    HybridPagedRecurrentCache,
)
from celeris.paged.pure_recurrent_cache import (
    PureRecurrentStaticBackend,
    PureRecurrentStaticCache,
    _LayerStateListProxy,
    _ListStyleSrcLayerShim,
    _make_pure_recurrent_static_cache,
)
from celeris.paged.radix_cache import (
    PagedRadixBackend,
    PagedRadixCache,
    _PagedRadixLayer,
)
from celeris.paged.recurrent_pool import (
    BatchedExtractedCache,
    RecurrentPoolMixin,
    RecurrentStateSnapshot,
    _DummyEmptyCacheLayer,
    _HybridParallelLayer,
    _HybridStaticRecurrentLayer,
    clone_hf_cache,
    repeat_hf_cache,
)

__all__ = [
    "BatchedCacheSlice",
    "BatchedExtractedCache",
    "BlockKey",
    "HybridPagedRecurrentBackend",
    "HybridPagedRecurrentCache",
    "KVBlockPool",
    "KVBlockPoolExhaustedError",
    "PagedRadixBackend",
    "PagedRadixCache",
    "PrefixToken",
    "PureRecurrentStaticBackend",
    "PureRecurrentStaticCache",
    "RadixPrefixTree",
    "RecurrentPoolMixin",
    "RecurrentStateSnapshot",
    "_DummyEmptyCacheLayer",
    "_HybridParallelLayer",
    "_HybridStaticRecurrentLayer",
    "_LayerStateListProxy",
    "_ListStyleSrcLayerShim",
    "_PagedRadixLayer",
    "_RadixNode",
    "_celeris_paged_attention_forward",
    "_celeris_paged_mask_interface",
    "_make_pure_recurrent_static_cache",
    "_sdpa_gqa",
    "clone_hf_cache",
    "hash_media_tensor",
    "make_multimodal_prefix_key",
    "register_paged_attention",
    "repeat_hf_cache",
    "resolve_kv_dtype",
    "unregister_paged_attention",
]
