"""Celeris: HF-native high-throughput LLM & VLM inference engine without rewriting your model."""
from __future__ import annotations

__version__ = "0.2.12"

from celeris.continuous_batch import (
    CacheBackend,
    ContinuousBatchDecoder,
    DecodeConfig,
    DecodeHook,
    FinishedSlot,
    HybridNonUniformCacheBackend,
    PrefilledSlot,
    StandardCacheBackend,
)
from celeris.engine import (
    Celeris,
    GenerationResult,
    HFEngine,
    InferenceEngine,
)
from celeris.introspect import (
    AttnRoute,
    ExecutionPlan,
    GraphMode,
    ModelInspection,
    PerfMode,
    SpecMode,
    inspect_model,
    negotiate_execution_plan,
)
from celeris.kv_utils import (
    PreallocatedDynamicLayer,
    TailBufferLayerMixin,
    apply_rope_single,
    build_dynamic_cache,
    build_preallocated_cache,
    build_preallocated_cache_batched,
    extract_kv_pairs,
    get_attn_dims,
    kv_seq_len,
    unapply_rope_single,
    unwrap_inner_and_layers,
)
from celeris.model_adapter import (
    CausalLMAdapter,
    ModelAdapter,
    VLModelAdapter,
    auto_model_adapter,
)
from celeris.paged_radix import (
    KVBlockPool,
    PagedRadixBackend,
    PagedRadixCache,
    RadixPrefixTree,
    hash_media_tensor,
    make_multimodal_prefix_key,
    register_paged_attention,
    resolve_kv_dtype,
)
from celeris.prefill import (
    AsyncPrefillPipeline,
    ChunkedPrefillResult,
    ChunkedPrefillRunner,
)
from celeris.runtime_hooks import (
    BatchControlProtocol,
    GraphSafeLayerProbe,
    OomBackoffConfig,
    OomBackoffController,
    clear_cuda,
    is_cuda_oom,
    top_k_logprob_confidence,
)
from celeris.sampling import sample_next_tokens_deterministic
from celeris.speculative import (
    PromptLookupSpeculator,
    SpeculativeStats,
)
from celeris.step_executor import (
    AdaptiveStepExecutor,
    EagerStepExecutor,
    StepExecutor,
    StepExecutorStats,
    pad_batch_tensor,
    select_bucket,
)
from celeris.token_budget import (
    PackMode,
    TokenBudgetBatcher,
    TokenBudgetStats,
    estimate_kv_bytes_per_token,
    estimate_token_budget,
    pack_waves_by_token_budget,
    restore_order,
    sort_by_length,
)
from celeris.strict_guard import (
    CelerisBypassError,
    allow_reference_generate,
    install_strict_guards,
)
from celeris.triton_paged_attn import (
    HAS_TRITON,
    FlashInferBatchedPagedRunner,
    flashinfer_available,
    pytorch_paged_gqa_decode,
    triton_paged_gqa_decode,
)

__all__ = [
    "__version__",
    "AdaptiveStepExecutor",
    "AsyncPrefillPipeline",
    "AttnRoute",
    "BatchControlProtocol",
    "CacheBackend",
    "CausalLMAdapter",
    "Celeris",
    "CelerisBypassError",
    "ChunkedPrefillResult",
    "ChunkedPrefillRunner",
    "ContinuousBatchDecoder",
    "DecodeConfig",
    "DecodeHook",
    "EagerStepExecutor",
    "ExecutionPlan",
    "FinishedSlot",
    "FlashInferBatchedPagedRunner",
    "GenerationResult",
    "GraphMode",
    "GraphSafeLayerProbe",
    "HAS_TRITON",
    "HFEngine",
    "HybridNonUniformCacheBackend",
    "InferenceEngine",
    "KVBlockPool",
    "ModelAdapter",
    "ModelInspection",
    "OomBackoffConfig",
    "OomBackoffController",
    "PackMode",
    "PagedRadixBackend",
    "PagedRadixCache",
    "PerfMode",
    "PreallocatedDynamicLayer",
    "PrefilledSlot",
    "PromptLookupSpeculator",
    "RadixPrefixTree",
    "SpecMode",
    "SpeculativeStats",
    "StandardCacheBackend",
    "StepExecutor",
    "StepExecutorStats",
    "TailBufferLayerMixin",
    "TokenBudgetBatcher",
    "TokenBudgetStats",
    "VLModelAdapter",
    "allow_reference_generate",
    "apply_rope_single",
    "auto_model_adapter",
    "build_dynamic_cache",
    "build_preallocated_cache",
    "build_preallocated_cache_batched",
    "clear_cuda",
    "estimate_kv_bytes_per_token",
    "estimate_token_budget",
    "extract_kv_pairs",
    "flashinfer_available",
    "get_attn_dims",
    "hash_media_tensor",
    "inspect_model",
    "install_strict_guards",
    "is_cuda_oom",
    "kv_seq_len",
    "make_multimodal_prefix_key",
    "negotiate_execution_plan",
    "pack_waves_by_token_budget",
    "pad_batch_tensor",
    "pytorch_paged_gqa_decode",
    "register_paged_attention",
    "resolve_kv_dtype",
    "restore_order",
    "sample_next_tokens_deterministic",
    "select_bucket",
    "sort_by_length",
    "top_k_logprob_confidence",
    "triton_paged_gqa_decode",
    "unapply_rope_single",
    "unwrap_inner_and_layers",
]

# Install zero-bypass HuggingFace `model.generate()` guard unconditionally on import.
install_strict_guards()
