# Celeris

> **HF-native high-throughput inference acceleration for Dense LLMs, Pure-Linear / SSM models, Serial & Parallel Hybrid architectures, and Multimodal VLMs — without rewriting your PyTorch / `transformers` model.**
>
> **Version**: `0.18.6` | **License**: MIT | **Companion Runtime**: [VelaRun](https://github.com/lxingrui-kit/velarun)

---

## Why Celeris?

Serving engines like **vLLM** and **SGLang** achieve high throughput by rewriting model architectures into opaque C++/CUDA graphs. That breaks core research workflows on PyTorch + `transformers`: attaching `register_forward_hook`, intervening on attention/recurrent states, testing custom KV compression or routing, or running newly released hybrid / linear / VLM architectures on day one.

Conversely, native `model.generate()` preserves hackability but leaves GPUs severely underutilized due to static batching, per-step KV copies, Python dispatch stalls, full-sequence prefill OOMs, missing Triton kernels, and per-token host syncs.

**Celeris bridges the gap**: keep your native `transformers` / `fla` `nn.Module` completely intact, and replace only the outer execution, prefill, KV/state pooling, and batching engine.

| Capability | Native `model.generate()` | vLLM / SGLang | **Celeris (`v0.18.6`)** |
|---|:---:|:---:|:---:|
| Engine-as-GC `GlobalMemoryArena` + Pythonic `eng.create_cache()` / `eng.patch_scope()` + RAII `StepSnapshotLease` + Leak Sentinel | No | Partial | **Yes (Zero Manual Alloc/Free)** |
| Native `nn.Module` hooks / interventions / LoRA / day-0 architectures | Yes | Hard / Rewrite | **Yes (100% native)** |
| Zero manual acceleration flags (auto-introspects hooks & custom attn) | - | No | **Yes + 1-step parity gate** |
| Iteration-level Continuous Batching + Atomic `coupled_group` Co-Location (CAD/CFG) + Exact Fixed-Pool Admission + Atomic OOM Soft Preemption | No | Partial | **Yes** |
| Autograd-Safe White-Box Backward Probing (`needs_autograd` + `autograd_probe_scope`) | Yes | No | **Yes (Zero Silent Grad Cut)** |
| Single-Authority `t=0` Fixed Pool + Declarative Engine-Owned BS (`vram_utilization="auto"`, `batch_ctl="auto"`, `EngineOverride` escape hatch) | No | Yes | **Yes (Zero BS Boilerplate)** |
| Dense Full / Piecewise CUDA Graphs (`1..512` buckets + persistent reuse) | Limited | Yes | **Yes (auto-downgrade)** |
| Pure-Linear, Serial Hybrid & Parallel Hybrid Full CUDA Graph (`RWKV-7`, `Qwen3.5`, `Granite`, `OLMo-Hybrid`, `Falcon-H1`, `Mamba2`, `FLA`) | No | Partial | **Yes (100% native)** |
| Zero-Compile Pure-Triton Kernels (`causal_conv1d`, `Mamba2 SSD`/`chunk_scan` Tensor-Core TF32/BF16, 5-kernel GDN, SwiGLU, Fused Sparse MoE, Paged-GQA, Zero-Temp Fused KV Write) | No | C++/CUDA build | **Yes (pure Triton auto-patch)** |
| Zero-Copy 4D GQA (`run_intervened_paged_attention` & `pytorch_paged_gqa_decode`) + Zero-Sync White-Box `state_ops` (`valid_indices_batch`, `stack_caches_left_padded`, `unpack_batch_cache_to_single`, `resolve_recurrent_kernel_sites`) | Manual | No | **Yes (10× faster GQA)** |
| Adaptive Packed `cu_seqlens` Varlen Prefill + Zero-Pad Staircase Prefill | No | Yes | **Yes** |
| White-Box `state_ops` & Declarative `SegmentedPrefillRunner` (`on_chunk_start`, dynamic chunking, OOM sub-batch halving, `allow_hetero_seg0`, byte-capped prefix cache) | Manual | No | **Yes (6 families)** |
| Paged KV + Multimodal Radix Prefix Tree + Multi-Turn `HybridPrefixCache` (`on_finish_next`) | No | Yes | **Yes** |
| Lossless Prompt-Lookup Speculative Decoding (incl. `B=1` Full-Graph Hybrid/Linear) | No | Yes | **Yes** |
| Strict Zero-Bypass Guard (`install_strict_guards` on import) | No | No | **Yes** |
| Multi-GPU Scaling | Manual | Built-in TP/PP | **Composable (Ray / Slurm / `multiprocessing`)** |

---

## Supported Architecture Families

| Family | Representative Models | Execution Backend & Key Accelerations |
|---|---|---|
| **Dense Transformer LLMs** | `Llama`, `Qwen2.5/3`, `Mistral`, `Gemma`, `Phi` | `PagedRadixBackend` + FlashInfer CSR / Triton Paged-GQA + `RadixPrefixTree` + Full CUDA Graph |
| **Serial Hybrid (Attention + Linear/SSM)** | `Qwen3.5` (GDN), `OLMo-Hybrid`, `Granite-4.0-H`, `Nemotron-H`, `Bamba`, `Jamba`, `Zamba` | `HybridPagedRecurrentBackend` + Static Recurrent Pool + Adaptive Packed `cu_seqlens` / Zero-Pad Staircase Prefill + `HybridPrefixCache` + Pure-Triton Conv1d/Mamba2/GDN + Full CUDA Graph |
| **Parallel Hybrid (`self_attn` + `mamba` on same layer)** | `Falcon-H1` (`FalconH1ForCausalLM`) | `_HybridParallelLayer` dual-state Paged KV + Static Recurrent Pool + MuP `embedding_multiplier`/`lm_head_multiplier` + Full CUDA Graph |
| **Pure-Linear / Pure-Recurrent (Zero-KV)** | `RWKV-7`, `GLA`, `DeltaNet`, `GatedDeltaNet`, `Mamba2`, all 43+ `fla` (`FLACache`) models | `PureRecurrentStaticBackend` (`num_blocks=0`) + Universal `StateTree` Pytree Codec + In-Place 1-tok FLA Decode + Full CUDA Graph |
| **Multimodal VLMs (3D M-RoPE) & Streaming Audio/Codec LMs** | `Qwen2.5-VL`, `Qwen3-VL`, `Qwen3.5-VL` (`Qwen3_5ForConditionalGeneration`), `Lina-Speech` (`GLA`/`RWKV-6`/`Mamba1`/`Mamba2`) | `VLModelAdapter.build_multimodal_inputs_embeds()` + `extract_vision_spans()` + zero-sync `top_k`/`min_p`/`repetition_penalty`/`logits_processor` + state snapshot/injection |

---

## Installation

Zero mandatory package dependencies (`torch` and `transformers` are imported lazily; `triton`, `flashinfer`, `liger-kernel`, and `flash-linear-attention` are detected automatically on CUDA).

```bash
pip install git+https://github.com/lxingrui-kit/celeris.git
# or pin the latest release tag:
pip install git+https://github.com/lxingrui-kit/celeris.git@v0.5.2
# optional acceleration bundle (pure-Triton / zero CUDA source compilation):
pip install "celeris[accel] @ git+https://github.com/lxingrui-kit/celeris.git@v0.5.2"
```

> **Zero-compile Triton acceleration**: When `triton` is present, Celeris automatically patches PyTorch fallback paths for `causal_conv1d`, `Mamba2 SSD` (`selective_state_update` + `mamba2_chunk_scan`), Gated Delta Rule (`triton_recurrent_gated_delta_rule_step`), gated RMSNorm, and SwiGLU — no slow CUDA extension builds required.

---

## Quick Start

### 1. Declarative Drop-in Replacement for `model.generate()` (Engine-Owned BS & Pool)

Always use `with Celeris(...) as engine:` (or call `engine.close()`) so persistent CUDA Graphs, static pools, and Triton caches release cleanly with zero residual VRAM. **Do not manually tune `num_blocks`, `batch_size`, or `EvalBatchClient`** — Celeris owns VRAM pool sizing (`vram_utilization="auto"`) and scheduler IPC attachment (`batch_ctl="auto"`) by default:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from celeris import Celeris, EngineOverride

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-9B", dtype="auto", device_map="cuda")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-9B")

# Attach any research forward hook or intervention freely — Celeris introspects live hooks
# and negotiates the fastest safe execution plan automatically.
# model.model.layers[12].linear_attn.register_forward_hook(my_hook)

# Default declarative mode: auto-sizes unified VRAM pool for any GPU (8G..96G+) and
# auto-attaches VelaRun scheduler IPC if VR_EVAL_BS_CTRL is present (zero coupling standalone).
with Celeris(model, tokenizer, log_plan=True) as engine:
    outputs = engine.generate(
        ["Summarize Rotary Position Embeddings:", "Explain Gated Delta Networks concisely:"],
        max_new_tokens=256,
    )

# Explicit escape hatch ONLY when an ablation genuinely needs manual limits:
# with Celeris(model, tokenizer, override=EngineOverride(batch_size=4, vram_utilization=0.65, reason="latency ablation")) as engine:
#     outputs = engine.generate(prompts, max_new_tokens=256)
```

- Preserves **exact input order** even under length-sorted iteration-level continuous batching.
- **Default `vram_utilization="auto"`** runs a fast startup prefill activation profile (`solve_unified_pool_budget`) and pre-allocates a vLLM-style `t=0` fixed pool for KV blocks and static recurrent slots across any GPU (RTX 5070 8G, L4 24G, A100 40G/80G, PRO6000 96G, 170HX) — eliminating dynamic allocator fragmentation and hardcoded VRAM-tier ladders.
- **Default `batch_ctl="auto"`** lazily binds `velarun.worker.EvalBatchClient(max_batch_size=0)` *only* when `VR_EVAL_BS_CTRL` is present in the environment; standalone Celeris never imports `velarun`.
- Reuses **persistent CUDA Graphs and prefix caches** across `.generate()` calls on the same `Celeris` instance (automatically invalidated if hooks or attention backends change).

### 2. Multi-Turn & Shared-Prefix Continuation (`HybridPrefixCache` + `on_finish_next`)

For multi-turn dialogues, agentic loops, or multi-arm evaluation sharing system prompts on **Hybrid / Linear** models (`Qwen3.5`, `OLMo-Hybrid`, `Granite`, `Falcon-H1`, `RWKV-7`), `HybridPrefixCache` is enabled by default and supports incremental turn-by-turn continuation via `on_finish_next`:

```python
with Celeris(model, tokenizer, vram_utilization="auto") as engine:
    def next_turn(slot):
        # Return a follow-up prompt dict/str/ids when another turn is needed, or None to stop.
        if slot.aux.get("turn", 0) >= 2:
            return None
        return build_next_turn_prompt(slot)

    results = engine.generate(
        turn0_prompts,
        max_new_tokens=256,
        on_finish_next=next_turn,
        queue_sort_key=lambda item: -len(item["input_ids"]),  # LPT scheduling for long tails
        return_details=True,
    )
```

- Automatically detects shared prefixes (`HybridPrefixCache.auto_detect_shared_prefixes`), prefills each shared prefix once, and runs Zero-Pad Staircase or Packed `cu_seqlens` varlen prefill on the distinct suffixes.
- Extracts per-slot recurrent/conv/KV state directly via `extract_slot_cache` -> `prefill_continuation` without re-prefilling prior turns.

### 3. Multimodal VLMs with 3D M-RoPE (`Qwen2.5-VL` / `Qwen3-VL`)

Pass per-item dicts containing `input_ids`, `inputs_embeds`, `image_grid_thw` (or `video_grid_thw`), and `pixel_values`:

```python
items = [
    {
        "input_ids": ids,
        "inputs_embeds": merged_mm_embeds,
        "image_grid_thw": grid_thw,
        "pixel_values": pixel_values,
    }
    for ...
]
outputs = engine.generate(items, max_new_tokens=128)
```

Celeris automatically unwraps `language_model` nesting across `transformers` v4/v5, computes 3D M-RoPE `[3, B, S]` + per-slot `rope_delta`, and hashes visual tensors into the multimodal `RadixPrefixTree`.

### 4. Variable-Length Benchmarks (`TokenBudgetBatcher` & Active-Token Admission)

For workloads with large prompt-length variance, `Celeris.generate()` automatically enables `length_sort=True` and VRAM-derived `max_active_tokens` admission. For custom fixed-wave prefill/scoring loops, use `TokenBudgetBatcher`:

```python
from celeris import TokenBudgetBatcher

batcher = TokenBudgetBatcher.from_model(model, mode="padded", gen_tokens_per_item=128)
results = batcher.run(items, run_my_wave, len_fn=lambda x: len(x["input_ids"]))
```

### 5. Tier-2 Research API: Custom Prefill, `DecodeHook` & `StateTree`

Plug directly into `ContinuousBatchDecoder` (or pass `prefill_fn=` / `prefill_batch_fn=` / `step_hook=` to `Celeris.generate()`) while retaining continuous batching, VRAM watermark admission, and atomic OOM soft preemption:

```python
from celeris import (
    ContinuousBatchDecoder,
    DecodeConfig,
    get_conv_state,
    get_recurrent_state,
)

decoder = ContinuousBatchDecoder(
    model,
    device="cuda:0",
    config=DecodeConfig(max_new_tokens=256, eos_ids={tokenizer.eos_token_id}),
    backend=my_custom_backend,
    batch_ctl=ctl,  # optional VelaRun EvalBatchClient
)
finished = decoder.run(items, prefill_fn=my_custom_prefill, step_hook=my_decode_hook)
```

Use `get_recurrent_state(cache, layer_idx)`, `get_conv_state(cache, layer_idx)`, and `get_ffn_state(cache, layer_idx)` from `celeris.state_tree` instead of hardcoding `cache.layers[i].recurrent_states` so research hooks stay portable across HF `DynamicCache`, `FLACache`, `HybridPagedRecurrentCache`, and `PureRecurrentStaticCache`.

### 6. Multi-GPU Scaling (Ray / Slurm / `multiprocessing`)

Each `Celeris` instance owns one GPU cleanly with zero global state or external scheduler lock-in:

```python
import ray
from celeris import Celeris

@ray.remote(num_gpus=1)
class CelerisWorker:
    def __init__(self, model_id: str):
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype="auto", device_map="cuda")
        tok = AutoTokenizer.from_pretrained(model_id)
        self.engine = Celeris(model, tok, vram_utilization="auto")

    def generate(self, prompts, **kwargs):
        return self.engine.generate(prompts, **kwargs)
```

---

## Understanding the Execution Plan & Guards

When `log_plan=True` is set, Celeris prints its negotiated plan once per unique `(perf_mode, hooks, attn_impl)` signature:

```text
[celeris] plan(mode=auto): graph=full attn=flashinfer spec=prompt_lookup radix=1 chunked=1 async=1
```

- **`graph`**:
  - `full`: Captures the entire decode step into bucket-padded CUDA Graphs (`1..512`, dense bucket ladder) with static cache addresses — lowest CPU dispatch latency.
  - `piecewise`: Falls back to `torch.compile` piecewise graphs when full-graph capture is unsafe or thrashing.
  - `eager`: Direct PyTorch execution when hooks mutate decode control flow or the 1-step Reference-SDPA parity gate detects numerical divergence (`Full -> Piecewise -> Eager` auto-downgrade).
- **`attn`**: `flashinfer` (batched CSR HND paged decode) -> `sdpa` (Triton/PyTorch paged GQA or standard SDPA) -> `custom` (user-overridden attention).
- **`spec`**: `prompt_lookup` (zero-VRAM `B >= 1` lossless n-gram speculative decoding, including CUDA-graphed `B=1` on hybrid/linear models via `rec_snap` rollback) or `off`.
- **`radix` / `chunked` / `async`**: Whether Radix prefix sharing, chunked prefill, and `copy_stream` async H2D prefetch are active.
- **Single-Authority Heartbeat (`[step-hb]`)**: Celeris emits `[step-hb]` progress heartbeats only when running standalone; when combined with **VelaRun** (`EvalBatchClient`, `velarun.Scheduler`, or `run_resumable_eval`), Celeris forwards raw progress via `batch_ctl.report_progress(...)` and VelaRun owns `[step-hb]` exclusively.
- **Zero-Bypass & Zero-Silent-Kwarg Strict Guard (`celeris.strict_guard`, `celeris.chat_template`)**: Importing `celeris` automatically guards raw `model.generate()` (`CelerisBypassError`) AND validates extra `**kwargs` on `PreTrainedTokenizerBase.apply_chat_template` / `ProcessorMixin.apply_chat_template` against Jinja2 AST variables (`CelerisInvalidKwargError`, never swallowed by `except TypeError:`). Use `celeris.render_chat(tok, messages, thinking=False)` for cross-family verified thinking control (Qwen3.5 `enable_thinking`, RWKV7 `thinking`, Nemotron `/no_think`, Granite/LFM2 no-op). Unit tests can explicitly opt out via `allow_reference_generate(reason)` / `allow_unused_template_kwargs(reason)`.

---

## Core Modules

| Module | Responsibility |
|---|---|
| `celeris.engine` | High-level `Celeris` (`InferenceEngine`) drop-in `.generate()` facade, built-in `verify_hf_parity()`, `GenerationResult`, persistent executor/pool lifecycle |
| `celeris.introspect` | Structural zero-bool reflection (`inspect_model`, `negotiate_execution_plan`, missing fast-kernel diagnostics) |
| `celeris.step_executor` | Self-verifying `AdaptiveStepExecutor`: Full CUDA Graph (dense buckets) -> Piecewise -> Eager + 1-step parity gate + safe unhooked `LigerRMSNorm` + `release_model_caches` |
| `celeris.paged_radix` | `KVBlockPool` (atomic soft preemption, FP8/FP16 storage, zero-temp fused Triton `write_slot_tokens` + hoisted `bids_gpu`), `RadixPrefixTree`, `RecurrentStateSnapshot` (`O(1)` ping-pong recurrent-only rollback snapshots & on-demand `extract_slot_rollback_cache`), `PagedRadixBackend`, `HybridPagedRecurrentBackend` (serial & parallel `_HybridParallelLayer`), `PureRecurrentStaticBackend` |
| `celeris.sdpa_ops` | Zero-FA2-mod GQA-safe `sdpa_gqa_safe` (eliminates `enable_gqa + attn_mask -> MATH` trap), memory-bounded `tiled_zero_copy_gqa_causal`, forward-only `build_subset_causal_block_mask`, and 3-tier `sparse_causal_attn` |
| `celeris.state_ops` | White-box cache/state algebra (`resolve_layer_topology` incl. `global_attn_indices`/`sliding_attn_indices`/`mlp_only_indices`, `clone/slice/compact/expand/concat_caches`, zero-sync `valid_indices_batch`, `stack_caches_left_padded`, `unpack_batch_cache_to_single`, `resolve_recurrent_kernel_sites`, `extract_gdr_args`) |
| `celeris.segmented_prefill` | Declarative `SegmentedPrefillRunner` & `SpanBoundaryHook` (`on_chunk_start`, per-chunk dynamic VRAM auto-sizing, automatic OOM sub-batch halving, optional `allow_hetero_seg0` left-pad stacking) |
| `celeris.attn_intervention` | Native decode-time `AttentionIntervention` hooks (PASTA / SpotLight / ACT) with zero-copy 4D GQA StridedBatchedGemm |
| `celeris.state_tree` | Universal pytree codec across HF `DynamicCache`, `FLACache`, legacy `MambaCache`, and Celeris static pools (`get_recurrent_state`, `get_conv_state`, `get_ffn_state`) |
| `celeris.triton_paged_attn` | Batched FlashInfer CSR (`HND`), Batched Triton Paged-GQA (`sm >= 89` FP8 guard, `int64` offsets), and GPU-indirect PyTorch Paged-GQA SDPA |
| `celeris.triton_conv1d` | Zero-compile pure-Triton `causal_conv1d`, `Mamba2 selective_state_update`, 5-kernel Gated Delta Rule step, `rms_norm_gated`, and fused `silu_and_mul` |
| `celeris.triton_mamba2_chunk` | Pure-Triton `triton_mamba2_chunk_scan` for fast Mamba2 chunked SSD prefill without compiling `mamba-ssm` |
| `celeris.triton_moe` | Zero-sync, zero-weight-copy, Full-CUDA-Graph-safe pure-Triton fused sparse MoE (`install_triton_fused_moe`, replaces HF `for expert_idx` loops on `GraniteMoeHybrid`, `Qwen3-MoE`, `Mixtral`, `OLMoE`, etc.) |
| `celeris.model_adapter` | Unified `CausalLMAdapter` & `VLModelAdapter` (1D RoPE, 3D M-RoPE, serial/parallel hybrid topology, MuP multipliers, FLA SDPA fallback) |
| `celeris.prefill` | `ChunkedPrefillRunner` (adaptive packed `cu_seqlens` varlen prefill, Zero-Pad Staircase prefill, Radix skip), `HybridPrefixCache`, and `AsyncPrefillPipeline` |
| `celeris.speculative` | Zero-VRAM `B >= 1` heterogeneous lossless `PromptLookupSpeculator` (with `B=1` Full-Graph hybrid/linear rollback) |
| `celeris.continuous_batch` | `ContinuousBatchDecoder`, `DecodeHook` (`on_splice(..., cache=...)`, `on_evict(evicted_slots)`, `on_shrink`, `on_after_step` + `read_only_cache`), `StandardCacheBackend`, `HybridNonUniformCacheBackend`, atomic `coupled_group` co-location (CAD/CFG), exact fixed-pool admission & atomic OOM soft preemption |
| `celeris.token_budget` | Startup `profile_prefill_activation_peak`, `solve_unified_pool_budget` (`t=0` fixed pool), `TokenBudgetBatcher`, and active-token admission math |
| `celeris.sampling` | Deterministic per-slot RNG sampling (`sample_next_tokens_deterministic`) |
| `celeris.kv_utils` | Preallocated/tail-buffer KV helpers, RoPE apply/unapply, `unwrap_inner_and_layers` |
| `celeris.runtime_hooks` | `OomBackoffController`, `BatchControlProtocol`, `GraphSafeLayerProbe`, `is_cuda_oom`, `clear_cuda` |
| `celeris.chat_template` | Zero-silent-kwarg Jinja2 AST validator (`CelerisInvalidKwargError`, `inspect_chat_template`, `validate_chat_template_kwargs`) & unified `render_chat(..., thinking=False)` with post-condition `<think` verification |
| `celeris.strict_guard` | Zero-bypass `model.generate()` & fail-fast `apply_chat_template` kwarg guards (`CelerisBypassError`, `CelerisInvalidKwargError`, `allow_reference_generate`, `allow_unused_template_kwargs`, `install_strict_guards`) |

## License

MIT License.
