# Celeris

> **HF-native high-throughput LLM & VLM inference acceleration — without rewriting your PyTorch / `transformers` model.**
>
> **Status**: Actively used and evolving open-source inference engine (MIT License). **GitHub Issues are open** for bug reports, questions, and feature discussions (best-effort responses), and forks/adaptations are always welcome.

---

## Why Celeris?

Serving engines like **vLLM** and **SGLang** achieve extreme throughput by rewriting model architectures and fusing layers into opaque C++/CUDA graphs. That breaks the workflow researchers love about PyTorch + `transformers`: attaching `register_forward_hook`, modifying attention math, experimenting with custom KV compression/eviction, or running newly released VLM architectures on day one.

Conversely, native `model.generate()` preserves full hackability, but leaves most of the GPU idle due to static batching, per-step `torch.cat` KV copies, Python dispatch stalls, full-sequence prefill OOMs, and per-token CPU syncs.

**Celeris bridges the gap**: keep your native `transformers` `nn.Module` completely intact, and replace only the outer `model.generate()` execution & KV management loop.

| Capability | Native `model.generate()` | vLLM / SGLang | **Celeris** |
|---|:---:|:---:|:---:|
| Native `nn.Module` hooks / monkey-patches / LoRA / day-0 VLM | Yes | Hard / Rewrite | **Yes (100% native)** |
| Zero manual acceleration flags (auto-introspects hooks & custom attn) | - | No | **Yes + 1-step parity gate** |
| Iteration-level Continuous Batching + Token-Budget Admission + OOM Soft Preemption | No | Yes | **Yes** |
| Paged KV Pool + Multimodal Radix Prefix Sharing + FP8/FP16 KV | No | Yes | **Yes** |
| Full / Piecewise CUDA Graphs (True Bucket Padding) | Limited | Yes | **Yes (auto-downgrade)** |
| Batched Triton / FlashInfer / GPU-Indirect Paged GQA Decode | No | Yes | **Yes** |
| Chunked Prefill + Async H2D Prefetch + `B >= 1` Lossless Speculative | No | Yes | **Yes** |
| Multi-GPU Scaling | Manual | Built-in TP/PP | **Composable (Ray / Slurm / `multiprocessing`)** |

---

## Installation

Zero mandatory package dependencies (`torch` and `transformers` are imported lazily; `triton`, `flashinfer`, and `liger-kernel` are optional accelerators detected automatically on CUDA).

```bash
pip install git+https://github.com/lxingrui/celeris.git
# or pin a release tag:
pip install git+https://github.com/lxingrui/celeris.git@v0.2.0
```

---

## Quick Start

### 1. Drop-in Replacement for `model.generate()` (LLM + Hooks)

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from celeris import Celeris

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-7B-Instruct", dtype="auto", device_map="cuda")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")

# Optional: attach any research forward hook or modify layers freely!
# Celeris automatically inspects live hooks & modules and chooses the fastest safe plan.
# model.model.layers[12].self_attn.register_forward_hook(my_hook)

with Celeris(model, tokenizer) as engine:
    outputs = engine.generate(
        ["Summarize Rotary Position Embeddings:", "Explain PagedAttention concisely:"],
        max_new_tokens=256,
    )
```

- Preserves **exact input order** even under iteration-level continuous batching.
- Automatically **reuses shared prefixes across calls** via the persistent `RadixPrefixTree`.
- Automatically **guards accelerated execution** with a 1-step Reference-SDPA parity gate (`Full CUDA Graph -> Piecewise -> Eager`).

### 2. Multimodal VLMs with 3D M-RoPE (`Qwen2.5-VL` / `Qwen3-VL`)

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

Celeris automatically unwraps `language_model` nesting across `transformers` v4/v5, computes 3D M-RoPE `[3, B, S]` + per-slot `rope_delta`, and hashes visual tensors into the multimodal Radix prefix tree so multiple questions on the same image/video skip redundant visual prefill.

### 3. Variable-Length Benchmarks (`TokenBudgetBatcher` & Active-Token Admission)

For benchmarks with 5x–16x prompt-length swings (e.g., LongBench-16, multi-duration videos, or multi-turn agent traces), `Celeris.generate()` automatically enables length-sorted input packing (`length_sort=True`) and VRAM-derived `max_active_tokens` admission so long prompts run safely at small concurrency while short prompts immediately saturate the GPU on wave 1 without OOM oscillation.

For custom multi-arm or shared-prefill fixed-wave loops, use `TokenBudgetBatcher`:

```python
from celeris import TokenBudgetBatcher

batcher = TokenBudgetBatcher.from_model(model, mode="padded", gen_tokens_per_item=128)
results = batcher.run(items, run_my_wave, len_fn=lambda x: len(x["input_ids"]))
```

### 4. Custom KV Compression / Research Backends (Tier-2 API)

For experiments that rewrite KV cache storage or apply per-step interventions, plug directly into `ContinuousBatchDecoder` with a custom `CacheBackend`, `prefill_fn`, or `DecodeHook` — while keeping continuous batching, VRAM watermark admission, and bit-exact mid-layer OOM soft preemption:

```python
from celeris import ContinuousBatchDecoder, DecodeConfig, PrefilledSlot

decoder = ContinuousBatchDecoder(
    model,
    device="cuda:0",
    config=DecodeConfig(max_new_tokens=256, eos_ids={tokenizer.eos_token_id}),
    backend=my_custom_kv_backend,
)
finished = decoder.run(items, prefill_fn=my_custom_prefill, step_hook=my_decode_hook)
```

### 5. Multi-GPU Scaling (Ray / Slurm / `multiprocessing`)

Each `Celeris` instance owns one GPU cleanly with zero global state or external scheduler lock-in. On multi-GPU nodes, spawn one `Celeris` worker per GPU using Ray, Slurm, `torchrun`, or Python `multiprocessing`:

```python
import ray
from celeris import Celeris

@ray.remote(num_gpus=1)
class CelerisWorker:
    def __init__(self, model_id: str):
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype="auto", device_map="cuda")
        tok = AutoTokenizer.from_pretrained(model_id)
        self.engine = Celeris(model, tok)

    def generate(self, prompts, **kwargs):
        return self.engine.generate(prompts, **kwargs)
```

---

## Core Modules

| Module | Responsibility |
|---|---|
| `celeris.engine` | High-level `Celeris` (`InferenceEngine`) drop-in `.generate()` facade & `GenerationResult` |
| `celeris.introspect` | Structural zero-bool reflection (`inspect_model`, `negotiate_execution_plan`) |
| `celeris.step_executor` | Self-verifying `AdaptiveStepExecutor`: Full CUDA Graph (Bucket Padding) -> Piecewise `torch.compile` -> Eager + 1-step Reference-SDPA parity gate + safe unhooked `LigerRMSNorm` |
| `celeris.paged_radix` | `KVBlockPool` (permanent dummy pad block, FP8/FP16 storage, vectorized scatter), `RadixPrefixTree`, `PagedRadixCache`, `PagedRadixBackend` |
| `celeris.triton_paged_attn` | Batched FlashInfer CSR (`HND`), Batched Triton Paged-GQA (`sm >= 89` FP8 guard, `int64` block offsets), and GPU-indirect PyTorch Paged-GQA SDPA |
| `celeris.model_adapter` | Unified `CausalLMAdapter` & `VLModelAdapter` (1D RoPE + 3D M-RoPE across `transformers` v4/v5) |
| `celeris.prefill` | `ChunkedPrefillRunner` (with Radix prefix skip) & `AsyncPrefillPipeline` (CUDA `copy_stream` H2D prefetch) |
| `celeris.speculative` | Zero-VRAM `B >= 1` heterogeneous lossless `PromptLookupSpeculator` |
| `celeris.continuous_batch` | `ContinuousBatchDecoder`, `StandardCacheBackend`, VRAM watermark admission & bit-exact mid-layer OOM soft preemption |
| `celeris.runtime_hooks` | Standalone `OomBackoffController`, `BatchControlProtocol`, `is_cuda_oom`, `clear_cuda` |

## License

MIT License.
