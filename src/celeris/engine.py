"""High-level drop-in `InferenceEngine` (`.generate()`) facade over HF-native `transformers` models.

Replaces HuggingFace's slow `model.generate()` loop while keeping the underlying `nn.Module`
100% native and hackable (forward hooks, LoRA adapters, custom attention overrides, custom KV
compression backends, hybrid linear/SSM models, and multimodal VLMs with 3D M-RoPE):

    engine = InferenceEngine(model, tokenizer)
    texts = engine.generate(["Summarize this...", "Explain RoPE..."], max_new_tokens=256)
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import inspect
import os
import time
from typing import Any, Callable, Sequence

from celeris.continuous_batch import (
    CacheBackend,
    ContinuousBatchDecoder,
    DecodeConfig,
    DecodeHook,
    PrefilledSlot,
    StandardCacheBackend,
)
from celeris.introspect import ExecutionPlan, PerfMode, _detect_attn_impl, _method_overridden
from celeris.model_adapter import CausalLMAdapter, auto_model_adapter
from celeris.paged_radix import (
    HybridPagedRecurrentBackend,
    PagedRadixBackend,
    hash_media_tensor,
    make_multimodal_prefix_key,
    resolve_kv_dtype,
)
from celeris.prefill import ChunkedPrefillRunner, HybridPrefixCache
from celeris.runtime_hooks import BatchControlProtocol
from celeris.strict_guard import install_strict_guards, validate_engine_init


_UNSET: Any = object()


@dataclass(frozen=True)
class EngineOverride:
    """Explicit opt-in override for engine-owned BS & VRAM pool control.

    By default (`override=None`), `Celeris` owns 100% of VRAM pool sizing (`vram_utilization="auto"`),
    batch-size control (auto-binding `velarun` Scheduler IPC when `VR_EVAL_BS_CTRL` is active,
    zero coupling when standalone), and OOM/preemption recovery. Pass `EngineOverride` only when
    you intentionally need to override the engine's defaults (e.g. ablating a fixed batch size
    or reserving VRAM for a co-resident judge model).
    """

    batch_size: int | None = None
    max_batch_size: int | None = None
    num_blocks: int | None = None
    chunk_size: int | str | None = None
    vram_utilization: float | str | None = _UNSET
    batch_ctl: Any = _UNSET
    reason: str = ""

    @classmethod
    def coerce(cls, raw: "EngineOverride | Mapping[str, Any] | None") -> "EngineOverride | None":
        if raw is None:
            return None
        if isinstance(raw, cls):
            return raw
        if isinstance(raw, Mapping):
            allowed = {
                "batch_size",
                "max_batch_size",
                "num_blocks",
                "chunk_size",
                "vram_utilization",
                "batch_ctl",
                "reason",
            }
            unknown = sorted(set(raw.keys()) - allowed)
            if unknown:
                raise ValueError(f"Unknown EngineOverride field(s): {unknown}; allowed={sorted(allowed)}")
            return cls(
                batch_size=raw.get("batch_size"),
                max_batch_size=raw.get("max_batch_size"),
                num_blocks=raw.get("num_blocks"),
                chunk_size=raw.get("chunk_size"),
                vram_utilization=raw.get("vram_utilization", _UNSET),
                batch_ctl=raw.get("batch_ctl", _UNSET),
                reason=str(raw.get("reason") or ""),
            )
        raise TypeError(f"Expected EngineOverride, Mapping, or None; got {type(raw).__name__}")


def _auto_attach_scheduler_batch_ctl(
    *,
    initial_bs: int,
    max_bs: int = 0,
    tag: str = "[celeris]",
) -> Any | None:
    """Lazily bind an external `velarun.worker.EvalBatchClient` ONLY when `VR_EVAL_BS_CTRL` is active.

    Maintains strict zero-coupling when `celeris` is used standalone (imports nothing from `velarun`
    unless `VR_EVAL_BS_CTRL` is present in `os.environ`).
    """
    if not os.environ.get("VR_EVAL_BS_CTRL", "").strip():
        return None
    try:
        from velarun.worker import EvalBatchClient  # type: ignore[import-not-found]
    except ImportError:
        return None
    return EvalBatchClient(
        initial_batch_size=max(1, int(initial_bs)),
        max_batch_size=max(0, int(max_bs)),
        tag=tag,
    )


@dataclass
class GenerationResult:
    """Structured per-prompt output returned by `InferenceEngine.generate(..., return_details=True)`."""

    text: str
    token_ids: list[int]
    prompt_len: int
    peak_kv: float = 0.0
    hit_cap: bool = False
    prefix_hit_tokens: int = 0
    aux: dict[str, Any] = field(default_factory=dict)


def _infer_device(model: Any, device: Any | None) -> Any:
    import torch  # type: ignore[import-not-found]

    if device is not None:
        return torch.device(device)
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def _infer_eos_ids(model: Any, tokenizer: Any | None, eos_token_id: int | Sequence[int] | None) -> set[int]:
    out: set[int] = set()
    if eos_token_id is not None:
        if isinstance(eos_token_id, int):
            out.add(int(eos_token_id))
        else:
            for x in eos_token_id:
                if x is not None:
                    out.add(int(x))
        return out
    for obj in (tokenizer, getattr(model, "generation_config", None), getattr(model, "config", None)):
        if obj is None:
            continue
        raw = getattr(obj, "eos_token_id", None)
        if isinstance(raw, int):
            out.add(int(raw))
        elif isinstance(raw, (list, tuple, set)):
            for x in raw:
                if x is not None:
                    out.add(int(x))
    return out


def _emb_vocab_limit(model: Any) -> int | None:
    try:
        from celeris.kv_utils import unwrap_inner_and_layers

        _inner, _layers, emb, _lm = unwrap_inner_and_layers(model)
        n = getattr(emb, "num_embeddings", None)
        if isinstance(n, int) and n > 0:
            return n
        w = getattr(emb, "weight", None)
        if w is not None and hasattr(w, "shape") and len(w.shape) >= 1:
            return int(w.shape[0])
    except Exception:
        pass
    return None


def _infer_pad_id(model: Any, tokenizer: Any | None, pad_token_id: int | None, eos_ids: set[int]) -> int:
    vocab_lim = _emb_vocab_limit(model)

    def _valid(tid: Any) -> int | None:
        if tid is None:
            return None
        v = int(tid)
        if v < 0:
            return None
        if vocab_lim is not None and v >= vocab_lim:
            return None
        return v

    c = _valid(pad_token_id)
    if c is not None:
        return c
    for obj in (tokenizer, getattr(model, "generation_config", None), getattr(model, "config", None)):
        if obj is None:
            continue
        c = _valid(getattr(obj, "pad_token_id", None))
        if c is not None:
            return c
    valid_eos = [v for v in (int(e) for e in eos_ids) if _valid(v) is not None]
    return min(valid_eos) if valid_eos else 0


def _model_needs_mamba_ssm(model: Any, adapter: CausalLMAdapter) -> bool:
    if not bool(getattr(adapter, "is_hybrid_attn", False)):
        return False
    from celeris.model_spec import model_has_mamba_ssm

    return model_has_mamba_ssm(model, layers=getattr(adapter, "layers", None))


def _auto_size_num_blocks(
    adapter: CausalLMAdapter,
    *,
    device: Any,
    block_size: int,
    kv_dtype: str | Any | None,
) -> int:
    """Auto-size `KVBlockPool.num_blocks` from live CUDA VRAM (~20% of free VRAM, bounded `[512, 8192]`).

    Stays at `<= 512` on tight `<= 10 GiB` local GPUs so development cards never bloat VRAM,
    while eliminating `_grow()` spikes & CUDA Graph wipes on 24 GB L4 / 40-96 GB cloud GPUs.
    """
    dev_type = getattr(device, "type", str(device)).lower()
    if not dev_type.startswith("cuda"):
        return 512
    try:
        import torch  # type: ignore[import-not-found]

        if not torch.cuda.is_available():
            return 512
        free_b, tot_b = torch.cuda.mem_get_info(device)
        alloc_b = int(torch.cuda.memory_allocated(device))
        cached_free_b = max(
            0,
            int(torch.cuda.memory_reserved(device)) - alloc_b,
        )
        avail_free_b = int(free_b) + cached_free_b
        from celeris.token_budget import read_process_vram_budget_gib

        budget_gib = read_process_vram_budget_gib()
        if budget_gib is not None and budget_gib > 0.0:
            budget_b = int(budget_gib * (1024 ** 3))
            tot_b = min(int(tot_b), budget_b)
            avail_free_b = min(avail_free_b, max(0, budget_b - alloc_b))
        if int(tot_b) <= 10 * (1024 ** 3):
            return 512
        try:
            model_dtype = next(adapter.inner.parameters()).dtype
        except StopIteration:
            model_dtype = torch.bfloat16
        eff_kv_dtype = resolve_kv_dtype(kv_dtype, model_dtype)
        elem_b = int(getattr(eff_kv_dtype, "itemsize", 2) or 2)
        n_kv_layers = (
            len(adapter.full_attn_layer_indices)
            if bool(getattr(adapter, "is_hybrid_attn", False))
            else int(adapter.n_layers)
        )
        n_kv_layers = max(1, n_kv_layers)
        n_kv_heads = max(1, int(getattr(adapter, "n_kv_heads", 1) or 1))
        head_dim = max(1, int(getattr(adapter, "head_dim", 128) or 128))
        bytes_per_blk = 2 * n_kv_layers * n_kv_heads * max(1, int(block_size)) * head_dim * elem_b
        target_bytes = int(avail_free_b * 0.20)
        est = target_bytes // max(1, bytes_per_blk)
        return max(512, min(8192, int(est)))
    except Exception:
        return 512


class InferenceEngine:
    """Drop-in HF-native inference engine replacing `model.generate()` with zero manual accel flags.

    Supports:
      - `list[str]` / `str` text prompts (when `tokenizer` is provided)
      - `list[list[int]]` / `list[Tensor]` / 2D `Tensor` token IDs
      - `Mapping` / `BatchEncoding` / `list[Mapping]` (incl. `transformers` v5 `apply_chat_template` & VLMs)
      - Persistent cross-call CUDA Graphs (`_persistent_executor`), static cache pools (`_persistent_cache`),
        `PagedRadixBackend` prefix reuse, and automatic `HybridPrefixCache`
      - Tier-2 research overrides (`backend=`, `prefill_fn=`, `step_hook=`)
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any | None = None,
        *,
        device: Any | None = None,
        perf_mode: PerfMode = "auto",
        use_paged_cache: bool = True,
        kv_dtype: str | Any | None = None,
        block_size: int = 16,
        num_blocks: int | None = None,
        vram_utilization: float | str | None | Any = _UNSET,
        target_context_len: int = 1024,
        chunk_size: int | str = "auto",
        cuda_graph_buckets: Sequence[int] | None = None,
        verify_parity: bool = True,
        parity_atol: float = 1e-2,
        speculative_draft_tokens: int = 4,
        speculative_max_ngram: int = 4,
        prefetch_depth: int = 4,
        enable_hybrid_prefix_cache: bool = True,
        hybrid_prefix_cache: HybridPrefixCache | None = None,
        backend: CacheBackend | None = None,
        model_adapter: CausalLMAdapter | None = None,
        batch_ctl: BatchControlProtocol | Any | None = "auto",
        override: EngineOverride | Mapping[str, Any] | None = None,
        log_plan: bool = False,
        exclusive_gpu_lock: bool = True,
        gpu_lock_timeout_s: float | None = None,
        preempt_gpu_lock: bool | None = None,
        allow_preempt_gpu_lock: bool | None = None,
    ) -> None:
        _t_init0 = time.perf_counter()
        _init_phases: dict[str, float] = {}
        self.override: EngineOverride | None = EngineOverride.coerce(override)
        if self.override is not None:
            if self.override.num_blocks is not None and num_blocks is None:
                num_blocks = int(self.override.num_blocks)
            if self.override.chunk_size is not None and chunk_size == "auto":
                chunk_size = self.override.chunk_size
            if self.override.vram_utilization is not _UNSET and vram_utilization is _UNSET:
                vram_utilization = self.override.vram_utilization
            if self.override.batch_ctl is not _UNSET and batch_ctl == "auto":
                batch_ctl = self.override.batch_ctl
        self._explicit_batch_override: int | None = (
            int(self.override.batch_size)
            if (self.override is not None and self.override.batch_size is not None)
            else None
        )
        self._explicit_max_batch_override: int = (
            max(0, int(self.override.max_batch_size))
            if (self.override is not None and self.override.max_batch_size is not None)
            else 0
        )
        self.model = model
        # Seamlessly accept either an HF AutoTokenizer or AutoProcessor (e.g. Qwen3_5Processor)
        self.processor = tokenizer if (tokenizer is not None and hasattr(tokenizer, "tokenizer")) else None
        self.tokenizer = getattr(tokenizer, "tokenizer", tokenizer) if tokenizer is not None else None
        self.device = _infer_device(model, device)
        self._gpu_lock_key: str | None = None
        is_cuda_init = getattr(self.device, "type", str(self.device)).lower().startswith("cuda")
        if is_cuda_init and bool(exclusive_gpu_lock):
            from celeris.gpu_lock import acquire_gpu_lock

            _lbl = str(getattr(getattr(model, "config", None), "_name_or_path", "") or type(model).__name__)[:64]
            self._gpu_lock_key = acquire_gpu_lock(
                self.device,
                owner="celeris",
                label=_lbl,
                timeout_s=gpu_lock_timeout_s,
                preempt=preempt_gpu_lock,
                allow_preempt=allow_preempt_gpu_lock,
            )
        install_strict_guards()
        _t_p = time.perf_counter()
        self.adapter = model_adapter if model_adapter is not None else auto_model_adapter(model)
        _init_phases["adapter"] = time.perf_counter() - _t_p
        if bool(getattr(self.adapter, "is_fla_cache_model", False)):
            try:
                from celeris.model_adapter import install_fla_sdpa_fallback

                install_fla_sdpa_fallback()
            except Exception:
                pass
        _raw_batch_ctl = batch_ctl
        _resolved_explicit_ctl = (
            None
            if (_raw_batch_ctl in ("auto", "none", None, False))
            else _raw_batch_ctl
        )
        validate_engine_init(
            perf_mode=perf_mode,
            use_paged_cache=use_paged_cache,
            device=self.device,
            backend=backend,
            adapter=self.adapter,
            batch_ctl=_resolved_explicit_ctl,
        )
        self.perf_mode: PerfMode = perf_mode
        self.use_paged_cache = bool(use_paged_cache)
        self.kv_dtype = kv_dtype
        self.block_size = max(1, int(block_size))
        self._chunk_size_auto: bool = chunk_size is None or (
            isinstance(chunk_size, str) and chunk_size.strip().lower() == "auto"
        )
        self.chunk_size: int | str = "auto" if self._chunk_size_auto else max(1, int(chunk_size))
        self._explicit_cuda_graph_buckets: bool = cuda_graph_buckets is not None
        if cuda_graph_buckets is not None:
            self.cuda_graph_buckets = tuple(int(b) for b in cuda_graph_buckets)
        else:
            from celeris.step_executor import DEFAULT_ADAPTIVE_GRAPH_BUCKETS

            self.cuda_graph_buckets = DEFAULT_ADAPTIVE_GRAPH_BUCKETS
        self.verify_parity = bool(verify_parity)
        self.parity_atol = float(parity_atol)
        self.speculative_draft_tokens = int(speculative_draft_tokens)
        self.speculative_max_ngram = int(speculative_max_ngram)
        self.prefetch_depth = max(1, int(prefetch_depth))
        self.batch_ctl = _resolved_explicit_ctl
        self._owns_batch_ctl: bool = False
        self.log_plan = bool(log_plan)

        # Install zero-compile pure-Triton conv1d & Mamba2 SSD kernels BEFORE startup profile run
        # so `solve_unified_pool_budget()` profiles the real accelerated prefill peak (not PyTorch fallback!).
        is_cuda = getattr(self.device, "type", str(self.device)).lower().startswith("cuda")
        if is_cuda:
            _t_p = time.perf_counter()
            try:
                from celeris.introspect import install_sdpa_gqa_repeat_kv_guard

                self.sdpa_gqa_probe = install_sdpa_gqa_repeat_kv_guard(self.adapter, self.device)
            except Exception:
                self.sdpa_gqa_probe = {}
            _init_phases["sdpa_probe"] = time.perf_counter() - _t_p
        else:
            self.sdpa_gqa_probe = {}
        if is_cuda and bool(getattr(self.adapter, "is_hybrid_attn", False)):
            _t_p = time.perf_counter()
            try:
                from celeris.triton_conv1d import install_triton_causal_conv1d

                install_triton_causal_conv1d(self.model, device=self.device)
            except Exception:
                pass
            _init_phases["triton_conv1d"] = time.perf_counter() - _t_p
        if is_cuda and (bool(getattr(self.adapter, "needs_mamba_ssm", False)) or _model_needs_mamba_ssm(self.model, self.adapter)):
            _t_p = time.perf_counter()
            try:
                from celeris.triton_conv1d import install_triton_mamba2_ssm

                install_triton_mamba2_ssm(self.model, device=self.device)
            except Exception:
                pass
            _init_phases["triton_mamba2"] = time.perf_counter() - _t_p

        # One-time 1-token parity guard for MuP `embedding_multiplier != 1.0` models (e.g. Granite-4.0-H, Falcon-H1):
        # guarantees `adapter.emb_layer` never double-multiplies or drops `embedding_multiplier` vs bare HF.
        if self.verify_parity and getattr(self.adapter, "_inner_embedding_multiplier", 1.0) != 1.0:
            _t_p = time.perf_counter()
            vfn = getattr(self.adapter, "verify_embedding_multiplier_parity", None)
            if callable(vfn):
                vfn(self.device)
            _init_phases["mup_parity"] = time.perf_counter() - _t_p

        # Declarative engine-owned VRAM pool by default on CUDA: when neither `vram_utilization` nor
        # explicit `num_blocks` override is passed, `Celeris` automatically activates `vram_utilization="auto"`
        # (vLLM-style continuous physics unified pool sizing across 8G..96G+ with zero hardcoded GPU tiers!).
        if vram_utilization is _UNSET:
            if is_cuda and backend is None and self.use_paged_cache and (num_blocks is None or int(num_blocks) <= 0):
                self.vram_utilization: float | str | None = "auto"
            else:
                self.vram_utilization = None
        elif vram_utilization is None:
            self.vram_utilization = None
        elif isinstance(vram_utilization, str) and vram_utilization.strip().lower() == "auto":
            self.vram_utilization = "auto"
        else:
            self.vram_utilization = float(vram_utilization)
        self.unified_pool_budget: Any | None = None
        pool_allow_grow = True
        prealloc_rec_slots = 0
        if self.vram_utilization is not None and backend is None and self.use_paged_cache:
            _t_p = time.perf_counter()
            from celeris.token_budget import solve_unified_pool_budget

            self.unified_pool_budget = solve_unified_pool_budget(
                self.model,
                device=self.device,
                vram_utilization=self.vram_utilization,
                block_size=self.block_size,
                kv_dtype=self.kv_dtype,
                target_context_len=int(target_context_len),
                chunk_size=(
                    self.adapter.geometry.recommended_prefill_chunk
                    if (self._chunk_size_auto and getattr(self.adapter, "geometry", None) is not None)
                    else (2048 if self._chunk_size_auto else int(self.chunk_size))
                ),
            )
            _init_phases["pool_budget"] = time.perf_counter() - _t_p
            self.num_blocks = (
                max(16, int(num_blocks))
                if (num_blocks is not None and int(num_blocks) > 0)
                else int(self.unified_pool_budget.num_blocks)
            )
            prealloc_rec_slots = int(self.unified_pool_budget.max_rec_slots)
            pool_allow_grow = False
        elif num_blocks is None or int(num_blocks) <= 0:
            self.num_blocks = _auto_size_num_blocks(
                self.adapter,
                device=self.device,
                block_size=self.block_size,
                kv_dtype=self.kv_dtype,
            )
        else:
            self.num_blocks = max(16, int(num_blocks))

        _t_bk = time.perf_counter()
        self._owns_backend: bool = backend is None
        if backend is not None:
            self.backend: CacheBackend = backend
        elif self.use_paged_cache and bool(getattr(self.adapter, "supports_paged_radix", True)):
            self.backend = PagedRadixBackend(
                self.adapter,
                device=self.device,
                kv_dtype=self.kv_dtype,
                block_size=self.block_size,
                num_blocks=self.num_blocks,
                allow_grow=pool_allow_grow,
            )
        elif (
            self.use_paged_cache
            and bool(getattr(self.adapter, "supports_hybrid_paged", False))
            and is_cuda
        ):
            self.backend = HybridPagedRecurrentBackend(
                self.adapter,
                device=self.device,
                kv_dtype=self.kv_dtype,
                block_size=self.block_size,
                num_blocks=self.num_blocks,
                allow_grow=pool_allow_grow,
                preallocate_rec_slots=prealloc_rec_slots,
            )
        elif (
            self.use_paged_cache
            and bool(getattr(self.adapter, "supports_pure_recurrent_static", False))
            and is_cuda
        ):
            try:
                import celeris.paged_radix as _pr_mod

                pure_cls = getattr(_pr_mod, "PureRecurrentStaticBackend", None)
                if pure_cls is not None:
                    self.backend = pure_cls(
                        self.adapter,
                        device=self.device,
                        preallocate_rec_slots=prealloc_rec_slots,
                    )
                else:
                    self.backend = StandardCacheBackend(self.device)
            except Exception:
                self.backend = StandardCacheBackend(self.device)
        else:
            self.backend = StandardCacheBackend(self.device)

        _init_phases["backend"] = time.perf_counter() - _t_bk
        self._initial_preallocate_rec_slots: int = int(
            getattr(self.backend, "preallocate_rec_slots", 0) or 0
        )
        # Declarative engine-owned BS control: when `batch_ctl="auto"` (default) and `VR_EVAL_BS_CTRL`
        # is active in the environment, automatically attach Scheduler IPC without user boilerplate
        # (standalone `celeris` imports nothing from `velarun` -> zero hard coupling!).
        if _raw_batch_ctl == "auto" and self.batch_ctl is None:
            _auto_init_bs = (
                int(self._explicit_batch_override)
                if (self._explicit_batch_override is not None and self._explicit_batch_override > 0)
                else (self._initial_preallocate_rec_slots if self._initial_preallocate_rec_slots > 0 else 64)
            )
            _m_lbl = str(getattr(getattr(model, "config", None), "_name_or_path", "") or "celeris").split("/")[-1][:32]
            auto_ctl = _auto_attach_scheduler_batch_ctl(
                initial_bs=_auto_init_bs,
                max_bs=self._explicit_max_batch_override,
                tag=f"[{_m_lbl}]",
            )
            if auto_ctl is not None:
                self.batch_ctl = auto_ctl
                self._owns_batch_ctl = True

        # Inject exact steady-state pool capacity into adaptive buckets -> 0% steady-state padding on any GPU!
        if not self._explicit_cuda_graph_buckets:
            from celeris.step_executor import build_adaptive_graph_buckets

            exact_b: list[int] = []
            if self._initial_preallocate_rec_slots > 0:
                exact_b.append(self._initial_preallocate_rec_slots)
            ctl_max_b = int(getattr(self.batch_ctl, "max_batch_size", 0) or 0)
            if ctl_max_b > 0 and (
                self._initial_preallocate_rec_slots <= 0 or ctl_max_b <= self._initial_preallocate_rec_slots
            ):
                exact_b.append(ctl_max_b)
            self.cuda_graph_buckets = build_adaptive_graph_buckets(
                max_batch=max(512, *(exact_b or [512])),
                max_pad_frac=0.125,
                exact_buckets=exact_b,
            )

        self.hybrid_prefix_cache: HybridPrefixCache | None = None
        if bool(getattr(self.adapter, "is_hybrid_attn", False)) and bool(
            getattr(self.adapter, "supports_chunked_continuation", True)
        ):
            if hybrid_prefix_cache is not None:
                self.hybrid_prefix_cache = hybrid_prefix_cache
            elif bool(enable_hybrid_prefix_cache):
                self.hybrid_prefix_cache = HybridPrefixCache(max_entries=32, offload_cpu="auto")

        self.prefiller = ChunkedPrefillRunner(
            self.model,
            device=self.device,
            chunk_size=self.chunk_size,
            model_adapter=self.adapter,
            paged_backend=(
                self.backend
                if (isinstance(self.backend, PagedRadixBackend) and not isinstance(self.backend, HybridPagedRecurrentBackend))
                else None
            ),
            hybrid_prefix_cache=self.hybrid_prefix_cache,
        )

        # Persistent cross-call executor & static cache for zero-recapture multi-call / multi-turn `.generate()`.
        self._persistent_executor: Any | None = None
        self._persistent_cache: Any | None = None
        self._persistent_exec_key: tuple[Any, ...] | None = None
        self._has_logged_plan_for_key: tuple[Any, ...] | None = None

        # vLLM-style true `t=0` eager allocation of fixed recurrent/conv pools from profiled specs.
        if (
            (not pool_allow_grow)
            and prealloc_rec_slots > 0
            and self.unified_pool_budget is not None
            and getattr(self.unified_pool_budget, "rec_state_specs", None)
            and hasattr(self.backend, "preallocate_empty_cache")
        ):
            _t_p = time.perf_counter()
            try:
                pre_c = self.backend.preallocate_empty_cache(
                    self.unified_pool_budget.rec_state_specs,
                    cap_b=prealloc_rec_slots,
                )
                if pre_c is not None:
                    self._persistent_cache = pre_c
            except Exception:
                self._persistent_cache = None
            _init_phases["t0_alloc"] = time.perf_counter() - _t_p

        _init_total = time.perf_counter() - _t_init0
        self.init_profile: dict[str, float] = {k: round(v, 3) for k, v in _init_phases.items()}
        self.init_profile["total"] = round(_init_total, 3)
        if _init_total >= 2.0 or os.environ.get("CELERIS_PROFILE_INIT", "0").strip() == "1":
            _top = sorted(_init_phases.items(), key=lambda kv: -kv[1])
            _bits = [f"{k}={v:.2f}s" for k, v in _top if v >= 0.05][:5]
            _top_s = ", ".join(_bits) if _bits else "fast"
            print(f"[celeris] init={_init_total:.2f}s | top: {_top_s}", flush=True)

        self.last_plan: ExecutionPlan | None = None
        self.last_decoder: ContinuousBatchDecoder | None = None
        self.last_stats: dict[str, Any] = {}
        self._managed_caches: list[Any] = []
        self._closed: bool = False
        self._logged_generate_bypasses: set[tuple[str, ...]] = set()
        self._small_gen_streak: int = 0
        self._logged_fragmentation_warn: bool = False
        self.bypassed_components: list[str] = self._collect_and_report_init_bypasses(
            raw_num_blocks=num_blocks,
            raw_vram_util=vram_utilization,
            raw_batch_ctl=_raw_batch_ctl,
            raw_backend=backend,
            raw_enable_hybrid_prefix=enable_hybrid_prefix_cache,
        )
        from celeris.model_spec import inspect_model_geometry

        _ub = self.unified_pool_budget
        self.geometry = inspect_model_geometry(
            self.adapter,
            kv_dtype=self.kv_dtype,
            device=self.device,
            measured_rec_bytes=float(getattr(_ub, "measured_rec_bytes_per_slot", 0.0) or 0.0),
            rec_state_specs=getattr(_ub, "rec_state_specs", None),
            live_verified=bool(getattr(_ub, "measured_rec_bytes_per_slot", 0.0) or getattr(_ub, "rec_state_specs", None)),
        )

    def _collect_and_report_init_bypasses(
        self,
        *,
        raw_num_blocks: int | None,
        raw_vram_util: Any,
        raw_batch_ctl: Any,
        raw_backend: Any,
        raw_enable_hybrid_prefix: bool,
    ) -> list[str]:
        """Always print which engine components/safeguards are disabled when caller bypasses defaults."""
        disabled: list[str] = []
        if raw_backend is not None:
            disabled.append(f"cache_backend(custom={type(raw_backend).__name__} replaces managed KV/Rec pool)")
        elif not self.use_paged_cache:
            disabled.append("paged_kv(use_paged_cache=False disables PagedRadix KV + Full CUDA Graph)")
        else:
            if raw_num_blocks is not None and int(raw_num_blocks) > 0:
                disabled.append(f"vram_pool(num_blocks={int(raw_num_blocks)} disables auto unified pool scaling)")
            if raw_vram_util is None:
                disabled.append("vram_pool(vram_utilization=None disables t=0 fixed pool)")
        if not self._chunk_size_auto:
            disabled.append(f"prefill_chunk(chunk_size={self.chunk_size} disables VRAM-aware auto sizing)")
        if raw_batch_ctl in (None, False, "none") and bool(os.environ.get("VR_EVAL_BS_CTRL", "").strip()):
            disabled.append("scheduler_bs(batch_ctl disabled -> no live Scheduler upshift)")
        if self._explicit_batch_override is not None:
            disabled.append(f"scheduler_bs(fixed batch_size={self._explicit_batch_override} bypasses live upshift)")
        if self._explicit_max_batch_override > 0:
            disabled.append(f"scheduler_bs(max_batch_size={self._explicit_max_batch_override} caps upshift)")
        if self.perf_mode != "auto":
            disabled.append(f"cuda_graph(perf_mode={self.perf_mode!r} disables auto Full CUDA Graph)")
        if not self.verify_parity:
            disabled.append("parity_gate(1-step numerical parity verification disabled)")
        if (
            not raw_enable_hybrid_prefix
            and bool(getattr(self.adapter, "is_hybrid_attn", False))
            and self.hybrid_prefix_cache is None
        ):
            disabled.append("hybrid_prefix_cache(disabled)")
        if disabled:
            reason_s = f" | reason={self.override.reason!r}" if (self.override and self.override.reason) else ""
            print(f"[celeris][BYPASS] Disabled engine components: {', '.join(disabled)}{reason_s}", flush=True)
        return disabled

    def _report_generate_bypasses(
        self,
        *,
        prefill_fn: Any,
        prefill_batch_fn: Any,
        step_hook: Any,
        has_before_step: bool,
        eff_bs_override: int | None,
        length_sort: bool,
        has_queue_sort_key: bool = False,
    ) -> list[str]:
        """Print once per unique bypass signature which `.generate()` safeguards are bypassed."""
        disabled: list[str] = []
        if prefill_fn is not None and prefill_batch_fn is None:
            disabled.append(
                "prefill_engine(custom prefill_fn bypasses ChunkedPrefillRunner auto-chunk/OOM-halving, "
                "Radix/HybridPrefixCache & batched prefill -> caller owns prefill VRAM & cache lifecycle)"
            )
        elif prefill_batch_fn is not None:
            disabled.append(
                "prefill_engine(custom prefill_batch_fn bypasses ChunkedPrefillRunner auto-chunk/OOM-halving "
                "& engine prefix cache -> caller owns prefill VRAM & cache lifecycle)"
            )
        if step_hook is not None and has_before_step:
            disabled.append("full_cuda_graph(step_hook.on_before_step disables Full CUDA Graph)")
        if eff_bs_override is not None and self.batch_ctl is not None:
            disabled.append(
                f"init_batch_size(explicit batch_size={eff_bs_override} overrides auto starting BS; "
                "EvalBatchClient still scales dynamically)"
            )
        if not length_sort and not has_queue_sort_key:
            disabled.append("length_sort(disabled -> higher decode padding / tail waste)")
        if disabled:
            sig = tuple(disabled)
            if sig not in self._logged_generate_bypasses:
                self._logged_generate_bypasses.add(sig)
                print(f"[celeris][BYPASS] generate() disabled safeguards: {', '.join(disabled)}", flush=True)
        return disabled

    def _compute_hook_signature(self) -> tuple[Any, ...]:
        """Fast structural fingerprint of all live forward/pre-forward hooks across `model` + `inner`."""
        sig: list[tuple[str, int, bool]] = []
        seen_ids: set[int] = set()
        for root in (self.model, getattr(self.adapter, "inner", None)):
            if root is None or not hasattr(root, "named_modules"):
                continue
            for name, mod in root.named_modules():
                mid = id(mod)
                if mid in seen_ids:
                    continue
                seen_ids.add(mid)
                fh = getattr(mod, "_forward_hooks", None)
                if fh:
                    for cb in fh.values():
                        sig.append((name, id(cb), bool(getattr(cb, "_celeris_graph_safe", False))))
                fph = getattr(mod, "_forward_pre_hooks", None)
                if fph:
                    for cb in fph.values():
                        sig.append((f"pre:{name}", id(cb), bool(getattr(cb, "_celeris_graph_safe", False))))
        return tuple(sig)

    def _release_persistent_state(self) -> None:
        if self._persistent_executor is not None:
            try:
                self._persistent_executor.close()
            except Exception:
                pass
            self._persistent_executor = None
        if self._persistent_cache is not None:
            try:
                if hasattr(self._persistent_cache, "release_all"):
                    self._persistent_cache.release_all()
            except Exception:
                pass
            self._persistent_cache = None
        self._persistent_exec_key = None
        if getattr(self.device, "type", str(self.device)).lower().startswith("cuda"):
            try:
                import torch  # type: ignore[import-not-found]

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    def create_cache(
        self,
        name: str = "engine_cache",
        *,
        max_entries: int = 64,
        max_bytes: int | None = None,
        offload_cpu: bool = True,
    ) -> Any:
        """Create a Pythonic dict-like `ManagedLRUCache` governed by the engine's global GC arena.

        Automatically offloads GPU tensors/caches to CPU, accounts exact bytes, participates in
        cross-cache LRU GC under Host-RAM pressure, and clears automatically on `eng.close()`.
        """
        from celeris.memory import ManagedLRUCache

        c = ManagedLRUCache(
            name=name,
            max_entries=max_entries,
            max_bytes=max_bytes,
            offload_cpu=offload_cpu,
        )
        self._managed_caches.append(c)
        return c

    def patch_scope(self, label: str = "engine_patch") -> Any:
        """Return a `with`-scoped `HookPatchScope` for deterministic LIFO hook & patch cleanup."""
        from celeris.memory import HookPatchScope

        return HookPatchScope(label=label)

    def memory_stats(self) -> dict[str, int]:
        """Return live process-wide `GlobalMemoryArena` GC and CPU cache budget telemetry."""
        from celeris.memory import get_memory_arena

        return get_memory_arena().stats()

    def gc(self, *, clear_all: bool = False, include_cuda: bool = False) -> dict[str, int]:
        """Run an explicit GC sweep across managed caches (and optionally flush CUDA cache)."""
        from celeris.memory import gc_collect_memory

        return gc_collect_memory(clear_all=clear_all, include_cuda=include_cuda)

    def __enter__(self) -> "InferenceEngine":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def __del__(self) -> None:
        _lk_k = getattr(self, "_gpu_lock_key", None)
        if _lk_k is not None:
            self._gpu_lock_key = None
            try:
                from celeris.gpu_lock import release_gpu_lock

                release_gpu_lock(_lk_k)
            except Exception:
                pass
        if not getattr(self, "_closed", True):
            has_live = (
                getattr(self, "_persistent_executor", None) is not None
                or getattr(self, "_persistent_cache", None) is not None
                or bool(getattr(self, "_managed_caches", None))
                or getattr(self, "_gpu_lock_key", None) is not None
            )
            if has_live:
                try:
                    from celeris.memory import _emit_leak_warning

                    _emit_leak_warning(
                        "InferenceEngine garbage-collected without calling `.close()` or using `with Celeris(...) as eng:`!"
                    )
                except Exception:
                    pass
                try:
                    self.close()
                except Exception:
                    pass

    def close(self) -> None:
        """Cleanly release persistent CUDA Graphs, static pools, managed caches, and attention overrides."""
        self._closed = True
        _lk_k = getattr(self, "_gpu_lock_key", None)
        if _lk_k is not None:
            self._gpu_lock_key = None
            try:
                from celeris.gpu_lock import release_gpu_lock

                release_gpu_lock(_lk_k)
            except Exception:
                pass
        for mc in self._managed_caches:
            try:
                mc.clear()
            except Exception:
                pass
        self._managed_caches.clear()
        self._release_persistent_state()
        _last_dec = self.last_decoder
        self.last_decoder = None
        if _last_dec is not None:
            _last_ex = getattr(_last_dec, "executor", None)
            if _last_ex is not None and hasattr(_last_ex, "close"):
                try:
                    _last_ex.close()
                except Exception:
                    pass
            try:
                _last_dec.executor = None
            except Exception:
                pass
        self.last_plan = None
        if self.batch_ctl is not None:
            set_hard = getattr(self.batch_ctl, "set_hard_max_batch", None)
            if callable(set_hard):
                try:
                    set_hard(0, step=0, phase="close", fixed_pool=False)
                except TypeError:
                    try:
                        set_hard(0, step=0, phase="close")
                    except TypeError:
                        try:
                            set_hard(0, phase="close")
                        except TypeError:
                            try:
                                set_hard(0)
                            except Exception:
                                pass
                except Exception:
                    pass
        if self.hybrid_prefix_cache is not None:
            try:
                self.hybrid_prefix_cache.clear()
            except Exception:
                pass
        try:
            clear_fn = self.backend.clear
            if "release_pools" in inspect.signature(clear_fn).parameters:
                clear_fn(release_pools=True)  # type: ignore[call-arg]
            else:
                clear_fn()
            if self._owns_backend and isinstance(self.backend, PagedRadixBackend):
                bp = getattr(self.backend, "block_pool", None)
                if bp is not None:
                    bp.k_pool.clear()
                    bp.v_pool.clear()
        except Exception:
            pass

    def _normalize_prompts(
        self,
        prompts: Any,
        *,
        pad_id: int,
        allow_custom: bool = False,
    ) -> tuple[list[tuple[int, str, Any]], bool, bool]:
        """Normalize input prompts into `[(orig_idx, kind, payload)]`.

        Handles `str`, `list[str]`, `Tensor`, `list[Tensor]`, `list[list[int]]`, `dict`, AND
        `collections.abc.Mapping` (including `transformers` v5 `BatchEncoding` from `apply_chat_template`).
        Returns `(items, is_single, default_return_text)`.
        """
        import torch  # type: ignore[import-not-found]

        if isinstance(prompts, str):
            return [(0, "text", prompts)], True, True
        if hasattr(prompts, "prompt_ids") and not isinstance(prompts, Mapping):
            return [(0, "custom", prompts)], True, (self.tokenizer is not None)
        if isinstance(prompts, Mapping):
            # Unpack batched pure-text Mapping / BatchEncoding (`input_ids` 2D with B > 1) cleanly.
            inp = prompts.get("input_ids")
            only_text_keys = set(prompts.keys()).issubset({"input_ids", "attention_mask", "token_type_ids"})
            if only_text_keys and isinstance(inp, torch.Tensor) and inp.ndim == 2 and int(inp.shape[0]) > 1:
                am = prompts.get("attention_mask")
                rows: list[tuple[int, str, Any]] = []
                for idx in range(int(inp.shape[0])):
                    raw = inp[idx].tolist()
                    if isinstance(am, torch.Tensor) and am.ndim == 2 and int(am.shape[0]) == int(inp.shape[0]):
                        mask_row = am[idx].tolist()
                        ids = [int(t) for t, m in zip(raw, mask_row) if int(m) != 0] or [int(x) for x in raw]
                    else:
                        start = 0
                        while start < len(raw) - 1 and int(raw[start]) == pad_id:
                            start += 1
                        ids = [int(x) for x in raw[start:]]
                    rows.append((idx, "ids", ids))
                return rows, False, (self.tokenizer is not None)
            if only_text_keys and isinstance(inp, (list, tuple)) and inp and isinstance(inp[0], (list, tuple)):
                rows = [(i, "ids", [int(x) for x in row]) for i, row in enumerate(inp)]
                return rows, False, (self.tokenizer is not None)
            return [(0, "dict", dict(prompts))], True, (self.tokenizer is not None)
        if isinstance(prompts, torch.Tensor):
            if prompts.ndim == 1:
                ids = [int(x) for x in prompts.tolist() if int(x) != pad_id] or [int(x) for x in prompts.tolist()]
                return [(0, "ids", ids)], True, False
            if prompts.ndim == 2:
                rows = []
                for idx in range(int(prompts.shape[0])):
                    raw = prompts[idx].tolist()
                    # Strip leading pad tokens (HF left-padding convention)
                    start = 0
                    while start < len(raw) - 1 and int(raw[start]) == pad_id:
                        start += 1
                    rows.append((idx, "ids", [int(x) for x in raw[start:]]))
                return rows, False, False
            raise ValueError(f"Unsupported tensor prompt ndim={prompts.ndim}; expected 1D or 2D")

        seq = list(prompts)
        if not seq:
            return [], False, (self.tokenizer is not None)
        first = seq[0]
        if isinstance(first, str):
            return [(i, "text", s) for i, s in enumerate(seq)], False, (self.tokenizer is not None)
        if isinstance(first, Mapping):
            return [(i, "dict", dict(d)) for i, d in enumerate(seq)], False, (self.tokenizer is not None)
        if isinstance(first, torch.Tensor):
            rows = []
            for i, t in enumerate(seq):
                flat = t.reshape(-1).tolist()
                rows.append((i, "ids", [int(x) for x in flat]))
            return rows, False, False
        if isinstance(first, (list, tuple)):
            return [(i, "ids", [int(x) for x in row]) for i, row in enumerate(seq)], False, False
        if isinstance(first, int):
            return [(0, "ids", [int(x) for x in seq])], True, False
        if allow_custom or hasattr(first, "prompt_ids"):
            return [(i, "custom", it) for i, it in enumerate(seq)], False, (self.tokenizer is not None)
        raise TypeError(f"Unsupported prompt element type: {type(first).__name__}")

    def generate(
        self,
        prompts: Any,
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        do_sample: bool | None = None,
        top_p: float = 1.0,
        top_k: int = 0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        logits_processor: Callable[[int, Any, list[Any]], Any] | None = None,
        batch_size: int | None = None,
        batch_override: int | None = None,
        max_active_tokens: int = 0,
        length_sort: bool = True,
        eos_token_id: int | Sequence[int] | None = None,
        pad_token_id: int | None = None,
        add_special_tokens: bool = True,
        skip_special_tokens: bool = True,
        return_text: bool | None = None,
        return_details: bool = False,
        seeds: Sequence[int] | None = None,
        prefill_fn: Callable[[Any], PrefilledSlot] | None = None,
        prefill_batch_fn: Callable[[list[Any]], list[PrefilledSlot]] | None = None,
        prefill_batch_max_tokens: int = 0,
        step_hook: DecodeHook | None = None,
        attn_intervention: Any | None = None,
        on_finish: Callable[[Any], None] | None = None,
        on_finish_next: Callable[[Any], Any] | None = None,
        queue_sort_key: Callable[[Any], Any] | None = None,
        async_on_finish: bool = True,
        wave0_ramp_cap: int = 0,
        phase: str = "generate",
    ) -> Any:
        """Generate continuations for one or many prompts, preserving exact input order.

        Return type:
          - `return_details=True`: `GenerationResult` (for single input) or `list[GenerationResult]`
          - `return_text=True` (default when `prompts` are strings with `tokenizer`): `str` or `list[str]`
          - Otherwise: `list[int]` (single) or `list[list[int]]` (batch) of generated token IDs
        """
        import torch  # type: ignore[import-not-found]

        eos_ids = _infer_eos_ids(self.model, self.tokenizer, eos_token_id)
        pad_id = _infer_pad_id(self.model, self.tokenizer, pad_token_id, eos_ids)
        eff_temp = 0.0 if (do_sample is False) else float(temperature)
        if do_sample is True and eff_temp <= 0.0:
            eff_temp = 1.0

        norm_items, is_single, default_ret_text = self._normalize_prompts(
            prompts, pad_id=pad_id, allow_custom=(prefill_fn is not None)
        )
        if not norm_items:
            return []

        want_text = default_ret_text if return_text is None else bool(return_text)
        if want_text and self.tokenizer is None and not return_details:
            raise ValueError("`return_text=True` requires passing `tokenizer` to InferenceEngine")

        seed_map: dict[int, int] = {}
        if seeds is not None:
            for i, sd in enumerate(seeds):
                if sd is not None:
                    seed_map[i] = int(sd)

        prefix_hits: dict[int, int] = {}
        _hpc = self.hybrid_prefix_cache
        _hpc_hits0 = int(getattr(_hpc, "hits", 0)) if _hpc is not None else 0
        _hpc_misses0 = int(getattr(_hpc, "misses", 0)) if _hpc is not None else 0

        def _prepare_item(entry: tuple[int, str, Any]) -> dict[str, Any]:
            idx, kind, raw = entry
            if kind == "text":
                if self.tokenizer is None:
                    raise ValueError("Text prompts require passing `tokenizer` to InferenceEngine")
                enc = self.tokenizer(raw, add_special_tokens=add_special_tokens, return_attention_mask=False)
                ids = [int(x) for x in enc["input_ids"]]
                return {
                    "idx": idx,
                    "prompt_ids": ids,
                    "input_ids": torch.tensor([ids], dtype=torch.long),
                }
            if kind == "ids":
                ids = list(raw)
                return {
                    "idx": idx,
                    "prompt_ids": ids,
                    "input_ids": torch.tensor([ids], dtype=torch.long),
                }
            # kind == "dict": multimodal, BatchEncoding, or declarative prompt dict
            d = dict(raw)
            d["idx"] = idx
            if "input_ids" not in d and "inputs_embeds" not in d:
                raw_txt = d.get("prompt") if isinstance(d.get("prompt"), str) else d.get("text")
                if isinstance(raw_txt, str):
                    if self.tokenizer is None:
                        raise ValueError("Dict prompts with `prompt`/`text` string require passing `tokenizer` to InferenceEngine")
                    enc = self.tokenizer(raw_txt, add_special_tokens=add_special_tokens, return_attention_mask=False)
                    ids = [int(x) for x in enc["input_ids"]]
                    d["prompt_ids"] = ids
                    d["input_ids"] = torch.tensor([ids], dtype=torch.long)
                elif isinstance(d.get("prompt_ids"), (list, tuple)):
                    ids = [int(x) for x in d["prompt_ids"]]
                    d["prompt_ids"] = ids
                    d["input_ids"] = torch.tensor([ids], dtype=torch.long)
            if "input_ids" in d and not isinstance(d["input_ids"], torch.Tensor):
                t_ids = torch.tensor(d["input_ids"], dtype=torch.long)
                d["input_ids"] = t_ids.unsqueeze(0) if t_ids.ndim == 1 else t_ids
            elif "input_ids" in d and isinstance(d["input_ids"], torch.Tensor) and d["input_ids"].ndim == 1:
                d["input_ids"] = d["input_ids"].unsqueeze(0)
            if "input_ids" in d and "prompt_ids" not in d:
                d["prompt_ids"] = [int(x) for x in d["input_ids"].reshape(-1).tolist()]
            return d

        def _default_prefill(prep: dict[str, Any]) -> PrefilledSlot:
            idx = int(prep["idx"])
            pids = prep.get("prompt_ids")
            inp_ids = prep.get("input_ids")
            inp_emb = prep.get("inputs_embeds")
            pos_ids = prep.get("position_ids")
            rope_delta = int(prep.get("rope_delta", 0))
            pkey = prep.get("prefix_key")
            vision_spans: dict[str, list[tuple[int, int]]] | None = None

            # Auto-encode vision features (image/video) for native early-fusion VLMs (Qwen3.5-VL, LFM2-VL, LFM3-VL)
            if (
                inp_emb is None
                and inp_ids is not None
                and (prep.get("pixel_values") is not None or prep.get("pixel_values_videos") is not None)
                and hasattr(self.adapter, "build_multimodal_inputs_embeds")
            ):
                with torch.no_grad():
                    inp_emb, vision_spans = self.adapter.build_multimodal_inputs_embeds(
                        inp_ids,
                        pixel_values=prep.get("pixel_values"),
                        image_grid_thw=prep.get("image_grid_thw"),
                        spatial_shapes=prep.get("spatial_shapes"),
                        pixel_attention_mask=prep.get("pixel_attention_mask"),
                        pixel_values_videos=prep.get("pixel_values_videos"),
                        video_grid_thw=prep.get("video_grid_thw"),
                    )

            # Auto-compute 3D M-RoPE for multimodal VLM dicts if grid_thw is supplied
            if (
                self.adapter.is_mrope
                and pos_ids is None
                and inp_ids is not None
                and (prep.get("image_grid_thw") is not None or prep.get("video_grid_thw") is not None)
            ):
                pos_ids, rd_t = self.adapter.compute_prefill_mrope(
                    inp_ids.to(self.device),
                    image_grid_thw=(
                        prep["image_grid_thw"].to(self.device)
                        if prep.get("image_grid_thw") is not None
                        else None
                    ),
                    video_grid_thw=(
                        prep["video_grid_thw"].to(self.device)
                        if prep.get("video_grid_thw") is not None
                        else None
                    ),
                    mm_token_type_ids=(
                        prep["mm_token_type_ids"].to(self.device)
                        if prep.get("mm_token_type_ids") is not None
                        else None
                    ),
                )
                rope_delta = int(rd_t.reshape(-1)[0].item())

            if pkey is None and pids is not None:
                m_spans = prep.get("media_spans")
                if m_spans:
                    pkey = make_multimodal_prefix_key(pids, media_spans=m_spans)
                elif prep.get("pixel_values") is not None or prep.get("pixel_values_videos") is not None:
                    pv_hash = prep.get("pixel_values") if prep.get("pixel_values") is not None else prep.get("pixel_values_videos")
                    g_hash = (
                        prep.get("image_grid_thw")
                        if prep.get("image_grid_thw") is not None
                        else (
                            prep.get("spatial_shapes")
                            if prep.get("spatial_shapes") is not None
                            else prep.get("video_grid_thw")
                        )
                    )
                    mhash = hash_media_tensor(
                        pv_hash,
                        grid_thw=(g_hash.tolist() if g_hash is not None else None),
                    )
                    pkey = (mhash, *pids)
                else:
                    pkey = pids

            res = self.prefiller.prefill(
                input_ids=inp_ids if inp_emb is None else None,
                inputs_embeds=inp_emb,
                position_ids=pos_ids,
                rope_delta=rope_delta,
                prefix_key=pkey,
            )
            prefix_hits[idx] = int(res.prefix_hit_tokens)
            aux: dict[str, Any] = {"rope_delta": res.rope_delta}
            if vision_spans is not None:
                aux["vision_spans"] = vision_spans
            if pkey is not None:
                aux["prefix_key"] = pkey
            if pids is not None:
                aux["prompt_ids"] = list(pids)
            return PrefilledSlot(
                item=(idx, "dict", prep),
                item_key=idx,
                h_last=res.h_last,
                prompt_len=res.prompt_len,
                prompt_kept_kv=float(res.prompt_len),
                payload=res.kv_payload,
                rng_seed=seed_map.get(idx),
                max_new_tokens=(int(prep["max_new_tokens"]) if prep.get("max_new_tokens") is not None else None),
                aux=aux,
            )

        _default_prefill._celeris_default_prefill = True  # type: ignore[attr-defined]

        def _default_prefill_batch(preps: list[dict[str, Any]]) -> list[PrefilledSlot]:
            # Micro-batch ALL pure text/IDs prompts (PagedRadix, text-only M-RoPE, Hybrid + HybridPrefixCache!)
            if len(preps) <= 1 or not all(
                p.get("input_ids") is not None
                and p.get("inputs_embeds") is None
                and p.get("position_ids") is None
                and p.get("pixel_values") is None
                and p.get("image_grid_thw") is None
                and p.get("video_grid_thw") is None
                and not p.get("media_spans")
                for p in preps
            ):
                return [_default_prefill(p) for p in preps]
            pkeys = [p.get("prefix_key") or p.get("prompt_ids") for p in preps]
            batch_res = self.prefiller.prefill_batch(
                [p["input_ids"] for p in preps],
                pad_id=pad_id,
                prefix_keys=pkeys,
            )
            slots_out: list[PrefilledSlot] = []
            for p, res in zip(preps, batch_res):
                idx = int(p["idx"])
                pids = p.get("prompt_ids")
                pkey = p.get("prefix_key") or pids
                prefix_hits[idx] = int(res.prefix_hit_tokens)
                aux: dict[str, Any] = {"rope_delta": res.rope_delta}
                if pkey is not None:
                    aux["prefix_key"] = pkey
                if pids is not None:
                    aux["prompt_ids"] = list(pids)
                slots_out.append(
                    PrefilledSlot(
                        item=(idx, "dict", p),
                        item_key=idx,
                        h_last=res.h_last,
                        prompt_len=res.prompt_len,
                        prompt_kept_kv=float(res.prompt_len),
                        payload=res.kv_payload,
                        rng_seed=seed_map.get(idx),
                        max_new_tokens=(int(p["max_new_tokens"]) if p.get("max_new_tokens") is not None else None),
                        aux=aux,
                    )
                )
            return slots_out

        _default_prefill_batch._celeris_packed_varlen = bool(self.prefiller.uses_packed_varlen)  # type: ignore[attr-defined]

        # Restore initial preallocate_rec_slots when pools are empty (avoids staying stuck after a prior OOM shrink).
        if (
            self._initial_preallocate_rec_slots > 0
            and self._persistent_cache is None
            and hasattr(self.backend, "preallocate_rec_slots")
            and int(getattr(self.backend, "preallocate_rec_slots", 0) or 0) < self._initial_preallocate_rec_slots
        ):
            self.backend.preallocate_rec_slots = int(self._initial_preallocate_rec_slots)

        # Persistent CUDA Graph / static-cache reuse key (invalidated immediately if hooks, intervention, or attn_impl change!)
        has_before_step = _method_overridden(step_hook, "on_before_step")
        hook_sig = self._compute_hook_signature()
        raw_attn_sig = _detect_attn_impl(self.model)
        # Normalize Celeris's own bound `"celeris_paged"` back to the saved original impl so
        # call #2 never spuriously invalidates call #1's persistent CUDA Graph executor!
        orig_impls = getattr(self.backend, "_orig_attn_impls", None)
        if raw_attn_sig == "celeris_paged" and orig_impls:
            attn_impl_sig = str(orig_impls[0][1] or "sdpa")
        else:
            attn_impl_sig = raw_attn_sig
        eff_perf_mode = (
            "piecewise"
            if (attn_intervention is not None and self.perf_mode in ("auto", "full"))
            else self.perf_mode
        )
        interv_sig = (
            (str(getattr(attn_intervention, "name", "")), id(attn_intervention))
            if attn_intervention is not None
            else None
        )
        exec_key = (eff_perf_mode, has_before_step, hook_sig, attn_impl_sig, interv_sig)
        if self._persistent_exec_key != exec_key:
            is_fixed_hybrid = bool(getattr(self.backend, "strict_fixed_slots", False))
            if self._persistent_exec_key is None and is_fixed_hybrid and self._persistent_cache is not None:
                # First `.generate()` after `t=0` eager fixed-pool pre-allocation: preserve the pool!
                self._persistent_exec_key = exec_key
            elif is_fixed_hybrid and self._persistent_cache is not None:
                # Hook/mode signature changed on a fixed-pool engine: reset executor graphs only, keep `t=0` pool!
                if self._persistent_executor is not None:
                    try:
                        self._persistent_executor.close()
                    except Exception:
                        pass
                    self._persistent_executor = None
                try:
                    self._persistent_cache.reset_empty(shrink_if_low_vram=False)
                except Exception:
                    self._release_persistent_state()
                self._persistent_exec_key = exec_key
            else:
                self._release_persistent_state()
                self._persistent_exec_key = exec_key

        # Auto-suppress repeated `log_plan` prints after the first `.generate()` call with the same plan key.
        eff_log_plan = bool(self.log_plan) and (self._has_logged_plan_for_key != exec_key)

        eff_buckets = self.cuda_graph_buckets
        if not self._explicit_cuda_graph_buckets:
            steady_cands: list[int] = []
            if batch_size is not None and int(batch_size) > 0:
                steady_cands.append(int(batch_size))
            if self._initial_preallocate_rec_slots > 0:
                steady_cands.append(self._initial_preallocate_rec_slots)
            missing_cands = [c for c in steady_cands if c not in eff_buckets]
            if missing_cands:
                eff_buckets = tuple(sorted((*eff_buckets, *missing_cands)))
                self.cuda_graph_buckets = eff_buckets
                if self._persistent_executor is not None and hasattr(self._persistent_executor, "register_exact_bucket"):
                    for c in missing_cands:
                        self._persistent_executor.register_exact_bucket(c)

        # Size DecodeConfig `max_new_tokens` to cover the largest per-item cap (while each slot still
        # stops at its exact own `item["max_new_tokens"]` via `slot_max_toks_gpu`!).
        eff_max_new = int(max_new_tokens)
        has_prefill_groups = False
        for _i, _k, _raw in norm_items:
            if isinstance(_raw, Mapping):
                _im = _raw.get("max_new_tokens")
                if _im is not None:
                    try:
                        eff_max_new = max(eff_max_new, int(_im))
                    except (TypeError, ValueError):
                        pass
                if _raw.get("prefill_group") is not None:
                    has_prefill_groups = True

        # Detect repeated micro-batch fragmentation (e.g. `for arm: for bench: eng.generate(12_items)`)
        # when the engine's pool has much larger capacity — surface once clearly on console!
        pool_cap_hint = max(
            int(getattr(self.backend, "preallocate_rec_slots", 0) or 0),
            int(getattr(self.batch_ctl, "batch_size", 0) or 0) if self.batch_ctl is not None else 0,
        )
        if len(norm_items) <= 24 and pool_cap_hint >= 48:
            self._small_gen_streak += 1
            if self._small_gen_streak >= 4 and not self._logged_fragmentation_warn:
                self._logged_fragmentation_warn = True
                print(
                    f"[celeris][BYPASS] Fragmented micro-batches detected ({self._small_gen_streak} consecutive "
                    f"generate() calls with <={len(norm_items)} items while pool holds {pool_cap_hint} slots): "
                    "fuse decode-compatible arms & benches into ONE generate() call using per-item "
                    "`max_new_tokens` + `prefill_group` to eliminate `sub=X/12` underutilization!",
                    flush=True,
                )
        else:
            self._small_gen_streak = 0

        # Proactive KVBlockPool lower-bound floor check BEFORE decode starts:
        # Prevents mid-run `KVBlockPoolExhaustedError` when a single prompt requires more blocks
        # than `pool.num_blocks` (e.g. prompt_len=4096 -> 256 blocks vs num_blocks=64).
        if isinstance(self.backend, PagedRadixBackend):
            bp = self.backend.block_pool
            blk_sz = max(1, int(bp.block_size))
            max_single_plen = 0
            for _i, _k, _raw in norm_items:
                pl_i = 0
                if _k == "ids":
                    pl_i = len(_raw)
                elif _k == "dict" and isinstance(_raw, Mapping):
                    if _raw.get("prompt_len") is not None:
                        try:
                            pl_i = int(_raw["prompt_len"])
                        except (TypeError, ValueError):
                            pl_i = 0
                    elif _raw.get("prompt_ids") is not None:
                        pl_i = len(_raw["prompt_ids"])
                    elif _raw.get("input_ids") is not None:
                        inp_i = _raw["input_ids"]
                        pl_i = int(inp_i.shape[-1]) if hasattr(inp_i, "shape") else len(inp_i)
                    elif isinstance(_raw.get("prompt"), str) and self.tokenizer is not None:
                        if len(_raw["prompt"]) > bp.num_blocks * blk_sz:
                            pl_i = len(self.tokenizer.encode(_raw["prompt"], add_special_tokens=bool(add_special_tokens)))
                elif _k == "text" and isinstance(_raw, str) and self.tokenizer is not None:
                    if len(_raw) > bp.num_blocks * blk_sz:
                        pl_i = len(self.tokenizer.encode(_raw, add_special_tokens=bool(add_special_tokens)))
                if pl_i > max_single_plen:
                    max_single_plen = pl_i

            if max_single_plen > 0:
                min_prompt_blks = (max_single_plen + blk_sz - 1) // blk_sz
                decode_headroom_toks = max(1, min(int(eff_max_new), 64))
                target_floor_blks = (max_single_plen + decode_headroom_toks + blk_sz - 1) // blk_sz
                if target_floor_blks > bp.num_blocks:
                    ok_exp, old_nb, new_nb = bp.ensure_min_blocks(target_floor_blks, allow_idle_expand=True)
                    if ok_exp and new_nb > old_nb:
                        self.num_blocks = int(new_nb)
                        if self._persistent_executor is not None:
                            try:
                                self._persistent_executor.invalidate()
                            except Exception:
                                pass
                        print(
                            f"[celeris][WARN][KV_POOL_FLOOR] Single prompt needs {min_prompt_blks}..{target_floor_blks} "
                            f"KV blocks (max_prompt_len={max_single_plen}, block_size={blk_sz}) > num_blocks={old_nb}; "
                            f"auto-expanded KVBlockPool {old_nb} -> {new_nb} blocks before decode.",
                            flush=True,
                        )
                    elif min_prompt_blks > bp.num_blocks:
                        from celeris.paged_radix import KVBlockPoolExhaustedError
                        from celeris.token_budget import read_process_vram_budget_gib

                        need_gib = (min_prompt_blks * bp.bytes_per_block) / float(1024 ** 3)
                        bgt = read_process_vram_budget_gib()
                        bgt_s = f"{bgt:.2f} GiB" if bgt is not None else "unset"
                        raise KVBlockPoolExhaustedError(
                            f"[KV_POOL_FLOOR] Single prompt requires {min_prompt_blks} KV blocks "
                            f"(max_prompt_len={max_single_plen}, block_size={blk_sz}, ~{need_gib:.2f} GiB), "
                            f"exceeding KVBlockPool capacity {bp.num_blocks} blocks and safe expansion headroom "
                            f"(VR_VRAM_BUDGET_GB={bgt_s}). Shorten prompt_len / target_context_len or increase VRAM budget."
                        )
                    else:
                        print(
                            f"[celeris][WARN][KV_POOL_FLOOR] Tight KVBlockPool ({bp.num_blocks} blocks for "
                            f"max_prompt_len={max_single_plen}, target_floor={target_floor_blks}); "
                            "cannot safely expand further within VRAM budget — decode headroom may be limited.",
                            flush=True,
                        )

        cfg = DecodeConfig(
            max_new_tokens=eff_max_new,
            eos_ids=eos_ids,
            pad_id=pad_id,
            temperature=eff_temp,
            top_p=float(top_p),
            top_k=max(0, int(top_k or 0)),
            min_p=max(0.0, float(min_p or 0.0)),
            repetition_penalty=float(repetition_penalty or 1.0),
            logits_processor=logits_processor,
            phase=phase,
            perf_mode=eff_perf_mode,
            use_paged_cache=isinstance(self.backend, PagedRadixBackend),
            kv_dtype=self.kv_dtype,
            paged_block_size=self.block_size,
            paged_num_blocks=self.num_blocks,
            chunked_prefill_size=self.prefiller._effective_chunk_size(),
            cuda_graph_buckets=eff_buckets,
            verify_parity=self.verify_parity,
            parity_atol=self.parity_atol,
            speculative_draft_tokens=self.speculative_draft_tokens,
            speculative_max_ngram=self.speculative_max_ngram,
            prefetch_depth=self.prefetch_depth,
            async_on_finish=bool(async_on_finish),
            wave0_ramp_cap=int(wave0_ramp_cap),
            max_active_tokens=int(max_active_tokens),
            profiled_prefill_gib=float(getattr(self.unified_pool_budget, "profiled_prefill_gib", 0.0) or 0.0),
            log_plan=eff_log_plan,
        )

        # Wire persistent `executor`, `keep_executor_open`, and `initial_cache` where supported by decoder.
        dec_init_params = inspect.signature(ContinuousBatchDecoder.__init__).parameters
        dec_run_params = inspect.signature(ContinuousBatchDecoder.run).parameters
        dec_init_kw: dict[str, Any] = {}
        dec_run_kw: dict[str, Any] = {}
        persist_supported = False
        if "executor" in dec_init_params:
            dec_init_kw["executor"] = self._persistent_executor
            persist_supported = True
        elif "executor" in dec_run_params:
            dec_run_kw["executor"] = self._persistent_executor
            persist_supported = True
        if "keep_executor_open" in dec_init_params:
            dec_init_kw["keep_executor_open"] = True
            persist_supported = True
        elif "keep_executor_open" in dec_run_params:
            dec_run_kw["keep_executor_open"] = True
            persist_supported = True
        if "initial_cache" in dec_init_params:
            dec_init_kw["initial_cache"] = self._persistent_cache
        elif "initial_cache" in dec_run_params:
            dec_run_kw["initial_cache"] = self._persistent_cache
        if "hybrid_prefix_cache" in dec_init_params:
            dec_init_kw["hybrid_prefix_cache"] = self.hybrid_prefix_cache
        if "suppress_mode_log" in dec_init_params and self._has_logged_plan_for_key == exec_key:
            dec_init_kw["suppress_mode_log"] = True
        elif "suppress_mode_log" in dec_run_params and self._has_logged_plan_for_key == exec_key:
            dec_run_kw["suppress_mode_log"] = True

        decoder = ContinuousBatchDecoder(
            self.model,
            config=cfg,
            device=self.device,
            backend=self.backend,
            batch_ctl=self.batch_ctl,
            model_adapter=self.adapter,
            **dec_init_kw,
        )
        prealloc_cap = int(getattr(self.backend, "preallocate_rec_slots", 0) or 0)
        is_fixed_pool = (
            (isinstance(self.backend, PagedRadixBackend) and (not bool(self.backend.block_pool.allow_grow)))
            or bool(getattr(self.backend, "strict_fixed_slots", False))
        )
        eff_bs_override = (
            int(batch_override)
            if (batch_override is not None and int(batch_override) > 0)
            else (
                int(self._explicit_batch_override)
                if (self._explicit_batch_override is not None and self._explicit_batch_override > 0)
                else (int(batch_size) if (batch_size is not None and int(batch_size) > 0) else None)
            )
        )
        gen_bypasses = self._report_generate_bypasses(
            prefill_fn=prefill_fn,
            prefill_batch_fn=prefill_batch_fn,
            step_hook=step_hook,
            has_before_step=has_before_step,
            eff_bs_override=eff_bs_override,
            length_sort=bool(length_sort),
            has_queue_sort_key=(queue_sort_key is not None or has_prefill_groups),
        )
        if eff_bs_override is not None:
            init_bs = eff_bs_override
        elif is_fixed_pool and prealloc_cap > 0:
            init_bs = min(len(norm_items), prealloc_cap)
        elif self.batch_ctl is not None and int(getattr(self.batch_ctl, "batch_size", 0) or 0) > 0:
            init_bs = min(len(norm_items), int(getattr(self.batch_ctl, "batch_size")))
        else:
            init_bs = min(len(norm_items), 64)
        if queue_sort_key is None and has_prefill_groups:
            def _group_lpt_key(it_obj: Any) -> tuple[str, int]:
                if isinstance(it_obj, tuple) and len(it_obj) >= 3 and isinstance(it_obj[2], Mapping):
                    d_o = it_obj[2]
                elif isinstance(it_obj, Mapping):
                    d_o = it_obj
                else:
                    return ("", 0)
                g_s = str(d_o.get("prefill_group") or "")
                pl = int(d_o.get("prompt_len") or len(d_o.get("prompt_ids") or ()) or 0)
                return (g_s, -pl)

            queue_sort_key = _group_lpt_key

        prev_attn_interv = getattr(self.backend, "_attn_intervention", None)
        prev_active_items = getattr(self.backend, "_active_items_ref", ())
        if attn_intervention is not None:
            if hasattr(attn_intervention, "reset_stats"):
                attn_intervention.reset_stats()
            if not isinstance(self.backend, PagedRadixBackend):
                print(
                    f"[celeris][INTERVENTION][WARN] backend={type(self.backend).__name__} is not PagedRadixBackend; "
                    f"AttentionIntervention `{getattr(attn_intervention, 'name', '')}` only fires on paged FullAttn layers!",
                    flush=True,
                )
            _lset = getattr(attn_intervention, "_layer_set", None)
            _li_desc = f"layers={sorted(_lset)}" if _lset is not None else "layers=ALL_FULL_ATTN"
            print(
                f"[celeris][INTERVENTION] {getattr(attn_intervention, 'name', 'unnamed')} active "
                f"({_li_desc}, mode={eff_perf_mode}, continuous_batch=on)",
                flush=True,
            )
            self.backend._attn_intervention = attn_intervention
            self.backend._active_items_ref = ()

        try:
            if prefill_fn is not None:
                raw_list = [raw for _, _, raw in norm_items]
                eff_batch_fn = prefill_batch_fn if prefill_batch_fn is not None else getattr(prefill_fn, "prefill_batch_fn", None)
                finished = decoder.run(
                    raw_list,
                    prefill_fn=prefill_fn,
                    prefill_batch_fn=eff_batch_fn,
                    prefill_batch_max_tokens=int(prefill_batch_max_tokens),
                    init_batch_size=init_bs,
                    step_hook=step_hook,
                    on_finish=on_finish,
                    on_finish_next=on_finish_next,
                    queue_sort_key=queue_sort_key,
                    **dec_run_kw,
                )
                if on_finish_next is not None or len(finished) != len(raw_list):
                    ordered = finished
                else:
                    # Restore exact input order when `item_key` is 0..N-1 ints OR `slot.item` maps uniquely by id.
                    by_int_key: dict[int, Any] = {}
                    all_int_keys = True
                    for f in finished:
                        if isinstance(f.item_key, int) and not isinstance(f.item_key, bool):
                            by_int_key[f.item_key] = f
                        else:
                            all_int_keys = False
                            break
                    if all_int_keys and len(by_int_key) == len(raw_list) and all(i in by_int_key for i in range(len(raw_list))):
                        ordered = [by_int_key[i] for i in range(len(raw_list))]
                    else:
                        pos_by_id = {id(raw): i for i, raw in enumerate(raw_list)}
                        if len(pos_by_id) == len(raw_list) and all(id(f.item) in pos_by_id for f in finished):
                            ordered = sorted(finished, key=lambda f: pos_by_id[id(f.item)])
                        else:
                            ordered = finished
            else:
                run_items = norm_items
                if length_sort and len(norm_items) > 1:
                    def _prompt_len_hint(entry: tuple[int, str, Any]) -> int:
                        _, kind, raw = entry
                        if kind == "text":
                            return len(raw)
                        if kind == "ids":
                            return len(raw)
                        if kind == "dict":
                            if "input_ids" in raw and hasattr(raw["input_ids"], "__len__"):
                                inp = raw["input_ids"]
                                return int(inp.shape[-1]) if hasattr(inp, "shape") else len(inp)
                            if "prompt_ids" in raw:
                                return len(raw["prompt_ids"])
                        return 0

                    run_items = sorted(norm_items, key=lambda e: (-_prompt_len_hint(e), e[0]))
                use_default_batch = prefill_batch_fn is None
                finished = decoder.run(
                    run_items,
                    prefill_fn=_default_prefill,
                    prefill_batch_fn=(
                        prefill_batch_fn
                        if prefill_batch_fn is not None
                        else (_default_prefill_batch if use_default_batch else None)
                    ),
                    prefill_batch_max_tokens=int(prefill_batch_max_tokens),
                    prepare_fn=_prepare_item,
                    init_batch_size=init_bs,
                    step_hook=step_hook,
                    on_finish=on_finish,
                    on_finish_next=on_finish_next,
                    queue_sort_key=queue_sort_key,
                    **dec_run_kw,
                )
                if on_finish_next is not None:
                    ordered = finished
                else:
                    by_idx = {int(f.item_key): f for f in finished}
                    ordered = [by_idx[i] for i in range(len(norm_items))]
        except BaseException:
            dec_exec = getattr(decoder, "executor", None)
            dec_cache = getattr(decoder, "last_cache", None)
            if dec_exec is not None:
                if dec_exec is not self._persistent_executor:
                    try:
                        dec_exec.close()
                    except Exception:
                        pass
                elif dec_cache is not None:
                    try:
                        dec_exec.invalidate()
                    except Exception:
                        pass
            if self._persistent_executor is not None and getattr(self._persistent_executor, "_closed", False):
                self._persistent_executor = None
            if dec_cache is not None:
                try:
                    if hasattr(dec_cache, "release_all"):
                        dec_cache.release_all()
                except Exception:
                    pass
                decoder.last_cache = None
                if self._persistent_cache is dec_cache:
                    self._persistent_cache = None
            try:
                self.backend.clear()
            except Exception:
                pass
            raise
        finally:
            self.backend._attn_intervention = prev_attn_interv
            self.backend._active_items_ref = prev_active_items

        if persist_supported:
            if self._persistent_executor is not None and self._persistent_executor is not decoder.executor:
                try:
                    self._persistent_executor.close()
                except Exception:
                    pass
            self._persistent_executor = decoder.executor
            retained = (
                getattr(decoder, "retained_cache", None)
                if getattr(decoder, "retained_cache", None) is not None
                else (
                    getattr(decoder, "_retained_cache", None)
                    if getattr(decoder, "_retained_cache", None) is not None
                    else getattr(decoder, "last_cache", None)
                )
            )
            self._persistent_cache = retained
            decoder.last_cache = None
            decoder._initial_cache = None
        else:
            _ex_tmp = getattr(decoder, "executor", None)
            if _ex_tmp is not None and _ex_tmp is not self._persistent_executor and hasattr(_ex_tmp, "close"):
                try:
                    _ex_tmp.close()
                except Exception:
                    pass

        self._has_logged_plan_for_key = exec_key
        self.last_decoder = decoder
        self.last_plan = decoder.last_plan
        run_stats_out = dict(decoder.last_run_stats)
        tot_pref_hit_toks = sum(prefix_hits.values())
        if _hpc is not None:
            dh_hits = max(0, int(getattr(_hpc, "hits", 0)) - _hpc_hits0)
            dh_misses = max(0, int(getattr(_hpc, "misses", 0)) - _hpc_misses0)
            n_hit_items = sum(1 for v in prefix_hits.values() if int(v) > 0)
            eff_h_hits = max(dh_hits, n_hit_items)
            eff_h_lookups = max(dh_hits + dh_misses, len(prefix_hits))
            run_stats_out["hybrid_prefix_hits"] = eff_h_hits
            run_stats_out["hybrid_prefix_hit_tokens"] = tot_pref_hit_toks
            if int(run_stats_out.get("radix_prefix_hits", 0) or 0) == 0 and eff_h_hits > 0:
                run_stats_out["radix_prefix_hits"] = eff_h_hits
                run_stats_out["radix_prefix_lookups"] = eff_h_lookups
        active_gm = decoder.executor.stats.active_mode if decoder.executor else "eager"
        is_prefill_only_custom = bool(
            (prefill_fn is not None or prefill_batch_fn is not None)
            and attn_intervention is None
            and step_hook is None
            and not hook_sig
        )
        iv_snap = (
            attn_intervention.snapshot_stats()
            if (attn_intervention is not None and hasattr(attn_intervention, "snapshot_stats"))
            else None
        )
        if iv_snap is not None:
            print(
                f"[celeris][AUDIT] phase={phase} intervention={iv_snap['name']} "
                f"decode_attn_calls={iv_snap['decode_calls']} "
                f"prefill_attn_calls={iv_snap['prefill_calls']} "
                f"layers_touched={len(iv_snap['layers_touched'])} "
                f"graph={active_gm}",
                flush=True,
            )
        elif is_prefill_only_custom:
            if not hasattr(self, "_logged_prefill_only_audits"):
                self._logged_prefill_only_audits: set[tuple[str, str]] = set()
            _pf_key = (str(phase), str(getattr(prefill_fn or prefill_batch_fn, "__name__", "custom")))
            if _pf_key not in self._logged_prefill_only_audits:
                self._logged_prefill_only_audits.add(_pf_key)
                print(
                    f"[celeris][AUDIT] phase={phase} custom_prefill_only=True "
                    f"(decode_attn_calls=0, decode_hooks=0, graph={active_gm}) "
                    "— verify this arm does NOT require decode-time attention/state hooks!",
                    flush=True,
                )

        self.last_stats = {
            "active_graph_mode": active_gm,
            "graph_captures": int(run_stats_out.get("captures", 0)),
            "graph_replays": int(run_stats_out.get("graph_replays", 0)),
            "bucket_padded_steps": int(run_stats_out.get("bucket_padded_steps", 0)),
            "parity_passed": decoder.executor.stats.parity_checks_passed if decoder.executor else 0,
            "parity_failed": decoder.executor.stats.parity_checks_failed if decoder.executor else 0,
            "downgrades": list(decoder.executor.stats.downgrades) if decoder.executor else [],
            "spec_draft_steps": decoder.speculator.stats.draft_steps if decoder.speculator else 0,
            "spec_accepted_tokens": decoder.speculator.stats.draft_tokens_accepted if decoder.speculator else 0,
            "prefix_hit_tokens_total": tot_pref_hit_toks,
            "soft_preempts": decoder.soft_preempt_count,
            "max_active_tokens": decoder.max_active_tokens,
            "token_budget_pauses": decoder.token_budget_pause_count,
            "token_budget_adjustments": decoder.token_budget_adjustments,
            "bypasses": list(gen_bypasses),
            "intervention": iv_snap,
            "decode_attn_calls": int(iv_snap["decode_calls"]) if iv_snap is not None else 0,
            "prefill_attn_calls": int(iv_snap["prefill_calls"]) if iv_snap is not None else 0,
            "prefill_only_custom": is_prefill_only_custom,
            "run_stats": run_stats_out,
        }

        if return_details:
            results: list[GenerationResult] = []
            for idx, f in enumerate(ordered):
                txt = (
                    self.tokenizer.decode(f.gen_ids, skip_special_tokens=skip_special_tokens)
                    if self.tokenizer is not None
                    else ""
                )
                hit_k = f.item_key if (isinstance(f.item_key, int) and not isinstance(f.item_key, bool)) else idx
                results.append(
                    GenerationResult(
                        text=txt,
                        token_ids=list(f.gen_ids),
                        prompt_len=int(f.prompt_len),
                        peak_kv=float(f.peak_kv),
                        hit_cap=bool(f.hit_cap),
                        prefix_hit_tokens=int(prefix_hits.get(hit_k, 0)),
                        aux=dict(f.aux),
                    )
                )
            return results[0] if is_single else results

        if want_text:
            assert self.tokenizer is not None
            texts = [
                self.tokenizer.decode(f.gen_ids, skip_special_tokens=skip_special_tokens)
                for f in ordered
            ]
            return texts[0] if is_single else texts

        id_lists = [list(f.gen_ids) for f in ordered]
        return id_lists[0] if is_single else id_lists


# Primary brand alias & ergonomic shorthand
Celeris = InferenceEngine
HFEngine = InferenceEngine
