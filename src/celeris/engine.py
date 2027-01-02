"""High-level drop-in `InferenceEngine` (`Celeris`) facade over HF-native `transformers` models.

Replaces HuggingFace's slow `model.generate()` loop while keeping the underlying `nn.Module`
100% native and hackable (forward hooks, LoRA adapters, custom attention overrides, custom KV
compression backends, hybrid linear/SSM models, and multimodal VLMs with 3D M-RoPE):

    engine = Celeris(model, tokenizer)
    texts = engine.generate(["Summarize this...", "Explain RoPE..."], max_new_tokens=256)
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import os
import sys
import time
from typing import Any, Callable, Sequence

from celeris.backends.standard import CacheBackend, StandardCacheBackend
from celeris.capacity.pool_controller import PoolCapacityController
from celeris.capacity.vram_probe import read_process_vram_budget_gib
from celeris.continuous_batch import (
    ContinuousBatchDecoder,
    DecodeConfig,
    DecodeHook,
    PrefilledSlot,
)
from celeris.decode.slot_table import (
    extract_item_coupled_group,
    order_items_preserving_coupled_groups,
)
from celeris.introspect import ExecutionPlan, PerfMode, _detect_attn_impl, _method_overridden
from celeris.model_adapter import CausalLMAdapter, auto_model_adapter
from celeris.model_spec import inspect_model_geometry, model_has_mamba_ssm
from celeris.paged_radix import (
    HybridPagedRecurrentBackend,
    KVBlockPoolExhaustedError,
    PagedRadixBackend,
    PureRecurrentStaticBackend,
)
from celeris.prefill import ChunkedPrefillRunner, HybridPrefixCache
from celeris.prompt_io import (
    encode_multimodal_item,
    format_generation_outputs,
    infer_device,
    infer_eos_ids,
    infer_pad_id,
    normalize_prompts,
    prepare_prompt_item,
    prompt_len_hint,
)
from celeris.runtime_hooks import (
    BatchControlProtocol,
    clear_cuda,
    ensure_persistent_compile_caches,
)
from celeris.step_executor import (
    DEFAULT_ADAPTIVE_GRAPH_BUCKETS,
    _compute_hook_signature,
    build_adaptive_graph_buckets,
)
from celeris.strict_guard import install_strict_guards, validate_engine_init


_UNSET: Any = object()


@dataclass(frozen=True)
class EngineOverride:
    """Explicit opt-in override for engine-owned BS & VRAM pool control."""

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
    """Lazily bind `velarun.worker.EvalBatchClient` ONLY when `VR_EVAL_BS_CTRL` is active (zero coupling)."""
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


def _model_needs_mamba_ssm(model: Any, adapter: CausalLMAdapter) -> bool:
    if not bool(getattr(adapter, "is_hybrid_attn", False)):
        return False
    return model_has_mamba_ssm(model, layers=getattr(adapter, "layers", None))


class InferenceEngine:
    """Drop-in HF-native inference engine replacing `model.generate()` with zero manual accel flags."""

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
        ensure_persistent_compile_caches()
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
        self.processor = tokenizer if (tokenizer is not None and hasattr(tokenizer, "tokenizer")) else None
        self.tokenizer = getattr(tokenizer, "tokenizer", tokenizer) if tokenizer is not None else None
        self.device = infer_device(model, device)
        self._gpu_lock_key: str | None = None
        is_cuda = getattr(self.device, "type", str(self.device)).lower().startswith("cuda")
        if is_cuda and bool(exclusive_gpu_lock):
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

        if is_cuda and sys.platform.startswith("win") and os.environ.get("CELERIS_WIN_WDDM_GUARD", "1").strip().lower() not in ("0", "false", "no", "off"):
            try:
                import torch  # type: ignore[import-not-found]

                _dev_i = int(self.device.index) if getattr(self.device, "index", None) is not None else int(torch.cuda.current_device())
                _raw_f = os.environ.get("VR_WDDM_VRAM_FRAC", "").strip() or os.environ.get("VR_WDDM_SAFE_VRAM_FRAC", "").strip()
                _frac = max(0.50, min(0.95, float(_raw_f))) if _raw_f else 0.86
                torch.cuda.set_per_process_memory_fraction(_frac, _dev_i)
            except Exception:
                pass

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
        _resolved_explicit_ctl = None if (_raw_batch_ctl in ("auto", "none", None, False)) else _raw_batch_ctl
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
        self.cuda_graph_buckets = (
            tuple(int(b) for b in cuda_graph_buckets)
            if cuda_graph_buckets is not None
            else DEFAULT_ADAPTIVE_GRAPH_BUCKETS
        )
        self.verify_parity = bool(verify_parity)
        self.parity_atol = float(parity_atol)
        self.speculative_draft_tokens = int(speculative_draft_tokens)
        self.speculative_max_ngram = int(speculative_max_ngram)
        self.prefetch_depth = max(1, int(prefetch_depth))
        self.batch_ctl = _resolved_explicit_ctl
        self._owns_batch_ctl: bool = False
        self.log_plan = bool(log_plan)

        # Install Triton conv1d & Mamba2 kernels BEFORE startup profile run.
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
        if is_cuda:
            _t_p = time.perf_counter()
            try:
                from celeris.triton_moe import install_triton_fused_moe

                install_triton_fused_moe(self.model, device=self.device)
            except Exception:
                pass
            _init_phases["triton_moe"] = time.perf_counter() - _t_p

        if self.verify_parity and getattr(self.adapter, "_inner_embedding_multiplier", 1.0) != 1.0:
            _t_p = time.perf_counter()
            vfn = getattr(self.adapter, "verify_embedding_multiplier_parity", None)
            if callable(vfn):
                vfn(self.device)
            _init_phases["mup_parity"] = time.perf_counter() - _t_p

        # Pre-pack SwiGLU & GDN projection weights BEFORE `solve_unified_pool_budget` so `free_gib`
        # reflects exact post-fusion weight residency and ZERO post-pool `torch.empty` copies occur!
        if is_cuda:
            _t_p = time.perf_counter()
            try:
                from celeris.exec.fusions import KernelFusionManager

                KernelFusionManager.prepack_fused_weights(self.adapter, self.device)
            except Exception:
                pass
            _init_phases["weight_prepack"] = time.perf_counter() - _t_p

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
                self.adapter,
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
            self.num_blocks = 512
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
        elif self.use_paged_cache and bool(getattr(self.adapter, "supports_hybrid_paged", False)) and is_cuda:
            self.backend = HybridPagedRecurrentBackend(
                self.adapter,
                device=self.device,
                kv_dtype=self.kv_dtype,
                block_size=self.block_size,
                num_blocks=self.num_blocks,
                allow_grow=pool_allow_grow,
                preallocate_rec_slots=prealloc_rec_slots,
            )
        elif self.use_paged_cache and bool(getattr(self.adapter, "supports_pure_recurrent_static", False)) and is_cuda:
            self.backend = PureRecurrentStaticBackend(
                self.adapter,
                device=self.device,
                preallocate_rec_slots=prealloc_rec_slots,
            )
        else:
            self.backend = StandardCacheBackend(self.device)
        _init_phases["backend"] = time.perf_counter() - _t_bk

        self._initial_preallocate_rec_slots: int = int(getattr(self.backend, "preallocate_rec_slots", 0) or 0)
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

        if not self._explicit_cuda_graph_buckets:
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

        self._persistent_executor: Any | None = None
        self._persistent_cache: Any | None = None
        self._persistent_exec_key: tuple[Any, ...] | None = None
        self._has_logged_plan_for_key: tuple[Any, ...] | None = None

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
        from celeris.memory import ManagedLRUCache

        c = ManagedLRUCache(name=name, max_entries=max_entries, max_bytes=max_bytes, offload_cpu=offload_cpu)
        self._managed_caches.append(c)
        return c

    def patch_scope(self, label: str = "engine_patch") -> Any:
        from celeris.memory import HookPatchScope

        return HookPatchScope(label=label)

    def memory_stats(self) -> dict[str, int]:
        from celeris.memory import get_memory_arena

        return get_memory_arena().stats()

    def gc(self, *, clear_all: bool = False, include_cuda: bool = False) -> dict[str, int]:
        from celeris.memory import gc_collect_memory

        return gc_collect_memory(clear_all=clear_all, include_cuda=include_cuda)

    def verify_hf_parity(
        self,
        prompts: Any,
        *,
        atol: float = 0.5,
        check_top1: bool = True,
        check_greedy_step: bool = True,
        add_special_tokens: bool = True,
        strict: bool = True,
    ) -> dict[str, Any]:
        """Standard zero-leak HF-vs-Celeris numerical parity check (prefill logits + optional 1-step greedy decode).

        Replaces per-project hand-written parity probes: runs raw HF `model(..., use_cache=False)`
        one prompt at a time, compares last-token logits against `self.prefiller.prefill(...)`,
        immediately frees temporary KV payloads & activations via `clear_cuda()`, and optionally
        verifies 1-step greedy token agreement through the full `self.generate()` path.
        """
        import torch  # type: ignore[import-not-found]
        from celeris.strict_guard import celeris_engine_scope

        eos_ids = infer_eos_ids(self.model, self.tokenizer, None)
        pad_id = infer_pad_id(self.model, self.tokenizer, None, eos_ids)
        norm_items, _, _ = normalize_prompts(
            prompts,
            pad_id=pad_id,
            has_tokenizer=(self.tokenizer is not None),
            allow_custom=False,
        )
        if not norm_items:
            return {"passed": True, "n_checked": 0, "max_abs_diff": 0.0, "all_top1_match": True, "details": []}

        details: list[dict[str, Any]] = []
        hf_top1s: list[int] = []
        max_diff_all = 0.0
        all_top1_ok = True
        passed = True

        with torch.no_grad(), celeris_engine_scope():
            for entry in norm_items:
                prep = prepare_prompt_item(entry, tokenizer=self.tokenizer, add_special_tokens=add_special_tokens)
                inp_ids, inp_emb, pos_ids, rope_delta, pkey, _ = encode_multimodal_item(
                    prep, adapter=self.adapter, device=self.device
                )
                # 1) Raw HF reference forward (use_cache=False -> zero persistent KV allocation!)
                hf_kw: dict[str, Any] = {"use_cache": False}
                if inp_emb is not None:
                    hf_kw["inputs_embeds"] = inp_emb.to(self.device)
                elif inp_ids is not None:
                    hf_kw["input_ids"] = inp_ids.to(self.device)
                if pos_ids is not None:
                    hf_kw["position_ids"] = pos_ids.to(self.device)
                hf_out = self.model(**hf_kw)
                hf_logits = hf_out.logits[:, -1, :].detach().float().cpu()
                del hf_out

                # 2) Celeris prefill forward + immediate KV payload release
                res = self.prefiller.prefill(
                    input_ids=inp_ids if inp_emb is None else None,
                    inputs_embeds=inp_emb,
                    position_ids=pos_ids,
                    rope_delta=rope_delta,
                    prefix_key=pkey,
                )
                cel_logits = self.adapter.project_logits(res.h_last)[:, -1, :].detach().float().cpu()
                plen = int(res.prompt_len)
                # Release any paged blocks allocated during prefill parity check
                if isinstance(self.backend, PagedRadixBackend):
                    p = res.kv_payload
                    if isinstance(p, tuple) and len(p) == 2 and isinstance(p[0], list):
                        self.backend.block_pool.release(p[0])
                del res

                diff = float((hf_logits - cel_logits).abs().max().item())
                hf_t1 = int(hf_logits.argmax(dim=-1).item())
                cel_t1 = int(cel_logits.argmax(dim=-1).item())
                t1_ok = hf_t1 == cel_t1
                hf_top1s.append(hf_t1)
                max_diff_all = max(max_diff_all, diff)
                all_top1_ok = all_top1_ok and t1_ok
                item_ok = (diff <= float(atol)) and ((not check_top1) or t1_ok)
                passed = passed and item_ok
                details.append(
                    {
                        "idx": int(prep["idx"]),
                        "prompt_len": plen,
                        "max_abs_diff": round(diff, 6),
                        "hf_top1": hf_t1,
                        "celeris_top1": cel_t1,
                        "top1_match": t1_ok,
                    }
                )
                del hf_logits, cel_logits
                clear_cuda(self.device)

        greedy_match: bool | None = None
        if check_greedy_step:
            gen_outs = self.generate(
                prompts,
                max_new_tokens=1,
                temperature=0.0,
                do_sample=False,
                eos_token_id=[],
                add_special_tokens=add_special_tokens,
                length_sort=False,
                return_details=True,
                phase="verify_hf_parity",
            )
            gen_list = [gen_outs] if isinstance(gen_outs, GenerationResult) else list(gen_outs)
            greedy_match = True
            for d_row, hf_t1, g_res in zip(details, hf_top1s, gen_list):
                g_t1 = int(g_res.token_ids[0]) if g_res.token_ids else -1
                d_row["generate_top1"] = g_t1
                d_row["generate_match"] = (g_t1 == hf_t1)
                if g_t1 != hf_t1:
                    greedy_match = False
            if check_top1 and not greedy_match:
                passed = False
            clear_cuda(self.device)

        report: dict[str, Any] = {
            "passed": bool(passed),
            "n_checked": len(details),
            "max_abs_diff": round(max_diff_all, 6),
            "all_top1_match": bool(all_top1_ok),
            "greedy_step_match": greedy_match,
            "details": details,
        }
        if strict and not passed:
            raise AssertionError(f"Celeris HF parity check FAILED (atol={atol}): {report}")
        return report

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
        """Cleanly release persistent CUDA Graphs, static pools, managed caches, host RAM, then GPU lock."""
        self._closed = True
        _lk_k = getattr(self, "_gpu_lock_key", None)
        self._gpu_lock_key = None
        try:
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
                    except Exception:
                        pass
            if self.hybrid_prefix_cache is not None:
                try:
                    self.hybrid_prefix_cache.clear()
                except Exception:
                    pass
            try:
                if isinstance(self.backend, (PagedRadixBackend, PureRecurrentStaticBackend)):
                    self.backend.clear(release_pools=True)
                else:
                    self.backend.clear()
                if self._owns_backend and isinstance(self.backend, PagedRadixBackend):
                    bp = getattr(self.backend, "block_pool", None)
                    if bp is not None:
                        bp.k_pool.clear()
                        bp.v_pool.clear()
            except Exception:
                pass
            try:
                clear_cuda(self.device)
            except Exception:
                pass
            try:
                from celeris.memory import trim_host_memory

                trim_host_memory()
            except Exception:
                pass
        finally:
            if _lk_k is not None:
                try:
                    from celeris.gpu_lock import release_gpu_lock

                    release_gpu_lock(_lk_k)
                except Exception:
                    pass

    def _ensure_kv_pool_floor(
        self,
        norm_items: list[tuple[int, str, Any]],
        *,
        eff_max_new: int,
        add_special_tokens: bool,
    ) -> None:
        if not isinstance(self.backend, PagedRadixBackend):
            return
        bp = self.backend.block_pool
        blk_sz = max(1, int(bp.block_size))
        decode_headroom_toks = max(1, min(int(eff_max_new), 64))
        unit_lens: list[list[int]] = []
        cg_pos: dict[Any, int] = {}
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
            cg = extract_item_coupled_group(_raw)
            if cg is None:
                if pl_i > 0:
                    unit_lens.append([pl_i])
            else:
                try:
                    pos = cg_pos.get(cg)
                except TypeError:
                    pos = None
                if pos is None:
                    cg_pos[cg] = len(unit_lens)
                    unit_lens.append([pl_i])
                else:
                    unit_lens[pos].append(pl_i)

        if not unit_lens:
            return
        min_prompt_blks = 0
        target_floor_blks = 0
        max_unit_plen = 0
        max_unit_members = 1
        for u_lens in unit_lens:
            nz = [max(1, int(p)) for p in u_lens if p > 0]
            if not nz:
                continue
            u_min = sum((p + blk_sz - 1) // blk_sz for p in nz)
            u_tgt = sum((p + decode_headroom_toks + blk_sz - 1) // blk_sz for p in nz)
            if u_tgt > target_floor_blks:
                target_floor_blks = u_tgt
                min_prompt_blks = max(min_prompt_blks, u_min)
                max_unit_plen = sum(nz)
                max_unit_members = len(nz)
            elif u_min > min_prompt_blks:
                min_prompt_blks = u_min

        if target_floor_blks <= bp.num_blocks:
            return
        ok_exp, old_nb, new_nb = bp.ensure_min_blocks(target_floor_blks, allow_idle_expand=True)
        unit_desc = f"Coupled group ({max_unit_members} members)" if max_unit_members > 1 else "Single prompt"
        if ok_exp and new_nb > old_nb:
            self.num_blocks = int(new_nb)
            if self._persistent_executor is not None:
                try:
                    self._persistent_executor.invalidate()
                except Exception:
                    pass
            print(
                f"[celeris][WARN][KV_POOL_FLOOR] {unit_desc} needs {min_prompt_blks}..{target_floor_blks} "
                f"KV blocks (unit_prompt_tokens={max_unit_plen}, block_size={blk_sz}) > num_blocks={old_nb}; "
                f"auto-expanded KVBlockPool {old_nb} -> {new_nb} blocks before decode.",
                flush=True,
            )
        elif min_prompt_blks > bp.num_blocks:
            need_gib = (min_prompt_blks * bp.bytes_per_block) / float(1024 ** 3)
            bgt = read_process_vram_budget_gib()
            bgt_s = f"{bgt:.2f} GiB" if bgt is not None else "unset"
            raise KVBlockPoolExhaustedError(
                f"[KV_POOL_FLOOR] {unit_desc} requires {min_prompt_blks} KV blocks "
                f"(unit_prompt_tokens={max_unit_plen}, block_size={blk_sz}, ~{need_gib:.2f} GiB), "
                f"exceeding KVBlockPool capacity {bp.num_blocks} blocks and safe expansion headroom "
                f"(VR_VRAM_BUDGET_GB={bgt_s}). Shorten prompt_len / target_context_len or increase VRAM budget."
            )
        else:
            print(
                f"[celeris][WARN][KV_POOL_FLOOR] Tight KVBlockPool ({bp.num_blocks} blocks for "
                f"unit_prompt_tokens={max_unit_plen}, target_floor={target_floor_blks}); "
                "cannot safely expand further within VRAM budget — decode headroom may be limited.",
                flush=True,
            )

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
        prepare_fn: Callable[[Any], Any] | None = None,
        prepare_prefetch_depth: int | None = None,
        prepare_stage_h2d: bool | None = None,
        step_hook: DecodeHook | None = None,
        attn_intervention: Any | None = None,
        on_finish: Callable[[Any], None] | None = None,
        on_finish_next: Callable[[Any], Any] | None = None,
        queue_sort_key: Callable[[Any], Any] | None = None,
        async_on_finish: bool = True,
        wave0_ramp_cap: int = 0,
        phase: str = "generate",
    ) -> Any:
        """Generate continuations for one or many prompts, preserving exact input order."""
        eos_ids = infer_eos_ids(self.model, self.tokenizer, eos_token_id)
        pad_id = infer_pad_id(self.model, self.tokenizer, pad_token_id, eos_ids)
        eff_temp = 0.0 if (do_sample is False) else float(temperature)
        if do_sample is True and eff_temp <= 0.0:
            eff_temp = 1.0

        norm_items, is_single, default_ret_text = normalize_prompts(
            prompts,
            pad_id=pad_id,
            has_tokenizer=(self.tokenizer is not None),
            allow_custom=(prefill_fn is not None),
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

        # Cross-call recovery: relax prefill chunk cap & restore idle pool capacity (CRITICAL FIX #2!)
        self.prefiller.on_new_generate_call()
        if prefill_fn is not None and callable(getattr(prefill_fn, "on_new_generate_call", None)):
            prefill_fn.on_new_generate_call()
        PoolCapacityController.restore_idle_capacity(
            backend=self.backend,
            initial_rec_slots=self._initial_preallocate_rec_slots,
            persistent_cache=self._persistent_cache,
            persistent_executor=self._persistent_executor,
            release_persistent_fn=self._release_persistent_state,
        )

        def _prepare_item(entry: tuple[int, str, Any]) -> dict[str, Any]:
            return prepare_prompt_item(entry, tokenizer=self.tokenizer, add_special_tokens=add_special_tokens)

        def _default_prefill(prep: dict[str, Any]) -> PrefilledSlot:
            idx = int(prep["idx"])
            pids = prep.get("prompt_ids")
            inp_ids, inp_emb, pos_ids, rope_delta, pkey, vision_spans = encode_multimodal_item(
                prep, adapter=self.adapter, device=self.device
            )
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
            if prep.get("coupled_group") is not None:
                aux["coupled_group"] = prep["coupled_group"]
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
            batch_res = self.prefiller.prefill_batch([p["input_ids"] for p in preps], pad_id=pad_id, prefix_keys=pkeys)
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
                if p.get("coupled_group") is not None:
                    aux["coupled_group"] = p["coupled_group"]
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

        # Persistent CUDA Graph / static-cache reuse key (canonical `_compute_hook_signature`)
        has_before_step = _method_overridden(step_hook, "on_before_step")
        hook_sig = (
            _compute_hook_signature(self.model),
            _compute_hook_signature(getattr(self.adapter, "inner", None)),
        )
        raw_attn_sig = _detect_attn_impl(self.model)
        orig_impls = getattr(self.backend, "_orig_attn_impls", None)
        attn_impl_sig = str(orig_impls[0][1] or "sdpa") if (raw_attn_sig == "celeris_paged" and orig_impls) else raw_attn_sig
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
                self._persistent_exec_key = exec_key
            elif is_fixed_hybrid and self._persistent_cache is not None:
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

        self._ensure_kv_pool_floor(norm_items, eff_max_new=eff_max_new, add_special_tokens=bool(add_special_tokens))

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

        decoder = ContinuousBatchDecoder(
            self.model,
            config=cfg,
            device=self.device,
            backend=self.backend,
            batch_ctl=self.batch_ctl,
            model_adapter=self.adapter,
            executor=self._persistent_executor,
            keep_executor_open=True,
            initial_cache=self._persistent_cache,
            hybrid_prefix_cache=self.hybrid_prefix_cache,
            initial_rec_slots=self._initial_preallocate_rec_slots,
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
                    prepare_fn=prepare_fn,
                    prepare_prefetch_depth=prepare_prefetch_depth,
                    prepare_stage_h2d=prepare_stage_h2d,
                    init_batch_size=init_bs,
                    step_hook=step_hook,
                    on_finish=on_finish,
                    on_finish_next=on_finish_next,
                    queue_sort_key=queue_sort_key,
                )
                if on_finish_next is not None or len(finished) != len(raw_list):
                    ordered = finished
                else:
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
                run_items = order_items_preserving_coupled_groups(
                    norm_items,
                    sort_key=(lambda e: (-prompt_len_hint(e), e[0])) if (length_sort and len(norm_items) > 1) else None,
                )
                finished = decoder.run(
                    run_items,
                    prefill_fn=_default_prefill,
                    prefill_batch_fn=(prefill_batch_fn if prefill_batch_fn is not None else _default_prefill_batch),
                    prefill_batch_max_tokens=int(prefill_batch_max_tokens),
                    prepare_fn=(prepare_fn if prepare_fn is not None else _prepare_item),
                    prepare_prefetch_depth=prepare_prefetch_depth,
                    prepare_stage_h2d=prepare_stage_h2d,
                    init_batch_size=init_bs,
                    step_hook=step_hook,
                    on_finish=on_finish,
                    on_finish_next=on_finish_next,
                    queue_sort_key=queue_sort_key,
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

        if self._persistent_executor is not None and self._persistent_executor is not decoder.executor:
            try:
                self._persistent_executor.close()
            except Exception:
                pass
        self._persistent_executor = decoder.executor
        self._persistent_cache = decoder.last_cache
        decoder.last_cache = None
        decoder._initial_cache = None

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
            and not any(hook_sig)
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

        return format_generation_outputs(
            ordered,
            is_single=is_single,
            return_details=return_details,
            want_text=want_text,
            tokenizer=self.tokenizer,
            skip_special_tokens=skip_special_tokens,
            prefix_hits=prefix_hits,
            result_cls=GenerationResult,
        )


Celeris = InferenceEngine

__all__ = [
    "Celeris",
    "EngineOverride",
    "GenerationResult",
    "InferenceEngine",
]
