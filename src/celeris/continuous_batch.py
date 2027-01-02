"""Pluggable vLLM-style iteration-level continuous batching decode engine (`celeris.continuous_batch`).

Slim orchestrator delegating to orthogonal subsystems:
  - `celeris.capacity`: `VramProbe`, `PoolCapacityController`, `PrefillBatchRetryController`, `AdmissionGate`
  - `celeris.backends.standard`: `CacheBackend`, `StandardCacheBackend`, `HybridNonUniformCacheBackend`
  - `celeris.decode`: `ActiveSlotTable`, `ReusableStepLease`, `AsyncTokenFlusher`,
    `FinishCallbackWorker`, `SpeculativeStepRunner`, `OomRecoveryCoordinator`
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import os
import sys
import time
from typing import Any, Callable

from celeris.backends.standard import (
    CacheBackend,
    HybridNonUniformCacheBackend,
    StandardCacheBackend,
)
from celeris.capacity.admission import AdmissionGate
from celeris.capacity.pool_controller import PoolCapacityController
from celeris.capacity.prefill_retry import PrefillBatchRetryController
from celeris.capacity.vram_probe import VramProbe, VramSnapshot
from celeris.decode.async_flush import AsyncTokenFlusher, FinishCallbackWorker
from celeris.decode.oom_recovery import OomRecoveryCoordinator
from celeris.decode.slot_table import (
    ActiveSlotTable,
    DecodeHook,
    FinishedSlot,
    PrefilledSlot,
    ReusableStepLease,
    extract_item_coupled_group,
    extract_item_max_new_tokens,
    extract_item_prefill_group,
    order_items_preserving_coupled_groups,
)
from celeris.decode.spec_runner import SpeculativeStepRunner
from celeris.introspect import (
    ExecutionPlan,
    PerfMode,
    inspect_model,
    negotiate_execution_plan,
)
from celeris.model_adapter import CausalLMAdapter, auto_model_adapter
from celeris.paged_radix import (
    HybridPagedRecurrentBackend,
    HybridPagedRecurrentCache,
    PagedRadixBackend,
    PagedRadixCache,
    PureRecurrentStaticBackend,
    PureRecurrentStaticCache,
)
from celeris.prefill import AsyncPrefillPipeline
from celeris.runtime_hooks import BatchControlProtocol, OomBackoffController
from celeris.sampling import apply_repetition_penalty, sample_next_tokens_deterministic
from celeris.speculative import PromptLookupSpeculator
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
from celeris.token_budget import (
    estimate_decode_act_bytes_per_slot,
    estimate_kv_bytes_per_token,
    estimate_recurrent_state_bytes_per_slot,
)

# Backwards-friendly internal helpers re-exported for tests/callers
_extract_item_max_new_tokens = extract_item_max_new_tokens
_extract_item_prefill_group = extract_item_prefill_group
_extract_item_coupled_group = extract_item_coupled_group


def _cuda_alloc_retry_count(torch_mod: Any, device: Any) -> int:
    """Read cumulative PyTorch CUDACachingAllocator retry + OOM counters (pure C++ stat read, 0 GPU sync)."""
    if getattr(device, "type", str(device)).lower() != "cuda":
        return 0
    try:
        if not torch_mod.cuda.is_available():
            return 0
        stats = torch_mod.cuda.memory_stats(device)
        return int(stats.get("num_alloc_retries", 0)) + int(stats.get("num_ooms", 0))
    except Exception:
        return 0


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


def _velarun_owns_heartbeat(ctl: Any) -> bool:
    """Return True when VelaRun manages this process/controller so VelaRun owns `[step-hb]` exclusively."""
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
        initial_rec_slots: int | None = None,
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
        self._profiled_prefill_gib = max(0.0, float(getattr(config, "profiled_prefill_gib", 0.0) or 0.0))

        # Orthogonal SSOT Capacity Control Plane
        self.vram_probe = VramProbe(
            self.device,
            backend=self.backend,
            free_total_fn=self._vram_free_total_fn,
        )
        kv_bpt = estimate_kv_bytes_per_token(self.adapter, kv_dtype=config.kv_dtype)
        rec_bps = estimate_recurrent_state_bytes_per_slot(self.adapter)
        act_bps = estimate_decode_act_bytes_per_slot(self.adapter)
        self.pool_ctl = PoolCapacityController(
            self.backend,
            device=self.device,
            vram_probe=self.vram_probe,
            kv_bytes_per_tok=kv_bpt,
            rec_bytes_per_slot=rec_bps,
            decode_act_bytes_per_slot=act_bps,
            max_new_tokens=self.max_new_tokens,
            explicit_token_cap=max(0, int(config.max_active_tokens)),
            auto_token_budget=bool(config.auto_token_budget),
            vram_watermark_frac=self.vram_watermark_frac,
            vram_headroom_gb=self.vram_headroom_gb,
            initial_rec_slots=initial_rec_slots,
            on_clear_cuda=self._on_clear_cuda,
        )
        self.admission_gate = AdmissionGate(
            self.pool_ctl,
            has_custom_vram_fn=(self._vram_free_total_fn is not None),
        )

        self.soft_preempt_count = 0
        self.watermark_pause_count = 0
        self.token_budget_pause_count = 0
        self.token_budget_blind_alerted = False
        self.dynamo_recompile_alerted = False
        self.alerts_emitted: list[str] = []
        self.last_plan: ExecutionPlan | None = None
        self.executor: AdaptiveStepExecutor | None = None
        self.speculator: PromptLookupSpeculator | None = None
        self.last_prefill_retry: PrefillBatchRetryController | None = None
        self.last_run_stats: dict[str, Any] = {}

    # SSOT properties delegating to `pool_ctl`
    @property
    def _kv_bytes_per_tok(self) -> float:
        return self.pool_ctl.kv_bytes_per_tok

    @property
    def _rec_bytes_per_slot(self) -> float:
        return self.pool_ctl.rec_bytes_per_slot

    @property
    def _rec_equiv_tokens(self) -> int:
        return self.pool_ctl.rec_equiv_tokens

    @property
    def _is_fixed_pool(self) -> bool:
        return self.pool_ctl.is_fixed_pool

    @_is_fixed_pool.setter
    def _is_fixed_pool(self, val: bool) -> None:
        self.pool_ctl.is_fixed_pool = bool(val)

    @property
    def _hard_max_slots(self) -> int:
        return self.pool_ctl.hard_max_slots

    @_hard_max_slots.setter
    def _hard_max_slots(self, val: int) -> None:
        self.pool_ctl.hard_max_slots = max(0, int(val))

    @property
    def max_active_tokens(self) -> int:
        return self.pool_ctl.max_active_tokens

    @max_active_tokens.setter
    def max_active_tokens(self, val: int) -> None:
        self.pool_ctl.max_active_tokens = max(0, int(val))

    @property
    def token_budget_adjustments(self) -> int:
        return self.pool_ctl.token_budget_adjustments

    def _query_vram_pair_gib(self) -> tuple[float, float, float] | None:
        snap = self.vram_probe.query()
        return snap.as_pair_gib() if snap is not None else None

    def _query_vram_gb(self, *, include_paged_pool: bool = True) -> tuple[float, float] | None:
        snap = self.vram_probe.query()
        return snap.as_free_total_gib(include_pool=include_paged_pool) if snap is not None else None

    def _has_admission_headroom(self, vram_pair: VramSnapshot | tuple[float, float, float] | None = None) -> bool:
        gate = getattr(self, "admission_gate", None)
        if gate is not None:
            snap = vram_pair if vram_pair is not None else self.vram_probe.query()
            return gate.has_vram_headroom(snap)
        return AdmissionGate.check_vram_headroom_for(
            self.backend,
            vram_pair,
            vram_watermark_frac=float(getattr(self, "vram_watermark_frac", 0.92)),
            vram_headroom_gb=float(getattr(self, "vram_headroom_gb", 4.0)),
            kv_bytes_per_tok=float(getattr(self, "__dict__", {}).get("_kv_bytes_per_tok", 1.0)),
            has_custom_vram_fn=(getattr(self, "_vram_free_total_fn", None) is not None),
        )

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
        prepare_prefetch_depth: int | None = None,
        prepare_stage_h2d: bool | None = None,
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
                prepare_prefetch_depth=prepare_prefetch_depth,
                prepare_stage_h2d=prepare_stage_h2d,
            )

    def _init_executor_and_plan(self, *, step_hook: Any | None, has_prepare_fn: bool) -> tuple[Any, ExecutionPlan, Any, bool]:
        from celeris.introspect import install_sdpa_gqa_repeat_kv_guard
        from celeris.step_executor import paint_mode_log

        install_sdpa_gqa_repeat_kv_guard(self.adapter, self.device)
        has_attn_interv = getattr(self.backend, "_attn_intervention", None) is not None
        insp = inspect_model(self.adapter, device=self.device, backend=self.backend, step_hook=step_hook)
        plan = negotiate_execution_plan(
            insp,
            perf_mode=(
                "piecewise"
                if (has_attn_interv and self.config.perf_mode not in ("eager", "piecewise"))
                else self.config.perf_mode
            ),
            temperature=self.temperature,
            enable_speculative=(False if has_attn_interv else None),
            chunked_prefill_size=self.config.chunked_prefill_size,
            async_prefetch=has_prepare_fn,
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
        if (
            self._accel_step_fn is not None
            and req_graph == "eager"
            and self.config.perf_mode not in ("eager", "piecewise")
            and not has_attn_interv
        ):
            req_graph = "full"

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
        return executor, plan, insp, reused_executor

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
        prepare_prefetch_depth: int | None = None,
        prepare_stage_h2d: bool | None = None,
    ) -> list[FinishedSlot]:
        executor, plan, insp, reused_executor = self._init_executor_and_plan(
            step_hook=step_hook, has_prepare_fn=(prepare_fn is not None)
        )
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

        init_items = order_items_preserving_coupled_groups(items, sort_key=queue_sort_key)
        coupled_group_counts: dict[Any, int] = {}
        for _it_c in init_items:
            _cg_c = extract_item_coupled_group(_it_c)
            if _cg_c is not None:
                coupled_group_counts[_cg_c] = coupled_group_counts.get(_cg_c, 0) + 1
        has_coupled_groups = bool(coupled_group_counts)
        if has_coupled_groups and self.pool_ctl.hard_max_slots > 0:
            for _cg_id, _cg_sz in coupled_group_counts.items():
                if _cg_sz > self.pool_ctl.hard_max_slots:
                    raise ValueError(
                        f"coupled_group {_cg_id!r} has {_cg_sz} members, exceeding engine "
                        f"hard_max_slots={self.pool_ctl.hard_max_slots}; cannot co-locate atomically in one batch."
                    )

        speculator: PromptLookupSpeculator | None = None
        if (
            plan.speculative_mode == "prompt_lookup"
            and self.config.speculative_draft_tokens > 0
            and self.logits_processor is None
            and self.repetition_penalty == 1.0
            and not has_coupled_groups
        ):
            speculator = PromptLookupSpeculator(
                max_ngram=self.config.speculative_max_ngram,
                num_draft_tokens=self.config.speculative_draft_tokens,
            )
        self.speculator = speculator
        async_pipe: AsyncPrefillPipeline | None = None
        if prepare_fn is not None and plan.use_async_prefetch:
            eff_depth = (
                max(1, int(prepare_prefetch_depth))
                if (prepare_prefetch_depth is not None and int(prepare_prefetch_depth) > 0)
                else self.config.prefetch_depth
            )
            eff_stage_h2d = (
                bool(prepare_stage_h2d)
                if prepare_stage_h2d is not None
                else (getattr(self.device, "type", str(self.device)) == "cuda")
            )
            async_pipe = AsyncPrefillPipeline(
                init_items,
                prepare_fn,
                prefetch_depth=eff_depth,
                device=self.device,
                stage_h2d=eff_stage_h2d,
            )
            queue: deque[Any] = deque()
        else:
            queue = deque(init_items)

        total_expected = int(initial_done) + len(items)
        finish_worker = FinishCallbackWorker(
            on_finish=on_finish,
            on_finish_next=on_finish_next,
            async_enabled=bool(getattr(self.config, "async_on_finish", True)),
            queue_sort_key=queue_sort_key,
        )

        ctl = (
            self.batch_ctl
            if self.batch_ctl is not None
            else OomBackoffController(max(1, int(init_batch_size)), min_batch_size=1, tag=f"[{self.phase}]")
        )
        finished: list[FinishedSlot] = []
        n_done = int(initial_done)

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

        base_check_every = max(1, int(self.check_every))
        paged_cpu_peak_kv = isinstance(self.backend, (PagedRadixBackend, PureRecurrentStaticBackend)) and step_hook is None
        auto_mt_prefix_cache = bool(
            self.hybrid_prefix_cache is not None
            and on_finish_next is not None
            and bool(getattr(self.adapter, "supports_chunked_continuation", True))
            and bool(getattr(prefill_fn, "_celeris_default_prefill", False))
        )
        is_custom_prefill = not bool(getattr(prefill_fn, "_celeris_default_prefill", False))

        slots = ActiveSlotTable(
            device=self.device,
            pad_id=self.pad_id,
            max_new_tokens=self.max_new_tokens,
            adapter=self.adapter,
        )
        flusher = AsyncTokenFlusher(
            torch,
            device=self.device,
            paged_cpu_peak_kv=paged_cpu_peak_kv,
            auto_mt_prefix_cache=auto_mt_prefix_cache,
        )
        spec_runner: SpeculativeStepRunner | None = (
            SpeculativeStepRunner(
                speculator,
                adapter=self.adapter,
                backend=self.backend,
                device=self.device,
                eos_ids=self.eos_ids,
                pad_id=self.pad_id,
                max_new_tokens=self.max_new_tokens,
                perf_mode=self.config.perf_mode,
                paged_cpu_peak_kv=paged_cpu_peak_kv,
            )
            if speculator is not None
            else None
        )
        init_vram_snap = self.vram_probe.query()
        prefill_retry = PrefillBatchRetryController(
            chunk_size=self.config.chunked_prefill_size,
            explicit_tok_cap=int(prefill_batch_max_tokens),
            vram_snap=init_vram_snap,
            profiled_prefill_gib=self._profiled_prefill_gib,
            is_custom_prefill=is_custom_prefill,
            rec_bytes_per_slot=self.pool_ctl.rec_bytes_per_slot,
            kv_bytes_per_tok=self.pool_ctl.kv_bytes_per_tok,
        )
        self.last_prefill_retry = prefill_retry
        oom_coord = OomRecoveryCoordinator(
            device=self.device,
            backend=self.backend,
            pool_ctl=self.pool_ctl,
            prefill_retry=prefill_retry,
            phase=self.phase,
            on_clear_cuda=self._on_clear_cuda,
        )

        # Single pre-allocated step lease (zero per-token closure/object allocations!)
        step_lease = ReusableStepLease(self.backend)
        cpos_all = torch.arange(max(4096, self.max_new_tokens + 2048), dtype=torch.long, device=self.device)
        step_counter = 0
        _last_decode_ack_ts = 0.0
        refill_wave = 0
        kv_preempt_cooldown_step = -1
        wave0_ramp_pending = False
        wave0_ramp_target_step = -1
        notified_resident_active = False
        _cb_t0 = time.monotonic()
        _cb_last_hb = [0.0]

        # Sync fixed-pool hard max slots cleanly to `batch_ctl` (zero inspect.signature or TypeError pyramids)
        _has_scoped_unwind = callable(getattr(ctl, "set_hard_max_batch", None)) and (
            callable(getattr(ctl, "scoped_engine_cap", None))
            or hasattr(ctl, "_engine_max_batch_size")
            or bool(self.pool_ctl.is_fixed_pool)
        )
        if self.pool_ctl.hard_max_slots > 0 or self.pool_ctl.is_fixed_pool or _has_scoped_unwind:
            self.pool_ctl.sync_hard_max_to_ctl(
                ctl, self.pool_ctl.hard_max_slots, step=n_done, phase=self.phase, is_fixed=self.pool_ctl.is_fixed_pool
            )

        def _on_slot_finished(fin: FinishedSlot) -> None:
            nonlocal n_done, total_expected
            finished.append(fin)
            n_done += 1
            total_expected += finish_worker.dispatch(fin, queue)

        def _has_pending() -> bool:
            nonlocal total_expected
            if finish_worker.has_dyn_or_error():
                total_expected += finish_worker.drain_dynamic_to_queue(queue, wait_if_idle=False)
            if queue:
                return True
            if async_pipe is not None:
                nxt_p = async_pipe.next_prepared()
                if nxt_p is not None:
                    queue.append(nxt_p)
                    return True
            if slots.is_empty and finish_worker.has_async_worker and (on_finish_next is not None):
                total_expected += finish_worker.drain_dynamic_to_queue(queue, wait_if_idle=True)
                return bool(queue)
            return False

        def _pop_next_item() -> tuple[Any, Any]:
            nonlocal total_expected
            if finish_worker.has_dyn_or_error():
                total_expected += finish_worker.drain_dynamic_to_queue(queue, wait_if_idle=False)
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

        def _est_item_tokens(raw_entry: Any) -> int:
            obj = (
                raw_entry[1]
                if (async_pipe is not None and isinstance(raw_entry, tuple) and len(raw_entry) == 2)
                else raw_entry
            )
            if isinstance(obj, tuple) and len(obj) == 3:
                if obj[1] == "ids" and isinstance(obj[2], (list, tuple)):
                    return len(obj[2])
                if obj[1] == "dict" and isinstance(obj[2], dict):
                    obj = obj[2]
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
            return 0

        def _raw_queue_obj(entry: Any) -> Any:
            return entry[0] if (async_pipe is not None and isinstance(entry, tuple) and len(entry) == 2) else entry

        def _peek_next_group() -> tuple[Any, int, list[int]]:
            """Peek the contiguous `coupled_group` unit at the head of `queue` (O(1) for uncoupled items)."""
            if not queue and async_pipe is not None:
                nxt_p = async_pipe.next_prepared()
                if nxt_p is not None:
                    queue.append(nxt_p)
            if not queue:
                return None, 0, []
            head_cg = extract_item_coupled_group(_raw_queue_obj(queue[0]))
            if head_cg is None:
                return None, 1, [_est_item_tokens(queue[0])]
            lens: list[int] = [_est_item_tokens(queue[0])]
            idx_q = 1
            while True:
                if idx_q >= len(queue):
                    if async_pipe is not None:
                        nxt_p = async_pipe.next_prepared()
                        if nxt_p is not None:
                            queue.append(nxt_p)
                        else:
                            break
                    else:
                        break
                if extract_item_coupled_group(_raw_queue_obj(queue[idx_q])) == head_cg:
                    lens.append(_est_item_tokens(queue[idx_q]))
                    idx_q += 1
                else:
                    break
            return head_cg, len(lens), lens

        def _current_check_every() -> int:
            if (
                base_check_every == 16
                and self.max_new_tokens >= 128
                and step_hook is None
                and len(slots) >= 8
                and executor.stats.active_mode == "full"
            ):
                return 32
            return base_check_every

        def _emit_cb_hb(*, cur_bs: int, force: bool = False) -> None:
            if total_expected <= 0:
                return
            now_m = time.monotonic()
            new_done = max(0, n_done - int(initial_done))
            el = max(1e-6, now_m - _cb_t0)
            is_dyn_stream = bool(on_finish_next is not None)
            cur_tps = round(float(flusher.recent_tps), 1)
            if _velarun_owns_heartbeat(ctl):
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
                            gen_tokens=int(flusher.total_gen_tokens),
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
            if new_done == 0 and flusher.total_gen_tokens > 0:
                tps_s = f" tps={cur_tps:.0f}" if cur_tps >= 1.0 else ""
                extra_s = f"{tps_s} gen={int(flusher.total_gen_tokens)}"
            print(
                f"[step-hb] phase={self.phase} done={n_done}/{total_expected} "
                f"spd={spd:.2f}s/item eta={eta_m:.1f}m{bs_s}{extra_s}",
                flush=True,
            )

        def _poll_ctl() -> int:
            nonlocal _last_decode_ack_ts
            _last_decode_ack_ts = time.monotonic()
            rem_n = len(slots) + len(queue) + len(finish_worker.dyn_q) + finish_worker.inflight
            act_tok = slots.active_tokens_total([], rec_equiv_tokens=self.pool_ctl.rec_equiv_tokens)
            if self.pool_ctl.kv_bytes_per_tok <= 0.0 or self.pool_ctl.is_fixed_pool:
                plen_hint = 0
            elif slots.meta:
                plen_hint = int(round(sum(int(s.prompt_len) for s in slots.meta) / len(slots.meta)))
            elif queue:
                plen_hint = int(_est_item_tokens(queue[0]))
            else:
                plen_hint = 0
            return self.pool_ctl.poll_ctl(
                ctl,
                step=n_done,
                phase=self.phase,
                live_bs=len(slots),
                remaining_items=rem_n,
                active_tokens=act_tok,
                token_budget_pauses=self.token_budget_pause_count,
                watermark_pauses=self.watermark_pause_count,
                prompt_len_hint=plen_hint,
                tokens_per_sec=round(float(flusher.recent_tps), 2),
                gen_tokens=int(flusher.total_gen_tokens),
                decode_steps=int(step_counter),
                fixed_pool=bool(self.pool_ctl.is_fixed_pool),
            )

        def _splice_slots(new_slots: list[PrefilledSlot]) -> None:
            nonlocal cache
            cache = slots.splice(
                torch,
                cache,
                new_slots,
                backend=self.backend,
                executor=executor,
                pool_ctl=self.pool_ctl,
                flusher=flusher,
                step_hook=step_hook,
                hybrid_prefix_cache=self.hybrid_prefix_cache,
                auto_mt_prefix_cache=auto_mt_prefix_cache,
                flush_tail_on_refill=self.flush_tail_on_refill,
                max_tail_extra=self.max_tail_extra,
                temperature=self.temperature,
            )

        def _evict_finished_slots() -> int:
            nonlocal cache
            cache, evicted = slots.evict_finished(
                torch,
                cache,
                backend=self.backend,
                executor=executor,
                flusher=flusher,
                step_hook=step_hook,
                hybrid_prefix_cache=self.hybrid_prefix_cache,
                auto_mt_prefix_cache=auto_mt_prefix_cache,
                paged_cpu_peak_kv=paged_cpu_peak_kv,
                keep_executor_open=self._keep_executor_open,
                has_pending_fn=_has_pending,
                on_slot_finished=_on_slot_finished,
                on_evicted_hb=lambda pre_bs, ev: _emit_cb_hb(
                    cur_bs=pre_bs, force=(n_done >= total_expected or n_done == int(initial_done) + ev)
                ),
            )
            return evicted

        def _soft_preempt(target_keep: int, reason_tag: str = "", clear_vram: bool = True) -> bool:
            nonlocal cache
            cache, ok = slots.soft_preempt(
                torch,
                target_keep,
                cache,
                backend=self.backend,
                queue=queue,
                step_hook=step_hook,
                paged_cpu_peak_kv=paged_cpu_peak_kv,
                on_slot_finished=_on_slot_finished,
                phase=self.phase,
                reason_tag=reason_tag,
                clear_vram=clear_vram,
                on_clear_cuda=self._on_clear_cuda,
            )
            if ok:
                self.soft_preempt_count += 1
            return ok

        def _refill_to_target(target_bs: int) -> None:
            nonlocal cache, refill_wave, wave0_ramp_pending, wave0_ramp_target_step
            oom_coord.prefill_inproc_retried = False
            eff_target_bs = int(target_bs)
            if self.pool_ctl.hard_max_slots > 0:
                eff_target_bs = min(eff_target_bs, self.pool_ctl.hard_max_slots)
            if not _has_pending():
                return
            _lead_cg, _lead_k, _ = _peek_next_group()
            if _lead_k <= 0:
                return
            if slots.is_empty and _lead_k > eff_target_bs:
                if self.pool_ctl.hard_max_slots > 0 and _lead_k > self.pool_ctl.hard_max_slots:
                    raise RuntimeError(
                        f"coupled_group {_lead_cg!r} has {_lead_k} members, exceeding current "
                        f"hard_max_slots={self.pool_ctl.hard_max_slots}; cannot co-locate atomically."
                    )
                eff_target_bs = _lead_k
            want = max(0, eff_target_bs - len(slots))
            if want <= 0 or (want < _lead_k and not slots.is_empty):
                return

            ramp_cap = int(getattr(self.config, "wave0_ramp_cap", 0) or 0)
            eff_ramp_cap = max(8, ramp_cap) if ramp_cap > 0 else 0
            rem_pending = max(len(queue), total_expected - n_done - len(slots))
            did_wave0_cap = False
            if (
                refill_wave == 0
                and slots.is_empty
                and eff_ramp_cap > 0
                and want > eff_ramp_cap
                and rem_pending > eff_ramp_cap
                and (is_custom_prefill or eff_target_bs >= 32)
            ):
                want = max(_lead_k, min(want, eff_ramp_cap))
                did_wave0_cap = True

            refill_target_n = len(slots) + want
            can_incr_splice = isinstance(self.backend, (PagedRadixBackend, PureRecurrentStaticBackend))
            incr_flush_every = 1 if self.pool_ctl.rec_bytes_per_slot > 0.0 else 4
            staged: list[PrefilledSlot] = []
            spliced_any = False
            gen_res = min(self.max_new_tokens, 256)
            rec_eq = self.pool_ctl.rec_equiv_tokens
            hit_tok_pause = False
            try:
                blind_prompt_min = max(1, int(os.environ.get("CELERIS_ALERT_BLIND_PROMPT_LEN", "2048")))
            except ValueError:
                blind_prompt_min = 2048

            def _commit_staged_batch() -> bool:
                nonlocal cache, spliced_any
                if not staged:
                    return True
                had_existing = cache is not None
                batch_to_commit = list(staged)
                staged.clear()
                try:
                    _splice_slots(batch_to_commit)
                    spliced_any = True
                    if total_expected > 0 and _velarun_owns_heartbeat(ctl):
                        _emit_cb_hb(cur_bs=len(slots), force=False)
                    return True
                except Exception as exc:
                    def _bump_wm() -> None:
                        self.watermark_pause_count += 1

                    handled, did_splice_one, cache = oom_coord.handle_splice_oom(
                        torch,
                        exc,
                        batch_to_commit=batch_to_commit,
                        had_existing=had_existing,
                        slots=slots,
                        queue=queue,
                        cache=cache,
                        executor=executor,
                        flusher=flusher,
                        ctl=ctl,
                        n_done=n_done,
                        paged_cpu_peak_kv=paged_cpu_peak_kv,
                        step_hook=step_hook,
                        splice_one_fn=_splice_slots,
                        on_slot_finished=_on_slot_finished,
                        on_watermark_pause=_bump_wm,
                    )
                    if did_splice_one:
                        spliced_any = True
                    if handled:
                        return False
                    raise

            while (len(slots) + len(staged)) < refill_target_n and _has_pending():
                n_cur = len(slots) + len(staged)
                head_cg, grp_k, grp_lens = _peek_next_group()
                if grp_k <= 0:
                    break
                if (n_cur + grp_k) > refill_target_n:
                    break
                if self.pool_ctl.hard_max_slots > 0 and (n_cur + grp_k) > self.pool_ctl.hard_max_slots:
                    break
                next_is_prefilled = all(isinstance(queue[qi], PrefilledSlot) for qi in range(grp_k))
                # Zero per-slot `mem_get_info` syscalls in fixed-pool mode!
                vram_snap = (
                    self.vram_probe.query()
                    if (n_cur >= 1 and (not next_is_prefilled) and (not self.pool_ctl.is_fixed_pool))
                    else None
                )
                if n_cur >= 1 and not next_is_prefilled:
                    cur_tok = slots.active_tokens_total(staged, rec_equiv_tokens=rec_eq)
                    grp_tok_cost = sum(pl + (gen_res if pl > 0 else 0) + rec_eq for pl in grp_lens)
                    dec = self.admission_gate.can_admit(
                        n_total_after=n_cur + grp_k,
                        extra_staged=grp_k,
                        next_prompt_toks=sum(grp_lens),
                        next_prompt_lens=(grp_lens if grp_k > 1 else None),
                        staged_prompt_lens=[int(s.prompt_len) for s in staged],
                        cur_active_tokens=cur_tok,
                        next_slot_token_cost=grp_tok_cost,
                        executor=executor,
                        cache=cache,
                        vram_snap=vram_snap,
                    )
                    if not dec.allowed:
                        if dec.reason == "token_budget":
                            self.token_budget_pause_count += 1
                            hit_tok_pause = True
                        elif dec.reason != "hard_slot_cap":
                            self.watermark_pause_count += 1
                        break

                seq_group: list[tuple[Any, Any, int]] = []
                # Micro-batched prefill path when caller supplies `prefill_batch_fn`
                if prefill_batch_fn is not None and not next_is_prefilled and prefill_retry.micro_batch_slot_cap > 1:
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
                    cur_tok_base = slots.active_tokens_total(staged, rec_equiv_tokens=rec_eq)
                    micro_vram = (
                        vram_snap
                        if vram_snap is not None
                        else (None if self.pool_ctl.is_fixed_pool else self.vram_probe.query())
                    )
                    eff_micro_lim = (
                        min(refill_target_n, self.pool_ctl.hard_max_slots)
                        if self.pool_ctl.hard_max_slots > 0
                        else refill_target_n
                    )
                    micro_slot_cap = prefill_retry.max_micro_slots(eff_micro_lim)
                    pf_tok_cap = prefill_retry.micro_batch_tok_cap
                    _UNSET_PF_GRP = object()
                    micro_pf_grp: Any = _UNSET_PF_GRP
                    staged_lens_cur = [int(s.prompt_len) for s in staged]

                    while (
                        (len(slots) + len(staged) + len(micro)) < eff_micro_lim
                        and len(micro) < micro_slot_cap
                        and _has_pending()
                    ):
                        _c_cg, c_k, c_lens = _peek_next_group()
                        if c_k <= 0:
                            break
                        if any(isinstance(queue[qi], PrefilledSlot) for qi in range(c_k)):
                            break
                        if (len(slots) + len(staged) + len(micro) + c_k) > eff_micro_lim:
                            break
                        if (len(micro) + c_k) > micro_slot_cap:
                            break
                        cand_pf_grps = [extract_item_prefill_group(_raw_queue_obj(queue[qi])) for qi in range(c_k)]
                        if any(g != cand_pf_grps[0] for g in cand_pf_grps[1:]):
                            break
                        if micro_pf_grp is not _UNSET_PF_GRP and cand_pf_grps[0] != micro_pf_grp:
                            break
                        cand_eff_lens = [(max(1, int(pl)) if pl > 0 else 256) for pl in c_lens]
                        cand_sum_len = sum(cand_eff_lens)
                        cand_max = max(micro_max_len, max(cand_eff_lens))
                        cand_n_after = len(micro) + c_k
                        if micro or c_k > 1:
                            if is_packed_varlen_pf:
                                if (micro_raw_tok_sum + cand_sum_len) > pf_tok_cap:
                                    break
                            elif cand_max * cand_n_after > pf_tok_cap:
                                break
                        if micro:
                            if micro_vram is not None and micro_vram.raw_free_gib > 0.0:
                                avg_kv_tok = (
                                    float(micro_raw_tok_sum + cand_sum_len) / float(cand_n_after)
                                    if is_packed_varlen_pf
                                    else float(cand_max)
                                )
                                est_staged_b = cand_n_after * (
                                    (self.pool_ctl.rec_bytes_per_slot / 1.25)
                                    + avg_kv_tok * (self.pool_ctl.kv_bytes_per_tok / 1.25)
                                )
                                max_staged_b = max(
                                    256.0 * (1024.0 ** 2),
                                    float(micro_vram.raw_free_gib) * 0.35 * float(1024 ** 3),
                                )
                                if est_staged_b > max_staged_b:
                                    break
                            cand_tok_cost = sum(pl + (gen_res if pl > 0 else 0) + rec_eq for pl in c_lens)
                            m_dec = self.admission_gate.can_admit(
                                n_total_after=len(slots) + len(staged) + cand_n_after,
                                extra_staged=cand_n_after,
                                next_prompt_toks=(cand_sum_len if is_packed_varlen_pf else cand_max),
                                next_prompt_lens=(c_lens if c_k > 1 else None),
                                staged_prompt_lens=staged_lens_cur,
                                cur_active_tokens=cur_tok_base + micro_tok_sum,
                                next_slot_token_cost=cand_tok_cost,
                                executor=executor,
                                cache=cache,
                                vram_snap=micro_vram,
                                pending_micro_blks=micro_blks_sum,
                            )
                            if not m_dec.allowed:
                                if m_dec.reason == "token_budget":
                                    self.token_budget_pause_count += 1
                                    hit_tok_pause = True
                                elif m_dec.reason != "hard_slot_cap":
                                    self.watermark_pause_count += 1
                                break
                        if micro_pf_grp is _UNSET_PF_GRP:
                            micro_pf_grp = cand_pf_grps[0]
                        for _mi in range(c_k):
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
                        alloc_retries_before = _cuda_alloc_retry_count(torch, self.device)
                        try:
                            with executor.suspend_piecewise():
                                batch_slots = prefill_batch_fn([p for _, p, _ in micro])
                        except Exception as exc:
                            if hasattr(self.backend, "_hooks_suspended"):
                                self.backend._hooks_suspended = prev_susp
                            # CRITICAL FIX #1 & #4: Zero Prefill-to-Pool Poisoning!
                            # Halve micro-batch caps and retry in-place WITHOUT touching decode pool or batch_ctl!
                            if oom_coord.handle_prefill_micro_batch_oom(
                                exc,
                                micro=micro,
                                micro_max_len=micro_max_len,
                                micro_raw_tok_sum=micro_raw_tok_sum,
                                is_packed_varlen=is_packed_varlen_pf,
                                queue=queue,
                                has_async_pipe=(async_pipe is not None),
                            ):
                                continue
                            raise
                        finally:
                            if hasattr(self.backend, "_hooks_suspended"):
                                self.backend._hooks_suspended = prev_susp
                        if len(batch_slots) != len(micro):
                            raise ValueError(
                                f"prefill_batch_fn returned {len(batch_slots)} slots for {len(micro)} items"
                            )
                        alloc_retries_after = _cuda_alloc_retry_count(torch, self.device)
                        retry_delta = max(0, alloc_retries_after - alloc_retries_before)
                        if retry_delta > 0:
                            prefill_retry.on_alloc_thrash(
                                micro_len=len(micro),
                                micro_max_len=micro_max_len,
                                micro_raw_tok_sum=micro_raw_tok_sum,
                                is_packed_varlen=is_packed_varlen_pf,
                                retry_delta=retry_delta,
                            )
                        else:
                            prefill_retry.on_clean_wave()
                        for (o_it, p_arg, _), slot in zip(micro, batch_slots):
                            slots.orig_by_slot[id(slot)] = (o_it, p_arg) if async_pipe is not None else o_it
                            staged.append(slot)
                        if can_incr_splice and staged:
                            if not _commit_staged_batch():
                                return
                        if (
                            self.pool_ctl.max_active_tokens > 0
                            and slots.active_tokens_total(staged, rec_equiv_tokens=rec_eq)
                            >= self.pool_ctl.max_active_tokens
                        ):
                            hit_tok_pause = True
                            break
                        continue
                    elif len(micro) == 1:
                        seq_group = [micro[0]]
                    elif grp_k <= 1:
                        break
                    # When `grp_k > 1` and `len(micro) == 0` (e.g., coupled_group exceeds micro token/slot
                    # cap or mixes `prefill_group`s), fall through cleanly to atomic sequential prefill!

                if not seq_group:
                    for _gi in range(grp_k):
                        o_it, p_arg = _pop_next_item()
                        e_tok = (
                            0
                            if next_is_prefilled
                            else (_est_item_tokens(p_arg) if async_pipe is not None else _est_item_tokens(o_it))
                        )
                        seq_group.append((o_it, p_arg, e_tok))

                group_slots: list[PrefilledSlot] = []
                group_oom_handled = False
                for g_idx, (orig_item, prep_arg, est_tok_before) in enumerate(seq_group):
                    prev_susp = getattr(self.backend, "_hooks_suspended", False)
                    if hasattr(self.backend, "_hooks_suspended"):
                        self.backend._hooks_suspended = True
                    try:
                        with executor.suspend_piecewise():
                            slot = prefill_fn(prep_arg)
                    except Exception as exc:
                        if hasattr(self.backend, "_hooks_suspended"):
                            self.backend._hooks_suspended = prev_susp
                        # Release any already-prefilled sibling slots of this coupled_group before OOM recovery!
                        if group_slots:
                            slots.release_staged_slots(self.backend, group_slots)
                            for gs in group_slots:
                                slots.orig_by_slot.pop(id(gs), None)
                            group_slots.clear()
                        for o_rem, p_rem, _ in reversed(seq_group[g_idx + 1 :]):
                            queue.appendleft((o_rem, p_rem) if async_pipe is not None else o_rem)
                        handled, cache = oom_coord.handle_prefill_single_oom(
                            torch,
                            exc,
                            orig_item=orig_item,
                            prep_arg=prep_arg,
                            queue=queue,
                            has_async_pipe=(async_pipe is not None),
                            slots=slots,
                            staged=staged,
                            cache=cache,
                            executor=executor,
                            ctl=ctl,
                            n_done=n_done,
                            soft_preempt_fn=_soft_preempt,
                        )
                        for o_prev, p_prev, _ in reversed(seq_group[:g_idx]):
                            queue.appendleft((o_prev, p_prev) if async_pipe is not None else o_prev)
                        if handled:
                            group_oom_handled = True
                            break
                        raise
                    finally:
                        if hasattr(self.backend, "_hooks_suspended"):
                            self.backend._hooks_suspended = prev_susp

                    prefill_retry.on_clean_wave()
                    if (
                        (not self.token_budget_blind_alerted)
                        and self.pool_ctl.max_active_tokens > 0
                        and (not next_is_prefilled)
                        and est_tok_before == 0
                        and int(slot.prompt_len) >= blind_prompt_min
                    ):
                        self.token_budget_blind_alerted = True
                        msg = (
                            f"[ALERT][TOKEN_BUDGET_BLIND] phase={self.phase} prefilled prompt_len={int(slot.prompt_len)} "
                            f"tokens (budget={self.pool_ctl.max_active_tokens}), but work item exposed 0 tokens to auto_token_budget! "
                            f"Add 'prompt_len' or 'prompt_ids' to work dicts so celeris can gate admission before OOM."
                        )
                        self.alerts_emitted.append(msg)
                        print(msg, flush=True)
                    slots.orig_by_slot[id(slot)] = (orig_item, prep_arg) if async_pipe is not None else orig_item
                    group_slots.append(slot)

                if group_oom_handled:
                    break
                staged.extend(group_slots)
                if can_incr_splice and len(staged) >= incr_flush_every:
                    if not _commit_staged_batch():
                        return
                if (
                    self.pool_ctl.max_active_tokens > 0
                    and slots.active_tokens_total(staged, rec_equiv_tokens=rec_eq) >= self.pool_ctl.max_active_tokens
                ):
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
            self.pool_ctl.maybe_expand_token_budget(hit_tok_pause)

        if total_expected > 0:
            _emit_cb_hb(cur_bs=init_batch_size, force=True)

        _last_preempt_poll_ts = time.monotonic()
        _step_state_bucket_b: int | None = None
        _step_state_active_t: Any = None

        def _reprep_step() -> None:
            if isinstance(self.backend, (HybridPagedRecurrentBackend, PureRecurrentStaticBackend)):
                self.backend.prepare_step(
                    cache, _step_state_active_t, step_len=1, bucket_b=_step_state_bucket_b, need_rec_snapshot=False
                )
            elif isinstance(self.backend, PagedRadixBackend):
                self.backend.prepare_step(cache, _step_state_active_t, step_len=1, bucket_b=_step_state_bucket_b)
            elif isinstance(self.backend, StandardCacheBackend):
                self.backend.prepare_step(cache, _step_state_active_t, need_rec_snapshot=False)
            else:
                self.backend.prepare_step(cache, _step_state_active_t)

        try:
            while _has_pending() or (not slots.is_empty):
                _drained_async_this_iter = False
                if flusher.pending is not None and (not slots.is_empty):
                    _must_drain_async = (
                        (step_counter - int(flusher.pending["staged_at_step"])) >= int(flusher.pending["lookahead"])
                        or (wave0_ramp_pending and step_counter >= wave0_ramp_target_step)
                    )
                    _drained_async_this_iter, _ = flusher.drain_async(slots, block=_must_drain_async)
                    if _drained_async_this_iter:
                        _hb_now = time.monotonic()
                        if (_hb_now - _cb_last_hb[0]) >= 5.0:
                            _emit_cb_hb(cur_bs=len(slots), force=False)
                        if (_hb_now - _last_decode_ack_ts) >= 5.0:
                            _poll_ctl()
                        if any(slots.done):
                            _evict_finished_slots()
                if (not slots.is_empty) and flusher.pending is None and (any(slots.done) or flusher.just_flushed_window):
                    if any(slots.done):
                        _evict_finished_slots()
                _window_boundary = bool(_drained_async_this_iter or flusher.just_flushed_window)
                flusher.just_flushed_window = False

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
                            raise GPUPreemptedError(
                                _msg_p, gpu_key=str(_pre_req.get("gpu_key") or ""), requester_info=_pre_req
                            )

                if slots.is_empty:
                    if not _has_pending():
                        break
                    ooms_before = int(getattr(ctl, "oom_count", 0))
                    target_bs = _poll_ctl()
                    _refill_to_target(target_bs)
                    if not slots.is_empty:
                        _poll_ctl()
                    if slots.is_empty:
                        if _has_pending() and (
                            oom_coord.prefill_inproc_retried or int(getattr(ctl, "oom_count", 0)) > ooms_before
                        ):
                            continue
                        break
                elif (
                    _has_pending()
                    and step_counter > 0
                    and step_counter > kv_preempt_cooldown_step
                    and (_window_boundary or (wave0_ramp_pending and step_counter >= wave0_ramp_target_step))
                ):
                    is_ramp_trigger = bool(wave0_ramp_pending and step_counter >= wave0_ramp_target_step)
                    can_refill_now = (
                        True
                        if (step_hook is None or not hasattr(step_hook, "can_refill"))
                        else bool(step_hook.can_refill())
                    )
                    if is_ramp_trigger and (can_refill_now or step_counter >= wave0_ramp_target_step + base_check_every):
                        wave0_ramp_pending = False
                    if can_refill_now:
                        if is_ramp_trigger and (not _window_boundary):
                            _evict_finished_slots()
                        target_bs = _poll_ctl()
                        if (target_bs - len(slots)) >= self.refill_min_free:
                            _refill_to_target(target_bs)
                            if not slots.is_empty:
                                _poll_ctl()
                            if slots.is_empty:
                                continue

                cur_b = len(slots)
                cursor_snap = slots.snapshot_step_cursors(step_counter)
                step_snapshot: Any = None
                step_prepared = False
                step_in_hook = False
                had_graphs_before_step = False
                step_flushed_last_mask: list[int] | None = None
                step_staged_async = False
                step_spec_appended: list[int] | None = None

                try:
                    logits_step = self.adapter.project_logits(slots.h[:, -1, :])
                    if self.repetition_penalty != 1.0:
                        hist_t = slots.build_repetition_penalty_history(torch)
                        if hist_t is not None:
                            logits_step = apply_repetition_penalty(logits_step, hist_t, self.repetition_penalty)
                    if self.logits_processor is not None:
                        _prev_lp_susp = getattr(self.backend, "_hooks_suspended", False)
                        if hasattr(self.backend, "_hooks_suspended"):
                            self.backend._hooks_suspended = True
                        try:
                            logits_step = self.logits_processor(step_counter, logits_step, slots.meta)
                        finally:
                            if hasattr(self.backend, "_hooks_suspended"):
                                self.backend._hooks_suspended = _prev_lp_susp
                    u_col = slots.draw_uniform_col(torch, temperature=self.temperature, check_every=self.check_every)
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

                    was_done = slots.done_gpu
                    just_eos = (~was_done) & is_eos_t
                    appending = (~was_done) & (~is_eos_t)
                    slots.tok_counts_gpu = slots.tok_counts_gpu + appending.long()
                    just_cap = appending & (slots.tok_counts_gpu >= slots.slot_max_toks_gpu)
                    slots.done_gpu = was_done | just_eos | just_cap
                    slots.hit_cap_gpu = slots.hit_cap_gpu | just_cap
                    active_t = (~slots.done_gpu).long()
                    slots.step_tok_buf.append((nxt, appending))
                    if auto_mt_prefix_cache:
                        slots.step_act_buf.append(active_t)
                    step_counter += 1

                    _eff_ce = _current_check_every()
                    _all_at_cap_now = (
                        flusher.pending is None
                        and all(
                            (len(slots.tokens[_bi]) + len(slots.step_tok_buf)) >= slots.max_toks[_bi]
                            for _bi in range(cur_b)
                        )
                    )
                    if len(slots.step_tok_buf) >= _eff_ce or _all_at_cap_now:
                        _spec_may_run = bool(
                            spec_runner is not None and spec_runner.may_run(slots, cache, step_hook=step_hook)
                        )
                        _can_async_now = bool(
                            flusher.is_cuda_async
                            and _eff_ce >= 4
                            and flusher.pending is None
                            and (not _all_at_cap_now)
                            and (step_hook is None)
                            and (not auto_mt_prefix_cache)
                            and (self.repetition_penalty == 1.0)
                            and (not _spec_may_run)
                        )
                        if _can_async_now and flusher.stage_async(
                            slots, cache, step_counter=step_counter, lookahead=min(4, max(2, _eff_ce // 4))
                        ):
                            step_staged_async = True
                        else:
                            step_flushed_last_mask = flusher.flush_sync(slots, cache)
                            flusher.just_flushed_window = True
                            if all(slots.done):
                                _evict_finished_slots()
                                flusher.just_flushed_window = False
                                continue
                            _hb_now = time.monotonic()
                            if (_hb_now - _cb_last_hb[0]) >= 5.0:
                                _emit_cb_hb(cur_bs=len(slots), force=False)
                            if (_hb_now - _last_decode_ack_ts) >= 5.0:
                                _poll_ctl()

                    feed_id = torch.where(active_t.bool(), nxt, slots.pad_t)

                    spec_handled = False
                    if spec_runner is not None:
                        spec_out = spec_runner.try_step(
                            torch,
                            slots=slots,
                            cache=cache,
                            executor=executor,
                            flusher=flusher,
                            feed_id=feed_id,
                            active_t=active_t,
                            cpos_all=cpos_all,
                            step_hook=step_hook,
                            step_flushed_last_mask=step_flushed_last_mask,
                            evict_fn=_evict_finished_slots,
                        )
                        cache = spec_out.cache
                        cpos_all = spec_out.cpos_all
                        step_prepared = spec_out.step_prepared
                        step_snapshot = spec_out.step_snapshot
                        step_spec_appended = spec_out.step_spec_appended
                        step_flushed_last_mask = spec_out.step_flushed_last_mask
                        spec_handled = spec_out.handled
                        if spec_out.all_done_evicted:
                            continue

                    if not spec_handled:
                        if isinstance(self.backend, (HybridPagedRecurrentBackend, PureRecurrentStaticBackend)):
                            bucket_b = executor.resolve_bucket_for(cur_b, cache=cache)
                            need_rec_snap = executor.needs_rec_snapshot(cur_b=cur_b, cache=cache, bucket_b=bucket_b)
                            active_for_prep: Any = active_t if need_rec_snap else [not d for d in slots.done]
                            cur_kv_len, step_snapshot = self.backend.prepare_step(
                                cache, active_for_prep, step_len=1, bucket_b=bucket_b, need_rec_snapshot=need_rec_snap
                            )
                            _step_state_bucket_b = int(getattr(cache, "_step_bucket_b", bucket_b) or bucket_b)
                        elif isinstance(self.backend, PagedRadixBackend):
                            bucket_b = executor.resolve_bucket_for(cur_b, cache=cache)
                            need_rec_snap = executor.needs_rec_snapshot(cur_b=cur_b, cache=cache, bucket_b=bucket_b)
                            active_for_prep = active_t if need_rec_snap else [not d for d in slots.done]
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
                            step_hook.on_before_step(slots.cur_pos)
                        attn_mask = self.backend.attention_mask(cache, active_t)
                        pos_step = self.adapter.make_decode_position_ids(
                            slots.cur_pos, step_len=1, rope_deltas=slots.rope_deltas
                        )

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

                        is_rec_spec_cur = isinstance(cache, (HybridPagedRecurrentCache, PureRecurrentStaticCache))
                        _gb1_t0 = (
                            time.perf_counter()
                            if (
                                spec_runner is not None
                                and cur_b == 1
                                and is_rec_spec_cur
                                and spec_runner.graph_b1_steps < 16
                            )
                            else 0.0
                        )
                        with step_lease.acquire(
                            cache,
                            step_snapshot,
                            has_rec_snap=_has_rec_snap_step,
                            cpu_bytes=_snap_cpu_b,
                        ):
                            slots.h, cache = executor.execute_step(
                                feed_ids=feed_id[:, None],
                                position_ids=pos_step,
                                past_key_values=cache,
                                cache_position=cpos_step,
                                attention_mask=attn_mask,
                                cache_version=int(getattr(cache, "version", 0)),
                                rollback_fn=step_lease.rollback,
                                prepare_replay_fn=_reprep_step,
                            )
                            step_snapshot = None
                        if _gb1_t0 > 0.0 and step_counter > 2 and spec_runner is not None:
                            spec_runner.record_b1_graph_step(time.perf_counter() - _gb1_t0)

                        if auto_mt_prefix_cache:
                            if slots.step_tok_buf:
                                slots.step_tok_buf_fwd_ran = len(slots.step_tok_buf)
                            elif slots.pending_last_active_for_clean is not None:
                                for bi, a_v in enumerate(slots.pending_last_active_for_clean):
                                    if bi < len(slots.clean_rec_len) and slots.clean_rec_len[bi] >= 0:
                                        if a_v:
                                            slots.clean_rec_len[bi] += 1
                                        else:
                                            slots.clean_rec_len[bi] = -1
                                slots.pending_last_active_for_clean = None
                        if not notified_resident_active:
                            notified_resident_active = True
                            try:
                                from velarun.pipeline.resident import notify_resident_compute_active as _vr_notify_active

                                _vr_notify_active()
                            except Exception:
                                pass
                        slots.cur_pos = slots.cur_pos + active_t
                        slots.tail_real_lens = slots.tail_real_lens + active_t
                        if not paged_cpu_peak_kv:
                            cur_kv_mean = self.backend.mean_kv_per_head(cache, slots.tail_real_lens)
                            slots.peak_kv = torch.where(
                                active_t.bool(), torch.maximum(slots.peak_kv, cur_kv_mean), slots.peak_kv
                            )
                        if step_hook is not None and hasattr(step_hook, "on_after_step"):
                            step_in_hook = True
                            _prev_ah_susp = getattr(self.backend, "_hooks_suspended", False)
                            if hasattr(self.backend, "_hooks_suspended"):
                                self.backend._hooks_suspended = True
                            try:
                                cache, slots.tail_real_lens = step_hook.on_after_step(
                                    cache=cache,
                                    active_t=active_t,
                                    cur_pos=slots.cur_pos,
                                    tail_real_lens=slots.tail_real_lens,
                                )
                            finally:
                                if hasattr(self.backend, "_hooks_suspended"):
                                    self.backend._hooks_suspended = _prev_ah_susp
                            if isinstance(cache, PagedRadixCache) and not bool(
                                getattr(step_hook, "read_only_cache", False)
                            ):
                                cache._bt_version += 1
                            self.backend.bind(cache)
                            step_in_hook = False
                except Exception as exc:
                    handled, step_counter, cache, set_kv_cd = oom_coord.handle_decode_step_oom(
                        torch,
                        exc,
                        cursor_snap=cursor_snap,
                        step_prepared=step_prepared,
                        step_in_hook=step_in_hook,
                        step_snapshot=step_snapshot,
                        had_graphs_before_step=had_graphs_before_step,
                        step_spec_appended=step_spec_appended,
                        step_staged_async=step_staged_async,
                        step_flushed_last_mask=step_flushed_last_mask,
                        slots=slots,
                        cache=cache,
                        queue=queue,
                        executor=executor,
                        flusher=flusher,
                        ctl=ctl,
                        n_done=n_done,
                        paged_cpu_peak_kv=paged_cpu_peak_kv,
                        step_hook=step_hook,
                        evict_fn=_evict_finished_slots,
                        soft_preempt_fn=_soft_preempt,
                        on_slot_finished=_on_slot_finished,
                    )
                    if handled:
                        if set_kv_cd:
                            kv_preempt_cooldown_step = step_counter
                        continue
                    raise

            ctl.poll_batch(n_done, phase=self.phase)
            finish_worker.close(rethrow=True)
        finally:
            if _has_scoped_unwind and (
                self.pool_ctl._applied_hard_cap or self.pool_ctl.hard_max_slots > 0 or self.pool_ctl.is_fixed_pool
            ):
                self.pool_ctl.sync_hard_max_to_ctl(ctl, 0, step=n_done, phase=self.phase, is_fixed=False)
            finish_worker.close(rethrow=False)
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
                "token_budget_adjustments": int(self.pool_ctl.token_budget_adjustments),
                "max_active_tokens": int(self.pool_ctl.max_active_tokens),
                "recurrent_state_bytes_per_slot": int(self.pool_ctl.rec_bytes_per_slot),
                "recurrent_equiv_tokens_per_slot": int(self.pool_ctl.rec_equiv_tokens),
                "spec_draft_steps": int(speculator.stats.draft_steps) if speculator is not None else 0,
                "spec_accepted_tokens": int(speculator.stats.draft_tokens_accepted) if speculator is not None else 0,
                "missing_fast_kernels": list(insp.missing_fast_kernels),
                "alerts": list(self.alerts_emitted),
                "async_flushes": int(flusher.async_flush_count),
                "coupled_groups": len(coupled_group_counts),
            }
            if isinstance(self.backend, PagedRadixBackend):
                radix = getattr(self.backend, "radix_tree", None)
                if radix is not None:
                    hits_now = int(getattr(radix, "hits", getattr(radix, "prefix_hits", 0)) or 0)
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
                if not self.pool_ctl.is_fixed_pool:
                    snap_e = self.vram_probe.query()
                    if snap_e is not None and snap_e.total_gib > 0.0:
                        if snap_e.raw_free_gib < max(1.0, snap_e.total_gib * 0.15):
                            try:
                                torch.cuda.empty_cache()
                                snap_e2 = self.vram_probe.query()
                                if (
                                    snap_e2 is not None
                                    and snap_e2.raw_free_gib < max(0.75, snap_e2.total_gib * 0.12)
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
            step_lease.release()
            flusher.close()
        return finished


__all__ = [
    "CacheBackend",
    "ContinuousBatchDecoder",
    "DecodeConfig",
    "DecodeHook",
    "FinishedSlot",
    "HybridNonUniformCacheBackend",
    "PrefilledSlot",
    "StandardCacheBackend",
]
