"""Length-invariant token-budget batching and VRAM-derived KV budget estimation.

Solves variable-length benchmark oscillation (e.g., LongBench 2K–32K sub-tasks,
multi-duration video prompts, or multi-turn agent traces) where fixed sequence-count
`batch_size` either wastes minutes ramping up on short tasks or OOMs on long tasks:

  - `estimate_kv_bytes_per_token`: derives per-token KV cache memory directly from any
    HF model/config/adapter (supports GQA, MQA, MLA, and FP8/BF16/FP16/FP32 KV).
  - `estimate_token_budget`: converts live free VRAM into a safe active-token budget.
  - `sort_by_length` / `restore_order`: groups similar lengths to eliminate padding waste
    while preserving exact original output ordering.
  - `pack_waves_by_token_budget`: pure wave packer for `"padded"` (`max_len * B <= T`)
    and `"packed"` (`sum(len) <= T`) execution.
  - `TokenBudgetBatcher`: adaptive wave runner with mid-run CUDA OOM backoff
    (`budget *= 0.75`, zero lost progress) and gentle headroom growth.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Literal, Sequence, TypeVar

from celeris.kv_utils import get_attn_dims
from celeris.runtime_hooks import clear_cuda, is_cuda_oom

T = TypeVar("T")
R = TypeVar("R")

PackMode = Literal["padded", "packed"]


def _dtype_bytes(kv_dtype: Any) -> float:
    if kv_dtype is None:
        return 2.0
    if isinstance(kv_dtype, (int, float)):
        return max(0.5, float(kv_dtype))
    s = str(kv_dtype).lower().strip()
    if any(tok in s for tok in ("fp8", "float8", "e4m3", "e5m2", "int8", "uint8")):
        return 1.0
    if any(tok in s for tok in ("int4", "nf4", "fp4")):
        return 0.5
    if any(tok in s for tok in ("float32", "fp32")):
        return 4.0
    return 2.0


def estimate_kv_bytes_per_token(
    model_or_config: Any,
    *,
    kv_dtype: Any = None,
    overhead_factor: float = 1.25,
) -> float:
    """Estimate total KV-cache bytes per active token across all layers (with safety margin).

    Supports standard MHA/GQA/MQA (`2 * n_layers * n_kv_heads * head_dim`) and DeepSeek-style
    MLA (`n_layers * (kv_lora_rank + qk_rope_head_dim)`).
    """
    cfg = getattr(model_or_config, "config", model_or_config)
    if hasattr(model_or_config, "model") and hasattr(model_or_config, "layers"):
        # ModelAdapter passed directly
        cfg = getattr(model_or_config.model, "config", cfg)
    sub_cfg = getattr(cfg, "text_config", None) or getattr(cfg, "llm_config", None) or cfg

    n_layers = int(getattr(sub_cfg, "num_hidden_layers", 0) or getattr(sub_cfg, "n_layer", 0) or 0)
    if n_layers <= 0 and hasattr(model_or_config, "layers"):
        try:
            n_layers = len(model_or_config.layers)
        except Exception:
            n_layers = 0
    if n_layers <= 0:
        n_layers = 32

    # Hybrid Linear/GDN/Mamba + FullAttn models (e.g., Qwen3.5, Olmo-Hybrid, Granite, Jamba) only
    # store O(T) KV cache on full-attention layers; linear/SSM layers hold O(1) recurrent state.
    kv_layers = n_layers
    layer_types = getattr(sub_cfg, "layer_types", None) or getattr(sub_cfg, "layers_block_type", None)
    if isinstance(layer_types, (list, tuple)) and len(layer_types) > 0:
        n_full_lt = sum(
            1
            for t in layer_types
            if ("full" in str(t).lower()) or (str(t).lower().strip() == "attention")
        )
        if 0 < n_full_lt < len(layer_types):
            kv_layers = n_full_lt
    else:
        fa_int = int(getattr(sub_cfg, "full_attention_interval", 0) or 0)
        if fa_int > 1:
            kv_layers = max(1, n_layers // fa_int)

    elem_b = _dtype_bytes(kv_dtype)
    kv_lora = getattr(sub_cfg, "kv_lora_rank", None)
    rope_hd = getattr(sub_cfg, "qk_rope_head_dim", None)
    if kv_lora is not None and rope_hd is not None:
        raw_bytes = float(kv_layers) * float(int(kv_lora) + int(rope_hd)) * elem_b
        return max(64.0, raw_bytes * float(overhead_factor))

    n_kv = int(
        getattr(sub_cfg, "num_key_value_heads", 0)
        or getattr(sub_cfg, "num_attention_heads", 0)
        or getattr(sub_cfg, "n_head", 0)
        or 0
    )
    head_dim = int(getattr(sub_cfg, "head_dim", 0) or 0)
    if head_dim <= 0:
        hidden = int(getattr(sub_cfg, "hidden_size", 0) or getattr(sub_cfg, "n_embd", 0) or 0)
        n_q = int(getattr(sub_cfg, "num_attention_heads", 0) or getattr(sub_cfg, "n_head", 0) or 0)
        if hidden > 0 and n_q > 0:
            head_dim = hidden // n_q
    if (n_kv <= 0 or head_dim <= 0) and hasattr(model_or_config, "named_modules"):
        try:
            _, n_kv_d, head_dim_d = get_attn_dims(model_or_config)
            n_kv = n_kv or int(n_kv_d)
            head_dim = head_dim or int(head_dim_d)
        except Exception:
            pass
    if n_kv <= 0:
        n_kv = 8
    if head_dim <= 0:
        head_dim = 128

    raw_bytes = 2.0 * float(kv_layers) * float(n_kv) * float(head_dim) * elem_b
    return max(64.0, raw_bytes * float(overhead_factor))


def estimate_recurrent_state_bytes_per_slot(
    model_or_config: Any,
    *,
    state_dtype_bytes: float = 4.0,
    overhead_factor: float = 1.25,
) -> float:
    """Estimate O(1) per-slot recurrent/SSM state bytes for hybrid models (GDN, Mamba-2, Jamba).

    Returns `0.0` for pure Full-Attention transformers so dense models incur zero budget penalty.
    """
    cfg = getattr(model_or_config, "config", model_or_config)
    if hasattr(model_or_config, "model") and hasattr(model_or_config, "layers"):
        cfg = getattr(model_or_config.model, "config", cfg)
    sub_cfg = getattr(cfg, "text_config", None) or getattr(cfg, "llm_config", None) or cfg

    layer_types = getattr(sub_cfg, "layer_types", None) or getattr(sub_cfg, "layers_block_type", None)
    n_rec = 0
    if isinstance(layer_types, (list, tuple)) and len(layer_types) > 0:
        n_rec = sum(
            1
            for t in layer_types
            if any(k in str(t).lower() for k in ("linear", "mamba", "ssm", "delta", "gla", "rwkv"))
        )
    else:
        fa_int = int(getattr(sub_cfg, "full_attention_interval", 0) or 0)
        n_layers = int(getattr(sub_cfg, "num_hidden_layers", 0) or getattr(sub_cfg, "n_layer", 0) or 0)
        if fa_int > 1 and n_layers > 0:
            n_rec = max(0, n_layers - max(1, n_layers // fa_int))
    if n_rec <= 0:
        return 0.0

    # GatedDeltaNet / Linear-Attention: [H_v, D_k, D_v] FP32 matrix state per layer
    h_v = int(getattr(sub_cfg, "linear_num_value_heads", 0) or 0)
    dk = int(getattr(sub_cfg, "linear_key_head_dim", 0) or 0)
    dv = int(getattr(sub_cfg, "linear_value_head_dim", 0) or 0)
    if h_v > 0 and dk > 0 and dv > 0:
        raw = float(n_rec) * float(h_v) * float(dk) * float(dv) * float(state_dtype_bytes)
        return raw * float(overhead_factor)

    # Mamba / Mamba-2 (e.g., Granite-4.0-h, Jamba): [n_heads, d_head, d_state] FP32 SSM state
    m_h = int(getattr(sub_cfg, "mamba_n_heads", 0) or 0)
    m_dh = int(getattr(sub_cfg, "mamba_d_head", 0) or 0)
    m_ds = int(getattr(sub_cfg, "mamba_d_state", 0) or 0)
    if m_h > 0 and m_dh > 0 and m_ds > 0:
        raw = float(n_rec) * float(m_h) * float(m_dh) * float(m_ds) * float(state_dtype_bytes)
        return raw * float(overhead_factor)

    # Conservative fallback for unknown recurrent layer type (~2 MiB/layer)
    return float(n_rec) * 2.0 * (1024.0 ** 2) * float(overhead_factor)


def estimate_decode_act_bytes_per_slot(
    model_or_config: Any,
    *,
    act_dtype_bytes: float = 2.0,
) -> float:
    """Estimate per-slot decode activation + logits + CUDA Graph static workspace bytes from model config."""
    cfg = getattr(model_or_config, "config", model_or_config)
    if hasattr(model_or_config, "model") and hasattr(model_or_config, "layers"):
        cfg = getattr(model_or_config.model, "config", cfg)
    sub_cfg = getattr(cfg, "text_config", None) or getattr(cfg, "llm_config", None) or cfg

    vocab = int(getattr(sub_cfg, "vocab_size", 0) or getattr(cfg, "vocab_size", 0) or 151936)
    hidden = int(getattr(sub_cfg, "hidden_size", 0) or getattr(sub_cfg, "n_embd", 0) or 2048)
    inter = int(getattr(sub_cfg, "intermediate_size", 0) or hidden * 3)
    n_layers = int(getattr(sub_cfg, "num_hidden_layers", 0) or getattr(sub_cfg, "n_layer", 0) or 32)
    # FP32 logits + sampling buffers (~3x vocab) + per-layer CUDA Graph retained MLP/attention intermediates
    logits_b = float(vocab) * 4.0 * 3.0
    graph_ws_b = float(hidden * 16 + inter * 4) * float(act_dtype_bytes) * float(max(4, n_layers)) * 2.5
    return max(64.0 * 1024.0, logits_b + graph_ws_b)


def estimate_token_budget(
    free_vram_gb: float,
    kv_bytes_per_tok: float,
    *,
    reserve_gb: float = 4.0,
    utilization: float = 0.78,
    min_tokens: int = 2048,
    max_tokens: int = 0,
) -> int:
    """Convert available free GPU VRAM (GiB) into a safe active-token budget."""
    avail_gb = max(0.0, (float(free_vram_gb) - float(reserve_gb)) * max(0.1, min(0.95, float(utilization))))
    bpt = max(64.0, float(kv_bytes_per_tok))
    raw = int((avail_gb * (1024.0 ** 3)) / bpt)
    budget = max(int(min_tokens), raw)
    if int(max_tokens) > 0:
        budget = min(budget, int(max_tokens))
    return max(1, budget)


def sort_by_length(
    items: Sequence[T],
    *,
    len_fn: Callable[[T], int],
    descending: bool = True,
) -> tuple[list[T], list[int]]:
    """Sort `items` by `len_fn(item)` and return `(sorted_items, orig_indices)`.

    Use `restore_order(results, orig_indices)` to recover exact input ordering.
    """
    pairs = [(i, int(len_fn(x)), x) for i, x in enumerate(items)]
    pairs.sort(key=lambda t: (-t[1] if descending else t[1], t[0]))
    sorted_items = [x for _, _, x in pairs]
    orig_indices = [i for i, _, _ in pairs]
    return sorted_items, orig_indices


def restore_order(results: Sequence[R], orig_indices: Sequence[int]) -> list[R]:
    """Restore results computed on `sort_by_length` output back to exact input order."""
    if len(results) != len(orig_indices):
        raise ValueError(f"Length mismatch: {len(results)} results vs {len(orig_indices)} indices")
    out: list[Any] = [None] * len(results)
    for res, orig_i in zip(results, orig_indices):
        out[orig_i] = res
    return out


def pack_waves_by_token_budget(
    items: Sequence[T],
    *,
    len_fn: Callable[[T], int],
    token_budget: int,
    max_batch_size: int = 0,
    mode: PackMode = "padded",
    gen_tokens_per_item: int = 0,
) -> list[list[T]]:
    """Greedily pack `items` into waves whose token cost fits within `token_budget`.

    - `mode="padded"`: `max(len + gen) * len(wave) <= token_budget` (left-padded dense batches).
    - `mode="packed"`: `sum(len + gen) <= token_budget` (ragged/paged/packed KV caches).
    Always admits at least 1 item per wave so extreme outliers never deadlock.
    """
    budget = max(1, int(token_budget))
    max_bs = int(max_batch_size or 0)
    gen_pad = max(0, int(gen_tokens_per_item))
    waves: list[list[T]] = []
    cur_wave: list[T] = []
    cur_sum = 0
    cur_max = 0

    for item in items:
        item_len = max(1, int(len_fn(item))) + gen_pad
        if not cur_wave:
            cur_wave = [item]
            cur_sum = item_len
            cur_max = item_len
            continue
        next_bs = len(cur_wave) + 1
        if max_bs > 0 and next_bs > max_bs:
            waves.append(cur_wave)
            cur_wave = [item]
            cur_sum = item_len
            cur_max = item_len
            continue
        next_cost = (max(cur_max, item_len) * next_bs) if mode == "padded" else (cur_sum + item_len)
        if next_cost <= budget:
            cur_wave.append(item)
            cur_sum += item_len
            if item_len > cur_max:
                cur_max = item_len
        else:
            waves.append(cur_wave)
            cur_wave = [item]
            cur_sum = item_len
            cur_max = item_len

    if cur_wave:
        waves.append(cur_wave)
    return waves


@dataclass
class TokenBudgetStats:
    """Telemetry emitted by `TokenBudgetBatcher` after running a sequence of waves."""

    waves_run: int = 0
    oom_rollbacks: int = 0
    budget_grows: int = 0
    initial_token_budget: int = 0
    final_token_budget: int = 0
    min_wave_bs: int = 0
    max_wave_bs: int = 0


class TokenBudgetBatcher:
    """Adaptive token-budget wave packer for variable-length multi-arm or fixed-wave workloads.

    Unlike fixed `batch_size` controllers, `token_budget` stays invariant across 10x prompt-length
    swings: once calibrated, long sub-tasks automatically pack into small waves (e.g. B=4 at 24K)
    and short sub-tasks immediately pack into large waves (e.g. B=48 at 2K) on wave 1.
    """

    def __init__(
        self,
        token_budget: int,
        *,
        min_token_budget: int = 2048,
        max_token_budget: int = 0,
        max_batch_size: int = 64,
        mode: PackMode = "padded",
        gen_tokens_per_item: int = 0,
        sort_by_len: bool = True,
        oom_shrink_factor: float = 0.75,
        grow_factor: float = 1.35,
        grow_below_vram_frac: float = 0.70,
        grow_after_waves: int = 2,
        device: Any = None,
        vram_free_total_fn: Callable[[], tuple[float, float] | None] | None = None,
        on_clear_cuda: Callable[[], None] | None = None,
    ) -> None:
        self.token_budget = max(1, int(token_budget))
        self.min_token_budget = max(1, int(min_token_budget))
        self.max_token_budget = max(0, int(max_token_budget))
        self.max_batch_size = max(0, int(max_batch_size))
        self.mode: PackMode = mode
        self.gen_tokens_per_item = max(0, int(gen_tokens_per_item))
        self.sort_by_len = bool(sort_by_len)
        self.oom_shrink_factor = min(0.95, max(0.25, float(oom_shrink_factor)))
        self.grow_factor = max(1.05, float(grow_factor))
        self.grow_below_vram_frac = min(0.90, max(0.30, float(grow_below_vram_frac)))
        self.grow_after_waves = max(1, int(grow_after_waves))
        self.device = device
        self._vram_fn = vram_free_total_fn
        self._on_clear_cuda = on_clear_cuda
        self._oom_ceiling: int | None = None
        self._low_vram_streak = 0
        self.stats = TokenBudgetStats(
            initial_token_budget=self.token_budget,
            final_token_budget=self.token_budget,
        )

    @classmethod
    def from_model(
        cls,
        model_or_config: Any,
        *,
        device: Any = None,
        kv_dtype: Any = None,
        reserve_gb: float = 4.0,
        utilization: float = 0.78,
        overhead_factor: float = 1.25,
        fallback_token_budget: int = 65536,
        vram_free_total_fn: Callable[[], tuple[float, float] | None] | None = None,
        **kwargs: Any,
    ) -> "TokenBudgetBatcher":
        """Auto-calibrate initial `token_budget` from live free VRAM and model KV geometry."""
        info = vram_free_total_fn() if vram_free_total_fn is not None else cls._query_cuda_vram(device)
        if info is not None:
            free_gb, _tot_gb = info
            bpt = estimate_kv_bytes_per_token(
                model_or_config, kv_dtype=kv_dtype, overhead_factor=overhead_factor
            )
            budget = estimate_token_budget(
                free_gb, bpt, reserve_gb=reserve_gb, utilization=utilization
            )
        else:
            budget = int(fallback_token_budget)
        return cls(
            budget,
            device=device,
            vram_free_total_fn=vram_free_total_fn,
            **kwargs,
        )

    @staticmethod
    def _query_cuda_vram(device: Any) -> tuple[float, float] | None:
        try:
            import torch  # type: ignore[import-not-found]
        except Exception:
            return None
        if not torch.cuda.is_available():
            return None
        dev = device if device is not None else torch.device("cuda:0")
        if getattr(dev, "type", str(dev)) != "cuda":
            return None
        try:
            free_b, tot_b = torch.cuda.mem_get_info(dev)
            cached_free_b = max(
                0,
                int(torch.cuda.memory_reserved(dev)) - int(torch.cuda.memory_allocated(dev)),
            )
            return float(free_b + cached_free_b) / 1e9, float(tot_b) / 1e9
        except Exception:
            return None

    def _pop_next_wave(
        self,
        queue: deque[tuple[int, int, T]],
    ) -> list[tuple[int, int, T]]:
        budget = max(1, int(self.token_budget))
        max_bs = int(self.max_batch_size)
        wave: list[tuple[int, int, T]] = []
        cur_sum = 0
        cur_max = 0
        while queue:
            idx, cost_len, item = queue[0]
            if not wave:
                wave.append(queue.popleft())
                cur_sum = cost_len
                cur_max = cost_len
                continue
            next_bs = len(wave) + 1
            if max_bs > 0 and next_bs > max_bs:
                break
            next_cost = (max(cur_max, cost_len) * next_bs) if self.mode == "padded" else (cur_sum + cost_len)
            if next_cost <= budget:
                wave.append(queue.popleft())
                cur_sum += cost_len
                if cost_len > cur_max:
                    cur_max = cost_len
            else:
                break
        return wave

    def _maybe_grow_after_wave(self, wave_cost: int, wave_bs: int) -> None:
        # Only grow when the wave was actually constrained by token_budget (not max_batch_size or tail)
        if self.max_batch_size > 0 and wave_bs >= self.max_batch_size:
            return
        if wave_cost < int(self.token_budget * 0.70):
            return
        info = self._vram_fn() if self._vram_fn is not None else self._query_cuda_vram(self.device)
        if info is None:
            return
        free_gb, tot_gb = info
        if tot_gb <= 0.0:
            return
        used_frac = max(0.0, min(1.0, (tot_gb - free_gb) / tot_gb))
        if used_frac >= self.grow_below_vram_frac:
            self._low_vram_streak = 0
            return
        self._low_vram_streak += 1
        if self._low_vram_streak < self.grow_after_waves:
            return
        self._low_vram_streak = 0
        next_b = int(self.token_budget * self.grow_factor)
        if self._oom_ceiling is not None:
            next_b = min(next_b, max(self.token_budget, (self.token_budget + self._oom_ceiling) // 2))
        if self.max_token_budget > 0:
            next_b = min(next_b, self.max_token_budget)
        if next_b > self.token_budget:
            self.token_budget = next_b
            self.stats.budget_grows += 1
            self.stats.final_token_budget = self.token_budget

    def run(
        self,
        items: Sequence[T],
        wave_fn: Callable[[list[T]], Sequence[R]],
        *,
        len_fn: Callable[[T], int],
    ) -> list[R]:
        """Execute `wave_fn(wave_items)` across `items` using adaptive token-budget waves.

        Preserves exact input order in the returned `list[R]`, even when `sort_by_len=True`
        or when CUDA OOM causes a wave to split and retry at a smaller `token_budget`.
        """
        if not items:
            return []
        gen_pad = self.gen_tokens_per_item
        indexed = [(i, max(1, int(len_fn(x))) + gen_pad, x) for i, x in enumerate(items)]
        if self.sort_by_len:
            indexed.sort(key=lambda t: (-t[1], t[0]))
        queue: deque[tuple[int, int, T]] = deque(indexed)
        out: list[Any] = [None] * len(items)

        while queue:
            wave = self._pop_next_wave(queue)
            wave_items = [x for _, _, x in wave]
            wave_bs = len(wave)
            wave_cost = (
                max(cl for _, cl, _ in wave) * wave_bs
                if self.mode == "padded"
                else sum(cl for _, cl, _ in wave)
            )
            try:
                wave_res = list(wave_fn(wave_items))
            except Exception as exc:
                if (not is_cuda_oom(exc)) or wave_bs <= 1:
                    raise
                self.stats.oom_rollbacks += 1
                self._low_vram_streak = 0
                failed_cost = max(1, wave_cost)
                self._oom_ceiling = (
                    failed_cost if self._oom_ceiling is None else min(self._oom_ceiling, failed_cost)
                )
                shrunk = max(self.min_token_budget, int(min(self.token_budget, failed_cost) * self.oom_shrink_factor))
                if shrunk >= failed_cost:
                    shrunk = max(1, failed_cost - 1)
                self.token_budget = shrunk
                self.stats.final_token_budget = self.token_budget
                # Re-queue failed wave items at front so they split cleanly on next iteration
                for entry in reversed(wave):
                    queue.appendleft(entry)
                clear_cuda(self.device, on_clear=self._on_clear_cuda)
                continue

            if len(wave_res) != wave_bs:
                raise ValueError(f"wave_fn returned {len(wave_res)} outputs for {wave_bs} inputs")
            for (orig_i, _, _), res in zip(wave, wave_res):
                out[orig_i] = res
            self.stats.waves_run += 1
            self.stats.min_wave_bs = wave_bs if self.stats.min_wave_bs == 0 else min(self.stats.min_wave_bs, wave_bs)
            self.stats.max_wave_bs = max(self.stats.max_wave_bs, wave_bs)
            self.stats.final_token_budget = self.token_budget
            self._maybe_grow_after_wave(wave_cost, wave_bs)

        return out
