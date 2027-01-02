"""CudaGraphCache, AdaptiveStepExecutor, EagerStepExecutor, and step-execution utilities."""
from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
import gc
import math
import os
import traceback
from typing import Any, Callable, Protocol, Sequence, runtime_checkable
import weakref

try:
    import torch as _torch  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional dependency
    _torch = None  # type: ignore[assignment]

from celeris.exec.fusions import (
    KernelFusionManager,
    _FLA_NORM_FUSED_CACHE,
    _FUSED_GDN_WEIGHT_CACHE,
    _FUSED_MLP_WEIGHT_CACHE,
    _LIGER_FUSED_CACHE,
    _compute_hook_signature,
    _unwrap_fused_forward,
)
from celeris.exec.parity import (
    ParityVerifier,
    PiecewiseCompiler,
    _PARITY_VERIFIED_CACHE,
    _PIECEWISE_COMPILED_CACHE,
)
from celeris.introspect import GraphMode
from celeris.memory import StepSnapshotLease
from celeris.runtime_hooks import is_cuda_oom
from celeris.strict_guard import celeris_engine_scope


def _format_exc_site(exc: BaseException) -> str:
    """Format compact `ExcType: msg @ file.py:L123 in func` for self-locating downgrade diagnostics."""
    base = f"{type(exc).__name__}: {exc}"
    tb = getattr(exc, "__traceback__", None)
    if tb is None:
        return base
    try:
        frames = traceback.extract_tb(tb)
        if not frames:
            return base
        fr = frames[-1]
        fname = os.path.basename(fr.filename)
        return f"{base} @ {fname}:L{fr.lineno} in {fr.name}"
    except Exception:
        return base


def _query_graph_vram_bytes(device: Any) -> tuple[int, int] | None:
    """Query `(free_bytes, total_bytes)` for CUDA Graph guards, strictly honoring `VR_VRAM_BUDGET_GB`."""
    torch = _torch
    if torch is None:
        try:
            import torch  # type: ignore[import-not-found]
        except Exception:
            return None
    if not torch.cuda.is_available():
        return None
    try:
        free_b, tot_b = torch.cuda.mem_get_info(device)
        eff_free_b = int(free_b)
        eff_tot_b = int(tot_b)
        try:
            from celeris.token_budget import read_process_vram_budget_gib

            budget_gib = read_process_vram_budget_gib()
            if budget_gib is not None:
                budget_b = int(budget_gib * (1024 ** 3))
                alloc_b = int(torch.cuda.memory_allocated(device))
                eff_tot_b = min(eff_tot_b, budget_b)
                eff_free_b = min(eff_free_b, max(0, budget_b - alloc_b))
        except Exception:
            pass
        return eff_free_b, eff_tot_b
    except Exception:
        return None


def release_model_caches(model: Any | None = None, *, clear_cublas: bool = True) -> dict[str, int]:
    """Deterministically evict module-keyed weak caches and release cuBLAS/CUDA allocator workspaces."""
    caches: tuple[tuple[str, weakref.WeakKeyDictionary[Any, Any]], ...] = (
        ("piecewise_compiled", _PIECEWISE_COMPILED_CACHE),
        ("liger_fused", _LIGER_FUSED_CACHE),
        ("fla_norm_fused", _FLA_NORM_FUSED_CACHE),
        ("fused_mlp_weights", _FUSED_MLP_WEIGHT_CACHE),
        ("fused_gdn_weights", _FUSED_GDN_WEIGHT_CACHE),
        ("parity_verified", _PARITY_VERIFIED_CACHE),
    )
    counts: dict[str, int] = {}
    if model is None:
        for fused_dict in (_FUSED_MLP_WEIGHT_CACHE, _FUSED_GDN_WEIGHT_CACHE):
            for mod in list(fused_dict.keys()):
                try:
                    _unwrap_fused_forward(mod)
                except Exception:
                    pass
        for name, cache_dict in caches:
            n = len(cache_dict)
            cache_dict.clear()
            counts[name] = n
    else:
        targets: list[Any] = []
        seen: set[int] = set()

        def _collect(obj: Any) -> None:
            if obj is None:
                return
            oid = id(obj)
            if oid not in seen:
                seen.add(oid)
                targets.append(obj)
            mods_fn = getattr(obj, "modules", None)
            if callable(mods_fn):
                try:
                    for m in mods_fn():
                        mid = id(m)
                        if mid not in seen:
                            seen.add(mid)
                            targets.append(m)
                except Exception:
                    pass

        _collect(model)
        _collect(getattr(model, "model", None))
        _collect(getattr(model, "inner", None))
        for obj in targets:
            try:
                _unwrap_fused_forward(obj)
            except Exception:
                pass
        for name, cache_dict in caches:
            removed = 0
            for obj in targets:
                try:
                    if obj in cache_dict:
                        cache_dict.pop(obj, None)
                        removed += 1
                except TypeError:
                    continue
            counts[name] = removed

    gc.collect()
    if clear_cublas:
        torch = _torch
        if torch is None:
            try:
                import torch  # type: ignore[import-not-found]
            except Exception:
                torch = None
        if torch is not None and torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
            try:
                clear_ws = getattr(getattr(torch, "_C", None), "_cuda_clearCublasWorkspaces", None)
                if callable(clear_ws):
                    clear_ws()
            except Exception:
                pass
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
    return counts


@dataclass
class StepExecutorStats:
    """Telemetry reported by `StepExecutor` for diagnostics and tests."""

    requested_mode: GraphMode = "eager"
    active_mode: GraphMode = "eager"
    captures: int = 0
    graph_replays: int = 0
    eager_steps: int = 0
    bucket_padded_steps: int = 0
    piecewise_compiled_modules: int = 0
    liger_fused_modules: int = 0
    parity_checks_passed: int = 0
    parity_checks_failed: int = 0
    parity_max_diff: float = 0.0
    math_sdpa_fallback: bool = False
    downgrades: list[str] = field(default_factory=list)


def build_adaptive_graph_buckets(
    max_batch: int = 512,
    *,
    max_pad_frac: float = 0.125,
    exact_buckets: Sequence[int] = (),
) -> tuple[int, ...]:
    """Generate CUDA Graph buckets mathematically with bounded relative padding waste."""
    cap = max(8, int(max_batch))
    eps = max(0.05, min(0.50, float(max_pad_frac)))
    out: set[int] = set(range(1, min(cap, 8) + 1))
    cur = 8
    while cur < cap:
        raw_step = max(2.0, float(cur) * eps)
        step = 1 << max(1, int(math.floor(math.log2(raw_step))))
        nxt = min(cap, ((cur // step) + 1) * step)
        if nxt <= cur:
            nxt = cur + step
        out.add(int(nxt))
        cur = int(nxt)
    for eb in exact_buckets:
        ei = int(eb)
        if ei > 0:
            out.add(ei)
    return tuple(sorted(out))


DEFAULT_ADAPTIVE_GRAPH_BUCKETS: tuple[int, ...] = build_adaptive_graph_buckets(512, max_pad_frac=0.125)


def select_bucket(bsz: int, buckets: Sequence[int]) -> int:
    """Return smallest bucket `>= bsz`, or a coarse step-aligned multiple above `max(buckets)`."""
    b = max(1, int(bsz))
    if not buckets:
        return b
    for cand in buckets:
        if cand >= b:
            return int(cand)
    top = int(buckets[-1])
    if top >= 64:
        step = max(64, top // 4)
        return ((b + step - 1) // step) * step
    return b


def pad_batch_tensor(t: Any, target_b: int, *, batch_dim: int = 0, pad_value: int | float = 0) -> Any:
    """Pad `t` along `batch_dim` from `B` to `target_b` (no-op if already `>= target_b`)."""
    cur_b = int(t.shape[batch_dim])
    if cur_b >= target_b:
        return t
    import torch  # type: ignore[import-not-found]

    pad_shape = list(t.shape)
    pad_shape[batch_dim] = target_b - cur_b
    pad_t = torch.full(pad_shape, pad_value, dtype=t.dtype, device=t.device)
    return torch.cat([t, pad_t], dim=batch_dim)


@runtime_checkable
class StepExecutor(Protocol):
    """Protocol executing one decode step (`step_len >= 1`) through a `ModelAdapter`."""

    stats: StepExecutorStats

    def execute_step(
        self,
        *,
        feed_ids: Any,
        position_ids: Any,
        past_key_values: Any,
        cache_position: Any,
        attention_mask: Any | None = None,
        cache_version: int = 0,
        rollback_fn: Callable[[], None] | None = None,
        prepare_replay_fn: Callable[[], None] | None = None,
    ) -> tuple[Any, Any]:
        ...

    def invalidate(self) -> None:
        ...


class EagerStepExecutor:
    """Reference PyTorch Eager decode executor (zero graph overhead, 100% general)."""

    def __init__(self, model_adapter: Any) -> None:
        self.adapter = model_adapter
        self.stats = StepExecutorStats(requested_mode="eager", active_mode="eager")

    def execute_step(
        self,
        *,
        feed_ids: Any,
        position_ids: Any,
        past_key_values: Any,
        cache_position: Any,
        attention_mask: Any | None = None,
        cache_version: int = 0,
        rollback_fn: Callable[[], None] | None = None,
        prepare_replay_fn: Callable[[], None] | None = None,
    ) -> tuple[Any, Any]:
        self.stats.eager_steps += 1
        emb = self.adapter.emb_layer(feed_ids)
        with celeris_engine_scope():
            return self.adapter.forward_decode(
                inputs_embeds=emb,
                position_ids=position_ids,
                past_key_values=past_key_values,
                cache_position=cache_position,
                attention_mask=attention_mask,
            )

    def invalidate(self) -> None:
        return None

    def register_exact_bucket(self, bsz: int) -> None:
        bi = int(bsz)
        if bi > 0 and self.buckets and bi not in self.buckets:  # type: ignore[attr-defined]
            self.buckets = tuple(sorted((*self.buckets, bi)))  # type: ignore[attr-defined]
            self._max_graphs = max(self._max_graphs, len(self.buckets) * 2)  # type: ignore[attr-defined]

    def bucket_for(self, bsz: int) -> int:
        return int(bsz)


class _CapturedGraphEntry:
    """Static buffers + captured `torch.cuda.CUDAGraph` for a specific `(bucket_b, step_len, cache_ver)`."""

    def __init__(
        self,
        *,
        graph: Any,
        static_feed: Any,
        static_pos: Any,
        static_cpos: Any,
        static_mask: Any | None,
        static_out_h: Any,
        cache_ref: Any,
        cache_buf_ptrs: tuple[int, ...] = (),
        cache_addr_version: int = -1,
        last_bsz: int = 0,
    ) -> None:
        self.graph = graph
        self.static_feed = static_feed
        self.static_pos = static_pos
        self.static_cpos = static_cpos
        self.static_mask = static_mask
        self.static_out_h = static_out_h
        self.cache_ref = cache_ref
        self.cache_buf_ptrs = cache_buf_ptrs
        self.cache_addr_version = int(cache_addr_version)
        self.last_bsz = int(last_bsz)


_MODE_ANSI = {
    "full": "1;32",
    "piecewise": "1;36",
    "eager": "1;35",
}


def paint_mode_log(mode: str, text: str) -> str:
    """Colorize a `[celeris]` mode/downgrade log line with distinct mode color families."""
    v_col = (os.environ.get("VR_COLOR") or "").strip().lower()
    if v_col in ("0", "false", "no", "off") or os.environ.get("NO_COLOR") or os.environ.get("TERM") == "dumb":
        return text
    code = _MODE_ANSI.get(str(mode or "").strip().lower())
    if not code:
        return text
    return f"\x1b[0m\x1b[{code}m{text}\x1b[0m"


class CudaGraphCache:
    """Shared CUDA Graph pool & unified capture/replay lifecycle for T=1 decode and T=2..8 spec-verify."""

    def __init__(self, *, device: Any, is_cuda: bool, max_graphs: int) -> None:
        self.device = device
        self.is_cuda = bool(is_cuda)
        self.max_graphs = int(max_graphs)
        self.graphs: dict[tuple[int, int, int, int, int], _CapturedGraphEntry] = {}
        self.spec_graphs: dict[tuple[int, int, int, int, int], _CapturedGraphEntry] = {}
        self.spec_graph_disabled: bool = False
        self.same_bucket_recaptures: int = 0
        self.graph_pool: Any | None = None
        self.pool_version_seen: int = -1

    @staticmethod
    def cache_ptrs(c: Any) -> tuple[int, ...]:
        ptrs: list[int] = []
        for attr in ("write_bids_gpu", "write_offs_gpu", "block_table_gpu", "seq_lens_gpu"):
            t = getattr(c, attr, None)
            ptrs.append(int(t.data_ptr()) if t is not None and hasattr(t, "data_ptr") else 0)
        extra_fn = getattr(c, "extra_graph_ptrs", None)
        if callable(extra_fn):
            ptrs.extend(int(p) for p in extra_fn())
        return tuple(ptrs)

    @staticmethod
    def projected_cache_ptrs(c: Any, bucket_b: int, bt_cols: int) -> tuple[int, ...]:
        sw = getattr(c, "_static_write_bufs", None)
        st = getattr(c, "_static_table_bufs", None)
        wb_pair = sw.get(int(bucket_b)) if isinstance(sw, dict) else None
        tb_pair = st.get((int(bucket_b), int(bt_cols))) if isinstance(st, dict) else None
        tensors = (
            wb_pair[0] if wb_pair is not None else getattr(c, "write_bids_gpu", None),
            wb_pair[1] if wb_pair is not None else getattr(c, "write_offs_gpu", None),
            tb_pair[0] if tb_pair is not None else getattr(c, "block_table_gpu", None),
            tb_pair[1] if tb_pair is not None else getattr(c, "seq_lens_gpu", None),
        )
        ptrs = [int(t.data_ptr()) if t is not None and hasattr(t, "data_ptr") else 0 for t in tensors]
        extra_fn = getattr(c, "extra_graph_ptrs", None)
        if callable(extra_fn):
            ptrs.extend(int(p) for p in extra_fn())
        return tuple(ptrs)

    @staticmethod
    def _reset_entry(entry: _CapturedGraphEntry | None) -> None:
        if entry is None:
            return
        g = getattr(entry, "graph", None)
        if g is not None and hasattr(g, "reset"):
            try:
                g.reset()
            except Exception:
                pass

    def invalidate(self) -> None:
        for entry in self.graphs.values():
            self._reset_entry(entry)
        self.graphs.clear()
        for entry in self.spec_graphs.values():
            self._reset_entry(entry)
        self.spec_graphs.clear()
        self.same_bucket_recaptures = 0
        self.graph_pool = None

    def _capture_and_replay(
        self,
        *,
        is_spec: bool,
        bsz: int,
        bucket_b: int,
        step_len: int,
        feed_ids: Any,
        position_ids: Any,
        past_key_values: Any,
        cache_position: Any,
        attention_mask: Any | None,
        run_eager_fn: Callable[..., tuple[Any, Any]],
        guard_rollback_fn: Callable[[Any, int, Callable[[], None] | None], Callable[[], None] | None],
        rollback_fn: Callable[[], None] | None,
        prepare_replay_fn: Callable[[], None] | None,
        stats: StepExecutorStats,
        verify_parity_fn: Callable[..., tuple[bool, Any | None, Any | None]] | None = None,
        on_downgrade: Callable[[GraphMode, str], None] | None = None,
    ) -> tuple[Any, Any] | None:
        """Unified CUDA Graph lookup, eviction, warmup, capture, replay, and OOM/budget guard."""
        torch = _torch
        if torch is None:
            import torch  # type: ignore[import-not-found]

        table = self.spec_graphs if is_spec else self.graphs
        bt_gpu = getattr(past_key_values, "block_table_gpu", None)
        pool_ver = int(getattr(getattr(past_key_values, "pool", None), "version", 0))
        if self.pool_version_seen != pool_ver:
            self.invalidate()
            self.pool_version_seen = pool_ver

        mask_len = int(attention_mask.shape[-1]) if attention_mask is not None else -1
        bt_cols = int(bt_gpu.shape[1]) if bt_gpu is not None else 0
        has_addr_ver = hasattr(past_key_values, "addr_version")
        cur_addr_ver = int(past_key_values.addr_version) if has_addr_ver else -1
        key = (bucket_b, step_len, bt_cols, mask_len, pool_ver)
        entry = table.get(key)
        pos_bdim = 1 if position_ids.ndim == 3 else 0

        # 1. Fast zero-allocation replay hit
        if entry is not None and entry.cache_ref is past_key_values:
            hit_ok = (
                (entry.cache_addr_version == cur_addr_ver)
                if has_addr_ver
                else (entry.cache_buf_ptrs == self.cache_ptrs(past_key_values))
            )
            if hit_ok:
                entry.static_feed[:bsz].copy_(feed_ids)
                if pos_bdim == 1:
                    entry.static_pos[:, :bsz, :].copy_(position_ids)
                else:
                    entry.static_pos[:bsz].copy_(position_ids)
                if bsz < entry.last_bsz:
                    entry.static_feed[bsz : entry.last_bsz].zero_()
                    if pos_bdim == 1:
                        entry.static_pos[:, bsz : entry.last_bsz, :].zero_()
                    else:
                        entry.static_pos[bsz : entry.last_bsz].zero_()
                entry.last_bsz = bsz
                entry.static_cpos.copy_(cache_position)
                if entry.static_mask is not None and attention_mask is not None:
                    entry.static_mask[:bsz].copy_(attention_mask)
                    if bsz < bucket_b:
                        entry.static_mask[bsz:].zero_()
                entry.graph.replay()
                stats.graph_replays += 1
                return entry.static_out_h[:bsz].clone(), past_key_values

        if rollback_fn is None:
            return None

        pad_feed = pad_batch_tensor(feed_ids, bucket_b, batch_dim=0, pad_value=0)
        pad_pos = pad_batch_tensor(position_ids, bucket_b, batch_dim=pos_bdim, pad_value=0)
        pad_mask = pad_batch_tensor(attention_mask, bucket_b, batch_dim=0, pad_value=0) if attention_mask is not None else None

        # 2. Capture-thrashing circuit breaker (for main T=1 graph table)
        if not is_spec:
            is_same_bucket_recapture = any(
                k[0] == bucket_b and k[1] == step_len and v.cache_ref is past_key_values
                for k, v in table.items()
            )
            if is_same_bucket_recapture:
                self.same_bucket_recaptures += 1
            if (
                (self.same_bucket_recaptures >= 16 and stats.graph_replays < stats.captures * 2)
                or (stats.captures >= self.max_graphs and stats.graph_replays < stats.captures * 2)
            ):
                if hasattr(past_key_values, "_skip_flashinfer"):
                    setattr(past_key_values, "_skip_flashinfer", False)
                miss_diag = (
                    f"key={key} addr_ver={cur_addr_ver} same_bucket_recap={self.same_bucket_recaptures}"
                    + (
                        f" prev_addr_ver={entry.cache_addr_version}"
                        if (entry is not None and entry.cache_ref is past_key_values)
                        else " entry=miss"
                    )
                )
                if on_downgrade is not None:
                    on_downgrade(
                        "piecewise",
                        f"CUDA Graph capture thrashing ({stats.captures} captures, {stats.graph_replays} replays; {miss_diag})",
                    )
                return None

        eff_rollback_fn = guard_rollback_fn(past_key_values, bsz, rollback_fn)

        # 3. Stale eviction & bounded live graph cap
        stale_keys = [
            k for k, v in table.items()
            if (k[0] == bucket_b and k[1] == step_len) or (v.cache_ref is not past_key_values)
        ]
        for sk in stale_keys:
            self._reset_entry(table.pop(sk, None))
        if not is_spec:
            while len(table) >= self.max_graphs:
                oldest_k = next(iter(table))
                self._reset_entry(table.pop(oldest_k, None))
        if not self.graphs and not self.spec_graphs:
            self.graph_pool = None
        if stale_keys and self.is_cuda and torch.cuda.is_available():
            torch.cuda.empty_cache()

        if hasattr(past_key_values, "_skip_flashinfer"):
            setattr(past_key_values, "_skip_flashinfer", True)

        g: Any | None = None
        try:
            static_feed = pad_feed.clone()
            static_pos = pad_pos.clone()
            static_cpos = cache_position.clone()
            static_mask = pad_mask.clone() if pad_mask is not None else None

            torch.cuda.synchronize(self.device)
            _w_h, _ = run_eager_fn(
                feed_ids=static_feed,
                position_ids=static_pos,
                past_key_values=past_key_values,
                cache_position=static_cpos,
                attention_mask=static_mask,
            )
            del _w_h
            assert eff_rollback_fn is not None
            eff_rollback_fn()
            if prepare_replay_fn is not None:
                prepare_replay_fn()

            # Pre-capture VRAM headroom check (honoring `VR_VRAM_BUDGET_GB`)
            if self.is_cuda and torch.cuda.is_available():
                try:
                    cached_free_b = max(
                        0,
                        int(torch.cuda.memory_reserved(self.device))
                        - int(torch.cuda.memory_allocated(self.device)),
                    )
                    if cached_free_b >= 64 * 1024 * 1024:
                        torch.cuda.empty_cache()
                    queried = _query_graph_vram_bytes(self.device)
                    if queried is not None and not is_spec:
                        free_pre_b, tot_pre_b = queried
                        tight_thresh_b = max(1536 * 1024 * 1024, int(tot_pre_b * 0.10))
                        if self.graphs and free_pre_b < tight_thresh_b:
                            self.invalidate()
                            torch.cuda.empty_cache()
                except Exception:
                    pass

            if self.graph_pool is None and hasattr(torch.cuda, "graph_pool_handle"):
                self.graph_pool = torch.cuda.graph_pool_handle()
            g = torch.cuda.CUDAGraph()
            graph_ctx = (
                torch.cuda.graph(g, pool=self.graph_pool)
                if self.graph_pool is not None
                else torch.cuda.graph(g)
            )
            with graph_ctx:
                static_out_h, _ = run_eager_fn(
                    feed_ids=static_feed,
                    position_ids=static_pos,
                    past_key_values=past_key_values,
                    cache_position=static_cpos,
                    attention_mask=static_mask,
                )
            g.replay()
            stats.captures += 1
            stats.graph_replays += 1
            table[key] = _CapturedGraphEntry(
                graph=g,
                static_feed=static_feed,
                static_pos=static_pos,
                static_cpos=static_cpos,
                static_mask=static_mask,
                static_out_h=static_out_h,
                cache_ref=past_key_values,
                cache_buf_ptrs=() if has_addr_ver else self.cache_ptrs(past_key_values),
                cache_addr_version=int(past_key_values.addr_version) if has_addr_ver else -1,
                last_bsz=bsz,
            )
            if verify_parity_fn is not None:
                passed, h_ref, cache_ref = verify_parity_fn(
                    mode_tag="full",
                    h_accel=static_out_h[:bsz],
                    feed_ids=pad_feed,
                    position_ids=pad_pos,
                    past_key_values=past_key_values,
                    cache_position=cache_position,
                    attention_mask=pad_mask,
                    rollback_fn=eff_rollback_fn,
                    prepare_replay_fn=prepare_replay_fn,
                )
                if not passed and h_ref is not None:
                    return h_ref[:bsz], cache_ref
                return (
                    h_ref[:bsz] if h_ref is not None else static_out_h[:bsz].clone()
                ), (cache_ref if cache_ref is not None else past_key_values)
            return static_out_h[:bsz].clone(), past_key_values
        except Exception as exc:
            g = None
            if is_cuda_oom(exc):
                if not is_spec:
                    self.invalidate()
                if self.is_cuda and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                raise
            if not is_spec:
                exc_low = str(exc).lower()
                is_capture_invalid = (
                    "streamcaptureinvalidated" in exc_low
                    or "previous error during capture" in exc_low
                    or "operation not permitted when stream is capturing" in exc_low
                )
                if bsz > 1 and is_capture_invalid:
                    try:
                        queried = _query_graph_vram_bytes(self.device)
                        if queried is not None:
                            free_b, tot_b = queried
                            low_vram_thresh = max(2048 * 1024 * 1024, int(tot_b * 0.12)) if tot_b > 0 else (2048 * 1024 * 1024)
                            used_frac = (float(tot_b - free_b) / float(tot_b)) if tot_b > 0 else 0.0
                            if free_b < low_vram_thresh or used_frac >= 0.85:
                                self.invalidate()
                                if self.is_cuda and torch.cuda.is_available():
                                    torch.cuda.empty_cache()
                                raise torch.OutOfMemoryError(
                                    f"CUDA Graph capture invalidated under low VRAM "
                                    f"({free_b / (1024**2):.0f} MiB free / {tot_b / (1024**3):.1f} GiB total): {exc}"
                                ) from exc
                    except torch.OutOfMemoryError:
                        raise
                    except Exception:
                        pass
                if hasattr(past_key_values, "_skip_flashinfer"):
                    setattr(past_key_values, "_skip_flashinfer", False)
                if on_downgrade is not None:
                    on_downgrade("piecewise", f"CUDA Graph capture failed ({_format_exc_site(exc)})")
            else:
                self.spec_graph_disabled = True
            if eff_rollback_fn is not None:
                try:
                    eff_rollback_fn()
                    if prepare_replay_fn is not None:
                        prepare_replay_fn()
                except Exception:
                    pass
            return None
        finally:
            rel_fn = getattr(eff_rollback_fn, "_celeris_release_snap", None)
            if callable(rel_fn):
                rel_fn()


class AdaptiveStepExecutor:
    """Self-verifying decode executor implementing Full CUDA Graph -> Piecewise -> Eager auto-downgrade."""

    def __init__(
        self,
        model_adapter: Any,
        *,
        requested_mode: GraphMode = "eager",
        device: Any = "cpu",
        buckets: Sequence[int] | None = None,
        verify_parity: bool = True,
        parity_atol: float = 1e-2,
        forbid_math_sdpa: bool = True,
        accel_step_fn: Callable[..., tuple[Any, Any]] | None = None,
        backend: Any | None = None,
        kv_dtype: Any | None = None,
    ) -> None:
        self.adapter = model_adapter
        self.device = device
        eff_buckets = DEFAULT_ADAPTIVE_GRAPH_BUCKETS if buckets is None else buckets
        self.buckets = tuple(sorted(set(int(b) for b in eff_buckets if int(b) > 0)))
        self.verify_parity = bool(verify_parity)
        self.parity_atol = float(parity_atol)
        self.forbid_math_sdpa = bool(forbid_math_sdpa)
        self._custom_accel_fn = accel_step_fn
        self._backend_cls: str = type(backend).__name__ if backend is not None else ""
        pool_dt = getattr(getattr(backend, "block_pool", None), "dtype", None) if backend is not None else None
        self._kv_dtype_str: str = str(pool_dt if pool_dt is not None else (kv_dtype or ""))
        self._hook_sig: tuple[tuple[str, int, int, int], ...] = _compute_hook_signature(self.adapter.inner)

        dev_type = getattr(device, "type", str(device)).lower()
        self._is_cuda = dev_type.startswith("cuda")
        self._math_sdpa_fallback = False
        self._sdpa_verified_ok = False
        self._fused_sdpa_eligible = False
        if self._is_cuda and self.forbid_math_sdpa:
            try:
                torch = _torch
                if torch is None:
                    import torch  # type: ignore[import-not-found]

                p0 = next(self.adapter.inner.parameters(), None)
                if p0 is not None and p0.dtype in (torch.bfloat16, torch.float16):
                    self._fused_sdpa_eligible = True
            except Exception:
                self._fused_sdpa_eligible = False
        eff_mode: GraphMode = requested_mode
        if eff_mode in ("full", "piecewise") and (not self._is_cuda) and (accel_step_fn is None):
            eff_mode = "eager"

        self.stats = StepExecutorStats(requested_mode=requested_mode, active_mode=eff_mode)
        max_graphs = max(32, len(self.buckets) * 2)
        self._graph_cache = CudaGraphCache(device=device, is_cuda=self._is_cuda, max_graphs=max_graphs)
        self._graphs = self._graph_cache.graphs
        self._spec_graphs = self._graph_cache.spec_graphs
        self._max_graphs = max_graphs

        self._fusions = KernelFusionManager(self.adapter, device=self.device)
        self._liger_originals = self._fusions.liger_originals
        self._fla_norm_originals = self._fusions.fla_norm_originals
        self._fla_gdn_originals = self._fusions.fla_gdn_originals
        self._fused_layer_originals = self._fusions.fused_layer_originals
        self._fused_layer_wrappers = self._fusions.fused_layer_wrappers
        self._fused_layers_suspended = self._fusions.fused_layers_suspended

        self._piecewise = PiecewiseCompiler(self.adapter, is_cuda=self._is_cuda)
        self._piecewise_originals = self._piecewise.piecewise_originals

        self._closed: bool = False
        self._sdpa_kernel_fn: Any | None = None
        self._sdpa_backends: list[Any] | None = None
        if self._fused_sdpa_eligible:
            try:
                from torch.nn.attention import SDPBackend, sdpa_kernel  # type: ignore[import-not-found]

                bks = [SDPBackend.FLASH_ATTENTION]
                cudnn_b = getattr(SDPBackend, "CUDNN_ATTENTION", None)
                if cudnn_b is not None:
                    bks.append(cudnn_b)
                eff_b = getattr(SDPBackend, "EFFICIENT_ATTENTION", None)
                if eff_b is not None:
                    bks.append(eff_b)
                self._sdpa_kernel_fn = sdpa_kernel
                self._sdpa_backends = bks
            except Exception:
                self._sdpa_kernel_fn = None
                self._sdpa_backends = None

        if eff_mode != "eager" and self._is_cuda and accel_step_fn is None:
            self.stats.liger_fused_modules = self._fusions.install()

        self._parity = ParityVerifier(
            self.adapter,
            device=self.device,
            verify_parity=self.verify_parity,
            parity_atol=self.parity_atol,
            backend_cls=self._backend_cls,
            kv_dtype_str=self._kv_dtype_str,
            hook_sig=self._hook_sig,
            has_custom_accel=(self._custom_accel_fn is not None),
            liger_fused_modules=self.stats.liger_fused_modules,
        )
        self._parity_verified_modes = self._parity.verified_modes

    @property
    def _piecewise_installed(self) -> bool:
        return self._piecewise.installed

    @_piecewise_installed.setter
    def _piecewise_installed(self, val: bool) -> None:
        self._piecewise.installed = bool(val)

    @property
    def _spec_graph_disabled(self) -> bool:
        return self._graph_cache.spec_graph_disabled

    @_spec_graph_disabled.setter
    def _spec_graph_disabled(self, val: bool) -> None:
        self._graph_cache.spec_graph_disabled = bool(val)

    @property
    def _graph_pool(self) -> Any | None:
        return self._graph_cache.graph_pool

    @_graph_pool.setter
    def _graph_pool(self, val: Any | None) -> None:
        self._graph_cache.graph_pool = val

    @property
    def _same_bucket_recaptures(self) -> int:
        return self._graph_cache.same_bucket_recaptures

    @_same_bucket_recaptures.setter
    def _same_bucket_recaptures(self, val: int) -> None:
        self._graph_cache.same_bucket_recaptures = int(val)

    @property
    def _pool_version_seen(self) -> int:
        return self._graph_cache.pool_version_seen

    @_pool_version_seen.setter
    def _pool_version_seen(self, val: int) -> None:
        self._graph_cache.pool_version_seen = int(val)

    @property
    def _dynamo_baseline_frames(self) -> int | None:
        return self._piecewise.dynamo_baseline_frames

    @_dynamo_baseline_frames.setter
    def _dynamo_baseline_frames(self, val: int | None) -> None:
        self._piecewise.dynamo_baseline_frames = val

    @property
    def _dynamo_storm_alerted(self) -> bool:
        return self._piecewise.dynamo_storm_alerted

    @_dynamo_storm_alerted.setter
    def _dynamo_storm_alerted(self, val: bool) -> None:
        self._piecewise.dynamo_storm_alerted = bool(val)

    def register_exact_bucket(self, bsz: int) -> None:
        """Merge a steady-state batch size into `self.buckets` without invalidating live graphs."""
        bi = int(bsz)
        if bi > 0 and self.buckets and bi not in self.buckets:
            self.buckets = tuple(sorted((*self.buckets, bi)))
            self._max_graphs = max(self._max_graphs, len(self.buckets) * 2)
            self._graph_cache.max_graphs = self._max_graphs

    def bucket_for(self, bsz: int) -> int:
        if self.stats.active_mode == "full" and self.buckets:
            return select_bucket(bsz, self.buckets)
        return int(bsz)

    def _projected_graph_dims(self, cache: Any) -> tuple[bool, int, int, int]:
        is_static_pure = bool(getattr(cache, "_is_static_graph_cache", False))
        bt_gpu = getattr(cache, "block_table_gpu", None)
        cur_addr_ver = int(cache.addr_version) if hasattr(cache, "addr_version") else -1
        if is_static_pure and bt_gpu is None:
            return True, 0, 0, cur_addr_ver
        pool = getattr(cache, "pool", None)
        pool_ver = int(getattr(pool, "version", 0))
        bs = int(getattr(pool, "block_size", 16) or 16)
        seq_lens = getattr(cache, "seq_lens", None) or ()
        proj_max_seq = (max(seq_lens) if seq_lens else 0) + 1
        proj_raw_blks = max(1, (proj_max_seq + bs - 1) // bs)
        proj_bt_cols = max(
            int(getattr(cache, "_hwm_max_blks", 8) or 8),
            max(8, 1 << (proj_raw_blks - 1).bit_length()),
        )
        return False, proj_bt_cols, pool_ver, cur_addr_ver

    def resolve_bucket_for(self, bsz: int, *, cache: Any | None = None) -> int:
        """Select optimal graph bucket, reusing an already-captured larger bucket to avoid giant CPU snapshots."""
        n_b = int(bsz)
        nominal_b = self.bucket_for(n_b)
        if self.stats.active_mode != "full" or not self._is_cuda or cache is None or not self._graphs:
            return nominal_b
        _is_static_pure, proj_bt_cols, pool_ver, cur_addr_ver = self._projected_graph_dims(cache)
        has_addr_ver = hasattr(cache, "addr_version")
        nom_key = (nominal_b, 1, proj_bt_cols, -1, pool_ver)
        nom_entry = self._graphs.get(nom_key)
        if nom_entry is not None and nom_entry.cache_ref is cache:
            if (not has_addr_ver) or nom_entry.cache_addr_version == cur_addr_ver:
                return nominal_b
        spill_fn = getattr(cache, "would_snapshot_spill_cpu", None)
        if not callable(spill_fn):
            return nominal_b
        try:
            stage_cpu, snap_b = spill_fn(n_b)
        except Exception:
            return nominal_b
        if not stage_cpu or int(snap_b) < 256 * 1024 * 1024:
            return nominal_b
        best_larger: int | None = None
        for k, entry in self._graphs.items():
            cand_b, k_slen, k_bt_cols, k_mask, k_pver = k
            if (
                cand_b >= n_b
                and k_slen == 1
                and k_bt_cols == proj_bt_cols
                and k_mask == -1
                and k_pver == pool_ver
                and entry.cache_ref is cache
            ):
                if has_addr_ver and entry.cache_addr_version != cur_addr_ver:
                    continue
                if best_larger is None or cand_b < best_larger:
                    best_larger = int(cand_b)
        if best_larger is not None:
            if int(snap_b) >= 1024**3 or best_larger <= max(n_b * 2, nominal_b * 2):
                return best_larger
        return nominal_b

    def needs_parity_rollback(self) -> bool:
        mode = self.stats.active_mode
        return bool(self.verify_parity and mode != "eager" and mode not in self._parity_verified_modes)

    def needs_rec_snapshot(
        self,
        *,
        cur_b: int | None = None,
        cache: Any | None = None,
        bucket_b: int | None = None,
    ) -> bool:
        if self.needs_parity_rollback():
            return True
        if self.stats.active_mode == "full" and self._is_cuda:
            if cache is None or cur_b is None:
                return True
            is_static_pure = bool(getattr(cache, "_is_static_graph_cache", False))
            bt_gpu = getattr(cache, "block_table_gpu", None)
            if bt_gpu is None and not is_static_pure:
                return True
            eff_bucket_b = int(bucket_b) if bucket_b is not None else self.resolve_bucket_for(int(cur_b), cache=cache)
            bucket_b = eff_bucket_b
            if is_static_pure and bt_gpu is None:
                cur_cap_fn = getattr(cache, "current_rec_capacity", None)
                if callable(cur_cap_fn) and int(cur_cap_fn()) < bucket_b:
                    return True
                key = (bucket_b, 1, 0, -1, 0)
                entry = self._graphs.get(key)
                if entry is None or entry.cache_ref is not cache:
                    return True
                if hasattr(cache, "addr_version"):
                    return entry.cache_addr_version != int(cache.addr_version)
                return entry.cache_buf_ptrs != self._cache_ptrs(cache)

            pool = getattr(cache, "pool", None)
            pool_ver = int(getattr(pool, "version", 0))
            bs = int(getattr(pool, "block_size", 16) or 16)
            seq_lens = getattr(cache, "seq_lens", None) or ()
            proj_max_seq = (max(seq_lens) if seq_lens else 0) + 1
            proj_raw_blks = max(1, (proj_max_seq + bs - 1) // bs)
            proj_bt_cols = max(
                int(getattr(cache, "_hwm_max_blks", 8) or 8),
                max(8, 1 << (proj_raw_blks - 1).bit_length()),
            )
            if pool is not None:
                n_need_blks = sum(1 for sl in seq_lens if (int(sl) % bs) == 0)
                if int(getattr(pool, "num_free_blocks", 0)) < n_need_blks:
                    return True
            cur_cap_fn = getattr(cache, "current_rec_capacity", None)
            if callable(cur_cap_fn):
                if getattr(cache, "recurrent_layer_indices", ()) and int(cur_cap_fn()) < bucket_b:
                    return True
            else:
                for li in getattr(cache, "recurrent_layer_indices", ()):
                    if int(getattr(cache.layers[li], "_cap_b", 0)) < bucket_b:
                        return True
            key = (bucket_b, 1, proj_bt_cols, -1, pool_ver)
            entry = self._graphs.get(key)
            if entry is None or entry.cache_ref is not cache:
                return True
            if hasattr(cache, "addr_version"):
                sw = getattr(cache, "_static_write_bufs", None)
                st = getattr(cache, "_static_table_bufs", None)
                if isinstance(sw, dict) and int(bucket_b) not in sw:
                    return True
                if isinstance(st, dict) and (int(bucket_b), int(proj_bt_cols)) not in st:
                    return True
                if entry.cache_addr_version != int(cache.addr_version):
                    return True
                return False
            if entry.cache_buf_ptrs != self._projected_cache_ptrs(cache, bucket_b, proj_bt_cols):
                return True
            return False
        if self._fused_sdpa_eligible and not self._math_sdpa_fallback and not self._sdpa_verified_ok:
            hd = int(getattr(self.adapter, "head_dim", 0) or 0)
            if hd > 128:
                return True
        return False

    @staticmethod
    def _cache_ptrs(c: Any) -> tuple[int, ...]:
        return CudaGraphCache.cache_ptrs(c)

    @staticmethod
    def _projected_cache_ptrs(c: Any, bucket_b: int, bt_cols: int) -> tuple[int, ...]:
        return CudaGraphCache.projected_cache_ptrs(c, bucket_b, bt_cols)

    # Fusion delegation methods (preserves clean manager boundary while remaining directly callable)
    def _try_safe_liger_fusion(self) -> None:
        self._fusions._try_safe_liger_fusion()
        self.stats.liger_fused_modules = self._fusions.liger_fused_modules

    def _try_safe_fla_gated_norm_fusion(self) -> None:
        self._fusions._try_safe_fla_gated_norm_fusion()

    def _try_safe_fla_gdn_fusion(self) -> None:
        self._fusions._try_safe_fla_gdn_fusion()

    def _try_safe_fused_swiglu_mlp(self) -> None:
        self._fusions._try_safe_fused_swiglu_mlp()

    def _try_safe_fused_gdn_layers(self) -> None:
        self._fusions._try_safe_fused_gdn_layers()

    def _try_safe_fla_inplace_decode_hooks(self) -> None:
        self._fusions._try_safe_fla_inplace_decode_hooks()

    def _uninstall_fla_fusions(self) -> None:
        self._fusions.uninstall_fla_fusions()

    def _uninstall_liger(self) -> None:
        self._fusions.uninstall_liger()

    def _downgrade(self, new_mode: GraphMode, reason: str) -> None:
        old = self.stats.active_mode
        if old == new_mode:
            return
        self.invalidate()
        self._uninstall_piecewise(reset_dynamo=True)
        if new_mode == "eager":
            self._fusions.uninstall()
        self.stats.active_mode = new_mode
        self.stats.downgrades.append(f"{old}->{new_mode}: {reason}")
        print(paint_mode_log(new_mode, f"[celeris] auto-downgrade {old} -> {new_mode}: {reason}"), flush=True)

    def _install_piecewise(self) -> None:
        compiled = self._piecewise.install(on_downgrade=self._downgrade)
        if self._piecewise.installed:
            self.stats.piecewise_compiled_modules = compiled

    def _uninstall_piecewise(self, *, reset_dynamo: bool = True) -> None:
        self._piecewise.uninstall(reset_dynamo=reset_dynamo)

    @contextlib.contextmanager
    def suspend_piecewise(self) -> Any:
        with self._piecewise.suspend(self._fused_layers_suspended):
            yield

    @staticmethod
    def _read_dynamo_frames_total() -> int:
        return PiecewiseCompiler.read_dynamo_frames_total()

    def check_dynamo_recompile_storm(
        self,
        refill_wave: int,
        *,
        phase: str = "",
        threshold: int | None = None,
    ) -> str | None:
        return self._piecewise.check_dynamo_recompile_storm(
            refill_wave,
            active_mode=self.stats.active_mode,
            phase=phase,
            threshold=threshold,
            read_frames_fn=self._read_dynamo_frames_total,
        )

    @staticmethod
    def _looks_sdpa_kernel_rejection(exc: BaseException) -> bool:
        if is_cuda_oom(exc):
            return False
        msg = str(exc).lower()
        return any(
            tok in msg
            for tok in (
                "no available kernel",
                "scaled_dot_product_attention",
                "sdpbackend",
                "flash attention",
                "cudnn attention",
                "efficient attention",
            )
        )

    @contextlib.contextmanager
    def _sdpa_guard(self) -> Any:
        if not (self._fused_sdpa_eligible and not self._math_sdpa_fallback) or self._sdpa_kernel_fn is None or not self._sdpa_backends:
            yield
            return
        with self._sdpa_kernel_fn(self._sdpa_backends):
            yield

    def _run_eager(
        self,
        *,
        feed_ids: Any,
        position_ids: Any,
        past_key_values: Any,
        cache_position: Any,
        attention_mask: Any | None,
        rollback_fn: Callable[[], None] | None = None,
        prepare_replay_fn: Callable[[], None] | None = None,
    ) -> tuple[Any, Any]:
        emb = self.adapter.emb_layer(feed_ids)
        with celeris_engine_scope():
            if self._fused_sdpa_eligible and not self._math_sdpa_fallback:
                try:
                    with self._sdpa_guard():
                        out = self.adapter.forward_decode(
                            inputs_embeds=emb,
                            position_ids=position_ids,
                            past_key_values=past_key_values,
                            cache_position=cache_position,
                            attention_mask=attention_mask,
                        )
                    self._sdpa_verified_ok = True
                    return out
                except RuntimeError as exc:
                    if not self._looks_sdpa_kernel_rejection(exc):
                        raise
                    self._math_sdpa_fallback = True
                    self.stats.math_sdpa_fallback = True
                    print(
                        f"[celeris][WARN] fused SDPA rejected ({str(exc).splitlines()[0][:140]}); "
                        f"falling back to MATH SDPA for remaining steps",
                        flush=True,
                    )
                    if rollback_fn is not None:
                        rollback_fn()
                    if prepare_replay_fn is not None:
                        prepare_replay_fn()
            return self.adapter.forward_decode(
                inputs_embeds=emb,
                position_ids=position_ids,
                past_key_values=past_key_values,
                cache_position=cache_position,
                attention_mask=attention_mask,
            )

    def _verify_one_step_parity(
        self,
        *,
        mode_tag: str,
        h_accel: Any,
        feed_ids: Any,
        position_ids: Any,
        past_key_values: Any,
        cache_position: Any,
        attention_mask: Any | None,
        rollback_fn: Callable[[], None] | None,
        prepare_replay_fn: Callable[[], None] | None,
    ) -> tuple[bool, Any | None, Any | None]:
        return self._parity.verify_one_step(
            mode_tag=mode_tag,
            h_accel=h_accel,
            feed_ids=feed_ids,
            position_ids=position_ids,
            past_key_values=past_key_values,
            cache_position=cache_position,
            attention_mask=attention_mask,
            rollback_fn=rollback_fn,
            prepare_replay_fn=prepare_replay_fn,
            run_eager_fn=self._run_eager,
            fusions=self._fusions,
            piecewise=self._piecewise,
            stats=self.stats,
            on_downgrade=self._downgrade,
        )

    def _try_full_cuda_graph(
        self,
        *,
        feed_ids: Any,
        position_ids: Any,
        past_key_values: Any,
        cache_position: Any,
        attention_mask: Any | None,
        cache_version: int,
        rollback_fn: Callable[[], None] | None,
        prepare_replay_fn: Callable[[], None] | None,
    ) -> tuple[Any, Any] | None:
        _ = cache_version
        torch = _torch
        if torch is None:
            import torch  # type: ignore[import-not-found]

        bsz = int(feed_ids.shape[0])
        step_len = int(feed_ids.shape[1])
        if step_len != 1 or not self._is_cuda or not torch.cuda.is_available():
            return None

        bt_gpu = getattr(past_key_values, "block_table_gpu", None)
        is_static_pure = bool(getattr(past_key_values, "_is_static_graph_cache", False))
        if bt_gpu is None and not is_static_pure:
            self._downgrade(
                "piecewise",
                "full CUDA Graph requires GPU-indirect paged KV cache (block_table_gpu absent); preventing per-step graph leak",
            )
            return None

        bucket_b = bsz
        if getattr(past_key_values, "_step_preallocated", False) and int(getattr(past_key_values, "_step_bucket_b", 0)) >= bsz:
            bucket_b = int(past_key_values._step_bucket_b)
        if bucket_b > bsz:
            self.stats.bucket_padded_steps += 1

        return self._graph_cache._capture_and_replay(
            is_spec=False,
            bsz=bsz,
            bucket_b=bucket_b,
            step_len=step_len,
            feed_ids=feed_ids,
            position_ids=position_ids,
            past_key_values=past_key_values,
            cache_position=cache_position,
            attention_mask=attention_mask,
            run_eager_fn=self._run_eager,
            guard_rollback_fn=self._guard_recurrent_rollback,
            rollback_fn=rollback_fn,
            prepare_replay_fn=prepare_replay_fn,
            stats=self.stats,
            verify_parity_fn=self._verify_one_step_parity,
            on_downgrade=self._downgrade,
        )

    @staticmethod
    def _guard_recurrent_rollback_lease(
        past_key_values: Any,
        bsz_real: int,
        rollback_fn: Callable[[], None] | None,
    ) -> StepSnapshotLease:
        if rollback_fn is None:
            return StepSnapshotLease(restore_fn=None, snapshot=None, has_rec_snap=False)
        if getattr(rollback_fn, "_celeris_has_rec_snap", False):
            return StepSnapshotLease(
                restore_fn=lambda _s: rollback_fn(),
                snapshot=True,
                has_rec_snap=True,
            )
        snap_fn = getattr(past_key_values, "snapshot_recurrent", None)
        rest_fn = getattr(past_key_values, "restore_recurrent_inplace", None)
        if not (callable(snap_fn) and callable(rest_fn)):
            return StepSnapshotLease(
                restore_fn=lambda _s: rollback_fn(),
                snapshot=True,
                has_rec_snap=False,
            )
        cpu_b = 0
        spill_fn = getattr(past_key_values, "would_snapshot_spill_cpu", None)
        if callable(spill_fn):
            try:
                is_cpu, sb = spill_fn(int(bsz_real))
                if is_cpu:
                    cpu_b = int(sb)
            except Exception:
                cpu_b = 0
        local_snap = snap_fn(int(bsz_real))

        def _restore_both(sn: Any) -> None:
            rollback_fn()
            rest_fn(sn)

        return StepSnapshotLease(
            restore_fn=_restore_both,
            snapshot=local_snap,
            has_rec_snap=True,
            cpu_bytes=cpu_b,
        )

    @staticmethod
    def _guard_recurrent_rollback(
        past_key_values: Any,
        bsz_real: int,
        rollback_fn: Callable[[], None] | None,
    ) -> Callable[[], None] | None:
        if rollback_fn is None:
            return None
        if getattr(rollback_fn, "_celeris_has_rec_snap", False):
            return rollback_fn
        lease = AdaptiveStepExecutor._guard_recurrent_rollback_lease(past_key_values, bsz_real, rollback_fn)
        rb = lease.rollback
        rb._celeris_release_snap = lease.release  # type: ignore[attr-defined]
        return rb

    def _pad_for_cache(
        self,
        *,
        feed_ids: Any,
        position_ids: Any,
        attention_mask: Any | None,
        past_key_values: Any,
    ) -> tuple[int, Any, Any, Any | None]:
        bsz_real = int(feed_ids.shape[0])
        bucket_b = bsz_real
        if getattr(past_key_values, "_step_preallocated", False) and int(getattr(past_key_values, "_step_bucket_b", 0)) > bsz_real:
            bucket_b = int(past_key_values._step_bucket_b)
        eff_feed = pad_batch_tensor(feed_ids, bucket_b, batch_dim=0, pad_value=0)
        pos_bdim = 1 if position_ids.ndim == 3 else 0
        eff_pos = pad_batch_tensor(position_ids, bucket_b, batch_dim=pos_bdim, pad_value=0)
        eff_mask = pad_batch_tensor(attention_mask, bucket_b, batch_dim=0, pad_value=0) if attention_mask is not None else None
        return bucket_b, eff_feed, eff_pos, eff_mask

    def execute_step(
        self,
        *,
        feed_ids: Any,
        position_ids: Any,
        past_key_values: Any,
        cache_position: Any,
        attention_mask: Any | None = None,
        cache_version: int = 0,
        rollback_fn: Callable[[], None] | None = None,
        prepare_replay_fn: Callable[[], None] | None = None,
    ) -> tuple[Any, Any]:
        bsz_real = int(feed_ids.shape[0])

        if self._custom_accel_fn is not None and self.stats.active_mode != "eager":
            mode_tag = self.stats.active_mode
            bucket_b, eff_feed, eff_pos, eff_mask = self._pad_for_cache(
                feed_ids=feed_ids,
                position_ids=position_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
            )
            try:
                if bucket_b > bsz_real:
                    self.stats.bucket_padded_steps += 1
                h_acc, c_acc = self._custom_accel_fn(
                    feed_ids=eff_feed,
                    position_ids=eff_pos,
                    past_key_values=past_key_values,
                    cache_position=cache_position,
                    attention_mask=eff_mask,
                )
                self.stats.graph_replays += 1
                passed, h_ref, c_ref = self._verify_one_step_parity(
                    mode_tag=mode_tag,
                    h_accel=h_acc[:bsz_real],
                    feed_ids=eff_feed,
                    position_ids=eff_pos,
                    past_key_values=past_key_values,
                    cache_position=cache_position,
                    attention_mask=eff_mask,
                    rollback_fn=rollback_fn,
                    prepare_replay_fn=prepare_replay_fn,
                )
                if not passed and h_ref is not None:
                    return h_ref[:bsz_real], c_ref
                return (h_ref[:bsz_real] if h_ref is not None else h_acc[:bsz_real]), (c_ref if c_ref is not None else c_acc)
            except Exception as exc:
                if is_cuda_oom(exc):
                    raise
                self._downgrade("eager", f"accel executor error ({type(exc).__name__}: {exc})")
                if rollback_fn is not None:
                    rollback_fn()
                if prepare_replay_fn is not None:
                    prepare_replay_fn()

        if self.stats.active_mode == "full":
            res = self._try_full_cuda_graph(
                feed_ids=feed_ids,
                position_ids=position_ids,
                past_key_values=past_key_values,
                cache_position=cache_position,
                attention_mask=attention_mask,
                cache_version=cache_version,
                rollback_fn=rollback_fn,
                prepare_replay_fn=prepare_replay_fn,
            )
            if res is not None:
                return res

        if self.stats.active_mode == "piecewise" and self._custom_accel_fn is None and not self._piecewise_installed:
            self._install_piecewise()

        if self.stats.active_mode == "piecewise" and self._piecewise_installed:
            bucket_b, eff_feed, eff_pos, eff_mask = self._pad_for_cache(
                feed_ids=feed_ids,
                position_ids=position_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
            )
            pw_rollback_fn = (
                self._guard_recurrent_rollback(past_key_values, bsz_real, rollback_fn)
                if (rollback_fn is not None and (self.verify_parity and "piecewise" not in self._parity_verified_modes))
                else rollback_fn
            )
            try:
                if bucket_b > bsz_real:
                    self.stats.bucket_padded_steps += 1
                h_pw, c_pw = self._run_eager(
                    feed_ids=eff_feed,
                    position_ids=eff_pos,
                    past_key_values=past_key_values,
                    cache_position=cache_position,
                    attention_mask=eff_mask,
                    rollback_fn=pw_rollback_fn,
                    prepare_replay_fn=prepare_replay_fn,
                )
                h_pw_out = h_pw[:bsz_real] if bucket_b == bsz_real else h_pw[:bsz_real].contiguous()
                self.stats.graph_replays += 1
                passed, h_ref, c_ref = self._verify_one_step_parity(
                    mode_tag="piecewise",
                    h_accel=h_pw_out,
                    feed_ids=eff_feed,
                    position_ids=eff_pos,
                    past_key_values=past_key_values,
                    cache_position=cache_position,
                    attention_mask=eff_mask,
                    rollback_fn=pw_rollback_fn,
                    prepare_replay_fn=prepare_replay_fn,
                )
                if not passed and h_ref is not None:
                    return h_ref[:bsz_real], c_ref
                return (h_ref[:bsz_real] if h_ref is not None else h_pw_out), (c_ref if c_ref is not None else c_pw)
            except Exception as exc:
                if is_cuda_oom(exc):
                    raise
                self._downgrade("eager", f"piecewise execution failed ({type(exc).__name__}: {exc})")
                if pw_rollback_fn is not None:
                    pw_rollback_fn()
                if prepare_replay_fn is not None:
                    prepare_replay_fn()
            finally:
                rel_pw = getattr(pw_rollback_fn, "_celeris_release_snap", None)
                if callable(rel_pw):
                    rel_pw()

        bucket_b, eff_feed, eff_pos, eff_mask = self._pad_for_cache(
            feed_ids=feed_ids,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
        )
        if bucket_b > bsz_real:
            self.stats.bucket_padded_steps += 1
        self.stats.eager_steps += 1
        h_e, c_e = self._run_eager(
            feed_ids=eff_feed,
            position_ids=eff_pos,
            past_key_values=past_key_values,
            cache_position=cache_position,
            attention_mask=eff_mask,
            rollback_fn=rollback_fn,
            prepare_replay_fn=prepare_replay_fn,
        )
        return h_e[:bsz_real], c_e

    def execute_spec_verify(
        self,
        *,
        feed_ids: Any,
        position_ids: Any,
        past_key_values: Any,
        cache_position: Any,
        attention_mask: Any | None = None,
        rollback_fn: Callable[[], None] | None = None,
        prepare_replay_fn: Callable[[], None] | None = None,
    ) -> tuple[Any, Any]:
        """Full CUDA Graph executor for `B == 1, 2 <= step_len <= 8` speculative verification."""
        torch = _torch
        if torch is None:
            import torch  # type: ignore[import-not-found]

        bsz = int(feed_ids.shape[0])
        step_len = int(feed_ids.shape[1])
        bt_gpu = getattr(past_key_values, "block_table_gpu", None)
        is_static_pure = bool(getattr(past_key_values, "_is_static_graph_cache", False))
        can_graph = (
            self.stats.active_mode == "full"
            and (not self._spec_graph_disabled)
            and self._is_cuda
            and torch.cuda.is_available()
            and bsz == 1
            and 2 <= step_len <= 8
            and (bt_gpu is not None or is_static_pure)
            and attention_mask is None
            and rollback_fn is not None
        )
        if can_graph:
            res = self._graph_cache._capture_and_replay(
                is_spec=True,
                bsz=1,
                bucket_b=1,
                step_len=step_len,
                feed_ids=feed_ids,
                position_ids=position_ids,
                past_key_values=past_key_values,
                cache_position=cache_position,
                attention_mask=None,
                run_eager_fn=self._run_eager,
                guard_rollback_fn=self._guard_recurrent_rollback,
                rollback_fn=rollback_fn,
                prepare_replay_fn=prepare_replay_fn,
                stats=self.stats,
            )
            if res is not None:
                return res

        with self.suspend_piecewise():
            return self._run_eager(
                feed_ids=feed_ids,
                position_ids=position_ids,
                past_key_values=past_key_values,
                cache_position=cache_position,
                attention_mask=attention_mask,
            )

    def invalidate(self) -> None:
        self._graph_cache.invalidate()

    def close(self) -> None:
        self._closed = True
        self.invalidate()
        self._piecewise.uninstall(reset_dynamo=False)
        self._fusions.uninstall()


__all__ = [
    "AdaptiveStepExecutor",
    "CudaGraphCache",
    "DEFAULT_ADAPTIVE_GRAPH_BUCKETS",
    "EagerStepExecutor",
    "StepExecutor",
    "StepExecutorStats",
    "_CapturedGraphEntry",
    "_MODE_ANSI",
    "_format_exc_site",
    "_query_graph_vram_bytes",
    "build_adaptive_graph_buckets",
    "pad_batch_tensor",
    "paint_mode_log",
    "release_model_caches",
    "select_bucket",
]
