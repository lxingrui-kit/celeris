"""Zero-dependency runtime helpers: CUDA OOM detection, cache clearing, and standalone batch OOM backoff.

Any external batch controller (e.g. a cluster/cloud scheduler IPC client) can be passed as
`batch_ctl=` as long as it implements `poll_batch(step, phase=..., cap=...) -> int` and
`handle_batch_oom(step, exc=..., torch_mod=..., phase=..., active_batch_size=...) -> int | None`.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import gc
import os
from pathlib import Path
import traceback
from typing import Any, Callable, Iterator, Protocol, runtime_checkable


_TORCH_MOD: Any | None = None


def needs_autograd(*tensors: Any) -> bool:
    """Fast (~20 ns in `no_grad`) centralized autograd guard for forward-only kernels & fusions.

    Returns False immediately whenever `torch.is_grad_enabled()` is False (inference / CUDA Graphs),
    preserving 100% of forward throughput. When grad is enabled:
      - With tensor arguments: returns True iff at least one tensor has `requires_grad=True`.
      - With no arguments (`needs_autograd()`): returns True (use for module-bypassing wrappers so
        child submodule forward/backward hooks injected under `torch.enable_grad()` always fire).
    """
    global _TORCH_MOD
    t_mod = _TORCH_MOD
    if t_mod is None:
        import torch as t_mod  # type: ignore[import-not-found]

        _TORCH_MOD = t_mod
    if not t_mod.is_grad_enabled():
        return False
    if not tensors:
        return True
    for x in tensors:
        if x is not None and getattr(x, "requires_grad", False):
            return True
    return False


@contextmanager
def autograd_probe_scope(engine: Any | None = None, *, restore_modules: bool = True) -> Iterator[None]:
    """Run an Attribution Patching / backward probe safely alongside a live `Celeris` engine.

    Temporarily suspends persistent fused layer wrappers (and optionally swaps back Liger/FLA norm
    modules without tearing down KV pools or captured CUDA Graphs) while entering `torch.enable_grad()`.
    """
    import torch  # type: ignore[import-not-found]

    fusions = None
    if engine is not None:
        ex = getattr(engine, "_persistent_executor", None) or getattr(getattr(engine, "last_decoder", None), "executor", None)
        fusions = getattr(ex, "_fusions", None) or getattr(ex, "fusions", None)

    prev_susp: bool | None = None
    swapped_mods: list[tuple[Any, str, Any]] = []
    if fusions is not None:
        flag = getattr(fusions, "fused_layers_suspended", None)
        if isinstance(flag, list) and flag:
            prev_susp = bool(flag[0])
            flag[0] = True
        if restore_modules:
            for orig_list in (
                getattr(fusions, "liger_originals", ()),
                getattr(fusions, "fla_norm_originals", ()),
            ):
                for parent, attr, orig_mod in list(orig_list):
                    cur_mod = getattr(parent, attr, None)
                    if cur_mod is not orig_mod:
                        swapped_mods.append((parent, attr, cur_mod))
                        setattr(parent, attr, orig_mod)
    try:
        with torch.enable_grad():
            yield
    finally:
        for parent, attr, fused_mod in reversed(swapped_mods):
            try:
                setattr(parent, attr, fused_mod)
            except Exception:
                pass
        if fusions is not None and prev_susp is not None:
            flag = getattr(fusions, "fused_layers_suspended", None)
            if isinstance(flag, list) and flag:
                flag[0] = prev_susp


_CUDA_DRIVER_OOM_TOKENS: tuple[str, ...] = (
    "triton error [cuda]: out of memory",
    "triton error [hip]: out of memory",
    "cuda_error_out_of_memory",
    "cuda error: out of memory",
    "cudaerrormemoryallocation",
    "cublas_status_alloc_failed",
    "cudnn_status_alloc_failed",
    "cusolver_status_alloc_failed",
)

_CUDA_OOM_TOKENS: tuple[str, ...] = (
    "cuda out of memory",
    "hip out of memory",
    "out of memory on device",
    *_CUDA_DRIVER_OOM_TOKENS,
)


def _iter_exc_chain(exc: BaseException, *, max_depth: int = 6):
    """Yield `exc` and its `__cause__` / `__context__` chain safely without cycles."""
    cur: BaseException | None = exc
    seen: set[int] = set()
    depth = 0
    while cur is not None and id(cur) not in seen and depth < max_depth:
        seen.add(id(cur))
        yield cur
        cur = cur.__cause__ if cur.__cause__ is not None else cur.__context__
        depth += 1


def is_cuda_driver_oom(exc: BaseException) -> bool:
    """Return True if `exc` is a CUDA / Triton / cuBLAS / cuDNN driver-level OOM.

    Driver-level OOMs (e.g. `RuntimeError: Triton Error [CUDA]: out of memory` during
    `driver.active.utils.load_binary`) allocate outside PyTorch's caching allocator and
    require an explicit `torch.cuda.empty_cache()` so cached-free blocks return to the driver.
    """
    for cur in _iter_exc_chain(exc):
        msg = str(cur).lower()
        if any(tok in msg for tok in _CUDA_DRIVER_OOM_TOKENS):
            return True
    return False


def is_cuda_oom(exc: BaseException) -> bool:
    """Return True if `exc` represents a CUDA / Triton / HIP / cuBLAS / cuDNN out-of-memory error."""
    for cur in _iter_exc_chain(exc):
        name = type(cur).__name__.lower()
        if "outofmemory" in name:
            return True
        msg = str(cur).lower()
        if any(tok in msg for tok in _CUDA_OOM_TOKENS):
            return True
        # Catch generic GPU/kernel wrapper OOMs without false-matching Python CPU MemoryError.
        if (
            "out of memory" in msg
            and not isinstance(cur, MemoryError)
            and "cpu out of memory" not in msg
            and "host memory" not in msg
        ):
            return True
    return False


def clear_cuda(device: Any = None, *, on_clear: Callable[[], None] | None = None) -> None:
    """Release Python cyclic references and empty PyTorch's CUDA caching allocator."""
    if on_clear is not None:
        try:
            on_clear()
        except Exception:
            pass
    gc.collect()
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available() and bool(getattr(torch.cuda, "is_initialized", lambda: True)()):
            dev_type = getattr(device, "type", str(device or "cuda")).lower()
            if dev_type.startswith("cuda"):
                torch.cuda.empty_cache()
                try:
                    if int(torch.cuda.memory_allocated(device)) < 64 * 1024 * 1024:
                        from celeris.gpu_lock import release_unclaimed_early_gpu_lock

                        release_unclaimed_early_gpu_lock(device if device is not None else 0)
                except Exception:
                    pass
    except Exception:
        pass
    try:
        from celeris.memory import trim_host_memory

        trim_host_memory(trim_working_set=False)
    except Exception:
        pass


@runtime_checkable
class BatchControlProtocol(Protocol):
    """Minimal duck-typed protocol for dynamic batch sizing & OOM rollback controllers."""

    batch_size: int
    oom_count: int

    def poll_batch(self, step: int, *, phase: str = "", cap: int = 0, **telemetry: Any) -> int: ...

    def handle_batch_oom(
        self,
        step: int,
        *,
        exc: BaseException | None = None,
        torch_mod: Any = None,
        phase: str = "",
        active_batch_size: int | None = None,
        allow_min_bs_retry: bool = False,
    ) -> int | None: ...


@dataclass(frozen=True)
class OomBackoffConfig:
    """TCP-CUBIC style gentle OOM backoff parameters."""

    midpoint_min_bs: int = 8
    midpoint_overshoot_num: int = 7
    midpoint_overshoot_den: int = 4
    first_unbracketed_min_bs: int = 6
    first_unbracketed_num: int = 3
    first_unbracketed_den: int = 4
    consecutive_num: int = 1
    consecutive_den: int = 2


class OomBackoffController:
    """Standalone in-process batch-size & OOM backoff controller (zero external dependencies)."""

    def __init__(
        self,
        initial_batch_size: int,
        *,
        min_batch_size: int = 1,
        max_batch_size: int = 0,
        tag: str = "[celeris]",
        backoff: OomBackoffConfig | None = None,
    ) -> None:
        if int(max_batch_size) == 1:
            from celeris.strict_guard import CelerisBypassError

            raise CelerisBypassError(
                "OomBackoffController(max_batch_size=1) locks batching to B=1 and is FORBIDDEN! "
                "Set `max_batch_size >= 2` or `0` (uncapped)."
            )
        self.min_batch_size = max(1, int(min_batch_size))
        self.max_batch_size = max(0, int(max_batch_size))
        self.batch_size = max(self.min_batch_size, int(initial_batch_size))
        if self.max_batch_size > 0:
            self.batch_size = min(self.batch_size, self.max_batch_size)
        self.tag = str(tag or "[celeris]")
        self.backoff = backoff or OomBackoffConfig()
        self.oom_count: int = 0
        self.oom_ceiling: int | None = None
        self._safe_prev_bs: int | None = None
        self._consecutive_ooms: int = 0
        self._last_oom_step: int = -1
        self._min_bs_retry_step: int = -1

    def set_hard_max_batch(
        self,
        max_bs: int,
        *,
        step: int = 0,
        phase: str = "",
        fixed_pool: bool | None = None,
    ) -> int:
        cap_i = max(0, int(max_bs or 0))
        if cap_i > 0:
            self.max_batch_size = min(self.max_batch_size, cap_i) if self.max_batch_size > 0 else cap_i
            if self.batch_size > self.max_batch_size:
                self.batch_size = max(self.min_batch_size, self.max_batch_size)
        return int(self.batch_size)

    def poll_batch(self, step: int, *, phase: str = "", cap: int = 0, **_telemetry: Any) -> int:
        step_i = max(0, int(step))
        if self._consecutive_ooms > 0 and step_i > self._last_oom_step:
            self._consecutive_ooms = 0
        if step_i >= 1 and (self._safe_prev_bs is None or self.batch_size > self._safe_prev_bs):
            self._safe_prev_bs = self.batch_size
        out = int(self.batch_size)
        if int(cap or 0) > 0:
            out = min(out, int(cap))
        return max(self.min_batch_size, out)

    def handle_batch_oom(
        self,
        step: int,
        *,
        exc: BaseException | None = None,
        torch_mod: Any = None,
        phase: str = "",
        active_batch_size: int | None = None,
        allow_min_bs_retry: bool = False,
    ) -> int | None:
        if exc is not None:
            if not is_cuda_oom(exc):
                return None
            if getattr(exc, "__traceback__", None) is not None:
                traceback.clear_frames(exc.__traceback__)
        step_i = int(step)
        act_bs = int(active_batch_size or 0)
        failed_bs = min(int(self.batch_size), act_bs) if act_bs > 0 else int(self.batch_size)
        if failed_bs <= self.min_batch_size:
            if allow_min_bs_retry and self._min_bs_retry_step != step_i:
                self._min_bs_retry_step = step_i
                self._consecutive_ooms += 1
                self._last_oom_step = step_i
                self.oom_count += 1
                gc.collect()
                if torch_mod is not None and getattr(torch_mod, "cuda", None) is not None and torch_mod.cuda.is_available():
                    torch_mod.cuda.empty_cache()
                ph_s = f" ({phase})" if phase else ""
                print(
                    f"{self.tag} [oom-backoff] step={step_i}{ph_s}: B{failed_bs} CUDA OOM after stale graph pool release -> "
                    f"1x retry at B{self.min_batch_size}",
                    flush=True,
                )
                return self.min_batch_size
            return None

        cfg = self.backoff
        is_consecutive = self._consecutive_ooms > 0
        safe_lo = (
            int(self._safe_prev_bs)
            if (self._safe_prev_bs is not None and self.min_batch_size <= int(self._safe_prev_bs) < failed_bs)
            else None
        )
        if safe_lo is not None:
            if (
                (not is_consecutive)
                and failed_bs >= cfg.midpoint_min_bs
                and failed_bs >= (safe_lo * cfg.midpoint_overshoot_num) // max(1, cfg.midpoint_overshoot_den)
            ):
                fallback_bs = min(failed_bs - 1, max(self.min_batch_size, (safe_lo + failed_bs) // 2))
                self._safe_prev_bs = safe_lo
            else:
                fallback_bs = max(self.min_batch_size, safe_lo)
                self._safe_prev_bs = None
        else:
            if (not is_consecutive) and failed_bs >= cfg.first_unbracketed_min_bs:
                fallback_bs = min(
                    failed_bs - 1,
                    max(
                        self.min_batch_size,
                        (failed_bs * cfg.first_unbracketed_num) // max(1, cfg.first_unbracketed_den),
                    ),
                )
            else:
                fallback_bs = max(
                    self.min_batch_size,
                    (failed_bs * cfg.consecutive_num) // max(1, cfg.consecutive_den),
                )
            self._safe_prev_bs = None

        self._consecutive_ooms += 1
        self._last_oom_step = step_i
        self.oom_count += 1
        self.oom_ceiling = failed_bs if self.oom_ceiling is None else min(self.oom_ceiling, failed_bs)
        self.batch_size = fallback_bs
        gc.collect()
        if torch_mod is not None and getattr(torch_mod, "cuda", None) is not None and torch_mod.cuda.is_available():
            torch_mod.cuda.empty_cache()
        ph_s = f" ({phase})" if phase else ""
        print(
            f"{self.tag} [oom-backoff] step={step_i}{ph_s}: B{failed_bs} CUDA OOM -> "
            f"rollback B{fallback_bs} (ceiling<{self.oom_ceiling})",
            flush=True,
        )
        return fallback_bs


class GraphSafeLayerProbe:
    """Zero-overhead, CUDA-Graph-capture-safe hidden-state probe for any Transformer layer.

    Allocates a static `[max_batch, hidden_dim]` GPU buffer and registers a forward hook tagged
    with `_celeris_graph_safe = True` that performs a single in-place `.copy_()` on 1-token
    decode steps. Because the copy writes into a fixed memory address with zero Python state
    mutation or dynamic allocation, `celeris` keeps `graph_mode="full"` active while updating
    the buffer automatically on every CUDA Graph replay.
    """

    def __init__(
        self,
        module: Any,
        *,
        hidden_dim: int,
        max_batch: int = 512,
        dtype: Any | None = None,
        device: Any | None = None,
    ) -> None:
        import torch  # type: ignore[import-not-found]

        p0 = next(module.parameters(), None)
        dev = device if device is not None else (p0.device if p0 is not None else torch.device("cpu"))
        dt = dtype if dtype is not None else (p0.dtype if (p0 is not None and p0.is_floating_point()) else torch.float32)
        self.hidden_dim = max(1, int(hidden_dim))
        self.max_batch = max(1, int(max_batch))
        self._buf: Any = torch.empty((self.max_batch, self.hidden_dim), dtype=dt, device=dev)
        self._fallback_hs: Any | None = None
        self._handle: Any | None = None

        def _probe_hook(_mod: Any, _inp: Any, output: Any) -> None:
            hs = output[0] if isinstance(output, tuple) else output
            if hs is None or not hasattr(hs, "shape") or hs.ndim != 3:
                return
            if int(hs.shape[1]) == 1:
                b = int(hs.shape[0])
                if b <= self.max_batch and int(hs.shape[2]) == self.hidden_dim:
                    with torch.no_grad():
                        self._buf[:b].copy_(hs[:, 0, :].detach())
                else:
                    self._fallback_hs = hs[:, 0, :].detach()

        _probe_hook._celeris_graph_safe = True  # type: ignore[attr-defined]
        self._handle = module.register_forward_hook(_probe_hook)

    def read(self, cur_b: int) -> Any | None:
        """Return the most recent decode step's `[cur_b, hidden_dim]` activation tensor."""
        if self._fallback_hs is not None:
            out = self._fallback_hs
            self._fallback_hs = None
            return out[:cur_b] if int(out.shape[0]) >= cur_b else out
        if cur_b <= 0 or cur_b > self.max_batch:
            return None
        return self._buf[:cur_b]

    def reset_fallback(self) -> None:
        self._fallback_hs = None

    def close(self) -> None:
        if self._handle is not None:
            try:
                self._handle.remove()
            except Exception:
                pass
            self._handle = None


def ensure_persistent_compile_caches() -> dict[str, str]:
    """Pin `TRITON_CACHE_DIR` & `TORCHINDUCTOR_CACHE_DIR` to persistent user-local dirs if unset.

    Prevents per-process temp-dir overrides (e.g. isolated worker `TEMP`/`TMPDIR`) from wiping
    compiled Triton & TorchInductor kernels and triggering 1–2 min cold recompiles on every run.
    Never overwrites caller- or Colab-provided cache paths.
    """
    if os.name == "nt":
        base_root = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Local")
    else:
        base_root = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    cache_root = Path(base_root) / "celeris_cache"
    out: dict[str, str] = {}
    for env_key, sub in (("TRITON_CACHE_DIR", "triton"), ("TORCHINDUCTOR_CACHE_DIR", "inductor")):
        existing = os.environ.get(env_key, "").strip()
        if existing:
            out[env_key] = existing
            continue
        target = str(cache_root / sub)
        try:
            os.makedirs(target, exist_ok=True)
            os.environ[env_key] = target
            out[env_key] = target
        except OSError:
            pass
    return out


def top_k_logprob_confidence(logits: Any, *, top_k: int = 20) -> Any:
    """Compute `-mean(top_k(log_softmax(logits)))` without allocating a `[B, V]` FP32 `log_softmax` tensor.

    Uses the exact identity `logsumexp(logits) - mean(topk(logits, k))`, saving tens of MB per
    decode step on large-vocabulary models (e.g., V = 152,064).
    """
    import torch  # type: ignore[import-not-found]

    k = max(1, min(int(top_k), int(logits.shape[-1])))
    top_vals = torch.topk(logits, k=k, dim=-1, largest=True, sorted=False).values.float()
    lse = torch.logsumexp(logits.float(), dim=-1)
    return lse - top_vals.mean(dim=-1)
