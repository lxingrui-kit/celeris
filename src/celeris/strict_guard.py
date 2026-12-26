"""Strict zero-bypass runtime enforcement for Celeris (`v0.2.8+`).

Once `celeris` is imported, callers MUST execute generation through Celeris rather than
silently falling back to raw HF `model.generate(...)`, forced `perf_mode="eager"`, disabled
fused SDPA / auto token budget, locked `B=1` batch controllers, or hand-rolled CUDA `B=1`
autoregressive decode loops.
"""
from __future__ import annotations

from contextlib import contextmanager
import functools
import os
import sys
import threading
from typing import Any, Iterator


class CelerisBypassError(RuntimeError):
    """Raised immediately when code attempts to bypass Celeris after importing it."""


_STATE = threading.local()
_PATCH_LOCK = threading.Lock()
_FINDER_INSTALLED = False
_GUARD_WRAPPED = False


def _engine_depth() -> int:
    return int(getattr(_STATE, "engine_depth", 0))


def _ref_generate_depth() -> int:
    return int(getattr(_STATE, "allow_ref_depth", 0))


def in_celeris_engine() -> bool:
    """Return True when executing inside Celeris's own engine/prefill/executor stack."""
    return int(getattr(_STATE, "engine_depth", 0)) > 0


class _EngineScopeCtx:
    """Zero-generator context manager marking internal Celeris execution frames."""

    __slots__ = ()

    def __enter__(self) -> None:
        _STATE.engine_depth = int(getattr(_STATE, "engine_depth", 0)) + 1

    def __exit__(self, *_exc: Any) -> None:
        cur = int(getattr(_STATE, "engine_depth", 0))
        _STATE.engine_depth = cur - 1 if cur > 1 else 0


_ENGINE_SCOPE_SINGLETON = _EngineScopeCtx()


def celeris_engine_scope() -> _EngineScopeCtx:
    """Mark internal Celeris execution frames (used by Celeris internals only)."""
    return _ENGINE_SCOPE_SINGLETON


@contextmanager
def allow_reference_generate(reason: str) -> Iterator[None]:
    """Permit raw `model.generate()` ONLY inside unit/parity reference tests.

    Note: `vr-lint` bans `allow_reference_generate` in all non-test production code as P0.
    """
    clean = str(reason or "").strip()
    if len(clean) < 8:
        raise CelerisBypassError(
            "allow_reference_generate(reason=...) requires an explicit non-trivial test reason (>= 8 chars)."
        )
    _STATE.allow_ref_depth = _ref_generate_depth() + 1
    try:
        yield
    finally:
        _STATE.allow_ref_depth = max(0, _ref_generate_depth() - 1)


def _wrap_generation_mixin_module(mod: Any) -> bool:
    global _GUARD_WRAPPED
    gm = getattr(mod, "GenerationMixin", None)
    if gm is None:
        return False
    orig = getattr(gm, "generate", None)
    if orig is None or getattr(orig, "_celeris_strict_guarded", False):
        _GUARD_WRAPPED = True
        return True

    @functools.wraps(orig)
    def _guarded_generate(self: Any, *args: Any, **kwargs: Any) -> Any:
        if _ref_generate_depth() > 0:
            return orig(self, *args, **kwargs)
        raise CelerisBypassError(
            "Direct HuggingFace `model.generate(...)` is FORBIDDEN once `celeris` is imported! "
            "Route all generation through `celeris.Celeris(model, tokenizer, ...).generate(...)` "
            "or `celeris.ContinuousBatchDecoder`."
        )

    setattr(_guarded_generate, "_celeris_strict_guarded", True)
    setattr(_guarded_generate, "_celeris_orig_generate", orig)
    gm.generate = _guarded_generate
    _GUARD_WRAPPED = True
    return True


class _PostImportGenerateLoader:
    """Wraps a real module loader so `GenerationMixin.generate` is guarded right after import."""

    def __init__(self, wrapped: Any) -> None:
        self._wrapped = wrapped

    def create_module(self, spec: Any) -> Any:
        if hasattr(self._wrapped, "create_module"):
            return self._wrapped.create_module(spec)
        return None

    def exec_module(self, module: Any) -> None:
        self._wrapped.exec_module(module)
        _wrap_generation_mixin_module(module)


class _TransformersGenerateGuardFinder:
    """Zero-overhead O(1) `sys.meta_path` hook guarding `transformers.generation.utils` on import."""

    _TARGET = "transformers.generation.utils"

    def __init__(self) -> None:
        self._in_find = False

    def find_spec(self, fullname: str, path: Any, target: Any = None) -> Any:
        if fullname != self._TARGET or self._in_find:
            return None
        self._in_find = True
        try:
            for finder in list(sys.meta_path):
                if finder is self or not hasattr(finder, "find_spec"):
                    continue
                spec = finder.find_spec(fullname, path, target)
                if spec is not None and spec.loader is not None:
                    spec.loader = _PostImportGenerateLoader(spec.loader)
                    return spec
            return None
        finally:
            self._in_find = False


def install_strict_guards() -> None:
    """Enforce zero-bypass HuggingFace `model.generate()` guard immediately and across lazy imports."""
    global _FINDER_INSTALLED
    if _FINDER_INSTALLED and (_GUARD_WRAPPED or "transformers.generation.utils" not in sys.modules):
        return
    with _PATCH_LOCK:
        mod = sys.modules.get("transformers.generation.utils")
        if mod is not None:
            _wrap_generation_mixin_module(mod)
        if not _FINDER_INSTALLED:
            sys.meta_path.insert(0, _TransformersGenerateGuardFinder())
            _FINDER_INSTALLED = True


def _is_cuda_device(device: Any) -> bool:
    if device is None:
        return False
    return str(getattr(device, "type", device)).lower().startswith("cuda")


def validate_decode_config(cfg: Any) -> None:
    """Reject manual downgrades in `DecodeConfig` (eager, MATH SDPA, disabled auto token budget)."""
    if str(getattr(cfg, "perf_mode", "auto")) == "eager":
        raise CelerisBypassError(
            "Hardcoded `perf_mode='eager'` is FORBIDDEN in Celeris strict mode! "
            "Use `perf_mode='auto'` (or `'benchmark'`) and let Celeris negotiate & self-verify acceleration."
        )
    if getattr(cfg, "forbid_math_sdpa", True) is False:
        raise CelerisBypassError(
            "`forbid_math_sdpa=False` is FORBIDDEN in Celeris strict mode! "
            "Fused Flash/CuDNN/MemEfficient SDPA enforcement must remain enabled."
        )
    if getattr(cfg, "auto_token_budget", True) is False:
        raise CelerisBypassError(
            "`auto_token_budget=False` is FORBIDDEN in Celeris strict mode! "
            "Dynamic token-budget OOM protection must remain enabled."
        )


def validate_engine_init(
    *,
    perf_mode: str,
    use_paged_cache: bool,
    device: Any,
    backend: Any,
    adapter: Any,
    batch_ctl: Any,
) -> None:
    """Reject bypass configurations at `InferenceEngine` / `Celeris` construction time."""
    if str(perf_mode) == "eager":
        raise CelerisBypassError(
            "Hardcoded `perf_mode='eager'` in `Celeris(...)` is FORBIDDEN! "
            "Use `perf_mode='auto'` or `'benchmark'`."
        )
    if (
        _is_cuda_device(device)
        and (not bool(use_paged_cache))
        and backend is None
        and bool(getattr(adapter, "supports_paged_radix", True))
    ):
        raise CelerisBypassError(
            "`use_paged_cache=False` on CUDA is FORBIDDEN when the model supports `PagedRadixBackend`! "
            "Remove `use_paged_cache=False` so Celeris uses PagedRadix KV + prefix sharing."
        )
    if batch_ctl is not None and int(
        getattr(batch_ctl, "_user_max_batch_size", getattr(batch_ctl, "max_batch_size", 0)) or 0
    ) == 1:
        raise CelerisBypassError(
            "Passing a `batch_ctl` locked to `max_batch_size=1` is FORBIDDEN! "
            "Allow dynamic batch upshifting (`max_batch_size >= 2` or `0` uncapped)."
        )


def validate_batch_runtime(
    *,
    device: Any,
    items_len: int,
    batch_ctl: Any,
    init_batch_size: int,
) -> None:
    """Reject locked B=1 controllers and missing VelaRun `batch_ctl` wiring on CUDA multi-item runs."""
    if batch_ctl is not None and int(
        getattr(batch_ctl, "_user_max_batch_size", getattr(batch_ctl, "max_batch_size", 0)) or 0
    ) == 1:
        raise CelerisBypassError(
            "Passing a `batch_ctl` locked to `max_batch_size=1` is FORBIDDEN! "
            "Allow dynamic batch upshifting (`max_batch_size >= 2` or `0` uncapped)."
        )
    if not _is_cuda_device(device) or int(items_len) <= 1:
        return
    if batch_ctl is None:
        if int(init_batch_size) <= 1:
            raise CelerisBypassError(
                f"Static `init_batch_size={init_batch_size}` on CUDA with N={items_len} items bypasses "
                "continuous batching! Use `init_batch_size > 1` or wire a dynamic `EvalBatchClient`."
            )
        if os.environ.get("VR_EVAL_BS_CTRL") or os.environ.get("VR_SCHED_PID"):
            raise CelerisBypassError(
                "Process is managed by `velarun.Scheduler` (`VR_EVAL_BS_CTRL` / `VR_SCHED_PID` active), "
                "so `Celeris` / `ContinuousBatchDecoder` MUST be wired with `batch_ctl=EvalBatchClient(...)` "
                "(never `batch_ctl=None`) for live hot-upshift & TCP-CUBIC OOM backoff."
            )
