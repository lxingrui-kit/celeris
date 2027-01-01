"""Strict zero-bypass runtime enforcement for Celeris (`v0.2.8+`).

Once `celeris` is imported, callers MUST execute generation through Celeris rather than
silently falling back to raw HF `model.generate(...)`, forced `perf_mode="eager"`, disabled
fused SDPA / auto token budget, locked `B=1` batch controllers, or hand-rolled CUDA `B=1`
autoregressive decode loops.
"""
from __future__ import annotations

from contextlib import contextmanager
import functools
import inspect
import os
import sys
import threading
from typing import Any, Iterator

from celeris.chat_template import (
    CelerisInvalidKwargError,
    allow_unused_template_kwargs,
    validate_chat_template_kwargs,
)


class CelerisBypassError(RuntimeError):
    """Raised immediately when code attempts to bypass Celeris after importing it."""


_STATE = threading.local()
_PATCH_LOCK = threading.Lock()
_FINDER_INSTALLED = False
_GUARD_WRAPPED = False
_TOK_CHAT_GUARD_WRAPPED = False
_PROC_CHAT_GUARD_WRAPPED = False
_PRETRAINED_LOCK_GUARD_WRAPPED = False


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


def _wrap_chat_template_class(cls: Any, *, is_processor: bool) -> bool:
    orig = getattr(cls, "apply_chat_template", None)
    if orig is None or getattr(orig, "_celeris_chat_kwarg_guarded", False):
        return orig is not None

    try:
        sig_params = list(inspect.signature(orig).parameters.items())
    except (TypeError, ValueError):
        sig_params = []

    explicit_params: frozenset[str] = frozenset(
        name for name, p in sig_params if p.kind != inspect.Parameter.VAR_KEYWORD and name != "self"
    )
    pos_names = [name for name, p in sig_params if name != "self" and p.kind in (
        inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD
    )]
    chat_tpl_pos = pos_names.index("chat_template") if "chat_template" in pos_names else -1
    tokenize_pos = pos_names.index("tokenize") if "tokenize" in pos_names else -1
    has_tok_kwargs_param = "tokenizer_kwargs" in explicit_params

    @functools.wraps(orig)
    def _guarded_apply_chat_template(self: Any, *args: Any, **kwargs: Any) -> Any:
        if kwargs:
            extra = {k: v for k, v in kwargs.items() if k not in explicit_params}
            if extra:
                ct_arg = (
                    kwargs["chat_template"]
                    if "chat_template" in kwargs
                    else (args[chat_tpl_pos] if (chat_tpl_pos >= 0 and len(args) > chat_tpl_pos) else None)
                )
                tok_arg = (
                    kwargs["tokenize"]
                    if "tokenize" in kwargs
                    else (args[tokenize_pos] if (tokenize_pos >= 0 and len(args) > tokenize_pos) else True)
                )
                validate_chat_template_kwargs(
                    self,
                    extra,
                    chat_template=ct_arg,
                    tokenize=bool(tok_arg),
                    is_processor=is_processor,
                    supports_tokenizer_kwargs_param=has_tok_kwargs_param,
                )
        return orig(self, *args, **kwargs)

    setattr(_guarded_apply_chat_template, "_celeris_chat_kwarg_guarded", True)
    setattr(_guarded_apply_chat_template, "_celeris_orig_apply_chat_template", orig)
    cls.apply_chat_template = _guarded_apply_chat_template
    return True


def _wrap_tokenizer_chat_template_module(mod: Any) -> bool:
    global _TOK_CHAT_GUARD_WRAPPED
    cls = getattr(mod, "PreTrainedTokenizerBase", None)
    if cls is None:
        return False
    ok = _wrap_chat_template_class(cls, is_processor=False)
    if ok:
        _TOK_CHAT_GUARD_WRAPPED = True
    return ok


def _wrap_processor_chat_template_module(mod: Any) -> bool:
    global _PROC_CHAT_GUARD_WRAPPED
    cls = getattr(mod, "ProcessorMixin", None)
    if cls is None:
        return False
    ok = _wrap_chat_template_class(cls, is_processor=True)
    if ok:
        _PROC_CHAT_GUARD_WRAPPED = True
    return ok


def _extract_cuda_target_from_device_map(device_map: Any) -> int | str | None:
    """Return target CUDA device if `device_map` places weights on CUDA, else None (CPU/meta/unset)."""
    if device_map is None:
        return None
    if isinstance(device_map, bool):
        return None
    if isinstance(device_map, int):
        return max(0, int(device_map))
    if isinstance(device_map, str):
        s = device_map.strip().lower()
        if s in ("", "cpu", "meta", "disk", "mps", "xpu"):
            return None
        if s.startswith("cuda"):
            return s
        if s in ("auto", "balanced", "balanced_low_0", "sequential"):
            return 0
        return None
    if isinstance(device_map, dict):
        for v in device_map.values():
            sub = _extract_cuda_target_from_device_map(v)
            if sub is not None:
                return sub
        return None
    if hasattr(device_map, "type"):
        if str(getattr(device_map, "type", "")).lower() == "cuda":
            idx = getattr(device_map, "index", None)
            return 0 if idx is None else max(0, int(idx))
    return None


def _wrap_pretrained_model_module(mod: Any) -> bool:
    """Acquire early machine-wide GPU lock BEFORE `PreTrainedModel.from_pretrained(..., device_map=cuda)` loads weights."""
    global _PRETRAINED_LOCK_GUARD_WRAPPED
    cls = getattr(mod, "PreTrainedModel", None)
    if cls is None:
        return False
    raw_attr = cls.__dict__.get("from_pretrained")
    if raw_attr is None:
        return False
    orig_fn = raw_attr.__func__ if isinstance(raw_attr, classmethod) else raw_attr
    if getattr(orig_fn, "_celeris_gpu_lock_guarded", False):
        _PRETRAINED_LOCK_GUARD_WRAPPED = True
        return True

    @functools.wraps(orig_fn)
    def _guarded_from_pretrained(cls_arg: Any, *args: Any, **kwargs: Any) -> Any:
        target_gpu = _extract_cuda_target_from_device_map(kwargs.get("device_map"))
        acquired_key: str | None = None
        if target_gpu is not None:
            try:
                import torch as _t  # type: ignore[import-not-found]

                if _t.cuda.is_available():
                    from celeris.gpu_lock import acquire_early_gpu_lock

                    lbl = str(args[0]) if args else str(kwargs.get("pretrained_model_name_or_path", ""))
                    k, is_new = acquire_early_gpu_lock(
                        target_gpu,
                        owner="celeris.from_pretrained",
                        label=lbl[:80],
                    )
                    if is_new:
                        acquired_key = k
            except Exception as exc:
                from celeris.gpu_lock import GPUExclusiveLockTimeoutError

                if isinstance(exc, GPUExclusiveLockTimeoutError):
                    raise
        try:
            return orig_fn(cls_arg, *args, **kwargs)
        except BaseException:
            if acquired_key is not None:
                try:
                    from celeris.gpu_lock import release_unclaimed_early_gpu_lock

                    release_unclaimed_early_gpu_lock(acquired_key)
                except Exception:
                    pass
            raise

    setattr(_guarded_from_pretrained, "_celeris_gpu_lock_guarded", True)
    setattr(_guarded_from_pretrained, "_celeris_orig_from_pretrained", orig_fn)
    cls.from_pretrained = classmethod(_guarded_from_pretrained)
    _PRETRAINED_LOCK_GUARD_WRAPPED = True
    return True


_GUARD_TARGETS = {
    "transformers.generation.utils": _wrap_generation_mixin_module,
    "transformers.tokenization_utils_base": _wrap_tokenizer_chat_template_module,
    "transformers.processing_utils": _wrap_processor_chat_template_module,
    "transformers.modeling_utils": _wrap_pretrained_model_module,
}


class _PostImportStrictLoader:
    """Wraps a real module loader so HF strict guards attach immediately after module exec."""

    def __init__(self, wrapped: Any, hook_fn: Any) -> None:
        self._wrapped = wrapped
        self._hook_fn = hook_fn

    def create_module(self, spec: Any) -> Any:
        if hasattr(self._wrapped, "create_module"):
            return self._wrapped.create_module(spec)
        return None

    def exec_module(self, module: Any) -> None:
        self._wrapped.exec_module(module)
        self._hook_fn(module)


class _TransformersStrictGuardFinder:
    """Zero-overhead O(1) `sys.meta_path` hook guarding HF `generate` & `apply_chat_template` on import."""

    def __init__(self) -> None:
        self._in_find: set[str] = set()

    def find_spec(self, fullname: str, path: Any, target: Any = None) -> Any:
        hook_fn = _GUARD_TARGETS.get(fullname)
        if hook_fn is None or fullname in self._in_find:
            return None
        self._in_find.add(fullname)
        try:
            for finder in list(sys.meta_path):
                if finder is self or not hasattr(finder, "find_spec"):
                    continue
                spec = finder.find_spec(fullname, path, target)
                if spec is not None and spec.loader is not None:
                    spec.loader = _PostImportStrictLoader(spec.loader, hook_fn)
                    return spec
            return None
        finally:
            self._in_find.discard(fullname)


def install_strict_guards() -> None:
    """Enforce zero-bypass HF `model.generate()` and fail-fast `apply_chat_template` kwarg guards."""
    global _FINDER_INSTALLED
    if (
        _FINDER_INSTALLED
        and (_GUARD_WRAPPED or "transformers.generation.utils" not in sys.modules)
        and (_TOK_CHAT_GUARD_WRAPPED or "transformers.tokenization_utils_base" not in sys.modules)
        and (_PROC_CHAT_GUARD_WRAPPED or "transformers.processing_utils" not in sys.modules)
        and (_PRETRAINED_LOCK_GUARD_WRAPPED or "transformers.modeling_utils" not in sys.modules)
    ):
        return
    with _PATCH_LOCK:
        for mod_name, hook_fn in _GUARD_TARGETS.items():
            mod = sys.modules.get(mod_name)
            if mod is not None:
                hook_fn(mod)
        if not _FINDER_INSTALLED:
            sys.meta_path.insert(0, _TransformersStrictGuardFinder())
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
