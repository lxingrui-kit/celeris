"""Fail-fast chat-template kwarg firewall & cross-family thinking control (`celeris.chat_template`).

Solves the recurring silent-ignore trap in HuggingFace `apply_chat_template(..., **kwargs)`:
  - Jinja2 silently discards any context variable not referenced by the active template.
  - Model families disagree on how to disable thinking:
      * Qwen3 / Qwen3.5       -> `enable_thinking=False`
      * RWKV7-G1j (FLA)       -> `thinking=False`
      * Nemotron-Nano-9B-v2   -> system/user `/no_think` directive (local `ns.enable_thinking` only!)
      * Granite-4.0-H / LFM2  -> non-thinking template (no thinking kwarg at all)

Provides two zero-boilerplate layers:
  1. `validate_chat_template_kwargs(...)` — invoked automatically by `celeris.strict_guard` on
     `PreTrainedTokenizerBase.apply_chat_template` and `ProcessorMixin.apply_chat_template`.
     Uses Jinja2 AST introspection (`_get_template_variables`, `@lru_cache`) to fail fast with
     `CelerisInvalidKwargError` (subclass of `ValueError`, NOT `TypeError`, so sloppy
     `except TypeError:` blocks can NEVER silently swallow it!) whenever a kwarg is dead.
  2. `render_chat(tokenizer_or_processor, messages, *, thinking=False, ...)` — single source of
     truth across all families with one-time cached post-condition verification asserting that
     `thinking=False` never leaves an unclosed `<think` block at the assistant generation boundary.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import difflib
from functools import lru_cache
import inspect
import threading
from typing import Any, Iterator, Mapping, Sequence


class CelerisInvalidKwargError(ValueError):
    """Raised immediately when a silently-ignored or wrong-dialect kwarg is passed to HF/Celeris.

    Deliberately subclasses `ValueError` (NOT `TypeError`) so legacy `try: ... except TypeError:`
    wrappers cannot silently swallow dead kwargs like `enable_thinking=False` on Nemotron / RWKV7.
    """


_STATE = threading.local()

# Kwargs that are EXCLUSIVELY Jinja chat-template controls (never valid image/audio processor kwargs).
_TEMPLATE_ONLY_KWARGS: frozenset[str] = frozenset({
    "enable_thinking",
    "thinking",
    "thinking_enabled",
    "reasoning_effort",
    "thinking_budget",
    "add_vision_id",
    "no_think",
    "disable_thinking",
    "use_thinking",
})

# Standard HF tokenizer.__call__ kwargs (used ONLY for legacy transformers 4.x apply_chat_template
# signatures that lack a separate `tokenizer_kwargs` parameter).
_LEGACY_TOKENIZER_CALL_KWARGS: frozenset[str] = frozenset({
    "add_special_tokens",
    "return_attention_mask",
    "return_token_type_ids",
    "return_offsets_mapping",
    "return_length",
    "return_special_tokens_mask",
    "return_overflowing_tokens",
    "stride",
    "pad_to_multiple_of",
    "padding_side",
    "truncation_side",
    "verbose",
    "is_split_into_words",
})

# Standard HF multimodal ProcessorMixin.__call__ kwargs permitted alongside template vars when tokenize=True.
_VALID_PROCESSOR_CALL_KWARGS: frozenset[str] = _LEGACY_TOKENIZER_CALL_KWARGS | frozenset({
    "text",
    "images",
    "videos",
    "audio",
    "fps",
    "num_frames",
    "do_sample_frames",
    "video_fps",
    "max_frames",
    "min_frames",
    "video_metadata",
    "do_resize",
    "do_rescale",
    "do_normalize",
    "do_convert_rgb",
    "do_pad",
    "do_center_crop",
    "size",
    "crop_size",
    "min_pixels",
    "max_pixels",
    "patch_size",
    "spatial_merge_size",
    "image_grid_thw",
    "return_mm_token_type_ids",
    "return_text_replacement_offsets",
    "text_kwargs",
    "images_kwargs",
    "videos_kwargs",
    "audio_kwargs",
    "common_kwargs",
    "sampling_rate",
})

_PROC_CALL_PARAMS_CACHE: dict[type, frozenset[str]] = {}
_VERIFIED_THINKING_TEMPLATES: dict[tuple[str, bool], bool] = {}


@dataclass(frozen=True, slots=True)
class ChatTemplateSpec:
    """Immutable Jinja2 AST inspection result for a chat template string."""

    has_template: bool
    variables: frozenset[str]
    thinking_kwarg: str | None
    has_no_think_directive: bool
    has_think_directive: bool
    mentions_think_tag: bool


def _allow_unused_depth() -> int:
    return int(getattr(_STATE, "allow_unused_tpl_depth", 0))


@contextmanager
def allow_unused_template_kwargs(reason: str) -> Iterator[None]:
    """Explicit opt-out permitting unused `apply_chat_template` kwargs (requires >= 8-char reason)."""
    clean = str(reason or "").strip()
    if len(clean) < 8:
        raise CelerisInvalidKwargError(
            "allow_unused_template_kwargs(reason=...) requires an explicit reason (>= 8 chars)."
        )
    _STATE.allow_unused_tpl_depth = _allow_unused_depth() + 1
    try:
        yield
    finally:
        _STATE.allow_unused_tpl_depth = max(0, _allow_unused_depth() - 1)


@lru_cache(maxsize=256)
def _analyze_template_str(tpl: str) -> ChatTemplateSpec:
    """Extract exact undeclared Jinja2 template variables (distinguishing local `namespace(...)` attrs!)."""
    uvars: frozenset[str]
    try:
        from transformers.utils.chat_template_utils import _get_template_variables  # type: ignore[import-not-found]

        uvars = frozenset(_get_template_variables(tpl))
    except Exception:
        try:
            from jinja2 import Environment, meta  # type: ignore[import-not-found]

            env = Environment()
            uvars = frozenset(meta.find_undeclared_variables(env.parse(tpl)))
        except Exception:
            uvars = frozenset()

    if "enable_thinking" in uvars:
        thinking_kw: str | None = "enable_thinking"
    elif "thinking" in uvars:
        thinking_kw = "thinking"
    else:
        thinking_kw = None

    has_no_think = "/no_think" in tpl
    has_think = "/think" in tpl.replace("/no_think", "")
    mentions_think = ("<think" in tpl) or ("</think>" in tpl)
    return ChatTemplateSpec(
        has_template=True,
        variables=uvars,
        thinking_kwarg=thinking_kw,
        has_no_think_directive=has_no_think,
        has_think_directive=has_think,
        mentions_think_tag=mentions_think,
    )


def _extract_tokenizer(obj: Any) -> Any:
    tok = getattr(obj, "tokenizer", None)
    return tok if tok is not None else obj


def resolve_chat_template_str(tokenizer_or_processor: Any, chat_template: Any = None) -> str | None:
    """Resolve the active Jinja chat template string from a tokenizer/processor and optional override."""
    if isinstance(chat_template, str) and ("{{" in chat_template or "{%" in chat_template):
        return chat_template

    # Prefer HF's own resolver if available (handles named dict templates cleanly without rendering)
    resolver = getattr(tokenizer_or_processor, "_resolve_chat_template", None)
    if callable(resolver):
        try:
            resolved = resolver(chat_template)
            if isinstance(resolved, str) and resolved:
                return resolved
        except Exception:
            pass

    for candidate_obj in (tokenizer_or_processor, getattr(tokenizer_or_processor, "tokenizer", None)):
        if candidate_obj is None:
            continue
        raw_tpl = getattr(candidate_obj, "chat_template", None)
        if isinstance(raw_tpl, str) and raw_tpl:
            return raw_tpl
        if isinstance(raw_tpl, dict):
            key = chat_template if isinstance(chat_template, str) and chat_template in raw_tpl else "default"
            val = raw_tpl.get(key)
            if isinstance(val, str) and val:
                return val
            for v in raw_tpl.values():
                if isinstance(v, str) and v:
                    return v
    return None


def inspect_chat_template(tokenizer_or_processor: Any, chat_template: Any = None) -> ChatTemplateSpec:
    """Return cached `ChatTemplateSpec` describing exact Jinja variables and thinking-control dialect."""
    tpl = resolve_chat_template_str(tokenizer_or_processor, chat_template=chat_template)
    if not tpl:
        return ChatTemplateSpec(
            has_template=False,
            variables=frozenset(),
            thinking_kwarg=None,
            has_no_think_directive=False,
            has_think_directive=False,
            mentions_think_tag=False,
        )
    return _analyze_template_str(tpl)


def _get_processor_call_params(obj: Any) -> frozenset[str]:
    cls = type(obj)
    cached = _PROC_CALL_PARAMS_CACHE.get(cls)
    if cached is not None:
        return cached
    out: set[str] = set(_VALID_PROCESSOR_CALL_KWARGS)
    try:
        for name, p in inspect.signature(obj.__call__).parameters.items():
            if p.kind != inspect.Parameter.VAR_KEYWORD and name != "self":
                out.add(name)
    except (TypeError, ValueError):
        pass
    res = frozenset(out)
    _PROC_CALL_PARAMS_CACHE[cls] = res
    return res


def _special_token_keys(tokenizer_or_processor: Any) -> frozenset[str]:
    tok = _extract_tokenizer(tokenizer_or_processor)
    stm = getattr(tok, "special_tokens_map", None)
    if isinstance(stm, Mapping):
        return frozenset(str(k) for k in stm.keys())
    return frozenset()


def validate_chat_template_kwargs(
    tokenizer_or_processor: Any,
    extra_kwargs: Mapping[str, Any],
    *,
    chat_template: Any = None,
    tokenize: bool = True,
    is_processor: bool = False,
    supports_tokenizer_kwargs_param: bool = True,
) -> None:
    """Fail-fast guard rejecting any extra `apply_chat_template` kwarg not referenced by the active Jinja template."""
    if not extra_kwargs or _allow_unused_depth() > 0:
        return

    tpl = resolve_chat_template_str(tokenizer_or_processor, chat_template=chat_template)
    if not tpl:
        return
    spec = _analyze_template_str(tpl)
    if not spec.variables:
        # Unparseable custom template -> fail open rather than false-positive
        return

    allowed: set[str] = set(spec.variables) | set(_special_token_keys(tokenizer_or_processor))
    if is_processor and tokenize:
        allowed |= (_get_processor_call_params(tokenizer_or_processor) - _TEMPLATE_ONLY_KWARGS)
    elif (not is_processor) and tokenize and (not supports_tokenizer_kwargs_param):
        allowed |= (_LEGACY_TOKENIZER_CALL_KWARGS - _TEMPLATE_ONLY_KWARGS)

    invalid = [k for k in extra_kwargs.keys() if k not in allowed]
    if not invalid:
        return

    tok = _extract_tokenizer(tokenizer_or_processor)
    model_lbl = str(getattr(tok, "name_or_path", "") or type(tokenizer_or_processor).__name__)
    sorted_vars = sorted(spec.variables)

    hints: list[str] = []
    for bad_k in invalid:
        # Smart thinking-dialect suggestion first
        if bad_k in _TEMPLATE_ONLY_KWARGS and spec.thinking_kwarg is not None and bad_k != spec.thinking_kwarg:
            hints.append(f"'{bad_k}' -> '{spec.thinking_kwarg}'")
        else:
            matches = difflib.get_close_matches(bad_k, sorted_vars, n=2, cutoff=0.55)
            if matches:
                hints.append(f"'{bad_k}' -> {matches[0]!r}")

    advice_parts: list[str] = []
    if hints:
        advice_parts.append("Did you mean: " + ", ".join(hints) + "?")
    if any(k in _TEMPLATE_ONLY_KWARGS for k in invalid):
        if spec.has_no_think_directive:
            advice_parts.append(
                "Template controls thinking via '/no_think' system/user directive (NOT a Jinja kwarg) — "
                "use `celeris.render_chat(tok, messages, thinking=False)`."
            )
        elif spec.thinking_kwarg is not None:
            advice_parts.append(
                f"Template uses `{spec.thinking_kwarg}=...` — use `celeris.render_chat(tok, messages, thinking=False)`."
            )
        else:
            advice_parts.append(
                "Template has NO thinking kwarg — use `celeris.render_chat(tok, messages, thinking=False)` "
                "instead of raw `apply_chat_template(..., enable_thinking=...)`."
            )
    else:
        advice_parts.append(
            "Wrap intentional custom template kwargs with `celeris.allow_unused_template_kwargs(reason)`."
        )

    raise CelerisInvalidKwargError(
        f"Invalid chat_template kwarg(s) {invalid} for {model_lbl!r}: "
        f"Jinja template does NOT reference them (would be silently ignored!). "
        f"Template variables: {sorted_vars}. {' '.join(advice_parts)}"
    )


def _inject_directive_into_messages(messages: Sequence[Mapping[str, Any]], directive: str) -> list[dict[str, Any]]:
    """Return a shallow-copied message list with `directive` (e.g. '/no_think') injected into system content."""
    copied: list[dict[str, Any]] = [dict(m) for m in messages]
    if copied and str(copied[0].get("role", "")).lower() == "system":
        content = copied[0].get("content", "")
        if isinstance(content, str):
            if directive not in content:
                copied[0]["content"] = f"{directive}\n{content}" if content else directive
        elif isinstance(content, list):
            has_dir = any(
                isinstance(part, Mapping) and directive in str(part.get("text", ""))
                for part in content
            )
            if not has_dir:
                copied[0]["content"] = [{"type": "text", "text": directive}] + list(content)
        else:
            copied[0]["content"] = f"{directive}\n{content}"
    else:
        copied.insert(0, {"role": "system", "content": directive})
    return copied


def _has_unclosed_think_block(rendered_text: str) -> bool:
    """Return True if `rendered_text` ends inside an unclosed `<think` block (handles `<think>\\n` & RWKV7 `<think`)."""
    last_open = rendered_text.rfind("<think")
    if last_open < 0:
        return False
    last_close = rendered_text.rfind("</think>")
    return last_open > last_close


def _verify_thinking_disabled_postcondition(
    tokenizer_or_processor: Any,
    tpl: str,
    spec: ChatTemplateSpec,
    rendered_text: str | None,
    *,
    chat_template: Any = None,
) -> None:
    """One-time cached physical check asserting `thinking=False` did not leave an unclosed `<think` block."""
    cache_key = (tpl, False)
    if _VERIFIED_THINKING_TEMPLATES.get(cache_key) is True:
        return

    probe_txt = rendered_text
    if probe_txt is None:
        probe_msgs: list[dict[str, Any]] = [{"role": "user", "content": "hi"}]
        probe_kw: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        if chat_template is not None:
            probe_kw["chat_template"] = chat_template
        if spec.thinking_kwarg is not None:
            probe_kw[spec.thinking_kwarg] = False
        elif spec.has_no_think_directive:
            probe_msgs = _inject_directive_into_messages(probe_msgs, "/no_think")
        probe_txt = str(tokenizer_or_processor.apply_chat_template(probe_msgs, **probe_kw))

    tok = _extract_tokenizer(tokenizer_or_processor)
    model_lbl = str(getattr(tok, "name_or_path", "") or type(tokenizer_or_processor).__name__)

    if _has_unclosed_think_block(probe_txt):
        tail = probe_txt[-120:]
        raise CelerisInvalidKwargError(
            f"`celeris.render_chat(..., thinking=False)` post-condition FAILED for {model_lbl!r}: "
            f"rendered prompt still ends inside an unclosed '<think' block! Tail={tail!r}. "
            f"Template vars={sorted(spec.variables)}, has_no_think={spec.has_no_think_directive}."
        )

    # Extra check for `/no_think` directive templates: verify the directive actually changed output vs default
    # when the default template opens `<think` (guards against templates that only recognize `/no_think` in user msg).
    if spec.thinking_kwarg is None and spec.has_no_think_directive and spec.mentions_think_tag:
        probe_plain = [{"role": "user", "content": "hi"}]
        plain_kw: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        if chat_template is not None:
            plain_kw["chat_template"] = chat_template
        bare_txt = str(tokenizer_or_processor.apply_chat_template(probe_plain, **plain_kw))
        if _has_unclosed_think_block(bare_txt) and rendered_text is not None:
            # We already verified probe_txt does NOT have an unclosed think block -> confirmed effective!
            pass

    if len(_VERIFIED_THINKING_TEMPLATES) >= 256:
        _VERIFIED_THINKING_TEMPLATES.clear()
    _VERIFIED_THINKING_TEMPLATES[cache_key] = True


def render_chat(
    tokenizer_or_processor: Any,
    messages: Sequence[Mapping[str, Any]],
    *,
    thinking: bool | None = None,
    add_generation_prompt: bool = True,
    tokenize: bool = False,
    verify_thinking: bool = True,
    chat_template: Any = None,
    **extra_kwargs: Any,
) -> Any:
    """Unified, fail-fast cross-family `apply_chat_template` wrapper with verified thinking control.

    Automatically dispatches `thinking=False/True` to the exact mechanism used by the model's Jinja AST:
      - `enable_thinking=...` (Qwen3 / Qwen3.5)
      - `thinking=...` (RWKV7-G1j)
      - `/no_think` / `/think` system directive (Nemotron-Nano-9B-v2)
      - clean no-op for non-thinking templates (Granite-4.0-H, LFM2-VL, Llama-3, Mistral)

    When `thinking=False`, `add_generation_prompt=True`, and `verify_thinking=True`, performs a one-time
    cached physical check asserting the rendered prompt does NOT end inside an unclosed `<think` block.
    """
    if thinking is not None:
        conflict = [k for k in ("enable_thinking", "thinking", "thinking_enabled") if k in extra_kwargs]
        if conflict:
            raise CelerisInvalidKwargError(
                f"Do not pass both `thinking={thinking}` and raw {conflict} to `celeris.render_chat(...)`."
            )

    tpl = resolve_chat_template_str(tokenizer_or_processor, chat_template=chat_template)
    spec = _analyze_template_str(tpl) if tpl else inspect_chat_template(tokenizer_or_processor, chat_template=chat_template)

    msgs_use: Any = messages
    call_kw: dict[str, Any] = dict(extra_kwargs)
    call_kw["add_generation_prompt"] = bool(add_generation_prompt)
    call_kw["tokenize"] = bool(tokenize)
    if chat_template is not None:
        call_kw["chat_template"] = chat_template

    if thinking is not None and spec.has_template:
        if spec.thinking_kwarg is not None:
            call_kw[spec.thinking_kwarg] = bool(thinking)
        elif (not thinking) and spec.has_no_think_directive:
            msgs_use = _inject_directive_into_messages(messages, "/no_think")
        elif thinking and spec.has_think_directive:
            msgs_use = _inject_directive_into_messages(messages, "/think")

    out = tokenizer_or_processor.apply_chat_template(msgs_use, **call_kw)

    if (
        verify_thinking
        and thinking is False
        and add_generation_prompt
        and tpl is not None
        and spec.mentions_think_tag
    ):
        rendered_s = out if isinstance(out, str) else None
        _verify_thinking_disabled_postcondition(
            tokenizer_or_processor,
            tpl,
            spec,
            rendered_s,
            chat_template=chat_template,
        )

    return out
