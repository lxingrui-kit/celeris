"""Model adapter protocol abstracting CausalLM vs. VLM (M-RoPE 3D positions & nested language_model).

Allows `ContinuousBatchDecoder`, `StepExecutor`, `ChunkedPrefillRunner`, and `PromptLookupSpeculator`
to serve both standard text LLMs (`Llama`, `Qwen2/3`, `DeepSeek`, `Mistral`, `Gemma2/3`), hybrid
linear/SSM models (`Qwen3.5`, `OLMo-Hybrid`, `Granite-4.0-h`, `Bamba`, `Jamba`, `Mamba2`), and
multimodal VLMs (`Qwen2-VL`, `Qwen2.5-VL`, `Qwen3-VL`) with zero `if is_vlm:` branching inside
the core decode engine.
"""
from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import sys
from typing import Any, Protocol, runtime_checkable

from celeris.kv_utils import get_attn_dims, is_mla_model, unwrap_inner_and_layers
from celeris.strict_guard import CelerisBypassError, celeris_engine_scope, in_celeris_engine, install_strict_guards


# ---------------------------------------------------------------------------
# PyTorch SDPA fallback shim for `fla.layers.attn` when `flash_attn` is absent
# ---------------------------------------------------------------------------


def _sdpa_flash_attn_func(
    q: Any,
    k: Any,
    v: Any,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
    **kwargs: Any,
) -> Any:
    """Exact PyTorch `F.scaled_dot_product_attention` drop-in matching `flash_attn.flash_attn_func`.

    Handles `[B, T, H, D]` layout, GQA (`enable_gqa=True`), FlashAttention bottom-right causal
    alignment when `T_q != T_k` (decode & chunked continuation), and optional `window_size`.
    """
    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    _ = kwargs
    qt = q.transpose(1, 2)
    kt = k.transpose(1, 2)
    vt = v.transpose(1, 2)
    tq = int(qt.shape[2])
    tk = int(kt.shape[2])
    hq = int(qt.shape[1])
    hk = int(kt.shape[1])
    w_left, w_right = (-1, -1) if window_size is None else (int(window_size[0]), int(window_size[1]))

    attn_mask: Any | None = None
    is_causal_sdpa = False
    if tq == 1:
        # Bottom-right causal alignment for decode: single query attends to all keys within window.
        if w_left >= 0 and tk > (w_left + 1):
            kt = kt[:, :, -(w_left + 1) :, :]
            vt = vt[:, :, -(w_left + 1) :, :]
    elif causal and tq == tk and w_left < 0 and w_right < 0:
        is_causal_sdpa = True
    elif causal or w_left >= 0 or w_right >= 0:
        q_pos = torch.arange(tk - tq, tk, device=q.device)[:, None]
        k_pos = torch.arange(tk, device=q.device)[None, :]
        mask = torch.ones((tq, tk), dtype=torch.bool, device=q.device)
        if causal:
            mask = mask & (k_pos <= q_pos)
        if w_left >= 0:
            mask = mask & (k_pos >= (q_pos - w_left))
        if w_right >= 0:
            mask = mask & (k_pos <= (q_pos + w_right))
        attn_mask = mask

    gqa = hq != hk
    if gqa:
        from celeris.introspect import sdpa_gqa_needs_repeat_kv

        if sdpa_gqa_needs_repeat_kv(int(qt.shape[-1])):
            g = hq // hk
            kt = kt.repeat_interleave(g, dim=1)
            vt = vt.repeat_interleave(g, dim=1)
        else:
            try:
                out = F.scaled_dot_product_attention(
                    qt,
                    kt,
                    vt,
                    attn_mask=attn_mask,
                    dropout_p=float(dropout_p),
                    is_causal=is_causal_sdpa,
                    scale=softmax_scale,
                    enable_gqa=True,
                )
                return out.transpose(1, 2).contiguous()
            except TypeError:
                g = hq // hk
                kt = kt.repeat_interleave(g, dim=1)
                vt = vt.repeat_interleave(g, dim=1)

    out = F.scaled_dot_product_attention(
        qt,
        kt,
        vt,
        attn_mask=attn_mask,
        dropout_p=float(dropout_p),
        is_causal=is_causal_sdpa,
        scale=softmax_scale,
    )
    return out.transpose(1, 2).contiguous()


def _sdpa_flash_attn_varlen_func(
    q: Any,
    k: Any,
    v: Any,
    cu_seqlens_q: Any,
    cu_seqlens_k: Any,
    max_seqlen_q: int,
    max_seqlen_k: int,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
    **kwargs: Any,
) -> Any:
    """Exact PyTorch SDPA drop-in matching `flash_attn.flash_attn_varlen_func` (`[total, H, D]`)."""
    import torch  # type: ignore[import-not-found]

    _ = (max_seqlen_q, max_seqlen_k, kwargs)
    cu_q = cu_seqlens_q.tolist() if hasattr(cu_seqlens_q, "tolist") else [int(x) for x in cu_seqlens_q]
    cu_k = cu_seqlens_k.tolist() if hasattr(cu_seqlens_k, "tolist") else [int(x) for x in cu_seqlens_k]
    out = torch.empty_like(q)
    n_seq = min(len(cu_q), len(cu_k)) - 1
    for i in range(n_seq):
        qs, qe = int(cu_q[i]), int(cu_q[i + 1])
        ks, ke = int(cu_k[i]), int(cu_k[i + 1])
        if qe <= qs:
            continue
        if ke <= ks:
            out[qs:qe].zero_()
            continue
        o_i = _sdpa_flash_attn_func(
            q[qs:qe].unsqueeze(0),
            k[ks:ke].unsqueeze(0),
            v[ks:ke].unsqueeze(0),
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
        )
        out[qs:qe] = o_i.squeeze(0)
    return out


_FLA_SDPA_TARGET_MODULES = ("fla.layers.attn", "fla.layers.bitattn")


def _patch_fla_attn_module(mod: Any) -> bool:
    if mod is None:
        return False
    if getattr(mod, "flash_attn_func", None) is None:
        mod.flash_attn_func = _sdpa_flash_attn_func
        mod.flash_attn_varlen_func = _sdpa_flash_attn_varlen_func
        mod._celeris_sdpa_fallback_installed = True
        return True
    return True


class _FLASDPAFallbackFinder(importlib.abc.MetaPathFinder):
    """Zero-overhead post-import hook patching `fla.layers.attn` ONLY when imported without `flash_attn`."""

    def __init__(self) -> None:
        self._in_find = False

    def find_spec(self, fullname: str, path: Any, target: Any = None) -> Any:
        if self._in_find or fullname not in _FLA_SDPA_TARGET_MODULES:
            return None
        self._in_find = True
        try:
            for finder in sys.meta_path:
                if finder is self:
                    continue
                find_spec = getattr(finder, "find_spec", None)
                if not callable(find_spec):
                    continue
                spec = find_spec(fullname, path, target)
                if spec is not None and spec.loader is not None and hasattr(spec.loader, "exec_module"):
                    orig_exec = spec.loader.exec_module

                    def _wrapped_exec(module: Any, _orig: Any = orig_exec) -> None:
                        _orig(module)
                        _patch_fla_attn_module(module)

                    spec.loader.exec_module = _wrapped_exec  # type: ignore[method-assign]
                    return spec
        finally:
            self._in_find = False
        return None


_FLA_SDPA_HOOK_INSTALLED = False


def _ensure_fla_sdpa_import_hook() -> None:
    """Register zero-cost lazy post-import hook so FLA hybrid models work without `flash_attn`."""
    global _FLA_SDPA_HOOK_INSTALLED
    for mod_name in _FLA_SDPA_TARGET_MODULES:
        loaded = sys.modules.get(mod_name)
        if loaded is not None:
            _patch_fla_attn_module(loaded)
    if _FLA_SDPA_HOOK_INSTALLED:
        return
    try:
        if importlib.util.find_spec("flash_attn") is not None:
            _FLA_SDPA_HOOK_INSTALLED = True
            return
        if importlib.util.find_spec("fla") is None:
            return
    except Exception:
        return
    if not any(isinstance(f, _FLASDPAFallbackFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _FLASDPAFallbackFinder())
    _FLA_SDPA_HOOK_INSTALLED = True


def install_fla_sdpa_fallback() -> bool:
    """Install PyTorch SDPA fallback on `fla.layers.attn` (and `bitattn`) when `flash_attn` is absent.

    Never overrides real `flash_attn` if installed. Returns True if FLA `Attention` is usable.
    """
    _ensure_fla_sdpa_import_hook()
    ok = False
    for mod_name in _FLA_SDPA_TARGET_MODULES:
        try:
            mod = sys.modules.get(mod_name)
            if mod is None:
                if importlib.util.find_spec(mod_name) is None:
                    continue
                mod = importlib.import_module(mod_name)
            if _patch_fla_attn_module(mod) and mod_name == "fla.layers.attn":
                ok = True
        except Exception:
            continue
    return ok


_ensure_fla_sdpa_import_hook()


_FORBIDDEN_BACKBONE_EXTRA_KWARGS: frozenset[str] = frozenset({
    "cache",
    "past_key_values",
    "cache_params",
    "past_key_value",
    "logits_to_keep",
    "num_logits_to_keep",
    "enable_thinking",
    "thinking",
})

_ALLOWED_BACKBONE_PASSTHROUGH_KWARGS: frozenset[str] = frozenset({
    "output_attentions",
    "output_hidden_states",
    "return_dict",
    "cu_seqlens",
    "visual_pos_masks",
    "deepstack_visual_embeds",
    "pixel_values",
    "pixel_attention_mask",
    "image_grid_thw",
    "video_grid_thw",
    "spatial_shapes",
    "mm_token_type_ids",
    "rope_deltas",
    "token_type_ids",
    "head_mask",
    "encoder_hidden_states",
    "encoder_attention_mask",
    "cross_attn_head_mask",
})


def _validate_backbone_extra_kwargs(
    extra_kwargs: dict[str, Any],
    *,
    explicit_params: frozenset[str],
    cache_kwarg: str,
    backbone_name: str,
) -> None:
    """Fail fast on wrong-dialect cache/LM-head/unknown kwargs that `backbone.forward(**kwargs)` would silently drop."""
    if not extra_kwargs:
        return
    import difflib

    from celeris.chat_template import CelerisInvalidKwargError

    bad_forbidden = [k for k in extra_kwargs if k in _FORBIDDEN_BACKBONE_EXTRA_KWARGS]
    if bad_forbidden:
        k0 = bad_forbidden[0]
        if k0 in ("logits_to_keep", "num_logits_to_keep"):
            hint = (
                "`forward_prefill()` runs the hidden-state backbone (not `ForCausalLM`), so `logits_to_keep` "
                "would be silently ignored! Project only the needed slice with `adapter.project_logits(h[:, -1:])`."
            )
        elif k0 in ("cache", "past_key_values", "cache_params", "past_key_value"):
            hint = (
                f"Pass `cache=` to `adapter.forward_prefill(...)` directly (auto-routed to `{cache_kwarg}=` "
                f"for {backbone_name})."
            )
        else:
            hint = "Chat template thinking controls belong in `celeris.render_chat(..., thinking=...)`, not model forward."
        raise CelerisInvalidKwargError(
            f"Invalid `forward_prefill()` kwarg(s) {bad_forbidden} for backbone {backbone_name!r}: {hint}"
        )

    if explicit_params:
        allowed = explicit_params | _ALLOWED_BACKBONE_PASSTHROUGH_KWARGS
        unknown = [k for k in extra_kwargs if k not in allowed]
        if unknown:
            sorted_exp = sorted(explicit_params)
            sugg = []
            for uk in unknown:
                m = difflib.get_close_matches(uk, sorted_exp, n=1, cutoff=0.6)
                if m:
                    sugg.append(f"'{uk}' -> {m[0]!r}")
            sugg_s = (" Did you mean: " + ", ".join(sugg) + "?") if sugg else ""
            raise CelerisInvalidKwargError(
                f"Unsupported `forward_prefill()` kwarg(s) {unknown} for backbone {backbone_name!r} "
                f"(would be silently dropped by `**kwargs`!).{sugg_s} Explicit params: {sorted_exp}."
            )


@runtime_checkable
class ModelAdapter(Protocol):
    """Protocol bridging arbitrary HF CausalLM/VLM architectures to `celeris`."""

    model: Any
    inner: Any
    layers: Any
    emb_layer: Any
    lm_head: Any
    n_layers: int
    n_q_heads: int
    n_kv_heads: int
    head_dim: int
    is_mrope: bool

    def make_decode_position_ids(
        self,
        cur_pos: Any,
        *,
        step_len: int = 1,
        rope_deltas: Any | None = None,
    ) -> Any:
        """Build `position_ids` for a `step_len`-token decode/verify forward.

        - Standard CausalLM: returns `[B, step_len]`.
        - M-RoPE VLM: returns `[3, B, step_len]` shifted by per-slot `rope_deltas`.
        """
        ...

    def extract_slot_rope_delta(self, slot: Any) -> int:
        """Extract scalar integer `rope_delta` carried by a `PrefilledSlot` (0 for standard LLMs)."""
        ...

    def project_logits(self, hidden_states: Any) -> Any:
        """Project `hidden_states` through `self.lm_head`, applying config scaling/softcapping."""
        ...

    @property
    def cache_kwarg(self) -> str:
        """Canonical forward keyword name for passing KV/recurrent cache (`'cache'` | `'past_key_values'` | `'cache_params'`)."""
        return self._cache_kwarg

    def cache_kwargs(self, cache: Any) -> dict[str, Any]:
        """Return `{self.cache_kwarg: cache}` so callers never trip over transformers v5 `cache=` vs FLA `past_key_values=`."""
        return {self._cache_kwarg: cache}

    def forward_prefill(
        self,
        *,
        input_ids: Any | None = None,
        inputs_embeds: Any | None = None,
        attention_mask: Any | None = None,
        position_ids: Any | None = None,
        cache: Any | None = None,
        past_key_values: Any | None = None,
        cache_position: Any | None = None,
        use_cache: bool = True,
        cu_seqlens: Any | None = None,
        **extra_kwargs: Any,
    ) -> tuple[Any, Any]:
        """Unified backbone prefill forward shielding callers from transformers v5 `cache=` vs FLA `past_key_values=`.

        Accepts either `cache=` or `past_key_values=` (and `input_ids=` or `inputs_embeds=`), routes
        the cache under `self.cache_kwarg` so FLA models never silently swallow `cache=` in `**kwargs`,
        omits unsupported `position_ids`/`cache_position` on pure-SSM/FLA backbones, and returns
        `(last_hidden_state, out_cache)`.
        """
        if inputs_embeds is None and input_ids is None:
            raise ValueError("forward_prefill requires `input_ids` or `inputs_embeds`")
        if cache is not None and past_key_values is not None and cache is not past_key_values:
            raise ValueError("Pass only one of `cache` or `past_key_values` to forward_prefill")
        if extra_kwargs:
            _validate_backbone_extra_kwargs(
                extra_kwargs,
                explicit_params=getattr(self, "_inner_explicit_params", frozenset()),
                cache_kwarg=self._cache_kwarg,
                backbone_name=type(self.inner).__name__,
            )
        eff_cache = cache if cache is not None else past_key_values
        kw: dict[str, Any] = dict(extra_kwargs)
        if inputs_embeds is not None:
            kw["inputs_embeds"] = inputs_embeds
        else:
            kw["input_ids"] = input_ids
        kw["use_cache"] = bool(use_cache)
        if eff_cache is not None or use_cache:
            kw[self._cache_kwarg] = eff_cache
        if self._accepts_attention_mask and attention_mask is not None:
            kw["attention_mask"] = attention_mask
        if self._accepts_position_ids and position_ids is not None:
            kw["position_ids"] = position_ids
        if self._accepts_cache_position and cache_position is not None:
            kw["cache_position"] = cache_position
        if cu_seqlens is not None:
            kw["cu_seqlens"] = cu_seqlens
        out = self.inner(**kw)
        h_out = out[0] if isinstance(out, tuple) else getattr(out, "last_hidden_state", out)
        out_cache = getattr(out, "past_key_values", None)
        if out_cache is None:
            out_cache = getattr(out, "cache_params", None)
        if out_cache is None and isinstance(out, tuple) and len(out) >= 2:
            out_cache = out[1]
        return h_out, out_cache

    def forward_decode(
        self,
        *,
        inputs_embeds: Any,
        position_ids: Any,
        past_key_values: Any,
        cache_position: Any,
        attention_mask: Any | None = None,
        cu_seqlens: Any | None = None,
    ) -> tuple[Any, Any]:
        """Run one decode/verify step through `self.inner`, returning `(last_hidden_state, past_key_values)`."""
        ...


_HYBRID_LAYER_TYPE_TOKENS = (
    "linear_attention",
    "mamba",
    "gated_delta",
    "deltanet",
    "recurrent",
    "ssm",
    "rwkv",
    "gla",
    "hgrn",
    "retnet",
    "kda",
    "comba",
    "mesa",
    "gsa",
    "abc",
    "rodimus",
    "lightnet",
)
_HYBRID_MODULE_CLASS_TOKENS = (
    "linearattn",
    "linearattention",
    "gateddeltanet",
    "deltanet",
    "mamba",
    "ssm",
    "shortconv",
    "rwkv",
    "gla",
    "gatedlinearattention",
    "kimidelta",
    "hgrn",
    "retnet",
    "multiscaleretention",
    "comba",
    "mesanet",
    "momattention",
    "abcattention",
    "gatedslotattention",
    "rodimus",
    "lightnet",
    "kalman",
    "raven",
)

# FLA softmax / sparse KV-cache attention layer classes (EVERY other `fla.layers.*` mixer is recurrent/SSM).
_FLA_KV_ATTN_CLASS_NAMES = frozenset({
    "Attention",
    "BitAttention",
    "ForgettingAttention",
    "NativeSparseAttention",
    "MoBA",
    "MLA",
    "MultiheadLatentAttention",
    "SlidingWindowAttention",
    "ParallelAttention",
    "SlidingWindowSharedKeyAttention",
    "MemoryAttention",
    "Parallax",
    "PaTHAttention",
    "StickBreakingAttention",
    "WallAttention",
    "DeltaFormerAttention",
    "YOCOCrossAttention",
})

# FLA recurrent classes that do not support packed `cu_seqlens` prefill or continuation.
_FLA_NO_CU_SEQLENS_PREFILL_CLASSES = frozenset({
    "Mamba",
    "Mamba2",
    "LogLinearMamba2",
    "MomAttention",
    "ABCAttention",
    "BasedLinearAttention",
    "ReBasedLinearAttention",
    "RWKV6Attention",
})
_FLA_NO_CU_SEQLENS_CONT_CLASSES = _FLA_NO_CU_SEQLENS_PREFILL_CLASSES | frozenset({"Mamba3"})
# FLA recurrent classes that raise `ValueError("cached decoding only supports a single new token per step")` for T > 1.
_FLA_NO_CHUNKED_CONT_CLASSES = frozenset({"Mamba", "Mamba2", "Mamba3", "LogLinearMamba2"})


def _is_fla_obj(obj: Any) -> bool:
    if obj is None:
        return False
    for cls in type(obj).__mro__:
        mod = str(getattr(cls, "__module__", "") or "")
        if mod.startswith("fla.") or cls.__name__ == "FLAPreTrainedModel":
            return True
    return False


def _get_fla_attention_spec(attn_cfg: Any, layer_idx: int) -> dict[str, Any] | None:
    """Resolve FLA `config.attn` (dict or `list[AttentionSpec]`) for `layer_idx`."""
    if attn_cfg is None:
        return None
    try:
        cfg_mod = sys.modules.get("fla.models.configuration_utils")
        if cfg_mod is not None and callable(getattr(cfg_mod, "get_attention_spec", None)):
            return cfg_mod.get_attention_spec(attn_cfg, layer_idx=layer_idx)
    except Exception:
        pass
    specs = [attn_cfg] if isinstance(attn_cfg, dict) else (attn_cfg if isinstance(attn_cfg, (list, tuple)) else [])
    for spec in specs:
        if isinstance(spec, dict) and layer_idx in (spec.get("layers") or ()):
            return spec
    return None


def _sub_is_mamba_ssm(sub: Any) -> bool:
    """Structurally detect Mamba1/2/3/SSM mixers without misclassifying GDN/KDA/Raven."""
    if sub is None:
        return False
    cls_low = type(sub).__name__.lower()
    if "mamba" in cls_low:
        return True
    if hasattr(sub, "ssm_state_size"):
        return True
    if hasattr(sub, "D") and (hasattr(sub, "A_log") or hasattr(sub, "dt_bias")):
        return True
    return False


def _sub_uses_rope_seqlen_offset(sub: Any) -> bool:
    if sub is None:
        return False
    if getattr(sub, "rotary", None) is not None:
        return True
    mods_fn = getattr(sub, "modules", None)
    if callable(mods_fn):
        for m in mods_fn():
            if m is sub:
                continue
            if "rotary" in type(m).__name__.lower():
                return True
    return False


def _sub_accepts_cu_seqlens(sub: Any) -> bool:
    import inspect

    if sub is None or not callable(getattr(sub, "forward", None)):
        return False
    try:
        params = inspect.signature(sub.forward).parameters
    except (TypeError, ValueError):
        return False
    return ("cu_seqlens" in params) or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def _raw_hybrid_layer_types(model: Any) -> list[str]:
    cfg = getattr(model, "config", None)
    if cfg is None:
        return []
    for c in (getattr(cfg, "text_config", None), cfg):
        if c is None:
            continue
        for attr in ("layer_types", "layers_block_type"):
            lt = getattr(c, attr, None)
            if isinstance(lt, (list, tuple)) and lt:
                return [str(x) for x in lt]
    return []


def _hybrid_layer_types(model: Any) -> list[str]:
    return [x.lower() for x in _raw_hybrid_layer_types(model)]


def _is_hybrid_attn_model(model: Any, layers: Any = None) -> bool:
    """Structurally detect hybrid/pure linear, recurrent, SSM, and FLA models."""
    lt = _hybrid_layer_types(model)
    if lt and any(any(tok in t for tok in _HYBRID_LAYER_TYPE_TOKENS) or t in ("hybrid", "conv") for t in lt):
        return True
    if layers is not None:
        for layer in layers:
            for attr in ("linear_attn", "mamba", "ssm", "mixer", "self_attn", "attn"):
                sub = getattr(layer, attr, None)
                if sub is None:
                    continue
                if attr in ("linear_attn", "mamba", "ssm"):
                    return True
                if _is_fla_obj(sub):
                    if type(sub).__name__ not in _FLA_KV_ATTN_CLASS_NAMES:
                        return True
                    continue
                cls_low = type(sub).__name__.lower()
                if any(tok in cls_low for tok in _HYBRID_MODULE_CLASS_TOKENS):
                    return True
    cfg = getattr(model, "config", None)
    for c in (getattr(cfg, "text_config", None), cfg):
        if c is None:
            continue
        mt = str(getattr(c, "model_type", "") or "").lower()
        if any(
            tok in mt
            for tok in (
                "mamba",
                "jamba",
                "zamba",
                "bamba",
                "samba",
                "falcon_h1",
                "rwkv",
                "deltanet",
                "delta_net",
                "qwen3_next",
                "qwen3_5",
                "olmo_hybrid",
                "granitemoehybrid",
                "lfm2",
                "kda",
                "comba",
                "mesa_net",
                "retnet",
                "hgrn",
                "rodimus",
                "gla",
                "gsa",
                "abc",
                "lightnet",
                "mom",
            )
        ):
            return True
    return False


def _config_candidates(model: Any) -> tuple[Any, ...]:
    cfg = getattr(model, "config", None)
    if cfg is None:
        return ()
    tc = getattr(cfg, "text_config", None)
    return (tc, cfg) if tc is not None else (cfg,)


def _is_inputs_embeds_none_guard(test: Any) -> bool:
    """Return True if an AST `if` test guards the `inputs_embeds is None` branch."""
    import ast

    if isinstance(test, ast.Compare) and len(test.ops) == 1 and len(test.comparators) == 1:
        op = test.ops[0]
        if isinstance(op, (ast.Is, ast.Eq)):
            a, b = test.left, test.comparators[0]
            if isinstance(a, ast.Name) and a.id == "inputs_embeds" and isinstance(b, ast.Constant) and b.value is None:
                return True
            if isinstance(b, ast.Name) and b.id == "inputs_embeds" and isinstance(a, ast.Constant) and a.value is None:
                return True
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        if isinstance(test.operand, ast.Name) and test.operand.id == "inputs_embeds":
            return True
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        return any(_is_inputs_embeds_none_guard(v) for v in test.values)
    return False


def _inner_scales_external_inputs_embeds(inner: Any) -> bool | None:
    """Detect via AST whether `inner.forward(inputs_embeds=...)` already multiplies `embedding_multiplier`.

    HuggingFace `transformers` models diverge here:
      - `FalconH1Model.forward` computes `self.embed_tokens(input_ids) * self.embedding_multiplier`
        INSIDE `if inputs_embeds is None:` -> returns `False` (caller passing `inputs_embeds` MUST scale).
      - `GraniteMoeHybridModel`, `GraniteModel`, `GraniteMoeModel`, `GraniteMoeSharedModel`,
        `GraniteSWAModel`, `HyperCLOVAXModel`, etc. compute `inputs_embeds = inputs_embeds * self.embedding_multiplier`
        OUTSIDE `if inputs_embeds is None:` -> returns `True` (caller MUST NOT wrap `emb_layer`, or
        embeddings get double-multiplied e.g. `12 * 12 = 144x`!).

    Returns `None` when source inspection is unavailable or inconclusive.
    """
    import ast
    import inspect
    import textwrap

    fwd = getattr(type(inner), "forward", None)
    if fwd is None:
        return None
    try:
        unwrapped = inspect.unwrap(fwd)
        src = textwrap.dedent(inspect.getsource(unwrapped))
        tree = ast.parse(src)
    except (OSError, TypeError, SyntaxError):
        return None

    flags = [False, False]  # [used_inside_none_branch, used_outside_none_branch]

    def _walk(node: ast.AST, inside_none: bool = False) -> None:
        if isinstance(node, ast.Attribute) and node.attr == "embedding_multiplier":
            flags[0 if inside_none else 1] = True
            return
        if isinstance(node, ast.If) and _is_inputs_embeds_none_guard(node.test):
            for ch in node.body:
                _walk(ch, True)
            for ch in node.orelse:
                _walk(ch, inside_none)
            return
        for ch in ast.iter_child_nodes(node):
            _walk(ch, inside_none)

    _walk(tree)
    in_none, out_none = flags[0], flags[1]
    if out_none:
        return True
    if in_none:
        return False
    return None


def _guard_fla_norm_dtype_mismatch(model: Any, inner: Any, layers: Sequence[Any]) -> int:
    """Fix FLA Mamba2Block BF16/FP32 mismatch (`RMSNorm(..., dtype=float32)` feeding BF16 `in_proj`/`lm_head`).

    Installs a zero-overhead, CUDA-Graph-safe dtype cast wrapper on `norm.forward` whenever a
    layer's `norm.weight` is float32 while the downstream linear projection (`mixer.in_proj` or
    `lm_head`) is `bfloat16`/`float16`.
    """
    try:
        import torch  # type: ignore[import-not-found]
    except Exception:
        return 0

    low_prec = (torch.bfloat16, torch.float16)
    patched = 0

    def _wrap_norm(norm_mod: Any, target_dt: Any) -> bool:
        if norm_mod is None or getattr(norm_mod, "_celeris_dtype_cast_target", None) == target_dt:
            return False
        w = getattr(norm_mod, "weight", None)
        if not (isinstance(w, torch.Tensor) and w.dtype == torch.float32):
            return False
        orig_fwd = norm_mod.forward

        def _cast_fwd(*args: Any, **kwargs: Any) -> Any:
            out = orig_fwd(*args, **kwargs)
            if isinstance(out, torch.Tensor) and out.dtype != target_dt:
                return out.to(dtype=target_dt)
            if isinstance(out, tuple) and out and isinstance(out[0], torch.Tensor) and out[0].dtype != target_dt:
                return (out[0].to(dtype=target_dt),) + out[1:]
            return out

        _cast_fwd._celeris_graph_safe = True  # type: ignore[attr-defined]
        norm_mod.forward = _cast_fwd
        norm_mod._celeris_dtype_cast_target = target_dt
        return True

    for layer in layers:
        norm_m = getattr(layer, "norm", None) or getattr(layer, "input_layernorm", None)
        mixer_m = getattr(layer, "mixer", None) or getattr(layer, "attn", None)
        proj_m = getattr(mixer_m, "in_proj", None) if mixer_m is not None else None
        pw = getattr(proj_m, "weight", None)
        if isinstance(pw, torch.Tensor) and pw.dtype in low_prec:
            if _wrap_norm(norm_m, pw.dtype):
                patched += 1

    lm_head = getattr(model, "lm_head", None)
    lm_w = getattr(lm_head, "weight", None)
    if isinstance(lm_w, torch.Tensor) and lm_w.dtype in low_prec:
        for attr in ("norm_f", "norm", "final_layernorm"):
            fnorm = getattr(inner, attr, None)
            if fnorm is not None and _wrap_norm(fnorm, lm_w.dtype):
                patched += 1
                break
    return patched


class _ScaledEmbeddingWrapper:
    """Thin callable proxy applying MuP `embedding_multiplier` (e.g. Falcon-H1) when passing `inputs_embeds`."""

    __slots__ = ("_emb", "_scale")

    def __init__(self, emb: Any, scale: float) -> None:
        self._emb = emb
        self._scale = float(scale)

    def __call__(self, input_ids: Any) -> Any:
        return self._emb(input_ids) * self._scale

    def __getattr__(self, name: str) -> Any:
        return getattr(self._emb, name)


class CausalLMAdapter:
    """Default `ModelAdapter` for standard 1D-RoPE CausalLM, MLA, hybrid linear-attn, and SSM models."""

    is_mrope: bool = False

    def __init__(self, model: Any) -> None:
        import inspect

        self.model = model
        self.inner, self.layers, raw_emb_layer, self.lm_head = unwrap_inner_and_layers(model)
        self._raw_emb_layer: Any = raw_emb_layer
        # Models with MuP `embedding_multiplier != 1.0` fall into two distinct HF `transformers` patterns:
        #   1) Falcon-H1: multiplies `embed_tokens(input_ids) * embedding_multiplier` ONLY inside
        #      `if inputs_embeds is None:` -> Celeris MUST wrap `emb_layer` when passing `inputs_embeds`.
        #   2) Granite / Granite-4.0-H (`GraniteMoeHybridModel`) / HyperCLOVAX: multiplies
        #      `inputs_embeds = inputs_embeds * embedding_multiplier` OUTSIDE `if inputs_embeds is None:`
        #      -> Celeris MUST NOT wrap `emb_layer` (otherwise `12 * 12 = 144x` explosion!).
        # Detect structurally from `type(self.inner).forward` AST (and verify/self-heal at engine init).
        emb_mult_raw = getattr(self.inner, "embedding_multiplier", None)
        self._inner_embedding_multiplier: float = (
            float(emb_mult_raw)
            if isinstance(emb_mult_raw, (int, float)) and float(emb_mult_raw) != 1.0
            else 1.0
        )
        self._inner_scales_external_embeds: bool = False
        if self._inner_embedding_multiplier != 1.0:
            detected_ext = _inner_scales_external_inputs_embeds(self.inner)
            if detected_ext is None:
                cls_low = type(self.inner).__name__.lower()
                mt_low = str(getattr(getattr(model, "config", None), "model_type", "") or "").lower()
                # Fail-safe default: only wrap when clearly Falcon-H1-style; `verify_embedding_multiplier_parity`
                # auto-calibrates unknown/compiled models against bare `model(input_ids=...)` at engine init.
                detected_ext = not ("falcon_h1" in mt_low or "falconh1" in cls_low)
            self._inner_scales_external_embeds = bool(detected_ext)
            if not self._inner_scales_external_embeds:
                self._embedding_multiplier: float = self._inner_embedding_multiplier
                self.emb_layer: Any = _ScaledEmbeddingWrapper(raw_emb_layer, self._embedding_multiplier)
            else:
                self._embedding_multiplier = 1.0
                self.emb_layer = raw_emb_layer
        else:
            self._embedding_multiplier = 1.0
            self.emb_layer = raw_emb_layer
        self._mup_emb_parity_checked: bool = False
        try:
            self.n_layers, self.n_q_heads, self.n_kv_heads, self.head_dim = get_attn_dims(model)
        except ValueError:
            self.n_layers = len(self.layers)
            self.n_q_heads = 0
            self.n_kv_heads = 0
            self.head_dim = 0

        # Cache post-projection logit transforms once (Granite `logits_scaling`, Gemma2/3 `final_logit_softcapping`,
        # Falcon-H1 `lm_head_multiplier`).
        self._logits_scaling: float = 1.0
        self._lm_head_multiplier: float = 1.0
        self._final_logit_softcapping: float | None = None
        lm_mult_inner = getattr(self.inner, "lm_head_multiplier", None)
        if isinstance(lm_mult_inner, (int, float)) and float(lm_mult_inner) != 1.0:
            self._lm_head_multiplier = float(lm_mult_inner)
        cfg_sliding_window: int | None = None
        for c in _config_candidates(model):
            ls = getattr(c, "logits_scaling", None)
            if self._logits_scaling == 1.0 and isinstance(ls, (int, float)) and float(ls) > 0.0 and float(ls) != 1.0:
                self._logits_scaling = float(ls)
            lmm = getattr(c, "lm_head_multiplier", None)
            if self._lm_head_multiplier == 1.0 and isinstance(lmm, (int, float)) and float(lmm) != 1.0:
                self._lm_head_multiplier = float(lmm)
            sc = getattr(c, "final_logit_softcapping", None)
            if self._final_logit_softcapping is None and isinstance(sc, (int, float)) and float(sc) > 0.0:
                self._final_logit_softcapping = float(sc)
            sw_c = getattr(c, "sliding_window", None)
            if cfg_sliding_window is None and isinstance(sw_c, int) and sw_c > 0:
                cfg_sliding_window = int(sw_c)

        self.is_mla: bool = is_mla_model(model)

        # Structurally detect FLA models (`fla.` namespace on model, inner, or any layer mixer, OR `FLAPreTrainedModel`).
        first_layer = self.layers[0] if len(self.layers) > 0 else None
        first_mixers = (
            tuple(
                sub
                for sub in (
                    getattr(first_layer, "attn", None),
                    getattr(first_layer, "mixer", None),
                    getattr(first_layer, "self_attn", None),
                )
                if sub is not None
            )
            if first_layer is not None
            else ()
        )
        self.is_fla_cache_model: bool = bool(
            _is_fla_obj(self.model)
            or _is_fla_obj(self.inner)
            or any(_is_fla_obj(sub) for sub in first_mixers)
        )
        if self.is_fla_cache_model:
            _ensure_fla_sdpa_import_hook()
            _guard_fla_norm_dtype_mismatch(self.model, self.inner, self.layers)

        fla_attn_cfg: Any = None
        for c in _config_candidates(model):
            ac = getattr(c, "attn", None)
            if ac is not None:
                fla_attn_cfg = ac
                break

        raw_lt = _raw_hybrid_layer_types(model)
        lt = [x.lower() for x in raw_lt]
        full_idx: list[int] = []
        rec_idx: list[int] = []
        has_parallel_hybrid = False
        sw_by_layer: dict[int, int] = {}
        layer_mixers: list[Any] = []
        rec_mixers: list[Any] = []
        full_mixers: list[Any] = []
        needs_mamba_ssm = False

        for idx_l, layer in enumerate(self.layers):
            lt_i = lt[idx_l] if idx_l < len(lt) else ""
            sa = getattr(layer, "self_attn", None)
            attn_sub = getattr(layer, "attn", None)
            mixer = getattr(layer, "mixer", None)
            lin_sub = getattr(layer, "linear_attn", None)
            mamba_sub = getattr(layer, "mamba", None)
            ssm_sub = getattr(layer, "ssm", None)

            primary_sub = attn_sub or mixer or sa or lin_sub or mamba_sub or ssm_sub
            for cand_sub in (sa, attn_sub, mixer, lin_sub, mamba_sub, ssm_sub):
                if cand_sub is not None:
                    layer_mixers.append(cand_sub)
                    if _sub_is_mamba_ssm(cand_sub):
                        needs_mamba_ssm = True
            if mamba_sub is not None or ssm_sub is not None:
                needs_mamba_ssm = True

            is_fla_layer = self.is_fla_cache_model or _is_fla_obj(primary_sub)
            if is_fla_layer:
                fla_sub = attn_sub or mixer or sa
                fla_cls = type(fla_sub).__name__ if fla_sub is not None else ""
                attn_spec = _get_fla_attention_spec(fla_attn_cfg, idx_l)
                # Check for parallel-hybrid FLA blocks (e.g., Rodimus with both recurrent mixer and SWA submodule)
                aux_kv_sub = None
                for attr_name in ("sw_attn", "sliding_window_attn", "cross_attn"):
                    cand = getattr(layer, attr_name, None)
                    if cand is not None and type(cand).__name__ in _FLA_KV_ATTN_CLASS_NAMES:
                        aux_kv_sub = cand
                        break

                if attn_spec is not None or (fla_sub is not None and fla_cls in _FLA_KV_ATTN_CLASS_NAMES):
                    full_idx.append(idx_l)
                    if fla_sub is not None:
                        full_mixers.append(fla_sub)
                    sw_l = (
                        attn_spec.get("window_size")
                        if isinstance(attn_spec, dict) and attn_spec.get("window_size") is not None
                        else getattr(fla_sub, "window_size", None)
                    )
                    if isinstance(sw_l, int) and sw_l > 0:
                        sw_by_layer[idx_l] = int(sw_l)
                elif fla_sub is not None and aux_kv_sub is not None:
                    has_parallel_hybrid = True
                    rec_idx.append(idx_l)
                    full_idx.append(idx_l)
                    rec_mixers.append(fla_sub)
                    full_mixers.append(aux_kv_sub)
                    sw_l = getattr(aux_kv_sub, "window_size", None)
                    if isinstance(sw_l, int) and sw_l > 0:
                        sw_by_layer[idx_l] = int(sw_l)
                elif fla_sub is not None:
                    # Every other `fla.layers.*` mixer is recurrent/SSM.
                    rec_idx.append(idx_l)
                    rec_mixers.append(fla_sub)
                else:
                    # Fallback for unusual FLA blocks using HF-style attr names
                    has_hf_rec = lin_sub is not None or mamba_sub is not None or ssm_sub is not None
                    if has_hf_rec:
                        rec_idx.append(idx_l)
                        rec_mixers.append(lin_sub or mamba_sub or ssm_sub)
            else:
                attn_cls = type(attn_sub).__name__.lower() if attn_sub is not None else ""
                attn_is_rec = bool(
                    attn_sub is not None and any(tok in attn_cls for tok in _HYBRID_MODULE_CLASS_TOKENS)
                )
                mixer_cls = type(mixer).__name__.lower() if mixer is not None else ""
                mixer_is_rec = bool(
                    mixer is not None and any(tok in mixer_cls for tok in _HYBRID_MODULE_CLASS_TOKENS)
                )
                has_rec_sub = bool(
                    lin_sub is not None
                    or mamba_sub is not None
                    or ssm_sub is not None
                    or mixer_is_rec
                    or attn_is_rec
                )
                is_parallel = (lt_i == "hybrid") or (sa is not None and has_rec_sub)
                if is_parallel:
                    has_parallel_hybrid = True
                    rec_idx.append(idx_l)
                    full_idx.append(idx_l)
                    rec_sub_p = lin_sub or mamba_sub or ssm_sub or (mixer if mixer_is_rec else attn_sub)
                    if rec_sub_p is not None:
                        rec_mixers.append(rec_sub_p)
                    if sa is not None:
                        full_mixers.append(sa)
                else:
                    is_rec = bool(
                        any(tok in lt_i for tok in _HYBRID_LAYER_TYPE_TOKENS)
                        or lt_i == "conv"
                        or has_rec_sub
                    )
                    if is_rec:
                        rec_idx.append(idx_l)
                        rec_sub_s = lin_sub or mamba_sub or ssm_sub or mixer or attn_sub
                        if rec_sub_s is not None:
                            rec_mixers.append(rec_sub_s)
                    elif (
                        sa is not None
                        or lt_i in ("attention", "full_attention", "sliding_attention")
                        or (mixer is not None and ("attn" in mixer_cls or "attention" in mixer_cls))
                        or (attn_sub is not None and not attn_is_rec)
                    ):
                        full_idx.append(idx_l)
                        full_sub_s = sa or (mixer if (mixer is not None and ("attn" in mixer_cls or "attention" in mixer_cls)) else attn_sub)
                        if full_sub_s is not None:
                            full_mixers.append(full_sub_s)

                # Cache per-layer sliding window for exact SWA paged attention clamping.
                sw_l = getattr(sa, "sliding_window", None) if sa is not None else None
                if sw_l is None and sa is not None:
                    if lt_i == "sliding_attention":
                        sw_l = cfg_sliding_window
                    elif (not lt) and cfg_sliding_window is not None:
                        sw_l = cfg_sliding_window
                if isinstance(sw_l, int) and sw_l > 0:
                    sw_by_layer[idx_l] = int(sw_l)

        self.full_attn_layer_indices: tuple[int, ...] = tuple(full_idx)
        self.recurrent_layer_indices: tuple[int, ...] = tuple(rec_idx)
        self.is_parallel_hybrid: bool = bool(has_parallel_hybrid)
        self.sliding_window_by_layer: dict[int, int] = sw_by_layer
        self.has_sliding_window: bool = bool(sw_by_layer)

        self.is_hybrid_attn: bool = (
            bool(self.recurrent_layer_indices)
            if self.is_fla_cache_model
            else (bool(self.recurrent_layer_indices) or _is_hybrid_attn_model(model, self.layers))
        )
        self.supports_paged_radix: bool = not (self.is_hybrid_attn or self.is_mla or self.is_fla_cache_model)

        # HF hybrid models (serial Qwen3.5/Granite/OLMo/Nemotron-H and parallel Falcon-H1) dispatch
        # FullAttn (`self_attn`, or `mixer` for Nemotron-H) through `ALL_ATTENTION_FUNCTIONS["celeris_paged"]`.
        def _full_attn_mod(layer_obj: Any) -> Any:
            sa_m = getattr(layer_obj, "self_attn", None)
            if sa_m is not None:
                return sa_m
            mx_m = getattr(layer_obj, "mixer", None)
            if mx_m is not None:
                mx_low = type(mx_m).__name__.lower()
                if "attn" in mx_low or "attention" in mx_low:
                    return mx_m
            return None

        full_attn_dispatchable = (
            (not (has_parallel_hybrid and self.is_fla_cache_model))
            and bool(self.full_attn_layer_indices)
            and all(
                getattr(_full_attn_mod(self.layers[i]), "config", None) is not None
                for i in self.full_attn_layer_indices
            )
        )
        self.supports_hybrid_paged: bool = bool(
            self.is_hybrid_attn
            and (not self.is_mla)
            and full_attn_dispatchable
            and len(self.recurrent_layer_indices) > 0
            and self.n_kv_heads > 0
            and self.head_dim > 0
        )
        self.supports_pure_recurrent_static: bool = bool(
            self.is_hybrid_attn
            and (not self.is_mla)
            and (not has_parallel_hybrid)
            and len(self.full_attn_layer_indices) == 0
            and len(self.recurrent_layer_indices) > 0
        )

        # Exact structural ModelTopology capabilities (zero model-name whitelists)
        try:
            import torch.nn as _nn  # type: ignore[import-not-found]

            mods_fn = getattr(self.inner, "modules", None)
            self.has_conv1d: bool = bool(
                callable(mods_fn) and any(isinstance(m, _nn.Conv1d) for m in mods_fn())
            )
        except Exception:
            self.has_conv1d = False

        if not needs_mamba_ssm:
            if any("mamba" in t or "ssm" in t for t in lt):
                needs_mamba_ssm = True
            else:
                for c in _config_candidates(model):
                    mt = str(getattr(c, "model_type", "") or "").lower()
                    if any(tok in mt for tok in ("mamba", "granitemoehybrid", "bamba", "jamba", "zamba", "falcon_h1", "nemotron_h")):
                        needs_mamba_ssm = True
                        break
        self.needs_mamba_ssm: bool = bool(needs_mamba_ssm)

        self.full_attn_flavor: str = (
            "fla_attn"
            if (
                bool(self.full_attn_layer_indices)
                and (self.is_fla_cache_model or any(_is_fla_obj(m) for m in full_mixers))
            )
            else "hf_all_attn"
        )
        self.uses_rope_seqlen_offset: bool = any(_sub_uses_rope_seqlen_offset(m) for m in layer_mixers)

        rec_cls_names = {type(m).__name__ for m in rec_mixers}
        inner_accepts_cu = _sub_accepts_cu_seqlens(self.inner)
        all_rec_accept_cu = bool(rec_mixers) and all(_sub_accepts_cu_seqlens(m) for m in rec_mixers)
        self.supports_cu_seqlens_prefill: bool = bool(
            self.is_fla_cache_model
            and len(self.full_attn_layer_indices) == 0
            and len(self.recurrent_layer_indices) > 0
            and inner_accepts_cu
            and all_rec_accept_cu
            and not (rec_cls_names & _FLA_NO_CU_SEQLENS_PREFILL_CLASSES)
        )
        self.supports_cu_seqlens_continuation: bool = bool(
            self.supports_cu_seqlens_prefill
            and not (rec_cls_names & _FLA_NO_CU_SEQLENS_CONT_CLASSES)
        )
        self.supports_chunked_continuation: bool = not bool(
            self.is_fla_cache_model and (rec_cls_names & _FLA_NO_CHUNKED_CONT_CLASSES)
        )

        # Build exact 1-token hybrid attention_mask dict shortcut for any multi-type or parallel hybrid model
        # (Qwen3.5/OLMo: full_attention+linear_attention; Granite/Bamba: attention+mamba; Jamba: full_attention+mamba;
        # Falcon-H1 parallel hybrid: full_attention+linear_attention).
        uniq_raw_lt = list(dict.fromkeys(raw_lt))
        if self.is_hybrid_attn and len(uniq_raw_lt) >= 2:
            self._hybrid_mask_dict: dict[str, None] | None = {k: None for k in uniq_raw_lt}
        elif self.is_parallel_hybrid and (not self.is_fla_cache_model):
            self._hybrid_mask_dict = {"full_attention": None, "linear_attention": None}
        else:
            self._hybrid_mask_dict = None
        self._needs_hybrid_mask_dict: bool = self._hybrid_mask_dict is not None

        # Inspect `inner.forward` once so transformers v4/v5 (`cache` vs `past_key_values` vs `cache_params`)
        # and pure SSM / FLA models (Mamba2 / RWKV7 without `position_ids`) work cleanly with zero deprecation warnings.
        try:
            params = inspect.signature(self.inner.forward).parameters
        except (TypeError, ValueError):
            params = {}
        self._has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        self._inner_explicit_params: frozenset[str] = frozenset(
            name for name, p in params.items() if p.kind != inspect.Parameter.VAR_KEYWORD and name != "self"
        )
        try:
            model_params = inspect.signature(self.model.forward).parameters
        except (TypeError, ValueError):
            model_params = {}
        self._model_explicit_params: frozenset[str] = frozenset(
            name for name, p in model_params.items() if p.kind != inspect.Parameter.VAR_KEYWORD and name != "self"
        )
        self.supports_logits_to_keep: bool = bool(
            "logits_to_keep" in self._model_explicit_params or "num_logits_to_keep" in self._model_explicit_params
        )
        skip_pos_kw = self.is_fla_cache_model or ("mamba" in type(self.inner).__name__.lower())
        self._accepts_position_ids = ("position_ids" in params) or (self._has_var_kw and not skip_pos_kw)
        self._accepts_cache_position = ("cache_position" in params) or (self._has_var_kw and not skip_pos_kw)
        self._accepts_attention_mask = ("attention_mask" in params) or self._has_var_kw
        if "cache" in params:
            self._cache_kwarg = "cache"
        elif "past_key_values" in params or self._has_var_kw:
            self._cache_kwarg = "past_key_values"
        elif "cache_params" in params:
            self._cache_kwarg = "cache_params"
        else:
            self._cache_kwarg = "past_key_values"

    def extract_slot_rope_delta(self, slot: Any) -> int:
        aux = getattr(slot, "aux", None)
        if isinstance(aux, dict) and "rope_delta" in aux:
            return int(aux["rope_delta"])
        return 0

    def make_decode_position_ids(
        self,
        cur_pos: Any,
        *,
        step_len: int = 1,
        rope_deltas: Any | None = None,
    ) -> Any:
        import torch  # type: ignore[import-not-found]

        pos = cur_pos
        if rope_deltas is not None:
            pos = pos + rope_deltas
        if step_len == 1:
            return pos[:, None]
        offs = torch.arange(step_len, dtype=pos.dtype, device=pos.device)[None, :]
        return pos[:, None] + offs

    def verify_embedding_multiplier_parity(self, device: Any | None = None) -> dict[str, Any]:
        """One-time 1-token parity check against bare `model(input_ids=...)` for `embedding_multiplier != 1.0`.

        Guards against HF `transformers` version drift or opaque/compiled `forward` implementations where
        AST detection cannot see whether `inner.forward(inputs_embeds=...)` already applies
        `embedding_multiplier`. If the current wrapper choice mismatches bare HF `model(input_ids=...)`
        and toggling `_ScaledEmbeddingWrapper` restores parity, auto-calibrates `self.emb_layer` in place.
        """
        if self._mup_emb_parity_checked or self._inner_embedding_multiplier == 1.0:
            return {"checked": False, "auto_calibrated": False}
        self._mup_emb_parity_checked = True
        try:
            import torch  # type: ignore[import-not-found]
        except Exception:
            return {"checked": False, "auto_calibrated": False}

        dev = device
        if dev is None:
            try:
                dev = next(self.model.parameters()).device
            except Exception:
                return {"checked": False, "auto_calibrated": False}
        if getattr(dev, "type", str(dev)).lower() == "meta":
            return {"checked": False, "auto_calibrated": False}

        vocab_n = int(getattr(self._raw_emb_layer, "num_embeddings", 0) or 0)
        if vocab_n <= 0:
            w = getattr(self._raw_emb_layer, "weight", None)
            if w is not None and hasattr(w, "shape") and len(w.shape) >= 1:
                vocab_n = int(w.shape[0])
        pad_id = getattr(self._raw_emb_layer, "padding_idx", None)
        tok_val = min(5, max(0, vocab_n - 1)) if vocab_n > 0 else 1
        if pad_id is not None and tok_val == int(pad_id) and vocab_n > 1:
            tok_val = (tok_val + 1) % vocab_n
        tok = torch.tensor([[tok_val]], dtype=torch.long, device=dev)

        def _extract_logits(out: Any) -> Any:
            lg = getattr(out, "logits", None)
            if lg is None and isinstance(out, tuple) and len(out) > 0:
                lg = out[0]
            if lg is None:
                return None
            return lg[:, -1, :].detach().float()

        def _run_inner_with_emb(emb_callable: Any) -> Any:
            emb = emb_callable(tok)
            pos = self.make_decode_position_ids(torch.zeros((1,), dtype=torch.long, device=dev), step_len=1)
            cpos = torch.zeros((1,), dtype=torch.long, device=dev)
            try:
                out_in = self.inner(
                    inputs_embeds=emb,
                    attention_mask=None,
                    position_ids=pos,
                    past_key_values=None,
                    cache_position=cpos,
                    use_cache=False,
                )
            except TypeError:
                out_in = self.inner(
                    inputs_embeds=emb,
                    position_ids=pos,
                    use_cache=False,
                )
            h = out_in[0] if isinstance(out_in, tuple) else getattr(out_in, "last_hidden_state", out_in)
            return self.project_logits(h[:, -1, :]).detach().float()

        try:
            with torch.no_grad(), celeris_engine_scope():
                try:
                    ref_out = self.model(input_ids=tok, use_cache=False, logits_to_keep=1)
                except TypeError:
                    ref_out = self.model(input_ids=tok, use_cache=False)
                ref_logits = _extract_logits(ref_out)
                if ref_logits is None:
                    return {"checked": False, "auto_calibrated": False}
                cur_logits = _run_inner_with_emb(self.emb_layer)
                diff_cur = float((ref_logits - cur_logits).abs().max().item())
                if diff_cur <= 0.1 or not (diff_cur == diff_cur):
                    return {"checked": True, "auto_calibrated": False, "max_diff": diff_cur}

                # Large discrepancy -> test the opposite wrapper choice and auto-heal if clearly exact!
                currently_wrapped = isinstance(self.emb_layer, _ScaledEmbeddingWrapper)
                alt_emb = (
                    self._raw_emb_layer
                    if currently_wrapped
                    else _ScaledEmbeddingWrapper(self._raw_emb_layer, self._inner_embedding_multiplier)
                )
                alt_logits = _run_inner_with_emb(alt_emb)
                diff_alt = float((ref_logits - alt_logits).abs().max().item())
                if diff_alt < max(0.05, diff_cur * 0.1):
                    self.emb_layer = alt_emb
                    if currently_wrapped:
                        self._embedding_multiplier = 1.0
                        self._inner_scales_external_embeds = True
                    else:
                        self._embedding_multiplier = self._inner_embedding_multiplier
                        self._inner_scales_external_embeds = False
                    print(
                        f"[celeris] auto-calibrated embedding_multiplier={self._inner_embedding_multiplier:g} "
                        f"(wrapped={not currently_wrapped}, max_diff {diff_cur:.4f} -> {diff_alt:.4f})",
                        flush=True,
                    )
                    return {
                        "checked": True,
                        "auto_calibrated": True,
                        "diff_before": diff_cur,
                        "max_diff": diff_alt,
                    }
                return {"checked": True, "auto_calibrated": False, "max_diff": diff_cur, "diff_alt": diff_alt}
        except Exception:
            return {"checked": False, "auto_calibrated": False}

    @property
    def geometry(self) -> Any:
        """Canonical immutable `ModelGeometrySpec` Single Source of Truth for this adapter."""
        cached = getattr(self, "_geometry_cache", None)
        if cached is not None:
            return cached
        from celeris.model_spec import inspect_model_geometry

        spec = inspect_model_geometry(self)
        self._geometry_cache = spec
        return spec

    def project_logits(self, hidden_states: Any) -> Any:
        """Project `hidden_states` through `self.lm_head`, applying Granite/Falcon-H1 scaling & Gemma2/3 softcapping."""
        w = getattr(self.lm_head, "weight", None)
        if w is not None and hasattr(hidden_states, "dtype") and hidden_states.dtype != w.dtype:
            hidden_states = hidden_states.to(w.dtype)
        logits = self.lm_head(hidden_states)
        if self._lm_head_multiplier != 1.0:
            logits = logits * self._lm_head_multiplier
        if self._logits_scaling != 1.0:
            logits = logits / self._logits_scaling
        if self._final_logit_softcapping is not None:
            import torch  # type: ignore[import-not-found]

            cap = self._final_logit_softcapping
            logits = torch.tanh(logits / cap) * cap
        return logits

    @property
    def cache_kwarg(self) -> str:
        """Canonical forward keyword name for passing KV/recurrent cache (`'cache'` | `'past_key_values'` | `'cache_params'`)."""
        return self._cache_kwarg

    def cache_kwargs(self, cache: Any) -> dict[str, Any]:
        """Return `{self.cache_kwarg: cache}` so callers never trip over transformers v5 `cache=` vs FLA `past_key_values=`."""
        return {self._cache_kwarg: cache}

    def forward_prefill(
        self,
        *,
        input_ids: Any | None = None,
        inputs_embeds: Any | None = None,
        attention_mask: Any | None = None,
        position_ids: Any | None = None,
        cache: Any | None = None,
        past_key_values: Any | None = None,
        cache_position: Any | None = None,
        use_cache: bool = True,
        cu_seqlens: Any | None = None,
        **extra_kwargs: Any,
    ) -> tuple[Any, Any]:
        """Unified backbone prefill forward shielding callers from transformers v5 `cache=` vs FLA `past_key_values=`.

        Accepts either `cache=` or `past_key_values=` (and `input_ids=` or `inputs_embeds=`), routes
        the cache under `self.cache_kwarg` so FLA models never silently swallow `cache=` in `**kwargs`,
        omits unsupported `position_ids`/`cache_position` on pure-SSM/FLA backbones, and returns
        `(last_hidden_state, out_cache)`.
        """
        if inputs_embeds is None and input_ids is None:
            raise ValueError("forward_prefill requires `input_ids` or `inputs_embeds`")
        if cache is not None and past_key_values is not None and cache is not past_key_values:
            raise ValueError("Pass only one of `cache` or `past_key_values` to forward_prefill")
        if extra_kwargs:
            _validate_backbone_extra_kwargs(
                extra_kwargs,
                explicit_params=getattr(self, "_inner_explicit_params", frozenset()),
                cache_kwarg=self._cache_kwarg,
                backbone_name=type(self.inner).__name__,
            )
        eff_cache = cache if cache is not None else past_key_values
        kw: dict[str, Any] = dict(extra_kwargs)
        if inputs_embeds is not None:
            kw["inputs_embeds"] = inputs_embeds
        else:
            kw["input_ids"] = input_ids
        kw["use_cache"] = bool(use_cache)
        if eff_cache is not None or use_cache:
            kw[self._cache_kwarg] = eff_cache
        if self._accepts_attention_mask and attention_mask is not None:
            kw["attention_mask"] = attention_mask
        if self._accepts_position_ids and position_ids is not None:
            kw["position_ids"] = position_ids
        if self._accepts_cache_position and cache_position is not None:
            kw["cache_position"] = cache_position
        if cu_seqlens is not None:
            kw["cu_seqlens"] = cu_seqlens
        out = self.inner(**kw)
        h_out = out[0] if isinstance(out, tuple) else getattr(out, "last_hidden_state", out)
        out_cache = getattr(out, "past_key_values", None)
        if out_cache is None:
            out_cache = getattr(out, "cache_params", None)
        if out_cache is None and isinstance(out, tuple) and len(out) >= 2:
            out_cache = out[1]
        return h_out, out_cache

    def forward_decode(
        self,
        *,
        inputs_embeds: Any,
        position_ids: Any,
        past_key_values: Any,
        cache_position: Any,
        attention_mask: Any | None = None,
        cu_seqlens: Any | None = None,
    ) -> tuple[Any, Any]:
        if not in_celeris_engine():
            is_cuda = bool(getattr(inputs_embeds, "is_cuda", False))
            shape = getattr(inputs_embeds, "shape", ())
            if is_cuda and len(shape) >= 2 and int(shape[0]) == 1 and int(shape[1]) == 1:
                streak = int(getattr(self, "_ext_b1_decode_streak", 0)) + 1
                self._ext_b1_decode_streak = streak
                if streak > 32:
                    raise CelerisBypassError(
                        "Detected hand-rolled B=1 autoregressive loop calling `adapter.forward_decode()` "
                        "directly on CUDA (>32 consecutive 1x1 steps)! Use `celeris.Celeris` / "
                        "`ContinuousBatchDecoder` or batched B>1 decoding."
                    )
            else:
                self._ext_b1_decode_streak = 0
        else:
            self._ext_b1_decode_streak = 0
        eff_mask = attention_mask
        # The empty dict shortcut skips HF `create_causal_mask`, which is ONLY valid for single-token
        # unpadded decode (`seq_len == 1`). Multi-token prefill/chunked-prefill MUST keep `None` so HF
        # builds the exact offset bottom-right causal mask when `past_key_values` is non-empty!
        seq_len = int(inputs_embeds.shape[1]) if getattr(inputs_embeds, "ndim", 0) >= 2 else 1
        if eff_mask is None and self._hybrid_mask_dict is not None and seq_len == 1:
            eff_mask = self._hybrid_mask_dict
        kw: dict[str, Any] = {
            "inputs_embeds": inputs_embeds,
            "use_cache": True,
        }
        kw[self._cache_kwarg] = past_key_values
        if self._accepts_attention_mask:
            kw["attention_mask"] = eff_mask
        if self._accepts_position_ids:
            kw["position_ids"] = position_ids
        if self._accepts_cache_position:
            kw["cache_position"] = cache_position
        if cu_seqlens is not None:
            kw["cu_seqlens"] = cu_seqlens
        out = self.inner(**kw)
        out_cache = getattr(out, "past_key_values", None)
        if out_cache is None:
            out_cache = getattr(out, "cache_params", None)
        return out.last_hidden_state, out_cache


def _resolve_vision_token_ids(model_or_config: Any) -> dict[str, int | None]:
    """Resolve multimodal placeholder & delimiter token IDs from a VLM model, adapter, or config."""
    cfg = getattr(model_or_config, "config", model_or_config)
    if hasattr(model_or_config, "model") and not hasattr(cfg, "image_token_id"):
        cfg = getattr(model_or_config.model, "config", cfg)
    tc = getattr(cfg, "text_config", None) or getattr(cfg, "llm_config", None)
    out: dict[str, int | None] = {}
    for key in (
        "image_token_id",
        "video_token_id",
        "vision_start_token_id",
        "vision_end_token_id",
    ):
        val = getattr(cfg, key, None)
        if val is None and tc is not None:
            val = getattr(tc, key, None)
        out[key] = int(val) if isinstance(val, int) and val >= 0 else None
    return out


def extract_vision_spans(
    input_ids: Any,
    model_or_config: Any,
    *,
    include_delimiters: bool = False,
) -> dict[str, list[tuple[int, int]]]:
    """Extract contiguous `[start, end)` token spans for image and video placeholder tokens.

    Works on 1D/2D `torch.Tensor`, list, or tuple of token IDs. Designed for zero-boilerplate
    white-box visual-span interventions (e.g. swapping `tool_span` -> `vision_span` on Qwen3.5-VL).
    """
    ids_list: list[int]
    if hasattr(input_ids, "detach") and hasattr(input_ids, "reshape"):
        ids_list = [int(x) for x in input_ids.detach().reshape(-1).tolist()]
    else:
        seq = list(input_ids)
        if seq and isinstance(seq[0], (list, tuple)):
            seq = list(seq[0])
        ids_list = [int(x) for x in seq]

    tids = _resolve_vision_token_ids(model_or_config)
    v_start = tids.get("vision_start_token_id")
    v_end = tids.get("vision_end_token_id")
    n = len(ids_list)

    def _find_runs(target_id: int | None) -> list[tuple[int, int]]:
        if target_id is None:
            return []
        runs: list[tuple[int, int]] = []
        i = 0
        while i < n:
            if ids_list[i] == target_id:
                s = i
                while i < n and ids_list[i] == target_id:
                    i += 1
                e = i
                if include_delimiters:
                    if v_start is not None and s > 0 and ids_list[s - 1] == v_start:
                        s -= 1
                    if v_end is not None and e < n and ids_list[e] == v_end:
                        e += 1
                runs.append((s, e))
            else:
                i += 1
        return runs

    return {
        "image": _find_runs(tids.get("image_token_id")),
        "video": _find_runs(tids.get("video_token_id")),
    }


def _flatten_vision_features(feat_out: Any) -> Any:
    """Normalize HF v4/v5 `get_image_features` / `get_video_features` outputs into a 2D `[N_vis, D]` tensor."""
    import torch  # type: ignore[import-not-found]

    po = getattr(feat_out, "pooler_output", None)
    if po is not None:
        feat_out = po
    if isinstance(feat_out, (list, tuple)):
        tensors = [t for t in feat_out if torch.is_tensor(t)]
        if not tensors:
            raise ValueError("Vision encoder returned empty feature sequence")
        cat = torch.cat(tensors, dim=0)
        return cat.reshape(-1, int(cat.shape[-1]))
    if torch.is_tensor(feat_out):
        return feat_out.reshape(-1, int(feat_out.shape[-1]))
    raise TypeError(f"Unsupported vision feature output type: {type(feat_out).__name__}")


class VLModelAdapter(CausalLMAdapter):
    """`ModelAdapter` for Multimodal VLMs — both 3D M-RoPE (`Qwen2/2.5/3/3.5-VL`) and 1D-RoPE (`LFM2-VL`, `LFM3-VL`, etc.).

    Handles:
      - Unwrapping `model.model.language_model` across transformers v4 & v5.
      - Fusing image/video encoder features into `inputs_embeds` (`build_multimodal_inputs_embeds`)
        supporting both Qwen-VL (`image_grid_thw`) and LiquidAI `LFM2-VL`/`LFM3-VL`
        (`spatial_shapes`, `pixel_attention_mask`, `pooler_output`, non-contiguous multi-tile tokens),
        returning exact `vision_spans` for white-box interventions.
      - Computing 3D M-RoPE `position_ids` (`[3, B, step_len]`) when `self.is_mrope` is True, or
        standard 1D RoPE `position_ids` (`[B, step_len]`) for 1D-RoPE VLMs like `LFM2-VL`/`LFM3-VL`.
      - Helper `compute_prefill_mrope(...)` wrapping `get_rope_index` across v4 & v5 signatures.
    """

    def __init__(self, model: Any) -> None:
        super().__init__(model)
        self.is_mrope: bool = _is_mrope_model(model)
        self._rope_index_owner = (
            model
            if hasattr(model, "get_rope_index")
            else (getattr(model, "model", None) if hasattr(getattr(model, "model", None), "get_rope_index") else None)
        )
        self._vision_owner = (
            getattr(model, "model", None)
            if hasattr(getattr(model, "model", None), "get_image_features")
            else (model if hasattr(model, "get_image_features") else None)
        )

    def build_multimodal_inputs_embeds(
        self,
        input_ids: Any,
        *,
        pixel_values: Any | None = None,
        image_grid_thw: Any | None = None,
        spatial_shapes: Any | None = None,
        pixel_attention_mask: Any | None = None,
        pixel_values_videos: Any | None = None,
        video_grid_thw: Any | None = None,
        include_delimiters: bool = False,
        **vision_kwargs: Any,
    ) -> tuple[Any, dict[str, list[tuple[int, int]]]]:
        """Encode image/video tensors and scatter into `inputs_embeds`, matching HF VLM `forward` bit-for-bit.

        Supports both Qwen-VL (`pixel_values`, `image_grid_thw`) and LiquidAI `LFM2-VL` / `LFM3-VL`
        (`pixel_values`, `spatial_shapes`, `pixel_attention_mask`, `get_image_features().pooler_output`,
        and non-contiguous multi-tile image token spans).

        Returns `(inputs_embeds [B, S, D], vision_spans)` where `vision_spans` maps
        `'image'` / `'video'` -> `[(start, end), ...]` token index ranges.
        """
        import inspect
        import torch  # type: ignore[import-not-found]

        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        dev = next(self.model.parameters()).device
        inp_ids = input_ids.to(dev)
        inputs_embeds = self.emb_layer(inp_ids)
        spans = extract_vision_spans(inp_ids, self.model, include_delimiters=include_delimiters)
        if pixel_values is None and pixel_values_videos is None:
            return inputs_embeds, spans

        owner = self._vision_owner
        if owner is None:
            raise RuntimeError(
                f"{type(self.model).__name__} does not expose `get_image_features`; "
                "pass pre-computed `inputs_embeds` or use a multimodal ConditionalGeneration model."
            )

        def _to_dev(v: Any) -> Any:
            return v.to(dev) if (v is not None and hasattr(v, "to")) else v

        def _call_feat_fn(fn_name: str, pv: Any, grid: Any) -> Any:
            fn = getattr(owner, fn_name)
            sig = inspect.signature(fn)
            params = sig.parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            kw: dict[str, Any] = {}
            if "return_dict" in params or has_var_kw:
                kw["return_dict"] = True
            pv_t = _to_dev(pv)
            # LiquidAI LFM2-VL / LFM3-VL signature:
            #   get_image_features(pixel_values, spatial_shapes, pixel_attention_mask, return_dict=True)
            if "spatial_shapes" in params:
                kw["pixel_values"] = pv_t
                if spatial_shapes is not None:
                    kw["spatial_shapes"] = _to_dev(spatial_shapes)
                if "pixel_attention_mask" in params and pixel_attention_mask is not None:
                    kw["pixel_attention_mask"] = _to_dev(pixel_attention_mask)
                for vk, vv in vision_kwargs.items():
                    if vv is not None and (vk in params or has_var_kw):
                        kw[vk] = _to_dev(vv)
                return _flatten_vision_features(fn(**kw))
            # Qwen-VL / standard signature:
            #   get_image_features(pixel_values, image_grid_thw=..., return_dict=True)
            grid_t = _to_dev(grid)
            for vk, vv in vision_kwargs.items():
                if vv is not None and (vk in params or has_var_kw):
                    kw[vk] = _to_dev(vv)
            if "image_grid_thw" in params or "video_grid_thw" in params:
                return _flatten_vision_features(fn(pv_t, grid_t, **kw))
            if grid_t is not None:
                return _flatten_vision_features(fn(pv_t, grid_t, **kw))
            return _flatten_vision_features(fn(pv_t, **kw))

        def _placeholder_mask(kind: str, feats: Any) -> Any:
            gpm = getattr(owner, "get_placeholder_mask", None)
            if callable(gpm):
                try:
                    if kind == "image":
                        res_m = gpm(inp_ids, inputs_embeds=inputs_embeds, image_features=feats)
                        return res_m[0] if isinstance(res_m, tuple) else res_m
                    res_m = gpm(inp_ids, inputs_embeds=inputs_embeds, video_features=feats)
                    return res_m[1] if isinstance(res_m, tuple) else res_m
                except Exception:
                    pass
            tids = _resolve_vision_token_ids(self.model)
            tok_id = tids.get("image_token_id" if kind == "image" else "video_token_id")
            if tok_id is None:
                raise ValueError(f"Cannot resolve {kind}_token_id on {type(self.model).__name__}")
            return (inp_ids == int(tok_id)).unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)

        if pixel_values is not None:
            img_feats = _call_feat_fn("get_image_features", pixel_values, image_grid_thw).to(
                device=inputs_embeds.device, dtype=inputs_embeds.dtype
            )
            img_mask = _placeholder_mask("image", img_feats)
            inputs_embeds = inputs_embeds.masked_scatter(img_mask, img_feats)

        if pixel_values_videos is not None:
            vid_feats = _call_feat_fn("get_video_features", pixel_values_videos, video_grid_thw).to(
                device=inputs_embeds.device, dtype=inputs_embeds.dtype
            )
            vid_mask = _placeholder_mask("video", vid_feats)
            inputs_embeds = inputs_embeds.masked_scatter(vid_mask, vid_feats)

        return inputs_embeds, spans

    def make_decode_position_ids(
        self,
        cur_pos: Any,
        *,
        step_len: int = 1,
        rope_deltas: Any | None = None,
    ) -> Any:
        pos_2d = super().make_decode_position_ids(cur_pos, step_len=step_len, rope_deltas=rope_deltas)
        if not self.is_mrope:
            return pos_2d
        return pos_2d.unsqueeze(0).expand(3, -1, -1).contiguous()

    def compute_prefill_mrope(
        self,
        input_ids: Any,
        *,
        image_grid_thw: Any | None = None,
        video_grid_thw: Any | None = None,
        attention_mask: Any | None = None,
        mm_token_type_ids: Any | None = None,
        second_per_grid_ts: Any | None = None,
    ) -> tuple[Any, Any]:
        """Compute `(position_ids [3, B, S], rope_deltas [B, 1])` across transformers v4 & v5."""
        import inspect
        import torch  # type: ignore[import-not-found]

        if self._rope_index_owner is None:
            b, s = int(input_ids.shape[0]), int(input_ids.shape[1])
            pos = torch.arange(s, dtype=torch.long, device=input_ids.device)[None, :].expand(b, s)
            return pos.unsqueeze(0).expand(3, -1, -1).contiguous(), torch.zeros((b, 1), dtype=torch.long, device=input_ids.device)

        fn = self._rope_index_owner.get_rope_index
        sig = inspect.signature(fn)
        kw: dict[str, Any] = {}
        if "image_grid_thw" in sig.parameters:
            kw["image_grid_thw"] = image_grid_thw
        if "video_grid_thw" in sig.parameters:
            kw["video_grid_thw"] = video_grid_thw
        if "attention_mask" in sig.parameters:
            kw["attention_mask"] = attention_mask
        if "second_per_grid_ts" in sig.parameters and second_per_grid_ts is not None:
            kw["second_per_grid_ts"] = second_per_grid_ts
        if "mm_token_type_ids" in sig.parameters:
            if mm_token_type_ids is None:
                # Build mm_token_type_ids (0=text, 1=image, 2=video) from config token IDs when omitted.
                cfg = getattr(self.model, "config", None)
                img_id = getattr(cfg, "image_token_id", None)
                vid_id = getattr(cfg, "video_token_id", None)
                mm_ids = torch.zeros_like(input_ids, dtype=torch.int32)
                if img_id is not None:
                    mm_ids = mm_ids.masked_fill(input_ids == int(img_id), 1)
                if vid_id is not None:
                    mm_ids = mm_ids.masked_fill(input_ids == int(vid_id), 2)
                mm_token_type_ids = mm_ids
            kw["mm_token_type_ids"] = mm_token_type_ids
        return fn(input_ids, **kw)


def _is_mrope_model(model: Any) -> bool:
    """Structurally detect whether `model` uses 3D M-RoPE (zero manual flags)."""
    if hasattr(model, "get_rope_index") or hasattr(getattr(model, "model", None), "get_rope_index"):
        return True
    cfg = getattr(model, "config", None)
    if cfg is None:
        return False
    for c in (cfg, getattr(cfg, "text_config", None)):
        if c is None:
            continue
        rs = getattr(c, "rope_scaling", None) or getattr(c, "rope_parameters", None)
        if isinstance(rs, dict) and ("mrope_section" in rs or str(rs.get("type") or rs.get("rope_type") or "").lower() == "mrope"):
            return True
    return False


def _is_multimodal_vlm_model(model: Any) -> bool:
    """Structurally detect any multimodal VLM (3D M-RoPE OR 1D-RoPE like LFM2-VL / LFM3-VL)."""
    if _is_mrope_model(model):
        return True
    inner = getattr(model, "model", None)
    if callable(getattr(model, "get_image_features", None)) or callable(getattr(inner, "get_image_features", None)):
        return True
    cfg = getattr(model, "config", None)
    if cfg is not None and getattr(cfg, "vision_config", None) is not None and getattr(cfg, "text_config", None) is not None:
        return True
    return False


def auto_model_adapter(model: Any) -> CausalLMAdapter:
    """Automatically select `VLModelAdapter` vs `CausalLMAdapter` from live model structure."""
    install_strict_guards()
    if isinstance(model, CausalLMAdapter):
        return model
    # Auto-install pure-Triton Mamba2 SSD kernel on CUDA Mamba/Codestral/Granite/Falcon/Nemotron models
    # even before `Celeris(model)` is instantiated so probe pre-checks never hit 4 GiB PyTorch fallback OOM.
    try:
        from celeris.model_spec import model_has_mamba_ssm

        if model_has_mamba_ssm(model):
            p0 = next(model.parameters(), None)
            dev = getattr(p0, "device", None)
            if dev is not None and getattr(dev, "type", str(dev)).lower().startswith("cuda"):
                from celeris.triton_conv1d import install_triton_mamba2_ssm

                install_triton_mamba2_ssm(model, device=dev)
    except Exception:
        pass
    if _is_multimodal_vlm_model(model):
        return VLModelAdapter(model)
    return CausalLMAdapter(model)
