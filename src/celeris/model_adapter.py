"""Model adapter protocol abstracting CausalLM vs. VLM (M-RoPE 3D positions & nested language_model).

Allows `ContinuousBatchDecoder`, `StepExecutor`, `ChunkedPrefillRunner`, and `PromptLookupSpeculator`
to serve both standard text LLMs (`Llama`, `Qwen2/3`, `DeepSeek`, `Mistral`, `Gemma2/3`), hybrid
linear/SSM models (`Qwen3.5`, `OLMo-Hybrid`, `Granite-4.0-h`, `Bamba`, `Jamba`, `Mamba2`), and
multimodal VLMs (`Qwen2-VL`, `Qwen2.5-VL`, `Qwen3-VL`) with zero `if is_vlm:` branching inside
the core decode engine.
"""
from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from celeris.kv_utils import get_attn_dims, is_mla_model, unwrap_inner_and_layers
from celeris.strict_guard import CelerisBypassError, in_celeris_engine, install_strict_guards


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

    def forward_decode(
        self,
        *,
        inputs_embeds: Any,
        position_ids: Any,
        past_key_values: Any,
        cache_position: Any,
        attention_mask: Any | None = None,
    ) -> tuple[Any, Any]:
        """Run one decode/verify step through `self.inner`, returning `(last_hidden_state, past_key_values)`."""
        ...


_HYBRID_LAYER_TYPE_TOKENS = ("linear_attention", "mamba", "gated_delta", "deltanet", "recurrent", "ssm", "rwkv", "gla", "hgrn", "retnet")
_HYBRID_MODULE_CLASS_TOKENS = ("linearattn", "gateddeltanet", "deltanet", "mamba", "ssm", "shortconv", "rwkv", "gla", "hgrn", "retnet")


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
    """Structurally detect hybrid linear/recurrent/SSM models (Qwen3-Next, Qwen3.5, Jamba, Mamba2, Bamba, Granite, LFM2)."""
    lt = _hybrid_layer_types(model)
    if lt and any(any(tok in t for tok in _HYBRID_LAYER_TYPE_TOKENS) or t in ("hybrid", "conv") for t in lt):
        return True
    cfg = getattr(model, "config", None)
    for c in (getattr(cfg, "text_config", None), cfg):
        if c is None:
            continue
        mt = str(getattr(c, "model_type", "") or "").lower()
        if any(tok in mt for tok in ("mamba", "jamba", "zamba", "bamba", "rwkv", "deltanet", "qwen3_next", "qwen3_5", "olmo_hybrid", "granitemoehybrid", "lfm2")):
            return True
    if layers is not None:
        for layer in layers:
            for attr in ("linear_attn", "mamba", "ssm", "mixer", "self_attn", "attn"):
                sub = getattr(layer, attr, None)
                if sub is None:
                    continue
                if attr in ("linear_attn", "mamba", "ssm"):
                    return True
                cls_low = type(sub).__name__.lower()
                if any(tok in cls_low for tok in _HYBRID_MODULE_CLASS_TOKENS):
                    return True
    return False


def _config_candidates(model: Any) -> tuple[Any, ...]:
    cfg = getattr(model, "config", None)
    if cfg is None:
        return ()
    tc = getattr(cfg, "text_config", None)
    return (tc, cfg) if tc is not None else (cfg,)


class CausalLMAdapter:
    """Default `ModelAdapter` for standard 1D-RoPE CausalLM, MLA, hybrid linear-attn, and SSM models."""

    is_mrope: bool = False

    def __init__(self, model: Any) -> None:
        import inspect

        self.model = model
        self.inner, self.layers, self.emb_layer, self.lm_head = unwrap_inner_and_layers(model)
        try:
            self.n_layers, self.n_q_heads, self.n_kv_heads, self.head_dim = get_attn_dims(model)
        except ValueError:
            self.n_layers = len(self.layers)
            self.n_q_heads = 0
            self.n_kv_heads = 0
            self.head_dim = 0

        # Cache post-projection logit transforms once (Granite `logits_scaling`, Gemma2/3 `final_logit_softcapping`).
        self._logits_scaling: float = 1.0
        self._final_logit_softcapping: float | None = None
        cfg_sliding_window: int | None = None
        for c in _config_candidates(model):
            ls = getattr(c, "logits_scaling", None)
            if self._logits_scaling == 1.0 and isinstance(ls, (int, float)) and float(ls) > 0.0 and float(ls) != 1.0:
                self._logits_scaling = float(ls)
            sc = getattr(c, "final_logit_softcapping", None)
            if self._final_logit_softcapping is None and isinstance(sc, (int, float)) and float(sc) > 0.0:
                self._final_logit_softcapping = float(sc)
            sw_c = getattr(c, "sliding_window", None)
            if cfg_sliding_window is None and isinstance(sw_c, int) and sw_c > 0:
                cfg_sliding_window = int(sw_c)

        self.is_hybrid_attn: bool = _is_hybrid_attn_model(model, self.layers)
        self.is_mla: bool = is_mla_model(model)
        self.supports_paged_radix: bool = not (self.is_hybrid_attn or self.is_mla)

        raw_lt = _raw_hybrid_layer_types(model)
        lt = [x.lower() for x in raw_lt]
        full_idx: list[int] = []
        rec_idx: list[int] = []
        has_parallel_hybrid = False
        sw_by_layer: dict[int, int] = {}

        for idx_l, layer in enumerate(self.layers):
            lt_i = lt[idx_l] if idx_l < len(lt) else ""
            sa = getattr(layer, "self_attn", None)
            attn_sub = getattr(layer, "attn", None)
            attn_cls = type(attn_sub).__name__.lower() if attn_sub is not None else ""
            attn_is_rec = bool(
                attn_sub is not None and any(tok in attn_cls for tok in _HYBRID_MODULE_CLASS_TOKENS)
            )
            mixer = getattr(layer, "mixer", None)
            mixer_cls = type(mixer).__name__.lower() if mixer is not None else ""
            mixer_is_rec = bool(
                mixer is not None and any(tok in mixer_cls for tok in _HYBRID_MODULE_CLASS_TOKENS)
            )
            has_rec_sub = bool(
                getattr(layer, "linear_attn", None) is not None
                or getattr(layer, "mamba", None) is not None
                or getattr(layer, "ssm", None) is not None
                or mixer_is_rec
                or attn_is_rec
            )
            is_parallel = (lt_i == "hybrid") or (sa is not None and has_rec_sub)
            if is_parallel:
                has_parallel_hybrid = True
                rec_idx.append(idx_l)
                full_idx.append(idx_l)
            else:
                is_rec = bool(
                    any(tok in lt_i for tok in _HYBRID_LAYER_TYPE_TOKENS)
                    or lt_i == "conv"
                    or has_rec_sub
                )
                if is_rec:
                    rec_idx.append(idx_l)
                elif (
                    sa is not None
                    or lt_i in ("attention", "full_attention", "sliding_attention")
                    or (mixer is not None and "attn" in mixer_cls)
                    or (attn_sub is not None and not attn_is_rec)
                ):
                    full_idx.append(idx_l)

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
        self.sliding_window_by_layer: dict[int, int] = sw_by_layer
        self.has_sliding_window: bool = bool(sw_by_layer)

        full_attn_dispatchable = (not has_parallel_hybrid) and bool(self.full_attn_layer_indices) and all(
            getattr(getattr(self.layers[i], "self_attn", None), "config", None) is not None
            for i in self.full_attn_layer_indices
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
        # Detect FLA-native models (`fla.models.*`, e.g., RWKV7 / GLA / DeltaNet) whose `forward()`
        # requires `isinstance(past_key_values, fla.models.cache_utils.Cache)` and dict-style layer access.
        inner_mod = str(type(self.inner).__module__ or "")
        model_mod = str(type(self.model).__module__ or "")
        first_attn_mod = (
            str(type(getattr(self.layers[0], "attn", None)).__module__ or "")
            if len(self.layers) > 0 and getattr(self.layers[0], "attn", None) is not None
            else ""
        )
        self.is_fla_cache_model: bool = bool(
            inner_mod.startswith("fla.")
            or model_mod.startswith("fla.")
            or first_attn_mod.startswith("fla.")
        )

        # Build exact 1-token hybrid attention_mask dict shortcut for any multi-type hybrid model
        # (Qwen3.5/OLMo: full_attention+linear_attention; Granite/Bamba: attention+mamba; Jamba: full_attention+mamba).
        uniq_raw_lt = list(dict.fromkeys(raw_lt))
        self._hybrid_mask_dict: dict[str, None] | None = (
            {k: None for k in uniq_raw_lt}
            if (self.is_hybrid_attn and len(uniq_raw_lt) >= 2)
            else None
        )
        self._needs_hybrid_mask_dict: bool = self._hybrid_mask_dict is not None

        # Inspect `inner.forward` once so transformers v4/v5 (`cache` vs `past_key_values` vs `cache_params`)
        # and pure SSM / FLA models (Mamba2 / RWKV7 without `position_ids`) work cleanly with zero deprecation warnings.
        try:
            params = inspect.signature(self.inner.forward).parameters
        except (TypeError, ValueError):
            params = {}
        self._has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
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

    def project_logits(self, hidden_states: Any) -> Any:
        """Project `hidden_states` through `self.lm_head`, applying Granite scaling & Gemma2/3 softcapping."""
        w = getattr(self.lm_head, "weight", None)
        if w is not None and hasattr(hidden_states, "dtype") and hidden_states.dtype != w.dtype:
            hidden_states = hidden_states.to(w.dtype)
        logits = self.lm_head(hidden_states)
        if self._logits_scaling != 1.0:
            logits = logits / self._logits_scaling
        if self._final_logit_softcapping is not None:
            import torch  # type: ignore[import-not-found]

            cap = self._final_logit_softcapping
            logits = torch.tanh(logits / cap) * cap
        return logits

    def forward_decode(
        self,
        *,
        inputs_embeds: Any,
        position_ids: Any,
        past_key_values: Any,
        cache_position: Any,
        attention_mask: Any | None = None,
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
        out = self.inner(**kw)
        out_cache = getattr(out, "past_key_values", None)
        if out_cache is None:
            out_cache = getattr(out, "cache_params", None)
        return out.last_hidden_state, out_cache


class VLModelAdapter(CausalLMAdapter):
    """`ModelAdapter` for Multimodal VLMs with 3D M-RoPE (`Qwen2-VL`, `Qwen2.5-VL`, `Qwen3-VL`, `Qwen3.5`).

    Handles:
      - Unwrapping `model.model.language_model` across transformers v4 & v5.
      - Computing 3D M-RoPE `position_ids` (`[3, B, step_len]`) shifted by per-slot `rope_deltas`,
        so logical decode positions remain exact even when vision tokens are pruned/evicted/folded.
      - Helper `compute_prefill_mrope(...)` wrapping `get_rope_index` across v4 & v5 signatures.
    """

    is_mrope: bool = True

    def __init__(self, model: Any) -> None:
        super().__init__(model)
        self._rope_index_owner = (
            model
            if hasattr(model, "get_rope_index")
            else (getattr(model, "model", None) if hasattr(getattr(model, "model", None), "get_rope_index") else None)
        )

    def make_decode_position_ids(
        self,
        cur_pos: Any,
        *,
        step_len: int = 1,
        rope_deltas: Any | None = None,
    ) -> Any:
        pos_2d = super().make_decode_position_ids(cur_pos, step_len=step_len, rope_deltas=rope_deltas)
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


def auto_model_adapter(model: Any) -> CausalLMAdapter:
    """Automatically select `VLModelAdapter` vs `CausalLMAdapter` from live model structure."""
    install_strict_guards()
    if isinstance(model, CausalLMAdapter):
        return model
    if _is_mrope_model(model):
        return VLModelAdapter(model)
    return CausalLMAdapter(model)
