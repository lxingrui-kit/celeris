"""KernelFusionManager: reversible parity-verified Liger, FLA, SwiGLU, GDN, and in-place decode fusions."""
from __future__ import annotations

import os
import sys
from typing import Any, Callable
import weakref

try:
    import torch as _torch  # type: ignore[import-not-found]
    import torch.nn as _nn  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional dependency
    _torch = None  # type: ignore[assignment]
    _nn = None  # type: ignore[assignment]

from celeris.kernels.triton_decode import (
    _run_triton_rwkv7_decode_step1_inplace,
    _run_triton_token_shift_step1_inplace,
    _verify_triton_rwkv7_decode_inplace,
    _verify_triton_token_shift_step1,
)
from celeris.runtime_hooks import clear_cuda, is_cuda_oom, needs_autograd

# Weak caches & sentinels
_LIGER_FUSED_CACHE: "weakref.WeakKeyDictionary[Any, Any]" = weakref.WeakKeyDictionary()
_LIGER_SKIP = object()
_FLA_NORM_FUSED_CACHE: "weakref.WeakKeyDictionary[Any, Any]" = weakref.WeakKeyDictionary()
_FLA_NORM_SKIP = object()
_FLA_GDN_PROBE_CACHE: dict[tuple[str, str], tuple[Any, bool]] = {}
_MISSING_ATTR = object()
_FUSED_MLP_WEIGHT_CACHE: "weakref.WeakKeyDictionary[Any, Any]" = weakref.WeakKeyDictionary()
_FUSED_GDN_WEIGHT_CACHE: "weakref.WeakKeyDictionary[Any, Any]" = weakref.WeakKeyDictionary()
_FUSED_LAYER_SKIP = object()


def _unwrap_fused_forward(mod: Any) -> Any:
    """Unwrap any `_celeris_fused_wrapper` on `mod.__dict__['forward']`, clearing its weight box."""
    mod_dict = getattr(mod, "__dict__", None)
    if not isinstance(mod_dict, dict):
        return _MISSING_ATTR
    cur = mod_dict.get("forward", _MISSING_ATTR)
    unwrapped = False
    while cur is not _MISSING_ATTR and getattr(cur, "_celeris_fused_wrapper", False):
        w_box = getattr(cur, "_celeris_w_box", None)
        if isinstance(w_box, list) and w_box:
            w_box[0] = None
        cur = getattr(cur, "_celeris_orig_fwd_attr", _MISSING_ATTR)
        unwrapped = True
    if unwrapped:
        if cur is _MISSING_ATTR:
            mod_dict.pop("forward", None)
        else:
            mod_dict["forward"] = cur
    return cur


def _is_hooked_module(mod: Any, *, ignore_graph_safe: bool = True) -> bool:
    """Recursively check whether `mod` or any descendant carries forward OR backward hooks."""
    mods = mod.modules() if hasattr(mod, "modules") else (mod,)
    for m in mods:
        fh = getattr(m, "_forward_hooks", None)
        if fh:
            if not ignore_graph_safe or any(not getattr(cb, "_celeris_graph_safe", False) for cb in fh.values()):
                return True
        fph = getattr(m, "_forward_pre_hooks", None)
        if fph:
            if not ignore_graph_safe or any(not getattr(cb, "_celeris_graph_safe", False) for cb in fph.values()):
                return True
        # Backward hooks are NEVER CUDA-Graph-safe and MUST block module-replacing fusions.
        for b_attr in ("_backward_hooks", "_full_backward_hooks", "_backward_pre_hooks"):
            bh = getattr(m, b_attr, None)
            if bh:
                return True
    return False


def _compute_hook_signature(root_mod: Any) -> tuple[tuple[str, int, int, int], ...]:
    """Deterministic fingerprint of all forward & backward hooks under `root_mod`."""
    if not hasattr(root_mod, "named_modules"):
        return ()
    sig: list[tuple[str, int, int, int]] = []
    for name, m in root_mod.named_modules():
        fh = getattr(m, "_forward_hooks", None)
        fph = getattr(m, "_forward_pre_hooks", None)
        n_fh = len(fh) if fh else 0
        n_fph = len(fph) if fph else 0
        n_bh = sum(
            len(bh)
            for bh in (
                getattr(m, "_backward_hooks", None),
                getattr(m, "_full_backward_hooks", None),
                getattr(m, "_backward_pre_hooks", None),
            )
            if bh
        )
        if n_fh or n_fph or n_bh:
            sig.append((name, n_fh, n_fph, n_bh))
    return tuple(sig)


class _FusedRMSNormGatedWrapper(_nn.Module if _nn is not None else object):  # type: ignore[misc]
    """Drop-in pure-Triton or `fla` fused RMSNormGated adapter matching HF `(hidden_states, gate)` signature."""

    def __init__(
        self,
        weight: Any,
        eps: float,
        activation: str,
        fn: Any,
        *,
        backend: str = "triton",
        norm_before_gate: bool = True,
        group_size: int | None = None,
    ) -> None:
        if _nn is not None:
            super().__init__()
        self.weight = weight
        self.variance_epsilon = float(eps)
        self.eps = float(eps)
        self._backend = str(backend)
        self.norm_before_gate = bool(norm_before_gate)
        self.group_size = int(group_size) if (group_size is not None and int(group_size) > 0) else None
        if self._backend == "fla":
            self.activation = "swish" if str(activation or "silu").lower() in ("silu", "swish") else str(activation)
        else:
            self.activation = str(activation or "silu").lower()
        self._fn = fn

    def forward(self, hidden_states: Any, gate: Any = None) -> Any:
        if gate is None:
            import torch

            inp_dt = hidden_states.dtype
            xf = hidden_states.to(torch.float32)
            dim = int(xf.shape[-1])
            gs = self.group_size if (self.group_size and (dim % self.group_size) == 0) else dim
            ng = dim // max(1, gs)
            xg = xf.reshape(*xf.shape[:-1], ng, gs)
            xn = (xg * torch.rsqrt(xg.pow(2).mean(-1, keepdim=True) + self.eps)).reshape_as(xf)
            return self.weight * xn.to(inp_dt)
        if needs_autograd(hidden_states, gate, self.weight):
            import torch
            import torch.nn.functional as F

            inp_dt = hidden_states.dtype
            dim = int(hidden_states.shape[-1])
            eff_gs = self.group_size if (self.group_size and (dim % self.group_size) == 0) else dim
            n_groups = dim // max(1, eff_gs)
            g_f = gate.to(torch.float32)
            act_low = str(self.activation or "silu").lower()
            g_act = F.silu(g_f) if act_low in ("silu", "swish") else F.gelu(g_f)
            if self.norm_before_gate:
                xf = hidden_states.to(torch.float32).reshape(*hidden_states.shape[:-1], n_groups, eff_gs)
                x_norm = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).reshape_as(hidden_states)
                return (self.weight * x_norm.to(inp_dt) * g_act).to(inp_dt)
            xg = (hidden_states.to(torch.float32) * g_act).reshape(*hidden_states.shape[:-1], n_groups, eff_gs)
            x_norm = (xg * torch.rsqrt(xg.pow(2).mean(-1, keepdim=True) + self.eps)).reshape_as(hidden_states)
            return (self.weight * x_norm.to(inp_dt)).to(inp_dt)
        if self._backend == "triton":
            return self._fn(
                hidden_states,
                gate,
                self.weight,
                eps=self.eps,
                activation=self.activation,
                norm_before_gate=self.norm_before_gate,
                group_size=self.group_size,
            )
        return self._fn(
            hidden_states.contiguous() if not hidden_states.is_contiguous() else hidden_states,
            gate.contiguous() if not gate.is_contiguous() else gate,
            self.weight,
            None,
            activation=self.activation,
            eps=self.eps,
        )


def _import_fla_rms_norm_gated() -> Any | None:
    for mod_name in ("fla.modules.norm.fused_norm_gate", "fla.modules.fused_norm_gate"):
        try:
            mod = __import__(mod_name, fromlist=["rms_norm_gated"])
            fn = getattr(mod, "rms_norm_gated", None)
            if callable(fn):
                return fn
        except Exception:
            continue
    return None


def _silence_offline_hub_kernel_warnings() -> None:
    """Suppress repetitive offline publisher-trust warning spam from `kernels._internals.hf_hub`."""
    if os.environ.get("HF_HUB_OFFLINE", "").strip() in ("1", "true", "yes") or os.environ.get(
        "TRANSFORMERS_OFFLINE", ""
    ).strip() in ("1", "true", "yes"):
        try:
            import logging

            logging.getLogger("kernels._internals.hf_hub").setLevel(logging.ERROR)
        except Exception:
            pass


class KernelFusionManager:
    """Owns installation, suspension, parity-rollback, and teardown of all 6 reversible decode fusion passes."""

    def __init__(self, adapter: Any, *, device: Any) -> None:
        self.adapter = adapter
        self.device = device
        self.liger_originals: list[tuple[Any, str, Any]] = []
        self.fla_norm_originals: list[tuple[Any, str, Any]] = []
        self.fla_gdn_originals: list[tuple[Any, str, Any]] = []
        self.fused_layer_originals: list[tuple[Any, Any]] = []
        self.fused_layer_wrappers: list[tuple[Any, Any, list[Any]]] = []
        self.fused_layers_suspended: list[bool] = [False]
        self.liger_fused_modules: int = 0

    def install(self) -> int:
        """Run all applicable CUDA kernel fusion passes; returns count of Liger-fused norm modules."""
        _silence_offline_hub_kernel_warnings()
        self._try_safe_liger_fusion()
        self._try_safe_fused_swiglu_mlp()
        try:
            from celeris.triton_moe import install_triton_fused_moe

            install_triton_fused_moe(self.adapter, device=self.device)
        except Exception:
            pass
        if bool(getattr(self.adapter, "is_hybrid_attn", False)):
            try:
                from celeris.triton_conv1d import install_triton_causal_conv1d

                install_triton_causal_conv1d(self.adapter, device=self.device)
            except Exception:
                pass
            self._try_safe_fla_gated_norm_fusion()
            self._try_safe_fla_gdn_fusion()
            self._try_safe_fused_gdn_layers()
            if bool(getattr(self.adapter, "is_fla_cache_model", False)):
                self._try_safe_fla_inplace_decode_hooks()
        return self.liger_fused_modules

    @staticmethod
    def _pack_fused_swiglu_weight(
        mlp: Any,
        *,
        class_ok_cache: dict[tuple[Any, ...], bool],
        device: Any,
    ) -> tuple[Any | None, bool]:
        """Pack `(gate_proj, up_proj)` into one contiguous matrix with OOM-safe fallback.

        Returns `(w_gu_or_None, hit_oom)`. Drops local old-weight references immediately after
        repointing `.weight.data` so old storage frees layer-by-layer instead of doubling peak VRAM.
        """
        torch = _torch
        if torch is None:
            return None, False
        import torch.nn.functional as F  # type: ignore[import-not-found]
        from celeris.triton_conv1d import triton_silu_and_mul

        gp = getattr(mlp, "gate_proj", None)
        up = getattr(mlp, "up_proj", None)
        dp = getattr(mlp, "down_proj", None)
        if gp is None or up is None or dp is None:
            return None, False
        if getattr(gp, "bias", None) is not None or getattr(up, "bias", None) is not None:
            return None, False
        act = getattr(mlp, "act_fn", None)
        hidden_act = str(getattr(mlp, "hidden_act", "") or "").lower()
        if act is not None:
            act_name = (getattr(act, "__name__", "") or type(act).__name__).lower()
            if "silu" not in act_name and "swish" not in act_name:
                return None, False
        elif hidden_act not in ("swish", "silu"):
            return None, False
        wg = getattr(gp, "weight", None)
        wu = getattr(up, "weight", None)
        if not (
            torch.is_tensor(wg)
            and torch.is_tensor(wu)
            and wg.is_cuda
            and wu.is_cuda
            and wg.ndim == 2
            and wu.ndim == 2
            and wg.shape == wu.shape
            and wg.dtype == wu.dtype
            and wg.device == wu.device
        ):
            return None, False
        inter, hdim = int(wg.shape[0]), int(wg.shape[1])
        if inter <= 0 or hdim <= 0:
            return None, False
        try:
            cached_w = _FUSED_MLP_WEIGHT_CACHE.get(mlp)
        except TypeError:
            cached_w = None
        if cached_w is _FUSED_LAYER_SKIP:
            return None, False
        if cached_w is not None:
            return cached_w, False

        ckey = (type(mlp), hdim, inter, wg.dtype, wg.device)
        ok = class_ok_cache.get(ckey)
        if ok is None:
            try:
                gen = torch.Generator(device="cpu").manual_seed(41)
                px = torch.randn((2, 3, hdim), generator=gen, dtype=torch.float32).to(
                    device=wg.device, dtype=wg.dtype
                )
                orig_y = mlp(px).detach().float()
                w_probe = torch.cat([wg.data, wu.data], dim=0)
                fused_y = dp(triton_silu_and_mul(F.linear(px, w_probe))).detach().float()
                del w_probe, px
                tol = 6e-2 if wg.dtype == torch.bfloat16 else (2e-2 if wg.dtype == torch.float16 else 2e-3)
                orig_norm = float(orig_y.norm().clamp_min(1e-6).item())
                max_d = float((orig_y - fused_y).abs().max().item())
                rel_d = float((orig_y - fused_y).norm().item()) / orig_norm
                ok = (
                    bool(torch.isfinite(orig_y).all().item() and torch.isfinite(fused_y).all().item())
                    and max_d <= max(tol, 0.025 * float(orig_y.abs().max().item()))
                    and rel_d <= 0.015
                )
                del orig_y, fused_y
            except Exception as exc:
                if is_cuda_oom(exc):
                    clear_cuda(device)
                    return None, True
                ok = False
            class_ok_cache[ckey] = ok
        if not ok:
            try:
                _FUSED_MLP_WEIGHT_CACHE[mlp] = _FUSED_LAYER_SKIP
            except TypeError:
                pass
            return None, False

        try:
            w_gu = torch.empty((2 * inter, hdim), dtype=wg.dtype, device=wg.device)
            w_gu[:inter].copy_(wg.data)
            w_gu[inter:].copy_(wu.data)
            gp.weight.data = w_gu[:inter]
            up.weight.data = w_gu[inter:]
            del wg, wu
        except Exception as exc:
            if is_cuda_oom(exc):
                clear_cuda(device)
                return None, True
            return None, False
        try:
            _FUSED_MLP_WEIGHT_CACHE[mlp] = w_gu
        except TypeError:
            pass
        return w_gu, False

    @staticmethod
    def _pack_fused_gdn_weight(la: Any, *, device: Any) -> tuple[Any | None, bool]:
        """Pack GDN `(in_proj_qkv, in_proj_z, in_proj_b, in_proj_a)` into one contiguous matrix safely."""
        torch = _torch
        if torch is None:
            return None, False
        p_qkv = getattr(la, "in_proj_qkv", None)
        p_z = getattr(la, "in_proj_z", None)
        p_b = getattr(la, "in_proj_b", None)
        p_a = getattr(la, "in_proj_a", None)
        conv1d = getattr(la, "conv1d", None)
        a_log = getattr(la, "A_log", None)
        dt_bias = getattr(la, "dt_bias", None)
        out_proj = getattr(la, "out_proj", None)
        if any(x is None for x in (p_qkv, p_z, p_b, p_a, conv1d, a_log, dt_bias, out_proj)):
            return None, False
        if any(getattr(p, "bias", None) is not None for p in (p_qkv, p_z, p_b, p_a)):
            return None, False
        ws = [getattr(p, "weight", None) for p in (p_qkv, p_z, p_b, p_a)]
        if not all(torch.is_tensor(w) and w.is_cuda and w.ndim == 2 for w in ws):
            return None, False
        hdim = int(ws[0].shape[1])
        dt0, dev0 = ws[0].dtype, ws[0].device
        if not all(int(w.shape[1]) == hdim and w.dtype == dt0 and w.device == dev0 for w in ws):
            return None, False
        key_dim = int(getattr(la, "key_dim", 0) or 0)
        val_dim = int(getattr(la, "value_dim", 0) or 0)
        hk = int(getattr(la, "num_k_heads", 0) or 0)
        hv = int(getattr(la, "num_v_heads", 0) or 0)
        dk = int(getattr(la, "head_k_dim", 0) or 0)
        dv = int(getattr(la, "head_v_dim", 0) or 0)
        conv_dim = int(getattr(la, "conv_dim", 0) or 0)
        if (
            key_dim <= 0
            or val_dim <= 0
            or hk <= 0
            or hv <= 0
            or dk <= 0
            or dk > 256
            or dv <= 0
            or conv_dim != 2 * key_dim + val_dim
            or int(ws[0].shape[0]) != conv_dim
            or int(ws[1].shape[0]) != val_dim
            or int(ws[2].shape[0]) != hv
            or int(ws[3].shape[0]) != hv
        ):
            return None, False

        try:
            cached_w = _FUSED_GDN_WEIGHT_CACHE.get(la)
        except TypeError:
            cached_w = None
        if cached_w is _FUSED_LAYER_SKIP:
            return None, False
        if cached_w is not None:
            return cached_w, False

        d1 = conv_dim
        d2 = d1 + val_dim
        d3 = d2 + hv
        d4 = d3 + hv
        try:
            w_all = torch.empty((d4, hdim), dtype=dt0, device=dev0)
            w_all[:d1].copy_(ws[0].data)
            w_all[d1:d2].copy_(ws[1].data)
            w_all[d2:d3].copy_(ws[2].data)
            w_all[d3:d4].copy_(ws[3].data)
            p_qkv.weight.data = w_all[:d1]
            p_z.weight.data = w_all[d1:d2]
            p_b.weight.data = w_all[d2:d3]
            p_a.weight.data = w_all[d3:d4]
            ws.clear()
        except Exception as exc:
            ws.clear()
            if is_cuda_oom(exc):
                clear_cuda(device)
                return None, True
            return None, False
        try:
            _FUSED_GDN_WEIGHT_CACHE[la] = w_all
        except TypeError:
            pass
        return w_all, False

    @classmethod
    def prepack_fused_weights(cls, adapter: Any, device: Any) -> int:
        """Pre-pack SwiGLU & GDN projection weights BEFORE `t=0` pool sizing so zero post-pool weight copies occur."""
        torch = _torch
        if torch is None or getattr(device, "type", str(device)).lower() != "cuda":
            return 0
        packed = 0
        with torch.no_grad():
            try:
                from celeris.triton_conv1d import verify_triton_silu_and_mul

                can_swiglu = bool(verify_triton_silu_and_mul(device=device))
            except Exception:
                can_swiglu = False
            if can_swiglu:
                class_ok_cache: dict[tuple[Any, ...], bool] = {}
                stop_sw = False
                for layer in getattr(adapter, "layers", ()):
                    if stop_sw:
                        break
                    for attr in ("mlp", "shared_mlp", "ffn"):
                        mlp = getattr(layer, attr, None)
                        if mlp is None or _is_hooked_module(mlp, ignore_graph_safe=False):
                            continue
                        try:
                            already = _FUSED_MLP_WEIGHT_CACHE.get(mlp)
                        except TypeError:
                            already = None
                        w_gu, hit_oom = cls._pack_fused_swiglu_weight(
                            mlp, class_ok_cache=class_ok_cache, device=device
                        )
                        if hit_oom:
                            stop_sw = True
                            break
                        if w_gu is not None and already is None:
                            packed += 1

            if bool(getattr(adapter, "is_hybrid_attn", False)):
                try:
                    from celeris.triton_conv1d import verify_triton_causal_conv1d, verify_triton_recurrent_gdn

                    can_gdn = bool(
                        verify_triton_causal_conv1d(device=device) and verify_triton_recurrent_gdn(device=device)
                    )
                except Exception:
                    can_gdn = False
                if can_gdn:
                    for layer in getattr(adapter, "layers", ()):
                        la = getattr(layer, "linear_attn", None)
                        if la is None or _is_hooked_module(la, ignore_graph_safe=False):
                            continue
                        try:
                            already = _FUSED_GDN_WEIGHT_CACHE.get(la)
                        except TypeError:
                            already = None
                        w_all, hit_oom = cls._pack_fused_gdn_weight(la, device=device)
                        if hit_oom:
                            break
                        if w_all is not None and already is None:
                            packed += 1
        if packed > 0:
            clear_cuda(device)
        return packed

    def uninstall(self) -> None:
        """Restore all Liger, FLA, SwiGLU, GDN, and in-place decode hooks cleanly."""
        self.uninstall_liger()
        self.uninstall_fla_fusions()

    def _try_safe_liger_fusion(self) -> None:
        try:
            import inspect
            import torch  # type: ignore[import-not-found]
            from liger_kernel.transformers.rms_norm import LigerRMSNorm  # type: ignore[import-not-found]
        except Exception:
            return
        sig_params = set(inspect.signature(LigerRMSNorm.__init__).parameters.keys())
        supports_offset = "offset" in sig_params
        supports_casting = "casting_mode" in sig_params

        fused = 0
        probe_cache: dict[tuple[Any, Any, int], Any] = {}
        class_probe_cache: dict[tuple[type, int, float, Any, Any], dict[str, Any] | None] = {}
        norm_targets: list[tuple[Any, str]] = []
        for layer in self.adapter.layers:
            for n_attr in (
                "norm",
                "input_layernorm",
                "post_attention_layernorm",
                "post_feedforward_layernorm",
                "attn_norm",
                "mlp_norm",
                "mixer_norm",
                "ffn_norm",
            ):
                norm_targets.append((layer, n_attr))
            sa = getattr(layer, "self_attn", None) or getattr(layer, "attn", None)
            if sa is not None:
                norm_targets.append((sa, "q_norm"))
                norm_targets.append((sa, "k_norm"))
        norm_targets.append((self.adapter.inner, "norm"))
        norm_targets.append((self.adapter.inner, "norm_f"))

        with torch.no_grad():
            for parent, attr in norm_targets:
                mod = getattr(parent, attr, None)
                if mod is None or _is_hooked_module(mod, ignore_graph_safe=False) or not hasattr(mod, "weight"):
                    continue
                if (
                    getattr(mod, "_celeris_dtype_cast_target", None) is not None
                    or type(mod).__module__.startswith("fla.")
                ):
                    continue
                cls_low = type(mod).__name__.lower()
                if "rms" not in cls_low or "gated" in cls_low:
                    continue
                try:
                    fwd_params = inspect.signature(mod.forward).parameters
                    if "residual" in fwd_params or "prenorm" in fwd_params:
                        continue
                except (TypeError, ValueError):
                    pass
                w = getattr(mod, "weight", None)
                if not (torch.is_tensor(w) and w.ndim == 1):
                    continue
                try:
                    cached_ln = _LIGER_FUSED_CACHE.get(mod)
                    if cached_ln is _LIGER_SKIP:
                        continue
                    if cached_ln is not None:
                        cached_ln.weight = w
                        self.liger_originals.append((parent, attr, mod))
                        setattr(parent, attr, cached_ln)
                        fused += 1
                        continue
                except TypeError:
                    pass
                try:
                    hdim = int(w.shape[0])
                    eps = float(getattr(mod, "variance_epsilon", getattr(mod, "eps", 1e-6)))
                    ckey = (type(mod), hdim, eps, w.dtype, w.device)
                    if ckey in class_probe_cache:
                        win_kw = class_probe_cache[ckey]
                        if win_kw is None:
                            try:
                                _LIGER_FUSED_CACHE[mod] = _LIGER_SKIP
                            except TypeError:
                                pass
                            continue
                        chosen = LigerRMSNorm(hdim, eps=eps, **win_kw).to(device=w.device, dtype=w.dtype)
                        chosen.weight = w
                    else:
                        pkey = (w.device, w.dtype, hdim)
                        probe_x = probe_cache.get(pkey)
                        if probe_x is None:
                            gen = torch.Generator(device="cpu").manual_seed(0)
                            probe_x = torch.randn((2, 4, hdim), generator=gen, dtype=torch.float32).to(
                                device=w.device, dtype=w.dtype
                            )
                            probe_cache[pkey] = probe_x
                        orig_y = mod(probe_x).detach().float()
                        if not bool(torch.isfinite(orig_y).all().item()):
                            class_probe_cache[ckey] = None
                            continue
                        orig_norm = float(orig_y.norm().clamp_min(1e-6).item())

                        candidates: list[dict[str, Any]] = [{}]
                        if supports_offset:
                            cand_gemma: dict[str, Any] = {"offset": 1.0}
                            if supports_casting:
                                cand_gemma["casting_mode"] = "gemma"
                            candidates.append(cand_gemma)
                            if supports_casting:
                                candidates.append({"offset": 1.0, "casting_mode": "llama"})

                        chosen = None
                        win_kw = None
                        for kw in candidates:
                            ln = LigerRMSNorm(hdim, eps=eps, **kw).to(device=w.device, dtype=w.dtype)
                            ln.weight = w
                            ln_y = ln(probe_x).detach().float()
                            if not bool(torch.isfinite(ln_y).all().item()):
                                continue
                            max_d = float((orig_y - ln_y).abs().max().item())
                            rel_d = float((orig_y - ln_y).norm().item()) / orig_norm
                            tol = 3e-2 if w.dtype == torch.bfloat16 else (1e-2 if w.dtype == torch.float16 else 1e-3)
                            if max_d <= max(tol, 0.02 * float(orig_y.abs().max().item())) and rel_d <= 0.015:
                                chosen = ln
                                win_kw = kw
                                break
                        class_probe_cache[ckey] = win_kw
                        if chosen is None:
                            try:
                                _LIGER_FUSED_CACHE[mod] = _LIGER_SKIP
                            except TypeError:
                                pass
                            continue
                    try:
                        _LIGER_FUSED_CACHE[mod] = chosen
                    except TypeError:
                        pass
                    self.liger_originals.append((parent, attr, mod))
                    setattr(parent, attr, chosen)
                    fused += 1
                except Exception:
                    continue
        self.liger_fused_modules = fused

    def _try_safe_fla_gated_norm_fusion(self) -> None:
        torch = _torch
        if torch is None:
            try:
                import torch  # type: ignore[import-not-found]
            except Exception:
                return

        backend_kind = ""
        fused_fn: Any = None
        try:
            from celeris.triton_conv1d import triton_rms_norm_gated, verify_triton_rms_norm_gated

            if verify_triton_rms_norm_gated(device=self.device):
                backend_kind = "triton"
                fused_fn = triton_rms_norm_gated
        except Exception:
            fused_fn = None
        if fused_fn is None:
            fla_fn = _import_fla_rms_norm_gated()
            if fla_fn is not None:
                backend_kind = "fla"
                fused_fn = fla_fn
        if fused_fn is None:
            return

        targets: list[tuple[Any, str]] = []
        for layer in self.adapter.layers:
            la = getattr(layer, "linear_attn", None)
            if la is not None:
                targets.append((la, "norm"))
                targets.append((la, "o_norm"))
            mb = getattr(layer, "mamba", None)
            if mb is not None:
                targets.append((mb, "norm"))
            mx = getattr(layer, "mixer", None)
            if mx is not None:
                targets.append((mx, "norm"))

        if not targets:
            return

        class_ok_cache: dict[tuple[type, int, int | None, float, str, Any, Any], bool | None] = {}
        probe_cache: dict[tuple[Any, Any, int], tuple[Any, Any]] = {}
        with torch.no_grad():
            for parent, attr in targets:
                mod = getattr(parent, attr, None)
                if mod is None or _is_hooked_module(mod, ignore_graph_safe=False) or not hasattr(mod, "weight"):
                    continue
                if isinstance(mod, _FusedRMSNormGatedWrapper):
                    continue
                cls_low = type(mod).__name__.lower()
                if "norm" not in cls_low or "gate" not in cls_low:
                    continue
                w = getattr(mod, "weight", None)
                if not (torch.is_tensor(w) and w.ndim == 1 and w.is_cuda):
                    continue
                try:
                    cached = _FLA_NORM_FUSED_CACHE.get(mod)
                    if cached is _FLA_NORM_SKIP:
                        continue
                    if cached is not None:
                        cached.weight = w
                        self.fla_norm_originals.append((parent, attr, mod))
                        setattr(parent, attr, cached)
                        continue
                except TypeError:
                    pass
                try:
                    hdim = int(w.shape[0])
                    eps = float(getattr(mod, "variance_epsilon", getattr(mod, "eps", 1e-6)))
                    act = str(getattr(mod, "activation", "silu") or "silu")
                    gs_raw = getattr(mod, "group_size", None)
                    gs = int(gs_raw) if (isinstance(gs_raw, int) and 0 < gs_raw <= hdim and (hdim % gs_raw) == 0) else None
                    # `fla` backend does not accept arbitrary `group_size < hdim`; Triton backend handles all `group_size`!
                    if backend_kind != "triton" and gs is not None and gs != hdim:
                        continue
                    has_nbg = hasattr(mod, "norm_before_gate")
                    default_nbg = bool(getattr(mod, "norm_before_gate", True))
                    ckey = (type(mod), hdim, gs, eps, act, w.dtype, w.device)
                    if ckey in class_ok_cache:
                        win_nbg = class_ok_cache[ckey]
                        if win_nbg is None:
                            try:
                                _FLA_NORM_FUSED_CACHE[mod] = _FLA_NORM_SKIP
                            except TypeError:
                                pass
                            continue
                        wrapper = _FusedRMSNormGatedWrapper(
                            w, eps, act, fused_fn, backend=backend_kind, norm_before_gate=win_nbg, group_size=gs
                        )
                    else:
                        pkey = (w.device, w.dtype, hdim)
                        px_pg = probe_cache.get(pkey)
                        if px_pg is None:
                            gen = torch.Generator(device="cpu").manual_seed(7)
                            px = torch.randn((8, hdim), generator=gen, dtype=torch.float32).to(device=w.device, dtype=w.dtype)
                            pg = torch.randn((8, hdim), generator=gen, dtype=torch.float32).to(device=w.device, dtype=w.dtype)
                            px_pg = (px, pg)
                            probe_cache[pkey] = px_pg
                        px, pg = px_pg
                        orig_y = mod(px, pg).detach().float()
                        cand_nbgs = [default_nbg] if has_nbg else ([default_nbg, not default_nbg] if backend_kind == "triton" else [default_nbg])
                        wrapper = None
                        win_nbg = None
                        if bool(torch.isfinite(orig_y).all().item()):
                            orig_norm = float(orig_y.norm().clamp_min(1e-6).item())
                            tol = 4e-2 if w.dtype == torch.bfloat16 else (1.5e-2 if w.dtype == torch.float16 else 1e-3)
                            eff_tol = max(tol, 0.025 * float(orig_y.abs().max().item()))
                            for nbg_try in cand_nbgs:
                                cand_w = _FusedRMSNormGatedWrapper(
                                    w, eps, act, fused_fn, backend=backend_kind, norm_before_gate=nbg_try, group_size=gs
                                )
                                fused_y = cand_w(px, pg).detach().float()
                                if not bool(torch.isfinite(fused_y).all().item()):
                                    continue
                                max_d = float((orig_y - fused_y).abs().max().item())
                                rel_d = float((orig_y - fused_y).norm().item()) / orig_norm
                                if max_d <= eff_tol and rel_d <= 0.015:
                                    wrapper = cand_w
                                    win_nbg = nbg_try
                                    break
                        class_ok_cache[ckey] = win_nbg
                        if wrapper is None:
                            try:
                                _FLA_NORM_FUSED_CACHE[mod] = _FLA_NORM_SKIP
                            except TypeError:
                                pass
                            continue
                    try:
                        _FLA_NORM_FUSED_CACHE[mod] = wrapper
                    except TypeError:
                        pass
                    self.fla_norm_originals.append((parent, attr, mod))
                    setattr(parent, attr, wrapper)
                except Exception:
                    continue

    def _try_safe_fla_gdn_fusion(self) -> None:
        torch = _torch
        if torch is None:
            try:
                import torch  # type: ignore[import-not-found]
            except Exception:
                return

        gdn_modules: list[Any] = []
        seen_mod_ids: set[int] = set()
        for layer in self.adapter.layers:
            la = getattr(layer, "linear_attn", None)
            if la is None:
                continue
            if _is_hooked_module(la, ignore_graph_safe=False):
                return
            mn = getattr(type(la), "__module__", None)
            m = sys.modules.get(mn) if mn else None
            if m is not None and id(m) not in seen_mod_ids and hasattr(m, "torch_recurrent_gated_delta_rule"):
                seen_mod_ids.add(id(m))
                gdn_modules.append(m)
        if not gdn_modules:
            return

        _fla_chunk_gdr: Any = None
        _fla_rec_fwd: Any = None
        try:
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _fla_chunk_gdr  # type: ignore[import-not-found]
            from fla.ops.gated_delta_rule.fused_recurrent import (  # type: ignore[import-not-found]
                fused_recurrent_gated_delta_rule_fwd as _fla_rec_fwd,
            )
        except Exception:
            _fla_chunk_gdr = None
            _fla_rec_fwd = None

        _triton_rec_step: Any = None
        try:
            from celeris.triton_conv1d import (
                triton_recurrent_gated_delta_rule_step as _triton_rec_step,
                verify_triton_recurrent_gdn,
            )

            if not verify_triton_recurrent_gdn(device=self.device):
                _triton_rec_step = None
        except Exception:
            _triton_rec_step = None

        if _triton_rec_step is None and _fla_rec_fwd is None and _fla_chunk_gdr is None:
            return

        p0 = next(self.adapter.inner.parameters(), None)
        model_dt = p0.dtype if (p0 is not None and p0.is_floating_point()) else torch.bfloat16
        probe_key = (str(self.device), str(model_dt), str(getattr(gdn_modules[0], "__name__", "")))
        cached_probe = _FLA_GDN_PROBE_CACHE.get(probe_key)  # type: ignore[arg-type]
        if cached_probe is not None:
            rec_kind, chunk_ok = cached_probe
        else:
            rec_kind = ""
            chunk_ok = False
            ref_mod = gdn_modules[0]
            orig_rec_ref = getattr(ref_mod, "torch_recurrent_gated_delta_rule", None)
            orig_chunk_ref = getattr(ref_mod, "torch_chunk_gated_delta_rule", None)

            if _triton_rec_step is not None and callable(orig_rec_ref):
                with torch.no_grad():
                    try:
                        gen = torch.Generator(device="cpu").manual_seed(13)
                        q = torch.randn((2, 1, 2, 32), generator=gen, dtype=torch.float32).to(device=self.device, dtype=model_dt)
                        k = torch.randn((2, 1, 2, 32), generator=gen, dtype=torch.float32).to(device=self.device, dtype=model_dt)
                        v = torch.randn((2, 1, 4, 32), generator=gen, dtype=torch.float32).to(device=self.device, dtype=model_dt)
                        g = -torch.rand((2, 1, 4), generator=gen, dtype=torch.float32).to(device=self.device)
                        beta = torch.rand((2, 1, 4), generator=gen, dtype=torch.float32).to(device=self.device, dtype=model_dt)
                        h0_ref = torch.randn((2, 4, 32, 32), generator=gen, dtype=torch.float32).to(device=self.device)
                        h0_ip = h0_ref.clone()
                        o_ref, s_ref = orig_rec_ref(
                            q, k, v, g=g, beta=beta, initial_state=h0_ref, output_final_state=True, use_qk_l2norm_in_kernel=True
                        )
                        o_ip, s_ip = _triton_rec_step(
                            q, k, v, g=g, beta=beta, initial_state=h0_ip, output_final_state=True, use_qk_l2norm_in_kernel=True
                        )
                        tol = 5e-2 if model_dt == torch.bfloat16 else (2e-2 if model_dt == torch.float16 else 2e-3)
                        if (
                            s_ip is not None
                            and s_ip.data_ptr() == h0_ip.data_ptr()
                            and bool(torch.isfinite(o_ip).all().item())
                            and bool(torch.isfinite(s_ip).all().item())
                            and float((o_ip.float() - o_ref.float()).abs().max().item()) <= tol
                            and float((s_ip.float() - s_ref.float()).abs().max().item()) <= max(tol, 5e-3)
                        ):
                            rec_kind = "triton"
                    except Exception:
                        rec_kind = ""

            sm_safe = True
            try:
                maj, _minor = torch.cuda.get_device_capability(self.device)
                if maj >= 12:
                    import triton  # type: ignore[import-not-found]

                    tv_parts = tuple(int(p) for p in str(getattr(triton, "__version__", "0.0.0")).split(".")[:3] if p.isdigit())
                    if tv_parts < (3, 7, 1):
                        sm_safe = False
            except Exception:
                sm_safe = True

            if sm_safe:
                with torch.no_grad():
                    gen = torch.Generator(device="cpu").manual_seed(13)
                    if not rec_kind and _fla_rec_fwd is not None and callable(orig_rec_ref):
                        try:
                            q = torch.randn((2, 1, 2, 32), generator=gen, dtype=torch.float32).to(device=self.device, dtype=model_dt)
                            k = torch.randn((2, 1, 2, 32), generator=gen, dtype=torch.float32).to(device=self.device, dtype=model_dt)
                            v = torch.randn((2, 1, 4, 32), generator=gen, dtype=torch.float32).to(device=self.device, dtype=model_dt)
                            g = -torch.rand((2, 1, 4), generator=gen, dtype=torch.float32).to(device=self.device)
                            beta = torch.rand((2, 1, 4), generator=gen, dtype=torch.float32).to(device=self.device, dtype=model_dt)
                            h0_ref = torch.randn((2, 4, 32, 32), generator=gen, dtype=torch.float32).to(device=self.device)
                            h0_ip = h0_ref.clone()
                            o_ref, s_ref = orig_rec_ref(
                                q, k, v, g=g, beta=beta, initial_state=h0_ref, output_final_state=True, use_qk_l2norm_in_kernel=True
                            )
                            o_ip, s_ip = _fla_rec_fwd(
                                q=q, k=k, v=v, g=g, beta=beta,
                                initial_state=h0_ip, output_final_state=True, inplace_final_state=True,
                                use_qk_l2norm_in_kernel=True,
                            )
                            tol = 5e-2 if model_dt == torch.bfloat16 else (2e-2 if model_dt == torch.float16 else 2e-3)
                            if (
                                s_ip is not None
                                and s_ip.data_ptr() == h0_ip.data_ptr()
                                and bool(torch.isfinite(o_ip).all().item())
                                and bool(torch.isfinite(s_ip).all().item())
                                and float((o_ip.float() - o_ref.float()).abs().max().item()) <= tol
                                and float((s_ip.float() - s_ref.float()).abs().max().item()) <= max(tol, 5e-3)
                            ):
                                rec_kind = "fla"
                        except Exception:
                            rec_kind = ""
                    if _fla_chunk_gdr is not None and callable(orig_chunk_ref):
                        try:
                            q = torch.randn((2, 8, 2, 32), generator=gen, dtype=torch.float32).to(device=self.device, dtype=model_dt)
                            k = torch.randn((2, 8, 2, 32), generator=gen, dtype=torch.float32).to(device=self.device, dtype=model_dt)
                            v = torch.randn((2, 8, 4, 32), generator=gen, dtype=torch.float32).to(device=self.device, dtype=model_dt)
                            g = -torch.rand((2, 8, 4), generator=gen, dtype=torch.float32).to(device=self.device)
                            beta = torch.rand((2, 8, 4), generator=gen, dtype=torch.float32).to(device=self.device, dtype=model_dt)
                            o_ref, s_ref = orig_chunk_ref(
                                q, k, v, g=g, beta=beta, initial_state=None, output_final_state=True, use_qk_l2norm_in_kernel=True
                            )
                            o_fla, s_fla = _fla_chunk_gdr(
                                q, k, v, g=g, beta=beta, initial_state=None, output_final_state=True, use_qk_l2norm_in_kernel=True
                            )
                            tol = 6e-2 if model_dt == torch.bfloat16 else (2e-2 if model_dt == torch.float16 else 3e-3)
                            if (
                                s_fla is not None
                                and bool(torch.isfinite(o_fla).all().item())
                                and bool(torch.isfinite(s_fla).all().item())
                                and float((o_fla.float() - o_ref.float()).abs().max().item()) <= tol
                                and float((s_fla.float() - s_ref.float()).abs().max().item()) <= max(tol, 1e-2)
                            ):
                                chunk_ok = True
                        except Exception:
                            chunk_ok = False
            _FLA_GDN_PROBE_CACHE[probe_key] = (rec_kind, chunk_ok)  # type: ignore[index]

        if not (rec_kind or chunk_ok):
            return

        for m in gdn_modules:
            if rec_kind and hasattr(m, "torch_recurrent_gated_delta_rule"):
                orig_rec = getattr(m, "torch_recurrent_gated_delta_rule")
                if not getattr(orig_rec, "_celeris_fla_inplace_wrapped", False):

                    def _make_inplace_rec(orig_fn: Any, kind: str) -> Callable[..., Any]:
                        def _inplace_rec(
                            query: Any,
                            key: Any,
                            value: Any,
                            g: Any = None,
                            beta: Any = None,
                            initial_state: Any = None,
                            output_final_state: bool = False,
                            use_qk_l2norm_in_kernel: bool = False,
                            **kwargs: Any,
                        ) -> tuple[Any, Any]:
                            if (
                                not needs_autograd()
                                and query.is_cuda
                                and int(query.shape[1]) == 1
                                and initial_state is not None
                                and output_final_state
                                and g is not None
                                and beta is not None
                                and kwargs.get("cu_seqlens") is None
                            ):
                                if kind == "triton" and _triton_rec_step is not None and int(query.shape[3]) <= 256:
                                    return _triton_rec_step(
                                        query,
                                        key,
                                        value,
                                        g=g,
                                        beta=beta,
                                        initial_state=initial_state,
                                        output_final_state=True,
                                        use_qk_l2norm_in_kernel=bool(use_qk_l2norm_in_kernel),
                                    )
                                if (
                                    kind == "fla"
                                    and _fla_rec_fwd is not None
                                    and initial_state.is_contiguous()
                                    and initial_state.dtype == torch.float32
                                ):
                                    return _fla_rec_fwd(
                                        q=query if query.is_contiguous() else query.contiguous(),
                                        k=key if key.is_contiguous() else key.contiguous(),
                                        v=value if value.is_contiguous() else value.contiguous(),
                                        g=g if g.is_contiguous() else g.contiguous(),
                                        beta=beta if beta.is_contiguous() else beta.contiguous(),
                                        initial_state=initial_state,
                                        output_final_state=True,
                                        inplace_final_state=True,
                                        use_qk_l2norm_in_kernel=bool(use_qk_l2norm_in_kernel),
                                    )
                            return orig_fn(
                                query,
                                key,
                                value,
                                g=g,
                                beta=beta,
                                initial_state=initial_state,
                                output_final_state=output_final_state,
                                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                                **kwargs,
                            )

                        _inplace_rec._celeris_fla_inplace_wrapped = True  # type: ignore[attr-defined]
                        return _inplace_rec

                    wrapped_rec = _make_inplace_rec(orig_rec, rec_kind)
                    self.fla_gdn_originals.append((m, "torch_recurrent_gated_delta_rule", orig_rec))
                    setattr(m, "torch_recurrent_gated_delta_rule", wrapped_rec)

            if chunk_ok and hasattr(m, "torch_chunk_gated_delta_rule"):
                orig_ch = getattr(m, "torch_chunk_gated_delta_rule")
                if not getattr(orig_ch, "_celeris_fla_chunk_wrapped", False):

                    def _make_local_chunk(orig_fn: Any) -> Callable[..., Any]:
                        def _local_chunk(
                            query: Any,
                            key: Any,
                            value: Any,
                            g: Any = None,
                            beta: Any = None,
                            initial_state: Any = None,
                            output_final_state: bool = False,
                            use_qk_l2norm_in_kernel: bool = False,
                            **kwargs: Any,
                        ) -> tuple[Any, Any]:
                            if query.is_cuda and not needs_autograd(query, key, value, g, beta, initial_state):
                                try:
                                    return _fla_chunk_gdr(
                                        query if query.is_contiguous() else query.contiguous(),
                                        key if key.is_contiguous() else key.contiguous(),
                                        value if value.is_contiguous() else value.contiguous(),
                                        g=(g if g.is_contiguous() else g.contiguous()) if g is not None else None,
                                        beta=(beta if beta.is_contiguous() else beta.contiguous()) if beta is not None else None,
                                        initial_state=initial_state,
                                        output_final_state=output_final_state,
                                        use_qk_l2norm_in_kernel=bool(use_qk_l2norm_in_kernel),
                                        cu_seqlens=kwargs.get("cu_seqlens"),
                                    )
                                except Exception:
                                    pass
                            return orig_fn(
                                query,
                                key,
                                value,
                                g=g,
                                beta=beta,
                                initial_state=initial_state,
                                output_final_state=output_final_state,
                                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                                **kwargs,
                            )

                        _local_chunk._celeris_fla_chunk_wrapped = True  # type: ignore[attr-defined]
                        return _local_chunk

                    wrapped_ch = _make_local_chunk(orig_ch)
                    self.fla_gdn_originals.append((m, "torch_chunk_gated_delta_rule", orig_ch))
                    setattr(m, "torch_chunk_gated_delta_rule", wrapped_ch)

    def _try_safe_fused_swiglu_mlp(self) -> None:
        torch = _torch
        if torch is None:
            try:
                import torch  # type: ignore[import-not-found]
            except Exception:
                return
        import torch.nn.functional as F  # type: ignore[import-not-found]

        try:
            from celeris.triton_conv1d import triton_silu_and_mul, verify_triton_silu_and_mul

            if not verify_triton_silu_and_mul(device=self.device):
                return
        except Exception:
            return

        class_ok_cache: dict[tuple[type, int, int, Any, Any], bool] = {}
        with torch.no_grad():
            for layer in self.adapter.layers:
                for attr in ("mlp", "shared_mlp", "ffn"):
                    mlp = getattr(layer, attr, None)
                    if mlp is None or _is_hooked_module(mlp, ignore_graph_safe=False):
                        continue
                    orig_fwd_attr = _unwrap_fused_forward(mlp)
                    w_gu, hit_oom = self._pack_fused_swiglu_weight(
                        mlp, class_ok_cache=class_ok_cache, device=self.device
                    )
                    if hit_oom:
                        return
                    if w_gu is None:
                        continue
                    dp = getattr(mlp, "down_proj", None)
                    if dp is None:
                        continue

                    orig_bound_fwd = mlp.forward
                    susp_flag = self.fused_layers_suspended
                    w_box: list[Any] = [w_gu]

                    def _make_fused_mlp_fwd(
                        w_ref: list[Any], down_p: Any, orig_fn: Any, susp: list[bool]
                    ) -> Callable[..., Any]:
                        def _fused_mlp_fwd(x: Any, *args: Any, **kwargs: Any) -> Any:
                            w_fused = w_ref[0]
                            if susp[0] or w_fused is None or args or kwargs or needs_autograd():
                                return orig_fn(x, *args, **kwargs)
                            return down_p(triton_silu_and_mul(F.linear(x, w_fused)))

                        return _fused_mlp_fwd

                    wrapped_mlp = _make_fused_mlp_fwd(w_box, dp, orig_bound_fwd, susp_flag)
                    wrapped_mlp._celeris_fused_wrapper = True  # type: ignore[attr-defined]
                    wrapped_mlp._celeris_orig_fwd_attr = orig_fwd_attr  # type: ignore[attr-defined]
                    wrapped_mlp._celeris_w_box = w_box  # type: ignore[attr-defined]
                    self.fused_layer_originals.append((mlp, orig_fwd_attr))
                    self.fused_layer_wrappers.append((mlp, wrapped_mlp, w_box))
                    mlp.__dict__["forward"] = wrapped_mlp

    def _try_safe_fused_gdn_layers(self) -> None:
        torch = _torch
        if torch is None:
            try:
                import torch  # type: ignore[import-not-found]
            except Exception:
                return
        import torch.nn.functional as F  # type: ignore[import-not-found]

        try:
            from celeris.triton_conv1d import (
                triton_causal_conv1d_update,
                triton_recurrent_gated_delta_rule_step,
                verify_triton_causal_conv1d,
                verify_triton_recurrent_gdn,
            )

            if not (verify_triton_causal_conv1d(device=self.device) and verify_triton_recurrent_gdn(device=self.device)):
                return
        except Exception:
            return

        with torch.no_grad():
            for layer in self.adapter.layers:
                la = getattr(layer, "linear_attn", None)
                if la is None or _is_hooked_module(la, ignore_graph_safe=False):
                    continue
                w_all, hit_oom = self._pack_fused_gdn_weight(la, device=self.device)
                if hit_oom:
                    return
                if w_all is None:
                    continue
                key_dim = int(getattr(la, "key_dim", 0) or 0)
                val_dim = int(getattr(la, "value_dim", 0) or 0)
                hk = int(getattr(la, "num_k_heads", 0) or 0)
                hv = int(getattr(la, "num_v_heads", 0) or 0)
                dk = int(getattr(la, "head_k_dim", 0) or 0)
                dv = int(getattr(la, "head_v_dim", 0) or 0)
                conv_dim = int(getattr(la, "conv_dim", 0) or 0)

                orig_fwd_attr = _unwrap_fused_forward(la)
                orig_bound_fwd = la.forward
                susp_flag = self.fused_layers_suspended
                w_box: list[Any] = [w_all]

                def _make_fused_gdn_fwd(
                    mod_la: Any,
                    orig_fn: Any,
                    w_ref: list[Any],
                    c_dim: int,
                    v_dim: int,
                    k_dim: int,
                    n_hk: int,
                    n_hv: int,
                    h_dk: int,
                    h_dv: int,
                    susp: list[bool],
                ) -> Callable[..., Any]:
                    s_z = c_dim
                    s_b = c_dim + v_dim
                    s_a = s_b + n_hv
                    s_k = k_dim
                    s_v = 2 * k_dim
                    layer_i = int(mod_la.layer_idx)
                    act_s = getattr(mod_la, "activation", "silu")
                    conv_mod = mod_la.conv1d
                    out_p = mod_la.out_proj
                    a_log_p = mod_la.A_log
                    dt_bias_p = mod_la.dt_bias

                    def _fused_gdn_fwd(
                        hidden_states: Any,
                        cache: Any | None = None,
                        attention_mask: Any | None = None,
                        **kwargs: Any,
                    ) -> Any:
                        w_fused = w_ref[0]
                        if susp[0] or w_fused is None or needs_autograd():
                            return orig_fn(hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)
                        eff_cache = cache if cache is not None else kwargs.get("past_key_values")
                        seq_l = int(hidden_states.shape[1])
                        if (
                            eff_cache is not None
                            and attention_mask is None
                            and 1 <= seq_l <= 8
                            and hidden_states.is_cuda
                            and (
                                getattr(eff_cache, "_is_static_graph_cache", False)
                                or hasattr(eff_cache, "current_rec_capacity")
                            )
                            and hasattr(eff_cache, "increase_count")
                            and not (hasattr(eff_cache, "is_recording_past") and eff_cache.is_recording_past(layer_i))
                        ):
                            rec_state = eff_cache.get_recurrent_state(layer_i, state_idx=0)
                            conv_state = eff_cache.get_conv_state(layer_i, state_idx=0)
                            if rec_state is not None and conv_state is not None:
                                bsz = int(hidden_states.shape[0])
                                proj = F.linear(hidden_states, w_fused)
                                conv_w = conv_mod.weight.squeeze(1)
                                if seq_l == 1:
                                    qkv_in = proj[:, :, :c_dim].transpose(1, 2)
                                    z_in = proj[:, :, s_z:s_b]
                                    b_in = proj[:, :, s_b:s_a]
                                    a_in = proj[:, :, s_a:]

                                    eff_cache.increase_count(layer_i, 0)
                                    conv_out = triton_causal_conv1d_update(
                                        qkv_in, conv_state, conv_w, conv_mod.bias, activation=act_s
                                    ).transpose(1, 2)

                                    q = conv_out[:, :, :s_k].view(bsz, 1, n_hk, h_dk)
                                    k = conv_out[:, :, s_k:s_v].view(bsz, 1, n_hk, h_dk)
                                    v = conv_out[:, :, s_v:].view(bsz, 1, n_hv, h_dv)

                                    core_out, _ = triton_recurrent_gated_delta_rule_step(
                                        q,
                                        k,
                                        v,
                                        a_in,
                                        b_in,
                                        rec_state,
                                        output_final_state=True,
                                        use_qk_l2norm_in_kernel=True,
                                        a_log=a_log_p,
                                        dt_bias=dt_bias_p,
                                    )
                                    norm_out = mod_la.norm(
                                        core_out.reshape(-1, h_dv),
                                        z_in.reshape(-1, h_dv),
                                    )
                                    return out_p(norm_out.reshape(bsz, 1, v_dim))
                                qkv_all = proj[:, :, :c_dim]
                                z_in = proj[:, :, s_z:s_b]
                                b_all = proj[:, :, s_b:s_a]
                                a_all = proj[:, :, s_a:]
                                co_list: list[Any] = []
                                for t_i in range(seq_l):
                                    eff_cache.increase_count(layer_i, 0)
                                    c_out_t = triton_causal_conv1d_update(
                                        qkv_all[:, t_i : t_i + 1, :].transpose(1, 2),
                                        conv_state,
                                        conv_w,
                                        conv_mod.bias,
                                        activation=act_s,
                                    ).transpose(1, 2)
                                    q_t = c_out_t[:, :, :s_k].view(bsz, 1, n_hk, h_dk)
                                    k_t = c_out_t[:, :, s_k:s_v].view(bsz, 1, n_hk, h_dk)
                                    v_t = c_out_t[:, :, s_v:].view(bsz, 1, n_hv, h_dv)
                                    co_t, _ = triton_recurrent_gated_delta_rule_step(
                                        q_t,
                                        k_t,
                                        v_t,
                                        a_all[:, t_i : t_i + 1, :],
                                        b_all[:, t_i : t_i + 1, :],
                                        rec_state,
                                        output_final_state=True,
                                        use_qk_l2norm_in_kernel=True,
                                        a_log=a_log_p,
                                        dt_bias=dt_bias_p,
                                    )
                                    co_list.append(co_t)
                                core_out = torch.cat(co_list, dim=1)
                                norm_out = mod_la.norm(
                                    core_out.reshape(-1, h_dv),
                                    z_in.reshape(-1, h_dv),
                                )
                                return out_p(norm_out.reshape(bsz, seq_l, v_dim))
                        return orig_fn(hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)

                    return _fused_gdn_fwd

                wrapped_gdn = _make_fused_gdn_fwd(
                    la, orig_bound_fwd, w_box, conv_dim, val_dim, key_dim, hk, hv, dk, dv, susp_flag
                )
                wrapped_gdn._celeris_fused_wrapper = True  # type: ignore[attr-defined]
                wrapped_gdn._celeris_orig_fwd_attr = orig_fwd_attr  # type: ignore[attr-defined]
                wrapped_gdn._celeris_w_box = w_box  # type: ignore[attr-defined]
                self.fused_layer_originals.append((la, orig_fwd_attr))
                self.fused_layer_wrappers.append((la, wrapped_gdn, w_box))
                la.__dict__["forward"] = wrapped_gdn

    def _try_safe_fla_inplace_decode_hooks(self) -> None:
        torch = _torch
        if torch is None:
            try:
                import torch  # type: ignore[import-not-found]
            except Exception:
                return

        owner_mods: dict[str, Any] = {}
        for layer in self.adapter.layers:
            if _is_hooked_module(layer, ignore_graph_safe=False):
                return
            for obj in (
                layer,
                getattr(layer, "attn", None),
                getattr(layer, "mixer", None),
                getattr(layer, "ffn", None),
            ):
                if obj is None:
                    continue
                mn = getattr(type(obj), "__module__", None)
                if mn and mn.startswith("fla.") and mn in sys.modules:
                    owner_mods[mn] = sys.modules[mn]
        if not owner_mods:
            return

        susp_flag = self.fused_layers_suspended
        patched_pairs: set[tuple[int, str]] = {(id(m), a) for m, a, _ in self.fla_gdn_originals}

        def _install_mod_patch(mod: Any, attr: str, wrapper: Any) -> None:
            key = (id(mod), attr)
            if key in patched_pairs:
                return
            orig = getattr(mod, attr, None)
            if orig is None or getattr(orig, "_celeris_fla_inplace_decode", False):
                return
            setattr(wrapper, "_celeris_fla_inplace_decode", True)
            self.fla_gdn_originals.append((mod, attr, orig))
            setattr(mod, attr, wrapper)
            patched_pairs.add(key)

        if "fla.layers.kda" in owner_mods:
            try:
                from fla.ops.kda.fused_recurrent import fused_recurrent_kda_fwd as _kda_fwd  # type: ignore[import-not-found]

                mod_kda = owner_mods["fla.layers.kda"]
                orig_kda = getattr(mod_kda, "fused_recurrent_kda", None)
                if callable(orig_kda) and not getattr(orig_kda, "_celeris_fla_inplace_decode", False):
                    def _inplace_kda(
                        q: Any,
                        k: Any,
                        v: Any,
                        g: Any,
                        beta: Any,
                        A_log: Any = None,
                        dt_bias: Any = None,
                        scale: float | None = None,
                        initial_state: Any = None,
                        output_final_state: bool = False,
                        use_qk_l2norm_in_kernel: bool = False,
                        use_gate_in_kernel: bool = False,
                        use_beta_sigmoid_in_kernel: bool = False,
                        allow_neg_eigval: bool = False,
                        lower_bound: float | None = None,
                        state_v_first: bool = False,
                        cu_seqlens: Any = None,
                        **kwargs: Any,
                    ) -> tuple[Any, Any]:
                        if (
                            not susp_flag[0]
                            and not torch.is_grad_enabled()
                            and not kwargs
                            and q.is_cuda
                            and int(q.shape[1]) == 1
                            and cu_seqlens is None
                            and output_final_state
                            and initial_state is not None
                            and initial_state.is_cuda
                            and initial_state.is_contiguous()
                            and initial_state.dtype == torch.float32
                        ):
                            eff_scale = (k.shape[-1] ** -0.5) if scale is None else scale
                            return _kda_fwd(
                                q=q,
                                k=k,
                                v=v,
                                g=g,
                                beta=beta,
                                A_log=A_log,
                                dt_bias=dt_bias,
                                scale=eff_scale,
                                initial_state=initial_state,
                                output_final_state=True,
                                inplace_final_state=True,
                                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                                use_gate_in_kernel=use_gate_in_kernel,
                                use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
                                allow_neg_eigval=allow_neg_eigval,
                                lower_bound=lower_bound,
                                state_v_first=state_v_first,
                                cu_seqlens=None,
                            )
                        return orig_kda(
                            q=q,
                            k=k,
                            v=v,
                            g=g,
                            beta=beta,
                            A_log=A_log,
                            dt_bias=dt_bias,
                            scale=scale,
                            initial_state=initial_state,
                            output_final_state=output_final_state,
                            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                            use_gate_in_kernel=use_gate_in_kernel,
                            use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
                            allow_neg_eigval=allow_neg_eigval,
                            lower_bound=lower_bound,
                            state_v_first=state_v_first,
                            cu_seqlens=cu_seqlens,
                            **kwargs,
                        )

                    _install_mod_patch(mod_kda, "fused_recurrent_kda", _inplace_kda)
            except Exception:
                pass

        if "fla.layers.gated_deltanet" in owner_mods:
            try:
                from fla.ops.gated_delta_rule.fused_recurrent import (  # type: ignore[import-not-found]
                    fused_recurrent_gated_delta_rule_fwd as _gdn_fwd,
                )

                mod_gdn = owner_mods["fla.layers.gated_deltanet"]
                orig_gdn = getattr(mod_gdn, "fused_recurrent_gated_delta_rule", None)
                if callable(orig_gdn) and not getattr(orig_gdn, "_celeris_fla_inplace_decode", False):
                    def _inplace_fla_gdn(
                        q: Any,
                        k: Any,
                        v: Any,
                        g: Any = None,
                        gk: Any = None,
                        gv: Any = None,
                        beta: Any = None,
                        scale: float | None = None,
                        initial_state: Any = None,
                        output_final_state: bool = False,
                        use_qk_l2norm_in_kernel: bool = False,
                        use_gate_in_kernel: bool = False,
                        A_log: Any = None,
                        dt_bias: Any = None,
                        use_beta_sigmoid_in_kernel: bool = False,
                        allow_neg_eigval: bool = False,
                        state_v_first: bool = False,
                        cu_seqlens: Any = None,
                        **kwargs: Any,
                    ) -> tuple[Any, Any]:
                        if (
                            not susp_flag[0]
                            and not torch.is_grad_enabled()
                            and not kwargs
                            and q.is_cuda
                            and int(q.shape[1]) == 1
                            and cu_seqlens is None
                            and output_final_state
                            and initial_state is not None
                            and initial_state.is_cuda
                            and initial_state.is_contiguous()
                            and initial_state.dtype == torch.float32
                        ):
                            eff_scale = (k.shape[-1] ** -0.5) if scale is None else scale
                            eff_beta = torch.ones_like(v[..., 0]) if beta is None else beta
                            eff_a = A_log if use_gate_in_kernel else None
                            eff_dtb = dt_bias if use_gate_in_kernel else None
                            return _gdn_fwd(
                                q=q,
                                k=k,
                                v=v,
                                g=g,
                                gk=gk,
                                gv=gv,
                                beta=eff_beta,
                                A_log=eff_a,
                                dt_bias=eff_dtb,
                                scale=eff_scale,
                                initial_state=initial_state,
                                output_final_state=True,
                                inplace_final_state=True,
                                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                                use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
                                allow_neg_eigval=allow_neg_eigval,
                                state_v_first=state_v_first,
                                cu_seqlens=None,
                            )
                        return orig_gdn(
                            q=q,
                            k=k,
                            v=v,
                            g=g,
                            gk=gk,
                            gv=gv,
                            beta=beta,
                            scale=scale,
                            initial_state=initial_state,
                            output_final_state=output_final_state,
                            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                            use_gate_in_kernel=use_gate_in_kernel,
                            A_log=A_log,
                            dt_bias=dt_bias,
                            use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
                            allow_neg_eigval=allow_neg_eigval,
                            state_v_first=state_v_first,
                            cu_seqlens=cu_seqlens,
                            **kwargs,
                        )

                    _install_mod_patch(mod_gdn, "fused_recurrent_gated_delta_rule", _inplace_fla_gdn)
            except Exception:
                pass

        if "fla.layers.delta_net" in owner_mods:
            try:
                from fla.modules.l2norm import l2norm_fwd as _l2norm_fwd  # type: ignore[import-not-found]
                from fla.ops.delta_rule.fused_recurrent import (  # type: ignore[import-not-found]
                    fused_recurrent_delta_rule_fwd as _dr_fwd,
                )

                mod_dr = owner_mods["fla.layers.delta_net"]
                orig_dr = getattr(mod_dr, "fused_recurrent_delta_rule", None)
                if callable(orig_dr) and not getattr(orig_dr, "_celeris_fla_inplace_decode", False):
                    def _inplace_fla_dr(
                        q: Any,
                        k: Any,
                        v: Any,
                        beta: Any = None,
                        scale: float | None = None,
                        initial_state: Any = None,
                        output_final_state: bool = False,
                        use_qk_l2norm_in_kernel: bool = False,
                        cu_seqlens: Any = None,
                    ) -> tuple[Any, Any]:
                        if (
                            not susp_flag[0]
                            and not torch.is_grad_enabled()
                            and q.is_cuda
                            and int(q.shape[1]) == 1
                            and cu_seqlens is None
                            and output_final_state
                            and initial_state is not None
                            and initial_state.is_cuda
                            and initial_state.is_contiguous()
                            and initial_state.dtype == torch.float32
                        ):
                            eff_scale = (k.shape[-1] ** -0.5) if scale is None else scale
                            eff_beta = torch.ones_like(q[..., 0]) if beta is None else beta
                            eff_q, eff_k = q, k
                            if use_qk_l2norm_in_kernel:
                                eff_q, _ = _l2norm_fwd(eff_q)
                                eff_k, _ = _l2norm_fwd(eff_k)
                            o, _u, final_st = _dr_fwd(
                                q=eff_q,
                                k=eff_k,
                                v=v,
                                beta=eff_beta,
                                scale=eff_scale,
                                initial_state=initial_state,
                                output_final_state=True,
                                inplace_final_state=True,
                                cu_seqlens=None,
                            )
                            return o, final_st
                        return orig_dr(
                            q=q,
                            k=k,
                            v=v,
                            beta=beta,
                            scale=scale,
                            initial_state=initial_state,
                            output_final_state=output_final_state,
                            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                            cu_seqlens=cu_seqlens,
                        )

                    _install_mod_patch(mod_dr, "fused_recurrent_delta_rule", _inplace_fla_dr)
            except Exception:
                pass

        if "fla.layers.comba" in owner_mods:
            try:
                from fla.ops.comba.fused_recurrent import fused_recurrent_comba_fwd as _comba_fwd  # type: ignore[import-not-found]

                mod_cb = owner_mods["fla.layers.comba"]
                orig_cb = getattr(mod_cb, "fused_recurrent_comba", None)
                if callable(orig_cb) and not getattr(orig_cb, "_celeris_fla_inplace_decode", False):
                    def _inplace_fla_comba(
                        q: Any,
                        k: Any,
                        p: Any,
                        v: Any,
                        g: Any,
                        beta: Any = None,
                        scale: float | None = None,
                        initial_state: Any = None,
                        output_final_state: bool = False,
                        use_qk_l2norm_in_kernel: bool = False,
                        cu_seqlens: Any = None,
                    ) -> tuple[Any, Any]:
                        if (
                            not susp_flag[0]
                            and not torch.is_grad_enabled()
                            and q.is_cuda
                            and int(q.shape[1]) == 1
                            and cu_seqlens is None
                            and output_final_state
                            and initial_state is not None
                            and initial_state.is_cuda
                            and initial_state.is_contiguous()
                            and initial_state.dtype == torch.float32
                        ):
                            eff_scale = (k.shape[-1] ** -0.5) if scale is None else scale
                            eff_beta = torch.ones_like(v[..., 0]) if beta is None else beta
                            eff_p = k if p is None else p
                            return _comba_fwd(
                                q=q,
                                k=k,
                                v=v,
                                p=eff_p,
                                g=g,
                                beta=eff_beta,
                                scale=eff_scale,
                                initial_state=initial_state,
                                output_final_state=True,
                                inplace_final_state=True,
                                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                                cu_seqlens=None,
                            )
                        return orig_cb(
                            q=q,
                            k=k,
                            p=p,
                            v=v,
                            g=g,
                            beta=beta,
                            scale=scale,
                            initial_state=initial_state,
                            output_final_state=output_final_state,
                            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                            cu_seqlens=cu_seqlens,
                        )

                    _install_mod_patch(mod_cb, "fused_recurrent_comba", _inplace_fla_comba)
            except Exception:
                pass

        ts_target_mods = [m for m in owner_mods.values() if hasattr(m, "token_shift")]
        if ts_target_mods and _verify_triton_token_shift_step1(self.device):
            for extra_mn in ("fla.modules.token_shift", "fla.modules.token_shift.ops"):
                em = sys.modules.get(extra_mn)
                if em is not None and hasattr(em, "token_shift") and em not in ts_target_mods:
                    ts_target_mods.append(em)
            for mod_ts in ts_target_mods:
                orig_ts = getattr(mod_ts, "token_shift", None)
                if callable(orig_ts) and not getattr(orig_ts, "_celeris_fla_inplace_decode", False):
                    def _make_ts_wrap(orig_fn: Any) -> Any:
                        def _inplace_token_shift(
                            x: Any,
                            cu_seqlens: Any = None,
                            cache: Any = None,
                            output_cache: bool = False,
                            chunk_indices: Any = None,
                            cu_seqlens_cpu: Any = None,
                            cp_context: Any = None,
                        ) -> Any:
                            if (
                                not susp_flag[0]
                                and not torch.is_grad_enabled()
                                and x.is_cuda
                                and x.ndim == 3
                                and int(x.shape[1]) == 1
                                and cache is not None
                                and output_cache
                                and cu_seqlens is None
                                and cp_context is None
                                and cache.is_cuda
                                and cache.ndim == 2
                                and cache.is_contiguous()
                                and int(cache.shape[0]) == int(x.shape[0])
                                and int(cache.shape[1]) == int(x.shape[2])
                            ):
                                return _run_triton_token_shift_step1_inplace(x, cache)
                            return orig_fn(
                                x=x,
                                cu_seqlens=cu_seqlens,
                                cache=cache,
                                output_cache=output_cache,
                                chunk_indices=chunk_indices,
                                cu_seqlens_cpu=cu_seqlens_cpu,
                                cp_context=cp_context,
                            )

                        return _inplace_token_shift

                    _install_mod_patch(mod_ts, "token_shift", _make_ts_wrap(orig_ts))

        if "fla.layers.rwkv7" in owner_mods and _verify_triton_rwkv7_decode_inplace(self.device):
            r7_mods = [owner_mods["fla.layers.rwkv7"]]
            for extra_mn in ("fla.ops.rwkv7.fused_recurrent", "fla.ops.rwkv7"):
                em = sys.modules.get(extra_mn)
                if em is not None and hasattr(em, "fused_mul_recurrent_rwkv7") and em not in r7_mods:
                    r7_mods.append(em)
            for mod_r7 in r7_mods:
                orig_r7 = getattr(mod_r7, "fused_mul_recurrent_rwkv7", None)
                if callable(orig_r7) and not getattr(orig_r7, "_celeris_fla_inplace_decode", False):
                    def _make_r7_wrap(orig_fn: Any) -> Any:
                        def _inplace_rwkv7(
                            r: Any,
                            w: Any,
                            k: Any,
                            v: Any,
                            kk: Any,
                            a: Any,
                            scale: float = 1.0,
                            initial_state: Any = None,
                            output_final_state: bool = False,
                            reverse: bool = False,
                            cu_seqlens: Any = None,
                        ) -> tuple[Any, Any]:
                            if (
                                not susp_flag[0]
                                and not torch.is_grad_enabled()
                                and r.is_cuda
                                and r.ndim == 4
                                and int(r.shape[1]) == 1
                                and cu_seqlens is None
                                and (not reverse)
                                and output_final_state
                                and initial_state is not None
                                and initial_state.is_cuda
                                and initial_state.is_contiguous()
                                and initial_state.dtype == torch.float32
                                and int(r.shape[3]) <= 256
                            ):
                                eff_scale = (r.shape[-1] ** -0.5) if scale is None else float(scale)
                                return _run_triton_rwkv7_decode_step1_inplace(
                                    r, w, k, v, kk, a, eff_scale, initial_state
                                )
                            return orig_fn(
                                r=r,
                                w=w,
                                k=k,
                                v=v,
                                kk=kk,
                                a=a,
                                scale=scale,
                                initial_state=initial_state,
                                output_final_state=output_final_state,
                                reverse=reverse,
                                cu_seqlens=cu_seqlens,
                            )

                        return _inplace_rwkv7

                    _install_mod_patch(mod_r7, "fused_mul_recurrent_rwkv7", _make_r7_wrap(orig_r7))

    def uninstall_fla_fusions(self) -> None:
        wrapper_by_mod_id: dict[int, list[Any]] = {}
        for w_mod, wrapper, w_box in self.fused_layer_wrappers:
            try:
                if w_box:
                    w_box[0] = None
            except Exception:
                pass
            wrapper_by_mod_id.setdefault(id(w_mod), []).append(wrapper)
        for mod, orig_fwd in reversed(self.fused_layer_originals):
            try:
                cur_fwd = mod.__dict__.get("forward", _MISSING_ATTR)
                w_list = wrapper_by_mod_id.get(id(mod))
                if w_list and (not any(cur_fwd is w for w in w_list)) and getattr(cur_fwd, "_celeris_fused_wrapper", False):
                    continue
                if cur_fwd is not _MISSING_ATTR and getattr(cur_fwd, "_celeris_fused_wrapper", False):
                    c_box = getattr(cur_fwd, "_celeris_w_box", None)
                    if isinstance(c_box, list) and c_box:
                        c_box[0] = None
                if orig_fwd is _MISSING_ATTR:
                    mod.__dict__.pop("forward", None)
                else:
                    mod.__dict__["forward"] = orig_fwd
            except Exception:
                pass
        self.fused_layer_originals.clear()
        self.fused_layer_wrappers.clear()
        for parent, attr, orig in reversed(self.fla_norm_originals):
            try:
                setattr(parent, attr, orig)
            except Exception:
                pass
        self.fla_norm_originals.clear()
        for mod, attr, orig in reversed(self.fla_gdn_originals):
            try:
                setattr(mod, attr, orig)
            except Exception:
                pass
        self.fla_gdn_originals.clear()
        try:
            from celeris.triton_moe import uninstall_triton_fused_moe

            uninstall_triton_fused_moe(self.adapter)
        except Exception:
            pass

    def uninstall_liger(self) -> None:
        for parent, attr, orig in reversed(self.liger_originals):
            try:
                setattr(parent, attr, orig)
            except Exception:
                pass
        self.liger_originals.clear()


__all__ = [
    "KernelFusionManager",
    "_FLA_GDN_PROBE_CACHE",
    "_FLA_NORM_FUSED_CACHE",
    "_FLA_NORM_SKIP",
    "_FUSED_GDN_WEIGHT_CACHE",
    "_FUSED_LAYER_SKIP",
    "_FUSED_MLP_WEIGHT_CACHE",
    "_FusedRMSNormGatedWrapper",
    "_LIGER_FUSED_CACHE",
    "_LIGER_SKIP",
    "_MISSING_ATTR",
    "_compute_hook_signature",
    "_import_fla_rms_norm_gated",
    "_is_hooked_module",
    "_silence_offline_hub_kernel_warnings",
    "_unwrap_fused_forward",
]
