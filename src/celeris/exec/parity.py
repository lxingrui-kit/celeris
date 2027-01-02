"""PiecewiseCompiler and ParityVerifier for self-verifying decode step execution."""
from __future__ import annotations

import contextlib
import gc
import os
import sys
from typing import Any, Callable
import weakref

from celeris.exec.fusions import (
    KernelFusionManager,
    _FLA_NORM_FUSED_CACHE,
    _FLA_NORM_SKIP,
    _LIGER_FUSED_CACHE,
    _LIGER_SKIP,
    _MISSING_ATTR,
    _is_hooked_module,
)
from celeris.introspect import GraphMode

# Weakly cache piecewise `torch.compile(sub, mode="default")` wrappers per original nn.Module.
_PIECEWISE_COMPILED_CACHE: "weakref.WeakKeyDictionary[Any, Any]" = weakref.WeakKeyDictionary()
# Weakly cache canonical 6-tuple parity keys:
# `(mode_tag, device_str, liger_fused_count, backend_cls, kv_dtype_str, hook_sig)` per model `inner`.
_PARITY_VERIFIED_CACHE: "weakref.WeakKeyDictionary[Any, set[tuple[Any, ...]]]" = weakref.WeakKeyDictionary()


class PiecewiseCompiler:
    """Manages piecewise `torch.compile` of unhooked non-attention submodules and Dynamo storm detection."""

    def __init__(self, adapter: Any, *, is_cuda: bool) -> None:
        self.adapter = adapter
        self.is_cuda = bool(is_cuda)
        self.piecewise_originals: list[tuple[Any, str, Any, Any]] = []
        self.installed: bool = False
        self.dynamo_baseline_frames: int | None = None
        self.dynamo_storm_alerted: bool = False

    def install(
        self,
        *,
        on_downgrade: Callable[[GraphMode, str], None],
    ) -> int:
        """Compile unhooked non-attention submodules; returns compiled count."""
        if self.installed or not self.is_cuda:
            return len(self.piecewise_originals)
        try:
            import torch  # type: ignore[import-not-found]

            if not hasattr(torch, "compile"):
                on_downgrade("eager", "torch.compile unavailable")
                return 0
            triton_ok = False
            try:
                from torch.utils._triton import has_triton  # type: ignore[import-not-found]

                triton_ok = bool(has_triton())
            except Exception:
                try:
                    from torch._inductor.utils import has_triton  # type: ignore[import-not-found]

                    triton_ok = bool(has_triton())
                except Exception:
                    try:
                        import triton  # type: ignore[import-not-found]  # noqa: F401

                        triton_ok = True
                    except Exception:
                        triton_ok = False
            if not triton_ok:
                on_downgrade("eager", "piecewise torch.compile skipped (triton unavailable)")
                return 0
            compiled = 0
            for layer in self.adapter.layers:
                for attr in (
                    "mlp",
                    "shared_mlp",
                    "ffn",
                    "input_layernorm",
                    "post_attention_layernorm",
                    "post_feedforward_layernorm",
                    "attn_norm",
                    "mlp_norm",
                    "mixer_norm",
                    "ffn_norm",
                ):
                    sub = getattr(layer, attr, None)
                    if sub is None or _is_hooked_module(sub):
                        continue
                    sub_cls_low = type(sub).__name__.lower()
                    sub_mod = str(getattr(type(sub), "__module__", "") or "")
                    if sub_cls_low.startswith(("liger", "_fusedrmsnorm")) or sub_mod.startswith(
                        ("fla.modules.norm", "fla.modules.fused_")
                    ):
                        continue
                    orig = sub
                    comp = _PIECEWISE_COMPILED_CACHE.get(orig)
                    if comp is None:
                        comp = torch.compile(orig, mode="default", fullgraph=False)
                        _PIECEWISE_COMPILED_CACHE[orig] = comp
                    self.piecewise_originals.append((layer, attr, orig, comp))
                    setattr(layer, attr, comp)
                    compiled += 1
            for fn_attr in ("norm", "norm_f"):
                final_norm = getattr(self.adapter.inner, fn_attr, None)
                if final_norm is None or _is_hooked_module(final_norm):
                    continue
                fn_mod = str(getattr(type(final_norm), "__module__", "") or "")
                if type(final_norm).__name__.lower().startswith("liger") or fn_mod.startswith(
                    ("fla.modules.norm", "fla.modules.fused_")
                ):
                    continue
                comp_norm = _PIECEWISE_COMPILED_CACHE.get(final_norm)
                if comp_norm is None:
                    comp_norm = torch.compile(final_norm, mode="default", fullgraph=False)
                    _PIECEWISE_COMPILED_CACHE[final_norm] = comp_norm
                self.piecewise_originals.append((self.adapter.inner, fn_attr, final_norm, comp_norm))
                setattr(self.adapter.inner, fn_attr, comp_norm)
                compiled += 1
            self.installed = True
            return compiled
        except Exception as exc:
            self.uninstall(reset_dynamo=True)
            on_downgrade("eager", f"piecewise compile failed ({type(exc).__name__}: {exc})")
            return 0

    def uninstall(self, *, reset_dynamo: bool = True) -> None:
        had_compiled = bool(self.piecewise_originals)
        for parent, attr, orig, _comp in reversed(self.piecewise_originals):
            try:
                setattr(parent, attr, orig)
            except Exception:
                pass
            if reset_dynamo:
                _PIECEWISE_COMPILED_CACHE.pop(orig, None)
        self.piecewise_originals.clear()
        self.installed = False
        if had_compiled:
            try:
                import torch  # type: ignore[import-not-found]

                if reset_dynamo and hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "reset"):
                    torch._dynamo.reset()
                gc.collect()
                if self.is_cuda and torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    @contextlib.contextmanager
    def suspend(self, fused_layers_suspended: list[bool]) -> Any:
        """Temporarily restore uncompiled submodules & suspend fused decode forwards during variable-length prefill."""
        saved = list(self.piecewise_originals)
        prev_fused_susp = fused_layers_suspended[0]
        fused_layers_suspended[0] = True
        for parent, attr, orig, _comp in saved:
            setattr(parent, attr, orig)
        try:
            yield
        finally:
            fused_layers_suspended[0] = prev_fused_susp
            for parent, attr, _orig, comp in saved:
                setattr(parent, attr, comp)

    @staticmethod
    def read_dynamo_frames_total() -> int:
        try:
            import torch  # type: ignore[import-not-found]

            dyn = getattr(torch, "_dynamo", None)
            utils = getattr(dyn, "utils", None)
            counters = getattr(utils, "counters", None)
            if counters is None:
                return 0
            frames = counters.get("frames") if hasattr(counters, "get") else counters["frames"]
            if frames is None:
                return 0
            return int(frames.get("total", 0) if hasattr(frames, "get") else frames["total"])
        except Exception:
            return 0

    def check_dynamo_recompile_storm(
        self,
        refill_wave: int,
        *,
        active_mode: GraphMode,
        phase: str = "",
        threshold: int | None = None,
        read_frames_fn: Callable[[], int] | None = None,
    ) -> str | None:
        if self.dynamo_storm_alerted or active_mode != "piecewise":
            return None
        if int(refill_wave) < 2:
            return None
        cur_frames = int(read_frames_fn()) if read_frames_fn is not None else self.read_dynamo_frames_total()
        if self.dynamo_baseline_frames is None:
            self.dynamo_baseline_frames = cur_frames
            return None
        if threshold is None:
            try:
                threshold = int(os.environ.get("CELERIS_ALERT_DYNAMO_DELTA", "16"))
            except ValueError:
                threshold = 16
        delta = cur_frames - self.dynamo_baseline_frames
        if delta >= max(1, int(threshold)):
            self.dynamo_storm_alerted = True
            msg = (
                f"[ALERT][DYNAMO_RECOMPILE_STORM] phase={phase or 'decode'} wave={int(refill_wave)} "
                f"dynamo_frames=+{delta} (baseline={self.dynamo_baseline_frames} -> {cur_frames}, "
                f"threshold={int(threshold)}) in piecewise mode! Variable-length tensors are likely "
                f"hitting torch.compile (wrap variable-length forwards with executor.suspend_piecewise())."
            )
            print(msg, flush=True)
            return msg
        return None


class ParityVerifier:
    """1-step Eager-vs-Accel numerical & top-1 parity verifier with canonical 6-tuple verification caching."""

    def __init__(
        self,
        adapter: Any,
        *,
        device: Any,
        verify_parity: bool,
        parity_atol: float,
        backend_cls: str,
        kv_dtype_str: str,
        hook_sig: tuple[tuple[str, int, int], ...],
        has_custom_accel: bool,
        liger_fused_modules: int,
    ) -> None:
        self.adapter = adapter
        self.device = device
        self.verify_parity = bool(verify_parity)
        self.parity_atol = float(parity_atol)
        self.backend_cls = str(backend_cls)
        self.kv_dtype_str = str(kv_dtype_str)
        self.hook_sig = hook_sig
        self.has_custom_accel = bool(has_custom_accel)
        self.verified_modes: set[str] = set()
        if not self.has_custom_accel:
            self._load_cached_modes(liger_fused_modules)

    def _cache_key(self, mode_tag: str, liger_fused_modules: int) -> tuple[Any, ...]:
        return (
            mode_tag,
            str(self.device),
            int(liger_fused_modules),
            self.backend_cls,
            self.kv_dtype_str,
            self.hook_sig,
        )

    def _load_cached_modes(self, liger_fused_modules: int) -> None:
        try:
            dev_s = str(self.device)
            liger_n = int(liger_fused_modules)
            cached_modes = _PARITY_VERIFIED_CACHE.get(self.adapter.inner)
            if cached_modes:
                for entry in cached_modes:
                    if (
                        len(entry) == 6
                        and entry[1] == dev_s
                        and entry[2] == liger_n
                        and entry[3] == self.backend_cls
                        and entry[4] == self.kv_dtype_str
                        and entry[5] == self.hook_sig
                    ):
                        self.verified_modes.add(entry[0])
        except TypeError:
            pass

    def needs_rollback(self, active_mode: GraphMode) -> bool:
        return bool(self.verify_parity and active_mode != "eager" and active_mode not in self.verified_modes)

    def verify_one_step(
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
        run_eager_fn: Callable[..., tuple[Any, Any]],
        fusions: KernelFusionManager,
        piecewise: PiecewiseCompiler,
        stats: Any,
        on_downgrade: Callable[[GraphMode, str], None],
    ) -> tuple[bool, Any | None, Any | None]:
        """Compare accelerated hidden states against Eager reference on step 1; rollback keeps KV exact."""
        if (not self.verify_parity) or (mode_tag in self.verified_modes) or (rollback_fn is None):
            return True, None, None
        import torch  # type: ignore[import-not-found]

        h_ref_copy = h_accel.detach().clone()
        rollback_fn()
        if prepare_replay_fn is not None:
            prepare_replay_fn()

        saved_piecewise = list(piecewise.piecewise_originals)
        for parent, attr, orig, _comp in saved_piecewise:
            setattr(parent, attr, orig)
        saved_liger = [(parent, attr, orig, getattr(parent, attr)) for parent, attr, orig in fusions.liger_originals]
        for parent, attr, orig, _fused in saved_liger:
            setattr(parent, attr, orig)
        saved_fla_norm = [(parent, attr, orig, getattr(parent, attr)) for parent, attr, orig in fusions.fla_norm_originals]
        for parent, attr, orig, _fused in saved_fla_norm:
            setattr(parent, attr, orig)
        saved_fla_gdn = [(mod, attr, orig, getattr(mod, attr)) for mod, attr, orig in fusions.fla_gdn_originals]
        for mod, attr, orig, _wrapped in saved_fla_gdn:
            setattr(mod, attr, orig)
        saved_fused_layers = [
            (mod, orig_fwd, mod.__dict__.get("forward", _MISSING_ATTR)) for mod, orig_fwd in fusions.fused_layer_originals
        ]
        for mod, orig_fwd, _cur_fwd in saved_fused_layers:
            if orig_fwd is _MISSING_ATTR:
                mod.__dict__.pop("forward", None)
            else:
                mod.__dict__["forward"] = orig_fwd

        saved_conv1d: list[tuple[Any, Any, Any]] = []
        for _mn, _m in list(sys.modules.items()):
            if _m is not None and getattr(_m, "_celeris_triton_conv1d_patched", False):
                orig_u = getattr(_m, "_celeris_orig_causal_conv1d_update", None)
                cur_u = getattr(_m, "causal_conv1d_update", None)
                if orig_u is not None and cur_u is not None:
                    saved_conv1d.append((_m, orig_u, cur_u))
                    setattr(_m, "causal_conv1d_update", orig_u)
        prev_force_ref = getattr(past_key_values, "_force_reference_sdpa", None)
        if prev_force_ref is not None or hasattr(past_key_values, "block_tables"):
            setattr(past_key_values, "_force_reference_sdpa", True)
        _tf_log_mod = sys.modules.get("transformers.utils.logging")
        _prev_tf_verb: int | None = None
        if _tf_log_mod is not None and hasattr(_tf_log_mod, "get_verbosity") and hasattr(_tf_log_mod, "set_verbosity_error"):
            try:
                _prev_tf_verb = int(_tf_log_mod.get_verbosity())
                _tf_log_mod.set_verbosity_error()
            except Exception:
                _prev_tf_verb = None
        try:
            h_eager, cache_eager = run_eager_fn(
                feed_ids=feed_ids,
                position_ids=position_ids,
                past_key_values=past_key_values,
                cache_position=cache_position,
                attention_mask=attention_mask,
                rollback_fn=rollback_fn,
                prepare_replay_fn=prepare_replay_fn,
            )
        finally:
            if _prev_tf_verb is not None and _tf_log_mod is not None and hasattr(_tf_log_mod, "set_verbosity"):
                try:
                    _tf_log_mod.set_verbosity(_prev_tf_verb)
                except Exception:
                    pass
            if prev_force_ref is not None:
                setattr(past_key_values, "_force_reference_sdpa", prev_force_ref)
            elif hasattr(past_key_values, "_force_reference_sdpa"):
                setattr(past_key_values, "_force_reference_sdpa", False)
            for _m, _orig_u, _cur_u in saved_conv1d:
                setattr(_m, "causal_conv1d_update", _cur_u)

        h_eager_real = h_eager[: int(h_ref_copy.shape[0])]
        h_acc_f = h_ref_copy.float()
        h_eag_f = h_eager_real.detach().float()
        finite_ok = bool(torch.isfinite(h_acc_f).all().item() and torch.isfinite(h_eag_f).all().item())
        diff = float((h_acc_f - h_eag_f).abs().max().item()) if finite_ok else float("inf")
        h_scale = float(h_eag_f.abs().max().item()) if finite_ok else 0.0
        rel_l2 = (
            float(((h_acc_f - h_eag_f).norm() / h_eag_f.norm().clamp_min(1e-6)).item())
            if finite_ok
            else float("inf")
        )
        stats.parity_max_diff = max(stats.parity_max_diff, diff)

        top1_ok = True
        exact_top1_all = True
        max_flip_gap = 0.0
        try:
            logits_acc = self.adapter.project_logits(h_ref_copy[:, -1, :]).float()
            logits_eag = self.adapter.project_logits(h_eager_real[:, -1, :]).float()
            t_acc = torch.argmax(logits_acc, dim=-1)
            t_eag = torch.argmax(logits_eag, dim=-1)
            exact_top1_all = bool(torch.equal(t_acc, t_eag))
            if not exact_top1_all:
                mismatch = t_acc != t_eag
                row_idx = torch.arange(int(logits_eag.shape[0]), device=logits_eag.device)
                eag_gaps = (logits_eag[row_idx, t_eag] - logits_eag[row_idx, t_acc])[mismatch]
                max_flip_gap = float(eag_gaps.max().item()) if eag_gaps.numel() > 0 else float("inf")
                logit_scale = float(logits_eag.abs().max().item())
                logit_max_diff = float((logits_acc - logits_eag).abs().max().item())
                if h_eager_real.dtype == torch.bfloat16:
                    top1_ok = (
                        rel_l2 <= 0.030
                        and max_flip_gap <= 0.25
                        and logit_max_diff <= max(0.35, 0.025 * logit_scale)
                    )
                elif h_eager_real.dtype == torch.float16:
                    top1_ok = (
                        rel_l2 <= 0.01
                        and max_flip_gap <= 0.10
                        and logit_max_diff <= max(0.20, 0.015 * logit_scale)
                    )
                else:
                    top1_ok = False
        except Exception:
            top1_ok = True
            exact_top1_all = True

        if h_eager_real.dtype == torch.bfloat16:
            if exact_top1_all:
                eff_atol = max(self.parity_atol, 0.08 * h_scale)
                rel_ok = rel_l2 <= 0.065
            else:
                eff_atol = max(self.parity_atol, 0.04 * h_scale)
                rel_ok = rel_l2 <= 0.035
        elif h_eager_real.dtype == torch.float16:
            eff_atol = max(self.parity_atol, 0.01 * h_scale)
            rel_ok = rel_l2 <= 0.02
        else:
            eff_atol = self.parity_atol
            rel_ok = True

        if finite_ok and diff <= eff_atol and rel_ok and top1_ok:
            stats.parity_checks_passed += 1
            self.verified_modes.add(mode_tag)
            if not self.has_custom_accel:
                try:
                    cset = _PARITY_VERIFIED_CACHE.setdefault(self.adapter.inner, set())
                    cset.add(self._cache_key(mode_tag, stats.liger_fused_modules))
                except TypeError:
                    pass
            for parent, attr, _orig, fused_mod in saved_liger:
                setattr(parent, attr, fused_mod)
            for parent, attr, _orig, fused_mod in saved_fla_norm:
                setattr(parent, attr, fused_mod)
            for mod, attr, _orig, wrapped in saved_fla_gdn:
                setattr(mod, attr, wrapped)
            for mod, _orig_fwd, cur_fwd in saved_fused_layers:
                if cur_fwd is _MISSING_ATTR:
                    mod.__dict__.pop("forward", None)
                else:
                    mod.__dict__["forward"] = cur_fwd
            if saved_piecewise and piecewise.installed:
                for parent, attr, _orig, comp in saved_piecewise:
                    setattr(parent, attr, comp)
            return True, h_eager, cache_eager

        stats.parity_checks_failed += 1
        if not self.has_custom_accel:
            try:
                _cm = _PARITY_VERIFIED_CACHE.get(self.adapter.inner)
                if _cm is not None:
                    dev_s = str(self.device)
                    for entry in [e for e in _cm if len(e) >= 2 and e[0] == mode_tag and e[1] == dev_s]:
                        _cm.discard(entry)
            except TypeError:
                pass
            if (not top1_ok) or (not finite_ok):
                for _p, _a, _orig in fusions.liger_originals:
                    try:
                        _LIGER_FUSED_CACHE[_orig] = _LIGER_SKIP
                    except TypeError:
                        pass
                for _p, _a, _orig in fusions.fla_norm_originals:
                    try:
                        _FLA_NORM_FUSED_CACHE[_orig] = _FLA_NORM_SKIP
                    except TypeError:
                        pass
        next_mode: GraphMode = "piecewise" if mode_tag == "full" else "eager"
        if next_mode == "piecewise":
            if hasattr(past_key_values, "_skip_flashinfer"):
                setattr(past_key_values, "_skip_flashinfer", False)
            if top1_ok and finite_ok:
                for parent, attr, _orig, fused_mod in saved_liger:
                    setattr(parent, attr, fused_mod)
            else:
                fusions.uninstall_liger()
            fusions.uninstall_fla_fusions()
        else:
            fusions.uninstall_liger()
            fusions.uninstall_fla_fusions()
        gap_note = f", flip_gap={max_flip_gap:.3e}" if not top1_ok else ""
        on_downgrade(
            next_mode,
            f"1-step parity gate failed (max_diff={diff:.4e} vs atol={eff_atol:.2e}, rel_l2={rel_l2:.4e}, top1_ok={top1_ok}{gap_note})",
        )
        return False, h_eager, cache_eager


__all__ = [
    "ParityVerifier",
    "PiecewiseCompiler",
    "_PARITY_VERIFIED_CACHE",
    "_PIECEWISE_COMPILED_CACHE",
]
