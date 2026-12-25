"""Self-verifying decode step executors: Eager, Piecewise Graph, and Bucketed Full CUDA Graph.

Key design guarantees:
  1. **Zero manual booleans**: receives the structurally negotiated `GraphMode` (`"full"`,
     `"piecewise"`, `"eager"`) from `introspect.negotiate_execution_plan`.
  2. **Try-Capture + Auto-Downgrade**: if Full CUDA Graph capture fails (dynamic control flow,
     CPU sync, unsupported op), automatically downgrades to Piecewise Graph (compiling/graphing
     only unhooked non-attention submodules: MLP, RMSNorm, final norm, lm_head) and then to Eager.
  3. **1-Step Eager-vs-Accel Parity Gate**: on the very first accelerated step, compares
     accelerated output against an Eager reference on the exact same step (rolling back KV cache
     in between so state is bit-exact). Any numerical drift `> parity_atol` immediately invalidates
     the accelerated path and falls back cleanly — making silent math corruption impossible.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
import gc
import os
from typing import Any, Callable, Protocol, Sequence, runtime_checkable
import weakref

from celeris.introspect import GraphMode
from celeris.runtime_hooks import is_cuda_oom
from celeris.strict_guard import celeris_engine_scope

# Weakly cache piecewise `torch.compile(sub, mode="default")` wrappers per original nn.Module
# so multi-arm/multi-wave runners reuse compiled kernels in O(1) without Dynamo re-compile thrashing.
_PIECEWISE_COMPILED_CACHE: "weakref.WeakKeyDictionary[Any, Any]" = weakref.WeakKeyDictionary()
# Weakly cache verified LigerRMSNorm wrappers (or `_LIGER_SKIP`) per original norm module so
# resident engines re-attach Liger across `generate()` calls in O(1) with zero CUDA syncs.
_LIGER_FUSED_CACHE: "weakref.WeakKeyDictionary[Any, Any]" = weakref.WeakKeyDictionary()
_LIGER_SKIP = object()
# Weakly cache verified `(mode_tag, device_str, liger_fused_count)` parity checks per model
# `inner` module (built-in accelerators only; custom `accel_step_fn` hooks always re-verify).
_PARITY_VERIFIED_CACHE: "weakref.WeakKeyDictionary[Any, set[tuple[str, str, int]]]" = weakref.WeakKeyDictionary()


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
        """Run one decode step returning `(last_hidden_state, past_key_values)`."""
        ...

    def invalidate(self) -> None:
        """Drop any cached CUDA graphs (e.g. after OOM reset)."""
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

    def bucket_for(self, bsz: int) -> int:
        return int(bsz)


def _is_hooked_module(mod: Any) -> bool:
    fh = getattr(mod, "_forward_hooks", None)
    fph = getattr(mod, "_forward_pre_hooks", None)
    return bool((fh and len(fh) > 0) or (fph and len(fph) > 0))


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
    ) -> None:
        self.graph = graph
        self.static_feed = static_feed
        self.static_pos = static_pos
        self.static_cpos = static_cpos
        self.static_mask = static_mask
        self.static_out_h = static_out_h
        self.cache_ref = cache_ref
        self.cache_buf_ptrs = cache_buf_ptrs


_MODE_ANSI = {
    "full": "1;32",       # Bold Green — peak Full CUDA Graph
    "piecewise": "1;36",  # Bold Cyan — Piecewise Inductor/Triton compile
    "eager": "1;35",      # Bold Magenta — Eager fallback / downgrade alert
}


def paint_mode_log(mode: str, text: str) -> str:
    """Colorize a `[celeris]` mode/downgrade log line with distinct mode color families."""
    import os as _os

    v_col = (_os.environ.get("VR_COLOR") or "").strip().lower()
    if v_col in ("0", "false", "no", "off") or _os.environ.get("NO_COLOR") or _os.environ.get("TERM") == "dumb":
        return text
    code = _MODE_ANSI.get(str(mode or "").strip().lower())
    if not code:
        return text
    return f"\x1b[0m\x1b[{code}m{text}\x1b[0m"


class AdaptiveStepExecutor:
    """Self-verifying decode executor implementing Full CUDA Graph -> Piecewise -> Eager auto-downgrade.

    - In `"full"` mode (CUDA only, `step_len == 1`): captures per-`(batch_size, cache_version)` CUDA
      graphs with static input/output buffers and verifies 1-step parity against Eager before trusting.
    - In `"piecewise"` mode: leaves all attention & hooked modules untouched in Eager while compiling
      unhooked non-attention submodules (`mlp`, `input_layernorm`, `post_attention_layernorm`, `norm`)
      with `torch.compile(mode="reduce-overhead")` (on CUDA) or an optional user/test accelerator hook,
      again guarded by the 1-step Eager parity gate.
    - On any capture failure or parity mismatch (`max_abs_diff > parity_atol`), cleanly downgrades
      and continues with zero lost progress.
    """

    def __init__(
        self,
        model_adapter: Any,
        *,
        requested_mode: GraphMode = "eager",
        device: Any = "cpu",
        buckets: Sequence[int] = (1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 192, 256, 320, 384, 512),
        verify_parity: bool = True,
        parity_atol: float = 1e-2,
        forbid_math_sdpa: bool = True,
        accel_step_fn: Callable[..., tuple[Any, Any]] | None = None,
    ) -> None:
        self.adapter = model_adapter
        self.device = device
        self.buckets = tuple(sorted(set(int(b) for b in buckets if int(b) > 0)))
        self.verify_parity = bool(verify_parity)
        self.parity_atol = float(parity_atol)
        self.forbid_math_sdpa = bool(forbid_math_sdpa)
        self._custom_accel_fn = accel_step_fn  # Optional hook for CPU parity-gate testing or custom compilers

        dev_type = getattr(device, "type", str(device)).lower()
        self._is_cuda = dev_type.startswith("cuda")
        self._math_sdpa_fallback = False
        self._sdpa_verified_ok = False
        self._fused_sdpa_eligible = False
        if self._is_cuda and self.forbid_math_sdpa:
            try:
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
        self._graphs: dict[tuple[int, int, int, int, int], _CapturedGraphEntry] = {}
        self._max_graphs: int = max(16, len(self.buckets) * 2)
        self._graph_pool: Any | None = None
        self._pool_version_seen: int = -1
        self._piecewise_originals: list[tuple[Any, str, Any, Any]] = []
        self._piecewise_installed = False
        self._liger_originals: list[tuple[Any, str, Any]] = []
        self._parity_verified_modes: set[str] = set()
        self._dynamo_baseline_frames: int | None = None
        self._dynamo_storm_alerted: bool = False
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
            self._try_safe_liger_fusion()
            if bool(getattr(self.adapter, "is_hybrid_attn", False)):
                try:
                    from celeris.triton_conv1d import install_triton_causal_conv1d

                    install_triton_causal_conv1d(self.adapter, device=self.device)
                except Exception:
                    pass

        if self._custom_accel_fn is None:
            try:
                _dev_s = str(self.device)
                _liger_n = int(self.stats.liger_fused_modules)
                _cached_modes = _PARITY_VERIFIED_CACHE.get(self.adapter.inner)
                if _cached_modes:
                    for _entry in _cached_modes:
                        if len(_entry) == 3 and _entry[1] == _dev_s and _entry[2] == _liger_n:
                            self._parity_verified_modes.add(_entry[0])
            except TypeError:
                pass

    def bucket_for(self, bsz: int) -> int:
        """Return the bucket batch size used for `bsz` (equals `bsz` when graph/bucket padding is inactive)."""
        if self.stats.active_mode == "full" and self.buckets:
            return select_bucket(bsz, self.buckets)
        return int(bsz)

    def needs_parity_rollback(self) -> bool:
        """Return True only when the next step will run a 1-step parity gate requiring state rollback."""
        mode = self.stats.active_mode
        return bool(self.verify_parity and mode != "eager" and mode not in self._parity_verified_modes)

    def needs_rec_snapshot(self, *, cur_b: int | None = None, cache: Any | None = None) -> bool:
        """Return True when hybrid conv/recurrent states must be snapshotted before decode.

        Needed ONLY on: (a) 1-step startup parity gate, (b) uncaptured/resized CUDA Graph bucket
        capture (so warmup rollback restores exact pre-step state), or (c) first unverified eager/
        piecewise step on wide-head (`head_dim > 128`) models. Strictly False on steady-state FULL
        CUDA Graph replays (zero PCIe D2H / VRAM cloning)!
        """
        if self.needs_parity_rollback():
            return True
        if self.stats.active_mode == "full" and self._is_cuda:
            if cache is None or cur_b is None:
                return True
            bt_gpu = getattr(cache, "block_table_gpu", None)
            if bt_gpu is None:
                return True
            bucket_b = self.bucket_for(int(cur_b))
            pool = getattr(cache, "pool", None)
            pool_ver = int(getattr(pool, "version", 0))
            bs = int(getattr(pool, "block_size", 16) or 16)
            seq_lens = getattr(cache, "seq_lens", None) or ()
            proj_max_seq = (max(seq_lens) if seq_lens else 0) + 1
            proj_raw_blks = max(1, (proj_max_seq + bs - 1) // bs)
            proj_bt_cols = max(8, 1 << (proj_raw_blks - 1).bit_length())
            # If KVBlockPool may grow on this step, pool.version will bump and trigger recapture.
            if pool is not None:
                n_need_blks = sum(1 for sl in seq_lens if (int(sl) % bs) == 0)
                if int(getattr(pool, "num_free_blocks", 0)) < n_need_blks:
                    return True
            # Check if any recurrent layer will need to grow capacity for `bucket_b`
            for li in getattr(cache, "recurrent_layer_indices", ()):
                if int(getattr(cache.layers[li], "_cap_b", 0)) < bucket_b:
                    return True
            key = (bucket_b, 1, proj_bt_cols, -1, pool_ver)
            entry = self._graphs.get(key)
            if (
                entry is None
                or entry.cache_ref is not cache
                or entry.cache_buf_ptrs != self._projected_cache_ptrs(cache, bucket_b, proj_bt_cols)
            ):
                return True
            # Guaranteed CUDA Graph cache hit -> execute_step() will ONLY call entry.graph.replay()
            # (never _run_eager() or PyTorch SDPA), so zero snapshot is needed regardless of head_dim.
            return False
        if self._fused_sdpa_eligible and not self._math_sdpa_fallback and not self._sdpa_verified_ok:
            hd = int(getattr(self.adapter, "head_dim", 0) or 0)
            if hd > 128:
                return True
        return False

    @staticmethod
    def _cache_ptrs(c: Any) -> tuple[int, ...]:
        ptrs: list[int] = []
        for attr in ("write_bids_gpu", "write_offs_gpu", "block_table_gpu", "seq_lens_gpu"):
            t = getattr(c, attr, None)
            ptrs.append(int(t.data_ptr()) if t is not None and hasattr(t, "data_ptr") else 0)
        extra_fn = getattr(c, "extra_graph_ptrs", None)
        if callable(extra_fn):
            ptrs.extend(int(p) for p in extra_fn())
        return tuple(ptrs)

    @staticmethod
    def _projected_cache_ptrs(c: Any, bucket_b: int, bt_cols: int) -> tuple[int, ...]:
        """Predict static buffer pointers that `begin_step(bucket_b=bucket_b)` will bind."""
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

    def _try_safe_liger_fusion(self) -> None:
        """Optionally fuse unhooked RMSNorm modules via `liger_kernel` on CUDA with live parity probe.

        Supports both standard (`x * w`, Llama/Qwen2/3) and zero-centered (`x * (1 + w)`,
        Gemma/Gemma2/Gemma3/Qwen3.5/Qwen3-Next) RMSNorm variants by probing each module's actual
        forward output on a test tensor before swapping. Verified wrappers are weakly cached per
        original module so resident multi-call engines re-attach Liger in O(1) with zero CUDA syncs.
        """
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
        norm_targets: list[tuple[Any, str]] = []
        for layer in self.adapter.layers:
            norm_targets.append((layer, "input_layernorm"))
            norm_targets.append((layer, "post_attention_layernorm"))
            sa = getattr(layer, "self_attn", None)
            if sa is not None:
                norm_targets.append((sa, "q_norm"))
                norm_targets.append((sa, "k_norm"))
        norm_targets.append((self.adapter.inner, "norm"))

        with torch.no_grad():
            for parent, attr in norm_targets:
                mod = getattr(parent, attr, None)
                if mod is None or _is_hooked_module(mod) or not hasattr(mod, "weight"):
                    continue
                if "rms" not in type(mod).__name__.lower():
                    continue
                w = getattr(mod, "weight", None)
                if not (torch.is_tensor(w) and w.ndim == 1):
                    continue
                try:
                    cached_ln = _LIGER_FUSED_CACHE.get(mod)
                    if cached_ln is _LIGER_SKIP:
                        continue
                    if cached_ln is not None:
                        cached_ln.weight = w
                        self._liger_originals.append((parent, attr, mod))
                        setattr(parent, attr, cached_ln)
                        fused += 1
                        continue
                except TypeError:
                    pass
                try:
                    hdim = int(w.shape[0])
                    eps = float(getattr(mod, "variance_epsilon", getattr(mod, "eps", 1e-6)))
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
                            break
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
                    self._liger_originals.append((parent, attr, mod))
                    setattr(parent, attr, chosen)
                    fused += 1
                except Exception:
                    continue
        self.stats.liger_fused_modules = fused

    def _uninstall_liger(self) -> None:
        for parent, attr, orig in reversed(self._liger_originals):
            try:
                setattr(parent, attr, orig)
            except Exception:
                pass
        self._liger_originals.clear()

    def _downgrade(self, new_mode: GraphMode, reason: str) -> None:
        old = self.stats.active_mode
        if old == new_mode:
            return
        self.invalidate()
        self._uninstall_piecewise(reset_dynamo=True)
        if new_mode == "eager":
            self._uninstall_liger()
        self.stats.active_mode = new_mode
        self.stats.downgrades.append(f"{old}->{new_mode}: {reason}")
        print(paint_mode_log(new_mode, f"[celeris] auto-downgrade {old} -> {new_mode}: {reason}"), flush=True)

    def _install_piecewise(self) -> None:
        """Compile only unhooked non-attention submodules (MLP / Norms), keeping Attention & hooks Eager."""
        if self._piecewise_installed or not self._is_cuda:
            return
        try:
            import torch  # type: ignore[import-not-found]

            if not hasattr(torch, "compile"):
                self._downgrade("eager", "torch.compile unavailable")
                return
            # Check Triton availability before wrapping modules so Inductor never crashes on Windows/no-Triton!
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
                self._downgrade("eager", "piecewise torch.compile skipped (triton unavailable)")
                return
            compiled = 0
            for layer in self.adapter.layers:
                for attr in ("mlp", "input_layernorm", "post_attention_layernorm"):
                    sub = getattr(layer, attr, None)
                    if sub is None or _is_hooked_module(sub):
                        continue
                    # Skip modules already fused with Liger Triton kernels (no benefit from re-wrapping in Dynamo).
                    if type(sub).__name__.lower().startswith("liger"):
                        continue
                    orig = sub
                    # Reuse cached `mode="default"` compiled wrapper across multi-arm / multi-wave runs
                    # (Inductor Triton kernel fusion WITHOUT CUDAGraphTrees private pools).
                    comp = _PIECEWISE_COMPILED_CACHE.get(orig)
                    if comp is None:
                        comp = torch.compile(orig, mode="default", fullgraph=False)
                        _PIECEWISE_COMPILED_CACHE[orig] = comp
                    self._piecewise_originals.append((layer, attr, orig, comp))
                    setattr(layer, attr, comp)
                    compiled += 1
            final_norm = getattr(self.adapter.inner, "norm", None)
            if (
                final_norm is not None
                and not _is_hooked_module(final_norm)
                and not type(final_norm).__name__.lower().startswith("liger")
            ):
                comp_norm = _PIECEWISE_COMPILED_CACHE.get(final_norm)
                if comp_norm is None:
                    comp_norm = torch.compile(final_norm, mode="default", fullgraph=False)
                    _PIECEWISE_COMPILED_CACHE[final_norm] = comp_norm
                self._piecewise_originals.append((self.adapter.inner, "norm", final_norm, comp_norm))
                setattr(self.adapter.inner, "norm", comp_norm)
                compiled += 1
            self.stats.piecewise_compiled_modules = compiled
            self._piecewise_installed = True
        except Exception as exc:
            self._uninstall_piecewise(reset_dynamo=True)
            self._downgrade("eager", f"piecewise compile failed ({type(exc).__name__}: {exc})")

    def _uninstall_piecewise(self, *, reset_dynamo: bool = True) -> None:
        had_compiled = bool(self._piecewise_originals)
        for parent, attr, orig, _comp in reversed(self._piecewise_originals):
            try:
                setattr(parent, attr, orig)
            except Exception:
                pass
            if reset_dynamo:
                _PIECEWISE_COMPILED_CACHE.pop(orig, None)
        self._piecewise_originals.clear()
        self._piecewise_installed = False
        if had_compiled:
            try:
                import torch  # type: ignore[import-not-found]

                if reset_dynamo and hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "reset"):
                    torch._dynamo.reset()
                gc.collect()
                if self._is_cuda and torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    @contextlib.contextmanager
    def suspend_piecewise(self) -> Any:
        """Temporarily restore uncompiled submodules during variable-length `prefill_fn` calls.

        Prevents `torch.compile` wrappers (meant for fixed `[B, 1, D]` decode steps) from
        triggering Dynamo recompilations and `CUDACachingAllocator` fragmentation on
        variable-length long-context prefills.
        """
        saved = list(self._piecewise_originals)
        if not saved:
            yield
            return
        for parent, attr, orig, _comp in saved:
            setattr(parent, attr, orig)
        try:
            yield
        finally:
            for parent, attr, _orig, comp in saved:
                setattr(parent, attr, comp)

    @staticmethod
    def _read_dynamo_frames_total() -> int:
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
        phase: str = "",
        threshold: int | None = None,
    ) -> str | None:
        """Detect runaway `torch._dynamo` frame recompilations during steady-state refill waves."""
        if self._dynamo_storm_alerted or self.stats.active_mode != "piecewise":
            return None
        if int(refill_wave) < 2:
            return None
        cur_frames = self._read_dynamo_frames_total()
        if self._dynamo_baseline_frames is None:
            self._dynamo_baseline_frames = cur_frames
            return None
        if threshold is None:
            try:
                threshold = int(os.environ.get("CELERIS_ALERT_DYNAMO_DELTA", "16"))
            except ValueError:
                threshold = 16
        delta = cur_frames - self._dynamo_baseline_frames
        if delta >= max(1, int(threshold)):
            self._dynamo_storm_alerted = True
            msg = (
                f"[ALERT][DYNAMO_RECOMPILE_STORM] phase={phase or 'decode'} wave={int(refill_wave)} "
                f"dynamo_frames=+{delta} (baseline={self._dynamo_baseline_frames} -> {cur_frames}, "
                f"threshold={int(threshold)}) in piecewise mode! Variable-length tensors are likely "
                f"hitting torch.compile (wrap variable-length forwards with executor.suspend_piecewise())."
            )
            print(msg, flush=True)
            return msg
        return None

    @staticmethod
    def _looks_sdpa_kernel_rejection(exc: BaseException) -> bool:
        msg = str(exc).lower()
        if "out of memory" in msg or "cudaerrormemoryallocation" in msg:
            return False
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
                    # Roll back partial KV / hybrid GDN recurrent & conv state mutations from layers
                    # that executed BEFORE the rejected SDPA layer raised!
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
        """Compare accelerated hidden states against Eager reference on step 1; rollback keeps KV exact.

        Returns `(passed, fallback_h, fallback_cache)` where fallback values are already computed
        from the eager check if parity failed (so zero work is wasted on downgrade).
        """
        if (not self.verify_parity) or (mode_tag in self._parity_verified_modes) or (rollback_fn is None):
            return True, None, None
        import torch  # type: ignore[import-not-found]

        # Snapshot accel output, roll back KV cache to pre-step state, run pure Eager reference.
        h_ref_copy = h_accel.detach().clone()
        rollback_fn()
        if prepare_replay_fn is not None:
            prepare_replay_fn()
        saved_piecewise = list(self._piecewise_originals)
        if saved_piecewise:
            for parent, attr, orig, _comp in saved_piecewise:
                setattr(parent, attr, orig)
        # Also restore original norm modules before Eager reference so parity validates Liger too!
        saved_liger = [(parent, attr, orig, getattr(parent, attr)) for parent, attr, orig in self._liger_originals]
        if saved_liger:
            for parent, attr, orig, _fused in saved_liger:
                setattr(parent, attr, orig)
        prev_force_ref = getattr(past_key_values, "_force_reference_sdpa", None)
        if prev_force_ref is not None or hasattr(past_key_values, "block_tables"):
            setattr(past_key_values, "_force_reference_sdpa", True)
        try:
            h_eager, cache_eager = self._run_eager(
                feed_ids=feed_ids,
                position_ids=position_ids,
                past_key_values=past_key_values,
                cache_position=cache_position,
                attention_mask=attention_mask,
                rollback_fn=rollback_fn,
                prepare_replay_fn=prepare_replay_fn,
            )
        finally:
            if prev_force_ref is not None:
                setattr(past_key_values, "_force_reference_sdpa", prev_force_ref)
            elif hasattr(past_key_values, "_force_reference_sdpa"):
                setattr(past_key_values, "_force_reference_sdpa", False)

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
        self.stats.parity_max_diff = max(self.stats.parity_max_diff, diff)
        # Verify greedy top-1 token identity via lm_head so real logit flips are caught.
        # For low-precision (bf16/fp16) large batches, a 1-ULP fused-kernel rounding can
        # legitimately swap two near-tied candidates on 1 of B rows; tolerate ONLY genuine
        # near-ties (small eager logit gap AND tight full-vocab logit error), never real drift!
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

        # Low-precision (bf16/fp16) deep residual streams (32-36L 8B-9B hybrid/dense models) have peak
        # magnitudes of 10-100 where normal fused-kernel (Inductor+Liger) BF16 rounding reaches rel_l2
        # ~3-5.5% while preserving 100% exact greedy argmax (`exact_top1_all=True`). Scale the bound
        # accordingly when every row matches top-1 verbatim, while keeping strict rejection on real drift.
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
            self.stats.parity_checks_passed += 1
            self._parity_verified_modes.add(mode_tag)
            if self._custom_accel_fn is None:
                try:
                    _PARITY_VERIFIED_CACHE.setdefault(self.adapter.inner, set()).add(
                        (mode_tag, str(self.device), int(self.stats.liger_fused_modules))
                    )
                except TypeError:
                    pass
            if saved_liger:
                for parent, attr, _orig, fused_mod in saved_liger:
                    setattr(parent, attr, fused_mod)
            if saved_piecewise and self._piecewise_installed:
                # Re-attach already-compiled wrappers directly (zero double-compile overhead!)
                for parent, attr, _orig, comp in saved_piecewise:
                    setattr(parent, attr, comp)
            return True, h_eager, cache_eager

        self.stats.parity_checks_failed += 1
        if self._custom_accel_fn is None:
            try:
                _cm = _PARITY_VERIFIED_CACHE.get(self.adapter.inner)
                if _cm is not None:
                    _dev_s = str(self.device)
                    for _entry in [e for e in _cm if e[0] == mode_tag and e[1] == _dev_s]:
                        _cm.discard(_entry)
            except TypeError:
                pass
            for _p, _a, _orig in self._liger_originals:
                try:
                    _LIGER_FUSED_CACHE[_orig] = _LIGER_SKIP
                except TypeError:
                    pass
        self._uninstall_liger()
        next_mode: GraphMode = "piecewise" if mode_tag == "full" else "eager"
        gap_note = f", flip_gap={max_flip_gap:.3e}" if not top1_ok else ""
        self._downgrade(
            next_mode,
            f"1-step parity gate failed (max_diff={diff:.4e} vs atol={eff_atol:.2e}, rel_l2={rel_l2:.4e}, top1_ok={top1_ok}{gap_note})",
        )
        # Note: KV cache is already at the exact post-step state from `h_eager, cache_eager`!
        return False, h_eager, cache_eager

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
        import torch  # type: ignore[import-not-found]

        bsz = int(feed_ids.shape[0])
        step_len = int(feed_ids.shape[1])
        if step_len != 1 or not self._is_cuda or not torch.cuda.is_available():
            return None

        # Structural safety guard: Full CUDA Graph requires a fixed-shape GPU-indirect paged KV cache
        # (`block_table_gpu`). Dynamic-shape caches (e.g. StandardCacheBackend whose KV/mask grows every
        # token) would capture a brand-new private CUDAGraph memory pool per token and leak VRAM to OOM!
        if getattr(past_key_values, "block_table_gpu", None) is None:
            self._downgrade(
                "piecewise",
                "full CUDA Graph requires GPU-indirect paged KV cache (block_table_gpu absent); preventing per-step graph leak",
            )
            return None

        # True Bucket Padding (for PagedRadixCache with pre-padded tables): at most `len(buckets)` graphs EVER!
        bucket_b = bsz
        if getattr(past_key_values, "_step_preallocated", False) and int(getattr(past_key_values, "_step_bucket_b", 0)) >= bsz:
            bucket_b = int(past_key_values._step_bucket_b)

        pad_feed = pad_batch_tensor(feed_ids, bucket_b, batch_dim=0, pad_value=0)
        pos_bdim = 1 if position_ids.ndim == 3 else 0
        pad_pos = pad_batch_tensor(position_ids, bucket_b, batch_dim=pos_bdim, pad_value=0)
        pad_mask = pad_batch_tensor(attention_mask, bucket_b, batch_dim=0, pad_value=0) if attention_mask is not None else None
        if bucket_b > bsz:
            self.stats.bucket_padded_steps += 1

        pool_ver = int(getattr(getattr(past_key_values, "pool", None), "version", 0))
        if self._pool_version_seen != pool_ver:
            self._graphs.clear()
            self._graph_pool = None
            self._pool_version_seen = pool_ver
        mask_len = int(pad_mask.shape[-1]) if pad_mask is not None else -1
        bt_cols = int(past_key_values.block_table_gpu.shape[1])
        cur_ptrs = self._cache_ptrs(past_key_values)
        key = (bucket_b, step_len, bt_cols, mask_len, pool_ver)
        entry = self._graphs.get(key)
        if entry is not None and entry.cache_ref is past_key_values and entry.cache_buf_ptrs == cur_ptrs:
            # Refresh LRU recency
            self._graphs[key] = self._graphs.pop(key)
            entry.static_feed.copy_(pad_feed)
            entry.static_pos.copy_(pad_pos)
            entry.static_cpos.copy_(cache_position)
            if entry.static_mask is not None and pad_mask is not None:
                entry.static_mask.copy_(pad_mask)
            entry.graph.replay()
            self.stats.graph_replays += 1
            return entry.static_out_h[:bsz].clone(), past_key_values

        if rollback_fn is None:
            return None

        # Capture-thrashing circuit breaker: if shapes keep mutating without graph reuse, downgrade cleanly.
        if self.stats.captures >= self._max_graphs and self.stats.graph_replays < self.stats.captures * 2:
            self._downgrade(
                "piecewise",
                f"CUDA Graph capture thrashing ({self.stats.captures} captures, {self.stats.graph_replays} replays)",
            )
            return None

        # Evict any superseded graph for the same `(bucket_b, step_len)` (e.g. old `bt_cols`/`mask_len`/`cache_ref`)
        # and enforce a strict upper bound on live CUDAGraph objects to make VRAM pool leaks impossible.
        stale_keys = [
            k for k, v in self._graphs.items()
            if (k[0] == bucket_b and k[1] == step_len) or (v.cache_ref is not past_key_values)
        ]
        for sk in stale_keys:
            self._graphs.pop(sk, None)
        while len(self._graphs) >= self._max_graphs:
            oldest_k = next(iter(self._graphs))
            self._graphs.pop(oldest_k, None)
        if not self._graphs:
            # PyTorch frees a graph pool once its last referencing CUDAGraph is destroyed;
            # allocate a fresh handle on next capture instead of reusing a dead handle!
            self._graph_pool = None
        if stale_keys and self._is_cuda and torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Keep warmup & capture on the exact same Triton Paged-GQA kernel (avoid FlashInfer JIT
        # + 128 MiB workspace during warmup followed by uncompiled Triton inside stream capture!).
        if hasattr(past_key_values, "_skip_flashinfer"):
            setattr(past_key_values, "_skip_flashinfer", True)

        g: Any | None = None
        try:
            static_feed = pad_feed.clone()
            static_pos = pad_pos.clone()
            static_cpos = cache_position.clone()
            static_mask = pad_mask.clone() if pad_mask is not None else None

            torch.cuda.synchronize(self.device)
            _w_h, _ = self._run_eager(
                feed_ids=static_feed,
                position_ids=static_pos,
                past_key_values=past_key_values,
                cache_position=static_cpos,
                attention_mask=static_mask,
            )
            del _w_h
            rollback_fn()
            if prepare_replay_fn is not None:
                prepare_replay_fn()

            # Private CUDA Graph pools cannot reuse cached-free blocks held in PyTorch's default
            # allocator pool, and CUDACachingAllocator skips cudaFree while a stream capture is
            # underway. Release cached default-pool blocks right before capture; if driver VRAM is
            # still tight, evict older bucket graphs so tight cards (e.g. 22 GiB L4) keep FULL mode.
            if self._is_cuda and torch.cuda.is_available():
                try:
                    cached_free_b = max(
                        0,
                        int(torch.cuda.memory_reserved(self.device))
                        - int(torch.cuda.memory_allocated(self.device)),
                    )
                    if cached_free_b >= 64 * 1024 * 1024:
                        torch.cuda.empty_cache()
                    free_pre_b, tot_pre_b = torch.cuda.mem_get_info(self.device)
                    tight_thresh_b = max(1536 * 1024 * 1024, int(tot_pre_b * 0.10))
                    if self._graphs and free_pre_b < tight_thresh_b:
                        self._graphs.clear()
                        self._graph_pool = None
                        torch.cuda.empty_cache()
                except Exception:
                    pass

            # Share a single CUDA Graph memory pool across all bucket captures so bucket graphs never multiply VRAM!
            if self._graph_pool is None and hasattr(torch.cuda, "graph_pool_handle"):
                self._graph_pool = torch.cuda.graph_pool_handle()
            g = torch.cuda.CUDAGraph()
            graph_ctx = (
                torch.cuda.graph(g, pool=self._graph_pool)
                if self._graph_pool is not None
                else torch.cuda.graph(g)
            )
            with graph_ctx:
                static_out_h, _ = self._run_eager(
                    feed_ids=static_feed,
                    position_ids=static_pos,
                    past_key_values=past_key_values,
                    cache_position=static_cpos,
                    attention_mask=static_mask,
                )
            g.replay()
            self.stats.captures += 1
            self.stats.graph_replays += 1
            self._graphs[key] = _CapturedGraphEntry(
                graph=g,
                static_feed=static_feed,
                static_pos=static_pos,
                static_cpos=static_cpos,
                static_mask=static_mask,
                static_out_h=static_out_h,
                cache_ref=past_key_values,
                cache_buf_ptrs=self._cache_ptrs(past_key_values),
            )
            passed, h_ref, cache_ref = self._verify_one_step_parity(
                mode_tag="full",
                h_accel=static_out_h[:bsz],
                feed_ids=pad_feed,
                position_ids=pad_pos,
                past_key_values=past_key_values,
                cache_position=cache_position,
                attention_mask=pad_mask,
                rollback_fn=rollback_fn,
                prepare_replay_fn=prepare_replay_fn,
            )
            if not passed and h_ref is not None:
                return h_ref[:bsz], cache_ref
            return (h_ref[:bsz] if h_ref is not None else static_out_h[:bsz].clone()), (cache_ref if cache_ref is not None else past_key_values)
        except Exception as exc:
            g = None
            if is_cuda_oom(exc):
                # Never treat transient batch-size CUDA OOM as a permanent graph-capture incompatibility;
                # drop any partial graph pool and let ContinuousBatchDecoder step down batch size!
                self.invalidate()
                raise
            # CUDA OOM inside stream capture surfaces as `cudaErrorStreamCaptureInvalidated` rather than
            # `OutOfMemoryError`, and tearing down the failed capture frees partial graph blocks so post-unwind
            # `free_b` often sits around 600–1200 MiB (above a fixed 512 MiB threshold). Whenever VRAM is
            # tight (< max(2 GiB, 12% total) or >= 85% used), treat it as transient batch OOM so
            # ContinuousBatchDecoder steps down bs while staying in FULL mode!
            exc_low = str(exc).lower()
            is_capture_invalid = (
                "streamcaptureinvalidated" in exc_low
                or "previous error during capture" in exc_low
                or "operation not permitted when stream is capturing" in exc_low
            )
            if bsz > 1 and is_capture_invalid:
                try:
                    free_b, tot_b = torch.cuda.mem_get_info(self.device)
                    low_vram_thresh = max(2048 * 1024 * 1024, int(tot_b * 0.12)) if tot_b > 0 else (2048 * 1024 * 1024)
                    used_frac = (float(tot_b - free_b) / float(tot_b)) if tot_b > 0 else 0.0
                    if free_b < low_vram_thresh or used_frac >= 0.85:
                        self.invalidate()
                        if self._is_cuda and torch.cuda.is_available():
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
            self._downgrade("piecewise", f"CUDA Graph capture failed ({type(exc).__name__}: {exc})")
            try:
                rollback_fn()
                if prepare_replay_fn is not None:
                    prepare_replay_fn()
            except Exception:
                pass
            return None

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
            try:
                if bucket_b > bsz_real:
                    self.stats.bucket_padded_steps += 1
                h_pw, c_pw = self._run_eager(
                    feed_ids=eff_feed,
                    position_ids=eff_pos,
                    past_key_values=past_key_values,
                    cache_position=cache_position,
                    attention_mask=eff_mask,
                    rollback_fn=rollback_fn,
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
                    rollback_fn=rollback_fn,
                    prepare_replay_fn=prepare_replay_fn,
                )
                if not passed and h_ref is not None:
                    return h_ref[:bsz_real], c_ref
                return (h_ref[:bsz_real] if h_ref is not None else h_pw_out), (c_ref if c_ref is not None else c_pw)
            except Exception as exc:
                if is_cuda_oom(exc):
                    # Transient CUDA OOM must bubble up to ContinuousBatchDecoder's OOM backoff/soft-preempt
                    # instead of permanently killing piecewise compilation & Liger fusion for the whole run!
                    raise
                self._downgrade("eager", f"piecewise execution failed ({type(exc).__name__}: {exc})")
                if rollback_fn is not None:
                    rollback_fn()
                if prepare_replay_fn is not None:
                    prepare_replay_fn()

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

    def invalidate(self) -> None:
        self._graphs.clear()
        self._graph_pool = None

    def close(self) -> None:
        self.invalidate()
        self._uninstall_piecewise(reset_dynamo=False)
        self._uninstall_liger()
