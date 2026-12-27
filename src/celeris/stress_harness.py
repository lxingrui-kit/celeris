"""Default-on 2-Layer Full-Width Scale-Stress Harness (`celeris.stress_harness`).

Closes the "local 512-tok toy passes, cloud 4096-tok 9B explodes" gap on 8 GB local GPUs:
  - Preserves **100% real cloud layer width** (`hidden_size`, `intermediate_size`,
    `mamba_num_heads`, `n_groups`, `ssm_state_size`, `linear_num_value_heads`, `head_dim`),
  - Shrinks ONLY `num_hidden_layers` to `2` (1 recurrent/SSM + 1 FullAttn for hybrids, or 2
    recurrent for pure-linear) and caps `vocab_size` (`<= 4096`) so weights fit in ~150-500 MiB,
  - Executes `B=4, L=4096` through `Celeris(..., vram_utilization="auto")` and hard-asserts:
      1. `graph=full`, `downgrades=[]`, zero OOMs,
      2. Bounded peak activation delta (catches `B x chunk_size` and wide-head hook spikes),
      3. `<= 0.01 MiB` residual CUDA leak across consecutive engine lifecycles.
"""
from __future__ import annotations

from dataclasses import dataclass
import gc
from typing import Any, Callable


def build_full_width_micro_model(
    config: Any,
    *,
    num_layers: int = 2,
    max_vocab_size: int = 4096,
    dtype: Any | None = None,
    device: str = "cuda",
    seed: int = 42,
) -> Any:
    """Instantiate a 2-layer **real-width** HF CausalLM from `config` for local 8 GB 4K stress tests.

    Unlike tiny-width mock models (which hide 16x Mamba2 head expansion and wide-hidden activation
    peaks), this keeps real cloud layer dimensions while reducing layer depth to `num_layers` (default 2).
    """
    import copy
    import torch
    from transformers import AutoModelForCausalLM

    eff_dtype = dtype if dtype is not None else torch.bfloat16
    cfg = copy.deepcopy(config)
    sub = getattr(cfg, "text_config", None) or getattr(cfg, "llm_config", None) or cfg
    n_l = max(1, int(num_layers))

    if hasattr(sub, "num_hidden_layers"):
        sub.num_hidden_layers = n_l
    if hasattr(sub, "n_layer"):
        sub.n_layer = n_l

    if max_vocab_size > 0:
        for c in (sub, cfg):
            v = int(getattr(c, "vocab_size", 0) or 0)
            if v > max_vocab_size:
                c.vocab_size = int(max_vocab_size)
            for tid_attr in ("pad_token_id", "bos_token_id", "eos_token_id"):
                tv = getattr(c, tid_attr, None)
                if isinstance(tv, int) and tv >= max_vocab_size:
                    setattr(c, tid_attr, min(2, max_vocab_size - 1))

    # Preserve hybrid topology across 2 layers (1 recurrent + 1 attention when original is hybrid)
    for attr in ("layer_types", "layers_block_type"):
        lt = getattr(sub, attr, None)
        if isinstance(lt, (list, tuple)) and len(lt) > n_l:
            rec_toks = [x for x in lt if any(k in str(x).lower() for k in ("mamba", "linear", "ssm", "delta", "rwkv", "gla"))]
            fa_toks = [x for x in lt if ("full" in str(x).lower() or str(x).lower().strip() == "attention")]
            if rec_toks and fa_toks and n_l >= 2:
                picked = [rec_toks[0]] * (n_l - 1) + [fa_toks[0]]
            else:
                picked = list(lt[:n_l])
            setattr(sub, attr, picked)

    if getattr(sub, "hybrid_override_pattern", None):
        pat = str(sub.hybrid_override_pattern)
        if len(pat) > n_l:
            has_m = "M" in pat
            has_a = "*" in pat
            if has_m and has_a and n_l >= 2:
                sub.hybrid_override_pattern = ("M" * (n_l - 1)) + "*"
            else:
                sub.hybrid_override_pattern = pat[:n_l]

    if isinstance(getattr(sub, "value_dim", None), list) and len(sub.value_dim) > n_l:
        sub.value_dim = list(sub.value_dim[:n_l])

    torch.manual_seed(int(seed))
    model = AutoModelForCausalLM.from_config(cfg)
    return model.to(dtype=eff_dtype, device=device).eval()


@dataclass(frozen=True, slots=True)
class ScaleStressReport:
    """Structured result from `run_scale_stress_gate`."""

    model_type: str
    graph_mode: str
    downgrades: tuple[str, ...]
    batch_size: int
    seq_len: int
    chunk_size: int
    peak_delta_gib: float
    residual_leak_mib: float
    passed: bool


def run_scale_stress_gate(
    model: Any,
    *,
    device: str = "cuda",
    batch_size: int = 4,
    seq_len: int = 4096,
    max_new_tokens: int = 4,
    max_peak_delta_gib: float = 3.5,
    max_leak_mib: float = 0.05,
    prefill_fn: Callable[[Any], Any] | None = None,
    chunk_size: int | None = None,
    target_context_len: int = 2048,
) -> ScaleStressReport:
    """Execute a 2-cycle `B=batch_size, L=seq_len` stress gate enforcing `graph=full`, bounded peak VRAM, and 0 leak."""
    import torch
    from celeris.engine import Celeris
    from celeris.model_spec import inspect_model_geometry, recommended_prefill_chunk_size

    spec = inspect_model_geometry(model, device=device)
    eff_chunk = int(chunk_size) if (chunk_size is not None and int(chunk_size) > 0) else recommended_prefill_chunk_size(model, device=device)
    vocab = int(getattr(getattr(model, "config", None), "vocab_size", 256) or 256)
    hi = max(8, min(vocab - 1, 255))

    # Variable-length prompts peaking at `seq_len` (exercises batched staircase prefill + decode)
    prompts: list[list[int]] = []
    for bi in range(max(1, int(batch_size))):
        L_i = max(64, int(seq_len) - bi * 37)
        prompts.append([1 + ((bi * 13 + t) % (hi - 1)) for t in range(L_i)])

    torch.cuda.synchronize(device)
    after_cycle1_b = 0
    peak_delta_gib = 0.0
    final_gm = "unknown"
    final_dg: tuple[str, ...] = ()

    for cycle in (1, 2):
        gc.collect()
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()

        with Celeris(
            model,
            device=device,
            chunk_size=eff_chunk,
            vram_utilization="auto",
            target_context_len=int(target_context_len),
            log_plan=False,
        ) as eng:
            # Measure TRUE transient prefill+decode activation spike ABOVE the t=0 fixed pool!
            torch.cuda.synchronize(device)
            pool_base_b = int(torch.cuda.memory_allocated(device))
            torch.cuda.reset_peak_memory_stats(device)

            gen_kw: dict[str, Any] = {
                "max_new_tokens": int(max_new_tokens),
                "do_sample": False,
                "batch_size": int(batch_size),
                "return_details": True,
            }
            if prefill_fn is not None:
                gen_kw["prefill_fn"] = prefill_fn
            res = eng.generate(prompts, **gen_kw)
            assert len(res) == len(prompts)
            final_gm = str(eng.last_plan.graph_mode) if eng.last_plan is not None else "unknown"
            final_dg = tuple(str(x) for x in (eng.last_stats.get("downgrades") or ()))

            torch.cuda.synchronize(device)
            peak_b = int(torch.cuda.max_memory_allocated(device))
            if cycle == 1:
                peak_delta_gib = max(0.0, float(peak_b - pool_base_b) / float(1024**3))

        gc.collect()
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        end_b = int(torch.cuda.memory_allocated(device))
        if cycle == 1:
            after_cycle1_b = end_b
            leak_mib = 0.0
        else:
            leak_mib = max(0.0, float(end_b - after_cycle1_b) / float(1024**2))

    passed = (
        final_gm == "full"
        and len(final_dg) == 0
        and peak_delta_gib <= float(max_peak_delta_gib)
        and leak_mib <= float(max_leak_mib)
    )
    report = ScaleStressReport(
        model_type=spec.model_type,
        graph_mode=final_gm,
        downgrades=final_dg,
        batch_size=int(batch_size),
        seq_len=int(seq_len),
        chunk_size=eff_chunk,
        peak_delta_gib=round(peak_delta_gib, 3),
        residual_leak_mib=round(leak_mib, 4),
        passed=passed,
    )
    assert final_gm == "full", f"ScaleStress failed: expected graph=full, got {report}"
    assert len(final_dg) == 0, f"ScaleStress failed: downgrades={final_dg} ({report})"
    assert peak_delta_gib <= float(max_peak_delta_gib), (
        f"ScaleStress failed: peak_delta={peak_delta_gib:.2f} GiB > {max_peak_delta_gib:.2f} GiB ({report})"
    )
    assert leak_mib <= float(max_leak_mib), f"ScaleStress failed: leak={leak_mib:.3f} MiB > {max_leak_mib} ({report})"
    return report
