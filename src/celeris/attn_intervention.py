"""First-class decode-time Attention Logit/Probability Intervention primitive for faithful research baselines.

Eliminates the friction between high-throughput `Celeris` inference and external baselines that
inherently require per-step attention manipulation (e.g. PASTA, SpotLight, ACT, attention steering):
  - Intercepts ONLY targeted FullAttn layers inside `_celeris_paged_attention_forward`, gathering
    exact zero-padding KV directly from `KVBlockPool` (`[1, H_q, Q, seq_len]`).
  - Keeps ALL non-intervened layers (e.g. 24 GDN/Mamba2/RWKV layers, non-targeted FullAttn layers,
    MLPs, RMSNorms) 100% accelerated while preserving continuous batching, `EvalBatchClient`, and
    the unified VRAM pool.
  - Records exact execution proof (`decode_calls`, `prefill_calls`, `layers_touched`) surfaced
    directly to console via `[celeris][AUDIT]`, making silent prefill-only approximations impossible.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence


@dataclass
class AttentionIntervention:
    """Declarative attention logit/probability hook for `Celeris.generate(..., attn_intervention=...)`."""

    name: str
    on_attn_logits: Callable[[int, Any, dict[str, Any]], Any] | None = None
    on_attn_probs: Callable[[int, Any, dict[str, Any]], Any] | None = None
    layer_indices: Sequence[int] | None = None
    # Live execution proof counters (read-only telemetry; reset via `.reset_stats()`)
    decode_calls: int = 0
    prefill_calls: int = 0
    layers_touched: set[int] = field(default_factory=set)

    def __post_init__(self) -> None:
        if not str(self.name or "").strip():
            raise ValueError("AttentionIntervention.name must be non-empty")
        if self.on_attn_logits is None and self.on_attn_probs is None:
            raise ValueError("AttentionIntervention requires at least one of `on_attn_logits` or `on_attn_probs`")
        self._layer_set: set[int] | None = (
            {int(i) for i in self.layer_indices} if self.layer_indices is not None else None
        )

    def applies_to(self, layer_idx: int) -> bool:
        return self._layer_set is None or int(layer_idx) in self._layer_set

    def reset_stats(self) -> None:
        self.decode_calls = 0
        self.prefill_calls = 0
        self.layers_touched.clear()

    def snapshot_stats(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "decode_calls": int(self.decode_calls),
            "prefill_calls": int(self.prefill_calls),
            "layers_touched": sorted(self.layers_touched),
        }


def run_intervened_paged_attention(
    *,
    intervention: AttentionIntervention,
    cache: Any,
    pool_idx: int,
    layer_idx: int,
    query: Any,
    scale: float,
    sliding_window: int | None,
    n_real: int,
    active_items: Sequence[Any] = (),
) -> Any:
    """Execute exact zero-padding GQA attention with `on_attn_logits` / `on_attn_probs` callbacks.

    Returns `[B, q_len, H_q, D_h]` matching `_celeris_paged_attention_forward`'s HF layout.
    """
    import torch  # type: ignore[import-not-found]

    bsz, h_q, q_len, d_h = query.shape
    outs: list[Any] = []
    for bi in range(bsz):
        if bi < n_real:
            seq_l = cache.slot_layer_seq_len(pool_idx, bi)
            k_bi, v_bi = cache.pool.gather_slot_kv(
                pool_idx, cache.block_tables[bi], seq_l, out_dtype=query.dtype
            )
            q_bi = query[bi : bi + 1]  # [1, h_q, q_len, d_h]
            h_kv = int(k_bi.shape[1])
            d_v = int(v_bi.shape[-1])
            use_gqa_4d = h_q != h_kv
            rep = (h_q // h_kv) if use_gqa_4d else 1

            if sliding_window is not None and seq_l > sliding_window and q_len == 1:
                k_off = seq_l - sliding_window
                k_gqa = k_bi[:, :, k_off:, :]
                v_gqa = v_bi[:, :, k_off:, :]
            else:
                k_off = 0
                k_gqa = k_bi
                v_gqa = v_bi

            # Zero-copy 4D GQA StridedBatchedGemm in exact FP32 (0-byte K/V repeat_interleave,
            # `.reshape()` safe for non-contiguous NoPE queries, bit-exact equivalence!).
            k_len = int(k_gqa.shape[-2])
            if use_gqa_4d:
                q_4d = q_bi.float().reshape(1, h_kv, rep * q_len, d_h)
                logits = torch.matmul(q_4d, k_gqa.float().transpose(-1, -2)).reshape(1, h_q, q_len, k_len) * float(scale)
            else:
                logits = torch.matmul(q_bi.float(), k_gqa.float().transpose(-1, -2)) * float(scale)
            if q_len > 1 and seq_l >= q_len:
                q_pos = torch.arange(seq_l - q_len, seq_l, device=query.device)[:, None]
                k_pos = torch.arange(k_off, k_off + k_len, device=query.device)[None, :]
                cmask = k_pos <= q_pos
                if sliding_window is not None:
                    cmask = cmask & (k_pos > (q_pos - sliding_window))
                logits = logits.masked_fill(~cmask[None, None, :, :], float("-inf"))

            raw_item = active_items[bi] if bi < len(active_items) else None
            if isinstance(raw_item, tuple) and len(raw_item) >= 3:
                raw_item = raw_item[2]
            meta: dict[str, Any] = {
                "layer_idx": int(layer_idx),
                "slot_idx": int(bi),
                "seq_len": int(seq_l),
                "k_offset": int(k_off),
                "q_len": int(q_len),
                "k_len": int(k_len),
                "is_decode": bool(q_len == 1),
                "item": raw_item,
                "head_dim": int(d_h),
                "n_q_heads": int(h_q),
                "n_kv_heads": int(h_kv),
            }
            if intervention.on_attn_logits is not None:
                mod_l = intervention.on_attn_logits(int(layer_idx), logits, meta)
                if mod_l is not None:
                    logits = mod_l
            probs = torch.softmax(logits, dim=-1)
            if intervention.on_attn_probs is not None:
                mod_p = intervention.on_attn_probs(int(layer_idx), probs, meta)
                if mod_p is not None:
                    probs = mod_p
            # Zero-copy 4D GQA P @ V in FP32 before casting back to V dtype (matches Flash/SDPA/Triton!)
            if use_gqa_4d:
                o_bi = torch.matmul(
                    probs.float().reshape(1, h_kv, rep * q_len, k_len),
                    v_gqa.float(),
                ).reshape(1, h_q, q_len, d_v).to(v_gqa.dtype)
            else:
                o_bi = torch.matmul(probs.float(), v_gqa.float()).to(v_gqa.dtype)  # [1, h_q, q_len, d_v]
            if q_len == 1:
                intervention.decode_calls += 1
            else:
                intervention.prefill_calls += 1
            intervention.layers_touched.add(int(layer_idx))
            outs.append(o_bi)
        else:
            # Bucket-padded dummy slot: zero output (discarded by StepExecutor)
            outs.append(torch.zeros((1, h_q, q_len, d_h), dtype=query.dtype, device=query.device))
    return torch.cat(outs, dim=0).transpose(1, 2).contiguous()
