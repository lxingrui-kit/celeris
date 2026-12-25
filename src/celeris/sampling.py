"""Vectorized batch-size and slot-order invariant token sampling."""
from __future__ import annotations

from typing import Any


def sample_next_tokens_deterministic(
    logits: Any,
    *,
    temperature: float,
    top_p: float,
    generators: list[Any | None] | None = None,
    uniforms: Any | None = None,
) -> Any:
    """Vectorized batch-size and slot-order invariant greedy/nucleus sampling (1 GPU kernel)."""
    import torch  # type: ignore[import-not-found]

    if float(temperature) <= 0.0:
        return torch.argmax(logits, dim=-1)
    b = int(logits.shape[0])
    dev = logits.device
    scaled = logits.float() / float(temperature)
    tp = float(top_p)

    if uniforms is not None:
        u_col = uniforms.to(device=dev, dtype=torch.float32)
        if u_col.ndim == 1:
            u_col = u_col.unsqueeze(-1)
    elif generators is not None:
        u_vals = [
            torch.rand((1, 1), device=gen.device, dtype=torch.float32, generator=gen)
            if gen is not None
            else torch.rand((1, 1), device="cpu", dtype=torch.float32)
            for gen in (generators[bi] if bi < len(generators) else None for bi in range(b))
        ]
        u_col = torch.cat([u.to(device=dev) for u in u_vals], dim=0)
    else:
        u_col = torch.rand((b, 1), device=dev, dtype=torch.float32)
    u_col = u_col.clamp(min=0.0, max=1.0 - 1e-7)

    if 0.0 < tp < 1.0:
        vocab_n = int(scaled.shape[-1])
        # Fast top-k nucleus path for large vocabularies (e.g. 152K-248K): avoids O(V log V) full sort
        # whenever the top-2048 tokens already cover `top_p` probability mass (exact full-sort fallback).
        if vocab_n > 4096:
            k_fast = 2048
            log_z = torch.logsumexp(scaled, dim=-1, keepdim=True)
            top_vals, top_idx = torch.topk(scaled, k=k_fast, dim=-1, largest=True, sorted=True)
            top_probs = torch.exp(top_vals - log_z)
            top_cum = torch.cumsum(top_probs, dim=-1)
            if bool((top_cum[:, -1] >= tp).all().item()):
                remove = (top_cum - top_probs) > tp
                remove[:, 0] = False
                masked_probs = top_probs.masked_fill(remove, 0.0)
                cdf = torch.cumsum(masked_probs, dim=-1)
                cdf = cdf / cdf[:, -1:].clamp(min=1e-12)
                cdf[:, -1] = 1.0
                pick = torch.searchsorted(cdf, u_col, right=False).squeeze(-1).clamp(max=k_fast - 1)
                return top_idx.gather(1, pick.unsqueeze(-1)).squeeze(-1)

        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove = cum_probs - sorted_probs > tp
        remove[:, 0] = False
        masked_probs = sorted_probs.masked_fill(remove, 0.0)
        cdf = torch.cumsum(masked_probs, dim=-1)
        cdf = cdf / cdf[:, -1:].clamp(min=1e-12)
        cdf[:, -1] = 1.0
        pick = torch.searchsorted(cdf, u_col, right=False).squeeze(-1).clamp(max=vocab_n - 1)
        return sorted_idx.gather(1, pick.unsqueeze(-1)).squeeze(-1)

    probs = torch.softmax(scaled, dim=-1)
    cdf = torch.cumsum(probs, dim=-1)
    cdf[:, -1] = 1.0
    return torch.searchsorted(cdf, u_col, right=False).squeeze(-1).clamp(max=int(probs.shape[-1]) - 1)
