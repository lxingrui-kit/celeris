"""Lossless Prompt-Lookup Speculative Decoding (zero draft model, zero extra VRAM, exact greedy parity).

Matches the longest trailing n-gram (`max_ngram .. min_ngram`) of each active sequence against
its earlier `(prompt_ids + generated_ids)` history, drafts up to `num_draft_tokens` candidate
continuations, and verifies all `1 + K` tokens in a single batched forward pass.

Mathematical guarantee:
  For greedy decoding (`temperature == 0.0`), the accepted tokens are **100% bit-exact** with
  standard 1-token-at-a-time autoregressive decoding (every accepted draft token `d_j` strictly
  satisfies `d_j == argmax(logits_j)`, followed by exact bonus token `argmax(logits_m)`).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence


@dataclass
class SpeculativeStats:
    """Acceptance telemetry for Prompt-Lookup Speculative Decoding."""

    draft_steps: int = 0
    draft_tokens_proposed: int = 0
    draft_tokens_accepted: int = 0
    bonus_tokens_emitted: int = 0

    @property
    def acceptance_rate(self) -> float:
        if self.draft_tokens_proposed <= 0:
            return 0.0
        return float(self.draft_tokens_accepted) / float(self.draft_tokens_proposed)


class PromptLookupSpeculator:
    """Zero-VRAM n-gram suffix matcher & exact multi-token greedy verifier."""

    def __init__(
        self,
        *,
        max_ngram: int = 4,
        min_ngram: int = 1,
        num_draft_tokens: int = 4,
    ) -> None:
        self.max_ngram = max(1, int(max_ngram))
        self.min_ngram = max(1, min(int(min_ngram), self.max_ngram))
        self.num_draft_tokens = max(1, int(num_draft_tokens))
        self.stats = SpeculativeStats()

    def propose(self, history: Sequence[int]) -> list[int]:
        """Return up to `num_draft_tokens` candidate tokens continuing the longest trailing n-gram match."""
        n = len(history)
        if n < self.min_ngram + 1:
            return []
        max_ng = min(self.max_ngram, n - 1)
        # Prefer longest n-gram match, searching most-recent occurrence first (recency bias for CoT/code/QA).
        for ng in range(max_ng, self.min_ngram - 1, -1):
            needle = history[n - ng : n]
            # Candidate match end `pos + ng` must leave >= 1 token before `n` to propose.
            for start in range(n - ng - 1, -1, -1):
                matched = True
                for off in range(ng):
                    if history[start + off] != needle[off]:
                        matched = False
                        break
                if matched:
                    cand_start = start + ng
                    cand_end = min(n, cand_start + self.num_draft_tokens)
                    if cand_end > cand_start:
                        return [int(x) for x in history[cand_start:cand_end]]
        return []

    def verify_greedy_single(
        self,
        *,
        draft_tokens: Sequence[int],
        verify_logits: Any,  # [K + 1, V] logits for [feed_tok, d_0, ..., d_{K-1}]
    ) -> tuple[list[int], int]:
        """Verify `draft_tokens` against `verify_logits` (`[K + 1, V]`).

        Returns `(emitted_tokens, n_accepted_drafts)` where:
          - `verify_logits[0]` predicts the token after `feed_tok` (checked against `draft[0]`),
          - `verify_logits[j]` predicts the token after `draft[j - 1]` (checked against `draft[j]`),
          - `emitted_tokens` has length `n_accepted_drafts + 1` (the exact greedy prefix + bonus token),
          - and the caller should keep `n_accepted_drafts + 1` new KV entries (cropping the rejected tail!).
        """
        import torch  # type: ignore[import-not-found]

        preds = torch.argmax(verify_logits, dim=-1).tolist()
        k = len(draft_tokens)
        emitted: list[int] = []
        accepted = 0
        for j in range(k):
            p_j = int(preds[j])
            emitted.append(p_j)
            if p_j == int(draft_tokens[j]):
                accepted += 1
            else:
                # Mismatch at j: `p_j` IS the exact greedy token at position j; stop!
                self.stats.draft_steps += 1
                self.stats.draft_tokens_proposed += k
                self.stats.draft_tokens_accepted += accepted
                self.stats.bonus_tokens_emitted += 1
                return emitted, accepted
        # All K draft tokens matched! Emit the bonus token predicted after `draft[K - 1]`.
        emitted.append(int(preds[k]))
        self.stats.draft_steps += 1
        self.stats.draft_tokens_proposed += k
        self.stats.draft_tokens_accepted += accepted
        self.stats.bonus_tokens_emitted += 1
        return emitted, accepted

    def propose_batch(
        self,
        histories: Sequence[Sequence[int] | None],
        rem_caps: Sequence[int],
    ) -> list[list[int]]:
        """Propose independent per-slot draft lists for a batch of active streams (`B >= 1`)."""
        out: list[list[int]] = []
        for hist, cap in zip(histories, rem_caps):
            if hist is None or int(cap) <= 0:
                out.append([])
            else:
                out.append(self.propose(hist)[: int(cap)])
        return out

    def verify_greedy_batch(
        self,
        *,
        drafts_per_slot: Sequence[Sequence[int]],
        verify_logits: Any,  # [B, 1 + K_max, V]
    ) -> list[int]:
        """Verify heterogeneous per-slot drafts in ONE batched forward; returns `[n_accepted_bi]`."""
        import torch  # type: ignore[import-not-found]

        preds_mat = torch.argmax(verify_logits, dim=-1).tolist()  # [B][1 + K_max]
        accepted_counts: list[int] = []
        any_proposed = False
        for bi, drafts in enumerate(drafts_per_slot):
            k = len(drafts)
            if k <= 0:
                accepted_counts.append(0)
                continue
            any_proposed = True
            preds = preds_mat[bi]
            acc = 0
            for j in range(k):
                if int(preds[j]) == int(drafts[j]):
                    acc += 1
                else:
                    break
            accepted_counts.append(acc)
            self.stats.draft_tokens_proposed += k
            self.stats.draft_tokens_accepted += acc
            self.stats.bonus_tokens_emitted += 1
        if any_proposed:
            self.stats.draft_steps += 1
        return accepted_counts
