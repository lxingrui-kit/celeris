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


class SlotNgramIndex:
    """O(1)-per-step incremental suffix hash index for a single active decode slot."""

    __slots__ = ("tokens", "min_ngram", "max_ngram", "_last_end", "_indexed_to")

    def __init__(self, prompt_ids: Sequence[int], *, min_ngram: int, max_ngram: int) -> None:
        self.tokens: list[int] = [int(x) for x in prompt_ids]
        self.min_ngram = max(1, int(min_ngram))
        self.max_ngram = max(self.min_ngram, int(max_ngram))
        self._last_end: dict[tuple[int, ...], int] = {}
        self._indexed_to: int = 0
        self._index_up_to(len(self.tokens))

    def _index_up_to(self, n_total: int) -> None:
        # An n-gram ending at `end` has a continuation iff `end < n_total`.
        toks = self.tokens
        min_ng = self.min_ngram
        max_ng = self.max_ngram
        last_end = self._last_end
        start_end = max(min_ng, self._indexed_to)
        limit = n_total - 1  # inclusive max `end` with at least 1 token following
        for end in range(start_end, limit + 1):
            hi_ng = max_ng if max_ng <= end else end
            for ng in range(min_ng, hi_ng + 1):
                last_end[tuple(toks[end - ng : end])] = end
        if n_total > 0:
            self._indexed_to = n_total

    def sync_generated(self, generated_tokens: Sequence[int], prompt_len: int) -> None:
        """Append only newly generated tokens since last sync in O(delta * max_ngram) time."""
        target_len = int(prompt_len) + len(generated_tokens)
        cur_len = len(self.tokens)
        if target_len > cur_len:
            gen_start = max(0, cur_len - int(prompt_len))
            for tok in generated_tokens[gen_start:]:
                self.tokens.append(int(tok))
            self._index_up_to(len(self.tokens))

    def propose(self, num_draft_tokens: int) -> list[int]:
        """O(1) longest-suffix draft lookup with recency priority."""
        toks = self.tokens
        n = len(toks)
        if n < self.min_ngram + 1:
            return []
        max_ng = min(self.max_ngram, n - 1)
        last_end = self._last_end
        for ng in range(max_ng, self.min_ngram - 1, -1):
            cand_start = last_end.get(tuple(toks[n - ng : n]))
            if cand_start is not None and cand_start < n:
                cand_end = min(n, cand_start + num_draft_tokens)
                if cand_end > cand_start:
                    return toks[cand_start:cand_end]
        return []


class PromptLookupSpeculator:
    """Zero-VRAM n-gram suffix matcher & exact multi-token greedy verifier."""

    def __init__(
        self,
        *,
        max_ngram: int = 4,
        min_ngram: int = 3,
        num_draft_tokens: int = 4,
    ) -> None:
        self.max_ngram = max(1, int(max_ngram))
        self.min_ngram = max(1, min(int(min_ngram), self.max_ngram))
        self.num_draft_tokens = max(1, int(num_draft_tokens))
        self.stats = SpeculativeStats()

    def build_slot_index(self, prompt_ids: Sequence[int]) -> SlotNgramIndex:
        """Create a persistent O(1)-per-token incremental suffix index for one slot."""
        return SlotNgramIndex(prompt_ids, min_ngram=self.min_ngram, max_ngram=self.max_ngram)

    def propose(self, history: Sequence[int]) -> list[int]:
        """Return up to `num_draft_tokens` candidate tokens continuing the longest trailing n-gram match."""
        n = len(history)
        min_ng = self.min_ngram
        if n < min_ng + 1:
            return []
        max_ng = min(self.max_ngram, n - 1)
        last_tok = history[n - 1]
        best_len = 0
        best_end = -1
        # Single reverse pass filtering on `last_tok` first (skips >99% of positions in 1 compare),
        # returning immediately on the most-recent `max_ng` match while preserving exact longest + recency order.
        for pos in range(n - 2, min_ng - 2, -1):
            if history[pos] != last_tok:
                continue
            lim = max_ng if (pos + 1) >= max_ng else (pos + 1)
            ml = 1
            while ml < lim and history[pos - ml] == history[n - 1 - ml]:
                ml += 1
            if ml >= min_ng:
                if ml == max_ng:
                    cand_start = pos + 1
                    cand_end = min(n, cand_start + self.num_draft_tokens)
                    return [int(x) for x in history[cand_start:cand_end]]
                if ml > best_len:
                    best_len = ml
                    best_end = pos + 1
        if best_end >= 0:
            cand_end = min(n, best_end + self.num_draft_tokens)
            if cand_end > best_end:
                return [int(x) for x in history[best_end:cand_end]]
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
