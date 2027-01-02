"""Prompt normalization, tokenization, multimodal/M-RoPE encoding, and output formatting (`celeris.prompt_io`)."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Callable, Sequence

from celeris.paged_radix import hash_media_tensor, make_multimodal_prefix_key


def infer_device(model: Any, device: Any | None) -> Any:
    import torch  # type: ignore[import-not-found]

    if device is not None:
        return torch.device(device)
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def infer_eos_ids(model: Any, tokenizer: Any | None, eos_token_id: int | Sequence[int] | None) -> set[int]:
    out: set[int] = set()
    if eos_token_id is not None:
        if isinstance(eos_token_id, int):
            out.add(int(eos_token_id))
        else:
            for x in eos_token_id:
                if x is not None:
                    out.add(int(x))
        return out
    for obj in (tokenizer, getattr(model, "generation_config", None), getattr(model, "config", None)):
        if obj is None:
            continue
        raw = getattr(obj, "eos_token_id", None)
        if isinstance(raw, int):
            out.add(int(raw))
        elif isinstance(raw, (list, tuple, set)):
            for x in raw:
                if x is not None:
                    out.add(int(x))
    return out


def emb_vocab_limit(model: Any) -> int | None:
    try:
        from celeris.kv_utils import unwrap_inner_and_layers

        _inner, _layers, emb, _lm = unwrap_inner_and_layers(model)
        n = getattr(emb, "num_embeddings", None)
        if isinstance(n, int) and n > 0:
            return n
        w = getattr(emb, "weight", None)
        if w is not None and hasattr(w, "shape") and len(w.shape) >= 1:
            return int(w.shape[0])
    except Exception:
        pass
    return None


def infer_pad_id(model: Any, tokenizer: Any | None, pad_token_id: int | None, eos_ids: set[int]) -> int:
    vocab_lim = emb_vocab_limit(model)

    def _valid(tid: Any) -> int | None:
        if tid is None:
            return None
        v = int(tid)
        if v < 0:
            return None
        if vocab_lim is not None and v >= vocab_lim:
            return None
        return v

    c = _valid(pad_token_id)
    if c is not None:
        return c
    for obj in (tokenizer, getattr(model, "generation_config", None), getattr(model, "config", None)):
        if obj is None:
            continue
        c = _valid(getattr(obj, "pad_token_id", None))
        if c is not None:
            return c
    valid_eos = [v for v in (int(e) for e in eos_ids) if _valid(v) is not None]
    return min(valid_eos) if valid_eos else 0


def normalize_prompts(
    prompts: Any,
    *,
    pad_id: int,
    has_tokenizer: bool,
    allow_custom: bool = False,
) -> tuple[list[tuple[int, str, Any]], bool, bool]:
    """Normalize input prompts into `[(orig_idx, kind, payload)]`.

    Handles `str`, `list[str]`, `Tensor`, `list[Tensor]`, `list[list[int]]`, `dict`, AND
    `collections.abc.Mapping` (including `transformers` v5 `BatchEncoding` from `apply_chat_template`).
    Returns `(items, is_single, default_return_text)`.
    """
    import torch  # type: ignore[import-not-found]

    if isinstance(prompts, str):
        return [(0, "text", prompts)], True, True
    if hasattr(prompts, "prompt_ids") and not isinstance(prompts, Mapping):
        return [(0, "custom", prompts)], True, has_tokenizer
    if isinstance(prompts, Mapping):
        inp = prompts.get("input_ids")
        only_text_keys = set(prompts.keys()).issubset({"input_ids", "attention_mask", "token_type_ids"})
        if only_text_keys and isinstance(inp, torch.Tensor) and inp.ndim == 2 and int(inp.shape[0]) > 1:
            am = prompts.get("attention_mask")
            rows: list[tuple[int, str, Any]] = []
            for idx in range(int(inp.shape[0])):
                raw = inp[idx].tolist()
                if isinstance(am, torch.Tensor) and am.ndim == 2 and int(am.shape[0]) == int(inp.shape[0]):
                    mask_row = am[idx].tolist()
                    ids = [int(t) for t, m in zip(raw, mask_row) if int(m) != 0] or [int(x) for x in raw]
                else:
                    start = 0
                    while start < len(raw) - 1 and int(raw[start]) == pad_id:
                        start += 1
                    ids = [int(x) for x in raw[start:]]
                rows.append((idx, "ids", ids))
            return rows, False, has_tokenizer
        if only_text_keys and isinstance(inp, (list, tuple)) and inp and isinstance(inp[0], (list, tuple)):
            rows = [(i, "ids", [int(x) for x in row]) for i, row in enumerate(inp)]
            return rows, False, has_tokenizer
        return [(0, "dict", dict(prompts))], True, has_tokenizer
    if isinstance(prompts, torch.Tensor):
        if prompts.ndim == 1:
            ids = [int(x) for x in prompts.tolist() if int(x) != pad_id] or [int(x) for x in prompts.tolist()]
            return [(0, "ids", ids)], True, False
        if prompts.ndim == 2:
            rows = []
            for idx in range(int(prompts.shape[0])):
                raw = prompts[idx].tolist()
                start = 0
                while start < len(raw) - 1 and int(raw[start]) == pad_id:
                    start += 1
                rows.append((idx, "ids", [int(x) for x in raw[start:]]))
            return rows, False, False
        raise ValueError(f"Unsupported tensor prompt ndim={prompts.ndim}; expected 1D or 2D")

    seq = list(prompts)
    if not seq:
        return [], False, has_tokenizer
    first = seq[0]
    if isinstance(first, str):
        return [(i, "text", s) for i, s in enumerate(seq)], False, has_tokenizer
    if isinstance(first, Mapping):
        return [(i, "dict", dict(d)) for i, d in enumerate(seq)], False, has_tokenizer
    if isinstance(first, torch.Tensor):
        rows = [(i, "ids", [int(x) for x in t.reshape(-1).tolist()]) for i, t in enumerate(seq)]
        return rows, False, False
    if isinstance(first, (list, tuple)):
        return [(i, "ids", [int(x) for x in row]) for i, row in enumerate(seq)], False, False
    if isinstance(first, int):
        return [(0, "ids", [int(x) for x in seq])], True, False
    if allow_custom or hasattr(first, "prompt_ids"):
        return [(i, "custom", it) for i, it in enumerate(seq)], False, has_tokenizer
    raise TypeError(f"Unsupported prompt element type: {type(first).__name__}")


def prepare_prompt_item(
    entry: tuple[int, str, Any],
    *,
    tokenizer: Any | None,
    add_special_tokens: bool = True,
) -> dict[str, Any]:
    """Tokenize/normalize one `(idx, kind, raw)` entry into a prefill-ready dict."""
    import torch  # type: ignore[import-not-found]

    idx, kind, raw = entry
    if kind == "text":
        if tokenizer is None:
            raise ValueError("Text prompts require passing `tokenizer` to InferenceEngine")
        enc = tokenizer(raw, add_special_tokens=add_special_tokens, return_attention_mask=False)
        ids = [int(x) for x in enc["input_ids"]]
        return {
            "idx": idx,
            "prompt_ids": ids,
            "input_ids": torch.tensor([ids], dtype=torch.long),
        }
    if kind == "ids":
        ids = list(raw)
        return {
            "idx": idx,
            "prompt_ids": ids,
            "input_ids": torch.tensor([ids], dtype=torch.long),
        }
    d = dict(raw)
    d["idx"] = idx
    if "input_ids" not in d and "inputs_embeds" not in d:
        raw_txt = d.get("prompt") if isinstance(d.get("prompt"), str) else d.get("text")
        if isinstance(raw_txt, str):
            if tokenizer is None:
                raise ValueError("Dict prompts with `prompt`/`text` string require passing `tokenizer` to InferenceEngine")
            enc = tokenizer(raw_txt, add_special_tokens=add_special_tokens, return_attention_mask=False)
            ids = [int(x) for x in enc["input_ids"]]
            d["prompt_ids"] = ids
            d["input_ids"] = torch.tensor([ids], dtype=torch.long)
        elif isinstance(d.get("prompt_ids"), (list, tuple)):
            ids = [int(x) for x in d["prompt_ids"]]
            d["prompt_ids"] = ids
            d["input_ids"] = torch.tensor([ids], dtype=torch.long)
    if "input_ids" in d and not isinstance(d["input_ids"], torch.Tensor):
        t_ids = torch.tensor(d["input_ids"], dtype=torch.long)
        d["input_ids"] = t_ids.unsqueeze(0) if t_ids.ndim == 1 else t_ids
    elif "input_ids" in d and isinstance(d["input_ids"], torch.Tensor) and d["input_ids"].ndim == 1:
        d["input_ids"] = d["input_ids"].unsqueeze(0)
    if "input_ids" in d and "prompt_ids" not in d:
        d["prompt_ids"] = [int(x) for x in d["input_ids"].reshape(-1).tolist()]
    return d


def prompt_len_hint(entry: tuple[int, str, Any]) -> int:
    """Fast length heuristic for descending length-sort without full tokenization."""
    _, kind, raw = entry
    if kind in ("text", "ids"):
        return len(raw)
    if kind == "dict" and isinstance(raw, Mapping):
        plen = raw.get("prompt_len")
        if isinstance(plen, int) and plen > 0:
            return plen
        if "input_ids" in raw and hasattr(raw["input_ids"], "__len__"):
            inp = raw["input_ids"]
            return int(inp.shape[-1]) if hasattr(inp, "shape") else len(inp)
        if "prompt_ids" in raw and raw["prompt_ids"] is not None:
            return len(raw["prompt_ids"])
        raw_txt = raw.get("prompt") if isinstance(raw.get("prompt"), str) else raw.get("text")
        if isinstance(raw_txt, str):
            return len(raw_txt)
    return 0


def encode_multimodal_item(
    prep: dict[str, Any],
    *,
    adapter: Any,
    device: Any,
) -> tuple[Any, Any, Any, int, Any, dict[str, list[tuple[int, int]]] | None]:
    """Resolve `(inp_ids, inp_emb, pos_ids, rope_delta, prefix_key, vision_spans)` for text or VLM items."""
    import torch  # type: ignore[import-not-found]

    pids = prep.get("prompt_ids")
    inp_ids = prep.get("input_ids")
    inp_emb = prep.get("inputs_embeds")
    pos_ids = prep.get("position_ids")
    rope_delta = int(prep.get("rope_delta", 0))
    pkey = prep.get("prefix_key")
    vision_spans: dict[str, list[tuple[int, int]]] | None = None

    if (
        inp_emb is None
        and inp_ids is not None
        and (prep.get("pixel_values") is not None or prep.get("pixel_values_videos") is not None)
        and hasattr(adapter, "build_multimodal_inputs_embeds")
    ):
        with torch.no_grad():
            inp_emb, vision_spans = adapter.build_multimodal_inputs_embeds(
                inp_ids,
                pixel_values=prep.get("pixel_values"),
                image_grid_thw=prep.get("image_grid_thw"),
                spatial_shapes=prep.get("spatial_shapes"),
                pixel_attention_mask=prep.get("pixel_attention_mask"),
                pixel_values_videos=prep.get("pixel_values_videos"),
                video_grid_thw=prep.get("video_grid_thw"),
            )

    if (
        adapter.is_mrope
        and pos_ids is None
        and inp_ids is not None
        and (prep.get("image_grid_thw") is not None or prep.get("video_grid_thw") is not None)
    ):
        pos_ids, rd_t = adapter.compute_prefill_mrope(
            inp_ids.to(device),
            image_grid_thw=(
                prep["image_grid_thw"].to(device) if prep.get("image_grid_thw") is not None else None
            ),
            video_grid_thw=(
                prep["video_grid_thw"].to(device) if prep.get("video_grid_thw") is not None else None
            ),
            mm_token_type_ids=(
                prep["mm_token_type_ids"].to(device) if prep.get("mm_token_type_ids") is not None else None
            ),
        )
        rope_delta = int(rd_t.reshape(-1)[0].item())

    if pkey is None and pids is not None:
        m_spans = prep.get("media_spans")
        if m_spans:
            pkey = make_multimodal_prefix_key(pids, media_spans=m_spans)
        elif prep.get("pixel_values") is not None or prep.get("pixel_values_videos") is not None:
            pv_hash = prep.get("pixel_values") if prep.get("pixel_values") is not None else prep.get("pixel_values_videos")
            g_hash = (
                prep.get("image_grid_thw")
                if prep.get("image_grid_thw") is not None
                else (
                    prep.get("spatial_shapes")
                    if prep.get("spatial_shapes") is not None
                    else prep.get("video_grid_thw")
                )
            )
            mhash = hash_media_tensor(
                pv_hash,
                grid_thw=(g_hash.tolist() if g_hash is not None else None),
            )
            pkey = (mhash, *pids)
        else:
            pkey = pids

    return inp_ids, inp_emb, pos_ids, rope_delta, pkey, vision_spans


def format_generation_outputs(
    ordered: list[Any],
    *,
    is_single: bool,
    return_details: bool,
    want_text: bool,
    tokenizer: Any | None,
    skip_special_tokens: bool,
    prefix_hits: dict[int, int],
    result_cls: Any,
) -> Any:
    """Format ordered `FinishedSlot` results into `GenerationResult`, text strings, or token ID lists."""
    if return_details:
        results = []
        for idx, f in enumerate(ordered):
            txt = (
                tokenizer.decode(f.gen_ids, skip_special_tokens=skip_special_tokens)
                if tokenizer is not None
                else ""
            )
            hit_k = f.item_key if (isinstance(f.item_key, int) and not isinstance(f.item_key, bool)) else idx
            results.append(
                result_cls(
                    text=txt,
                    token_ids=list(f.gen_ids),
                    prompt_len=int(f.prompt_len),
                    peak_kv=float(f.peak_kv),
                    hit_cap=bool(f.hit_cap),
                    prefix_hit_tokens=int(prefix_hits.get(hit_k, 0)),
                    aux=dict(f.aux),
                )
            )
        return results[0] if is_single else results

    if want_text:
        assert tokenizer is not None
        texts = [
            tokenizer.decode(f.gen_ids, skip_special_tokens=skip_special_tokens)
            for f in ordered
        ]
        return texts[0] if is_single else texts

    id_lists = [list(f.gen_ids) for f in ordered]
    return id_lists[0] if is_single else id_lists


def select_local_check_items(
    items: Sequence[Any],
    *,
    n_units: int = 2,
    len_fn: Callable[[Any], int] | None = None,
) -> list[Any]:
    """Deterministically pick `n_units` length-representative units (shortest + longest) for fast local checkups.

    - Respects `coupled_group` atomicity so paired items (e.g. CAD/SEP pairs) are never split.
    - Default `n_units=2` selects `[shortest_unit, longest_unit]`, guaranteeing real variable-length
      `B >= 2` padding/mask/staircase coverage in the minimum number of items.
    - `n_units >= 3` selects evenly spaced length quantiles including both endpoints.
    """
    from celeris.decode.slot_table import extract_item_coupled_group

    seq = list(items)
    if not seq:
        return []
    k = max(1, int(n_units))

    def _default_len(obj: Any) -> int:
        if isinstance(obj, str):
            return len(obj)
        if isinstance(obj, Mapping):
            plen = obj.get("prompt_len")
            if isinstance(plen, int) and plen > 0:
                return plen
            if obj.get("prompt_ids") is not None:
                return len(obj["prompt_ids"])
            inp = obj.get("input_ids")
            if inp is not None:
                return int(inp.shape[-1]) if hasattr(inp, "shape") else len(inp)
            txt = obj.get("prompt") if isinstance(obj.get("prompt"), str) else obj.get("text")
            if isinstance(txt, str):
                return len(txt)
            return 0
        if isinstance(obj, (list, tuple)):
            return len(obj)
        if hasattr(obj, "shape"):
            return int(obj.shape[-1])
        return 0

    eff_len = len_fn if len_fn is not None else _default_len

    # Consolidate into atomic units preserving relative member order
    units: list[list[Any]] = []
    cg_pos: dict[Any, int] = {}
    for it in seq:
        cg = extract_item_coupled_group(it)
        if cg is None:
            units.append([it])
        else:
            pos = cg_pos.get(cg)
            if pos is None:
                cg_pos[cg] = len(units)
                units.append([it])
            else:
                units[pos].append(it)

    if len(units) <= k:
        return [m for u in units for m in u]

    ranked = sorted(range(len(units)), key=lambda ui: (max(int(eff_len(m)) for m in units[ui]), ui))
    if k == 1:
        picked = [ranked[0]]
    else:
        n_r = len(ranked)
        picked_set: list[int] = []
        for qi in range(k):
            idx_r = int(round(qi * (n_r - 1) / float(k - 1)))
            u_i = ranked[idx_r]
            if u_i not in picked_set:
                picked_set.append(u_i)
        picked = picked_set
    return [m for ui in picked for m in units[ui]]


__all__ = [
    "emb_vocab_limit",
    "encode_multimodal_item",
    "format_generation_outputs",
    "infer_device",
    "infer_eos_ids",
    "infer_pad_id",
    "normalize_prompts",
    "prepare_prompt_item",
    "prompt_len_hint",
    "select_local_check_items",
]
