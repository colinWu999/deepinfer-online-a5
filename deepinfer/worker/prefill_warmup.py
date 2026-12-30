"""Bounded shape selection for eager prefill profiling on a temporary KV cache."""

import re


def prefill_warmup_plan(
    spec: str, *, max_length: int, max_count: int, max_tokens: int, block_size: int, max_blocks: int
) -> list[tuple[int, int]]:
    """Return (tokens per request, request count) pairs in the same order on every rank."""
    plan: set[tuple[int, int]] = set()
    if not spec:
        return []
    for item in spec.split(","):
        match = re.fullmatch(r"([1-9][0-9]*)x([1-9][0-9]*)(?:-([1-9][0-9]*))?", item.strip())
        if match is None:
            raise ValueError(f"Bad DEEPINFER_PREFILL_WARMUP_SHAPES value {item!r}, expected tokens x count or tokens x first-last")
        tokens, first = int(match[1]), int(match[2])
        last = int(match[3] or first)
        if first > last or tokens > max_length or last > max_count or tokens * last > max_tokens:
            raise ValueError(f"Prefill warmup shape {item!r} outside the configured sequence or token limits")
        # Each request owns complete KV blocks, even for its last partial block.
        if ((tokens + block_size - 1) // block_size) * last > max_blocks:
            raise ValueError(f"Prefill warmup shape {item!r} exceeds temporary KV capacity")
        plan.update((tokens, count) for count in range(first, last + 1))
    return sorted(plan, key=lambda shape: (shape[0] * shape[1], shape[0]), reverse=True)
