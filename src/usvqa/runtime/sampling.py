"""Deterministic frame sampling for stateless protocols."""

from __future__ import annotations

import random


def uniform_frame_indices(start: int, end: int, count: int) -> list[int]:
    if start < 0 or end < start:
        raise ValueError(f"Invalid visible frame interval: [{start}, {end}]")
    if count < 1:
        raise ValueError("Frame count must be positive")
    available = end - start + 1
    if available <= count:
        return list(range(start, end + 1))
    if count == 1:
        return [end]
    return [start + round(index * (available - 1) / (count - 1)) for index in range(count)]


def deterministic_shuffle(values: list[int], *, seed: int, item_id: str) -> list[int]:
    result = list(values)
    random.Random(f"{seed}:{item_id}").shuffle(result)
    if len(result) > 1 and result == values:
        result = result[1:] + result[:1]
    return result
