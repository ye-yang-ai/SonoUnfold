"""Statistics shared by cross-model stateless benchmark comparisons."""

from __future__ import annotations

import math
import random
from typing import Iterable


def wilson_interval(correct: int, total: int, z: float = 1.959963984540054) -> tuple[float, float] | None:
    if total <= 0:
        return None
    proportion = correct / total
    denominator = 1 + z * z / total
    centre = (proportion + z * z / (2 * total)) / denominator
    margin = (
        z
        * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total))
        / denominator
    )
    return max(0.0, centre - margin), min(1.0, centre + margin)


def cluster_bootstrap_interval(
    cluster_accuracies: Iterable[float],
    *,
    samples: int = 20_000,
    seed: int = 20261002,
) -> tuple[float, float] | None:
    values = list(cluster_accuracies)
    if not values:
        return None
    generator = random.Random(seed)
    estimates = sorted(
        sum(generator.choice(values) for _ in values) / len(values)
        for _ in range(samples)
    )
    return _percentile(estimates, 0.025), _percentile(estimates, 0.975)


def exact_mcnemar_p(discordant_a: int, discordant_b: int) -> float:
    total = discordant_a + discordant_b
    if total == 0:
        return 1.0
    tail = sum(
        math.comb(total, index)
        for index in range(min(discordant_a, discordant_b) + 1)
    ) / (2**total)
    return min(1.0, 2 * tail)


def _percentile(sorted_values: list[float], probability: float) -> float:
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = probability * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    fraction = position - lower
    return sorted_values[lower] * (1 - fraction) + sorted_values[upper] * fraction
