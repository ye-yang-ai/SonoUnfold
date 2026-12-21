"""Frozen choice permutation shared by compilation and scoring."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ChoicePermutation:
    permutation_id: str
    source_to_display: dict[str, str]
    display_to_source: dict[str, str]
    displayed_choices: dict[str, str]

    def displayed_answer(self, source_answer: str) -> str:
        try:
            return self.source_to_display[source_answer]
        except KeyError as error:
            raise ValueError(f"Source answer is not a known choice: {source_answer}") from error


def build_choice_permutation(
    row: dict[str, Any],
    *,
    benchmark_version: str,
    enabled: bool,
    algorithm: str,
    version: str,
    global_seed: str,
) -> ChoicePermutation:
    if algorithm != "sha256_rank" or version != "1":
        raise ValueError(f"Unsupported choice permutation: {algorithm} v{version}")
    choices = row.get("choices")
    if not isinstance(choices, dict) or len(choices) < 2:
        raise ValueError(f"QA choices are invalid: {row.get('qa_id')}")
    source_ids = sorted(str(choice_id) for choice_id in choices)
    expected_ids = [chr(ord("A") + index) for index in range(len(source_ids))]
    if source_ids != expected_ids:
        raise ValueError(f"QA choices must use contiguous IDs from A: {row.get('qa_id')}")
    prefix = (
        f"benchmark_v{benchmark_version}|{algorithm}|{version}|{global_seed}|{row['qa_id']}"
    )
    if enabled:
        ranked = sorted(
            source_ids,
            key=lambda source_id: (
                hashlib.sha256(f"{prefix}|{source_id}".encode("utf-8")).hexdigest(),
                source_id,
            ),
        )
    else:
        ranked = source_ids
    source_to_display = dict(zip(ranked, expected_ids))
    display_to_source = dict(zip(expected_ids, ranked))
    displayed_choices = {
        display_id: str(choices[source_id])
        for display_id, source_id in display_to_source.items()
    }
    return ChoicePermutation(
        permutation_id=hashlib.sha256(prefix.encode("utf-8")).hexdigest(),
        source_to_display=source_to_display,
        display_to_source=display_to_source,
        displayed_choices=displayed_choices,
    )
