from __future__ import annotations

from usvqa.runtime.permutation import build_choice_permutation
from usvqa.runtime.sampling import deterministic_shuffle, uniform_frame_indices


def test_uniform_sampling_keeps_endpoints_and_order() -> None:
    assert uniform_frame_indices(0, 19, 8) == [0, 3, 5, 8, 11, 14, 16, 19]
    assert uniform_frame_indices(0, 4, 8) == [0, 1, 2, 3, 4]
    assert uniform_frame_indices(3, 9, 1) == [9]


def test_deterministic_shuffle_is_stable_and_preserves_the_frame_set() -> None:
    values = list(range(13))
    first = deterministic_shuffle(values, seed=7, item_id="q1")
    second = deterministic_shuffle(values, seed=7, item_id="q1")
    assert first == second
    assert sorted(first) == values
    assert first != values


def test_choice_permutation_round_trips_the_source_answer() -> None:
    row = {
        "qa_id": "qa-1",
        "choices": {"A": "alpha", "B": "beta", "C": "gamma", "D": "delta"},
        "answer": "C",
    }
    permutation = build_choice_permutation(
        row,
        benchmark_version="1.4",
        enabled=True,
        algorithm="sha256_rank",
        version="1",
        global_seed="usvqa-benchmark-v1.4-choice-order-v1",
    )
    displayed_answer = permutation.displayed_answer("C")
    assert permutation.displayed_choices[displayed_answer] == "gamma"
    assert permutation.display_to_source[displayed_answer] == "C"
    assert len(permutation.permutation_id) == 64
