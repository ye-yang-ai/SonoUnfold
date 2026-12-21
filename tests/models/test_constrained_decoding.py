from __future__ import annotations

import pytest

from usvqa.models.base import ModelRequest
from usvqa.models.constrained_decoding import ChoiceTokenConstraint
from usvqa.models.providers.local_transformers import LocalTransformersAdapter


class FakeTokenizer:
    def __init__(self) -> None:
        self.tokens = {"A": [10], "B": [20, 21], "C": [30]}

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        assert add_special_tokens is False
        return list(self.tokens[text])


def test_choice_constraint_walks_single_and_multi_token_choices() -> None:
    constraint = ChoiceTokenConstraint(
        tokenizer=FakeTokenizer(),
        choices=("A", "B", "C"),
        eos_token_id=99,
    )

    assert constraint.max_new_tokens == 3
    assert constraint(0, [7, 8]) == [10, 20, 30]
    assert constraint(0, [7, 8, 20]) == [21]
    assert constraint(0, [7, 8, 20, 21]) == [99]
    assert constraint.choice_from_token_ids([20, 21, 99]) == "B"
    assert constraint.choice_from_text(" C ") == "C"


def test_choice_constraint_rejects_tokens_outside_the_trie() -> None:
    constraint = ChoiceTokenConstraint(
        tokenizer=FakeTokenizer(),
        choices=("A", "B"),
        eos_token_id=99,
    )
    constraint(0, [7, 8])

    with pytest.raises(ValueError, match="escaped the choice trie"):
        constraint(0, [7, 8, 30])
    with pytest.raises(ValueError, match="not an allowed choice"):
        constraint.choice_from_text("A.")


def test_constrained_choice_is_serialized_as_canonical_json() -> None:
    request = ModelRequest(
        item_id="item-1",
        prompt="question",
        allowed_choice_ids=("A", "B"),
        media=(),
        decoding_policy="constrained_choice_v1",
    )
    constraint = ChoiceTokenConstraint(
        tokenizer=FakeTokenizer(),
        choices=request.allowed_choice_ids,
        eos_token_id=99,
    )

    assert LocalTransformersAdapter._finalize_output(
        request=request,
        constraint=constraint,
        generated_token_ids=[10, 99],
        decoded_text="A",
    ) == '{"answer":"A"}'


def test_free_text_output_is_not_rewritten() -> None:
    request = ModelRequest(
        item_id="item-1",
        prompt="question",
        allowed_choice_ids=("A", "B"),
        media=(),
    )

    assert LocalTransformersAdapter._finalize_output(
        request=request,
        constraint=None,
        generated_token_ids=None,
        decoded_text="A.",
    ) == "A."
