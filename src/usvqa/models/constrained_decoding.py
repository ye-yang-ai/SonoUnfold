"""Token-level constraints for finite-choice model outputs."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any


class ChoiceTokenConstraint:
    """Restrict generation to one complete choice ID followed by EOS.

    ``prefix_allowed_tokens_fn`` receives the full decoder sequence. The prompt
    length is captured on its first call because it differs across model
    families, especially when generation starts from ``inputs_embeds``.
    """

    def __init__(
        self,
        *,
        tokenizer: Any,
        choices: Iterable[str],
        eos_token_id: int,
    ) -> None:
        choice_ids = tuple(str(choice) for choice in choices)
        if not choice_ids or len(choice_ids) != len(set(choice_ids)):
            raise ValueError("Constrained decoding requires unique, non-empty choices")
        self.eos_token_id = int(eos_token_id)
        self.sequence_to_choice: dict[tuple[int, ...], str] = {}
        for choice in choice_ids:
            token_ids = tuple(
                int(token_id)
                for token_id in tokenizer.encode(choice, add_special_tokens=False)
            )
            if not token_ids:
                raise ValueError(f"Choice has no token representation: {choice!r}")
            previous = self.sequence_to_choice.setdefault(token_ids, choice)
            if previous != choice:
                raise ValueError(
                    f"Choices share the same token representation: {previous!r}, {choice!r}"
                )
        self._prompt_lengths: dict[int, int] = {}

    @property
    def max_new_tokens(self) -> int:
        return max(len(token_ids) for token_ids in self.sequence_to_choice) + 1

    def __call__(self, batch_id: int, input_ids: Any) -> list[int]:
        all_ids = _to_token_tuple(input_ids)
        prompt_length = self._prompt_lengths.setdefault(int(batch_id), len(all_ids))
        generated = all_ids[prompt_length:]
        allowed: set[int] = set()
        terminal = False
        for candidate in self.sequence_to_choice:
            if candidate[: len(generated)] != generated:
                continue
            if len(generated) == len(candidate):
                terminal = True
            else:
                allowed.add(candidate[len(generated)])
        if terminal:
            allowed.add(self.eos_token_id)
        if not allowed:
            raise ValueError(f"Generated tokens escaped the choice trie: {generated}")
        return sorted(allowed)

    def choice_from_token_ids(self, token_ids: Sequence[int]) -> str:
        generated = tuple(int(token_id) for token_id in token_ids)
        while generated and generated[-1] == self.eos_token_id:
            generated = generated[:-1]
        try:
            return self.sequence_to_choice[generated]
        except KeyError as error:
            raise ValueError(
                f"Generated token sequence is not an allowed choice: {generated}"
            ) from error

    def choice_from_text(self, text: str) -> str:
        candidate = text.strip()
        if candidate not in self.sequence_to_choice.values():
            raise ValueError(f"Generated text is not an allowed choice: {text!r}")
        return candidate


def _to_token_tuple(input_ids: Any) -> tuple[int, ...]:
    values = input_ids.tolist() if hasattr(input_ids, "tolist") else input_ids
    if values and isinstance(values[0], list):
        if len(values) != 1:
            raise ValueError("Choice constraint only supports one sequence per callback")
        values = values[0]
    return tuple(int(token_id) for token_id in values)
