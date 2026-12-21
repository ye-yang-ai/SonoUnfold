from __future__ import annotations

from usvqa.eval.parsing import parse_single_choice


def test_parse_single_choice_accepts_frozen_json_and_bare_letter() -> None:
    allowed = {"A", "B", "C", "D"}
    assert parse_single_choice('{"answer":"c"}', allowed).prediction == "C"
    assert parse_single_choice(" B ", allowed).prediction == "B"


def test_parse_single_choice_rejects_empty_invalid_and_ambiguous_answers() -> None:
    allowed = {"A", "B", "C", "D"}
    assert parse_single_choice("", allowed).status == "empty"
    assert parse_single_choice('{"answer":"Z"}', allowed).status == "invalid_format"
    assert parse_single_choice("A or B", allowed).status == "ambiguous"
