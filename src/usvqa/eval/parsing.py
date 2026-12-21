"""Conservative normalization of single-choice model responses."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class ParseResult:
    prediction: str | None
    status: str


def parse_single_choice(raw_response: str, allowed_choice_ids: set[str]) -> ParseResult:
    text = raw_response.strip()
    if not text:
        return ParseResult(prediction=None, status="empty")
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, dict):
        answer = parsed.get("answer")
        if isinstance(answer, str) and answer.strip().upper() in allowed_choice_ids:
            return ParseResult(prediction=answer.strip().upper(), status="ok")
        return ParseResult(prediction=None, status="invalid_format")
    upper = text.upper()
    if upper in allowed_choice_ids:
        return ParseResult(prediction=upper, status="ok")
    explicit = re.fullmatch(
        r"(?:答案|选项|ANSWER|CHOICE)\s*(?:是|为|IS|[:：])?\s*([A-Z])\s*[。.!]?",
        upper,
    )
    if explicit and explicit.group(1) in allowed_choice_ids:
        return ParseResult(prediction=explicit.group(1), status="ok")
    multiple = re.fullmatch(
        r"([A-Z])(?:\s*(?:,|/|OR|或|、)\s*([A-Z]))+\s*[。.!]?",
        upper,
    )
    candidates = set(multiple.groups()) & allowed_choice_ids if multiple else set()
    if len(candidates) == 1:
        return ParseResult(prediction=next(iter(candidates)), status="ok")
    if len(candidates) > 1:
        return ParseResult(prediction=None, status="ambiguous")
    return ParseResult(prediction=None, status="invalid_format")


def parse_gate_answer(raw_response: str) -> ParseResult:
    """Parse a constrained P3 No/Yes response without interpreting explanations."""
    text = raw_response.strip()
    if not text:
        return ParseResult(prediction=None, status="empty")
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, dict):
        if set(parsed) != {"answer"}:
            return ParseResult(prediction=None, status="invalid_format")
        answer = parsed.get("answer")
        if isinstance(answer, str) and answer.strip().lower() in {"no", "yes"}:
            return ParseResult(prediction=answer.strip().title(), status="ok")
        return ParseResult(prediction=None, status="invalid_format")
    if text.lower() in {"no", "yes"}:
        return ParseResult(prediction=text.title(), status="ok")
    return ParseResult(prediction=None, status="invalid_format")
