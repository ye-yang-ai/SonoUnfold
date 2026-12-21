"""Helpers for materializing QA response contracts."""

from __future__ import annotations

from typing import Any


def localized_options(template: dict[str, Any], language: str) -> dict[str, str]:
    return {
        str(option["id"]): str(option["text"][language])
        for option in template.get("response", {}).get("options", [])
        if language in option.get("text", {})
    }


def is_free_text(template: dict[str, Any]) -> bool:
    return template.get("response", {}).get("type") == "free_text"


def free_text_fields(
    template: dict[str, Any],
    language: str,
    canonical_answer: str,
    reference_answer: str | None = None,
) -> dict[str, Any]:
    options = localized_options(template, language)
    reference = reference_answer or options.get(str(canonical_answer))
    if not reference:
        raise ValueError(
            f"Free-text template {template.get('template_id')} cannot map canonical "
            f"answer {canonical_answer!r} to a reference conclusion"
        )
    constraints = template.get("generation_constraints") or {}
    boundary = constraints.get("semantic_boundary") or constraints.get(
        "semantic_constraint"
    )
    rubric: dict[str, Any] = {
        "version": "concise_visible_evidence_v1",
        "required_conclusion": reference,
        "required_evidence": (
            "用一句简短说明指出支持结论的可见画面依据。"
            if language == "zh"
            else "Briefly state one visible image or video observation supporting the conclusion."
        ),
        "response_length": (
            "一句结论，最多再加一句简短依据。"
            if language == "zh"
            else "One conclusion sentence and at most one short supporting sentence."
        ),
        "critical_errors": [
            (
                "结论与参考结论矛盾，或加入画面与数据标签均不支持的判断。"
                if language == "zh"
                else "Contradicting the reference conclusion or adding claims unsupported by the visible evidence and dataset labels."
            )
        ],
    }
    if boundary:
        rubric["semantic_boundary"] = str(boundary)
    return {"reference_answer": reference, "scoring_rubric": rubric}


def materialize_response(
    row: dict[str, Any],
    template: dict[str, Any],
    language: str,
    canonical_answer: str,
    reference_answer: str | None = None,
) -> None:
    """Attach either a single-choice gold or an evaluator-only free-text reference."""
    if is_free_text(template):
        row.pop("choices", None)
        row.pop("answer", None)
        row.update(
            free_text_fields(
                template, language, canonical_answer, reference_answer=reference_answer
            )
        )
        return
    row["answer"] = canonical_answer
