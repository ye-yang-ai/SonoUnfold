"""Deterministic projection of completed QA stages into semantic chain state."""

from __future__ import annotations

from typing import Any

from usvqa.runtime.hashing import canonical_digest
from usvqa.runtime.permutation import ChoicePermutation


PROJECTION_SCHEMA = "semantic_state_projection.v1"
STAGE_BUNDLE_SCHEMA = "semantic_stage_bundle.v1"
CONTEXT_PACKAGE_SCHEMA = "conditioned_context_package.v1"


def validate_state_projection(row: dict[str, Any]) -> None:
    """Validate the instance-level projection used by a propagating QA."""
    cot = row.get("cot") or {}
    if not bool(cot.get("propagate_answer", False)):
        return
    projection = cot.get("state_projection")
    qa_id = str(row.get("qa_id") or row.get("template_id") or "<unknown>")
    if not isinstance(projection, dict):
        raise ValueError(f"Propagating QA has no state_projection: {qa_id}")
    required = {"schema_version", "projection_id", "state_key", "state_label"}
    missing = sorted(required - set(projection))
    if missing:
        raise ValueError(f"state_projection is missing {missing}: {qa_id}")
    if projection["schema_version"] != PROJECTION_SCHEMA:
        raise ValueError(f"Unsupported state_projection schema: {qa_id}")
    for key in ("projection_id", "state_key"):
        if not isinstance(projection[key], str) or not projection[key].strip():
            raise ValueError(f"state_projection.{key} must be non-empty: {qa_id}")
    labels = projection["state_label"]
    if not isinstance(labels, dict) or any(not str(labels.get(lang, "")).strip() for lang in ("zh", "en")):
        raise ValueError(f"state_projection.state_label must define zh and en: {qa_id}")
    choices = row.get("choices") or {}
    by_choice = projection.get("by_choice")
    statement_template = projection.get("choice_statement_template")
    if by_choice is not None:
        if not isinstance(by_choice, dict) or set(by_choice) != set(choices):
            raise ValueError(f"state_projection choices do not match canonical choices: {qa_id}")
        for choice_id, choice_projection in by_choice.items():
            statements = choice_projection.get("statement") if isinstance(choice_projection, dict) else None
            if not isinstance(statements, dict) or any(
                not str(statements.get(lang, "")).strip() for lang in ("zh", "en")
            ):
                raise ValueError(
                    f"state_projection.by_choice.{choice_id}.statement must define zh and en: {qa_id}"
                )
    elif not isinstance(statement_template, dict) or any(
        "{choice_text}" not in str(statement_template.get(lang, "")) for lang in ("zh", "en")
    ):
        raise ValueError(
            f"state_projection requires by_choice or a bilingual choice_statement_template: {qa_id}"
        )


def project_semantic_state(
    *,
    row: dict[str, Any],
    language: str,
    answer_source: str,
    displayed_answer_id: str | None,
    permutation: ChoicePermutation,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Project one displayed answer into model-visible state and evaluator audit."""
    if language not in {"zh", "en"}:
        raise ValueError(f"Unsupported semantic-state language: {language}")
    if answer_source not in {"model_prediction", "gold_answer"}:
        raise ValueError(f"Unsupported semantic-state answer source: {answer_source}")
    validate_state_projection(row)
    projection = row["cot"]["state_projection"]
    canonical_answer_id = (
        permutation.display_to_source.get(displayed_answer_id)
        if displayed_answer_id is not None
        else None
    )
    selected = (projection.get("by_choice") or {}).get(canonical_answer_id)
    choice_text = (row.get("choices") or {}).get(canonical_answer_id)
    available = choice_text is not None and (
        selected is not None or "choice_statement_template" in projection
    )
    statement = None
    if available:
        statement = (
            str(selected["statement"][language])
            if selected is not None
            else str(projection["choice_statement_template"][language]).format(
                choice_text=choice_text
            )
        )
    state = {
        "state_key": str(projection["state_key"]),
        "state_label": str(projection["state_label"][language]),
        "statement": statement,
        "status": "available" if available else "missing_or_invalid",
    }
    audit = {
        "source_qa_id": str(row["qa_id"]),
        "stage": str((row.get("cot") or {}).get("stage") or row.get("skill") or row.get("forecast_step")),
        "output_key": str(row["cot"]["output_key"]),
        "answer_source": answer_source,
        "displayed_answer_id": displayed_answer_id,
        "canonical_answer_id": canonical_answer_id,
        "answer_text": (row.get("choices") or {}).get(canonical_answer_id),
        "projection_id": str(projection["projection_id"]),
        "projection_digest": canonical_digest(projection),
        "status": "projected" if available else "missing_or_invalid",
    }
    return state, audit
