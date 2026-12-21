"""Human-review gating for publishing QA candidates."""

from __future__ import annotations

from typing import Any


def select_approved_records(
    records: list[dict[str, Any]],
    review_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    errors: list[dict[str, Any]] = []
    decisions: dict[str, str] = {}
    candidate_ids = {str(row["qa_id"]) for row in records}
    for row in review_rows:
        qa_id = row.get("qa_id")
        decision = row.get("decision")
        if not isinstance(qa_id, str) or qa_id not in candidate_ids:
            errors.append({"qa_id": qa_id, "message": "review references an unknown candidate"})
            continue
        if qa_id in decisions:
            errors.append({"qa_id": qa_id, "message": "candidate has duplicate review decisions"})
            continue
        if decision not in {"approve", "reject"}:
            errors.append({"qa_id": qa_id, "message": "review decision must be approve or reject"})
            continue
        decisions[qa_id] = decision
    missing = candidate_ids - set(decisions)
    if missing:
        errors.append({"message": "not every candidate has been reviewed", "missing_count": len(missing)})
    approved = [row for row in records if decisions.get(str(row["qa_id"])) == "approve"]
    approved_ids = {str(row["qa_id"]) for row in approved}
    for row in approved:
        missing_dependencies = [qa_id for qa_id in row.get("depends_on", []) if qa_id not in approved_ids]
        if missing_dependencies:
            errors.append({"qa_id": row["qa_id"], "message": "approved QA depends on a rejected QA", "dependencies": missing_dependencies})
        missing_context = [qa_id for qa_id in row.get("context_from", []) if qa_id not in approved_ids]
        if missing_context:
            errors.append({"qa_id": row["qa_id"], "message": "approved QA context includes a rejected QA", "context_from": missing_context})
    if not approved:
        errors.append({"message": "review contains no approved candidates"})
    return approved, errors
