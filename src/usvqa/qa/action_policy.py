"""Frozen three-action policy shared by every S5 generator."""

from __future__ import annotations

from typing import Any


S5_THREE_ACTION_POLICY_ID = "uteval.s5_three_action.v1"
S5_THREE_ACTION_POLICY_STATUS = "implemented_frozen_three_action_policy_v1"

CONTINUE = "A"
FREEZE = "B"
RESTART = "C"


def action_from_interval_state(state: str) -> str:
    """Map a final P3 event interval to the canonical workflow action."""
    try:
        return {"before": CONTINUE, "active": FREEZE, "after": RESTART}[state]
    except KeyError as error:
        raise ValueError(f"Unsupported keyframe interval state: {state}") from error


def action_from_evidence(
    *,
    affirmative_valid: bool,
    affirmative_failure: bool = False,
    evidence_sufficient: bool = True,
) -> str:
    """Map causal evidence to A/B/C without treating unknown as failure."""
    if affirmative_valid and affirmative_failure:
        raise ValueError("S5 evidence cannot be both valid and failed")
    if not evidence_sufficient:
        return CONTINUE
    if affirmative_failure:
        return RESTART
    return FREEZE if affirmative_valid else CONTINUE


def validate_s5_template_policy(template: dict[str, Any]) -> None:
    """Fail closed when an enabled S5 template still carries a pending policy."""
    if not template.get("enabled", True) or template.get("skill") != "S5":
        return
    constraints = template.get("generation_constraints") or {}
    status = constraints.get("s5_three_action_policy_status")
    policy_id = constraints.get("s5_three_action_policy_id")
    template_id = template.get("template_id", "<unknown>")
    if (
        status != S5_THREE_ACTION_POLICY_STATUS
        or policy_id != S5_THREE_ACTION_POLICY_ID
    ):
        raise ValueError(
            f"Enabled S5 template has no frozen three-action policy: {template_id}"
        )
