import pytest

from usvqa.qa.action_policy import (
    S5_THREE_ACTION_POLICY_ID,
    S5_THREE_ACTION_POLICY_STATUS,
    action_from_evidence,
    action_from_interval_state,
    validate_s5_template_policy,
)
from usvqa.qa.keyframe_interval import keyframe_intervals_from_instances


def test_interval_actions_are_continue_freeze_restart():
    assert [action_from_interval_state(state) for state in ("before", "active", "after")] == ["A", "B", "C"]


def test_insufficient_evidence_never_restarts():
    assert action_from_evidence(affirmative_valid=False, evidence_sufficient=False) == "A"
    assert action_from_evidence(affirmative_valid=True) == "B"
    assert action_from_evidence(affirmative_valid=False, affirmative_failure=True) == "C"
    with pytest.raises(ValueError, match="both valid and failed"):
        action_from_evidence(affirmative_valid=True, affirmative_failure=True)


def test_pending_s5_template_fails_closed():
    template = {
        "template_id": "s5",
        "enabled": True,
        "skill": "S5",
        "generation_constraints": {
            "s5_three_action_policy_status": "pending",
        },
    }
    with pytest.raises(ValueError, match="no frozen three-action policy"):
        validate_s5_template_policy(template)
    template["generation_constraints"].update(
        s5_three_action_policy_status=S5_THREE_ACTION_POLICY_STATUS,
        s5_three_action_policy_id=S5_THREE_ACTION_POLICY_ID,
    )
    validate_s5_template_policy(template)


def test_intervals_can_be_built_from_current_plans_without_old_output():
    plan = {
        "video_id": "v",
        "p3_instance_id": "p",
        "trigger_policy_id": "policy",
        "gold_event": {
            "event_id": "event",
            "event_start_frame": 1,
            "confirmation_frame": 2,
            "event_end_frame": 4,
            "valid_detection_window": {"start_frame": 2, "end_frame": 4},
        },
    }
    intervals = keyframe_intervals_from_instances([plan])
    assert intervals["v"].state(1) == "before"
    assert intervals["v"].state(2) == "active"
    assert intervals["v"].state(5) == "after"
