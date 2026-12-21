from __future__ import annotations

from usvqa.qa.semantic_state import project_semantic_state, validate_state_projection
from usvqa.runtime.permutation import ChoicePermutation


def _row() -> dict:
    return {
        "qa_id": "q1",
        "skill": "S1",
        "choices": {"A": "Yes", "B": "No"},
        "cot": {
            "stage": "S1",
            "output_key": "event_state",
            "propagate_answer": True,
            "state_projection": {
                "schema_version": "semantic_state_projection.v1",
                "projection_id": "test.event_state.v1",
                "state_key": "event_state",
                "state_label": {"zh": "事件状态", "en": "Event state"},
                "by_choice": {
                    "A": {
                        "value": True,
                        "statement": {
                            "zh": "前序阶段判断：当前帧已经达到事件条件。",
                            "en": "The prior stage concluded that the current frame has reached the event condition.",
                        },
                    },
                    "B": {
                        "value": False,
                        "statement": {
                            "zh": "前序阶段判断：当前帧尚未达到事件条件。",
                            "en": "The prior stage concluded that the current frame has not reached the event condition.",
                        },
                    },
                },
            },
        },
    }


def _permutation(display_to_source: dict[str, str]) -> ChoicePermutation:
    return ChoicePermutation(
        permutation_id="0" * 64,
        source_to_display={source: display for display, source in display_to_source.items()},
        display_to_source=display_to_source,
        displayed_choices={display: _row()["choices"][source] for display, source in display_to_source.items()},
    )


def test_projection_is_invariant_to_display_permutation() -> None:
    row = _row()
    validate_state_projection(row)
    identity_state, _ = project_semantic_state(
        row=row,
        language="en",
        answer_source="model_prediction",
        displayed_answer_id="A",
        permutation=_permutation({"A": "A", "B": "B"}),
    )
    swapped_state, audit = project_semantic_state(
        row=row,
        language="en",
        answer_source="model_prediction",
        displayed_answer_id="B",
        permutation=_permutation({"A": "B", "B": "A"}),
    )
    assert swapped_state == identity_state
    assert audit["displayed_answer_id"] == "B"
    assert audit["canonical_answer_id"] == "A"


def test_invalid_answer_preserves_semantic_state_slot() -> None:
    state, audit = project_semantic_state(
        row=_row(),
        language="zh",
        answer_source="model_prediction",
        displayed_answer_id=None,
        permutation=_permutation({"A": "A", "B": "B"}),
    )
    assert state == {
        "state_key": "event_state",
        "state_label": "事件状态",
        "statement": None,
        "status": "missing_or_invalid",
    }
    assert audit["status"] == "missing_or_invalid"


def test_p2_template_text_and_generated_projection_do_not_hint_truncation():
    import json
    import importlib.util
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("projection_builder", root / "scripts/add_semantic_state_projections.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    forbidden = ("up to the current", "up to this", "so far", "video segment", "observed prefix",
                 "截至当前", "截至目前", "视频片段", "当前前缀", "未来")
    count = 0
    for path in (root / "configs/datasets").glob("*/qa_templates.json"):
        document = json.loads(path.read_text(encoding="utf-8"))
        for template in document["templates"]:
            if template.get("protocol") != "P2":
                continue
            count += 1
            projection = module._projection(document["dataset"], template)
            statements = [value["statement"] for value in projection.get("by_choice", {}).values()]
            if "choice_statement_template" in projection:
                statements.append(projection["choice_statement_template"])
            visible = json.dumps({"question": template.get("question"), "response": template.get("response"),
                                  "statements": statements}, ensure_ascii=False).casefold()
            assert not any(term in visible for term in forbidden), template["template_id"]
            assert template["cot"]["state_projection"] == projection
    assert count > 0
