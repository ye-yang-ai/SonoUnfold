from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

import pytest

from usvqa.datasets.busv_breastvid.qa import (
    bbox_center_quadrant,
    build_busv_qa,
    derive_area_trend,
    derive_p4_single_max_area_target,
    finalize_review_queue,
    stable_unique_rightmost_anchor,
    unique_rightward_target_at_frame,
)


REPO_ROOT = Path(__file__).parents[3]


def _roi(
    frame: int,
    instance_id: int,
    bbox: tuple[int, int, int, int],
    area: int | None = None,
) -> dict:
    return {
        "evidence_id": f"e{frame}_{instance_id}",
        "frame_start": frame,
        "annotation": {
            "instance_id": instance_id,
            "bbox": list(bbox),
            "area": area if area is not None else bbox[2] * bbox[3],
        },
    }


def _area_series(values: list[int]) -> dict[int, list[dict]]:
    return {
        frame: [_roi(frame, 1, (0, 0, 10, 10), area)]
        for frame, area in enumerate(values)
    }


def test_area_trend_uses_documented_precedence_and_thresholds() -> None:
    answer, derivation, _ = derive_area_trend(_area_series([100] * 5), 4)
    assert answer == "C"
    assert derivation["area_series"] == [100] * 5
    assert derive_area_trend(_area_series([100, 100, 110, 115, 115]), 4)[0] == "A"
    assert derive_area_trend(_area_series([115, 115, 110, 100, 100]), 4)[0] == "B"
    assert derive_area_trend(_area_series([100, 140, 100, 140, 100]), 4)[0] == "C"
    assert derive_area_trend(_area_series([100, 80, 100, 100, 115]), 4)[0] == "A"
    assert derive_area_trend(_area_series([100] * 4), 3)[0] is None


def test_p4_target_is_earliest_trajectory_global_maximum_bbox_area_frame() -> None:
    result = derive_p4_single_max_area_target(_area_series([100, 150, 150, 120]))
    assert result is not None
    frame, evidence = result
    assert frame == 1
    assert evidence["annotation"]["area"] == 150
    multi = _area_series([100, 120])
    multi[1].append(_roi(1, 2, (0, 0, 5, 5)))
    assert derive_p4_single_max_area_target(multi) is None


def test_bbox_quadrant_assigns_midlines_to_right_and_lower() -> None:
    video = {"width": 100, "height": 100}
    assert bbox_center_quadrant(_roi(0, 1, (10, 10, 10, 10)), video)[0] == "A"
    assert bbox_center_quadrant(_roi(0, 1, (45, 10, 10, 10)), video)[0] == "B"
    assert bbox_center_quadrant(_roi(0, 1, (10, 45, 10, 10)), video)[0] == "C"
    assert bbox_center_quadrant(_roi(0, 1, (45, 45, 10, 10)), video)[0] == "D"


def test_rightmost_anchor_requires_three_stable_nonoverlapping_frames() -> None:
    eligible = {
        frame: [
            _roi(frame, 1, (0, 10, 20, 20)),
            _roi(frame, 2, (30, 10, 20, 20)),
        ]
        for frame in range(3)
    }
    ready, selected, audit = stable_unique_rightmost_anchor(eligible, 2)
    assert ready is True
    assert selected is not None and selected["annotation"]["instance_id"] == 2
    assert audit["status"] == "eligible"

    overlapping = dict(eligible)
    overlapping[1] = [
        _roi(1, 1, (10, 10, 30, 20)),
        _roi(1, 2, (30, 10, 20, 20)),
    ]
    assert stable_unique_rightmost_anchor(overlapping, 2)[2]["status"] == (
        "horizontal_intervals_overlap"
    )

    changed = dict(eligible)
    changed[1] = [
        _roi(1, 1, (30, 10, 20, 20)),
        _roi(1, 2, (0, 10, 20, 20)),
    ]
    assert stable_unique_rightmost_anchor(changed, 2)[2]["status"] == (
        "rightmost_identity_changed"
    )


def test_rightward_target_uses_only_the_current_frame() -> None:
    roi_by_frame = {
        0: [_roi(0, 1, (40, 10, 20, 20)), _roi(0, 2, (0, 10, 20, 20))],
        1: [_roi(1, 1, (0, 10, 20, 20)), _roi(1, 2, (40, 10, 20, 20))],
    }

    ready, selected, audit = unique_rightward_target_at_frame(roi_by_frame, 1)

    assert ready is True
    assert selected is not None and selected["annotation"]["instance_id"] == 2
    assert audit["frame"] == 1
    assert audit["policy_id"] == "current_frame_unique_rightward_target_v1"


def test_review_gate_requires_complete_decisions_and_override_reason() -> None:
    queue = [
        {
            "qa_id": "q1",
            "proposed_answer": "A",
            "choices": {"A": "yes", "B": "no"},
            "video_id": "v1",
            "protocol": "P1",
            "chain_id": "c1",
            "skill": "S1",
            "step": 1,
        }
    ]
    assert finalize_review_queue(queue, [])[0] == []
    records, errors = finalize_review_queue(
        queue, [{"qa_id": "q1", "decision": "approve", "answer": "B"}]
    )
    assert records == []
    assert errors[0]["message"] == "answer override requires a reason"

    records, errors = finalize_review_queue(
        queue,
        [
            {
                "qa_id": "q1",
                "decision": "approve",
                "answer": "B",
                "override_reason": "manual review",
            }
        ],
    )
    assert not errors
    assert records[0]["answer"] == "B"
    assert records[0]["generation_status"] == "review_approved"
    assert records[0]["review_status"] == "approved"


@pytest.mark.legacy_contract
def test_full_generation_matches_registered_counts_and_has_no_validation_errors() -> None:
    result = build_busv_qa(REPO_ROOT)
    assert result["errors"] == []
    assert len(result["review_queue"]) == 4225
    assert len(result["provisional_records"]) == 4225
    assert len(result["derived_evidence"]) == 3811
    assert len(result["records"]) == 4225
    assert result["report"]["generation_mode"] == "automatic_rule_gold"
    assert result["report"]["final_candidate_count"] == 4225
    assert all(
        row["generation_status"] == "auto_rule_approved"
        and row["review_status"] == "not_required"
        and row["publication_review_required"] is False
        for row in result["records"]
    )
    assert len(result["p3_instances"]) == 182
    assert Counter(row["protocol"] for row in result["provisional_records"]) == {
        "P1": 719,
        "P2": 2718,
        "P3": 374,
        "P4": 414,
    }
    assert Counter(
        row["answer"] for row in result["records"]
        if row["template_id"] == "single_p4_w1_whether"
    ) == {"A": 138}
    assert Counter(row["trigger_policy_type"] for row in result["p3_instances"]) == {
        "streaming_event": 182,
    }
    assert Counter(row["evaluation_type"] for row in result["p3_instances"]) == {
        "causal_event_detection": 182,
    }
    assert all(
        row["gold_event"]["event_start_frame"]
        <= row["gold_event"]["confirmation_frame"]
        <= row["gold_event"]["event_end_frame"]
        for row in result["p3_instances"]
    )
    assert Counter(row["reason"] for row in result["skipped"]) == {
        "ambiguous_target_anchor": 12,
        "trigger_at_frame_zero": 8,
    }
    assert result["report"]["qa_max_answer_evidence_ids"] == 1
    assert result["report"]["qa_max_serialized_characters"] < 10_000
    derived_by_id = {
        row["evidence_id"]: row for row in result["derived_evidence"]
    }
    assert all(
        len(row["answer_evidence_ids"]) == 1
        and row["answer_evidence_ids"][0] in derived_by_id
        for row in result["provisional_records"]
        if row["protocol"] != "P4"
    )
    p4_records = [row for row in result["provisional_records"] if row["protocol"] == "P4"]
    assert all(
        "answer_evidence_ids" not in row
        and row["query"]["time_basis"] == "frame_index"
        and row["query"]["history_frame_count"] == 13
        and row["query"]["forecast_frame_count"] == 12
        and row["query"]["time_metadata_visible_to_model"] is False
        and row["query"]["sampled_frame_indices"]
        == list(range(row["query"]["frame"] - 12, row["query"]["frame"] + 1))
        for row in p4_records
    )
    p4_assets = [
        row
        for row in result["asset_index"]
        if row.get("asset_type") == "future_target_frame_candidates"
    ]
    assert len(p4_assets) == 138
    assert all(
        row["negative_video_ids"] == [row["video_id"]]
        and len(row["negative_frame_indices"]) == 1
        and row["candidate_source_policy"] in {
            "same_video_pre_query_non_history_non_target",
            "same_video_non_history_non_target_fallback",
        }
        for row in p4_assets
    )
    count_pattern = next(
        row
        for row in result["provisional_records"]
        if row["template_id"] == "multi_p1_s3_count_pattern"
    )
    count_ref = count_pattern["gold_derivation"]["count_series_ref"]
    assert count_ref["evidence_id"] == count_pattern["answer_evidence_ids"][0]
    full_count_series = derived_by_id[count_ref["evidence_id"]]["annotation"][
        "gold_derivation"
    ]["count_series"]
    assert isinstance(full_count_series, list)
    assert len(full_count_series) == count_ref["item_count"]
    area_trend = next(
        row
        for row in result["provisional_records"]
        if row["template_id"] == "single_p1_s3_area_trend"
    )
    assert "area_series" not in area_trend["gold_derivation"]
    assert area_trend["gold_derivation"]["area_series_ref"]["evidence_id"] == (
        area_trend["answer_evidence_ids"][0]
    )
    assert max(
        len(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
        for row in result["provisional_records"]
    ) < 10_000


@pytest.mark.legacy_contract
def test_model_triggered_multi_action_uses_only_runtime_visible_evidence() -> None:
    video_id = "busv_breastvid__train__benign_5f053610403f7478"

    result = build_busv_qa(
        REPO_ROOT,
        language="zh",
        splits={"train", "test"},
        p3_runtime_query_frames={video_id: 11},
        p3_execution_track="model_triggered",
    )

    assert result["errors"] == []
    action = next(
        row for row in result["records"] if row["template_id"] == "multi_p3_s5_action"
    )
    assert action["query"]["frame"] == 11
    assert action["gold_derivation"]["policy_id"] == "multi_runtime_trigger_action_v1"
    assert action["gold_derivation"]["source_evidence_count"] == 3
