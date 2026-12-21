from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from PIL import Image

from usvqa.qa.chains import assign_stage_bundle_dependencies, build_stage_answer_bundle
from usvqa.datasets.maternal_fetal_iugc2024.overlays import generate_overlay_set
from usvqa.datasets.maternal_fetal_iugc2024.qa import (
    _question_text,
    _runtime_template,
    _numeric_interval_choices,
    build_iugc_qa,
    derive_iugc_p3_state_gold,
)
from usvqa.qa.review import select_approved_records
from usvqa.qa.validation import validate_p3_instances, validate_qa_records


def test_overlay_question_requires_and_prepends_color_legend() -> None:
    canonical = {
        "template_id": "overlay_fixture",
        "task_variant": "mask_overlay",
        "trigger_policy_id": "p1.video_end",
        "question": {
            "zh": "哪个叠加图正确？",
            "en": "Which overlay is correct?",
            "legend": {
                "zh": "颜色说明：黄色表示结构。",
                "en": "Color legend: yellow indicates the structure.",
            },
        },
        "response": {"type": "single_choice", "options": []},
    }
    template = _runtime_template(canonical)
    assert _question_text(template, "zh") == "颜色说明：黄色表示结构。 哪个叠加图正确？"

    template.pop("legend_zh")
    with pytest.raises(ValueError, match="requires a zh color legend"):
        _question_text(template, "zh")


def test_numeric_interval_contains_value() -> None:
    template = {"metric": "aop", "interval_width": 10, "display_unit_zh": "度"}
    choices, answer, rule = _numeric_interval_choices(68.676834, template, "zh", 123)
    assert "AOP" in choices[answer]
    assert "半开区间" in rule
    assert len(set(choices.values())) == 4


def test_numeric_choices_are_distinct_at_aop_boundaries() -> None:
    for value in (0.0, 180.0):
        template = {"metric": "aop", "interval_width": 10, "display_unit_en": "degrees"}
        choices, answer, _ = _numeric_interval_choices(value, template, "en", 456)
        assert "AOP" in choices[answer]
        assert len(set(choices.values())) == 4


def test_p3_state_gold_is_recomputed_at_the_track_query_frame() -> None:
    templates_path = Path(__file__).resolve().parents[3] / "configs/datasets/maternal_fetal_iugc2024/qa_templates.json"
    templates = json.loads(templates_path.read_text(encoding="utf-8"))["templates"]
    by_id = {template["template_id"]: template for template in templates}
    evidence = [
        {
            "evidence_id": "n0",
            "video_id": "v",
            "evidence_type": "non_standard_plane_frame",
            "frame_start": 0,
            "frame_end": 0,
        },
        {
            "evidence_id": "s1",
            "video_id": "v",
            "evidence_type": "standard_plane_frame",
            "frame_start": 1,
            "frame_end": 1,
        },
        {
            "evidence_id": "s2",
            "video_id": "v",
            "evidence_type": "standard_plane_frame",
            "frame_start": 2,
            "frame_end": 2,
        },
    ]

    s2 = by_id["p3_s2_plane_status"]
    assert derive_iugc_p3_state_gold(s2, evidence, 0)["answer"] == "B"
    assert derive_iugc_p3_state_gold(s2, evidence, 1)["answer"] == "A"

    s3 = by_id["p3_s3_plane_transition"]
    frame_zero = derive_iugc_p3_state_gold(s3, evidence, 0)
    assert frame_zero["answer"] == "C"
    assert frame_zero["choices"]["A"] == "当前帧首次进入标准平面"
    assert derive_iugc_p3_state_gold(s3, evidence, 1)["answer"] == "A"
    assert derive_iugc_p3_state_gold(s3, evidence, 2)["answer"] == "B"
    assert derive_iugc_p3_state_gold(s3, evidence[1:2], 1) is None


def test_first_frame_standard_plane_uses_first_frame_wording() -> None:
    templates_path = Path(__file__).resolve().parents[3] / "configs/datasets/maternal_fetal_iugc2024/qa_templates.json"
    templates = json.loads(templates_path.read_text(encoding="utf-8"))["templates"]
    template = next(item for item in templates if item["template_id"] == "p3_s3_plane_transition")
    evidence = [
        {
            "evidence_id": "s0",
            "video_id": "v",
            "evidence_type": "standard_plane_frame",
            "frame_start": 0,
            "frame_end": 0,
        }
    ]

    result = derive_iugc_p3_state_gold(template, evidence, 0)

    assert result["answer"] == "A"
    assert result["choices"]["A"] == "当前帧即为序列首帧"
    assert "首帧" in result["answer_rule"]


def test_p3_hsd_pixel_value_template_is_retired() -> None:
    templates_path = Path(__file__).resolve().parents[3] / "configs/datasets/maternal_fetal_iugc2024/qa_templates.json"
    templates = json.loads(templates_path.read_text(encoding="utf-8"))["templates"]

    assert "p3_s5_hsd_value" not in {item["template_id"] for item in templates}


def test_review_gate_requires_every_candidate() -> None:
    records = [
        {"qa_id": "q1", "depends_on": []},
        {"qa_id": "q2", "depends_on": ["q1"]},
    ]
    approved, errors = select_approved_records(records, [{"qa_id": "q1", "decision": "approve"}])
    assert [row["qa_id"] for row in approved] == ["q1"]
    assert any(error.get("missing_count") == 1 for error in errors)


def test_stage_bundle_uses_complete_nearest_prior_stage_only() -> None:
    records = [
        {"qa_id": "s1a", "template_id": "s1a", "protocol": "P1", "skill": "S1", "chain_id": "c", "step": 1, "cot": {"stage_item_order": 1}},
        {"qa_id": "s1b", "template_id": "s1b", "protocol": "P1", "skill": "S1", "chain_id": "c", "step": 2, "cot": {"stage_item_order": 2}},
        {"qa_id": "s2a", "template_id": "s2a", "protocol": "P1", "skill": "S2", "chain_id": "c", "step": 3, "cot": {"stage_item_order": 1}},
        {"qa_id": "s2b", "template_id": "s2b", "protocol": "P1", "skill": "S2", "chain_id": "c", "step": 4, "cot": {"stage_item_order": 2}},
        {"qa_id": "s3", "template_id": "s3", "protocol": "P1", "skill": "S3", "chain_id": "c", "step": 5, "cot": {"stage_item_order": 1}},
    ]
    assign_stage_bundle_dependencies(records)

    assert records[0]["depends_on"] == records[1]["depends_on"] == []
    assert records[2]["depends_on"] == records[3]["depends_on"] == ["s1a", "s1b"]
    assert records[2]["context_from"] == records[3]["context_from"] == ["s1a", "s1b"]
    assert records[4]["depends_on"] == ["s2a", "s2b"]
    assert records[4]["context_from"] == ["s2a", "s2b"]
    assert records[4]["cot"]["context_policy"] == "previous_valid_stage_only"
    assert records[0]["cot"]["stage_item_count"] == 2
    assert records[1]["cot"]["stage_item_index"] == 2

    records[0]["choices"] = {"A": "scan context", "B": "other"}
    records[1]["choices"] = {"A": "upper region", "B": "lower region"}
    bundle = build_stage_answer_bundle(
        records[:2],
        {"s1a": "A", "s1b": "B"},
        answer_source="model_prediction",
    )
    assert bundle["stage"] == "S1"
    assert [item["source_qa_id"] for item in bundle["answers"]] == ["s1a", "s1b"]
    assert [item["answer_text"] for item in bundle["answers"]] == ["scan context", "lower region"]


def test_validator_rejects_future_evidence_for_p3(tmp_path: Path) -> None:
    videos = {"v": {"video_id": "v", "split": "test", "num_frames": 10}}
    evidence = {"e": {"evidence_id": "e", "video_id": "v", "frame_start": 2, "frame_end": 4}}
    record = {
        "qa_id": "q",
        "template_id": "test_p3_s3",
        "video_id": "v",
        "protocol": "P3",
        "skill": "S3",
        "p3_instance_id": "v__p3__instance01",
        "trigger_policy_id": "p3.test.event",
        "trigger_event_id": "v__p3__event__f3",
        "chain_id": "c",
        "step": 1,
        "depends_on": [],
        "context_from": [],
        "cot": {
            "stage": "S3",
            "stage_index": 3,
            "stage_item_index": 1,
            "stage_item_count": 1,
            "output_key": "test_s3",
            "branch_id": "default",
            "propagate_answer": True,
            "within_stage_execution": "independent",
            "stage_transition": "barrier",
            "context_policy": "previous_valid_stage_only",
        },
        "query": {
            "frame": 3,
            "trigger": "p3_event_gate",
            "mode": "p3_s_chain_anchor",
            "frame_role": "gold_confirmation_frame",
            "end_of_stream": False,
            "source_end_known": False,
        },
        "question": "q",
        "response_type": "single_choice",
        "choices": {"A": "a", "B": "b"},
        "answer": "A",
        "answer_evidence_ids": ["e"],
        "answer_rule": "rule",
    }
    errors = validate_qa_records([record], videos, evidence, repo_root=tmp_path)
    assert any("after query.frame" in error["message"] for error in errors)


def test_validator_rejects_multiple_frames_in_one_p3_chain(tmp_path: Path) -> None:
    videos = {"v": {"video_id": "v", "split": "test", "num_frames": 10}}
    evidence = {
        "e2": {"evidence_id": "e2", "video_id": "v", "frame_start": 2, "frame_end": 2},
        "e3": {"evidence_id": "e3", "video_id": "v", "frame_start": 3, "frame_end": 3},
    }

    def record(qa_id: str, frame: int, evidence_id: str, step: int) -> dict:
        return {
            "qa_id": qa_id,
            "template_id": qa_id,
            "video_id": "v",
            "protocol": "P3",
            "skill": f"S{step}",
            "p3_instance_id": "v__p3__instance01",
            "trigger_policy_id": "p3.test.event",
            "trigger_event_id": f"v__p3__event__f{frame}",
            "chain_id": "c",
            "step": step,
            "depends_on": [],
            "context_from": [],
            "cot": {
                "stage": f"S{step}",
                "stage_index": step,
                "stage_item_index": 1,
                "stage_item_count": 1,
                "output_key": qa_id,
                "branch_id": "default",
                "propagate_answer": True,
                "within_stage_execution": "independent",
                "stage_transition": "barrier",
                "context_policy": "previous_valid_stage_only",
            },
            "query": {
                "frame": frame,
                "trigger": "p3_event_gate",
                "mode": "p3_s_chain_anchor",
                "frame_role": "gold_confirmation_frame",
                "end_of_stream": False,
                "source_end_known": False,
            },
            "question": "q",
            "response_type": "single_choice",
            "choices": {"A": "a", "B": "b"},
            "answer": "A",
            "answer_evidence_ids": [evidence_id],
            "answer_rule": "rule",
        }

    errors = validate_qa_records(
        [record("q1", 2, "e2", 1), record("q2", 3, "e3", 2)],
        videos,
        evidence,
        repo_root=tmp_path,
    )
    assert any(error.get("message") == "P3 S-chain uses multiple query frames" for error in errors)
    assert any(error.get("message") == "P3 S-chain uses multiple trigger events" for error in errors)


@pytest.mark.legacy_contract
def test_p3_instance_has_one_gate_and_two_execution_tracks() -> None:
    videos = {"v": {"video_id": "v", "split": "test", "num_frames": 10}}
    evidence = {"e": {"evidence_id": "e", "video_id": "v", "frame_start": 4, "frame_end": 4}}
    instance = {
        "schema_version": "p3_instance.v1",
        "p3_instance_id": "v__p3__instance01",
        "video_id": "v",
        "protocol": "P3",
        "trigger_policy_id": "p3.test.event",
        "trigger_policy_type": "streaming_event",
        "evaluation_type": "causal_event_detection",
        "event_type": "test_event",
        "event_gate": {"question": "Current target?", "negative_answer": "No", "positive_answer": "Yes"},
        "stream": {
            "start_frame": 0,
            "evaluator_end_frame": 9,
            "frame_stride": 1,
            "end_of_stream": False,
            "source_end_known": False,
            "gold_stream_label": "positive_event",
        },
        "gold_event": {
            "status": "present",
            "event_id": "v__p3__event__f4",
            "event_start_frame": 2,
            "confirmation_frame": 4,
            "event_end_frame": 6,
            "valid_detection_window": {"start_frame": 4, "end_frame": 6},
            "supporting_evidence_ids": ["e"],
            "visibility": "evaluator_only",
        },
        "execution_tracks": {
            "model_triggered": {
                "gate_execution": "framewise_from_frame_0",
                "query_frame_source": "first_model_positive_frame",
            },
            "gold_triggered": {
                "gate_execution": "bypassed",
                "query_frame_source": "gold_confirmation_frame",
            },
        },
        "same_query_frame_within_track": True,
    }
    assert validate_p3_instances([instance], videos, evidence) == []


@pytest.mark.legacy_contract
def test_p3_negative_stream_requires_complete_coverage_and_null_event_frames() -> None:
    videos = {"v": {"video_id": "v", "split": "test", "num_frames": 10}}
    evidence = {
        "summary": {
            "evidence_id": "summary",
            "video_id": "v",
            "frame_start": 0,
            "frame_end": 9,
            "annotation": {"complete_auditable_coverage": True},
        }
    }
    instance = {
        "schema_version": "p3_instance.v1",
        "p3_instance_id": "v__p3__instance01",
        "video_id": "v",
        "protocol": "P3",
        "trigger_policy_id": "p3.test.event",
        "trigger_policy_type": "streaming_event",
        "evaluation_type": "causal_event_detection",
        "event_type": "test_event",
        "event_gate": {"question": "Current target?", "negative_answer": "No", "positive_answer": "Yes"},
        "stream": {
            "start_frame": 0,
            "evaluator_end_frame": 9,
            "frame_stride": 1,
            "end_of_stream": False,
            "source_end_known": False,
            "gold_stream_label": "negative_stream",
        },
        "gold_event": {
            "status": "absent",
            "event_id": None,
            "event_start_frame": None,
            "confirmation_frame": None,
            "event_end_frame": None,
            "valid_detection_window": None,
            "supporting_evidence_ids": ["summary"],
            "visibility": "evaluator_only",
        },
        "execution_tracks": {
            "model_triggered": {
                "gate_execution": "framewise_from_frame_0",
                "query_frame_source": "first_model_positive_frame",
                "run_s_chain": False,
            },
            "gold_triggered": {
                "gate_execution": "bypassed",
                "query_frame_source": "not_available_absent_event",
                "run_s_chain": False,
            },
        },
        "same_query_frame_within_track": True,
        "s_chain_template_ids": [],
    }
    assert validate_p3_instances([instance], videos, evidence) == []


@pytest.mark.legacy_contract
def test_iugc_builder_emits_one_p3_instance_per_video() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    result = build_iugc_qa(repo_root, template_filter="p3_s1_context", limit_videos=2)
    assert result["errors"] == []
    assert len(result["p3_instances"]) == 2
    assert len({row["video_id"] for row in result["p3_instances"]}) == 2
    evidence_rows = [
        json.loads(line)
        for line in (
            repo_root
            / "data/annotations/benchmark_v1.4/_build_artifacts/maternal_fetal_iugc2024/evidence.jsonl"
        ).read_text(encoding="utf-8").splitlines()
    ]
    standard_by_video: dict[str, set[int]] = {}
    for row in evidence_rows:
        if row["evidence_type"] == "standard_plane_frame":
            standard_by_video.setdefault(row["video_id"], set()).add(int(row["frame_start"]))
    for instance in result["p3_instances"]:
        assert instance["schema_version"] == "p3_instance.v1"
        assert instance["evaluation_type"] == "causal_event_detection"
        assert instance["event_type"] == "standard_plane_onset"
        assert instance["gold_event"]["status"] == "present"
        frames = standard_by_video[instance["video_id"]]
        expected_start = min(frames)
        expected_end = expected_start
        while expected_end + 1 in frames:
            expected_end += 1
        assert instance["gold_event"]["event_start_frame"] == expected_start
        assert instance["gold_event"]["confirmation_frame"] == expected_start
        assert instance["gold_event"]["event_end_frame"] == expected_end
        assert instance["gold_event"]["valid_detection_window"] == {
            "start_frame": expected_start,
            "end_frame": expected_end,
        }
        assert set(instance["execution_tracks"]) == {"model_triggered", "gold_triggered"}
        assert instance["execution_tracks"]["model_triggered"]["gate_execution"] == "framewise_from_frame_0"
        assert instance["execution_tracks"]["gold_triggered"]["gate_execution"] == "bypassed"
        assert instance["trigger_policy_id"] == "p3.iugc.standard_plane_onset"
        assert all("standard_plane_frame" in value for value in instance["gold_event"]["supporting_evidence_ids"])
    assert all("event_gate_question" not in row["query"] for row in result["records"])
    assert len({row["p3_instance_id"] for row in result["records"]}) == 2


def test_committed_iugc_p3_release_freezes_all_standard_plane_onsets() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    annotation_root = repo_root / "data/annotations/benchmark_v1.4/maternal_fetal_iugc2024"
    artifact_root = (
        repo_root
        / "data/annotations/benchmark_v1.4/_build_artifacts/maternal_fetal_iugc2024"
    )
    evidence_rows = [
        json.loads(line)
        for line in (artifact_root / "evidence.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    instance_rows = [
        json.loads(line)
        for line in (annotation_root / "p3_instances.zh.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    standard_by_video: dict[str, set[int]] = {}
    for row in evidence_rows:
        if row["evidence_type"] != "standard_plane_frame":
            continue
        standard_by_video.setdefault(row["video_id"], set()).update(
            range(int(row["frame_start"]), int(row["frame_end"]) + 1)
        )

    assert len(instance_rows) == 340
    assert len({row["video_id"] for row in instance_rows}) == 340
    for instance in instance_rows:
        assert instance["trigger_policy_id"] == "p3.iugc.standard_plane_onset"
        assert instance["event_type"] == "standard_plane_onset"
        frames = standard_by_video.get(instance["video_id"], set())
        gold = instance["gold_event"]
        if not frames:
            assert gold["status"] == "absent"
            assert gold["confirmation_frame"] is None
            assert gold["valid_detection_window"] is None
            continue
        expected_start = min(frames)
        expected_end = expected_start
        while expected_end + 1 in frames:
            expected_end += 1
        assert gold["status"] == "present"
        assert gold["event_start_frame"] == expected_start
        assert gold["confirmation_frame"] == expected_start
        assert gold["event_end_frame"] == expected_end
        assert gold["valid_detection_window"] == {
            "start_frame": expected_start,
            "end_frame": expected_end,
        }


@pytest.mark.legacy_contract
def test_p2_overlay_uses_only_a_visible_reference_frame() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    result = build_iugc_qa(
        repo_root,
        template_filter="p2_s4_measurement_evidence__75",
        limit_videos=10,
    )
    assert result["errors"] == []
    assert result["records"]
    for record in result["records"]:
        assert record["reference_asset"]
        evidence_frames = [
            int(evidence_id.rsplit("__f", 1)[1])
            for evidence_id in record["answer_evidence_ids"]
        ]
        assert max(evidence_frames) <= record["query"]["visible_frame_end"]


@pytest.mark.legacy_contract
def test_p2_s5_uses_plane_history_without_video_context_fallback() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    result = build_iugc_qa(
        repo_root,
        template_filter="p2_s5_action__25",
        limit_videos=10,
    )
    assert result["errors"] == []
    assert result["records"]
    for record in result["records"]:
        assert set(record["choices"]) == {"A", "B"}
        assert record["question"] == "截至当前是否已有合格帧可供回选并测量？"
        assert "是，回选合格帧并测量" in set(record["choices"].values())
        assert "冻结并测量" not in set(record["choices"].values())
        assert all("video_level_classification" not in evidence_id for evidence_id in record["answer_evidence_ids"])


@pytest.mark.legacy_contract
def test_train_profile_generates_only_p1() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    result = build_iugc_qa(
        repo_root,
        profile_id="iugc_train_sparse_annotation_5s_v2",
        limit_videos=20,
    )
    assert result["errors"] == []
    assert result["records"]
    assert all(record["protocol"] == "P1" for record in result["records"])
    assert all(record["skill"] in {"S1", "S2", "S3", "S4"} for record in result["records"])
    assert all(record["response_type"] != "free_text" for record in result["records"])
    assert result["p3_instances"] == []
    assert result["report"]["p3_instance_count"] == 0


def test_validator_accepts_complete_positive_p4_chain_with_evaluator_only_future_evidence(
    tmp_path: Path,
) -> None:
    videos = {"v": {"video_id": "v", "split": "test", "num_frames": 70, "fps": 10.0}}
    evidence = {
        "observed": {"evidence_id": "observed", "video_id": "v", "frame_start": 20, "frame_end": 30},
        "future": {"evidence_id": "future", "video_id": "v", "frame_start": 36, "frame_end": 38},
    }
    record = {
        "qa_id": "q",
        "template_id": "test_p4_w1",
        "video_id": "v",
        "protocol": "P4",
        "forecast_step": "W1",
        "chain_id": "c",
        "step": 1,
        "depends_on": [],
        "context_from": [],
        "cot": {
            "stage": "W1",
            "stage_index": 1,
            "stage_item_index": 1,
            "stage_item_count": 1,
            "output_key": "test_w1",
            "branch_id": "default",
            "propagate_answer": True,
            "within_stage_execution": "independent",
            "stage_transition": "barrier",
            "context_policy": "previous_valid_stage_only",
        },
        "query": {
            "frame": 30,
            "trigger": "future_forecast",
            "mode": "future_forecast",
            "input_policy": "fixed_history_window",
            "time_basis": "frame_index",
            "history_frame_count": 5,
            "visible_frame_start": 26,
            "visible_frame_end": 30,
            "sampled_frame_indices": [26, 27, 28, 29, 30],
            "time_metadata_visible_to_model": False,
            "forecast_frame_count": 12,
            "future_gold_visibility": "evaluator_only",
            "end_of_stream": False,
            "source_end_known": False,
        },
        "question": "Will the target occur?",
        "response_type": "single_choice",
        "choices": {"A": "Yes", "B": "No"},
        "answer": "A",
        "observed_evidence_ids": ["observed"],
        "forecast_target_evidence_ids": ["future"],
        "p4_selection": {
            "time_basis": "benchmark_clock",
            "target_frame": 36,
            "target_timestamp_sec": 9.0,
            "time_to_target_seconds": 1.5,
            "w2_bin_index": 2,
            "source_time_audit": {"role": "audit_only", "available": True},
        },
        "answer_rule": "Future target occurs within the evaluator-only horizon.",
    }
    records = []
    for step, stage, choices, answer in (
        (1, "W1", {"A": "Yes", "B": "No"}, "A"),
        (2, "W2", {"A": "Early", "B": "Middle", "C": "Late"}, "B"),
        (3, "W3", {"A": "Target", "B": "Distractor"}, "A"),
    ):
        stage_record = copy.deepcopy(record)
        stage_record.update(
            {
                "qa_id": f"q_{stage.lower()}",
                "template_id": f"test_p4_{stage.lower()}",
                "forecast_step": stage,
                "step": step,
                "choices": choices,
                "answer": answer,
                "cot": {
                    "output_key": f"test_{stage.lower()}",
                    "branch_id": "default",
                    "state_projection": _test_state_projection(choices),
                },
            }
        )
        records.append(stage_record)
    assign_stage_bundle_dependencies(records)

    assert validate_qa_records(records, videos, evidence, repo_root=tmp_path) == []
    records[0]["answer"] = "B"
    assert any(
        error["message"] == "P4 W1 gold must be Yes (choice A)"
        for error in validate_qa_records(records, videos, evidence, repo_root=tmp_path)
    )
    records[0]["answer"] = "A"
    assert any(
        error["message"] == "P4 must contain exactly one W1, W2, and W3 item"
        for error in validate_qa_records(records[:-1], videos, evidence, repo_root=tmp_path)
    )


def test_validator_requires_p2_to_hide_source_end(tmp_path: Path) -> None:
    videos = {"v": {"video_id": "v", "split": "test", "num_frames": 20}}
    evidence = {
        "e": {
            "evidence_id": "e",
            "video_id": "v",
            "frame_start": None,
            "frame_end": None,
            "annotation": {"temporal_resolution": "video_uniform"},
        }
    }
    record = {
        "qa_id": "q",
        "template_id": "test_p2_s1",
        "video_id": "v",
        "protocol": "P2",
        "skill": "S1",
        "chain_id": "c",
        "step": 1,
        "depends_on": [],
        "query": {
            "frame": 4,
            "checkpoint": "25_percent",
            "trigger": "checkpoint",
            "end_of_stream": True,
            "source_end_known": True,
            "checkpoint_visible_to_model": True,
            "total_frames_visible_to_model": True,
        },
        "question": "q",
        "response_type": "single_choice",
        "choices": {"A": "a", "B": "b"},
        "answer": "A",
        "answer_evidence_ids": ["e"],
        "answer_rule": "rule",
    }
    errors = validate_qa_records([record], videos, evidence, repo_root=tmp_path)
    assert any("hide EOS/source end" in error["message"] for error in errors)
    assert any("hide checkpoint ratio" in error["message"] for error in errors)


def test_overlay_generation_uses_unambiguous_choice_names(tmp_path: Path) -> None:
    repo_root = tmp_path
    frame = tmp_path / "frame.png"
    mask = tmp_path / "mask.png"
    Image.new("RGB", (16, 12), "black").save(frame)
    mask_image = Image.new("L", (16, 12), 0)
    mask_image.putpixel((5, 5), 127)
    mask_image.putpixel((10, 8), 255)
    mask_image.save(mask)
    paths, correct_choice, variants = generate_overlay_set(
        repo_root=repo_root,
        overlay_set_id="os_000001",
        frame_path=frame,
        mask_path=mask,
        annotation={"ps_points": [[5, 5], [5, 6]], "hsd_point": [8, 10], "aop_tangency": [8, 11]},
        asset_type="landmark_overlay",
        output_dir=tmp_path / "assets" / "os_000001",
        seed_key="fixture",
    )
    assert set(paths) == {"A", "B"}
    assert variants[correct_choice] == "correct"
    assert all((tmp_path / path).is_file() for path in paths.values())


def test_measurement_overlay_combines_mask_and_landmarks(tmp_path: Path) -> None:
    frame = tmp_path / "frame.png"
    mask = tmp_path / "mask.png"
    Image.new("RGB", (16, 12), "black").save(frame)
    mask_image = Image.new("L", (16, 12), 0)
    mask_image.putpixel((5, 5), 127)
    mask_image.putpixel((10, 8), 255)
    mask_image.save(mask)
    paths, correct_choice, variants = generate_overlay_set(
        repo_root=tmp_path,
        overlay_set_id="os_measurement",
        frame_path=frame,
        mask_path=mask,
        annotation={"ps_points": [[5, 5], [5, 6]], "hsd_point": [8, 10], "aop_tangency": [8, 11]},
        asset_type="measurement_overlay",
        output_dir=tmp_path / "assets" / "os_measurement",
        seed_key="fixture",
    )
    assert set(paths) == {"A", "B"}
    assert variants[correct_choice] == "correct"
    assert len(set(variants.values())) == 2

def _test_state_projection(choices: dict[str, str]) -> dict:
    return {
        "schema_version": "semantic_state_projection.v1",
        "projection_id": "test.state.v1",
        "state_key": "test_state",
        "state_label": {"zh": "测试状态", "en": "Test state"},
        "by_choice": {
            choice_id: {
                "value": choice_id,
                "statement": {
                    "zh": f"前序阶段将测试状态判定为 {text}。",
                    "en": f"The prior stage characterized the test state as {text}.",
                },
            }
            for choice_id, text in choices.items()
        },
    }
