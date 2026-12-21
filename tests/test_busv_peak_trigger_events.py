from __future__ import annotations

import importlib.util
import json
from pathlib import Path


REPO_ROOT = Path(__file__).parents[1]
MODULE_PATH = (
    REPO_ROOT / "scripts/datasets/busv_breastvid/build_trigger_events.py"
)
SPEC = importlib.util.spec_from_file_location("busv_trigger_events", MODULE_PATH)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_builds_one_high_area_onset_event_per_single_instance_video() -> None:
    events, audit = MODULE.build_single_instance_events(REPO_ROOT)
    assert len(events) == 173
    assert len({row["video_id"] for row in events}) == 173
    assert len({row["trigger_id"] for row in events}) == 173
    assert audit["excluded_multi_instance_videos"] == 9
    assert audit["onset_at_frame_zero"] == 8
    assert audit["onset_after_frame_zero"] == 165
    assert audit["p3_s3_eligible_records"] == 165
    assert audit["p3_s3_skipped_frame_zero"] == 8
    assert audit["p3_s3_option_A_increase_ge_10pct"] == 116
    assert audit["p3_s3_option_B_increase_lt_10pct"] == 49
    assert audit["p3_s3_option_C_insufficient"] == 0

    for row in events:
        assert row["evidence_id"] == row["trigger_id"]
        assert row["instance_scope"] == "single_instance"
        assert row["evidence_type"] == MODULE.EVIDENCE_TYPE
        assert row["trigger_policy"] == MODULE.POLICY_ID
        assert row["frame_start"] == row["frame_end"]
        assert row["event_start_frame"] == row["query_frame"]
        assert row["event_end_frame"] >= row["event_start_frame"]
        assert row["query_frame"] == row["annotation"]["selected_frame_index"]
        assert row["annotation"]["selected_source_evidence_id"] in row[
            "source_evidence_ids"
        ]
        assert len(row["source_evidence_ids"]) == row["annotation"][
            "candidate_roi_count"
        ]
        assert row["annotation"]["candidate_frame_count"] <= row["annotation"][
            "candidate_roi_count"
        ]
        assert row["model_triggered_supported"] is True
        assert row["annotation"]["threshold_numerator"] == 9
        assert row["annotation"]["threshold_denominator"] == 10
        assert row["annotation"]["interval_start_frame"] == row["query_frame"]
        relative_gold = row["annotation"]["p3_s3_relative_bbox_area_gold"]
        if row["query_frame"] == 0:
            assert relative_gold["status"] == "skip_trigger_at_frame_zero"
            assert relative_gold["gold_option"] is None
        else:
            assert relative_gold["status"] == "ready"
            increase = relative_gold["area_increase_numerator"]
            previous_area = relative_gold["area_increase_denominator"]
            expected = "A" if 10 * increase >= previous_area else "B"
            assert relative_gold["gold_option"] == expected

    materialized = [
        row
        for row in MODULE._load_jsonl(REPO_ROOT / MODULE.OUTPUT_RELATIVE_PATH)
        if row["instance_scope"] == "single_instance"
        and row["evidence_type"] == MODULE.EVIDENCE_TYPE
    ]
    assert materialized == events

    with (REPO_ROOT / MODULE.REPORT_RELATIVE_PATH).open(encoding="utf-8") as handle:
        report = json.load(handle)
    assert report["single_instance_trigger_records"] == 173
    assert report["output_sha256"] == MODULE._sha256(
        REPO_ROOT / MODULE.OUTPUT_RELATIVE_PATH
    )
    assert report["trigger_rules_sha256"] == MODULE._sha256(
        REPO_ROOT / MODULE.RULES_RELATIVE_PATH
    )


def test_builds_first_confirmed_window_event_for_each_multi_instance_video() -> None:
    events, audit = MODULE.build_multi_instance_events(REPO_ROOT)
    assert len(events) == 9
    assert len({row["video_id"] for row in events}) == 9
    assert audit == {
        "multi_instance_trigger_records": 9,
        "multi_instance_starts_at_frame_zero": 2,
        "multi_instance_formation_observed": 7,
        "multi_instance_max_simultaneous_instances": 3,
    }

    for row in events:
        assert row["evidence_id"] == row["trigger_id"]
        assert row["instance_scope"] == "multi_instance"
        assert row["evidence_type"] == MODULE.MULTI_EVIDENCE_TYPE
        assert row["trigger_policy"] == MODULE.MULTI_POLICY_ID
        assert row["event_start_frame"] + 2 == row["query_frame"]
        assert row["frame_start"] == row["query_frame"]
        assert row["frame_end"] == row["query_frame"]
        assert row["annotation"]["window_start_frame"] == row["event_start_frame"]
        assert row["annotation"]["confirmation_window_frames"] == 3
        assert min(row["annotation"]["visible_instance_count_by_frame"].values()) >= 2
        assert row["model_triggered_supported"] is True


def test_combined_trigger_catalog_covers_all_busv_videos() -> None:
    events, audit = MODULE.build_trigger_events(REPO_ROOT)
    assert len(events) == 182
    assert len({row["video_id"] for row in events}) == 182
    assert len({row["evidence_id"] for row in events}) == 182
    assert audit["single_instance_trigger_records"] == 173
    assert audit["multi_instance_trigger_records"] == 9

    materialized = MODULE._load_jsonl(REPO_ROOT / MODULE.OUTPUT_RELATIVE_PATH)
    assert materialized == events
