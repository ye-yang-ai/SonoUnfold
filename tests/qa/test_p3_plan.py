from copy import deepcopy

import pytest

from usvqa.qa.p3_plan import audit_p3_plans


def _fixture():
    video = {"dataset_id": "brachial_plexus_us", "split": "test", "num_frames": 10, "needle_mask_count": 0}
    plan = {"p3_instance_id": "instance", "video_id": "video", "trigger_policy_id": "p3.brachial.no_needle_high_mask_area_onset",
            "stream": {"start_frame": 0, "frame_stride": 1, "evaluator_end_frame": 9},
            "event_gate": {"question": "Is the target visible?", "negative_answer": "No", "positive_answer": "Yes"},
            "execution_tracks": {"model_triggered": {}}, "s_chain_template_ids": ["s1", "s2"],
            "gold_event": {"status": "present", "event_start_frame": 2, "confirmation_frame": 2,
                           "event_end_frame": 4, "valid_detection_window": {"start_frame": 2, "end_frame": 4},
                           "supporting_evidence_ids": ["evidence"]},
            "gold_derivation": {"anchor_frame": 3, "maximum_area": 100,
                                "threshold_numerator": 9, "threshold_denominator": 10}}
    return plan, {"video": video}


def test_formal_p3_plan_accepts_area_interval_and_rejects_duplicate():
    plan, videos = _fixture()
    assert audit_p3_plans([plan], videos) == []
    errors = audit_p3_plans([plan, deepcopy(plan)], videos)
    assert any("duplicate instance" in error for error in errors)
    assert any("duplicate video" in error for error in errors)


@pytest.mark.parametrize("change, expected", [
    (lambda p: p["execution_tracks"].update({"gold_triggered": {}}), "only model-triggered"),
    (lambda p: p["stream"].update({"frame_stride": 2}), "frame stream"),
    (lambda p: p["gold_derivation"].update({"anchor_frame": 7}), "area derivation"),
    (lambda p: p["gold_derivation"].update({"threshold_numerator": 8}), "area derivation"),
    (lambda p: p["gold_event"].update({"valid_detection_window": {"start_frame": 3, "end_frame": 4}}), "detection window"),
    (lambda p: p["gold_event"].update({"supporting_evidence_ids": []}), "event evidence"),
])
def test_formal_p3_plan_fails_closed(change, expected):
    plan, videos = _fixture(); change(plan)
    assert any(expected in error for error in audit_p3_plans([plan], videos))


def test_derive_p3_area_plan_uses_earliest_peak_and_stops_at_invalid_frame():
    from usvqa.qa.p3_plan import derive_p3_plan
    video = {"video_id":"v", "dataset_id":"brachial_plexus_us", "split":"test", "num_frames":7, "needle_mask_count":0}
    frames = [{"frame_index":i, "evidence_ids":[f"e{i}"], "area":area, "eligible":True,
               "annotation_consistency":"consistent_positive" if i != 4 else "bbox_missing", "qa_eligible":True}
              for i, area in enumerate([89,90,100,95,100,100,95])]
    plan=derive_p3_plan(video=video, policy_id="p3.brachial.no_needle_high_mask_area_onset", event_type="nerve_target_high_mask_area_onset",
                        gate_question="Is the target visible?", template_ids=["s1"], frame_evidence=frames)
    assert plan["gold_event"]["valid_detection_window"] == {"start_frame":1,"end_frame":3}
    assert plan["gold_derivation"]["anchor_frame"] == 2
    assert set(plan["execution_tracks"]) == {"model_triggered"}
    assert plan["gold_event"]["supporting_evidence_ids"] == ["e1", "e2", "e3"]


def test_derive_p3_iugc_uses_first_official_sp_run_only():
    from usvqa.qa.p3_plan import derive_p3_plan
    video={"video_id":"v", "dataset_id":"maternal_fetal_iugc2024", "split":"test", "num_frames":10}
    frames=[{"frame_index":i,"evidence_ids":[f"e{i}"],"source":"SP_index","is_standard":True} for i in (1,2,6,7)]
    frames.append({"frame_index":0,"evidence_ids":["mask"],"source":"mask","is_standard":True})
    plan=derive_p3_plan(video=video, policy_id="p3.iugc.standard_plane_onset", event_type="standard_plane_onset",
                        gate_question="Is the plane visible?", template_ids=["s1"], frame_evidence=frames)
    assert plan["gold_event"]["valid_detection_window"] == {"start_frame":1,"end_frame":2}
    assert plan["gold_event"]["supporting_evidence_ids"] == ["e1","e2"]


def test_derive_p3_multi_requires_three_consecutive_frames():
    from usvqa.qa.p3_plan import derive_p3_plan
    video={"video_id":"v", "dataset_id":"busv_breastvid", "split":"train", "num_frames":9}
    frames=[{"frame_index":i,"evidence_ids":[f"e{i}"],"roi_count":value} for i,value in enumerate([2,2,1,2,2,2,2,1,2])]
    plan=derive_p3_plan(video=video, policy_id="p3.busv.multi_first_confirmed_window", event_type="multi_instance_first_confirmed_window",
                        gate_question="Are two targets visible?", template_ids=["s1"], frame_evidence=frames)
    assert plan["gold_event"]["event_start_frame"] == 3
    assert plan["gold_event"]["valid_detection_window"] == {"start_frame":5,"end_frame":6}


def test_derived_p3_plan_passes_15_schema_and_rejects_oracle_track():
    from pathlib import Path
    from usvqa.qa.p3_plan import derive_p3_plan
    from usvqa.runtime.schemas import validate_contract, ContractError
    root=Path(__file__).resolve().parents[2]
    video={"video_id":"v", "dataset_id":"maternal_fetal_iugc2024", "split":"test", "num_frames":4}
    plan=derive_p3_plan(video=video, policy_id="p3.iugc.standard_plane_onset", event_type="standard_plane_onset",
                       gate_question="Is the plane visible?", template_ids=["s1"], frame_evidence=[
                           {"frame_index":1,"evidence_ids":["e1"],"source":"SP_index","is_standard":True}])
    validate_contract(root, "p3_instance", plan)
    plan["execution_tracks"]["gold_triggered"]={}
    with pytest.raises(ContractError):
        validate_contract(root, "p3_instance", plan)


def test_p3_evidence_adapter_uses_official_sp_index_only():
    from usvqa.qa.p3_plan import frame_evidence_from_records
    records=[{"video_id":"v","evidence_id":"sp1","evidence_type":"standard_plane_interval","frame_start":1,"frame_end":2,
              "annotation":{"source_frame_indices":[1,2,4]},"source":{"selector":"column=SP_index"}},
             {"video_id":"v","evidence_id":"sp2","evidence_type":"standard_plane_interval","frame_start":4,"frame_end":4,
              "annotation":{"source_frame_indices":[1,2,4]},"source":{"selector":"column=SP_index"}},
             {"video_id":"v","evidence_id":"mask","evidence_type":"standard_plane_interval","frame_start":0,"frame_end":0,
              "source":{"selector":"column=mask"}}]
    result=frame_evidence_from_records(video_id="v",policy_id="p3.iugc.standard_plane_onset",evidence_records=records)
    assert [row["frame_index"] for row in result] == [1,2,4]
    records[0]["annotation"]["source_frame_indices"]=[1,3,4]
    with pytest.raises(ValueError,match="do not cover the interval"):
        frame_evidence_from_records(video_id="v",policy_id="p3.iugc.standard_plane_onset",evidence_records=records)


def test_p3_evidence_adapter_tracks_eligibility_and_multi_roi_ids():
    from usvqa.qa.p3_plan import frame_evidence_from_records
    brachial=[{"video_id":"v","evidence_id":"e0","evidence_type":"nerve_target_geometry","frame_start":0,"frame_end":0,
               "annotation":{"mask_area_pixels":100,"annotation_consistency":"bbox_missing","qa_eligible":False}}]
    row=frame_evidence_from_records(video_id="v",policy_id="p3.brachial.no_needle_high_mask_area_onset",evidence_records=brachial)[0]
    assert row["eligible"] is False
    roi=[{"video_id":"v","evidence_id":f"e{x}","evidence_type":"lesion_roi","frame_start":0,"frame_end":0,
          "annotation":{"instance_id":x,"area":100}} for x in (1,2)]
    row=frame_evidence_from_records(video_id="v",policy_id="p3.busv.multi_first_confirmed_window",evidence_records=roi)[0]
    assert row["roi_count"] == 2 and row["evidence_ids"] == ["e1","e2"]
    with pytest.raises(ValueError,match="single-target"):
        frame_evidence_from_records(video_id="v",policy_id="p3.busv.single_high_bbox_area_onset",evidence_records=roi)
