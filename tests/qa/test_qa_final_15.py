import hashlib
import json
from pathlib import Path
from copy import deepcopy

from usvqa.qa.qa_audit_15 import audit_qa_records
from usvqa.runtime.hashing import canonical_digest


def test_missing_dataset_runtime_inputs_are_protocol_accurate():
    from usvqa.datasets.brachial_plexus_us.qa import _runtime_input as brachial_input
    from usvqa.datasets.maternal_fetal_iugc2024.qa import _runtime_input as iugc_input

    query = {
        "frame": 2,
        "visible_frame_start": 1,
        "visible_frame_end": 2,
        "sampled_frame_indices": [1, 2],
    }
    brachial = brachial_input(
        protocol="P4",
        query=query,
        frame_map={("v", 1): {"path": "f1.jpg"}, ("v", 2): {"path": "f2.jpg"}},
        video_id="v",
    )
    iugc = iugc_input(
        protocol="P2",
        query=query,
        frame_paths={("v", 1): "f1.jpg", ("v", 2): "f2.jpg"},
        video_id="v",
    )
    assert brachial["input_mode"] == "fixed_history_window"
    assert [row["frame_index"] for row in brachial["sampled_frames"]] == [1, 2]
    assert iugc["input_mode"] == "causal_prefix"
    assert iugc["designated_frames"][0]["path"] == "f2.jpg"


def _final_qa(tmp_path):
    assignment = tmp_path / "split.jsonl"
    raw = (json.dumps({"dataset_id":"brachial_plexus_us", "video_id":"v", "group_id":"g", "data_split":"test"}) + "\n").encode()
    assignment.write_bytes(raw)
    projection = {"schema_version":"semantic_state_projection.v1", "projection_id":"p.v1", "state_key":"task",
                  "state_label":{"en":"Task", "zh":"任务"}, "by_choice": {
                      "A":{"statement":{"en":"The prior answer is present.", "zh":"前序判断为存在。"}},
                      "B":{"statement":{"en":"The prior answer is absent.", "zh":"前序判断为不存在。"}}}}
    row = {"schema_version":"qa_record.v1", "qa_id":"q", "video_id":"v", "dataset_id":"brachial_plexus_us", "language":"en", "split":"test", "protocol":"P2", "stage":"S1",
           "chain_id":"c", "template_id":"t", "skill":"S1", "response_type":"single_choice",
           "question":"What is present?", "choices":{"A":"Yes", "B":"No"}, "answer":"A",
           "depends_on":[], "context_from":[], "answer_evidence_ids":["e"],
           "query":{"frame":1, "checkpoint":"50_percent", "end_of_stream":False, "source_end_known":False},
           "runtime_input":{"input_mode":"causal_prefix", "frame_manifest":"frames.jsonl",
                            "visible_frame_start":0, "visible_frame_end":1,
                            "offline_selection_metadata_visible_to_model":False},
           "gold_derivation":{"policy_id":"fixture"},
           "build_policy_id":"uteval15.static_p1_p2_p4.v1",
           "audit":{"artifact_stage":"qa_final","qa_content_frozen":True,"release_eligible":False},
           "cot":{"stage":"S1", "propagate_answer":True, "state_projection":projection,
                  "state_projection_digest":canonical_digest(projection)}}
    zh=deepcopy(row); zh["language"]="zh"; zh["question"]="是否存在？"; zh["choices"]={"A":"是", "B":"否"}
    return {"repo_root":tmp_path, "qa_by_language":{"en":[row], "zh":[zh]}, "p3_plans":[],
            "videos":{"v":{"video_id":"v", "dataset_id":"brachial_plexus_us", "split":"test", "num_frames":3}},
            "evidence":{"e":{"video_id":"v", "frame_end":1}},
            "assignment_path":assignment, "assignment_digest":hashlib.sha256(raw).hexdigest()}


def test_final_qa_audit_accepts_bilingual_causal_fixture_without_writes(tmp_path):
    args=_final_qa(tmp_path)
    before={p.relative_to(tmp_path) for p in tmp_path.rglob("*")}
    result=audit_qa_records(**args)
    assert result["status"] == "passed" and result["errors"] == []
    assert {p.relative_to(tmp_path) for p in tmp_path.rglob("*")} == before


def test_final_qa_audit_rejects_future_evidence_mapping_and_split(tmp_path):
    args=_final_qa(tmp_path)
    args["evidence"]["e"]["frame_end"]=3
    args["qa_by_language"]["en"][0]["cot"]["state_projection"]["by_choice"]["A"]["statement"]["en"]="Up to the current frame."
    args["qa_by_language"]["zh"][0]["split"]="train"
    result=audit_qa_records(**args)
    assert result["status"] == "failed"
    assert any("evidence exceeds query" in error for error in result["errors"])
    assert any("mapping hints truncation" in error for error in result["errors"])
    assert any("split differs" in error for error in result["errors"])
    assert any("bilingual" in error for error in result["errors"])


def test_final_qa_audit_requires_bilingual_p3_plan_equivalence(tmp_path):
    args = _final_qa(tmp_path)
    dataset = "brachial_plexus_us"
    raw = (json.dumps({"dataset_id":dataset, "video_id":"v", "group_id":"g", "data_split":"test"}) + "\n").encode()
    args["assignment_path"].write_bytes(raw); args["assignment_digest"] = hashlib.sha256(raw).hexdigest()
    args["videos"]["v"]["dataset_id"] = dataset
    args["videos"]["v"]["needle_mask_count"] = 0
    for rows in args["qa_by_language"].values(): rows[0]["dataset_id"] = dataset
    plan = {"p3_instance_id":"i", "video_id":"v", "trigger_policy_id":"p3.brachial.no_needle_high_mask_area_onset",
            "stream":{"start_frame":0,"frame_stride":1,"evaluator_end_frame":2},
            "event_gate":{"question":"Visible?","negative_answer":"No","positive_answer":"Yes"},
            "execution_tracks":{"model_triggered":{}}, "s_chain_template_ids":["s1"],
            "gold_event":{"status":"present","event_start_frame":0,"confirmation_frame":0,"event_end_frame":2,
                          "valid_detection_window":{"start_frame":0,"end_frame":2},"supporting_evidence_ids":["e"]},
                "gold_derivation":{"anchor_frame":1,"maximum_area":100,"threshold_numerator":9,"threshold_denominator":10}}
    plan.update({
        "schema_version": "p3_instance.v1",
        "protocol": "P3",
        "trigger_policy_type": "streaming_event",
        "evaluation_type": "causal_event_detection",
        "event_type": "nerve_target_high_mask_area_onset",
        "same_query_frame_within_track": True,
    })
    plan["stream"].update({
        "input_policy": "incremental_prefix_only",
        "stop_conditions": ["first_positive", "video_end"],
        "gold_stream_label": "positive_event",
        "end_of_stream": False,
        "source_end_known": False,
    })
    plan["gold_event"].update({"event_id": "i__event", "visibility": "evaluator_only"})
    plan["execution_tracks"]["model_triggered"].update({
        "chain_id": "v__p3__model_triggered__chain01", "gate_execution": "framewise_from_frame_0",
        "query_frame_source": "first_model_positive_frame", "run_s_chain": True,
    })
    args["p3_plans"]=[plan]; args["p3_plans_zh"]=[deepcopy(plan)]
    args["p3_plans_zh"][0]["event_gate"]["question"]="是否可见？"
    assert audit_qa_records(**args)["status"] == "passed"
    args["p3_plans_zh"][0]["gold_derivation"]["anchor_frame"] = 2
    assert any("bilingual P3 gold_derivation" in error for error in audit_qa_records(**args)["errors"])


def test_final_qa_audit_rejects_bad_checkpoint_and_missing_prior_stage(tmp_path):
    args = _final_qa(tmp_path)
    for language, rows in args["qa_by_language"].items():
        prior = rows[0]
        current = deepcopy(prior); current["qa_id"] = "q2"; current["skill"] = "S2"; current["cot"]["stage"] = "S2"
        current["query"]["frame"] = 2
        current["context_from"] = []
        current["depends_on"] = []
        rows.append(current)
    result = audit_qa_records(**args)
    assert result["status"] == "failed"
    assert any("invalid P2 checkpoint" in error for error in result["errors"])
    assert any("context is not complete nearest stage" in error for error in result["errors"])


def test_unified_assembly_excludes_negative_p4_and_preserves_inputs(tmp_path):
    from usvqa.qa.unified_15 import assemble_final_qa
    args = _final_qa(tmp_path)
    for language, rows in args["qa_by_language"].items():
        source = rows[0]
        negative = deepcopy(source)
        negative.update({"qa_id":"w1", "chain_id":"p4", "protocol":"P4", "forecast_step":"W1",
                         "choices":{"A":"Yes", "B":"No"} if language == "en" else {"A":"会", "B":"不会"}, "answer":"B"})
        negative["runtime_input"] = {
            "input_mode": "fixed_history_window",
            "frame_manifest": "frames.jsonl",
            "visible_frame_start": 0,
            "visible_frame_end": 1,
            "sampled_frames": [{"frame_index": 1, "path": "frame.jpg"}],
            "offline_selection_metadata_visible_to_model": False,
        }
        rows.append(negative)
    snapshot = deepcopy(args["qa_by_language"])
    result = assemble_final_qa(repo_root=tmp_path, qa_by_language=args["qa_by_language"],
        p3_by_language={"en":[], "zh":[]}, videos=args["videos"], evidence=args["evidence"], generated_assets=[],
        assignment_path=args["assignment_path"], assignment_digest=args["assignment_digest"])
    assert result["status"] == "qa_final_audited"
    assert [row["qa_id"] for row in result["qa"]["en"]] == ["q"]
    assert result["p4_exclusions"]["en"][0]["chain_id"] == "p4"
    assert args["qa_by_language"] == snapshot


def test_unified_assembly_rejects_unreferenced_asset_without_removing_it(tmp_path):
    import pytest
    from usvqa.qa.unified_15 import assemble_final_qa
    args=_final_qa(tmp_path)
    asset=tmp_path / "orphan.png"; asset.write_bytes(b"existing asset")
    with pytest.raises(ValueError, match="not referenced"):
        assemble_final_qa(repo_root=tmp_path, qa_by_language=args["qa_by_language"], p3_by_language={"en":[], "zh":[]},
            videos=args["videos"], evidence=args["evidence"], generated_assets=["orphan.png"],
            assignment_path=args["assignment_path"], assignment_digest=args["assignment_digest"])
    assert asset.read_bytes() == b"existing asset"


def test_final_qa_audit_cli_is_read_only_with_fixture(tmp_path):
    import subprocess
    import sys
    from usvqa.qa.frozen_splits import frozen_splits
    root=Path(__file__).resolve().parents[2]
    args=_final_qa(tmp_path)
    video_id="brachial_plexus_us__butterfly__b240"
    split=frozen_splits(root,"brachial_plexus_us",[{"video_id":video_id}])[0]["split"]
    video={"video_id":video_id,"dataset_id":"brachial_plexus_us","split":split,"num_frames":3}
    files={}
    for lang, rows in args["qa_by_language"].items():
        row=deepcopy(rows[0]);row["video_id"]=video_id;row["split"]=split
        files[f"qa-{lang}"]=[row]
    files.update({"p3-en":[],"p3-zh":[],"videos":[video],
                  "evidence":[{"evidence_id":"e","video_id":video_id,"frame_end":1}]})
    command=[sys.executable,str(root/"scripts/audit_uteval_15_qa.py"),"--repo-root",str(root)]
    for name,rows in files.items():
        path=tmp_path/(name+".jsonl");path.write_text("".join(json.dumps(row,ensure_ascii=False)+"\n" for row in rows),encoding="utf8")
        command.extend(["--"+name,str(path)])
    before={p.name:p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
    result=subprocess.run(command,cwd=root,text=True,capture_output=True)
    assert result.returncode == 0, result.stderr + result.stdout
    assert json.loads(result.stdout)["status"] == "passed"
    assert {p.name:p.read_bytes() for p in tmp_path.iterdir() if p.is_file()} == before


def test_unified_assembly_indexes_and_validates_s4_assets(tmp_path):
    import pytest
    from usvqa.qa.unified_15 import assemble_final_qa
    args = _final_qa(tmp_path)
    asset_dir = tmp_path / "assets" / "os_test"
    asset_dir.mkdir(parents=True)
    for filename, payload in (("a.png", b"a"), ("b.png", b"b")):
        (asset_dir / filename).write_bytes(payload)
    (tmp_path / "ref.png").write_bytes(b"r")
    for rows in args["qa_by_language"].values():
        row = rows[0]
        row["skill"] = "S4"
        row["cot"]["stage"] = "S4"
        row["choice_assets"] = {
            "A": "assets/os_test/a.png",
            "B": "assets/os_test/b.png",
        }
        row["reference_asset"] = "ref.png"
    semantic_assets = [{
        "overlay_set_id": "os_test",
        "video_id": "v",
        "frame": 1,
        "asset_type": "mask_overlay",
        "reference_asset": "ref.png",
        "source_evidence_ids": ["e"],
        "generator_version": "fixture.v1",
        "correct_choice": "A",
        "variant_by_choice": {"A": "correct", "B": "wrong_mask"},
    }]
    result = assemble_final_qa(
        repo_root=tmp_path,
        qa_by_language=args["qa_by_language"],
        p3_by_language={"en": [], "zh": []},
        videos=args["videos"],
        evidence=args["evidence"],
        generated_assets=["assets/os_test/a.png", "assets/os_test/b.png"],
        semantic_assets=semantic_assets,
        assignment_path=args["assignment_path"],
        assignment_digest=args["assignment_digest"],
    )
    assert len(result["asset_index"]) == 3
    assert {row["path"] for row in result["asset_index"]} == {
        "assets/os_test/a.png", "assets/os_test/b.png", "ref.png"
    }
    assert result["asset_semantic_index"][0]["overlay_set_id"] == "os_test"
    assert result["asset_index"][0]["semantic_provenance"]
    (tmp_path / "assets/os_test/b.png").write_bytes(b"a")
    with pytest.raises(ValueError, match="content duplicates"):
        assemble_final_qa(
            repo_root=tmp_path,
            qa_by_language=args["qa_by_language"],
            p3_by_language={"en": [], "zh": []},
            videos=args["videos"], evidence=args["evidence"],
            generated_assets=["assets/os_test/a.png", "assets/os_test/b.png"],
            semantic_assets=semantic_assets,
            assignment_path=args["assignment_path"],
            assignment_digest=args["assignment_digest"],
        )


def test_unified_assembly_accepts_textual_s4_with_reference_only(tmp_path):
    from usvqa.qa.unified_15 import assemble_final_qa

    args = _final_qa(tmp_path)
    (tmp_path / "ref.png").write_bytes(b"reference")
    for rows in args["qa_by_language"].values():
        row = rows[0]
        row["skill"] = "S4"
        row["cot"]["stage"] = "S4"
        row["reference_asset"] = "ref.png"

    result = assemble_final_qa(
        repo_root=tmp_path,
        qa_by_language=args["qa_by_language"],
        p3_by_language={"en": [], "zh": []},
        videos=args["videos"],
        evidence=args["evidence"],
        generated_assets=[],
        assignment_path=args["assignment_path"],
        assignment_digest=args["assignment_digest"],
    )

    assert result["status"] == "qa_final_audited"
    assert "choice_assets" not in result["qa"]["en"][0]
    assert result["asset_index"][0]["path"] == "ref.png"


def test_unified_assembly_rejects_visual_assets_without_semantic_provenance(tmp_path):
    import pytest
    from usvqa.qa.unified_15 import assemble_final_qa

    args = _final_qa(tmp_path)
    asset_dir = tmp_path / "assets" / "os_missing"
    asset_dir.mkdir(parents=True)
    (asset_dir / "a.png").write_bytes(b"a")
    (asset_dir / "b.png").write_bytes(b"b")
    for rows in args["qa_by_language"].values():
        rows[0]["choice_assets"] = {
            "A": "assets/os_missing/a.png",
            "B": "assets/os_missing/b.png",
        }
    with pytest.raises(ValueError, match="no semantic provenance"):
        assemble_final_qa(
            repo_root=tmp_path,
            qa_by_language=args["qa_by_language"],
            p3_by_language={"en": [], "zh": []},
            videos=args["videos"],
            evidence=args["evidence"],
            generated_assets=["assets/os_missing/a.png", "assets/os_missing/b.png"],
            assignment_path=args["assignment_path"],
            assignment_digest=args["assignment_digest"],
        )


def test_registered_statistics_and_scale_include_p3_nodes():
    from scripts.build_qa_v1_5 import _benchmark_scale_rows, _registered_statistics

    static = {
        "qa_id": "q",
        "dataset_id": "busv_breastvid",
        "protocol": "P1",
        "stage": "S1",
    }
    plan = {
        "p3_instance_id": "i",
        "video_id": "busv_breastvid__train__v",
        "s_chain_template_ids": ["single_p3_s1_context", "single_p3_s3_change"],
    }
    result = {
        "datasets": ["busv_breastvid"],
        "qa": {"en": [deepcopy(static)], "zh": [deepcopy(static)]},
        "p3_plans": {"en": [deepcopy(plan)], "zh": [deepcopy(plan)]},
    }
    stats = _registered_statistics(result)
    assert stats["en"]["materialized_static_qa_total"] == 1
    assert stats["en"]["p3_s0_registered"] == 1
    assert stats["en"]["p3_dynamic_qa_registered"] == 2
    assert stats["en"]["total_registered_qa"] == 4
    scale = _benchmark_scale_rows(result, "a" * 64)
    assert scale[0]["p1_s1"] == 1
    assert scale[0]["p3_s0"] == 1
    assert scale[0]["p3_s1"] == 1
    assert scale[0]["p3_s3"] == 1
    assert scale[0]["total_registered_qa_pairs"] == 4


def test_final_qa_publish_rebases_assets_and_renames_atomically(tmp_path):
    import hashlib

    from scripts.build_qa_v1_5 import (
        _atomic_publish,
        _rebase_publish_paths,
        _validate_staged_publish_layout,
    )

    staging = tmp_path / "outputs" / ".qa_v1_5_build_test"
    publish = tmp_path / "data" / "annotations" / "benchmark_v1.5"
    asset = staging / "assets" / "d" / "a.png"
    asset.parent.mkdir(parents=True)
    asset.write_bytes(b"asset")
    source = tmp_path / "source.png"
    source.write_bytes(b"source")
    digest = hashlib.sha256(b"asset").hexdigest()
    source_digest = hashlib.sha256(b"source").hexdigest()
    staged_path = "outputs/.qa_v1_5_build_test/assets/d/a.png"
    result = {
        "generated_assets": [staged_path],
        "asset_index": [
            {
                "path": staged_path,
                "content_digest": digest,
                "semantic_provenance": [
                    {"asset_set_id": "d", "role": "choice", "choice_id": "A"}
                ],
            },
            {"path": "source.png", "content_digest": source_digest},
        ],
        "asset_semantic_index": [
            {
                "overlay_set_id": "d",
                "choice_assets": {"A": staged_path},
                "choice_asset_digests": {"A": digest},
            }
        ],
        "qa": {
            "en": [{"choice_assets": {"A": staged_path}, "reference_asset": "source.png"}],
            "zh": [{"choice_assets": {"A": staged_path}, "reference_asset": "source.png"}],
        },
    }

    _rebase_publish_paths(
        result,
        repo_root=tmp_path,
        staging_root=staging,
        publish_root=publish,
    )
    _validate_staged_publish_layout(
        result,
        repo_root=tmp_path,
        staging_root=staging,
        publish_root=publish,
    )
    assert result["generated_assets"] == [
        "data/annotations/benchmark_v1.5/assets/d/a.png"
    ]
    _atomic_publish(staging, publish)
    assert not staging.exists()
    assert (publish / "assets" / "d" / "a.png").read_bytes() == b"asset"
