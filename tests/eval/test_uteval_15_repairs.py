from pathlib import Path

import pytest

from usvqa.eval.prompts import _media_context
from usvqa.runtime.input_compiler import InputCompiler


@pytest.mark.parametrize("language", ["en", "zh"])
@pytest.mark.parametrize("eos", [False, True])
def test_p2_media_context_does_not_disclose_truncation(language, eos):
    item = {
        "routing": {"protocol": "P2"},
        "audit": {"input_condition": "causal_video"},
        "model_input": {
            "conditioned_context": None,
            "visibility": {"time_metadata_visible_to_model": False, "end_of_stream": eos},
            "media": [{"role": "current", "mime_type": "video/mp4", "upload_name": "input.mp4",
                       "relative_timestamp_seconds": None, "media_id": "m"}],
        },
    }
    text = _media_context(item, language).lower()
    for banned in ("up to the current", "segment", "future", "complete sequence",
                   "截至当前", "片段", "未来", "完整序列"):
        assert banned not in text


def test_p3_compiler_retains_full_prefix():
    compiler = InputCompiler.__new__(InputCompiler)
    compiler.run_config = {"input_policy": {"p2_frame_count": 8, "p3_frame_count": 8},
                           "random_seed": 1}
    row = {"protocol": "P3", "query": {"frame": 23}, "qa_id": "q"}
    assert compiler._frame_indices(row, "causal_video") == list(range(24))


def test_p3_miss_and_failed_gate_never_materialize_s_chain(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from scripts.eval import run_p3_full_s_chain_batch as batch

    sources = {
        "miss": SimpleNamespace(instance_id="miss", video_id="maternal_fetal_iugc2024__miss",
                                dataset="maternal_fetal_iugc2024", split="test"),
        "failure": SimpleNamespace(instance_id="failure", video_id="maternal_fetal_iugc2024__failure",
                                   dataset="maternal_fetal_iugc2024", split="test"),
    }
    gates = {
        "miss": {"status": "completed", "predicted_trigger_frame": None, "stop_reason": "video_end"},
        "failure": {"status": "failed", "predicted_trigger_frame": None, "stop_reason": "adapter_error"},
    }
    def forbidden(**kwargs):
        raise AssertionError("S-chain was requested without a valid first Yes")
    monkeypatch.setattr(batch, "materialize_iugc_p3_s_chain", forbidden)
    assert batch._materialize_model_track(output_root=tmp_path, sources=sources,
                                          gates=gates, language="en") == []
    for instance_id in gates:
        with pytest.raises(ValueError):
            batch._downstream_query_frame(sources[instance_id], gates[instance_id])


def test_p3_core_track_supports_all_three_modes_without_s0_context():
    from scripts.eval import run_p3_full_s_chain_batch as batch
    assert batch.TRACKS == ("model_triggered",)
    assert all(("model_triggered", mode) in batch.VALID_RUNS for mode in batch.MODES)


def test_bundle_keeps_complete_nearest_stage_and_invalid_answer():
    from types import SimpleNamespace
    from usvqa.eval.runner import _conditioned_context

    def source(qa, stage, index, contexts=()):
        return SimpleNamespace(qa_id=qa, data={"qa_id": qa, "chain_id": "chain", "protocol": "P1",
            "context_from": list(contexts), "depends_on": list(contexts),
            "cot": {"stage": stage, "stage_index": index, "output_key": qa,
                    "state_projection": {"state_key": "semantic_" + qa}}})
    sources = {s.qa_id: s for s in (source("q1", "S1", 1), source("q2", "S1", 1),
                                        source("q3", "S2", 2, ("q1", "q2")))}
    selected = {key: {} for key in sources}
    def completed(qa, answer):
        return {"state": {"state_key": "semantic_" + qa, "statement": "Mapped conclusion for " + qa if answer else None,
                          "status": "available" if answer else "missing_or_invalid"},
                "audit": {"answer_source": "model_prediction", "displayed_answer_id": answer,
                          "projection_id": "mapping." + qa, "projection_digest": "a" * 64,
                          "status": "projected" if answer else "missing_or_invalid"},
                "item": {"model_input": {"question": "Original " + qa, "response_type": "single_choice",
                                           "choices": {"A": "Alpha", "B": "Beta"}, "media": []}}}
    done = {"q1": completed("q1", "B"), "q2": completed("q2", None)}
    context, media, _ = _conditioned_context(source=sources["q3"], selected_items=selected,
                                             source_by_qa=sources, completed_by_qa=done)
    bundle = context["semantic_stage_bundle"]
    assert bundle["schema"] == "semantic_stage_bundle.v1"
    assert bundle["items"][0]["statement"] == "Mapped conclusion for q1"
    assert bundle["items"][1]["statement"] is None
    assert bundle["items"][1]["status"] == "missing_or_invalid"
    assert "Original q1" not in str(context)
    assert "Beta" not in str(context)
    assert media == []
    sources["q3"].data["context_from"] = ["q1"]
    sources["q3"].data["depends_on"] = ["q1"]
    with pytest.raises(ValueError, match="every item"):
        _conditioned_context(source=sources["q3"], selected_items=selected,
                             source_by_qa=sources, completed_by_qa=done)


def test_bundle_propagates_displayed_image_choices_without_paths():
    from types import SimpleNamespace
    from usvqa.eval.runner import _conditioned_context
    q1 = SimpleNamespace(qa_id="q1", data={"qa_id": "q1", "chain_id": "c", "protocol": "P1",
        "cot": {"stage": "S1", "stage_index": 1, "output_key": "out"}})
    q2 = SimpleNamespace(qa_id="q2", data={"qa_id": "q2", "chain_id": "c", "protocol": "P1",
        "context_from": ["q1"], "depends_on": ["q1"], "cot": {"stage": "S2", "stage_index": 2}})
    def image(choice, index, digest):
        return {"media_id": "choice_" + choice, "path": "private/source.png", "mime_type": "image/png",
                "role": "choice", "choice_id": choice, "sequence_index": index,
                "upload_name": "choice_" + choice + ".png", "content_digest": digest,
                "frame_index": None, "relative_timestamp_seconds": None}
    done = {"q1": {"state": {"state_key": "image", "statement": "Selected image from prior visual evidence.", "status": "available"}, "audit": {"answer_source": "model_prediction", "displayed_answer_id": "B", "status": "projected", "projection_id": "image", "projection_digest": "a" * 64},
        "item": {"model_input": {"question": "Which?", "response_type": "single_choice", "choices": {"A": "one", "B": "two"},
                                  "media": [image("A", 0, "a" * 64), image("B", 1, "b" * 64)]}}}}
    context, transmitted, _ = _conditioned_context(source=q2, selected_items={"q1": {}, "q2": {}},
                                                   source_by_qa={"q1": q1, "q2": q2}, completed_by_qa=done)
    records = context["semantic_stage_bundle"]["items"][0]["media"]
    assert [record["choice_id"] for record in records] == ["A", "B"]
    assert [record["content_digest"] for record in records] == [item["content_digest"] for item in transmitted]
    assert [record["upload_name"] for record in records] == [item["upload_name"] for item in transmitted]
    assert "private/source.png" not in str(context)
    assert context["prior_visual_bundle"]["items"][0]["selected_media_id"] == transmitted[1]["media_id"]


@pytest.mark.parametrize("protocol", ["P1", "P2", "P3", "P4"])
def test_bundle_excludes_prior_protocol_media_but_keeps_question_images(protocol):
    from types import SimpleNamespace
    from usvqa.eval.runner import _conditioned_context

    q1 = SimpleNamespace(qa_id="q1", data={
        "qa_id": "q1", "chain_id": "c", "protocol": protocol,
        "cot": {"stage": "S1" if protocol != "P4" else "W1", "stage_index": 1,
                "output_key": "out"},
    })
    q2 = SimpleNamespace(qa_id="q2", data={
        "qa_id": "q2", "chain_id": "c", "protocol": protocol,
        "context_from": ["q1"], "depends_on": ["q1"],
        "cot": {"stage": "S2" if protocol != "P4" else "W2", "stage_index": 2},
    })

    def media(media_id, role, index, digest, *, choice_id=None, mime_type="image/png"):
        suffix = ".mp4" if mime_type == "video/mp4" else ".png"
        return {
            "media_id": media_id,
            "path": "private/" + media_id + suffix,
            "mime_type": mime_type,
            "role": role,
            "choice_id": choice_id,
            "sequence_index": index,
            "upload_name": media_id + suffix,
            "content_digest": digest * 64,
            "frame_index": index,
            "relative_timestamp_seconds": None,
        }

    if protocol in {"P1", "P2"}:
        protocol_media = [media("scan", "current", 0, "1", mime_type="video/mp4")]
    else:
        protocol_media = [
            media("history", "history", 0, "1"),
            media("current", "current", 1, "2"),
        ]
    question_media = [
        media("reference", "reference", len(protocol_media), "3"),
        media("choice_a", "choice", len(protocol_media) + 1, "4", choice_id="A"),
        media("choice_b", "choice", len(protocol_media) + 2, "5", choice_id="B"),
    ]
    done = {"q1": {
        "state": {"state_key": "image", "statement": "Selected prior image.",
                  "status": "available"},
        "audit": {"answer_source": "model_prediction", "displayed_answer_id": "B",
                  "status": "projected", "projection_id": "image",
                  "projection_digest": "a" * 64},
        "item": {"model_input": {"media": protocol_media + question_media}},
    }}

    context, transmitted, _ = _conditioned_context(
        source=q2, selected_items={"q1": {}, "q2": {}},
        source_by_qa={"q1": q1, "q2": q2}, completed_by_qa=done,
    )

    assert [entry["content_digest"] for entry in transmitted] == ["3" * 64, "4" * 64, "5" * 64]
    assert all(entry["role"] == "prior_stage_evidence" for entry in transmitted)
    records = context["semantic_stage_bundle"]["items"][0]["media"]
    assert [entry["role"] for entry in records] == ["reference", "choice", "choice"]
    assert context["prior_visual_bundle"]["items"][0]["selected_media_id"] == transmitted[2]["media_id"]

    from usvqa.eval.runner import _materialize_item
    base_item = {
        "schema_version": "1.1",
        "item_id": "q2::conditioned",
        "qa_id": "q2",
        "routing": {"protocol": protocol, "stage": q2.data["cot"]["stage"], "chain_id": "c"},
        "model_input": {"media": protocol_media},
        "audit": {
            "input_condition": "causal_video",
            "reasoning_mode": "model_conditioned",
            "prompt_template_id": "test",
            "choice_permutation_id": "b" * 64,
            "conditioned_context_digest": None,
        },
    }
    prompt_template = SimpleNamespace(digest="c" * 64, render=lambda item: "rendered prompt")
    materialized = _materialize_item(base_item, context, transmitted, prompt_template)
    current_count = len(protocol_media)
    assert [entry["content_digest"] for entry in materialized["model_input"]["media"][:current_count]] == [
        entry["content_digest"] for entry in protocol_media
    ]
    assert all(
        entry["role"] == "prior_stage_evidence"
        for entry in materialized["model_input"]["media"][current_count:]
    )
    assert len(materialized["model_input"]["media"]) == current_count + 3


@pytest.mark.parametrize("language", ["en", "zh"])
@pytest.mark.parametrize("mode", ["direct", "model_conditioned", "gold_conditioned"])
def test_canonical_qa_prompt_does_not_hint_that_p2_is_truncated(language, mode):
    root = Path(__file__).resolve().parents[2]
    family = "direct" if mode == "direct" else "conditioned"
    text = (root / "configs" / "prompts" / "qa" / family / language / "prompt.txt").read_text(encoding="utf-8").lower()
    for forbidden in ("future frames", "unseen future", "video segment", "up to the current", "未来帧", "视频片段", "截至当前"):
        assert forbidden not in text


def test_legacy_report_is_blocked_without_explicit_legacy_opt_in(tmp_path):
    import subprocess
    import sys
    root = Path(__file__).resolve().parents[2]
    target = tmp_path / "should_not_exist.md"
    result = subprocess.run([sys.executable, str(root / "scripts/reporting/build_results_workbook.py"),
                             "--output", str(target)], cwd=root, text=True, capture_output=True)
    assert result.returncode != 0
    assert "legacy report" in result.stderr
    assert not target.exists()


def test_bundle_contract_matches_runtime_schema_and_p3_prompt_paths():
    import json
    from scripts.eval import run_p3_full_s_chain_batch as batch
    root = Path(__file__).resolve().parents[2]
    contract = json.loads((root / "configs/prompts/contracts/semantic_stage_bundle_v1.schema.json").read_text(encoding="utf-8"))
    runtime = json.loads((root / "configs/eval/schemas/eval_item.schema.json").read_text(encoding="utf-8"))["$defs"]["semanticStageBundle"]
    assert {key: value for key, value in contract.items() if key not in {"$id", "$schema"}} == runtime
    for prompts in batch.PROMPTS_BY_LANGUAGE.values():
        assert all(str(path).startswith("configs/prompts/") and (root / path).is_file() for path in prompts.values())


@pytest.mark.legacy_contract
@pytest.mark.parametrize("language", ["en", "zh"])
@pytest.mark.parametrize("mode", ["direct", "model_conditioned", "gold_conditioned"])
def test_p3_development_config_uses_canonical_prompt_and_matching_output_contract(language, mode):
    from types import SimpleNamespace
    from scripts.eval import run_p3_full_s_chain_batch as batch
    from usvqa.eval.config import build_run_config
    root = Path(__file__).resolve().parents[2]
    loader = SimpleNamespace(language=language, benchmark_version="1.4", qa_source_digest=lambda: "0" * 64)
    config, _, prompt = build_run_config(repo_root=root, run_id="test-p3-config",
        output_dir=root / "outputs/runs/test-p3-config-not-written", pilot_path=root / batch.PILOTS_BY_LANGUAGE[language],
        loader=loader, prompt_config_path=root / batch.PROMPTS_BY_LANGUAGE[language][mode])
    assert config["prompt"]["answer_format"] == "single_choice_id_v1"
    assert config["output_policy"]["decoding"] == "constrained_choice_v1"
    assert "p3_frame_count" not in config["input_policy"]
    assert prompt.path.is_relative_to(root / "configs/prompts")


@pytest.mark.parametrize("start,stride", [(1, 1), (0, 2)])
def test_s0_gate_rejects_noncanonical_frame_stream(start, stride):
    from types import SimpleNamespace
    from usvqa.eval.p3_streaming import P3GateCompiler
    source = SimpleNamespace(instance_id="instance", data={"trigger_policy_type": "streaming_event",
                                      "stream": {"start_frame": start, "frame_stride": stride}})
    compiler = P3GateCompiler(repo_root=Path(__file__).resolve().parents[2],
                              prompt_template=SimpleNamespace(), frame_store=SimpleNamespace())
    with pytest.raises(ValueError, match="start_frame=0 and frame_stride=1"):
        compiler.compile_step(source, frame_index=start, step_index=0)


@pytest.mark.parametrize("answer_source,display_answer,expected,status", [
    ("model_prediction", "B", "Target will appear.", "available"),
    ("model_prediction", "A", "Target will not appear.", "available"),
    ("gold_answer", "B", "Target will appear.", "available"),
    ("model_prediction", None, None, "missing_or_invalid"),
])
def test_bundle_uses_mapped_answer_not_prior_question(answer_source, display_answer, expected, status):
    from types import SimpleNamespace
    from usvqa.qa.semantic_state import project_semantic_state
    from usvqa.runtime.permutation import ChoicePermutation
    from usvqa.eval.runner import _conditioned_context
    row = {"qa_id": "q1", "chain_id": "chain", "protocol": "P1", "choices": {"A": "Yes", "B": "No"},
           "cot": {"stage": "S1", "stage_index": 1, "output_key": "target", "propagate_answer": True,
                   "state_projection": {"schema_version": "semantic_state_projection.v1", "projection_id": "target.v1",
                    "state_key": "target", "state_label": {"en": "Target", "zh": "目标"},
                    "by_choice": {"A": {"statement": {"en": "Target will appear.", "zh": "目标会出现。"}},
                                  "B": {"statement": {"en": "Target will not appear.", "zh": "目标不会出现。"}}}}}}
    perm = ChoicePermutation(permutation_id="0" * 64, source_to_display={"A": "B", "B": "A"},
                             display_to_source={"A": "B", "B": "A"}, displayed_choices={"A": "No", "B": "Yes"})
    state, audit = project_semantic_state(row=row, language="en", answer_source=answer_source,
                                           displayed_answer_id=display_answer, permutation=perm)
    prior = SimpleNamespace(qa_id="q1", data=row)
    current = SimpleNamespace(qa_id="q2", data={"qa_id": "q2", "chain_id": "chain", "protocol": "P1",
        "context_from": ["q1"], "depends_on": ["q1"], "cot": {"stage": "S2", "stage_index": 2}})
    completed = {"q1": {"state": state, "audit": audit, "prediction": {"status": "completed", "parse_status": "ok" if display_answer else "invalid_format"},
        "item": {"model_input": {"question": "UNIQUE PRIOR QUESTION", "response_type": "single_choice",
                                  "choices": perm.displayed_choices, "media": []}}}}
    context, _, _ = _conditioned_context(source=current, selected_items={"q1": {}, "q2": {}},
                                        source_by_qa={"q1": prior, "q2": current}, completed_by_qa=completed)
    bundle = context["semantic_stage_bundle"]
    item = bundle["items"][0]
    assert item["statement"] == expected and item["status"] == status
    assert bundle["answer_source"] == answer_source
    assert item["mapping_id"] == "target.v1" and len(item["mapping_digest"]) == 64
    assert not {"question", "choices", "answer_id", "answer_text"} & set(item)
    assert "UNIQUE PRIOR QUESTION" not in str(context)
    from usvqa.eval.prompts import _prior_context
    rendered = _prior_context(context, "en")
    assert "UNIQUE PRIOR QUESTION" not in rendered and "A. No" not in rendered
    assert expected in rendered if expected else "unavailable or invalid" in rendered


@pytest.mark.parametrize("statement", ["up to the current frame", "截至当前帧", "video segment", "未来画面"])
def test_p2_projection_guard_rejects_truncation_hints(statement):
    from usvqa.eval.runner import _validate_p2_projection_statement
    with pytest.raises(ValueError, match="P2 state projection"):
        _validate_p2_projection_statement(statement)


def test_formal_p2_runner_rejects_old_leaking_projection(monkeypatch):
    from types import SimpleNamespace
    from usvqa.eval import runner
    from usvqa.runtime.permutation import ChoicePermutation
    permutation = ChoicePermutation(permutation_id="0" * 64, source_to_display={"A": "A", "B": "B"},
                                    display_to_source={"A": "A", "B": "B"}, displayed_choices={"A": "Yes", "B": "No"})
    monkeypatch.setattr(runner, "build_choice_permutation", lambda *args, **kwargs: permutation)
    projection = {"schema_version": "semantic_state_projection.v1", "projection_id": "p2.v1", "state_key": "event",
                  "state_label": {"en": "Event", "zh": "事件"}, "by_choice": {
                      "A": {"statement": {"en": "Observed up to the current frame.", "zh": "截至当前帧可见。"}},
                      "B": {"statement": {"en": "Not observed.", "zh": "未见。"}}}}
    source = SimpleNamespace(qa_id="q1", data={"qa_id": "q1", "protocol": "P2", "choices": {"A": "Yes", "B": "No"},
        "cot": {"stage": "S1", "output_key": "event", "propagate_answer": True, "state_projection": projection}})
    item = {"model_input": {"choices": {"A": "Yes", "B": "No"}}, "audit": {"choice_permutation_id": "0" * 64}}
    prediction = {"status": "completed", "parse_status": "ok", "prediction": "A"}
    config = {"benchmark": {"version": "1.5"}, "prompt": {"language": "en"}, "input_policy": {
        "choice_permutation": {"enabled": True, "algorithm": "sha256_rank", "version": "1", "global_seed": "test"}}}
    with pytest.raises(ValueError, match="P2 state projection"):
        runner._project_stage_state(mode="model_conditioned", item=item, prediction=prediction, source=source, run_config=config)
