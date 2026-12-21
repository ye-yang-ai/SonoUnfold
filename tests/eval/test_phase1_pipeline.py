from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import pytest
import yaml

from usvqa.eval.audit import audit_run
from usvqa.eval.config import build_run_config, load_jsonl
from usvqa.eval.metrics import score_run
from usvqa.eval.prompts import PromptTemplate, _media_context
from usvqa.eval.runner import (
    retry_failed_direct_batch,
    run_batch,
    run_conditioned_batch,
    run_p4_direct_gated_batch,
)
from usvqa.models.base import AdapterResponse, ModelAdapter, ModelRequest
from usvqa.models.providers.mock import MockAdapter
from usvqa.runtime.benchmark_loader import BenchmarkLoader
from usvqa.runtime.input_compiler import InputCompiler
from usvqa.runtime.permutation import build_choice_permutation
from usvqa.runtime.visibility import FORBIDDEN_KEYS
from scripts.eval.score_run import _direct_p4_scoring_cohort


REPO_ROOT = Path(__file__).resolve().parents[2]
PILOT_PATH = REPO_ROOT / "configs/eval/legacy/pilots/iugc_test_smoke.yaml"
ENGLISH_PILOT_PATH = (
    REPO_ROOT
    / "configs/eval/legacy/pilots/seven_datasets_v1_4_selected_direct_constrained_en.yaml"
)
@pytest.fixture(scope="module")
def compiled_pilot() -> tuple[dict, object, list, BenchmarkLoader]:
    loader = BenchmarkLoader(REPO_ROOT)
    run_config, pilot, prompt = build_run_config(
        repo_root=REPO_ROOT,
        run_id="pytest-phase1",
        output_dir=REPO_ROOT / "outputs/runs/pytest-phase1-not-written",
        pilot_path=PILOT_PATH,
        loader=loader,
    )
    records = _pilot_records(loader, pilot)
    compiler = InputCompiler(repo_root=REPO_ROOT, run_config=run_config, prompt_template=prompt)
    return run_config, prompt, compiler.compile_records(records), loader


def test_iugc_test_pilot_compiles_complete_p1_p2_p4_chain(compiled_pilot) -> None:
    _, _, items, _ = compiled_pilot
    assert len(items) == 21
    assert {item["routing"]["protocol"] for item in items} == {"P1", "P2", "P4"}
    assert {item["routing"]["stage"] for item in items if item["routing"]["protocol"] == "P4"} == {
        "W1",
        "W2",
        "W3",
    }

    for item in items:
        _assert_no_forbidden_keys(item["model_input"])
        frames = [
            media["frame_index"]
            for media in item["model_input"]["media"]
            if media["role"] in {"history", "current"}
            and media["mime_type"].startswith("image/")
        ]
        if item["routing"]["protocol"] == "P2":
            assert [media["mime_type"] for media in item["model_input"]["media"]].count("video/mp4") == 1
            assert not frames
            assert all(
                media["frame_index"] is None
                or media["frame_index"] <= item["routing"]["query_frame"]
                for media in item["model_input"]["media"]
                if media["role"] == "reference"
            )
            assert item["model_input"]["visibility"]["source_end_known"] is False
        if item["routing"]["protocol"] == "P1":
            assert [media["mime_type"] for media in item["model_input"]["media"]].count("video/mp4") == 1
            assert not frames
        if item["routing"]["protocol"] in {"P3", "P4"}:
            assert all(media["mime_type"].startswith("image/") for media in item["model_input"]["media"])

    w3 = next(item for item in items if item["routing"]["stage"] == "W3")
    assert [
        media["frame_index"]
        for media in w3["model_input"]["media"]
        if media["role"] in {"history", "current"}
    ] == [30, 31, 32]
    choice_media = [media for media in w3["model_input"]["media"] if media["role"] == "choice"]
    assert [media["choice_id"] for media in choice_media] == ["A", "B"]
    assert [media["upload_name"] for media in choice_media] == [
        "choice_A.png",
        "choice_B.png",
    ]


def test_iugc_test_compilation_has_stable_input_digests(compiled_pilot) -> None:
    run_config, prompt, items, loader = compiled_pilot
    records = _pilot_records(loader)
    second = InputCompiler(
        repo_root=REPO_ROOT,
        run_config=run_config,
        prompt_template=prompt,
    ).compile_records(records)
    assert [item["audit"]["input_digest"] for item in second] == [
        item["audit"]["input_digest"] for item in items
    ]


def test_native_video_p2_media_context_omits_prefix_disclosure() -> None:
    item = {
        "routing": {"protocol": "P2"},
        "audit": {"input_condition": "causal_video"},
        "model_input": {
            "media": [
                {
                    "mime_type": "video/mp4",
                    "role": "current",
                    "upload_name": "video.mp4",
                    "choice_id": None,
                    "relative_timestamp_seconds": None,
                }
            ],
            "visibility": {
                "time_metadata_visible_to_model": False,
                "end_of_stream": False,
            },
        },
    }

    rendered = _media_context(item, "zh")
    assert "扫查视频" in rendered
    assert "截至当前" not in rendered
    assert "片段" not in rendered
    assert "未来" not in rendered
    assert "原始扫查尚未结束" not in rendered


def test_multi_image_model_cannot_compile_v1_4_p1_or_p2() -> None:
    loader = BenchmarkLoader(REPO_ROOT)
    run_config, pilot, prompt = build_run_config(
        repo_root=REPO_ROOT,
        run_id="pytest-multi-image-p1-rejected",
        output_dir=REPO_ROOT / "outputs/runs/pytest-multi-image-p1-rejected-not-written",
        pilot_path=PILOT_PATH,
        loader=loader,
    )
    run_config = copy.deepcopy(run_config)
    run_config["model"]["input_transport"] = "multi_image"
    records = _pilot_records(loader, pilot)
    compiler = InputCompiler(repo_root=REPO_ROOT, run_config=run_config, prompt_template=prompt)
    with pytest.raises(ValueError, match="P1 requires native_video"):
        compiler.compile_record(next(record for record in records if record.data["protocol"] == "P1"))

    run_config["model"]["input_transport"] = "native_video"
    run_config["input_policy"]["condition"] = "single_frame"
    compiler = InputCompiler(repo_root=REPO_ROOT, run_config=run_config, prompt_template=prompt)
    with pytest.raises(ValueError, match="P1 requires causal_video"):
        compiler.compile_record(next(record for record in records if record.data["protocol"] == "P1"))


@pytest.mark.legacy_contract
def test_english_choice_pilot_compiles_98_fully_english_items() -> None:
    loader = BenchmarkLoader(REPO_ROOT, language="en")
    run_config, pilot, prompt = build_run_config(
        repo_root=REPO_ROOT,
        run_id="pytest-english-pilot",
        output_dir=REPO_ROOT / "outputs/runs/pytest-english-pilot-not-written",
        pilot_path=ENGLISH_PILOT_PATH,
        loader=loader,
    )
    records = loader.select_records(
        datasets=pilot["selection"]["datasets"],
        splits=pilot["selection"]["splits"],
        protocols=pilot["selection"]["protocols"],
        stages=pilot["selection"]["stages"],
        video_ids=pilot["selection"]["video_ids"],
    )
    items = InputCompiler(
        repo_root=REPO_ROOT,
        run_config=run_config,
        prompt_template=prompt,
    ).compile_records(records)

    assert len(items) == 87
    assert run_config["prompt"]["language"] == "en"
    assert run_config["prompt"]["template_id"] == "direct_en_v3"
    cjk = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
    for item in items:
        assert not cjk.search(item["model_input"]["question"])
        assert all(not cjk.search(text) for text in item["model_input"]["choices"].values())
        assert not cjk.search(prompt.render(item))


def test_build_run_config_accepts_model_and_prompt_overrides(tmp_path: Path) -> None:
    loader = BenchmarkLoader(REPO_ROOT)
    run_config, _, _ = build_run_config(
        repo_root=REPO_ROOT,
        run_id="pytest-config-overrides",
        output_dir=REPO_ROOT / "outputs/runs/pytest-config-overrides-not-written",
        pilot_path=PILOT_PATH,
        loader=loader,
        model_config_path=Path("configs/eval/legacy/models/qwen3_vl_8b_local.yaml"),
        prompt_config_path=Path("configs/eval/legacy/prompts/gold_conditioned_zh_v1.yaml"),
    )
    assert run_config["model"]["name"] == "Qwen/Qwen3-VL-8B-Instruct"
    assert run_config["prompt"]["reasoning_mode"] == "gold_conditioned"


def test_build_run_config_accepts_llava_runtime_options() -> None:
    loader = BenchmarkLoader(REPO_ROOT)
    run_config, _, _ = build_run_config(
        repo_root=REPO_ROOT,
        run_id="pytest-llava-runtime-options",
        output_dir=REPO_ROOT / "outputs/runs/pytest-llava-runtime-options-not-written",
        pilot_path=PILOT_PATH,
        loader=loader,
        model_config_path=Path(
            "configs/eval/legacy/models/huatuogpt_vision_7b_local_chunked.yaml"
        ),
    )

    assert run_config["model"]["llava_vision_batch_size"] == 8
    assert run_config["model"]["llava_attention_implementation"] == "sdpa"


def test_constrained_run_config_freezes_output_policy_and_matching_prompt() -> None:
    loader = BenchmarkLoader(REPO_ROOT)
    run_config, _, _ = build_run_config(
        repo_root=REPO_ROOT,
        run_id="pytest-constrained-choice",
        output_dir=REPO_ROOT / "outputs/runs/pytest-constrained-choice-not-written",
        pilot_path=REPO_ROOT
        / "configs/eval/legacy/pilots/seven_datasets_v1_4_selected_direct_constrained.yaml",
        loader=loader,
    )

    assert run_config["schema_version"] == "1.1"
    assert run_config["prompt"]["answer_format"] == "single_choice_id_v1"
    assert run_config["output_policy"] == {
        "decoding": "constrained_choice_v1",
        "serialization": "single_choice_json_v1",
    }


def test_iugc_test_one_question_constrained_pilot_compiles_one_p1_s1_item() -> None:
    loader = BenchmarkLoader(REPO_ROOT)
    pilot_path = (
        REPO_ROOT
        / "configs/eval/legacy/pilots/iugc_test_one_question_constrained.yaml"
    )
    run_config, pilot, prompt = build_run_config(
        repo_root=REPO_ROOT,
        run_id="pytest-iugc-test-one-question-constrained",
        output_dir=REPO_ROOT
        / "outputs/runs/pytest-iugc-test-one-question-constrained-not-written",
        pilot_path=pilot_path,
        loader=loader,
    )
    records = _pilot_records(loader, pilot)
    items = InputCompiler(
        repo_root=REPO_ROOT,
        run_config=run_config,
        prompt_template=prompt,
    ).compile_records(records)

    assert len(items) == 1
    assert items[0]["routing"]["dataset"] == "maternal_fetal_iugc2024"
    assert items[0]["routing"]["split"] == "test"
    assert items[0]["routing"]["protocol"] == "P1"
    assert items[0]["routing"]["stage"] == "S1"


def test_p4_validity_controls_preserve_their_frozen_media_boundary(compiled_pilot) -> None:
    run_config, prompt, _, loader = compiled_pilot
    w3_record = next(
        record
        for record in _pilot_records(loader)
        if (record.data.get("cot") or {}).get("stage") == "W3"
    )
    compiled = {}
    for condition in ("text_only", "single_frame", "shuffled_frames"):
        config = copy.deepcopy(run_config)
        config["input_policy"]["condition"] = condition
        compiled[condition] = InputCompiler(
            repo_root=REPO_ROOT,
            run_config=config,
            prompt_template=prompt,
        ).compile_record(w3_record)

    assert compiled["text_only"]["model_input"]["media"] == []
    assert compiled["text_only"]["model_input"]["visibility"]["observed_until_frame"] is None
    single_frames = [
        media["frame_index"]
        for media in compiled["single_frame"]["model_input"]["media"]
        if media["role"] in {"history", "current"}
    ]
    assert single_frames == [32]
    shuffled_frames = [
        media["frame_index"]
        for media in compiled["shuffled_frames"]["model_input"]["media"]
        if media["role"] in {"history", "current"}
    ]
    assert sorted(shuffled_frames) == [30, 31, 32]
    assert shuffled_frames != [30, 31, 32]
    shuffled_temporal_media = [
        media
        for media in compiled["shuffled_frames"]["model_input"]["media"]
        if media["role"] in {"history", "current"}
    ]
    assert [media["relative_timestamp_seconds"] for media in shuffled_temporal_media] == [None, None, None]
    assert shuffled_temporal_media[-1]["role"] == "current"
    assert len({item["audit"]["input_digest"] for item in compiled.values()}) == 3


def test_mock_failures_and_missing_predictions_stay_in_metric_denominator(
    compiled_pilot, tmp_path: Path
) -> None:
    run_config, prompt, items, loader = compiled_pilot
    selected = items[:3]
    adapter = MockAdapter(
        fail_item_ids={selected[0]["item_id"]},
        invalid_item_ids={selected[1]["item_id"]},
    )
    predictions = run_batch(
        repo_root=REPO_ROOT,
        run_config=run_config,
        items=selected,
        prompt_template=prompt,
        adapter=adapter,
        predictions_path=tmp_path / "predictions.jsonl",
        failures_path=tmp_path / "failures.jsonl",
    )
    assert predictions[0]["status"] == "failed"
    assert predictions[1]["parse_status"] == "invalid_format"
    result = score_run(
        repo_root=REPO_ROOT,
        run_config=run_config,
        items=selected,
        predictions=predictions[:2],
        loader=loader,
        run_dir=tmp_path,
    )
    assert result["counts"] == {
        "selected_items": 3,
        "prediction_records": 2,
        "scored_items": 3,
        "correct_items": 0,
        "api_failures": 1,
        "parse_failures": 1,
        "missing_predictions": 1,
        "n_default_incorrect": 0,
    }
    assert result["metrics"]["accuracy"] == 0.0
    assert result["metrics"]["format_compliance_rate"] == 0.0


def test_direct_runner_resumes_only_a_valid_prediction_prefix(
    compiled_pilot, tmp_path: Path
) -> None:
    run_config, prompt, items, _ = compiled_pilot
    paths = (tmp_path / "predictions.jsonl", tmp_path / "failures.jsonl")
    initial = run_batch(
        repo_root=REPO_ROOT,
        run_config=run_config,
        items=items[:3],
        prompt_template=prompt,
        adapter=MockAdapter(),
        predictions_path=paths[0],
        failures_path=paths[1],
    )
    resumed = run_batch(
        repo_root=REPO_ROOT,
        run_config=run_config,
        items=items,
        prompt_template=prompt,
        adapter=MockAdapter(),
        predictions_path=paths[0],
        failures_path=paths[1],
        resume=True,
    )
    assert resumed[:3] == initial
    assert len(resumed) == len(items)
    assert load_jsonl(paths[0]) == resumed


def test_direct_failed_record_retry_preserves_history_and_repairs_outputs(
    compiled_pilot, tmp_path: Path
) -> None:
    run_config, prompt, items, _ = compiled_pilot
    selected = items[:3]
    paths = (tmp_path / "predictions.jsonl", tmp_path / "failures.jsonl")
    initial = run_batch(
        repo_root=REPO_ROOT,
        run_config=run_config,
        items=selected,
        prompt_template=prompt,
        adapter=MockAdapter(fail_item_ids={selected[1]["item_id"]}),
        predictions_path=paths[0],
        failures_path=paths[1],
    )
    repaired = retry_failed_direct_batch(
        repo_root=REPO_ROOT,
        run_config=run_config,
        items=selected,
        prompt_template=prompt,
        adapter=MockAdapter(),
        predictions_path=paths[0],
        failures_path=paths[1],
        failure_attempts_path=tmp_path / "failure_attempts.jsonl",
    )

    assert repaired[0] == initial[0]
    assert repaired[2] == initial[2]
    assert repaired[1]["status"] == "completed"
    assert repaired[1]["parse_status"] == "ok"
    assert load_jsonl(paths[0]) == repaired
    assert load_jsonl(paths[1]) == []
    assert load_jsonl(tmp_path / "failure_attempts.jsonl") == [initial[1]]


def test_direct_failed_record_retry_persists_each_paid_attempt(
    compiled_pilot, tmp_path: Path
) -> None:
    run_config, prompt, items, _ = compiled_pilot
    selected = items[:3]
    paths = (tmp_path / "predictions.jsonl", tmp_path / "failures.jsonl")
    initial = run_batch(
        repo_root=REPO_ROOT,
        run_config=run_config,
        items=selected,
        prompt_template=prompt,
        adapter=MockAdapter(
            fail_item_ids={selected[0]["item_id"], selected[1]["item_id"]}
        ),
        predictions_path=paths[0],
        failures_path=paths[1],
    )

    class InterruptingAdapter(ModelAdapter):
        def __init__(self) -> None:
            self.provider = str(run_config["model"]["provider"])
            self.model = str(run_config["model"]["name"])
            self.calls = 0

        def generate(self, request: ModelRequest) -> AdapterResponse:
            self.calls += 1
            if self.calls == 2:
                raise KeyboardInterrupt
            return AdapterResponse(raw_response=request.allowed_choice_ids[0])

    with pytest.raises(KeyboardInterrupt):
        retry_failed_direct_batch(
            repo_root=REPO_ROOT,
            run_config=run_config,
            items=selected,
            prompt_template=prompt,
            adapter=InterruptingAdapter(),
            predictions_path=paths[0],
            failures_path=paths[1],
            failure_attempts_path=tmp_path / "failure_attempts.jsonl",
        )

    persisted = load_jsonl(paths[0])
    assert persisted[0]["status"] == "completed"
    assert persisted[1] == initial[1]
    assert persisted[2] == initial[2]
    assert load_jsonl(paths[1]) == [initial[1]]


@pytest.mark.parametrize("mode", ["model_conditioned", "gold_conditioned"])
def test_conditioned_runner_materializes_only_completed_prior_stages(
    compiled_pilot, tmp_path: Path, mode: str
) -> None:
    direct_config, _, direct_items, loader = compiled_pilot
    prompt = PromptTemplate.load(
        f"{mode}_zh_v3",
        REPO_ROOT / "configs/eval/legacy/prompts/conditioned_zh_v3.txt",
    )
    run_config = copy.deepcopy(direct_config)
    run_config["run_id"] = f"pytest-{mode}"
    run_config["prompt"].update(
        {
            "template_id": prompt.template_id,
            "template_digest": prompt.digest,
            "reasoning_mode": mode,
        }
    )
    records = _pilot_records(loader)
    records = [record for record in records if record.data["protocol"] != "P4"]
    compiled = InputCompiler(
        repo_root=REPO_ROOT,
        run_config=run_config,
        prompt_template=prompt,
    ).compile_records(records)
    items = [item for item in compiled if item["routing"]["stage"] not in {"S1", "W1"}]
    if mode == "gold_conditioned":
        anchors = [item for item in compiled if item["routing"]["stage"] == "S1"]
        anchor_predictions = None
    else:
        downstream_chains = {item["routing"]["chain_id"] for item in items}
        anchors = [
            item for item in direct_items
            if item["routing"]["stage"] == "S1"
            and item["routing"]["chain_id"] in downstream_chains
        ]
        anchor_predictions = {
            item["item_id"]: {
                "status": "completed",
                "parse_status": "ok",
                "prediction": next(iter(item["model_input"]["choices"])),
            }
            for item in anchors
        }
    predictions, materialized = run_conditioned_batch(
        repo_root=REPO_ROOT,
        run_config=run_config,
        items=items,
        source_by_qa=loader.records_by_qa_id(run_config["selection"]["datasets"]),
        prompt_template=prompt,
        adapter=MockAdapter(),
        predictions_path=tmp_path / mode / "predictions.jsonl",
        failures_path=tmp_path / mode / "failures.jsonl",
        anchor_items=anchors,
        anchor_predictions_by_item_id=anchor_predictions,
    )
    assert len(predictions) == len(materialized) == len(items)
    assert all(item["item_id"].endswith(f"::{mode}") for item in materialized)

    p2_chain_id = next(
        item["routing"]["chain_id"]
        for item in materialized
        if item["routing"]["protocol"] == "P2"
    )
    chain = [
        item for item in materialized
        if item["routing"]["chain_id"] == p2_chain_id
    ]
    s2 = next(item for item in chain if item["routing"]["stage"] == "S2")
    assert not any(item["routing"]["stage"] in {"S1", "W1"} for item in materialized)
    context = s2["model_input"]["conditioned_context"]
    assert context["source_stage"] == "S1"
    bundle = context["semantic_stage_bundle"]
    assert bundle["schema"] == "semantic_stage_bundle.v1"
    assert bundle["stage"] == "S1"
    assert bundle["chain_id"] == p2_chain_id
    assert bundle["answer_source"] == ("model_prediction" if mode == "model_conditioned" else "gold_answer")
    assert len(bundle["items"]) == 1
    prior = bundle["items"][0]
    assert prior["status"] == "available"
    assert prior["statement"]
    assert prior["mapping_id"] and len(prior["mapping_digest"]) == 64
    assert not {"question", "choices", "answer_id", "answer_text"} & set(prior)
    assert prior["statement"] in prompt.render(s2)
    selected_visual_items = [
        visual_item
        for item in materialized
        for visual_item in (
            (item["model_input"].get("conditioned_context") or {})
            .get("prior_visual_bundle", {})
            .get("items", [])
        )
        if visual_item.get("selected_media_id") is not None
    ]
    assert selected_visual_items
    for visual_item in selected_visual_items:
        assert visual_item["selected_media_id"] in visual_item["media_ids"]
    selected_context_item = next(
        item
        for item in materialized
        if any(
            visual_item.get("selected_media_id") is not None
            for visual_item in (
                (item["model_input"].get("conditioned_context") or {})
                .get("prior_visual_bundle", {})
                .get("items", [])
            )
        )
    )
    rendered = prompt.render(selected_context_item)
    assert "最近前序阶段选中的候选图" in rendered
    assert rendered.index("当前阶段视觉输入") < rendered.index("前序阶段视觉证据")
    roles = [media["role"] for media in selected_context_item["model_input"]["media"]]
    first_prior = roles.index("prior_stage_evidence")
    assert all(role != "prior_stage_evidence" for role in roles[:first_prior])
    assert all(role == "prior_stage_evidence" for role in roles[first_prior:])


@pytest.mark.parametrize("w1_result", ["no", "parse_failure", "api_failure"])
def test_direct_p4_negative_w1_excludes_w2_w3_from_both_branches(
    compiled_pilot, tmp_path: Path, w1_result: str
) -> None:
    run_config, prompt, compiled, loader = compiled_pilot
    records = [
        record
        for record in _pilot_records(loader)
        if record.data["protocol"] == "P4"
    ]
    assert {record.data["forecast_step"] for record in records} == {"W1", "W2", "W3"}
    w1_source = next(record for record in records if record.data["forecast_step"] == "W1")
    assert w1_source.data["answer"] == "A"
    items = [item for item in compiled if item["routing"]["protocol"] == "P4"]
    w1_item = next(item for item in items if item["routing"]["stage"] == "W1")
    policy = run_config["input_policy"]["choice_permutation"]
    negative_display_answer = build_choice_permutation(
        w1_source.data,
        benchmark_version=run_config["benchmark"]["version"],
        enabled=policy["enabled"],
        algorithm=policy["algorithm"],
        version=policy["version"],
        global_seed=policy["global_seed"],
    ).displayed_answer("B")
    prediction_path = tmp_path / "p4-exit" / "predictions.jsonl"
    failure_path = tmp_path / "p4-exit" / "failures.jsonl"

    predictions, materialized = run_p4_direct_gated_batch(
        repo_root=REPO_ROOT,
        run_config=run_config,
        items=items,
        source_by_qa=loader.records_by_qa_id(run_config["selection"]["datasets"]),
        prompt_template=prompt,
        adapter=MockAdapter(
            answers_by_item_id={w1_item["item_id"]: negative_display_answer} if w1_result == "no" else {},
            invalid_item_ids={w1_item["item_id"]} if w1_result == "parse_failure" else set(),
            fail_item_ids={w1_item["item_id"]} if w1_result == "api_failure" else set(),
        ),
        predictions_path=prediction_path,
        failures_path=failure_path,
    )

    assert [item["routing"]["stage"] for item in materialized] == ["W1"]
    assert len(predictions) == 1
    assert predictions[0]["qa_id"] == w1_item["qa_id"]
    skips = load_jsonl(prediction_path.parent / "p4_gate_exclusions.jsonl")
    assert [skip["stage"] for skip in skips] == ["W2", "W3"]
    assert all(skip["status"] == "not_requested" for skip in skips)
    assert audit_run(
        repo_root=REPO_ROOT,
        run_config=run_config,
        items=materialized,
        predictions=predictions,
        metrics=None,
        loader=loader,
        prompt_template=prompt,
    ) == []
    (tmp_path / "scored").mkdir()
    scored = score_run(repo_root=REPO_ROOT, run_config=run_config, items=materialized,
                       predictions=predictions, loader=loader, run_dir=tmp_path / "scored")
    assert scored["counts"]["selected_items"] == 1
    assert scored["counts"]["n_default_incorrect"] == 0
    assert scored["counts"]["missing_predictions"] == 0

    resumed_predictions, resumed_materialized = run_p4_direct_gated_batch(
        repo_root=REPO_ROOT,
        run_config=run_config,
        items=items,
        source_by_qa=loader.records_by_qa_id(run_config["selection"]["datasets"]),
        prompt_template=prompt,
        adapter=MockAdapter(),
        predictions_path=prediction_path,
        failures_path=failure_path,
        resume=True,
    )
    assert resumed_predictions == predictions
    assert resumed_materialized == materialized


def test_direct_p4_yes_materializes_w2_w3_without_conditioned_context(
    compiled_pilot, tmp_path: Path
) -> None:
    run_config, prompt, compiled, loader = compiled_pilot
    items = [item for item in compiled if item["routing"]["protocol"] == "P4"]
    w1 = next(item for item in items if item["routing"]["stage"] == "W1")
    yes = next(
        choice_id
        for choice_id, label in w1["model_input"]["choices"].items()
        if label in {"Yes", "是", "会"}
    )
    predictions, materialized = run_p4_direct_gated_batch(
        repo_root=REPO_ROOT,
        run_config=run_config,
        items=items,
        source_by_qa=loader.records_by_qa_id(run_config["selection"]["datasets"]),
        prompt_template=prompt,
        adapter=MockAdapter(answers_by_item_id={w1["item_id"]: yes}),
        predictions_path=tmp_path / "p4-yes" / "predictions.jsonl",
        failures_path=tmp_path / "p4-yes" / "failures.jsonl",
    )
    assert [item["routing"]["stage"] for item in materialized] == ["W1", "W2", "W3"]
    assert len(predictions) == 3
    assert all(item["model_input"]["conditioned_context"] is None for item in materialized)
    assert load_jsonl(tmp_path / "p4-yes" / "p4_gate_exclusions.jsonl") == []


def test_direct_p4_w1_barrier_stops_and_resumes_without_repeating_gate(
    compiled_pilot, tmp_path: Path
) -> None:
    run_config, prompt, compiled, loader = compiled_pilot
    items = [item for item in compiled if item["routing"]["protocol"] == "P4"]
    w1 = next(item for item in items if item["routing"]["stage"] == "W1")
    yes = next(
        choice_id
        for choice_id, label in w1["model_input"]["choices"].items()
        if label in {"Yes", "是", "会"}
    )
    prediction_path = tmp_path / "p4-w1-barrier" / "predictions.jsonl"
    failure_path = tmp_path / "p4-w1-barrier" / "failures.jsonl"
    source_by_qa = loader.records_by_qa_id(run_config["selection"]["datasets"])

    predictions, materialized = run_p4_direct_gated_batch(
        repo_root=REPO_ROOT,
        run_config=run_config,
        items=items,
        source_by_qa=source_by_qa,
        prompt_template=prompt,
        adapter=MockAdapter(answers_by_item_id={w1["item_id"]: yes}),
        predictions_path=prediction_path,
        failures_path=failure_path,
        stop_after_w1=True,
    )
    assert [item["routing"]["stage"] for item in materialized] == ["W1"]
    assert len(predictions) == 1

    resumed_predictions, resumed_materialized = run_p4_direct_gated_batch(
        repo_root=REPO_ROOT,
        run_config=run_config,
        items=items,
        source_by_qa=source_by_qa,
        prompt_template=prompt,
        adapter=MockAdapter(),
        predictions_path=prediction_path,
        failures_path=failure_path,
        resume=True,
    )
    assert [item["routing"]["stage"] for item in resumed_materialized] == [
        "W1", "W2", "W3"
    ]
    assert len(resumed_predictions) == 3


def test_direct_p4_w1_only_scoring_defers_yes_chain_downstream(
    compiled_pilot, tmp_path: Path
) -> None:
    run_config, prompt, compiled, loader = compiled_pilot
    items = [item for item in compiled if item["routing"]["protocol"] == "P4"]
    w1 = next(item for item in items if item["routing"]["stage"] == "W1")
    yes = next(choice for choice, label in w1["model_input"]["choices"].items() if label in {"Yes", "是", "会"})
    predictions, _ = run_p4_direct_gated_batch(
        repo_root=REPO_ROOT, run_config=run_config, items=items,
        source_by_qa=loader.records_by_qa_id(run_config["selection"]["datasets"]),
        prompt_template=prompt, adapter=MockAdapter(answers_by_item_id={w1["item_id"]: yes}),
        predictions_path=tmp_path / "p4-w1-score" / "predictions.jsonl",
        failures_path=tmp_path / "p4-w1-score" / "failures.jsonl", stop_after_w1=True,
    )
    selected, scored, exclusions = _direct_p4_scoring_cohort(items, predictions, w1_only=True)
    assert [item["routing"]["stage"] for item in selected] == ["W1"]
    assert len(scored) == 1
    assert [row["reason"] for row in exclusions] == ["w1_only_deferred"] * 2


def test_existing_direct_p4_predictions_can_be_rescored_without_rerun(
    compiled_pilot, tmp_path: Path
) -> None:
    run_config, prompt, compiled, _ = compiled_pilot
    items = [item for item in compiled if item["routing"]["protocol"] == "P4"]
    w1 = next(item for item in items if item["routing"]["stage"] == "W1")
    no = next(
        choice_id
        for choice_id, label in w1["model_input"]["choices"].items()
        if label in {"No", "否", "不会"}
    )
    predictions = run_batch(
        repo_root=REPO_ROOT,
        run_config=run_config,
        items=items,
        prompt_template=prompt,
        adapter=MockAdapter(answers_by_item_id={w1["item_id"]: no}),
        predictions_path=tmp_path / "legacy-p4" / "predictions.jsonl",
        failures_path=tmp_path / "legacy-p4" / "failures.jsonl",
    )
    selected, scoring_predictions, exclusions = _direct_p4_scoring_cohort(
        items, predictions
    )
    assert [item["routing"]["stage"] for item in selected] == ["W1"]
    assert [row["qa_id"] for row in scoring_predictions] == [w1["qa_id"]]
    assert [row["stage"] for row in exclusions] == ["W2", "W3"]
    assert all(
        row["status"] == "previously_requested_excluded_from_scoring"
        for row in exclusions
    )


def test_conditioned_runner_rebuilds_chain_state_when_resuming(
    compiled_pilot, tmp_path: Path
) -> None:
    direct_config, _, direct_items, loader = compiled_pilot
    mode = "model_conditioned"
    prompt = PromptTemplate.load(
        f"{mode}_zh_v1",
        REPO_ROOT / "configs/eval/legacy/prompts/conditioned_zh_v1.txt",
    )
    run_config = copy.deepcopy(direct_config)
    run_config["run_id"] = "pytest-conditioned-resume"
    run_config["prompt"].update(
        {
            "template_id": prompt.template_id,
            "template_digest": prompt.digest,
            "reasoning_mode": mode,
        }
    )
    records = [record for record in _pilot_records(loader) if record.data["protocol"] != "P4"]
    compiled = InputCompiler(
        repo_root=REPO_ROOT,
        run_config=run_config,
        prompt_template=prompt,
    ).compile_records(records)
    items = [item for item in compiled if item["routing"]["stage"] != "S1"]
    chains = {item["routing"]["chain_id"] for item in items}
    anchors = [
        item for item in direct_items
        if item["routing"]["stage"] == "S1" and item["routing"]["chain_id"] in chains
    ]
    anchor_predictions = {
        item["item_id"]: {
            "status": "completed", "parse_status": "ok",
            "prediction": next(iter(item["model_input"]["choices"])),
        }
        for item in anchors
    }
    prediction_path = tmp_path / "conditioned" / "predictions.jsonl"
    failure_path = tmp_path / "conditioned" / "failures.jsonl"
    original_predictions, original_materialized = run_conditioned_batch(
        repo_root=REPO_ROOT,
        run_config=run_config,
        items=items,
        source_by_qa=loader.records_by_qa_id(run_config["selection"]["datasets"]),
        prompt_template=prompt,
        adapter=MockAdapter(),
        predictions_path=prediction_path,
        failures_path=failure_path,
        anchor_items=anchors,
        anchor_predictions_by_item_id=anchor_predictions,
    )
    prefix = original_predictions[:3]
    prediction_path.write_text(
        "".join(
            f"{json.dumps(row, ensure_ascii=False, separators=(',', ':'))}\n"
            for row in prefix
        ),
        encoding="utf-8",
    )
    failure_path.write_text("", encoding="utf-8")

    resumed, materialized = run_conditioned_batch(
        repo_root=REPO_ROOT,
        run_config=run_config,
        items=items,
        source_by_qa=loader.records_by_qa_id(run_config["selection"]["datasets"]),
        prompt_template=prompt,
        adapter=MockAdapter(),
        predictions_path=prediction_path,
        failures_path=failure_path,
        anchor_items=anchors,
        anchor_predictions_by_item_id=anchor_predictions,
        resume=True,
    )
    assert resumed[:3] == prefix
    assert len(resumed) == len(items)
    assert materialized == original_materialized


def _assert_no_forbidden_keys(value) -> None:
    if isinstance(value, dict):
        assert FORBIDDEN_KEYS.isdisjoint(value)
        for child in value.values():
            _assert_no_forbidden_keys(child)
    elif isinstance(value, list):
        for child in value:
            _assert_no_forbidden_keys(child)


def _pilot_records(loader: BenchmarkLoader, pilot: dict | None = None):
    pilot = pilot or yaml.safe_load(PILOT_PATH.read_text(encoding="utf-8"))
    selection = pilot["selection"]
    return loader.select_records(
        datasets=selection["datasets"],
        splits=selection["splits"],
        protocols=selection["protocols"],
        stages=selection["stages"],
        video_ids=selection["video_ids"],
        max_videos=selection["max_videos"],
    )


def test_p4_model_conditioned_w2_error_does_not_stop_w3(compiled_pilot, tmp_path: Path) -> None:
    direct_config, _, direct_items, loader = compiled_pilot
    prompt = PromptTemplate.load("model_conditioned_zh_v3", REPO_ROOT / "configs/eval/legacy/prompts/conditioned_zh_v3.txt")
    run_config = copy.deepcopy(direct_config)
    run_config["run_id"] = "pytest-p4-w2-incorrect"
    run_config["prompt"].update({"template_id": prompt.template_id, "template_digest": prompt.digest,
                                 "reasoning_mode": "model_conditioned"})
    records = [r for r in _pilot_records(loader) if r.data["protocol"] == "P4"]
    compiled = InputCompiler(repo_root=REPO_ROOT, run_config=run_config, prompt_template=prompt).compile_records(records)
    items = [item for item in compiled if item["routing"]["stage"] in {"W2", "W3"}]
    w1 = next(i for i in direct_items if i["routing"]["protocol"] == "P4" and i["routing"]["stage"] == "W1")
    w2 = next(i for i in items if i["routing"]["stage"] == "W2")
    yes = next(k for k, v in w1["model_input"]["choices"].items() if v in {"会", "是", "Yes"})
    source_w2 = next(r for r in records if r.data["forecast_step"] == "W2")
    policy = run_config["input_policy"]["choice_permutation"]
    permutation = build_choice_permutation(source_w2.data, benchmark_version=run_config["benchmark"]["version"],
        enabled=policy["enabled"], algorithm=policy["algorithm"], version=policy["version"], global_seed=policy["global_seed"])
    gold = permutation.displayed_answer(source_w2.data["answer"])
    wrong = next(choice for choice in w2["model_input"]["choices"] if choice != gold)
    predictions, materialized = run_conditioned_batch(repo_root=REPO_ROOT, run_config=run_config, items=items,
        source_by_qa=loader.records_by_qa_id(run_config["selection"]["datasets"]), prompt_template=prompt,
        adapter=MockAdapter(answers_by_item_id={w2["item_id"]: wrong}),
        predictions_path=tmp_path / "predictions.jsonl", failures_path=tmp_path / "failures.jsonl",
        anchor_items=[w1],
        anchor_predictions_by_item_id={w1["item_id"]: {
            "status": "completed", "parse_status": "ok", "prediction": yes,
        }})
    assert len(predictions) == 2
    assert all(prediction["qa_id"] != w1["qa_id"] for prediction in predictions)
    assert next(p for p in predictions if p["item_id"] == w2["item_id"])["prediction"] == wrong
    w3 = next(i for i in materialized if i["routing"]["stage"] == "W3")
    assert w3["model_input"]["conditioned_context"]["source_stage"] == "W2"
