from __future__ import annotations

import json
import importlib.util
from pathlib import Path

import pytest

from usvqa.eval.config import build_run_config, load_p3_gate_prompt
from usvqa.eval.metrics import _primary_scoring_entries, score_runtime_run
from usvqa.eval.p3_streaming import (
    P3GateCompiler,
    _canonical_gate_response,
    _gate_choice_ids,
    gate_item_id,
    run_p3_gate,
)
from usvqa.eval.parsing import parse_gate_answer
from usvqa.eval.p3_metrics import score_p3_gate_result, summarize_p3_gate_metrics
from usvqa.eval.prompts import P3GatePromptTemplate
from usvqa.eval.runner import run_batch, run_conditioned_batch
from usvqa.datasets.maternal_fetal_iugc2024.p3_runtime import (
    DEFAULT_GATE_PROMPT_CONFIG,
    PROMPT_CONFIG_BY_LANGUAGE,
    PROMPT_CONFIG_BY_MODE,
    build_iugc_p3_runtime_sources,
    materialize_iugc_p3_s_chain,
    select_iugc_p3_instance,
)
from usvqa.models.base import AdapterError
from usvqa.models.providers.mock import MockAdapter
from usvqa.runtime.benchmark_loader import BenchmarkLoader
from usvqa.runtime.input_compiler import InputCompiler
from usvqa.runtime.p3_loader import P3BenchmarkLoader


def test_formal_p3_primary_scoring_excludes_wrong_trigger_chains() -> None:
    entries = [
        {"qa_id": "exact", "p3_gate_outcome": "exact_onset"},
        {"qa_id": "delay", "p3_gate_outcome": "detected_with_delay"},
        {"qa_id": "early", "p3_gate_outcome": "early_false_trigger"},
        {"qa_id": "late", "p3_gate_outcome": "late_outside_window"},
    ]
    config = {
        "schema_version": "2.0",
        "selection": {"protocols": ["P3"]},
        "benchmark": {"dynamic_qa_source": "runtime.jsonl"},
    }

    assert [
        entry["qa_id"] for entry in _primary_scoring_entries(entries, config)
    ] == ["exact", "delay"]


REPO_ROOT = Path(__file__).resolve().parents[2]
THYROID_VIDEO = "thyroid_cine_clip__annot_142"
IUGC_VIDEO = "maternal_fetal_iugc2024__val__test_34_35"
IUGC_P3_PILOT = REPO_ROOT / "configs/eval/legacy/pilots/iugc_p3_s_chain_qwen2_5_vl_7b.yaml"


def test_english_p3_direct_uses_v3_prompt() -> None:
    assert PROMPT_CONFIG_BY_LANGUAGE["en"]["direct"] == Path(
        "configs/eval/legacy/prompts/direct_en_v3.yaml"
    )


def _load_p3_aggregate_module():
    path = REPO_ROOT / "scripts/eval/aggregate_p3_gate.py"
    spec = importlib.util.spec_from_file_location("aggregate_p3_gate", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def p3_loader() -> P3BenchmarkLoader:
    return P3BenchmarkLoader(REPO_ROOT)


@pytest.fixture(scope="module")
def gate_prompt() -> P3GatePromptTemplate:
    return load_p3_gate_prompt(REPO_ROOT)


def _thyroid_source(loader: P3BenchmarkLoader):
    return loader.select_instances(
        datasets=["thyroid_cine_clip"],
        splits=["train"],
        video_ids=[THYROID_VIDEO],
    )[0]


def _paths(root: Path) -> dict[str, Path]:
    return {
        "inputs_path": root / "gate_inputs.jsonl",
        "trace_path": root / "gate_trace.jsonl",
        "results_path": root / "gate_results.jsonl",
        "failures_path": root / "gate_failures.jsonl",
    }


def test_p3_loader_exposes_all_streaming_instances(p3_loader: P3BenchmarkLoader) -> None:
    streaming = p3_loader.select_instances(
        datasets=["busv_breastvid"],
        splits=["train", "test"],
    )
    all_instances = p3_loader.select_instances(
        datasets=["busv_breastvid"],
        splits=["train", "test"],
        streaming_only=False,
    )
    assert len(streaming) == 182
    assert len(all_instances) == 182
    assert all(row.data["trigger_policy_type"] == "streaming_event" for row in streaming)
    assert len(p3_loader.source_digest()) == 64


def test_iugc_runtime_selects_shortest_test_stream_deterministically(
    p3_loader: P3BenchmarkLoader,
) -> None:
    source = select_iugc_p3_instance(p3_loader)
    assert source.video_id == "maternal_fetal_iugc2024__test__202012132137152159400i1"
    assert source.split == "test"
    assert source.data["stream"]["evaluator_end_frame"] == 19

    explicit = select_iugc_p3_instance(
        p3_loader,
        video_id="maternal_fetal_iugc2024__val__test_36_35",
    )
    assert explicit.video_id == "maternal_fetal_iugc2024__val__test_36_35"


def test_iugc_p3_gate_v2_defines_current_standard_plane_task(
    p3_loader: P3BenchmarkLoader,
) -> None:
    source = p3_loader.select_instances(
        datasets=["maternal_fetal_iugc2024"],
        splits=["test"],
        video_ids=[IUGC_VIDEO],
    )[0]
    prompt = load_p3_gate_prompt(REPO_ROOT, DEFAULT_GATE_PROMPT_CONFIG)
    item = P3GateCompiler(repo_root=REPO_ROOT, prompt_template=prompt).compile_step(
        source,
        frame_index=9,
        step_index=9,
    )
    rendered = prompt.render(item)

    assert prompt.template_id == "p3_gate_iugc_zh_v2"
    assert "经会阴产程超声" in rendered
    assert "只判断最后一张当前帧本身" in rendered
    assert "HSD/AOP" in rendered
    assert "SP_index" not in rendered


@pytest.mark.legacy_contract
def test_iugc_p3_english_gate_uses_english_instance_and_runtime_context() -> None:
    loader = P3BenchmarkLoader(REPO_ROOT, language="en")
    source = loader.select_instances(
        datasets=["maternal_fetal_iugc2024"],
        splits=["test"],
        video_ids=[IUGC_VIDEO],
    )[0]
    prompt = load_p3_gate_prompt(
        REPO_ROOT,
        Path("configs/eval/legacy/prompts/p3_gate_iugc_en_v2.yaml"),
    )
    item = P3GateCompiler(repo_root=REPO_ROOT, prompt_template=prompt).compile_step(
        source,
        frame_index=9,
        step_index=9,
    )
    rendered = prompt.render(item)

    assert loader.language == prompt.language == "en"
    assert source.source_path.name == "p3_instances.en.jsonl"
    assert "transperineal intrapartum ultrasound" in rendered
    assert "last image is the current latest frame" in rendered
    assert "Judge only the latest current frame itself" in rendered
    assert not any("\u4e00" <= character <= "\u9fff" for character in rendered)


@pytest.mark.legacy_contract
def test_iugc_p3_materialization_keeps_all_gold_at_the_track_query_frame(
    p3_loader: P3BenchmarkLoader,
    tmp_path: Path,
) -> None:
    source = p3_loader.select_instances(
        datasets=["maternal_fetal_iugc2024"],
        splits=["test"],
        video_ids=[IUGC_VIDEO],
    )[0]
    before_onset = materialize_iugc_p3_s_chain(
        repo_root=REPO_ROOT,
        source=source,
        execution_track="model_triggered",
        query_frame=8,
        assets_root=tmp_path / "assets",
    )
    onset = materialize_iugc_p3_s_chain(
        repo_root=REPO_ROOT,
        source=source,
        execution_track="model_triggered",
        query_frame=9,
        assets_root=tmp_path / "assets",
    )
    annotated = materialize_iugc_p3_s_chain(
        repo_root=REPO_ROOT,
        source=source,
        execution_track="model_triggered",
        query_frame=35,
        assets_root=tmp_path / "assets",
    )

    assert len(before_onset["records"]) == len(onset["records"]) == 4
    assert len(annotated["records"]) == 7
    assert {row["query"]["frame"] for row in onset["records"]} == {9}
    assert {row["execution_track"] for row in onset["records"]} == {"model_triggered"}
    assert {row["template_id"] for row in onset["records"]} == {
        "p3_s1_context",
        "p3_s2_plane_status",
        "p3_s3_plane_transition",
        "p3_s5_action",
    }
    assert all(
        "current_frame_has_no" in item["reason"]
        for item in onset["report"]["skipped"]
    )
    with pytest.raises(ValueError, match="only model-triggered"):
        materialize_iugc_p3_s_chain(
            repo_root=REPO_ROOT,
            source=source,
            execution_track="gold_triggered",
            query_frame=8,
            assets_root=tmp_path / "assets",
        )


@pytest.mark.legacy_contract
@pytest.mark.parametrize("mode", ["direct", "model_conditioned", "gold_conditioned"])
def test_iugc_p3_dynamic_chain_uses_existing_reasoning_modes(
    p3_loader: P3BenchmarkLoader,
    tmp_path: Path,
    mode: str,
) -> None:
    source = p3_loader.select_instances(
        datasets=["maternal_fetal_iugc2024"],
        splits=["test"],
        video_ids=[IUGC_VIDEO],
    )[0]
    materialized = materialize_iugc_p3_s_chain(
        repo_root=REPO_ROOT,
        source=source,
        execution_track="model_triggered",
        query_frame=9,
        assets_root=tmp_path / "assets",
    )
    source_records = build_iugc_p3_runtime_sources(
        source=source,
        source_path=tmp_path / "runtime_qa.jsonl",
        rows=materialized["records"],
    )
    loader = BenchmarkLoader(REPO_ROOT)
    run_config, _, prompt = build_run_config(
        repo_root=REPO_ROOT,
        run_id=f"pytest-iugc-p3-{mode}",
        output_dir=REPO_ROOT / f"outputs/runs/pytest-iugc-p3-{mode}-not-written",
        pilot_path=IUGC_P3_PILOT,
        loader=loader,
        model_config_path=Path("configs/eval/legacy/models/mock.yaml"),
        prompt_config_path=PROMPT_CONFIG_BY_MODE[mode],
    )
    compiler = InputCompiler(
        repo_root=REPO_ROOT,
        run_config=run_config,
        prompt_template=prompt,
    )
    compiled_items = compiler.compile_records(source_records)
    items = (
        compiled_items
        if mode == "direct"
        else [item for item in compiled_items if item["routing"]["stage"] != "S1"]
    )
    assert len(compiled_items) == 4
    assert all(item["routing"]["query_frame"] == 9 for item in items)
    assert all(
        max(
            media["frame_index"]
            for media in item["model_input"]["media"]
            if media["role"] in {"history", "current"}
        )
        == 9
        for item in items
    )

    adapter = MockAdapter(model="mock-first-choice")
    if mode == "direct":
        predictions = run_batch(
            repo_root=REPO_ROOT,
            run_config=run_config,
            items=items,
            prompt_template=prompt,
            adapter=adapter,
            predictions_path=tmp_path / "predictions.jsonl",
            failures_path=tmp_path / "failures.jsonl",
        )
        actual_items = items
    else:
        if mode == "model_conditioned":
            direct_config, _, direct_prompt = build_run_config(
                repo_root=REPO_ROOT,
                run_id="pytest-iugc-p3-direct-anchor",
                output_dir=REPO_ROOT / "outputs/runs/pytest-iugc-p3-direct-anchor-not-written",
                pilot_path=IUGC_P3_PILOT,
                loader=loader,
                model_config_path=Path("configs/eval/legacy/models/mock.yaml"),
                prompt_config_path=PROMPT_CONFIG_BY_MODE["direct"],
            )
            direct_compiled = InputCompiler(
                repo_root=REPO_ROOT,
                run_config=direct_config,
                prompt_template=direct_prompt,
            ).compile_records(source_records)
            anchor_items = [
                item for item in direct_compiled if item["routing"]["stage"] == "S1"
            ]
            anchor_predictions = {
                item["item_id"]: {
                    "status": "completed",
                    "parse_status": "ok",
                    "prediction": next(iter(item["model_input"]["choices"])),
                }
                for item in anchor_items
            }
        else:
            anchor_items = [
                item for item in compiled_items if item["routing"]["stage"] == "S1"
            ]
            anchor_predictions = None
        predictions, actual_items = run_conditioned_batch(
            repo_root=REPO_ROOT,
            run_config=run_config,
            items=items,
            source_by_qa={record.qa_id: record for record in source_records},
            prompt_template=prompt,
            adapter=adapter,
            predictions_path=tmp_path / "predictions.jsonl",
            failures_path=tmp_path / "failures.jsonl",
            anchor_items=anchor_items,
            anchor_predictions_by_item_id=anchor_predictions,
        )
    assert len(predictions) == (4 if mode == "direct" else 3)
    assert all(prediction["parse_status"] == "ok" for prediction in predictions)
    metrics_dir = tmp_path / "metrics"
    metrics_dir.mkdir()
    metrics = score_runtime_run(
        repo_root=REPO_ROOT,
        run_config=run_config,
        items=actual_items,
        predictions=predictions,
        source_by_qa={record.qa_id: record for record in source_records},
        run_dir=metrics_dir,
    )
    assert metrics["counts"]["selected_items"] == (4 if mode == "direct" else 3)
    s5 = next(item for item in actual_items if item["routing"]["stage"] == "S5")
    if mode == "direct":
        assert s5["model_input"]["conditioned_context"] is None
    else:
        context = s5["model_input"]["conditioned_context"]
        assert context["source_stage"] == "S3"
        assert context["semantic_stage_bundle"]["stage"] == "S3"


def test_gate_compiler_emits_gold_free_full_prefix(
    p3_loader: P3BenchmarkLoader,
    gate_prompt: P3GatePromptTemplate,
) -> None:
    source = _thyroid_source(p3_loader)
    compiler = P3GateCompiler(repo_root=REPO_ROOT, prompt_template=gate_prompt)
    item = compiler.compile_step(source, frame_index=2, step_index=2)

    assert [media["frame_index"] for media in item["model_input"]["media"]] == [0, 1, 2]
    assert [media["role"] for media in item["model_input"]["media"]] == [
        "history",
        "history",
        "current",
    ]
    assert item["model_input"]["visibility"] == {
        "end_of_stream": False,
        "source_end_known": False,
        "observed_until_frame": 2,
        "time_metadata_visible_to_model": False,
    }
    serialized = json.dumps(item["model_input"])
    for forbidden in (
        "gold_event",
        "confirmation_frame",
        "event_start_frame",
        "event_end_frame",
        "evaluator_end_frame",
        "supporting_evidence_ids",
    ):
        assert forbidden not in serialized
    assert "未提供任何未来帧或结束信号" in gate_prompt.render(item)


def test_mock_gate_runner_stops_at_first_yes(
    p3_loader: P3BenchmarkLoader,
    gate_prompt: P3GatePromptTemplate,
    tmp_path: Path,
) -> None:
    source = _thyroid_source(p3_loader)
    trigger_frame = 2

    class CapturingMockAdapter(MockAdapter):
        def __init__(self) -> None:
            super().__init__(
                model="mock-gate",
                answers_by_item_id={gate_item_id(source.instance_id, trigger_frame): "Yes"},
            )
            self.requests = []

        def generate(self, request):
            self.requests.append(request)
            return super().generate(request)

    adapter = CapturingMockAdapter()
    results, traces = run_p3_gate(
        repo_root=REPO_ROOT,
        run_id="pytest-p3-first-yes",
        instances=[source],
        prompt_template=gate_prompt,
        adapter=adapter,
        **_paths(tmp_path),
    )

    assert [trace["prediction"] for trace in traces] == ["No", "No", "Yes"]
    assert results[0]["predicted_trigger_frame"] == trigger_frame
    assert results[0]["stop_reason"] == "first_positive"
    assert results[0]["trace_count"] == 3
    assert all(
        request.decoding_policy == "constrained_choice_v1"
        for request in adapter.requests
    )
    assert len((tmp_path / "gate_inputs.jsonl").read_text(encoding="utf-8").splitlines()) == 3
    assert (tmp_path / "gate_failures.jsonl").read_text(encoding="utf-8") == ""


def test_mock_gate_runner_resumes_valid_partial_prefix_with_dangling_input(
    p3_loader: P3BenchmarkLoader,
    gate_prompt: P3GatePromptTemplate,
    tmp_path: Path,
) -> None:
    source = _thyroid_source(p3_loader)
    trigger_frame = 2
    paths = _paths(tmp_path)
    run_id = "pytest-p3-resume-prefix"
    run_p3_gate(
        repo_root=REPO_ROOT,
        run_id=run_id,
        instances=[source],
        prompt_template=gate_prompt,
        adapter=MockAdapter(
            model="mock-gate",
            answers_by_item_id={gate_item_id(source.instance_id, trigger_frame): "Yes"},
        ),
        **paths,
    )
    inputs = paths["inputs_path"].read_text(encoding="utf-8").splitlines()
    traces = paths["trace_path"].read_text(encoding="utf-8").splitlines()
    paths["inputs_path"].write_text("\n".join(inputs[:3]) + "\n", encoding="utf-8")
    paths["trace_path"].write_text("\n".join(traces[:2]) + "\n", encoding="utf-8")
    paths["results_path"].write_text("", encoding="utf-8")
    paths["failures_path"].write_text("", encoding="utf-8")

    class CapturingMockAdapter(MockAdapter):
        def __init__(self) -> None:
            super().__init__(
                model="mock-gate",
                answers_by_item_id={gate_item_id(source.instance_id, trigger_frame): "Yes"},
            )
            self.requests = []

        def generate(self, request):
            self.requests.append(request)
            return super().generate(request)

    adapter = CapturingMockAdapter()
    results, resumed_traces = run_p3_gate(
        repo_root=REPO_ROOT,
        run_id=run_id,
        instances=[source],
        prompt_template=gate_prompt,
        adapter=adapter,
        resume=True,
        **paths,
    )

    assert [request.item_id for request in adapter.requests] == [
        gate_item_id(source.instance_id, trigger_frame)
    ]
    assert len(resumed_traces) == 3
    assert results[0]["predicted_trigger_frame"] == trigger_frame
    assert results[0]["trace_count"] == 3
    assert len(paths["inputs_path"].read_text(encoding="utf-8").splitlines()) == 3
    assert len(paths["trace_path"].read_text(encoding="utf-8").splitlines()) == 3


def test_mock_gate_runner_retries_terminal_adapter_error_on_resume(
    p3_loader: P3BenchmarkLoader,
    gate_prompt: P3GatePromptTemplate,
    tmp_path: Path,
) -> None:
    source = _thyroid_source(p3_loader)
    first_item = gate_item_id(source.instance_id, 0)
    paths = _paths(tmp_path)
    run_id = "pytest-p3-resume-adapter-error"
    failed_results, failed_traces = run_p3_gate(
        repo_root=REPO_ROOT,
        run_id=run_id,
        instances=[source],
        prompt_template=gate_prompt,
        adapter=MockAdapter(model="mock-gate", fail_item_ids={first_item}),
        **paths,
    )
    assert failed_results[0]["status"] == "failed"
    assert failed_traces[0]["status"] == "failed"

    results, traces = run_p3_gate(
        repo_root=REPO_ROOT,
        run_id=run_id,
        instances=[source],
        prompt_template=gate_prompt,
        adapter=MockAdapter(
            model="mock-gate", answers_by_item_id={first_item: "Yes"}
        ),
        resume=True,
        **paths,
    )

    assert len(traces) == 1
    assert traces[0]["status"] == "completed"
    assert results[0]["predicted_trigger_frame"] == 0
    assert paths["failures_path"].read_text(encoding="utf-8") == ""


def test_gate_runner_retries_transient_error_with_backoff(
    p3_loader: P3BenchmarkLoader,
    gate_prompt: P3GatePromptTemplate,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _thyroid_source(p3_loader)
    first_item = gate_item_id(source.instance_id, 0)
    sleeps: list[int] = []
    monkeypatch.setattr(
        "usvqa.eval.p3_streaming.time.sleep", lambda seconds: sleeps.append(seconds)
    )

    class FlakyAdapter(MockAdapter):
        def __init__(self) -> None:
            super().__init__(model="mock-gate", answers_by_item_id={first_item: "Yes"})
            self.calls = 0

        def generate(self, request):
            self.calls += 1
            if self.calls == 1:
                raise AdapterError("connection reset", code="network_error", retryable=True)
            return super().generate(request)

    adapter = FlakyAdapter()
    results, traces = run_p3_gate(
        repo_root=REPO_ROOT,
        run_id="pytest-p3-inline-retry",
        instances=[source],
        prompt_template=gate_prompt,
        adapter=adapter,
        max_retries=2,
        **_paths(tmp_path),
    )

    assert adapter.calls == 2
    assert sleeps == [1]
    assert results[0]["status"] == "completed"
    assert traces[0]["retry_count"] == 1
    assert (tmp_path / "gate_failures.jsonl").read_text(encoding="utf-8") == ""


@pytest.mark.parametrize(
    ("predicted", "expected_outcome", "exact", "window", "delay"),
    [
        (9, "exact_onset", True, True, 0),
        (19, "detected_with_delay", False, True, 10),
        (8, "early_false_trigger", False, False, None),
        (None, "missed_event", False, False, None),
    ],
)
def test_p3_gate_metrics_distinguish_onset_window_and_miss(
    p3_loader: P3BenchmarkLoader,
    predicted: int | None,
    expected_outcome: str,
    exact: bool,
    window: bool,
    delay: int | None,
) -> None:
    source = p3_loader.select_instances(
        datasets=["maternal_fetal_iugc2024"],
        splits=["test"],
        video_ids=[IUGC_VIDEO],
    )[0]
    metric = score_p3_gate_result(
        repo_root=REPO_ROOT,
        instance=source.data,
        result={
            "run_id": "pytest-p3-metric",
            "p3_instance_id": source.instance_id,
            "dataset": source.dataset,
            "video_id": source.video_id,
            "status": "completed",
            "predicted_trigger_frame": predicted,
        },
    )

    assert metric["outcome"] == expected_outcome
    assert metric["exact_onset_hit"] is exact
    assert metric["event_window_hit"] is window
    assert metric["detection_delay_frames"] == delay


def test_p3_gate_metric_summary_keeps_exact_window_and_miss_separate(
    p3_loader: P3BenchmarkLoader,
) -> None:
    source = p3_loader.select_instances(
        datasets=["maternal_fetal_iugc2024"],
        splits=["test"],
        video_ids=[IUGC_VIDEO],
    )[0]
    metrics = []
    for index, predicted in enumerate((9, 19, None), 1):
        metric = score_p3_gate_result(
            repo_root=REPO_ROOT,
            instance=source.data,
            result={
                "run_id": f"pytest-p3-summary-{index}",
                "p3_instance_id": source.instance_id,
                "dataset": source.dataset,
                "video_id": source.video_id,
                "status": "completed",
                "predicted_trigger_frame": predicted,
            },
        )
        metric["p3_instance_id"] = f"{source.instance_id}-{index}"
        metric["video_id"] = f"{source.video_id}-{index}"
        metrics.append(metric)

    summary = summarize_p3_gate_metrics(
        repo_root=REPO_ROOT,
        run_group_id="pytest-p3-summary",
        identity={
            "benchmark_version": "1.4",
            "language": "zh",
            "p3_instance_source_digest": "1" * 64,
            "trigger_policy_id": "p3.iugc.standard_plane_onset",
            "event_type": "standard_plane_onset",
            "provider": "mock",
            "model": "mock-p3-gate",
            "model_config_digest": "2" * 64,
            "prompt_template_id": "p3_gate_iugc_zh_v2",
            "prompt_template_digest": "3" * 64,
        },
        metrics=metrics,
        resources={
            "gate_request_count": 3,
            "completed_request_count": 3,
            "failed_request_count": 0,
            "total_visible_images": 6,
            "maximum_visible_images_per_request": 3,
            "total_input_tokens": 100,
            "total_output_tokens": 18,
            "total_tokens": 118,
            "summed_request_latency_ms": 30.0,
            "mean_request_latency_ms": 10.0,
            "maximum_request_latency_ms": 12.0,
        },
    )

    assert summary["instance_count"] == 3
    assert summary["outcome_counts"]["exact_onset"] == 1
    assert summary["outcome_counts"]["detected_with_delay"] == 1
    assert summary["outcome_counts"]["missed_event"] == 1
    assert summary["rates"]["s0_window_hit_rate"] == pytest.approx(2 / 3)
    assert summary["rates"]["exact_onset_accuracy"] == pytest.approx(1 / 3)
    assert summary["rates"]["event_window_recall"] == pytest.approx(2 / 3)
    assert summary["rates"]["missed_event_rate"] == pytest.approx(1 / 3)
    assert summary["delay_frames_on_window_hits"] == {
        "count": 2,
        "mean": 5,
        "median": 5.0,
        "minimum": 0,
        "maximum": 10,
    }


@pytest.mark.parametrize(
    ("manifest_status", "outcome", "system_failure"),
    [
        ("completed", "missed_event", False),
        ("failed", "system_failure", True),
    ],
)
def test_p3_aggregate_accepts_consistent_terminal_runs(
    tmp_path: Path,
    manifest_status: str,
    outcome: str,
    system_failure: bool,
) -> None:
    aggregate = _load_p3_aggregate_module()
    aggregate._validate_terminal_run(
        manifest={"status": manifest_status},
        metric={"outcome": outcome, "system_failure": system_failure},
        run_dir=tmp_path,
    )


@pytest.mark.parametrize("manifest_status", ["running", "failed"])
def test_p3_aggregate_rejects_inconsistent_terminal_runs(
    tmp_path: Path,
    manifest_status: str,
) -> None:
    aggregate = _load_p3_aggregate_module()
    with pytest.raises(ValueError, match="consistent terminal state"):
        aggregate._validate_terminal_run(
            manifest={"status": manifest_status},
            metric={"outcome": "missed_event", "system_failure": False},
            run_dir=tmp_path,
        )


def test_mock_gate_runner_stops_on_invalid_response(
    p3_loader: P3BenchmarkLoader,
    gate_prompt: P3GatePromptTemplate,
    tmp_path: Path,
) -> None:
    source = _thyroid_source(p3_loader)
    adapter = MockAdapter(
        model="mock-gate",
        invalid_item_ids={gate_item_id(source.instance_id, 0)},
    )
    results, traces = run_p3_gate(
        repo_root=REPO_ROOT,
        run_id="pytest-p3-invalid",
        instances=[source],
        prompt_template=gate_prompt,
        adapter=adapter,
        **_paths(tmp_path),
    )

    assert len(traces) == 1
    assert traces[0]["parse_status"] == "invalid_format"
    assert traces[0]["stop_after_step"] is True
    assert results[0]["status"] == "failed"
    assert results[0]["stop_reason"] == "invalid_response"
    assert len((tmp_path / "gate_failures.jsonl").read_text(encoding="utf-8").splitlines()) == 1


def test_mock_gate_runner_all_no_reaches_hidden_video_end(
    p3_loader: P3BenchmarkLoader,
    gate_prompt: P3GatePromptTemplate,
    tmp_path: Path,
) -> None:
    source = _thyroid_source(p3_loader)
    results, traces = run_p3_gate(
        repo_root=REPO_ROOT,
        run_id="pytest-p3-video-end",
        instances=[source],
        prompt_template=gate_prompt,
        adapter=MockAdapter(model="mock-gate"),
        **_paths(tmp_path),
    )

    assert len(traces) == 11
    assert all(trace["prediction"] == "No" for trace in traces)
    assert all(trace["stop_after_step"] is False for trace in traces[:-1])
    assert traces[-1]["stop_after_step"] is True
    assert results[0]["predicted_trigger_frame"] is None
    assert results[0]["stop_reason"] == "video_end"
    assert results[0]["last_processed_frame"] == 10


def test_mock_gate_runner_persists_adapter_failure(
    p3_loader: P3BenchmarkLoader,
    gate_prompt: P3GatePromptTemplate,
    tmp_path: Path,
) -> None:
    source = _thyroid_source(p3_loader)
    adapter = MockAdapter(
        model="mock-gate",
        fail_item_ids={gate_item_id(source.instance_id, 0)},
    )
    results, traces = run_p3_gate(
        repo_root=REPO_ROOT,
        run_id="pytest-p3-adapter-error",
        instances=[source],
        prompt_template=gate_prompt,
        adapter=adapter,
        **_paths(tmp_path),
    )

    assert len(traces) == 1
    assert traces[0]["status"] == "failed"
    assert traces[0]["error"]["code"] == "mock_failure"
    assert results[0]["status"] == "failed"
    assert results[0]["stop_reason"] == "adapter_error"
    assert len((tmp_path / "gate_failures.jsonl").read_text(encoding="utf-8").splitlines()) == 1


def test_gate_parser_is_binary_and_conservative() -> None:
    assert parse_gate_answer('{"answer":"No"}').prediction == "No"
    assert parse_gate_answer('```json\n{"answer":"Yes"}\n```').prediction == "Yes"
    assert parse_gate_answer("yes").prediction == "Yes"
    assert parse_gate_answer('{"answer":"A"}').status == "invalid_format"
    assert parse_gate_answer('{"answer":"Yes","reason":"visible"}').status == "invalid_format"
    assert parse_gate_answer('prefix ```json\n{"answer":"Yes"}\n```').status == "invalid_format"
    assert parse_gate_answer("Yes, because the target is visible").status == "invalid_format"


def test_binary_choice_gate_response_is_canonicalized() -> None:
    assert _gate_choice_ids("binary_gate_choice_id_v1") == ("A", "B")
    assert _gate_choice_ids("binary_gate_choice_xy_id_v1") == ("X", "Y")
    assert _gate_choice_ids("binary_gate_label_v1") == ("No", "Yes")
    assert _canonical_gate_response(
        '{"answer":"A"}', answer_format="binary_gate_choice_id_v1"
    ) == '{"answer":"No"}'
    assert _canonical_gate_response(
        '{"answer":"B"}', answer_format="binary_gate_choice_id_v1"
    ) == '{"answer":"Yes"}'
    assert _canonical_gate_response(
        '{"answer":"X"}', answer_format="binary_gate_choice_xy_id_v1"
    ) == '{"answer":"No"}'
    assert _canonical_gate_response(
        '{"answer":"Y"}', answer_format="binary_gate_choice_xy_id_v1"
    ) == '{"answer":"Yes"}'
    assert _canonical_gate_response(
        '{"answer":"No"}', answer_format="binary_gate_label_v1"
    ) == '{"answer":"No"}'
