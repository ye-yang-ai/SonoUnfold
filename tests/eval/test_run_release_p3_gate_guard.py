from __future__ import annotations

import importlib.util
import json
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_runner():
    path = REPO_ROOT / "scripts/eval/run_release_p3_gate.py"
    spec = importlib.util.spec_from_file_location("run_release_p3_gate", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("result", "has_metric", "action"),
    [
        (None, False, "run"),
        ({"status": "completed"}, False, "rescore"),
        ({"status": "completed"}, True, "reuse"),
        ({"status": "failed", "stop_reason": "adapter_error"}, True, "retry"),
    ],
)
def test_resume_action_retries_failed_adapter_result(
    tmp_path: Path, result: dict | None, has_metric: bool, action: str
) -> None:
    runner = _load_runner()
    result_path = tmp_path / "gate_results.jsonl"
    metric_path = tmp_path / "gate_metric.json"
    if result is not None:
        result_path.write_text(json.dumps(result) + "\n", encoding="utf-8")
    if has_metric:
        metric_path.write_text("{}\n", encoding="utf-8")

    assert runner._resume_action(result_path, metric_path) == action


def test_resume_action_rejects_nonrecoverable_failure(tmp_path: Path) -> None:
    runner = _load_runner()
    result_path = tmp_path / "gate_results.jsonl"
    result_path.write_text(
        '{"status":"failed","stop_reason":"invalid_response"}\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="cannot be resumed"):
        runner._resume_action(result_path, tmp_path / "gate_metric.json")


@pytest.mark.parametrize("stop_reason", ["adapter_error", "invalid_response"])
def test_miss_policy_reuses_failed_result_without_request(
    tmp_path: Path, stop_reason: str
) -> None:
    runner = _load_runner()
    result_path = tmp_path / "gate_results.jsonl"
    result_path.write_text(
        json.dumps({"status": "failed", "stop_reason": stop_reason}) + "\n",
        encoding="utf-8",
    )
    metric_path = tmp_path / "gate_metric.json"
    metric_path.write_text("{}\n", encoding="utf-8")
    assert runner._resume_action(
        result_path, metric_path, count_failure_as_miss=True
    ) == "reuse"


def test_miss_policy_refuses_ambiguous_interrupted_request(tmp_path: Path) -> None:
    runner = _load_runner()
    part = tmp_path / "p3_000001"
    part.mkdir()
    (part / "gate_inputs.jsonl").write_text("{}\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="no automatic resend"):
        runner._guard_incomplete_instance(part, part / "gate_results.jsonl")


def test_prior_cost_is_deducted_without_raising_original_cap() -> None:
    runner = _load_runner()
    assert runner._remaining_cost_ca(650.0, Decimal("1.957752")) == 648.042248
    with pytest.raises(ValueError, match="exhausted"):
        runner._remaining_cost_ca(650.0, Decimal("650.0"))


def test_failed_instance_scores_as_system_failure_without_model_answer() -> None:
    from usvqa.eval.p3_metrics import score_p3_gate_result

    instance = {
        "p3_instance_id": "p3_000500",
        "video_id": "sample_001044",
        "event_type": "standard_plane_onset",
        "gold_event": {
            "status": "present",
            "confirmation_frame": 20,
            "valid_detection_window": {"start_frame": 20, "end_frame": 39},
        },
    }
    metric = score_p3_gate_result(
        repo_root=REPO_ROOT,
        instance=instance,
        result={
            "run_id": "pytest-p3-miss",
            "p3_instance_id": instance["p3_instance_id"],
            "dataset": "maternal_fetal_iugc2024",
            "video_id": instance["video_id"],
            "status": "failed",
            "predicted_trigger_frame": None,
        },
    )
    assert metric["outcome"] == "system_failure"
    assert metric["system_failure"] is True
    assert metric["event_window_hit"] is None
    assert metric["predicted_trigger_frame"] is None


def test_continuation_validates_prefix_failure_and_prior_cost(tmp_path: Path) -> None:
    runner = _load_runner()
    source_dir = tmp_path / "old_run"
    instance_dir = source_dir / "instances"
    instance_dir.mkdir(parents=True)
    release = {
        key: key + "-digest"
        for key in (
            "data_release_digest", "schema_digest", "prompt_bundle_digest",
            "scorer_digest",
        )
    }
    identity = {**release, "selection_digest": "selection-digest"}
    (source_dir / "run_manifest.json").write_text(
        json.dumps({
            "schema_version": "uteval.p3_gate_run_manifest.v1",
            "status": "failed",
            "run_id": "old__gemini_3_8_flash__p3__gate__a01",
            "identity": identity,
            "selection_digest": "selection-digest",
            "model_profile": "configs/model.yaml",
            "model_profile_digest": "model-digest",
            "instance_count": 3,
            "cost_limit_ca": 650.0,
        }), encoding="utf-8",
    )
    sources = [SimpleNamespace(instance_id=f"p3_{index}") for index in range(3)]
    for index in range(2):
        part = instance_dir / sources[index].instance_id
        part.mkdir()
        status = "completed" if index == 0 else "failed"
        trace = {
            "status": status,
            "error": None if index == 0 else {"code": "http_554"},
            "parse_status": "ok" if index == 0 else "not_applicable",
        }
        result = {
            "run_id": f"old::{sources[index].instance_id}",
            "p3_instance_id": sources[index].instance_id,
            "status": status,
            "stop_reason": "first_positive" if index == 0 else "adapter_error",
            "trace_count": 1,
        }
        metric = {
            "run_id": result["run_id"],
            "p3_instance_id": sources[index].instance_id,
            "outcome": "exact_onset" if index == 0 else "system_failure",
            "system_failure": index == 1,
        }
        for name, rows in (
            ("gate_results.jsonl", [result]),
            ("gate_trace.jsonl", [trace]),
            ("gate_inputs.jsonl", [{}]),
            ("gate_failures.jsonl", [] if index == 0 else [trace]),
        ):
            (part / name).write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )
        (part / "gate_metric.json").write_text(json.dumps(metric), encoding="utf-8")
    ledger_path = source_dir / "provider_ledger.jsonl"
    ledger_path.write_text(
        json.dumps({
            "schema_version": "chatanywhere_api_ledger.v1",
            "accounted_cost_ca": 0.125,
        }) + "\n", encoding="utf-8",
    )
    plan = runner._validate_continuation_source(
        source_dir, sources=sources, selection_digest="selection-digest",
        release=release, model_id="gemini_3_8_flash",
        model_profile="configs/model.yaml", max_cost_ca=650.0,
    )
    assert plan["source_instance_count"] == 2
    assert plan["source_failed_instance_id"] == "p3_1"
    assert plan["source_failed_reason"] == "http_554"
    cost, ledgers = runner._audit_prior_ledgers(
        [ledger_path], source_ledger=ledger_path
    )
    assert str(cost) == "0.125"
    assert ledgers[0]["entry_count"] == 1
    with pytest.raises(ValueError, match="identity/status mismatch"):
        runner._validate_continuation_source(
            source_dir, sources=sources, selection_digest="selection-digest",
            release=release, model_id="gemini_3_8_flash",
            model_profile="configs/model.yaml", max_cost_ca=651.0,
        )


def test_shortest_first_uses_evaluator_frame_range() -> None:
    runner = _load_runner()
    sources = [
        SimpleNamespace(instance_id="p3_b", data={"stream": {
            "start_frame": 0, "evaluator_end_frame": 139, "frame_stride": 1,
        }}),
        SimpleNamespace(instance_id="p3_a", data={"stream": {
            "start_frame": 0, "evaluator_end_frame": 19, "frame_stride": 1,
        }}),
    ]
    assert [source.instance_id for source in sorted(sources, key=runner._frame_order_key)] == [
        "p3_a", "p3_b",
    ]


@pytest.mark.parametrize("status", ["completed", "failed"])
def test_processed_run_is_excluded_only_with_terminal_evidence_and_ledger(
    tmp_path: Path, status: str
) -> None:
    runner = _load_runner()
    run_dir = tmp_path / "processed"
    part = run_dir / "instances" / "p3_b"
    part.mkdir(parents=True)
    release = {
        key: key + "-digest"
        for key in (
            "data_release_digest", "schema_digest", "prompt_bundle_digest",
            "scorer_digest",
        )
    }
    identity = {**release, "selection_digest": "selection-digest"}
    manifest_path = run_dir / "run_manifest.json"
    manifest_path.write_text(json.dumps({
        "schema_version": "uteval.p3_gate_run_manifest.v1",
        "run_id": "processed__qwen3_5_plus__p3__gate__a01",
        "status": "prepared",
        "completed_instance_count": 1,
        "instance_count": 2,
        "selection_digest": "selection-digest",
        "model_profile": "configs/qwen.yaml",
        "model_profile_digest": "profile-digest",
        "continuation": {"source_run_id": "old-qwen-run"},
        "identity": identity,
    }), encoding="utf-8")
    trace = {"error": {"code": "http_554"}} if status == "failed" else {"status": "completed"}
    result = {
        "run_id": "processed::p3_b", "p3_instance_id": "p3_b",
        "status": status, "trace_count": 1,
        "stop_reason": "adapter_error" if status == "failed" else "video_end",
    }
    metric = {
        "run_id": result["run_id"], "p3_instance_id": "p3_b",
        "system_failure": status == "failed",
        "outcome": "system_failure" if status == "failed" else "correct_no_trigger",
    }
    for name, rows in (
        ("gate_results.jsonl", [result]),
        ("gate_trace.jsonl", [trace]),
        ("gate_inputs.jsonl", [{}]),
        ("gate_failures.jsonl", [trace] if status == "failed" else []),
    ):
        (part / name).write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )
    (part / "gate_metric.json").write_text(json.dumps(metric), encoding="utf-8")
    ledger_path = run_dir / "provider_ledger.jsonl"
    ledger_path.write_text(json.dumps({
        "schema_version": "chatanywhere_api_ledger.v1",
        "accounted_cost_ca": 0.5,
    }) + "\n", encoding="utf-8")
    prior_cost, ledgers = runner._audit_prior_ledgers(
        [ledger_path], source_ledger=ledger_path
    )
    assert prior_cost == Decimal("0.5")
    sources = [SimpleNamespace(instance_id=name) for name in ("p3_a", "p3_b")]
    plan = runner._validate_processed_run(
        run_dir, sources=sources, selection_digest="selection-digest",
        release=release, model_id="qwen3_5_plus",
        model_profile="configs/qwen.yaml", model_profile_digest="profile-digest",
        prior_ledgers=ledgers, source_run_id="old-qwen-run",
    )
    assert plan["instance_id"] == "p3_b"
    assert plan["miss_reason"] == ("http_554" if status == "failed" else None)
    with pytest.raises(ValueError, match="ledger is missing"):
        runner._validate_processed_run(
            run_dir, sources=sources, selection_digest="selection-digest",
            release=release, model_id="qwen3_5_plus",
            model_profile="configs/qwen.yaml", model_profile_digest="profile-digest",
            prior_ledgers=[], source_run_id="old-qwen-run",
        )
