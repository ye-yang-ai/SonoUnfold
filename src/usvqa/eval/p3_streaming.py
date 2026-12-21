"""Gold-free P3 event-gate compilation and sequential execution."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from usvqa.models.base import AdapterError, ModelAdapter, ModelRequest
from usvqa.qa.jsonl import read_jsonl
from usvqa.runtime.frame_store import FrameStore
from usvqa.runtime.hashing import canonical_digest
from usvqa.runtime.p3_loader import P3InstanceSource
from usvqa.runtime.schemas import validate_contract

from .parsing import parse_gate_answer, parse_single_choice
from .prompts import P3GatePromptTemplate


class P3GateCompiler:
    def __init__(
        self,
        *,
        repo_root: Path,
        prompt_template: P3GatePromptTemplate,
        frame_store: FrameStore | None = None,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.prompt_template = prompt_template
        self.frame_store = frame_store or FrameStore(self.repo_root)

    def compile_step(
        self,
        source: P3InstanceSource,
        *,
        frame_index: int,
        step_index: int,
    ) -> dict[str, Any]:
        instance = source.data
        if instance["trigger_policy_type"] != "streaming_event":
            raise ValueError(f"Offline P3 instance cannot enter gate compiler: {source.instance_id}")
        stream = instance["stream"]
        stride = int(stream["frame_stride"])
        start = int(stream["start_frame"])
        if start != 0 or stride != 1:
            raise ValueError(f"P3 S0 requires start_frame=0 and frame_stride=1: {source.instance_id}")
        if frame_index < start or (frame_index - start) % stride:
            raise ValueError(f"Frame is not on the P3 stream stride: {source.instance_id}:{frame_index}")
        visible_frames = list(range(start, frame_index + 1, stride))
        media = [
            self.frame_store.frame_media(
                dataset=source.dataset,
                video_id=source.video_id,
                frame_index=visible_frame,
                role="current" if visible_frame == frame_index else "history",
                sequence_index=sequence_index,
                relative_timestamp_seconds=None,
            )
            for sequence_index, visible_frame in enumerate(visible_frames)
        ]
        item = {
            "schema_version": "p3_gate_item.v1",
            "item_id": gate_item_id(source.instance_id, frame_index),
            "p3_instance_id": source.instance_id,
            "routing": {
                "dataset": source.dataset,
                "split": source.split,
                "video_id": source.video_id,
                "protocol": "P3",
                "evaluation_type": str(instance["evaluation_type"]),
                "event_type": str(instance["event_type"]),
                "frame_index": frame_index,
                "step_index": step_index,
            },
            "model_input": {
                "question": str(instance["event_gate"]["question"]),
                "allowed_answers": ["No", "Yes"],
                "media": media,
                "visibility": {
                    "end_of_stream": False,
                    "source_end_known": False,
                    "observed_until_frame": frame_index,
                    "time_metadata_visible_to_model": False,
                },
            },
            "audit": {
                "prompt_template_id": self.prompt_template.template_id,
                "prompt_template_digest": self.prompt_template.digest,
                "media_policy": "full_prefix",
                "stream_cache_used": False,
                "input_digest": "0" * 64,
                "instance_source_digest": source.source_digest,
            },
        }
        prompt = self.prompt_template.render(item)
        item["audit"]["input_digest"] = compute_gate_input_digest(
            item,
            prompt=prompt,
            prompt_template_digest=self.prompt_template.digest,
        )
        validate_contract(self.repo_root, "p3_gate_item", item)
        _audit_gate_item(item)
        return item


def run_p3_gate(
    *,
    repo_root: Path,
    run_id: str,
    instances: Iterable[P3InstanceSource],
    prompt_template: P3GatePromptTemplate,
    adapter: ModelAdapter,
    inputs_path: Path,
    trace_path: Path,
    results_path: Path,
    failures_path: Path,
    max_retries: int = 0,
    retry_retryable_errors: bool = True,
    resume: bool = False,
    frame_store: FrameStore | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    output_paths = (inputs_path, trace_path, results_path, failures_path)
    if not run_id:
        raise ValueError("P3 gate run_id must not be empty")
    if max_retries < 0:
        raise ValueError("P3 gate max_retries must be non-negative")
    if len({path.resolve() for path in output_paths}) != len(output_paths):
        raise ValueError("P3 gate output paths must be distinct")
    selected_instances = list(instances)
    if not selected_instances:
        raise ValueError("P3 gate run has no selected instances")
    existing_paths = [path.exists() for path in output_paths]
    if any(existing_paths) and not resume:
        raise FileExistsError("P3 gate outputs already exist; use a new run directory")
    if resume and any(existing_paths) and not all(existing_paths):
        raise ValueError("P3 gate resume requires all output files to exist")
    if resume and any(existing_paths) and len(selected_instances) != 1:
        raise ValueError("P3 gate prefix resume supports exactly one instance")
    for path in output_paths:
        path.parent.mkdir(parents=True, exist_ok=True)

    compiler = P3GateCompiler(
        repo_root=repo_root,
        prompt_template=prompt_template,
        frame_store=frame_store,
    )
    resume_state = None
    if resume and all(existing_paths):
        resume_state = _load_resume_prefix(
            repo_root=repo_root,
            run_id=run_id,
            source=selected_instances[0],
            inputs_path=inputs_path,
            trace_path=trace_path,
            results_path=results_path,
            failures_path=failures_path,
        )
    traces: list[dict[str, Any]] = list(resume_state["traces"]) if resume_state else []
    results: list[dict[str, Any]] = []
    seen_instances: set[str] = set()
    output_mode = "a" if resume_state else "w"
    with (
        inputs_path.open(output_mode, encoding="utf-8", newline="\n") as input_handle,
        trace_path.open(output_mode, encoding="utf-8", newline="\n") as trace_handle,
        results_path.open(output_mode, encoding="utf-8", newline="\n") as result_handle,
        failures_path.open(output_mode, encoding="utf-8", newline="\n") as failure_handle,
    ):
        for source in selected_instances:
            if source.instance_id in seen_instances:
                raise ValueError(f"Duplicate P3 instance in run: {source.instance_id}")
            seen_instances.add(source.instance_id)
            if source.data["trigger_policy_type"] != "streaming_event":
                raise ValueError(f"Offline P3 instance cannot enter gate runner: {source.instance_id}")
            existing_traces = resume_state["traces"] if resume_state else []
            dangling_input = resume_state["dangling_input"] if resume_state else None
            instance_started = (
                str(existing_traces[0]["started_at"]) if existing_traces else _now()
            )
            stream = source.data["stream"]
            frame_indices = list(
                range(
                    int(stream["start_frame"]),
                    int(stream["evaluator_end_frame"]) + 1,
                    int(stream["frame_stride"]),
                )
            )
            if not frame_indices:
                raise ValueError(f"P3 stream has no frames: {source.instance_id}")
            predicted_trigger: int | None = None
            stop_reason = "video_end"
            instance_trace_count = len(existing_traces)
            last_frame = frame_indices[0]
            if existing_traces:
                last_frame = int(existing_traces[-1]["frame_index"])
            for step_index in range(instance_trace_count, len(frame_indices)):
                frame_index = frame_indices[step_index]
                last_frame = frame_index
                item = compiler.compile_step(
                    source,
                    frame_index=frame_index,
                    step_index=step_index,
                )
                if dangling_input is not None:
                    if (
                        dangling_input.get("item_id") != item["item_id"]
                        or dangling_input.get("audit", {}).get("input_digest")
                        != item["audit"]["input_digest"]
                    ):
                        raise ValueError("P3 gate dangling resume input does not match compiled step")
                    dangling_input = None
                else:
                    input_handle.write(_json_line(item))
                    input_handle.flush()
                is_final_step = step_index == len(frame_indices) - 1
                trace = _run_gate_step(
                    repo_root=repo_root,
                    run_id=run_id,
                    source=source,
                    item=item,
                    prompt_template=prompt_template,
                    adapter=adapter,
                    frame_store=compiler.frame_store,
                    is_final_step=is_final_step,
                    max_retries=max_retries,
                    retry_retryable_errors=retry_retryable_errors,
                )
                validate_contract(repo_root, "p3_gate_trace", trace)
                trace_handle.write(_json_line(trace))
                trace_handle.flush()
                traces.append(trace)
                instance_trace_count += 1
                if trace["status"] == "failed":
                    stop_reason = "adapter_error"
                elif trace["parse_status"] != "ok":
                    stop_reason = "invalid_response"
                elif trace["prediction"] == "Yes":
                    predicted_trigger = frame_index
                    stop_reason = "first_positive"
                elif is_final_step:
                    stop_reason = "video_end"
                else:
                    continue
                if trace["status"] != "completed" or trace["parse_status"] != "ok":
                    failure_handle.write(_json_line(trace))
                    failure_handle.flush()
                break
            result = {
                "schema_version": "p3_gate_result.v1",
                "run_id": run_id,
                "p3_instance_id": source.instance_id,
                "dataset": source.dataset,
                "video_id": source.video_id,
                "evaluation_type": str(source.data["evaluation_type"]),
                "event_type": str(source.data["event_type"]),
                "status": "failed" if stop_reason in {"invalid_response", "adapter_error"} else "completed",
                "predicted_trigger_frame": predicted_trigger,
                "stop_reason": stop_reason,
                "last_processed_frame": last_frame,
                "trace_count": instance_trace_count,
                "started_at": instance_started,
                "finished_at": _now(),
            }
            validate_contract(repo_root, "p3_gate_result", result)
            result_handle.write(_json_line(result))
            result_handle.flush()
            results.append(result)
    return results, traces


def _load_resume_prefix(
    *,
    repo_root: Path,
    run_id: str,
    source: P3InstanceSource,
    inputs_path: Path,
    trace_path: Path,
    results_path: Path,
    failures_path: Path,
) -> dict[str, Any]:
    inputs = read_jsonl(inputs_path)
    traces = read_jsonl(trace_path)
    results = read_jsonl(results_path)
    failures = read_jsonl(failures_path)
    if results or failures:
        retryable_terminal = (
            len(results) == 1
            and len(failures) == 1
            and traces
            and results[0].get("status") == "failed"
            and results[0].get("stop_reason") == "adapter_error"
            and failures[0] == traces[-1]
            and traces[-1].get("status") == "failed"
            and traces[-1].get("stop_after_step") is True
            and inputs
            and inputs[-1].get("item_id") == traces[-1].get("item_id")
        )
        if not retryable_terminal:
            raise ValueError("P3 gate prefix resume has inconsistent terminal outputs")
        traces = traces[:-1]
        _write_jsonl_atomic(trace_path, traces)
        _write_jsonl_atomic(results_path, [])
        _write_jsonl_atomic(failures_path, [])
    if len(inputs) not in {len(traces), len(traces) + 1}:
        raise ValueError("P3 gate resume inputs must equal traces or contain one dangling input")

    stream = source.data["stream"]
    frame_indices = list(
        range(
            int(stream["start_frame"]),
            int(stream["evaluator_end_frame"]) + 1,
            int(stream["frame_stride"]),
        )
    )
    if len(traces) >= len(frame_indices):
        raise ValueError("P3 gate resume prefix is already terminal")
    for step_index, (item, trace) in enumerate(zip(inputs, traces)):
        expected_frame = frame_indices[step_index]
        validate_contract(repo_root, "p3_gate_item", item)
        validate_contract(repo_root, "p3_gate_trace", trace)
        if (
            item.get("item_id") != gate_item_id(source.instance_id, expected_frame)
            or item.get("p3_instance_id") != source.instance_id
            or item.get("routing", {}).get("frame_index") != expected_frame
            or item.get("routing", {}).get("step_index") != step_index
            or trace.get("run_id") != run_id
            or trace.get("item_id") != item.get("item_id")
            or trace.get("p3_instance_id") != source.instance_id
            or trace.get("frame_index") != expected_frame
            or trace.get("step_index") != step_index
            or trace.get("input_digest") != item.get("audit", {}).get("input_digest")
            or trace.get("status") != "completed"
            or trace.get("parse_status") != "ok"
            or trace.get("prediction") != "No"
            or trace.get("stop_after_step") is not False
        ):
            raise ValueError(f"Invalid P3 gate resume prefix at step {step_index}")

    dangling_input = inputs[-1] if len(inputs) > len(traces) else None
    if dangling_input is not None:
        step_index = len(traces)
        expected_frame = frame_indices[step_index]
        validate_contract(repo_root, "p3_gate_item", dangling_input)
        if (
            dangling_input.get("item_id") != gate_item_id(source.instance_id, expected_frame)
            or dangling_input.get("p3_instance_id") != source.instance_id
            or dangling_input.get("routing", {}).get("frame_index") != expected_frame
            or dangling_input.get("routing", {}).get("step_index") != step_index
        ):
            raise ValueError("Invalid dangling P3 gate resume input")
    return {"traces": traces, "dangling_input": dangling_input}


def _write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    temporary = path.with_suffix(path.suffix + ".resume.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(_json_line(row))
    temporary.replace(path)


def gate_item_id(instance_id: str, frame_index: int) -> str:
    return f"{instance_id}::gate::f{frame_index:06d}"


def compute_gate_input_digest(
    item: dict[str, Any],
    *,
    prompt: str,
    prompt_template_digest: str,
) -> str:
    media = [
        {
            key: entry[key]
            for key in (
                "media_id",
                "content_digest",
                "mime_type",
                "role",
                "sequence_index",
                "upload_name",
                "frame_index",
                "relative_timestamp_seconds",
            )
        }
        for entry in item["model_input"]["media"]
    ]
    return canonical_digest(
        {
            "schema_version": item["schema_version"],
            "item_id": item["item_id"],
            "p3_instance_id": item["p3_instance_id"],
            "routing": item["routing"],
            "prompt": prompt,
            "media": media,
            "prompt_template_id": item["audit"]["prompt_template_id"],
            "prompt_template_digest": prompt_template_digest,
            "media_policy": item["audit"]["media_policy"],
            "stream_cache_used": item["audit"]["stream_cache_used"],
        }
    )


def _run_gate_step(
    *,
    repo_root: Path,
    run_id: str,
    source: P3InstanceSource,
    item: dict[str, Any],
    prompt_template: P3GatePromptTemplate,
    adapter: ModelAdapter,
    frame_store: FrameStore,
    is_final_step: bool,
    max_retries: int,
    retry_retryable_errors: bool,
) -> dict[str, Any]:
    prompt = prompt_template.render(item)
    expected_digest = compute_gate_input_digest(
        item,
        prompt=prompt,
        prompt_template_digest=prompt_template.digest,
    )
    if expected_digest != item["audit"]["input_digest"]:
        raise ValueError(f"P3 gate input digest mismatch: {item['item_id']}")
    request = ModelRequest(
        item_id=str(item["item_id"]),
        prompt=prompt,
        allowed_choice_ids=_gate_choice_ids(prompt_template.answer_format),
        media=tuple(item["model_input"]["media"]),
        decoding_policy="constrained_choice_v1",
        language=prompt_template.language,
    )
    started_at = _now()
    start_ns = time.perf_counter_ns()
    response = None
    failure: AdapterError | None = None
    retry_count = 0
    while True:
        try:
            response = adapter.generate(request)
            break
        except AdapterError as error:
            failure = error
            if not retry_retryable_errors or not error.retryable or retry_count >= max_retries:
                break
            retry_count += 1
            time.sleep(min(2 ** (retry_count - 1), 8))
        except Exception as error:
            failure = AdapterError(str(error), code=type(error).__name__, retryable=False)
            break
    latency_ms = (time.perf_counter_ns() - start_ns) / 1_000_000
    frame_index = int(item["routing"]["frame_index"])
    frame = frame_store.frame(source.dataset, source.video_id, frame_index)
    timestamp = frame.get("timestamp_sec")
    base = {
        "schema_version": "p3_gate_trace.v1",
        "run_id": run_id,
        "item_id": str(item["item_id"]),
        "p3_instance_id": source.instance_id,
        "dataset": source.dataset,
        "video_id": source.video_id,
        "frame_index": frame_index,
        "step_index": int(item["routing"]["step_index"]),
        "source_timestamp_seconds": float(timestamp) if timestamp is not None else None,
        "provider": adapter.provider,
        "model": adapter.model,
        "started_at": started_at,
        "finished_at": _now(),
        "latency_ms": latency_ms,
        "retry_count": retry_count,
        "input_digest": str(item["audit"]["input_digest"]),
        "stream_cache_used": False,
    }
    if response is None:
        assert failure is not None
        return {
            **base,
            "status": "failed",
            "model_version": None,
            "prediction": None,
            "confidence": None,
            "raw_response": None,
            "parse_status": "not_applicable",
            "usage": _usage({}),
            "provider_request_id": None,
            "stop_after_step": True,
            "error": {
                "code": failure.code,
                "message": str(failure),
                "retryable": failure.retryable,
            },
        }
    raw_response = _canonical_gate_response(
        response.raw_response,
        answer_format=prompt_template.answer_format,
    )
    parsed = parse_gate_answer(raw_response)
    return {
        **base,
        "status": "completed",
        "model_version": response.model_version,
        "prediction": parsed.prediction,
        "confidence": response.confidence,
        "raw_response": raw_response,
        "parse_status": parsed.status,
        "usage": _usage(response.usage),
        "provider_request_id": response.provider_request_id,
        "stop_after_step": parsed.status != "ok" or parsed.prediction == "Yes" or is_final_step,
        "error": None,
    }


def _gate_choice_ids(answer_format: str) -> tuple[str, str]:
    choice_ids = {
        "binary_gate_choice_id_v1": ("A", "B"),
        "binary_gate_choice_xy_id_v1": ("X", "Y"),
    }
    if answer_format in choice_ids:
        return choice_ids[answer_format]
    return ("No", "Yes")


def _canonical_gate_response(raw_response: str, *, answer_format: str) -> str:
    choice_mappings = {
        "binary_gate_choice_id_v1": {"A": "No", "B": "Yes"},
        "binary_gate_choice_xy_id_v1": {"X": "No", "Y": "Yes"},
    }
    mapping = choice_mappings.get(answer_format)
    if mapping is None:
        return raw_response
    parsed = parse_single_choice(raw_response, set(mapping))
    if parsed.status != "ok" or parsed.prediction is None:
        return raw_response
    answer = mapping[parsed.prediction]
    return json.dumps({"answer": answer}, ensure_ascii=False, separators=(",", ":"))


def _audit_gate_item(item: dict[str, Any]) -> None:
    serialized = json.dumps(item["model_input"], ensure_ascii=False)
    forbidden = (
        "gold_event",
        "confirmation_frame",
        "event_start_frame",
        "event_end_frame",
        "valid_detection_window",
        "supporting_evidence_ids",
        "evaluator_end_frame",
    )
    leaked = [key for key in forbidden if key in serialized]
    if leaked:
        raise ValueError(f"P3 gate input contains evaluator-only fields: {leaked}")
    frame_index = int(item["routing"]["frame_index"])
    media = item["model_input"]["media"]
    if any(int(entry["frame_index"]) > frame_index for entry in media):
        raise ValueError(f"P3 gate input contains a future frame: {item['item_id']}")
    if media[-1]["frame_index"] != frame_index or media[-1]["role"] != "current":
        raise ValueError(f"P3 gate input does not end at the current frame: {item['item_id']}")
    if any(entry["role"] == "current" for entry in media[:-1]):
        raise ValueError(f"P3 gate input has multiple current frames: {item['item_id']}")


def _usage(value: dict[str, int | None]) -> dict[str, int | None]:
    return {
        key: value.get(key)
        for key in ("input_tokens", "output_tokens", "total_tokens", "cached_input_tokens")
    }


def _json_line(value: dict[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
