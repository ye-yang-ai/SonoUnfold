"""Stateless batch execution with immediate prediction persistence."""

from __future__ import annotations

import copy
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from usvqa.models.base import AdapterError, ModelAdapter, ModelRequest
from usvqa.qa.semantic_state import (
    CONTEXT_PACKAGE_SCHEMA,
    STAGE_BUNDLE_SCHEMA,
    project_semantic_state,
)
from usvqa.runtime.benchmark_loader import (
    QaSourceRecord,
    is_chain_anchor_record,
    record_stage,
)
from usvqa.runtime.hashing import canonical_digest
from usvqa.runtime.input_compiler import compute_input_digest
from usvqa.runtime.permutation import build_choice_permutation
from usvqa.runtime.schemas import validate_contract

from .prompts import PromptTemplate
from .parsing import parse_single_choice

_PRIOR_STAGE_IMAGE_ROLES = frozenset({"reference", "choice", "overlay"})


def run_batch(
    *,
    repo_root: Path,
    run_config: dict[str, Any],
    items: Iterable[dict[str, Any]],
    prompt_template: PromptTemplate,
    adapter: ModelAdapter,
    predictions_path: Path,
    failures_path: Path,
    resume: bool = False,
) -> list[dict[str, Any]]:
    items = list(items)
    _validate_unique_items(repo_root, items)
    predictions = _load_resume_prefix(
        repo_root=repo_root,
        run_config=run_config,
        items=items,
        predictions_path=predictions_path,
        failures_path=failures_path,
        resume=resume,
    )
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    failures_path.parent.mkdir(parents=True, exist_ok=True)
    validate_contract(repo_root, "run_config", run_config)
    if adapter.provider != run_config["model"]["provider"] or adapter.model != run_config["model"]["name"]:
        raise ValueError("Adapter provider/model differs from RunConfig")
    output_mode = "a" if predictions else "w"
    with predictions_path.open(output_mode, encoding="utf-8", newline="\n") as prediction_handle, failures_path.open(
        output_mode, encoding="utf-8", newline="\n"
    ) as failure_handle:
        for item in items[len(predictions) :]:
            prediction = _run_one(
                run_config=run_config,
                item=item,
                prompt_template=prompt_template,
                adapter=adapter,
            )
            validate_contract(repo_root, "prediction", prediction)
            prediction_handle.write(json.dumps(prediction, ensure_ascii=False, separators=(",", ":")) + "\n")
            prediction_handle.flush()
            if prediction["status"] != "completed" or prediction["parse_status"] != "ok":
                failure_handle.write(json.dumps(prediction, ensure_ascii=False, separators=(",", ":")) + "\n")
                failure_handle.flush()
            predictions.append(prediction)
    return predictions


def retry_failed_direct_batch(
    *,
    repo_root: Path,
    run_config: dict[str, Any],
    items: Iterable[dict[str, Any]],
    prompt_template: PromptTemplate,
    adapter: ModelAdapter,
    predictions_path: Path,
    failures_path: Path,
    failure_attempts_path: Path,
) -> list[dict[str, Any]]:
    """Retry failed records in a complete Direct run without changing item order."""
    if str(run_config["prompt"]["reasoning_mode"]) != "direct":
        raise ValueError("Failed-record retry is restricted to Direct runs")
    items = list(items)
    _validate_unique_items(repo_root, items)
    predictions = _load_resume_prefix(
        repo_root=repo_root,
        run_config=run_config,
        items=items,
        predictions_path=predictions_path,
        failures_path=failures_path,
        resume=True,
    )
    if len(predictions) != len(items):
        raise ValueError("Failed-record retry requires a complete Direct run")
    failed_indices = [
        index
        for index, prediction in enumerate(predictions)
        if prediction["status"] != "completed" or prediction["parse_status"] != "ok"
    ]
    if not failed_indices:
        return predictions
    if adapter.provider != run_config["model"]["provider"] or adapter.model != run_config["model"]["name"]:
        raise ValueError("Adapter provider/model differs from RunConfig")

    failure_attempts_path.parent.mkdir(parents=True, exist_ok=True)
    with failure_attempts_path.open("a", encoding="utf-8", newline="\n") as history_handle:
        for index in failed_indices:
            previous = predictions[index]
            history_handle.write(json.dumps(previous, ensure_ascii=False, separators=(",", ":")) + "\n")
            history_handle.flush()
            replacement = _run_one(
                run_config=run_config,
                item=items[index],
                prompt_template=prompt_template,
                adapter=adapter,
            )
            validate_contract(repo_root, "prediction", replacement)
            _validate_resume_prediction(run_config, items[index], replacement)
            predictions[index] = replacement
            current_failures = [
                prediction
                for prediction in predictions
                if prediction["status"] != "completed" or prediction["parse_status"] != "ok"
            ]
            # Persist every paid attempt before issuing the next request. This
            # keeps a stopped supplement resumable without paying twice.
            _write_jsonl_atomically(predictions_path, predictions)
            _write_jsonl_atomically(failures_path, current_failures)
    return predictions


def run_conditioned_batch(
    *,
    repo_root: Path,
    run_config: dict[str, Any],
    items: Iterable[dict[str, Any]],
    source_by_qa: dict[str, QaSourceRecord],
    prompt_template: PromptTemplate,
    adapter: ModelAdapter,
    predictions_path: Path,
    failures_path: Path,
    anchor_items: Iterable[dict[str, Any]],
    anchor_predictions_by_item_id: dict[str, dict[str, Any]] | None = None,
    resume: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run downstream stages after seeding each chain from its root records."""
    mode = str(run_config["prompt"]["reasoning_mode"])
    if mode not in {"model_conditioned", "gold_conditioned"}:
        raise ValueError(f"Conditioned runner cannot execute reasoning mode: {mode}")
    if mode == "model_conditioned" and anchor_predictions_by_item_id is None:
        raise ValueError("Model-conditioned execution requires Direct anchor predictions")
    if mode == "gold_conditioned" and anchor_predictions_by_item_id:
        raise ValueError("Gold-conditioned execution must not consume Direct predictions")
    existing_predictions = _load_existing_outputs(
        repo_root=repo_root,
        run_config=run_config,
        predictions_path=predictions_path,
        failures_path=failures_path,
        resume=resume,
    )
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    failures_path.parent.mkdir(parents=True, exist_ok=True)
    validate_contract(repo_root, "run_config", run_config)
    if adapter.provider != run_config["model"]["provider"] or adapter.model != run_config["model"]["name"]:
        raise ValueError("Adapter provider/model differs from RunConfig")

    base_items = [copy.deepcopy(item) for item in items]
    seed_items = [copy.deepcopy(item) for item in anchor_items]
    item_by_qa: dict[str, dict[str, Any]] = {}
    original_order: dict[str, int] = {}
    chains: dict[str, list[dict[str, Any]]] = {}
    for index, item in enumerate(base_items):
        validate_contract(repo_root, "eval_item", item)
        if item["audit"]["reasoning_mode"] != mode:
            raise ValueError(f"EvalItem reasoning mode differs from RunConfig: {item['item_id']}")
        qa_id = str(item["qa_id"])
        if qa_id in item_by_qa:
            raise ValueError(f"Duplicate qa_id in compiled inputs: {qa_id}")
        source = _source_for(item, source_by_qa)
        if mode == "gold_conditioned" and source.data["protocol"] == "P4":
            raise ValueError("P4 supports only direct and model_conditioned reasoning modes")
        item_by_qa[qa_id] = item
        original_order[qa_id] = index
        chains.setdefault(str(item["routing"]["chain_id"]), []).append(item)
        if str(source.data["chain_id"]) != str(item["routing"]["chain_id"]):
            raise ValueError(f"Source chain differs from EvalItem: {qa_id}")

    completed_by_qa: dict[str, dict[str, Any]] = {}
    anchor_chains: set[str] = set()
    for anchor in seed_items:
        validate_contract(repo_root, "eval_item", anchor)
        source = _source_for(anchor, source_by_qa)
        if not is_chain_anchor_record(source.data):
            raise ValueError(f"Conditioned anchor must be a chain root: {source.qa_id}")
        chain_id = str(source.data["chain_id"])
        anchor_chains.add(chain_id)
        qa_id = str(anchor["qa_id"])
        if qa_id in item_by_qa:
            raise ValueError(f"Anchor is also present in downstream inputs: {qa_id}")
        item_by_qa[qa_id] = anchor
        prediction = (
            (anchor_predictions_by_item_id or {}).get(str(anchor["item_id"]))
            if mode == "model_conditioned"
            else None
        )
        if mode == "model_conditioned" and prediction is None:
            raise ValueError(f"Direct anchor prediction is missing: {anchor['item_id']}")
        state, state_audit = _project_stage_state(
            mode=mode,
            item=anchor,
            prediction=prediction or {},
            source=source,
            run_config=run_config,
        )
        completed_by_qa[qa_id] = {
            "state": state,
            "audit": state_audit,
            "prediction": copy.deepcopy(prediction or {}),
            "item": copy.deepcopy(anchor),
        }
    missing_anchor_chains = set(chains) - anchor_chains
    if missing_anchor_chains:
        raise ValueError(f"Conditioned chains are missing first-stage anchors: {sorted(missing_anchor_chains)[:5]}")

    predictions: list[dict[str, Any]] = list(existing_predictions)
    conditioned_audits: list[dict[str, Any]] = []
    existing_index = 0
    materialized_by_qa: dict[str, dict[str, Any]] = {}
    output_mode = "a" if existing_predictions else "w"
    with predictions_path.open(output_mode, encoding="utf-8", newline="\n") as prediction_handle, failures_path.open(
        output_mode, encoding="utf-8", newline="\n"
    ) as failure_handle:
        for chain_items in chains.values():
            if any(item["routing"]["protocol"] == "P4" for item in chain_items):
                stages = [item["routing"]["stage"] for item in chain_items]
                if (any(item["routing"]["protocol"] != "P4" for item in chain_items)
                        or sorted(stages) != ["W2", "W3"]):
                    raise ValueError("P4 conditioned chain must contain exactly W2 and W3")
            ordered = sorted(
                chain_items,
                key=lambda item: _chain_order_key(
                    _source_for(item, source_by_qa),
                    original_order[str(item["qa_id"])],
                ),
            )
            for stage_items in _group_by_stage(ordered, source_by_qa):
                stage_source = _source_for(stage_items[0], source_by_qa)
                stage_results: list[tuple[dict[str, Any], dict[str, Any]]] = []
                for base_item in stage_items:
                    source = _source_for(base_item, source_by_qa)
                    context, prior_media, state_audits = _conditioned_context(
                        source=source,
                        selected_items=item_by_qa,
                        source_by_qa=source_by_qa,
                        completed_by_qa=completed_by_qa,
                    )
                    item = _materialize_item(base_item, context, prior_media, prompt_template)
                    if context is not None:
                        audit_record = {
                            "schema_version": "conditioned_context_audit.v1",
                            "item_id": str(item["item_id"]),
                            "qa_id": str(item["qa_id"]),
                            "source_stage": str(context["source_stage"]),
                            "conditioned_context_digest": str(
                                item["audit"]["conditioned_context_digest"]
                            ),
                            "states": copy.deepcopy(state_audits),
                            "prior_visual_bundle": copy.deepcopy(
                                context["prior_visual_bundle"]
                            ),
                            "prior_media_digests": [
                                str(media["content_digest"]) for media in prior_media
                            ],
                        }
                        validate_contract(repo_root, "conditioned_context_audit", audit_record)
                        conditioned_audits.append(audit_record)
                    validate_contract(repo_root, "eval_item", item)
                    if existing_index < len(existing_predictions):
                        prediction = existing_predictions[existing_index]
                        _validate_resume_prediction(run_config, item, prediction)
                        existing_index += 1
                    else:
                        prediction = _run_one(
                            run_config=run_config,
                            item=item,
                            prompt_template=prompt_template,
                            adapter=adapter,
                        )
                        validate_contract(repo_root, "prediction", prediction)
                        _persist_prediction(prediction, prediction_handle, failure_handle)
                        predictions.append(prediction)
                    materialized_by_qa[str(item["qa_id"])] = item
                    stage_results.append((item, prediction))

                # Barrier: answers from this stage become visible only after every
                # item in the stage has completed.
                for item, prediction in stage_results:
                    source = _source_for(item, source_by_qa)
                    cot = source.data.get("cot") or {}
                    if bool(cot.get("propagate_answer", False)):
                        state, state_audit = _project_stage_state(
                            mode=mode,
                            item=item,
                            prediction=prediction,
                            source=source,
                            run_config=run_config,
                        )
                        completed_by_qa[str(item["qa_id"])] = {
                            "state": state,
                            "audit": state_audit,
                            "prediction": copy.deepcopy(prediction),
                            "item": copy.deepcopy(item),
                        }

    if existing_index != len(existing_predictions):
        raise ValueError("Existing predictions are not a strict prefix of conditioned execution order")

    materialized_items = [
        materialized_by_qa[str(item["qa_id"])]
        for item in base_items
        if str(item["qa_id"]) in materialized_by_qa
    ]
    _write_jsonl_atomically(
        predictions_path.parent / "conditioned_context_audit.jsonl",
        conditioned_audits,
    )
    return predictions, materialized_items


def run_p4_direct_gated_batch(
    *,
    repo_root: Path,
    run_config: dict[str, Any],
    items: Iterable[dict[str, Any]],
    source_by_qa: dict[str, QaSourceRecord],
    prompt_template: PromptTemplate,
    adapter: ModelAdapter,
    predictions_path: Path,
    failures_path: Path,
    resume: bool = False,
    stop_after_w1: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run Direct P4 with W1 as the shared hard gate for both downstream arms."""
    if run_config["prompt"]["reasoning_mode"] != "direct":
        raise ValueError("P4 gated runner is restricted to Direct runs")
    base_items = [copy.deepcopy(item) for item in items]
    _validate_unique_items(repo_root, base_items)
    validate_contract(repo_root, "run_config", run_config)
    chains: dict[str, list[dict[str, Any]]] = {}
    original_order = {str(item["qa_id"]): index for index, item in enumerate(base_items)}
    for item in base_items:
        validate_contract(repo_root, "eval_item", item)
        if item["routing"]["protocol"] != "P4":
            raise ValueError("P4 gated runner received a non-P4 item")
        if item["audit"]["reasoning_mode"] != "direct":
            raise ValueError("P4 gated runner received a non-Direct item")
        chains.setdefault(str(item["routing"]["chain_id"]), []).append(item)
    ordered_chains: list[list[dict[str, Any]]] = []
    for chain_items in chains.values():
        ordered = sorted(
            chain_items,
            key=lambda item: _chain_order_key(
                _source_for(item, source_by_qa), original_order[str(item["qa_id"])]
            ),
        )
        if [item["routing"]["stage"] for item in ordered] != ["W1", "W2", "W3"]:
            raise ValueError("Direct P4 chain must contain exactly W1, W2 and W3")
        ordered_chains.append(ordered)
    existing = _load_existing_outputs(
        repo_root=repo_root,
        run_config=run_config,
        predictions_path=predictions_path,
        failures_path=failures_path,
        resume=resume,
    )
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    failures_path.parent.mkdir(parents=True, exist_ok=True)
    if adapter.provider != run_config["model"]["provider"] or adapter.model != run_config["model"]["name"]:
        raise ValueError("Adapter provider/model differs from RunConfig")
    predictions: list[dict[str, Any]] = list(existing)
    materialized: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []
    existing_index = 0
    output_mode = "a" if existing else "w"
    with predictions_path.open(output_mode, encoding="utf-8", newline="\n") as prediction_handle, failures_path.open(
        output_mode, encoding="utf-8", newline="\n"
    ) as failure_handle:
        barrier_prefix = bool(existing) and len(existing) <= len(ordered_chains) and all(
            str(prediction["qa_id"]) == str(ordered_chains[index][0]["qa_id"])
            for index, prediction in enumerate(existing)
        )
        if stop_after_w1 or barrier_prefix:
            w1_predictions: dict[str, dict[str, Any]] = {}
            for ordered in ordered_chains:
                w1 = ordered[0]
                prediction, existing_index = _run_or_resume_item(
                    repo_root=repo_root,
                    run_config=run_config,
                    item=w1,
                    prompt_template=prompt_template,
                    adapter=adapter,
                    existing=existing,
                    existing_index=existing_index,
                    prediction_handle=prediction_handle,
                    failure_handle=failure_handle,
                    predictions=predictions,
                )
                materialized.append(w1)
                w1_predictions[str(w1["routing"]["chain_id"])] = prediction

            for ordered in ordered_chains:
                w1 = ordered[0]
                prediction = w1_predictions[str(w1["routing"]["chain_id"])]
                if p4_w1_allows_progress(w1, prediction):
                    continue
                for item in ordered[1:]:
                    exclusions.append({
                        "item_id": str(item["item_id"]),
                        "qa_id": str(item["qa_id"]),
                        "chain_id": str(item["routing"]["chain_id"]),
                        "stage": str(item["routing"]["stage"]),
                        "status": "not_requested",
                        "reason": "direct_w1_not_yes_or_failed",
                    })

            if not stop_after_w1:
                for ordered in ordered_chains:
                    w1 = ordered[0]
                    prediction = w1_predictions[str(w1["routing"]["chain_id"])]
                    if not p4_w1_allows_progress(w1, prediction):
                        continue
                    for item in ordered[1:]:
                        _, existing_index = _run_or_resume_item(
                            repo_root=repo_root,
                            run_config=run_config,
                            item=item,
                            prompt_template=prompt_template,
                            adapter=adapter,
                            existing=existing,
                            existing_index=existing_index,
                            prediction_handle=prediction_handle,
                            failure_handle=failure_handle,
                            predictions=predictions,
                        )
                        materialized.append(item)
        else:
            for ordered in ordered_chains:
                w1 = ordered[0]
                prediction, existing_index = _run_or_resume_item(
                    repo_root=repo_root,
                    run_config=run_config,
                    item=w1,
                    prompt_template=prompt_template,
                    adapter=adapter,
                    existing=existing,
                    existing_index=existing_index,
                    prediction_handle=prediction_handle,
                    failure_handle=failure_handle,
                    predictions=predictions,
                )
                materialized.append(w1)
                if p4_w1_allows_progress(w1, prediction):
                    for item in ordered[1:]:
                        _, existing_index = _run_or_resume_item(
                            repo_root=repo_root,
                            run_config=run_config,
                            item=item,
                            prompt_template=prompt_template,
                            adapter=adapter,
                            existing=existing,
                            existing_index=existing_index,
                            prediction_handle=prediction_handle,
                            failure_handle=failure_handle,
                            predictions=predictions,
                        )
                        materialized.append(item)
                else:
                    for item in ordered[1:]:
                        exclusions.append({
                            "item_id": str(item["item_id"]),
                            "qa_id": str(item["qa_id"]),
                            "chain_id": str(item["routing"]["chain_id"]),
                            "stage": str(item["routing"]["stage"]),
                            "status": "not_requested",
                            "reason": "direct_w1_not_yes_or_failed",
                        })
    if existing_index != len(existing):
        raise ValueError("Existing predictions are not a strict prefix of gated Direct execution order")
    _write_jsonl_atomically(predictions_path.parent / "p4_gate_exclusions.jsonl", exclusions)
    return predictions, materialized


def _run_or_resume_item(
    *, repo_root: Path, run_config: dict[str, Any], item: dict[str, Any],
    prompt_template: PromptTemplate, adapter: ModelAdapter,
    existing: list[dict[str, Any]], existing_index: int,
    prediction_handle: Any, failure_handle: Any,
    predictions: list[dict[str, Any]],
) -> tuple[dict[str, Any], int]:
    if existing_index < len(existing):
        prediction = existing[existing_index]
        _validate_resume_prediction(run_config, item, prediction)
        return prediction, existing_index + 1
    prediction = _run_one(
        run_config=run_config, item=item, prompt_template=prompt_template, adapter=adapter
    )
    validate_contract(repo_root, "prediction", prediction)
    _persist_prediction(prediction, prediction_handle, failure_handle)
    predictions.append(prediction)
    return prediction, existing_index



def p4_w1_allows_progress(item: dict[str, Any], prediction: dict[str, Any] | None) -> bool:
    """Only a valid displayed Yes from Direct W1 admits a P4 chain downstream."""
    choices = item["model_input"]["choices"]
    if not isinstance(choices, dict) or len(choices) != 2 or not all(isinstance(v, str) for v in choices.values()):
        raise ValueError("P4 W1 must have two explicit Yes/No choices")
    values = {v.strip().casefold() for v in choices.values()}
    if values not in ({"yes", "no"}, {"是", "否"}, {"会", "不会"}):
        raise ValueError("P4 W1 choice semantics are not recognizable")
    if prediction is None or prediction.get("status") != "completed" or prediction.get("parse_status") != "ok":
        return False
    answer = prediction.get("prediction")
    choice = choices.get(answer)
    return isinstance(choice, str) and choice.strip().casefold() in {"yes", "是", "会"}


def _run_one(
    *,
    run_config: dict[str, Any],
    item: dict[str, Any],
    prompt_template: PromptTemplate,
    adapter: ModelAdapter,
) -> dict[str, Any]:
    prompt = prompt_template.render(item)
    digest = compute_input_digest(
        item,
        prompt=prompt,
        prompt_template_digest=prompt_template.digest,
    )
    if digest != item["audit"]["input_digest"]:
        raise ValueError(f"Compiled input digest mismatch: {item['item_id']}")
    request = ModelRequest(
        item_id=str(item["item_id"]),
        prompt=prompt,
        allowed_choice_ids=tuple(item["model_input"]["choices"]),
        media=tuple(item["model_input"]["media"]),
        decoding_policy=str(
            (run_config.get("output_policy") or {}).get("decoding", "free_text_v1")
        ),
        language=str(run_config["prompt"]["language"]),
    )
    started_at = _now()
    start_ns = time.perf_counter_ns()
    retry_count = 0
    max_retries = int(run_config["model"]["max_retries"])
    retry_api_errors = bool(run_config["failure_policy"]["retry_retryable_api_errors"])
    response = None
    failure: AdapterError | None = None
    while True:
        try:
            response = adapter.generate(request)
            break
        except AdapterError as error:
            failure = error
            if not retry_api_errors or not error.retryable or retry_count >= max_retries:
                break
            retry_count += 1
        except Exception as error:  # Provider SDK failures must still produce a record.
            failure = AdapterError(str(error), code=type(error).__name__, retryable=False)
            break
    latency_ms = (time.perf_counter_ns() - start_ns) / 1_000_000
    finished_at = _now()
    base = {
        "schema_version": "1.0",
        "run_id": str(run_config["run_id"]),
        "item_id": str(item["item_id"]),
        "qa_id": str(item["qa_id"]),
        "response_type": str(item["model_input"]["response_type"]),
        "provider": str(run_config["model"]["provider"]),
        "model": str(run_config["model"]["name"]),
        "started_at": started_at,
        "finished_at": finished_at,
        "latency_ms": latency_ms,
        "retry_count": retry_count,
        "input_digest": str(item["audit"]["input_digest"]),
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
            "usage": _empty_usage(),
            "provider_request_id": None,
            "error": {
                "code": failure.code,
                "message": str(failure),
                "retryable": failure.retryable,
            },
        }
    if item["model_input"]["response_type"] == "free_text":
        raw_prediction = response.raw_response.strip()
        parsed_prediction = raw_prediction or None
        parse_status = "ok" if raw_prediction else "empty"
    else:
        parsed = parse_single_choice(response.raw_response, set(request.allowed_choice_ids))
        parsed_prediction = parsed.prediction
        parse_status = parsed.status
    return {
        **base,
        "status": "completed",
        "model_version": response.model_version,
        "prediction": parsed_prediction,
        "confidence": response.confidence,
        "raw_response": response.raw_response,
        "parse_status": parse_status,
        "usage": {**_empty_usage(), **response.usage},
        "provider_request_id": response.provider_request_id,
        "error": None,
    }


def _source_for(
    item: dict[str, Any], source_by_qa: dict[str, QaSourceRecord]
) -> QaSourceRecord:
    qa_id = str(item["qa_id"])
    try:
        return source_by_qa[qa_id]
    except KeyError as error:
        raise ValueError(f"Compiled item has no source QA: {qa_id}") from error


def _chain_order_key(source: QaSourceRecord, original_index: int) -> tuple[int, int, int]:
    cot = source.data.get("cot") or {}
    return (
        int(cot.get("stage_index", source.data.get("step", 0))),
        int(cot.get("stage_item_index", 0)),
        original_index,
    )


def _group_by_stage(
    items: list[dict[str, Any]], source_by_qa: dict[str, QaSourceRecord]
) -> list[list[dict[str, Any]]]:
    groups: list[list[dict[str, Any]]] = []
    current_index: int | None = None
    for item in items:
        source = _source_for(item, source_by_qa)
        cot = source.data.get("cot") or {}
        stage_index = int(cot.get("stage_index", source.data.get("step", 0)))
        if current_index != stage_index:
            groups.append([])
            current_index = stage_index
        groups[-1].append(item)
    return groups


def _conditioned_context(
    *,
    source: QaSourceRecord,
    selected_items: dict[str, dict[str, Any]],
    source_by_qa: dict[str, QaSourceRecord],
    completed_by_qa: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any] | None, list[dict[str, Any]], list[dict[str, Any]]]:
    context_ids = source.data.get("context_from") or []
    current_cot = source.data.get("cot") or {}
    current_index = int(current_cot.get("stage_index", source.data.get("step", 0)))
    prior_by_stage: dict[int, set[str]] = {}
    for candidate_id in selected_items:
        candidate = source_by_qa.get(candidate_id)
        if candidate is None or str(candidate.data.get("chain_id")) != str(source.data["chain_id"]):
            continue
        candidate_cot = candidate.data.get("cot") or {}
        candidate_index = int(candidate_cot.get("stage_index", candidate.data.get("step", 0)))
        if candidate_index < current_index:
            prior_by_stage.setdefault(candidate_index, set()).add(str(candidate_id))
    nearest_ids = prior_by_stage[max(prior_by_stage)] if prior_by_stage else set()
    if len(context_ids) != len(set(str(value) for value in context_ids)) or set(map(str, context_ids)) != nearest_ids:
        raise ValueError(f"Conditioned context must contain every item in the nearest prior stage: {source.qa_id}")
    if not context_ids:
        return None, [], []
    dependency_ids = [str(value) for value in (source.data.get("depends_on") or [])]
    if [str(value) for value in context_ids] != dependency_ids:
        raise ValueError(
            f"Conditioned context must equal the complete nearest dependency stage: {source.qa_id}"
        )
    bundle_items: list[dict[str, Any]] = []
    stages: set[str] = set()
    prior_visual_items: list[dict[str, Any]] = []
    prior_media: list[dict[str, Any]] = []
    state_audits: list[dict[str, Any]] = []
    for stage_item_number, context_id_value in enumerate(context_ids, start=1):
        context_id = str(context_id_value)
        if context_id not in selected_items:
            raise ValueError(
                f"Conditioned run omitted context QA {context_id} required by {source.qa_id}"
            )
        context_source = source_by_qa.get(context_id)
        if context_source is None:
            raise ValueError(f"Conditioned context has no source QA: {context_id}")
        if str(context_source.data["chain_id"]) != str(source.data["chain_id"]):
            raise ValueError(f"Conditioned context crosses chains: {source.qa_id} <- {context_id}")
        try:
            completed = completed_by_qa[context_id]
        except KeyError as error:
            raise ValueError(
                f"Conditioned context was not completed before {source.qa_id}: {context_id}"
            ) from error
        stage = record_stage(context_source.data)
        stages.add(stage)
        state_audits.append(copy.deepcopy(completed["audit"]))
        source_media_ids: list[str] = []
        # Every current question already receives its protocol media. Only
        # question-specific images travel with the prior-stage bundle.
        source_media = [
            media
            for media in completed["item"]["model_input"]["media"]
            if media.get("role") in _PRIOR_STAGE_IMAGE_ROLES
            and str(media.get("mime_type", "")).startswith("image/")
        ]
        item_media_records: list[dict[str, Any]] = []
        evidence_index = 0
        candidate_index = 0
        selected_media_id: str | None = None
        for media_number, media in enumerate(source_media, start=1):
            digest = str(media["content_digest"])
            stable_media_id = f"prior_q{stage_item_number:02d}_media_{media_number:04d}"
            source_media_ids.append(stable_media_id)
            if (
                media.get("role") == "choice"
                and media.get("choice_id") == completed["audit"]["displayed_answer_id"]
            ):
                selected_media_id = stable_media_id
            transported = copy.deepcopy(media)
            suffix = Path(str(media["upload_name"])).suffix.lower()
            if media.get("role") == "choice":
                candidate_index += 1
                upload_name = (
                    f"prior_q{stage_item_number:02d}_candidate_{candidate_index:02d}{suffix}"
                )
            else:
                evidence_index += 1
                upload_name = f"prior_q{stage_item_number:02d}_evidence_{evidence_index:03d}{suffix}"
            transported.update(
                {
                    "media_id": stable_media_id,
                    "role": "prior_stage_evidence",
                    "choice_id": None,
                    "upload_name": upload_name,
                }
            )
            item_media_records.append({
                "role": str(media["role"]), "sequence_index": int(media["sequence_index"]),
                "choice_id": media.get("choice_id"), "content_digest": digest,
                "upload_name": upload_name,
            })
            prior_media.append(transported)
        item_media_records.sort(key=lambda value: value["sequence_index"])
        audit = completed["audit"]
        state = completed["state"]
        projection = (context_source.data.get("cot") or {}).get("state_projection") or {}
        bundle_items.append({
            "source_qa_id": context_id,
            "output_key": str((context_source.data.get("cot") or {}).get("output_key") or context_id),
            "question_semantics": str(projection.get("state_key") or state["state_key"]),
            "mapping_id": str(audit["projection_id"]),
            "mapping_digest": str(audit["projection_digest"]),
            "statement": state["statement"],
            "status": state["status"],
            "parse_status": (str(completed.get("prediction", {}).get("parse_status", "unknown"))
                             if audit["answer_source"] == "model_prediction" else "not_applicable"),
            "response_status": (str(completed.get("prediction", {}).get("status", "unknown"))
                                if audit["answer_source"] == "model_prediction" else "gold_answer"),
            "media": item_media_records,
        })
        if source_media_ids:
            visual_item = {
                "source_qa_id": context_id,
                "media_role": "prior_stage_evidence",
                "media_ids": list(dict.fromkeys(source_media_ids)),
            }
            if selected_media_id is not None:
                visual_item["selected_media_id"] = selected_media_id
            prior_visual_items.append(visual_item)
    if len(stages) != 1:
        raise ValueError(f"Conditioned context mixes prior stages: {source.qa_id}")
    source_stage = next(iter(stages))
    if len({audit["answer_source"] for audit in state_audits}) != 1:
        raise ValueError(f"Conditioned bundle mixes answer sources: {source.qa_id}")
    package = {
        "schema_version": CONTEXT_PACKAGE_SCHEMA,
        "source_stage": source_stage,
        "semantic_stage_bundle": {
            "schema": STAGE_BUNDLE_SCHEMA,
            "chain_id": str(source.data["chain_id"]),
            "stage": source_stage,
            "answer_source": state_audits[0]["answer_source"],
            "items": bundle_items,
        },
        "prior_visual_bundle": {
            "transport": "multi_image",
            "items": prior_visual_items,
        },
    }
    return package, prior_media, state_audits


def _materialize_item(
    base_item: dict[str, Any],
    context: dict[str, Any] | None,
    prior_media: list[dict[str, Any]],
    prompt_template: PromptTemplate,
) -> dict[str, Any]:
    item = copy.deepcopy(base_item)
    item["model_input"]["conditioned_context"] = copy.deepcopy(context)
    current_media = item["model_input"]["media"]
    item["model_input"]["media"] = current_media + copy.deepcopy(prior_media)
    for sequence_index, media in enumerate(item["model_input"]["media"]):
        media["sequence_index"] = sequence_index
    item["audit"]["conditioned_context_digest"] = (
        canonical_digest(context) if context is not None else None
    )
    prompt = prompt_template.render(item)
    item["audit"]["input_digest"] = compute_input_digest(
        item,
        prompt=prompt,
        prompt_template_digest=prompt_template.digest,
    )
    return item


def _project_stage_state(
    *,
    mode: str,
    item: dict[str, Any],
    prediction: dict[str, Any],
    source: QaSourceRecord,
    run_config: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    policy = run_config["input_policy"]["choice_permutation"]
    permutation = build_choice_permutation(
        source.data,
        benchmark_version=str(run_config["benchmark"]["version"]),
        enabled=bool(policy["enabled"]),
        algorithm=str(policy["algorithm"]),
        version=str(policy["version"]),
        global_seed=str(policy["global_seed"]),
    )
    if permutation.permutation_id != item["audit"]["choice_permutation_id"]:
        raise ValueError(f"Choice permutation mismatch: {source.qa_id}")
    if mode == "model_conditioned":
        candidate = prediction.get("prediction")
        displayed_answer_id = (
            str(candidate)
            if prediction["status"] == "completed"
            and prediction["parse_status"] == "ok"
            and candidate in item["model_input"]["choices"]
            else None
        )
    else:
        displayed_answer_id = permutation.displayed_answer(str(source.data["answer"]))
    state, audit = project_semantic_state(
        row=source.data,
        language=str(run_config["prompt"]["language"]),
        answer_source="model_prediction" if mode == "model_conditioned" else "gold_answer",
        displayed_answer_id=displayed_answer_id,
        permutation=permutation,
    )
    if str(run_config["benchmark"]["version"]) == "1.5" and source.data.get("protocol") == "P2":
        _validate_p2_projection_statement(state.get("statement"))
    return state, audit


def _validate_p2_projection_statement(statement: str | None) -> None:
    """Reject known prefix/EOS hints; release-wide semantic audit is still required."""
    if statement is None:
        return
    lowered = statement.casefold()
    forbidden = (
        "up to the current", "until the current", "video segment", "prefix",
        "truncated", "future", "end of stream", "end of the video", "remaining frames",
        "截至当前", "视频片段", "前缀", "截断", "未来", "剩余帧", "序列结束", "视频结束",
    )
    if any(term in lowered for term in forbidden):
        raise ValueError("P2 state projection contains a prohibited truncation or future hint")


def _persist_prediction(
    prediction: dict[str, Any], prediction_handle: Any, failure_handle: Any
) -> None:
    prediction_handle.write(json.dumps(prediction, ensure_ascii=False, separators=(",", ":")) + "\n")
    prediction_handle.flush()
    if prediction["status"] != "completed" or prediction["parse_status"] != "ok":
        failure_handle.write(json.dumps(prediction, ensure_ascii=False, separators=(",", ":")) + "\n")
        failure_handle.flush()


def _load_resume_prefix(
    *,
    repo_root: Path,
    run_config: dict[str, Any],
    items: list[dict[str, Any]],
    predictions_path: Path,
    failures_path: Path,
    resume: bool,
) -> list[dict[str, Any]]:
    predictions = _load_existing_outputs(
        repo_root=repo_root,
        run_config=run_config,
        predictions_path=predictions_path,
        failures_path=failures_path,
        resume=resume,
    )
    if len(predictions) > len(items):
        raise ValueError("Existing predictions exceed compiled input count")
    for item, prediction in zip(items, predictions):
        _validate_resume_prediction(run_config, item, prediction)
    return predictions


def _validate_unique_items(repo_root: Path, items: list[dict[str, Any]]) -> None:
    seen_items: set[str] = set()
    for item in items:
        validate_contract(repo_root, "eval_item", item)
        item_id = str(item["item_id"])
        if item_id in seen_items:
            raise ValueError(f"Duplicate item_id in compiled inputs: {item_id}")
        seen_items.add(item_id)


def _load_existing_outputs(
    *,
    repo_root: Path,
    run_config: dict[str, Any],
    predictions_path: Path,
    failures_path: Path,
    resume: bool,
) -> list[dict[str, Any]]:
    predictions_exist = predictions_path.exists()
    failures_exist = failures_path.exists()
    if not resume:
        if predictions_exist or failures_exist:
            raise FileExistsError("Prediction outputs already exist; use a new run directory")
        return []
    if predictions_exist != failures_exist:
        raise ValueError("Resume requires predictions and failures outputs to both exist or both be absent")
    if not predictions_exist:
        return []
    predictions = _read_jsonl(predictions_path)
    failures = _read_jsonl(failures_path)
    for prediction in predictions:
        validate_contract(repo_root, "prediction", prediction)
        if str(prediction["run_id"]) != str(run_config["run_id"]):
            raise ValueError("Existing prediction belongs to a different run")
    expected_failures = [
        prediction
        for prediction in predictions
        if prediction["status"] != "completed" or prediction["parse_status"] != "ok"
    ]
    if failures != expected_failures:
        raise ValueError("Existing failures are inconsistent with predictions")
    return predictions


def _validate_resume_prediction(
    run_config: dict[str, Any],
    item: dict[str, Any],
    prediction: dict[str, Any],
) -> None:
    if str(prediction["run_id"]) != str(run_config["run_id"]):
        raise ValueError("Existing prediction belongs to a different run")
    if str(prediction["item_id"]) != str(item["item_id"]):
        raise ValueError("Existing predictions are not a strict prefix of compiled inputs")
    if str(prediction["qa_id"]) != str(item["qa_id"]):
        raise ValueError("Existing prediction QA differs from compiled input")
    if str(prediction["input_digest"]) != str(item["audit"]["input_digest"]):
        raise ValueError("Existing prediction input digest differs from compiled input")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"JSONL row is not an object: {path}:{line_number}")
            rows.append(value)
    return rows


def _write_jsonl_atomically(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    temporary = path.with_name(f"{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    temporary.replace(path)


def _empty_usage() -> dict[str, None]:
    return {
        "input_tokens": None,
        "output_tokens": None,
        "total_tokens": None,
        "cached_input_tokens": None,
    }


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
