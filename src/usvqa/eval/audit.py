"""Read-only validation of compiled run artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from usvqa.runtime.benchmark_loader import BenchmarkLoader, QaSourceRecord
from usvqa.runtime.hashing import sha256_file
from usvqa.runtime.input_compiler import compute_input_digest
from usvqa.runtime.schemas import ContractError, validate_contract
from usvqa.runtime.visibility import audit_eval_item

from .prompts import PromptTemplate


def audit_run(
    *,
    repo_root: Path,
    run_config: dict[str, Any],
    items: list[dict[str, Any]],
    predictions: list[dict[str, Any]] | None,
    metrics: dict[str, Any] | None,
    loader: BenchmarkLoader,
    prompt_template: PromptTemplate,
    gate_skips: list[dict[str, Any]] | None = None,
    source_by_qa: dict[str, QaSourceRecord] | None = None,
) -> list[str]:
    errors: list[str] = []
    try:
        validate_contract(repo_root, "run_config", run_config)
    except ContractError as error:
        errors.append(str(error))
        return errors
    if source_by_qa is None:
        if loader.qa_source_digest() != run_config["benchmark"]["qa_source_digest"]:
            errors.append("qa_source_digest differs from current formal QA files")
        sources = loader.records_by_qa_id(run_config["selection"]["datasets"])
    else:
        sources = source_by_qa
    item_ids: set[str] = set()
    item_by_id: dict[str, dict[str, Any]] = {}
    for item in items:
        try:
            validate_contract(repo_root, "eval_item", item)
        except ContractError as error:
            errors.append(str(error))
            continue
        item_id = str(item["item_id"])
        if item_id in item_ids:
            errors.append(f"duplicate compiled item_id: {item_id}")
        item_ids.add(item_id)
        item_by_id[item_id] = item
        source = sources.get(str(item["qa_id"]))
        if source is None:
            errors.append(f"compiled item has no source QA: {item['qa_id']}")
            continue
        if source.source_digest != item["audit"]["source_record_digest"]:
            errors.append(f"source_record_digest mismatch: {item_id}")
        errors.extend(f"{item_id}: {error}" for error in audit_eval_item(item, source.data, repo_root=repo_root))
        prompt = prompt_template.render(item)
        digest = compute_input_digest(
            item,
            prompt=prompt,
            prompt_template_digest=prompt_template.digest,
        )
        if digest != item["audit"]["input_digest"]:
            errors.append(f"input_digest mismatch: {item_id}")
        for media in item["model_input"]["media"]:
            path = repo_root / media["path"]
            if path.is_file() and sha256_file(path) != media["content_digest"]:
                errors.append(f"media content_digest mismatch: {media['path']}")
    if predictions is not None:
        prediction_ids: set[str] = set()
        for prediction in predictions:
            try:
                validate_contract(repo_root, "prediction", prediction)
            except ContractError as error:
                errors.append(str(error))
                continue
            item_id = str(prediction["item_id"])
            if item_id in prediction_ids:
                errors.append(f"duplicate prediction item_id: {item_id}")
            prediction_ids.add(item_id)
        if gate_skips:
            errors.append("Gate-excluded P4 items must not appear in materialized inputs")
        missing = sorted(item_ids - prediction_ids)
        extra = sorted(prediction_ids - item_ids)
        if missing:
            errors.append(f"missing predictions: {len(missing)}")
        if extra:
            errors.append(f"predictions for unknown items: {len(extra)}")
    if metrics is not None:
        is_runtime_p3 = (
            run_config["selection"]["protocols"] == ["P3"]
            and bool(run_config["benchmark"].get("dynamic_qa_source"))
        )
        if run_config["benchmark"].get("release_root") and not is_runtime_p3:
            if metrics.get("schema_version") != "usvqa.release_metric_result.v1":
                errors.append("release run metrics have an unexpected schema_version")
            if not isinstance(metrics.get("overall"), dict):
                errors.append("release run metrics are missing the overall breakdown")
            elif metrics["overall"].get("item_count") != len(items):
                errors.append("release metrics item_count differs from audited scoring inputs")
        else:
            try:
                validate_contract(repo_root, "metric_result", metrics)
            except ContractError as error:
                errors.append(str(error))
    return errors
