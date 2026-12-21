"""Evaluator-only scoring for stateless benchmark runs."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from usvqa.runtime.benchmark_loader import BenchmarkLoader, QaSourceRecord
from usvqa.runtime.permutation import build_choice_permutation
from usvqa.runtime.schemas import validate_contract

from .aggregation import aggregate_entries, build_breakdowns


def score_run(
    *,
    repo_root: Path,
    run_config: dict[str, Any],
    items: Iterable[dict[str, Any]],
    predictions: Iterable[dict[str, Any]],
    loader: BenchmarkLoader,
    run_dir: Path,
) -> dict[str, Any]:
    validate_contract(repo_root, "run_config", run_config)
    if run_config["benchmark"]["qa_source_digest"] != loader.qa_source_digest():
        raise ValueError("Formal QA source digest differs from RunConfig")
    return _score_with_sources(
        repo_root=repo_root,
        run_config=run_config,
        items=items,
        predictions=predictions,
        source_by_qa=loader.records_by_qa_id(run_config["selection"]["datasets"]),
        run_dir=run_dir,
    )


def score_runtime_run(
    *,
    repo_root: Path,
    run_config: dict[str, Any],
    items: Iterable[dict[str, Any]],
    predictions: Iterable[dict[str, Any]],
    source_by_qa: dict[str, QaSourceRecord],
    run_dir: Path,
    allow_existing: bool = False,
) -> dict[str, Any]:
    """Score dynamically materialized QA using their evaluator-owned sources."""
    validate_contract(repo_root, "run_config", run_config)
    return _score_with_sources(
        repo_root=repo_root,
        run_config=run_config,
        items=items,
        predictions=predictions,
        source_by_qa=source_by_qa,
        run_dir=run_dir,
        allow_existing=allow_existing,
    )


def _score_with_sources(
    *,
    repo_root: Path,
    run_config: dict[str, Any],
    items: Iterable[dict[str, Any]],
    predictions: Iterable[dict[str, Any]],
    source_by_qa: dict[str, QaSourceRecord],
    run_dir: Path,
    allow_existing: bool = False,
) -> dict[str, Any]:
    item_rows = list(items)
    prediction_rows = list(predictions)
    prediction_by_item = _index_predictions(repo_root, prediction_rows)
    extra_predictions = sorted(set(prediction_by_item) - {str(item["item_id"]) for item in item_rows})
    if extra_predictions:
        raise ValueError(f"Predictions contain unknown item_ids: {extra_predictions[:5]}")
    entries = [
        _score_item(item, prediction_by_item.get(str(item["item_id"])), source_by_qa, run_config)
        for item in item_rows
    ]
    primary_entries = _primary_scoring_entries(entries, run_config)
    counts, overall_metrics = aggregate_entries(primary_entries)
    breakdowns = build_breakdowns(entries)
    protocol_metrics: dict[str, dict[str, float | None]] = {}
    for protocol in sorted({entry["protocol"] for entry in primary_entries}):
        _, metrics = aggregate_entries(
            [entry for entry in primary_entries if entry["protocol"] == protocol]
        )
        protocol_metrics[protocol] = metrics
    for track in sorted(
        {entry["p4_track"] for entry in primary_entries if entry["p4_track"]}
    ):
        _, metrics = aggregate_entries(
            [entry for entry in primary_entries if entry["p4_track"] == track]
        )
        protocol_metrics[track] = metrics
    metrics_result = {
        "schema_version": "1.0",
        "run_id": str(run_config["run_id"]),
        "benchmark_version": str(run_config["benchmark"]["version"]),
        "generated_at": _now(),
        "counts": counts,
        "metrics": overall_metrics,
        "breakdowns": breakdowns,
        "protocol_metrics": protocol_metrics,
        "resource_usage": _resource_usage(prediction_rows, run_config),
        "artifacts": {
            "run_config": "run_config.yaml",
            "compiled_inputs": "compiled_inputs.jsonl",
            "predictions": "predictions.jsonl",
            "failures": "failures.jsonl",
            "slices_report": "slices.csv",
            "report": "report.md",
        },
    }
    identity = run_config["benchmark"].get("identity")
    if identity is not None:
        metrics_result["identity"] = dict(identity)
    validate_contract(repo_root, "metric_result", metrics_result)
    _write_outputs(run_dir, metrics_result, allow_existing=allow_existing)
    return metrics_result


def _primary_scoring_entries(
    entries: list[dict[str, Any]], run_config: dict[str, Any]
) -> list[dict[str, Any]]:
    is_formal_runtime_p3 = (
        run_config.get("schema_version") == "2.0"
        and run_config["selection"]["protocols"] == ["P3"]
        and bool(run_config["benchmark"].get("dynamic_qa_source"))
    )
    if not entries or not is_formal_runtime_p3:
        return entries
    missing_outcomes = [
        entry["qa_id"] for entry in entries if not entry["p3_gate_outcome"]
    ]
    if missing_outcomes:
        raise ValueError(
            "Formal P3 S-chain items are missing gate outcomes: "
            f"{missing_outcomes[:5]}"
        )
    return [
        entry
        for entry in entries
        if entry["p3_gate_outcome"] in {"exact_onset", "detected_with_delay"}
    ]


def _score_item(
    item: dict[str, Any],
    prediction: dict[str, Any] | None,
    source_by_qa: dict[str, QaSourceRecord],
    run_config: dict[str, Any],
) -> dict[str, Any]:
    qa_id = str(item["qa_id"])
    try:
        source = source_by_qa[qa_id]
    except KeyError as error:
        raise ValueError(f"Compiled item has no formal source QA: {qa_id}") from error
    if item["audit"]["source_record_digest"] != source.source_digest:
        raise ValueError(f"Source record digest mismatch: {qa_id}")
    if source.data.get("response_type") == "free_text":
        raise NotImplementedError(
            "Free-text predictions require a dedicated evaluator-only rubric/judge pipeline; "
            "choice accuracy scoring is not applicable"
        )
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
        raise ValueError(f"Choice permutation mismatch: {qa_id}")
    gold = permutation.displayed_answer(str(source.data["answer"]))
    predicted: str | None = None
    failure_kind: str | None = None
    if prediction is None:
        failure_kind = "missing"
    else:
        if prediction["qa_id"] != qa_id:
            raise ValueError(f"Prediction qa_id mismatch for item {item['item_id']}")
        if prediction["input_digest"] != item["audit"]["input_digest"]:
            raise ValueError(f"Prediction input digest mismatch: {item['item_id']}")
        if prediction["status"] == "failed":
            failure_kind = "api"
        elif prediction["parse_status"] != "ok":
            failure_kind = "parse"
        else:
            predicted = str(prediction["prediction"])
    return {
        "item_id": str(item["item_id"]),
        "qa_id": qa_id,
        "dataset": str(item["routing"]["dataset"]),
        "protocol": str(item["routing"]["protocol"]),
        "stage": str(item["routing"]["stage"]),
        "template_id": str(source.data["template_id"]),
        "p4_track": source.data.get("query", {}).get("p4_track"),
        "p3_gate_outcome": source.data.get("p3_gate_outcome"),
        "eligibility_status": source.data.get("eligibility_status"),
        "gold": gold,
        "predicted": predicted,
        "correct": predicted == gold,
        "failure_kind": failure_kind,
        "prediction": prediction,
    }


def _index_predictions(
    repo_root: Path, predictions: list[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for prediction in predictions:
        validate_contract(repo_root, "prediction", prediction)
        item_id = str(prediction["item_id"])
        if item_id in result:
            raise ValueError(f"Duplicate prediction item_id: {item_id}")
        result[item_id] = prediction
    return result


def _resource_usage(
    predictions: list[dict[str, Any]], run_config: dict[str, Any]
) -> dict[str, Any]:
    input_tokens = _sum_optional(predictions, "input_tokens")
    output_tokens = _sum_optional(predictions, "output_tokens")
    cached_tokens = _sum_optional(predictions, "cached_input_tokens")
    pricing = run_config["model"]["pricing"]
    requests = len(predictions) + sum(int(row["retry_count"]) for row in predictions)
    amount: float | None = None
    if input_tokens is not None and output_tokens is not None:
        input_rate = pricing["input_per_million_tokens"]
        output_rate = pricing["output_per_million_tokens"]
        per_request = pricing["per_request"]
        if input_rate is not None and output_rate is not None and per_request is not None:
            cached = cached_tokens or 0
            cached_rate = pricing["cached_input_per_million_tokens"]
            if cached == 0 or cached_rate is not None:
                amount = (
                    max(0, input_tokens - cached) * float(input_rate) / 1_000_000
                    + cached * float(cached_rate or 0) / 1_000_000
                    + output_tokens * float(output_rate) / 1_000_000
                    + requests * float(per_request)
                )
    return {
        "requests": requests,
        "retries": sum(int(row["retry_count"]) for row in predictions),
        "latency_ms_total": sum(float(row["latency_ms"]) for row in predictions),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "estimated_cost": {
            "currency": pricing["currency"] if amount is not None else None,
            "amount": amount,
        },
    }


def _sum_optional(predictions: list[dict[str, Any]], field: str) -> int | None:
    values = [row["usage"][field] for row in predictions]
    if not values or any(value is None for value in values):
        return None
    return sum(int(value) for value in values)


def _write_outputs(
    run_dir: Path, result: dict[str, Any], *, allow_existing: bool = False
) -> None:
    metrics_path = run_dir / "metrics.json"
    slices_path = run_dir / "slices.csv"
    report_path = run_dir / "report.md"
    for path in (metrics_path, slices_path, report_path):
        if path.exists() and not allow_existing:
            raise FileExistsError(f"Score output already exists: {path}")
    metrics_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with slices_path.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "dimension",
            "value",
            "selected_items",
            "correct_items",
            "accuracy",
            "macro_f1",
            "api_failures",
            "parse_failures",
            "missing_predictions",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for breakdown in result["breakdowns"]:
            dimension, value = next(iter(breakdown["dimensions"].items()))
            writer.writerow(
                {
                    "dimension": dimension,
                    "value": value,
                    "selected_items": breakdown["counts"]["selected_items"],
                    "correct_items": breakdown["counts"]["correct_items"],
                    "accuracy": breakdown["metrics"]["accuracy"],
                    "macro_f1": breakdown["metrics"]["macro_f1"],
                    "api_failures": breakdown["counts"]["api_failures"],
                    "parse_failures": breakdown["counts"]["parse_failures"],
                    "missing_predictions": breakdown["counts"]["missing_predictions"],
                }
            )
    counts = result["counts"]
    metrics = result["metrics"]
    report_path.write_text(
        "\n".join(
            [
                f"# Run {result['run_id']}",
                "",
                f"- Selected items: {counts['selected_items']}",
                f"- Correct items: {counts['correct_items']}",
                f"- Accuracy: {_format_metric(metrics['accuracy'])}",
                f"- Macro F1: {_format_metric(metrics['macro_f1'])}",
                f"- API failures: {counts['api_failures']}",
                f"- Parse failures: {counts['parse_failures']}",
                f"- Missing predictions: {counts['missing_predictions']}",
                "",
            ]
        ),
        encoding="utf-8",
    )


def _format_metric(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
