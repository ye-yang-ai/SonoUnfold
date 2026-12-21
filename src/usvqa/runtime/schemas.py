"""Load and validate the frozen runtime JSON schemas."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker


SCHEMA_FILES = {
    "benchmark_identity": "benchmark_identity.schema.json",
    "provider_config": "provider_config.schema.json",
    "model_config": "model_config.schema.json",
    "suite_config": "suite_config.schema.json",
    "selection_manifest": "selection_manifest.schema.json",
    "experiment_manifest": "experiment_manifest.schema.json",
    "p3_instance": "p3_instance.schema.json",
    "qa_record": "qa_record.schema.json",
    "eval_item": "eval_item.schema.json",
    "prediction": "prediction.schema.json",
    "run_config": "run_config.schema.json",
    "metric_result": "metric_result.schema.json",
    "p3_gate_item": "p3_gate_item.schema.json",
    "p3_gate_trace": "p3_gate_trace.schema.json",
    "p3_gate_result": "p3_gate_result.schema.json",
    "p3_gate_metric": "p3_gate_metric.schema.json",
    "p3_gate_metrics_summary": "p3_gate_metrics_summary.schema.json",
    "p3_gate_migration_registry": "p3_gate_migration_registry.schema.json",
    "conditioned_context_audit": "conditioned_context_audit.schema.json",
    "split_assignment": "split_assignment.schema.json",
    "split_manifest": "split_manifest.schema.json",
    "test_partition_config": "test_partition_config.schema.json",
    "test_partition_manifest": "test_partition_manifest.schema.json",
}


class ContractError(ValueError):
    """Raised when a runtime artifact violates a frozen contract."""


@lru_cache(maxsize=16)
def _validator(schema_path: str) -> Draft202012Validator:
    path = Path(schema_path)
    schema = json.loads(path.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema, format_checker=FormatChecker())


def schema_path(repo_root: Path, contract: str) -> Path:
    try:
        filename = SCHEMA_FILES[contract]
    except KeyError as error:
        raise KeyError(f"Unknown runtime contract: {contract}") from error
    return repo_root / "configs" / "eval" / "schemas" / filename


def validate_contract(repo_root: Path, contract: str, value: dict[str, Any]) -> None:
    validator = _validator(str(schema_path(repo_root, contract).resolve()))
    errors = sorted(validator.iter_errors(value), key=lambda error: list(error.absolute_path))
    if not errors and contract == "run_config" and value.get("schema_version") == "2.0":
        identity = value["benchmark"]["identity"]
        if identity["git_commit"] != value["code"]["git_commit"]:
            raise ContractError("run_config identity git_commit differs from code.git_commit")
        if identity["selection_digest"] != value["selection"]["selection_digest"]:
            raise ContractError("run_config identity selection_digest differs from selection")
    if not errors:
        return
    details = []
    for error in errors[:12]:
        location = ".".join(str(part) for part in error.absolute_path) or "<root>"
        details.append(f"{location}: {error.message}")
    if len(errors) > len(details):
        details.append(f"... and {len(errors) - len(details)} more errors")
    raise ContractError(f"{contract} contract validation failed: " + "; ".join(details))
