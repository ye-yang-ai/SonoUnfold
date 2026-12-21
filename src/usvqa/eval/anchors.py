"""Load and verify Direct first-stage artifacts used by Model-conditioned runs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from usvqa.runtime.hashing import canonical_digest, sha256_file
from usvqa.runtime.schemas import validate_contract
from usvqa.runtime.benchmark_loader import QaSourceRecord, is_chain_anchor_record

from .config import load_jsonl, load_run_config
from .runner import p4_w1_allows_progress


@dataclass(frozen=True)
class DirectAnchorArtifacts:
    metadata: dict[str, Any]
    items: list[dict[str, Any]]
    predictions_by_item_id: dict[str, dict[str, Any]]
    eligible_chain_ids: frozenset[str]


def select_gold_anchor_items(
    *,
    compiled_items: list[dict[str, Any]],
    downstream_items: list[dict[str, Any]],
    source_by_qa: dict[str, QaSourceRecord],
) -> list[dict[str, Any]]:
    """Return the true chain root for every gold-conditioned chain."""
    downstream_chains = {
        str(item["routing"]["chain_id"]) for item in downstream_items
    }
    anchor_items: list[dict[str, Any]] = []
    anchor_chains: set[str] = set()
    for item in compiled_items:
        qa_id = str(item["qa_id"])
        source = source_by_qa.get(qa_id)
        if source is None:
            raise ValueError(f"Compiled anchor source is missing: {qa_id}")
        chain_id = str(source.data["chain_id"])
        if chain_id not in downstream_chains or not is_chain_anchor_record(source.data):
            continue
        if chain_id in anchor_chains:
            raise ValueError(f"Conditioned chain has multiple roots: {chain_id}")
        anchor_items.append(item)
        anchor_chains.add(chain_id)
    missing = downstream_chains - anchor_chains
    if missing:
        raise ValueError(
            f"Gold-conditioned chains are missing roots: {sorted(missing)[:5]}"
        )
    return anchor_items


def load_direct_anchor(
    *,
    repo_root: Path,
    run_dir: Path,
    protocol: str,
    model_profile_digest: str,
    selection_digest: str,
    source_by_qa: dict[str, QaSourceRecord],
    expected_identity: dict[str, Any],
    expected_input_policy: dict[str, Any],
    expected_language: str,
    expected_metadata: dict[str, Any] | None = None,
) -> DirectAnchorArtifacts:
    """Return each chain's Direct root records after validating provenance."""
    repo_root = repo_root.resolve()
    run_dir = run_dir.resolve()
    if not run_dir.is_relative_to(repo_root):
        raise ValueError("Direct anchor run must stay below the repository")
    manifest_path = run_dir / "run_manifest.json"
    config_path = run_dir / "run_config.yaml"
    inputs_path = run_dir / "compiled_inputs.jsonl"
    predictions_path = run_dir / "predictions.jsonl"
    audit_path = run_dir / "audit_report.json"
    for path in (manifest_path, config_path, inputs_path, predictions_path, audit_path):
        if not path.is_file():
            raise FileNotFoundError(f"Direct anchor artifact is missing: {path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("status") != "completed":
        raise ValueError("Model-conditioned preparation requires a completed Direct run")
    config = load_run_config(repo_root, run_dir)
    if config["prompt"]["reasoning_mode"] != "direct":
        raise ValueError("Anchor run is not Direct")
    if config["selection"]["protocols"] != [protocol]:
        raise ValueError("Direct anchor protocol differs from the target run")
    if config["selection"]["selection_digest"] != selection_digest:
        raise ValueError("Direct anchor selection differs from the target run")
    if config["model"].get("profile_digest") != model_profile_digest:
        raise ValueError("Direct anchor model profile differs from the target run")
    if config["prompt"]["language"] != expected_language:
        raise ValueError("Direct anchor language differs from the target run")
    if config["input_policy"] != expected_input_policy:
        raise ValueError("Direct anchor input policy differs from the target run")
    identity_keys = (
        "benchmark_version", "data_release_digest", "schema_digest",
        "prompt_bundle_digest", "selection_digest", "scorer_digest",
    )
    anchor_identity = config["benchmark"]["identity"]
    if any(anchor_identity[key] != expected_identity[key] for key in identity_keys):
        raise ValueError("Direct anchor benchmark identity differs from the target run")

    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if not isinstance(audit, dict) or audit.get("status") != "passed":
        raise ValueError("Direct anchor does not have a passed audit report")
    if audit.get("run_id") != config["run_id"]:
        raise ValueError("Direct anchor audit report belongs to another run")
    required_audited = {
        "run_manifest.json": manifest_path,
        "run_config.yaml": config_path,
        "compiled_inputs.jsonl": inputs_path,
        "predictions.jsonl": predictions_path,
    }
    audited_digests = audit.get("artifact_digests") or {}
    for name, path in required_audited.items():
        if audited_digests.get(name) != sha256_file(path):
            raise ValueError(f"Direct anchor artifact is not covered by its passed audit: {name}")

    all_items = load_jsonl(inputs_path)
    predictions = load_jsonl(predictions_path)
    prediction_by_item = {str(row["item_id"]): row for row in predictions}
    if len(prediction_by_item) != len(predictions):
        raise ValueError("Direct anchor predictions contain duplicate item IDs")
    anchor_items = [
        item
        for item in all_items
        if (
            (source := source_by_qa.get(str(item["qa_id"]))) is not None
            and is_chain_anchor_record(source.data)
        )
    ]
    if not anchor_items:
        raise ValueError("Direct anchor contains no chain-root items")
    for item in anchor_items:
        validate_contract(repo_root, "eval_item", item)
        qa_id = str(item["qa_id"])
        source = source_by_qa.get(qa_id)
        if source is None:
            raise ValueError(f"Direct anchor QA is absent from the target release: {qa_id}")
        if item["audit"]["source_record_digest"] != source.source_digest:
            raise ValueError(f"Direct anchor source record differs from the target release: {qa_id}")
        if str(item["routing"]["chain_id"]) != str(source.data["chain_id"]):
            raise ValueError(f"Direct anchor chain identity mismatch: {qa_id}")
    missing = [
        str(item["item_id"])
        for item in anchor_items
        if str(item["item_id"]) not in prediction_by_item
    ]
    if missing:
        raise ValueError(f"Direct anchor is missing first-stage predictions: {missing[:5]}")
    for item in anchor_items:
        prediction = prediction_by_item[str(item["item_id"])]
        validate_contract(repo_root, "prediction", prediction)
        if prediction["run_id"] != config["run_id"]:
            raise ValueError(f"Direct anchor prediction run_id mismatch: {item['item_id']}")
        if prediction["qa_id"] != item["qa_id"]:
            raise ValueError(f"Direct anchor prediction qa_id mismatch: {item['item_id']}")
        if prediction["input_digest"] != item["audit"]["input_digest"]:
            raise ValueError(f"Direct anchor prediction input digest mismatch: {item['item_id']}")

    eligible_chain_ids = frozenset(
        str(item["routing"]["chain_id"])
        for item in anchor_items
        if protocol != "P4"
        or p4_w1_allows_progress(item, prediction_by_item[str(item["item_id"])])
    )
    anchor_stages = sorted({str(item["routing"]["stage"]) for item in anchor_items})
    metadata = {
        "run_id": str(config["run_id"]),
        "run_dir": run_dir.relative_to(repo_root).as_posix(),
        "run_config_digest": sha256_file(config_path),
        "compiled_inputs_digest": sha256_file(inputs_path),
        "predictions_digest": sha256_file(predictions_path),
        "anchor_stage": anchor_stages[0] if len(anchor_stages) == 1 else "chain_first",
        "eligible_chain_ids_digest": canonical_digest(sorted(eligible_chain_ids)),
        "selection_digest": selection_digest,
        "anchor_items_digest": _anchor_items_digest(anchor_items),
        "audit_report_digest": sha256_file(audit_path),
    }
    if config["selection"].get("p3_gate_run_digest"):
        metadata["p3_gate_run_digest"] = str(config["selection"]["p3_gate_run_digest"])
    if expected_metadata is not None and metadata != expected_metadata:
        raise ValueError("Direct anchor artifacts changed after Model run preparation")
    return DirectAnchorArtifacts(
        metadata=metadata,
        items=anchor_items,
        predictions_by_item_id=prediction_by_item,
        eligible_chain_ids=eligible_chain_ids,
    )


def gold_anchor_metadata(path: Path, items: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "inputs_digest": sha256_file(path),
        "items_digest": _anchor_items_digest(items),
        "item_count": len(items),
    }


def load_gold_anchor(
    *,
    repo_root: Path,
    run_dir: Path,
    source_by_qa: dict[str, QaSourceRecord],
    protocol: str,
) -> list[dict[str, Any]]:
    manifest_path = run_dir / "run_manifest.json"
    inputs_path = run_dir / "anchor_inputs.jsonl"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    metadata = manifest.get("gold_anchor") if isinstance(manifest, dict) else None
    if not isinstance(metadata, dict):
        raise ValueError("Gold-conditioned run manifest is missing gold anchor metadata")
    items = load_jsonl(inputs_path)
    if metadata != gold_anchor_metadata(inputs_path, items):
        raise ValueError("Gold anchor artifact changed after run preparation")
    for item in items:
        validate_contract(repo_root, "eval_item", item)
        if item["audit"]["reasoning_mode"] != "gold_conditioned":
            raise ValueError(f"Gold anchor has the wrong reasoning mode: {item['item_id']}")
        source = source_by_qa.get(str(item["qa_id"]))
        if source is None or item["audit"]["source_record_digest"] != source.source_digest:
            raise ValueError(f"Gold anchor source identity mismatch: {item['qa_id']}")
        if not is_chain_anchor_record(source.data):
            raise ValueError(f"Gold anchor must be a chain root: {item['item_id']}")
    return items


def _anchor_items_digest(items: list[dict[str, Any]]) -> str:
    return canonical_digest([
        {
            "item_id": str(item["item_id"]),
            "qa_id": str(item["qa_id"]),
            "chain_id": str(item["routing"]["chain_id"]),
            "stage": str(item["routing"]["stage"]),
            "input_digest": str(item["audit"]["input_digest"]),
            "source_record_digest": str(item["audit"]["source_record_digest"]),
        }
        for item in items
    ])
