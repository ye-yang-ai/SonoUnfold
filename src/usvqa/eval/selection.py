"""Build and verify frozen test.en selections from a verified release."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from usvqa.release.runtime import load_verified_release_manifest
from usvqa.runtime.hashing import canonical_digest
from usvqa.runtime.schemas import validate_contract


PER_PROTOCOL_POLICY = "deterministic_per_protocol_release_order"
PER_DATASET_POLICY = "deterministic_per_dataset_max_protocol_coverage"


def _selection_limits(spec: dict[str, Any]) -> tuple[int | None, int | None]:
    policy = str(spec["policy"])
    maximum = spec.get("max_samples_per_protocol")
    maximum_per_dataset = spec.get("max_samples_per_dataset")
    if policy == PER_PROTOCOL_POLICY:
        if maximum_per_dataset is not None:
            raise ValueError(
                "Per-protocol selection cannot set max_samples_per_dataset"
            )
    elif policy == PER_DATASET_POLICY:
        if maximum_per_dataset is None:
            raise ValueError(
                "Per-dataset selection requires max_samples_per_dataset"
            )
        if maximum is not None:
            raise ValueError(
                "Per-dataset selection cannot set max_samples_per_protocol"
            )
    else:
        raise ValueError(f"Unsupported selection policy: {policy}")
    return maximum, maximum_per_dataset


def build_selection_manifest(
    *, repo_root: Path, release_root: Path, suite: dict[str, Any], language: str = "en"
) -> dict[str, Any]:
    if language != "en" or suite.get("languages") != ["en"]:
        raise ValueError("Active evaluation suites are English-only")
    allowed_statuses = tuple(suite["release_policy"]["allowed_statuses"])
    release = load_verified_release_manifest(
        release_root, allowed_statuses=allowed_statuses
    )
    if release.get("split") != suite.get("split") or release.get("split") != "test":
        raise ValueError("Active evaluation suites require a test release")

    spec = suite["selection"]
    dataset_set = set(spec["datasets"])
    protocol_set = set(spec["protocols"])
    stage_set = set(spec["stages"])
    response_set = set(spec["response_types"])
    questions = [
        row
        for row in _read_jsonl(release_root / "questions/test.en.jsonl")
        if row.get("dataset_id") in dataset_set
        and row.get("protocol") in protocol_set
        and row.get("stage") in stage_set
        and row.get("response_type") in response_set
    ]
    p3_rows = [
        row
        for row in _read_jsonl(release_root / "protocols/p3.en.jsonl")
        if "P3" in protocol_set and row.get("dataset_id") in dataset_set
    ]
    maximum, maximum_per_dataset = _selection_limits(spec)
    if maximum_per_dataset is not None:
        protocols_by_sample: dict[str, set[str]] = {}
        dataset_by_sample: dict[str, str] = {}
        for row in [*questions, *p3_rows]:
            sample_id = str(row["sample_id"])
            dataset_by_sample[sample_id] = str(row["dataset_id"])
            protocol = "P3" if "p3_id" in row else str(row["protocol"])
            protocols_by_sample.setdefault(sample_id, set()).add(protocol)
        sample_ids = []
        for dataset_id in spec["datasets"]:
            candidates = [
                sample_id
                for sample_id, candidate_dataset in dataset_by_sample.items()
                if candidate_dataset == dataset_id
            ]
            candidates.sort(key=lambda value: (-len(protocols_by_sample[value]), value))
            if not candidates:
                raise ValueError(f"Suite selection produced no {dataset_id} records")
            sample_ids.extend(candidates[: int(maximum_per_dataset)])
        sample_ids = sorted(sample_ids)
    else:
        samples_by_protocol: dict[str, list[str]] = {}
        for protocol in spec["protocols"]:
            rows = p3_rows if protocol == "P3" else [
                row for row in questions if row.get("protocol") == protocol
            ]
            candidates = sorted({str(row["sample_id"]) for row in rows})
            if not candidates:
                raise ValueError(f"Suite selection produced no {protocol} records")
            samples_by_protocol[protocol] = (
                candidates if maximum is None else candidates[: int(maximum)]
            )
        sample_ids = sorted(
            {sample_id for values in samples_by_protocol.values() for sample_id in values}
        )
    sample_set = set(sample_ids)
    questions = [row for row in questions if str(row["sample_id"]) in sample_set]
    p3_rows = [row for row in p3_rows if str(row["sample_id"]) in sample_set]
    if not sample_ids or (not questions and not p3_rows):
        raise ValueError("Suite selection produced no release records")

    manifest = {
        "schema_version": "uteval.selection.v1",
        "suite_id": str(suite["suite_id"]),
        "purpose": str(suite["purpose"]),
        "release_id": str(release["release_id"]),
        "release_fingerprint": str(release["release_fingerprint"]),
        "data_release_digest": str(release["data_release_digest"]),
        "release_status": str(release["release_status"]),
        "split": "test",
        "language": "en",
        "datasets": list(spec["datasets"]),
        "protocols": list(spec["protocols"]),
        "stages": list(spec["stages"]),
        "response_types": list(spec["response_types"]),
        "sampling_policy": {
            "algorithm": str(spec["policy"]),
            "max_samples_per_protocol": maximum,
            "max_samples_per_dataset": maximum_per_dataset,
        },
        "qa_ids": [str(row["qa_id"]) for row in questions],
        "p3_ids": [str(row["p3_id"]) for row in p3_rows],
        "sample_ids": sample_ids,
        "counts": {
            "samples": len(sample_ids),
            "static_questions": len(questions),
            "p3_instances": len(p3_rows),
        },
    }
    manifest["selection_digest"] = canonical_digest(manifest)
    validate_selection_manifest(
        repo_root=repo_root, release=release, manifest=manifest
    )
    return manifest


def validate_selection_manifest(
    *, repo_root: Path, release: dict[str, Any], manifest: dict[str, Any]
) -> None:
    validate_contract(repo_root, "selection_manifest", manifest)
    payload = dict(manifest)
    recorded = payload.pop("selection_digest")
    if canonical_digest(payload) != recorded:
        raise ValueError("Selection manifest digest is invalid")
    expected = {
        "release_id": release.get("release_id"),
        "release_fingerprint": release.get("release_fingerprint"),
        "data_release_digest": release.get("data_release_digest"),
        "release_status": release.get("release_status"),
        "split": release.get("split"),
    }
    mismatches = [key for key, value in expected.items() if manifest.get(key) != value]
    if mismatches:
        raise ValueError(f"Selection differs from release identity: {mismatches}")
    if manifest.get("language") != "en" or manifest.get("split") != "test":
        raise ValueError("Active selection must be test.en")
    if manifest.get("purpose") == "formal" and release.get("release_status") != "final":
        raise ValueError("Formal selection requires a final release")


def write_selection_manifest(path: Path, manifest: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != content:
            raise FileExistsError(f"Refusing to overwrite a different selection: {path}")
        return
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8", newline="\n")
    temporary.replace(path)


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
