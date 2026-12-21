"""Build deterministic COVID-BLUES evidence from the public source copies."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from common import (
    DATASET_ID,
    DEFAULT_REPO_ROOT,
    MigrationError,
    PUBLIC_SOURCE_ROOT,
    atomic_write_json,
    atomic_write_jsonl,
    read_csv,
    read_jsonl,
    sha256_file,
    slug,
    verify_public_sources,
)


SEVERITY_SOURCE = "data/sources/covid_blues/severity.csv"
CLINICAL_SOURCE = "data/sources/covid_blues/clinical_variables.csv"
SENTINELS = {"", "-99", "-99.0"}
YES_VALUES = {"yes", "y", "true", "1"}
NO_VALUES = {"no", "n", "false", "0"}
PATIENT_ID_RE = re.compile(r"^patient_(?P<patient_id>[^_]+)_", re.IGNORECASE)


class EvidenceBuildError(MigrationError):
    """Raised when source metadata cannot be mapped to canonical videos."""


def _source_selector(row: dict[str, str], column: str) -> str:
    return (
        f"csv_record={row['_record_index']}; physical_line={row['_physical_line']}; "
        f"column={column}"
    )


def _source(file: str, row: dict[str, str], column: str) -> dict[str, str]:
    return {"file": file, "selector": _source_selector(row, column)}


def _numeric(value: str) -> int | float | str:
    try:
        parsed = float(value)
    except ValueError:
        return value
    if parsed.is_integer():
        return int(parsed)
    return parsed


def _patient_id(video: dict[str, Any]) -> str:
    value = str(video.get("patient_id", "")).strip()
    if value:
        return value
    match = PATIENT_ID_RE.match(Path(str(video["source_path"])).stem)
    if not match:
        raise EvidenceBuildError(f"Cannot determine patient_id for {video['video_id']}")
    return match.group("patient_id")


def _clinical_values(row: dict[str, str]) -> tuple[dict[str, str], int, int]:
    values: dict[str, str] = {}
    empty = 0
    sentinels = 0
    for column, raw in row.items():
        if column.startswith("_"):
            continue
        value = raw.strip()
        if not value:
            empty += 1
        elif value in SENTINELS - {""}:
            sentinels += 1
        else:
            values[column] = value
    return values, empty, sentinels


def _add(evidence: list[dict[str, Any]], seen_ids: set[str], record: dict[str, Any]) -> None:
    evidence_id = str(record["evidence_id"])
    if evidence_id in seen_ids:
        raise EvidenceBuildError(f"Duplicate evidence_id: {evidence_id}")
    if record["frame_start"] is not None or record["frame_end"] is not None:
        raise EvidenceBuildError(f"COVID-BLUES evidence must be video-level: {evidence_id}")
    seen_ids.add(evidence_id)
    evidence.append(record)


def build(repo_root: Path) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    repo_root = repo_root.resolve()
    public_hashes = verify_public_sources(repo_root)
    manifest_root = repo_root / "data/manifests/frames_v1" / DATASET_ID
    videos = read_jsonl(manifest_root / "videos.jsonl")
    if not videos:
        raise EvidenceBuildError("Canonical videos.jsonl is missing or empty")
    videos_by_id = {str(row["video_id"]): row for row in videos}
    if len(videos_by_id) != len(videos):
        raise EvidenceBuildError("Duplicate video_id in videos.jsonl")

    severity_rows = read_csv(repo_root / PUBLIC_SOURCE_ROOT / "severity.csv")
    clinical_rows = read_csv(repo_root / PUBLIC_SOURCE_ROOT / "clinical_variables.csv")
    severity_by_video = {row["video_file"].casefold(): row for row in severity_rows}
    clinical_by_patient = {row["patient_id"].strip().casefold(): row for row in clinical_rows}
    if len(severity_by_video) != len(severity_rows):
        raise EvidenceBuildError("Duplicate video_file in severity.csv")
    if len(clinical_by_patient) != len(clinical_rows):
        raise EvidenceBuildError("Duplicate patient_id in clinical_variables.csv")
    source_clinical_nonmissing = sum(len(_clinical_values(row)[0]) for row in clinical_rows)

    evidence: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    unmatched: list[dict[str, Any]] = []
    empty_cells = 0
    sentinel_cells = 0
    clinical_nonmissing = 0
    comment_records = 0

    for video in sorted(videos, key=lambda row: str(row["video_id"])):
        video_id = str(video["video_id"])
        stem = Path(str(video["source_path"])).stem
        severity_row = severity_by_video.get(stem.casefold())
        if severity_row is None:
            unmatched.append({"code": "video_missing_severity", "video_id": video_id, "video_file": stem})
            continue
        patient_id = _patient_id(video)
        clinical_row = clinical_by_patient.get(patient_id.casefold())
        if clinical_row is None:
            unmatched.append({"code": "video_missing_clinical_row", "video_id": video_id, "patient_id": patient_id})
            continue

        score_raw = severity_row["Severity Score"].strip()
        if not score_raw or score_raw in SENTINELS:
            unmatched.append({"code": "missing_severity_score", "video_id": video_id})
        else:
            score = _numeric(score_raw)
            _add(
                evidence,
                seen_ids,
                {
                    "evidence_id": f"{video_id}__severity_score",
                    "video_id": video_id,
                    "evidence_type": "ultrasound_severity",
                    "frame_start": None,
                    "frame_end": None,
                    "label": f"severity_score_{slug(score_raw)}",
                    "annotation": {"value": score, "source_value": score_raw, "scope": "video"},
                    "source": _source(SEVERITY_SOURCE, severity_row, "Severity Score"),
                },
            )

        for column, name in (("A-lines", "a_lines"), ("B-lines", "b_lines")):
            raw = severity_row[column].strip()
            normalized = raw.casefold()
            if normalized in YES_VALUES:
                state = "present"
            elif normalized in NO_VALUES:
                state = "absent"
            else:
                unmatched.append({"code": "invalid_binary_severity", "video_id": video_id, "column": column, "value": raw})
                continue
            _add(
                evidence,
                seen_ids,
                {
                    "evidence_id": f"{video_id}__{name}",
                    "video_id": video_id,
                    "evidence_type": "clinical_binary_attribute",
                    "frame_start": None,
                    "frame_end": None,
                    "label": f"{name}_{state}",
                    "annotation": {"attribute": column, "value": raw, "normalized": state, "scope": "video"},
                    "source": _source(SEVERITY_SOURCE, severity_row, column),
                },
            )

        comment = severity_row["comments"].strip()
        if comment:
            comment_records += 1
            _add(
                evidence,
                seen_ids,
                {
                    "evidence_id": f"{video_id}__observation_comment",
                    "video_id": video_id,
                    "evidence_type": "ultrasound_observation",
                    "frame_start": None,
                    "frame_end": None,
                    "label": "source_observation_comment",
                    "annotation": {"text": comment, "scope": "video", "source_value": comment},
                    "source": _source(SEVERITY_SOURCE, severity_row, "comments"),
                },
            )

        values, empty, sentinels = _clinical_values(clinical_row)
        empty_cells += empty
        sentinel_cells += sentinels
        clinical_nonmissing += len(values)
        _add(
            evidence,
            seen_ids,
            {
                "evidence_id": f"{video_id}__patient_clinical_profile",
                "video_id": video_id,
                "evidence_type": "patient_clinical_profile",
                "frame_start": None,
                "frame_end": None,
                "label": "patient_clinical_variables",
                "annotation": {
                    "scope": "patient",
                    "patient_id": patient_id,
                    "values": values,
                    "value_encoding": "raw_source_strings",
                    "nonmissing_field_count": len(values),
                },
                "source": _source(CLINICAL_SOURCE, clinical_row, "patient_id"),
            },
        )

    if unmatched:
        report = {
            "schema_version": 1,
            "dataset": DATASET_ID,
            "status": "blocked",
            "videos": len(videos),
            "severity_rows": len(severity_rows),
            "clinical_rows": len(clinical_rows),
            "unmatched": len(unmatched),
            "public_source_sha256": public_hashes,
        }
        return evidence, report, unmatched

    evidence.sort(key=lambda row: (str(row["video_id"]), str(row["evidence_id"])))
    report = {
        "schema_version": 1,
        "dataset": DATASET_ID,
        "status": "complete",
        "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "videos": len(videos),
        "severity_rows": len(severity_rows),
        "clinical_rows": len(clinical_rows),
        "evidence_records": len(evidence),
        "records_by_type": dict(sorted(Counter(row["evidence_type"] for row in evidence).items())),
        "severity_comment_records": comment_records,
        "clinical_profile_records": sum(row["evidence_type"] == "patient_clinical_profile" for row in evidence),
        "clinical_source_nonmissing_values": source_clinical_nonmissing,
        "clinical_attached_values": clinical_nonmissing,
        "clinical_empty_values_excluded": empty_cells,
        "clinical_sentinel_values_excluded": sentinel_cells,
        "frame_level_records": sum(row["frame_start"] is not None for row in evidence),
        "unmatched": 0,
        "public_source_sha256": public_hashes,
    }
    return evidence, report, []


def write_evidence(repo_root: Path, dry_run: bool = False) -> dict[str, Any]:
    repo_root = repo_root.resolve()
    evidence, report, details = build(repo_root)
    run_root = repo_root / "data/manifests/frames_v1" / DATASET_ID / "runs"
    atomic_write_json(run_root / "evidence_dry_run.json", report)
    atomic_write_jsonl(run_root / "evidence_dry_run_details.jsonl", details)
    if report["status"] != "complete":
        raise EvidenceBuildError(f"Evidence dry-run reported {report['unmatched']} unmatched records")
    if dry_run:
        return report
    annotation_root = repo_root / "data/annotations/benchmark_v1.4" / DATASET_ID
    output = annotation_root / "evidence.jsonl"
    atomic_write_jsonl(output, evidence)
    report["output"] = output.relative_to(repo_root).as_posix()
    report["output_sha256"] = sha256_file(output)
    atomic_write_json(annotation_root / "evidence_build_report.json", report)
    atomic_write_json(run_root / "evidence_build.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        result = write_evidence(args.repo_root, dry_run=args.dry_run)
    except EvidenceBuildError as exc:
        print(f"COVID-BLUES evidence build failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
