"""Validate published first-stage COVIDx-US evidence."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openpyxl import load_workbook

from common import DATASET_ID, DEFAULT_REPO_ROOT, MigrationError, atomic_write_json, read_jsonl, sha256_file

EXCEL_SOURCE = "data/sources/covidx_us/labels/CovidxUS1.5_metadata.xlsx"
EXCLUDED_VIDEO_TYPES = {"cardiac"}
ALLOWED_TYPES = {"diagnosis_label", "ultrasound_severity", "video_metadata", "clinical_symptom", "ultrasound_finding", "source_observation"}


def _excel_selection(path: Path) -> tuple[set[str], set[str]]:
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = workbook.active
        rows = sheet.iter_rows(values_only=True)
        headers = [str(value).strip() if value is not None else "" for value in next(rows)]
        if "id" not in headers or "type" not in headers:
            raise MigrationError(f"Required id/type columns are missing from {path}")
        id_index = headers.index("id")
        type_index = headers.index("type")
        source_ids: set[str] = set()
        excluded_ids: set[str] = set()
        for row in rows:
            if row[id_index] is None or not str(row[id_index]).strip():
                continue
            source_id = str(row[id_index]).strip().casefold()
            source_ids.add(source_id)
            source_type = str(row[type_index] or "").strip().casefold()
            if source_type in EXCLUDED_VIDEO_TYPES:
                excluded_ids.add(source_id)
    finally:
        workbook.close()
    return source_ids, excluded_ids


def validate(repo_root: Path) -> dict[str, Any]:
    repo_root = repo_root.resolve()
    manifest_root = repo_root / "data/manifests/frames_v1" / DATASET_ID
    evidence_path = repo_root / "data/annotations/benchmark_v1.4" / DATASET_ID / "evidence.jsonl"
    excel_path = repo_root / EXCEL_SOURCE
    videos = read_jsonl(manifest_root / "videos.jsonl")
    evidence = read_jsonl(evidence_path)
    video_ids = {str(row["video_id"]) for row in videos}
    stems_by_id = {str(row["video_id"]): Path(str(row["source_path"])).stem.casefold() for row in videos}
    source_stems, excluded_stems = _excel_selection(excel_path)
    selected_stems = source_stems - excluded_stems
    selected_video_ids = {video_id for video_id, stem in stems_by_id.items() if stem in selected_stems}
    errors: list[dict[str, Any]] = []
    errors.extend(
        {"code": "excluded_non_target_video_in_manifest", "video_id": video_id, "source_stem": stem}
        for video_id, stem in sorted(stems_by_id.items())
        if stem in excluded_stems
    )
    seen: set[str] = set()
    type_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    evidence_video_ids: set[str] = set()
    for row in evidence:
        evidence_id = str(row.get("evidence_id", ""))
        video_id = str(row.get("video_id", ""))
        source = row.get("source") or {}
        source_file = str(source.get("file", ""))
        selector = str(source.get("selector", ""))
        evidence_type = str(row.get("evidence_type", ""))
        if not evidence_id:
            errors.append({"code": "missing_evidence_id"})
        if evidence_id in seen:
            errors.append({"code": "duplicate_evidence_id", "evidence_id": evidence_id})
        seen.add(evidence_id)
        if video_id not in video_ids:
            errors.append({"code": "unknown_video_id", "evidence_id": evidence_id, "video_id": video_id})
        else:
            evidence_video_ids.add(video_id)
        if video_id not in selected_video_ids:
            errors.append({"code": "video_outside_v1_5_selection", "evidence_id": evidence_id, "video_id": video_id})
        if row.get("frame_start") is not None or row.get("frame_end") is not None:
            errors.append({"code": "unexpected_frame_range", "evidence_id": evidence_id})
        if evidence_type not in ALLOWED_TYPES:
            errors.append({"code": "unsupported_evidence_type", "evidence_id": evidence_id, "evidence_type": evidence_type})
        if source_file != EXCEL_SOURCE:
            errors.append({"code": "evidence_must_use_v1_5_workbook", "evidence_id": evidence_id, "source_file": source_file})
        elif not excel_path.is_file():
            errors.append({"code": "missing_source_file", "source_file": source_file})
        required_selector_parts = ("sheet=Sheet1", "excel_row=", "column=", "key=")
        if not selector or any(part not in selector for part in required_selector_parts):
            errors.append({"code": "invalid_excel_selector", "evidence_id": evidence_id, "selector": selector})
        type_counts[evidence_type] += 1
        source_counts[source_file] += 1

    missing_diagnosis = sorted(selected_video_ids - {str(row.get("video_id")) for row in evidence if row.get("evidence_type") == "diagnosis_label"})
    errors.extend({"code": "missing_diagnosis_evidence", "video_id": video_id} for video_id in missing_diagnosis)
    report = {
        "schema_version": 1,
        "dataset": DATASET_ID,
        "status": "passed" if not errors else "failed",
        "validated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "source_file": EXCEL_SOURCE,
        "source_sha256": sha256_file(excel_path),
        "canonical_videos": len(videos),
        "v1_5_source_rows": len(source_stems),
        "v1_5_eligible_rows": len(selected_stems),
        "excluded_non_target_source_rows": len(excluded_stems),
        "excluded_non_target_ids": sorted(excluded_stems),
        "v1_5_matched_videos": len(selected_video_ids),
        "evidence_videos": len(evidence_video_ids),
        "evidence_records": len(evidence),
        "records_by_type": dict(sorted(type_counts.items())),
        "records_by_source": dict(sorted(source_counts.items())),
        "frame_level_records": sum(1 for row in evidence if row.get("frame_start") is not None or row.get("frame_end") is not None),
        "mask_evidence_records": sum(
            1 for row in evidence
            if "mask" in str(row.get("evidence_type", "")).casefold()
            or "mask" in str(row.get("label", "")).casefold()
            or "mask" in str((row.get("annotation") or {}).get("attribute", "")).casefold()
        ),
        "evidence_sha256": sha256_file(evidence_path),
        "errors": errors,
    }
    atomic_write_json(manifest_root / "runs/evidence_validation.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    args = parser.parse_args()
    try:
        report = validate(args.repo_root)
    except (MigrationError, OSError, KeyError, ValueError) as exc:
        print(f"COVIDx-US evidence validation failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
