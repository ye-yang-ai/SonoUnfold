"""Validate the published COVID-BLUES evidence against canonical manifests."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from common import (
    DATASET_ID,
    DEFAULT_REPO_ROOT,
    MigrationError,
    atomic_write_json,
    read_jsonl,
    verify_public_sources,
)


def validate(repo_root: Path, write_report: bool = True) -> dict[str, Any]:
    repo_root = repo_root.resolve()
    manifest_root = repo_root / "data/manifests/frames_v1" / DATASET_ID
    evidence_path = repo_root / "data/annotations/benchmark_v1.4" / DATASET_ID / "evidence.jsonl"
    videos = read_jsonl(manifest_root / "videos.jsonl")
    evidence = read_jsonl(evidence_path)
    videos_by_id = {str(row["video_id"]): row for row in videos}
    errors: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    source_counts: Counter[str] = Counter()
    type_counts: Counter[str] = Counter()
    for row in evidence:
        evidence_id = str(row.get("evidence_id", ""))
        video_id = str(row.get("video_id", ""))
        source_file = str(row.get("source", {}).get("file", ""))
        if evidence_id in seen_ids:
            errors.append({"code": "duplicate_evidence_id", "evidence_id": evidence_id})
        seen_ids.add(evidence_id)
        if video_id not in videos_by_id:
            errors.append({"code": "unknown_video_id", "evidence_id": evidence_id, "video_id": video_id})
        if row.get("frame_start") is not None or row.get("frame_end") is not None:
            errors.append({"code": "unexpected_frame_range", "evidence_id": evidence_id})
        if not source_file.startswith("data/sources/covid_blues/"):
            errors.append({"code": "nonpublic_source", "evidence_id": evidence_id, "source_file": source_file})
        elif not (repo_root / source_file).is_file():
            errors.append({"code": "missing_source_file", "evidence_id": evidence_id, "source_file": source_file})
        selector = str(row.get("source", {}).get("selector", ""))
        if "csv_record=" not in selector or "column=" not in selector:
            errors.append({"code": "invalid_source_selector", "evidence_id": evidence_id, "selector": selector})
        source_counts[source_file] += 1
        type_counts[str(row.get("evidence_type", ""))] += 1

    report = {
        "schema_version": 1,
        "dataset": DATASET_ID,
        "status": "passed" if not errors else "failed",
        "validated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "videos": len(videos),
        "evidence_records": len(evidence),
        "records_by_type": dict(sorted(type_counts.items())),
        "records_by_source": dict(sorted(source_counts.items())),
        "public_source_sha256": verify_public_sources(repo_root),
        "errors": errors,
    }
    if write_report:
        atomic_write_json(manifest_root / "runs/evidence_validation.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    args = parser.parse_args()
    try:
        report = validate(args.repo_root)
    except MigrationError as exc:
        print(f"COVID-BLUES evidence validation failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
