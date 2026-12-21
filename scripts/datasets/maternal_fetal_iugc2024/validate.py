"""Validate generated IUGC2024 QA candidates or formal QA."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from usvqa.datasets.maternal_fetal_iugc2024.qa import DEFAULT_EVIDENCE, DEFAULT_VIDEOS  # noqa: E402
from usvqa.qa.jsonl import read_jsonl  # noqa: E402
from usvqa.qa.validation import (  # noqa: E402
    validate_asset_index,
    validate_p3_instances,
    validate_p3_qa_links,
    validate_qa_records,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate IUGC2024 QA JSONL.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--asset-index", type=Path)
    parser.add_argument("--p3-instances", type=Path)
    args = parser.parse_args()
    videos = {str(row["video_id"]): row for row in read_jsonl(REPO_ROOT / DEFAULT_VIDEOS)}
    evidence = {str(row["evidence_id"]): row for row in read_jsonl(REPO_ROOT / DEFAULT_EVIDENCE)}
    rows = read_jsonl(args.input if args.input.is_absolute() else REPO_ROOT / args.input)
    selected_videos = videos
    errors = validate_qa_records(rows, selected_videos, {key: value for key, value in evidence.items() if value.get("video_id") in selected_videos}, repo_root=REPO_ROOT)
    p3_rows = [row for row in rows if row.get("protocol") == "P3"]
    if p3_rows and args.p3_instances is None:
        errors.append({"message": "--p3-instances is required when validating P3 QA"})
    elif args.p3_instances:
        instance_rows = read_jsonl(args.p3_instances if args.p3_instances.is_absolute() else REPO_ROOT / args.p3_instances)
        errors.extend(validate_p3_instances(instance_rows, selected_videos, evidence))
        errors.extend(validate_p3_qa_links(rows, instance_rows))
    if args.asset_index:
        asset_rows = read_jsonl(args.asset_index if args.asset_index.is_absolute() else REPO_ROOT / args.asset_index)
        errors.extend(validate_asset_index(asset_rows, rows, repo_root=REPO_ROOT))
    print(f"records={len(rows)}")
    print(f"errors={len(errors)}")
    if errors:
        for error in errors[:40]:
            print(error)
        return 1
    print("validation passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
