#!/usr/bin/env python3
"""Read-only audit of explicitly selected final UTEval 1.5 QA JSONL files.

This does not generate QA, alter split assignments, create media, or issue a
release. A passing report is necessary but not sufficient for publication.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from usvqa.qa.qa_audit_15 import audit_qa_records
from usvqa.runtime.schemas import validate_contract


def read_rows(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{number}: expected JSON object")
            rows.append(row)
    return rows


def unique_index(rows: list[dict], key: str) -> dict[str, dict]:
    index = {}
    for row in rows:
        value = row.get(key)
        if not isinstance(value, str) or not value or value in index:
            raise ValueError(f"Missing or duplicate {key}: {value}")
        index[value] = row
    return index


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--qa-en", type=Path, required=True)
    parser.add_argument("--qa-zh", type=Path, required=True)
    parser.add_argument("--p3-en", type=Path, required=True)
    parser.add_argument("--p3-zh", type=Path, required=True)
    parser.add_argument("--videos", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    p3_en, p3_zh = read_rows(args.p3_en), read_rows(args.p3_zh)
    for plan in p3_en + p3_zh:
        validate_contract(REPO_ROOT, "p3_instance", plan)
    result = audit_qa_records(repo_root=args.repo_root.resolve(),
        qa_by_language={"en": read_rows(args.qa_en), "zh": read_rows(args.qa_zh)},
        p3_plans=p3_en, p3_plans_zh=p3_zh,
        videos=unique_index(read_rows(args.videos), "video_id"),
        evidence=unique_index(read_rows(args.evidence), "evidence_id"))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
