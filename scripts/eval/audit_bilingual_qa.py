"""Audit that English QA are text-only variants of the Chinese benchmark."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ANNOTATION_ROOT = REPO_ROOT / "data/annotations/benchmark_v1.4"
LOCALIZED_FIELDS = {
    "question",
    "choices",
    "answer_rule",
    "reference_answer",
    "scoring_rubric",
}
CJK_PATTERN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotation-root", type=Path, default=DEFAULT_ANNOTATION_ROOT)
    parser.add_argument(
        "--english-root",
        type=Path,
        help="Optional root containing <dataset>/qa.en.jsonl.",
    )
    parser.add_argument("--dataset", action="append", dest="datasets")
    parser.add_argument(
        "--protocol",
        action="append",
        dest="protocols",
        choices=("P1", "P2", "P3", "P4"),
    )
    parser.add_argument("--report", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    annotation_root = _resolve(args.annotation_root)
    english_root = _resolve(args.english_root) if args.english_root else annotation_root
    datasets = args.datasets or sorted(
        path.parent.name for path in annotation_root.glob("*/qa.zh.jsonl")
    )
    result = audit_bilingual_qa(
        annotation_root,
        english_root,
        datasets,
        protocols=set(args.protocols or []),
    )
    if args.report:
        report_path = _resolve(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    print(f"datasets={len(result['datasets'])}")
    print(f"paired_qa={result['paired_qa']}")
    print(f"errors={len(result['errors'])}")
    for error in result["errors"][:50]:
        print(error)
    return 1 if result["errors"] else 0


def audit_bilingual_qa(
    annotation_root: Path,
    english_root: Path,
    datasets: list[str],
    protocols: set[str] | None = None,
) -> dict[str, Any]:
    errors: list[str] = []
    summaries: list[dict[str, Any]] = []
    paired_qa = 0
    for dataset in datasets:
        zh_path = annotation_root / dataset / "qa.zh.jsonl"
        en_path = english_root / dataset / "qa.en.jsonl"
        zh_rows = _index_rows(zh_path, errors, protocols or set())
        en_rows = _index_rows(en_path, errors, protocols or set())
        missing_en = sorted(set(zh_rows) - set(en_rows))
        extra_en = sorted(set(en_rows) - set(zh_rows))
        if missing_en:
            errors.append(f"{dataset}: missing English qa_id values: {missing_en[:5]}")
        if extra_en:
            errors.append(f"{dataset}: extra English qa_id values: {extra_en[:5]}")
        paired_ids = sorted(set(zh_rows) & set(en_rows))
        for qa_id in paired_ids:
            zh = zh_rows[qa_id]
            en = en_rows[qa_id]
            if _structural_record(zh) != _structural_record(en):
                errors.append(f"{dataset}:{qa_id}: non-localized fields differ")
                continue
            if not isinstance(en.get("question"), str) or not en["question"].strip():
                errors.append(f"{dataset}:{qa_id}: English question is empty")
            elif CJK_PATTERN.search(en["question"]):
                errors.append(f"{dataset}:{qa_id}: English question contains CJK text")
            if en.get("response_type") == "free_text":
                if "choices" in en or "answer" in en:
                    errors.append(f"{dataset}:{qa_id}: free-text QA exposes choices or answer")
                reference = en.get("reference_answer")
                if not isinstance(reference, str) or not reference.strip():
                    errors.append(f"{dataset}:{qa_id}: English reference_answer is empty")
                elif CJK_PATTERN.search(reference):
                    errors.append(f"{dataset}:{qa_id}: English reference_answer contains CJK text")
                rubric = en.get("scoring_rubric")
                if not isinstance(rubric, dict) or not rubric.get("required_evidence"):
                    errors.append(f"{dataset}:{qa_id}: English scoring_rubric is invalid")
                elif CJK_PATTERN.search(json.dumps(rubric, ensure_ascii=False)):
                    errors.append(f"{dataset}:{qa_id}: English scoring_rubric contains CJK text")
            else:
                if set(zh.get("choices") or {}) != set(en.get("choices") or {}):
                    errors.append(f"{dataset}:{qa_id}: choice IDs differ")
                choices = en.get("choices")
                if not isinstance(choices, dict):
                    errors.append(f"{dataset}:{qa_id}: English choices are invalid")
                else:
                    for choice_id, text in choices.items():
                        if not isinstance(text, str) or not text.strip():
                            errors.append(f"{dataset}:{qa_id}:{choice_id}: English choice is empty")
                        elif CJK_PATTERN.search(text):
                            errors.append(
                                f"{dataset}:{qa_id}:{choice_id}: English choice contains CJK text"
                            )
                if en.get("answer") not in (choices or {}):
                    errors.append(f"{dataset}:{qa_id}: English gold is absent from choices")
            answer_rule = en.get("answer_rule")
            if not isinstance(answer_rule, str) or not answer_rule.strip():
                errors.append(f"{dataset}:{qa_id}: English answer_rule is empty")
            elif CJK_PATTERN.search(answer_rule):
                errors.append(f"{dataset}:{qa_id}: English answer_rule contains CJK text")
        paired_qa += len(paired_ids)
        summaries.append(
            {
                "dataset": dataset,
                "chinese_qa": len(zh_rows),
                "english_qa": len(en_rows),
                "paired_qa": len(paired_ids),
            }
        )
    return {
        "schema_version": "bilingual_qa_audit.v1",
        "protocols": sorted(protocols or {"P1", "P2", "P3", "P4"}),
        "localized_fields": sorted(LOCALIZED_FIELDS),
        "datasets": summaries,
        "paired_qa": paired_qa,
        "errors": errors,
    }


def _index_rows(
    path: Path,
    errors: list[str],
    protocols: set[str],
) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        errors.append(f"Missing QA file: {path}")
        return {}
    result: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if protocols and row.get("protocol") not in protocols:
                continue
            qa_id = str(row.get("qa_id", ""))
            if not qa_id:
                errors.append(f"{path}:{line_number}: missing qa_id")
            elif qa_id in result:
                errors.append(f"{path}:{line_number}: duplicate qa_id {qa_id}")
            else:
                result[qa_id] = row
    return result


def _structural_record(row: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in row.items() if key not in LOCALIZED_FIELDS}


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


if __name__ == "__main__":
    raise SystemExit(main())
