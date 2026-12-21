"""CLI plumbing shared by the three P1-only lung QA builders."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

from usvqa.qa.jsonl import write_jsonl


Builder = Callable[..., dict[str, Any]]


def _path(repo_root: Path, value: Path | None, default: Path) -> Path:
    target = value or default
    return target if target.is_absolute() else repo_root / target


def run_cli(
    *,
    builder: Builder,
    dataset_id: str,
    default_profile_id: str,
    repo_root_default: Path,
) -> int:
    parser = argparse.ArgumentParser(description=f"Build rule-derived P1 QA for {dataset_id}.")
    parser.add_argument("--repo-root", type=Path, default=repo_root_default)
    parser.add_argument("--language", choices=("zh", "en"), default="zh")
    parser.add_argument("--profile", default=default_profile_id, dest="profile_id")
    parser.add_argument("--split", action="append", choices=("train", "test"), dest="splits")
    parser.add_argument("--template", dest="template_filter")
    parser.add_argument("--limit-videos", type=int)
    parser.add_argument("--audit-output", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--split-manifest", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    result = builder(
        repo_root,
        language=args.language,
        profile_id=args.profile_id,
        splits=set(args.splits) if args.splits else None,
        template_filter=args.template_filter,
        limit_videos=args.limit_videos,
    )
    selected_splits = set(result["report"]["splits"])
    suffix = ".train" if selected_splits == {"train"} else ""
    annotation_root = Path(f"data/annotations/benchmark_v1.4/{dataset_id}")
    manifest_root = Path(f"data/manifests/frames_v1/{dataset_id}")
    audit_path = _path(
        repo_root,
        args.audit_output,
        annotation_root / f"qa_rule_audit.{args.language}{suffix}.jsonl",
    )
    output_path = _path(
        repo_root,
        args.output,
        annotation_root / f"qa.{args.language}{suffix}.jsonl",
    )
    split_path = _path(repo_root, args.split_manifest, manifest_root / "qa_splits.jsonl")
    report_path = _path(
        repo_root,
        args.report,
        annotation_root / "runs" / f"qa_generation_report{suffix}.json",
    )

    write_jsonl(audit_path, result["audit_rows"])
    write_jsonl(split_path, result["splits"])
    if not result["errors"]:
        write_jsonl(output_path, result["records"])
    report_payload = dict(result["report"])
    report_payload["skipped"] = result["skipped"]
    report_payload["errors"] = result["errors"]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"dataset={dataset_id}")
    print(f"profile={args.profile_id}")
    print(f"videos={result['report']['selected_video_count']}")
    print(f"eligible_videos={result['report']['eligible_video_count']}")
    print(f"qa={result['report']['qa_count']}")
    print(f"skipped={result['report']['skipped_count']}")
    print(f"errors={len(result['errors'])}")
    print(f"candidates={output_path}")
    print(f"rule_audit={audit_path}")
    print(f"split_manifest={split_path}")
    print(f"report={report_path}")
    if result["errors"]:
        print(json.dumps(result["errors"][:20], ensure_ascii=False, indent=2))
        return 1
    return 0
