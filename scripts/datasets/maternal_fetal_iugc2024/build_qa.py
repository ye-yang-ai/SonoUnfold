"""Generate and publish IUGC2024 benchmark QA candidates."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from usvqa.datasets.maternal_fetal_iugc2024.qa import (  # noqa: E402
    DEFAULT_ASSET_INDEX,
    DEFAULT_OUTPUT,
    DEFAULT_P3_INSTANCES,
    DEFAULT_REPORT,
    build_iugc_qa,
)
from usvqa.qa.jsonl import read_jsonl, write_jsonl  # noqa: E402
from usvqa.qa.review import select_approved_records  # noqa: E402
from usvqa.qa.validation import validate_p3_instances, validate_p3_qa_links, validate_qa_records  # noqa: E402


def _path(repo_root: Path, value: Path | None, default: Path) -> Path:
    target = value or default
    return target if target.is_absolute() else repo_root / target


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build IUGC2024 benchmark v1.4 5S3W QA candidates.")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--language", choices=("zh", "en"), default="zh")
    parser.add_argument("--split", action="append", choices=("train", "test"), dest="splits")
    parser.add_argument("--profile", dest="profile_id")
    parser.add_argument("--profiles", type=Path)
    parser.add_argument("--template", dest="template_filter")
    parser.add_argument("--templates", type=Path)
    parser.add_argument("--limit-videos", type=int)
    parser.add_argument("--p3-plans", type=Path, required=True)
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260910)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--asset-index", type=Path)
    parser.add_argument("--p3-instances", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--review-file", type=Path, help="Complete approve/reject JSONL required for publishing.")
    parser.add_argument("--publish", action="store_true", help="Write qa_tasks.jsonl after all checks pass.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = args.repo_root.resolve()
    splits = set(args.splits) if args.splits else None
    p3_plans_path = args.p3_plans if args.p3_plans.is_absolute() else repo_root / args.p3_plans
    result = build_iugc_qa(
        repo_root,
        language=args.language,
        splits=splits,
        template_filter=args.template_filter,
        limit_videos=args.limit_videos,
        p3_plans=read_jsonl(p3_plans_path),
        seed=args.seed,
        asset_root=args.asset_root,
        templates_path=args.templates,
        profile_id=args.profile_id,
        profile_path=args.profiles,
    )
    output_name = f"qa.{args.language}.train.jsonl" if set(result["report"]["splits"]) == {"train"} else f"qa.{args.language}.jsonl"
    output_default = DEFAULT_OUTPUT.with_name(output_name)
    output_path = _path(repo_root, args.output, output_default)
    asset_default = DEFAULT_ASSET_INDEX.with_name(
        "qa_asset_index.train.jsonl" if set(result["report"]["splits"]) == {"train"} else DEFAULT_ASSET_INDEX.name
    )
    asset_path = _path(repo_root, args.asset_index, asset_default)
    p3_instances_name = (
        f"p3_instances.{args.language}.train.jsonl"
        if set(result["report"]["splits"]) == {"train"}
        else f"p3_instances.{args.language}.jsonl"
    )
    p3_instances_default = DEFAULT_P3_INSTANCES.with_name(p3_instances_name)
    p3_instances_path = _path(repo_root, args.p3_instances, p3_instances_default)
    report_default = DEFAULT_REPORT.with_name(
        "qa_generation_report.train.json" if set(result["report"]["splits"]) == {"train"} else DEFAULT_REPORT.name
    )
    report_path = _path(repo_root, args.report, report_default)
    write_jsonl(output_path, result["records"])
    write_jsonl(asset_path, result["asset_index"])
    write_jsonl(p3_instances_path, result["p3_instances"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(result["report"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"mode={'publish' if args.publish else 'candidate'}")
    print(f"language={args.language}")
    print(f"videos={result['report']['video_count']}")
    print(f"qa={result['report']['qa_count']}")
    print(f"assets={result['report']['asset_set_count']}")
    print(f"p3_instances={result['report']['p3_instance_count']}")
    print(f"errors={len(result['errors'])}")
    print(f"skipped={len(result['skipped'])}")
    print(f"candidates={output_path}")
    print(f"asset_index={asset_path}")
    print(f"p3_instance_plan={p3_instances_path}")
    print(f"report={report_path}")
    if result["errors"]:
        print(json.dumps(result["errors"][:20], ensure_ascii=False, indent=2))
        return 1
    if args.publish:
        if args.limit_videos is not None or args.template_filter or set(result["report"]["splits"]) != {"val", "test"}:
            print("publish refused: formal publication requires the complete val/test template set")
            return 1
        if args.review_file is None:
            print("publish refused: --review-file is required")
            return 1
        review_path = args.review_file if args.review_file.is_absolute() else repo_root / args.review_file
        if not review_path.is_file():
            print(f"publish refused: review file does not exist: {review_path}")
            return 1
        approved, review_errors = select_approved_records(result["records"], read_jsonl(review_path))
        videos = {str(row["video_id"]): row for row in read_jsonl(repo_root / "data/manifests/frames_v1/maternal_fetal_iugc2024/videos.jsonl")}
        evidence = {str(row["evidence_id"]): row for row in read_jsonl(repo_root / "data/annotations/benchmark_v1.4/_build_artifacts/maternal_fetal_iugc2024/evidence.jsonl")}
        approved_instance_ids = {row["p3_instance_id"] for row in approved if row.get("protocol") == "P3"}
        approved_instances = [row for row in result["p3_instances"] if row["p3_instance_id"] in approved_instance_ids]
        review_errors.extend(validate_qa_records(approved, videos, evidence, repo_root=repo_root))
        review_errors.extend(validate_p3_instances(approved_instances, videos, evidence))
        review_errors.extend(validate_p3_qa_links(approved, approved_instances))
        if review_errors:
            print(json.dumps(review_errors[:20], ensure_ascii=False, indent=2))
            print("publish refused: review gate failed")
            return 1
        formal = repo_root / "data/annotations/benchmark_v1.4/maternal_fetal_iugc2024/qa_tasks.jsonl"
        formal_p3_instances = repo_root / "data/annotations/benchmark_v1.4/maternal_fetal_iugc2024/p3_instances.jsonl"
        write_jsonl(formal, approved)
        write_jsonl(formal_p3_instances, approved_instances)
        print(f"approved={len(approved)}")
        print(f"published={formal}")
        print(f"published_p3_instances={formal_p3_instances}")
    else:
        print("candidate generation complete; qa_tasks.jsonl was not written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
