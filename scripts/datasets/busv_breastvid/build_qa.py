"""Generate deterministic BUSV BreastVid P1-P4 rule-gold QA artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from usvqa.datasets.busv_breastvid.qa import (  # noqa: E402
    DEFAULT_ASSET_INDEX,
    DEFAULT_DERIVED_EVIDENCE,
    DEFAULT_FINAL_OUTPUT,
    DEFAULT_P3_INSTANCES,
    DEFAULT_PROVISIONAL_OUTPUT,
    DEFAULT_REPORT,
    DEFAULT_REVIEW_QUEUE,
    DEFAULT_SPLITS,
    build_busv_qa,
)
from usvqa.qa.jsonl import read_jsonl, write_jsonl  # noqa: E402


def _path(repo_root: Path, value: Path | None, default: Path) -> Path:
    target = value or default
    return target if target.is_absolute() else repo_root / target


def _localized(default: Path, language: str, suffix: str) -> Path:
    stem = default.stem
    if stem.endswith(".zh"):
        stem = stem[:-3]
    return default.with_name(f"{stem}.{language}{suffix}{default.suffix}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--language", choices=("zh", "en"), default="zh")
    parser.add_argument(
        "--split", action="append", choices=("train", "test"), dest="splits"
    )
    parser.add_argument("--profile", default="busv_p1_p3_v1", dest="profile_id")
    parser.add_argument("--template", dest="template_filter")
    parser.add_argument("--limit-videos", type=int)
    parser.add_argument("--p3-plans", type=Path, required=True)
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument(
        "--review-file",
        type=Path,
        help="Optional complete approve/reject decisions for a manual override release.",
    )
    parser.add_argument("--review-queue", type=Path)
    parser.add_argument("--provisional-output", type=Path)
    parser.add_argument("--final-output", type=Path)
    parser.add_argument("--derived-evidence", type=Path)
    parser.add_argument("--asset-index", type=Path)
    parser.add_argument("--p3-instances", type=Path)
    parser.add_argument("--split-manifest", type=Path)
    parser.add_argument("--report", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = args.repo_root.resolve()
    p3_plans_path = (
        args.p3_plans
        if args.p3_plans.is_absolute()
        else repo_root / args.p3_plans
    )
    review_path = (
        args.review_file
        if args.review_file is None or args.review_file.is_absolute()
        else repo_root / args.review_file
    )
    review_rows = read_jsonl(review_path) if review_path is not None else None
    result = build_busv_qa(
        repo_root,
        language=args.language,
        profile_id=args.profile_id,
        splits=set(args.splits) if args.splits else None,
        template_filter=args.template_filter,
        limit_videos=args.limit_videos,
        p3_plans=read_jsonl(p3_plans_path),
        review_rows=review_rows,
        asset_root=args.asset_root,
    )

    selected_splits = set(result["report"]["splits"])
    if selected_splits == {"train"}:
        split_suffix = ".train"
    elif selected_splits == {"test"}:
        split_suffix = ".test"
    else:
        split_suffix = ""
    review_queue = _path(
        repo_root,
        args.review_queue,
        _localized(DEFAULT_REVIEW_QUEUE, args.language, split_suffix),
    )
    provisional_output = _path(
        repo_root,
        args.provisional_output,
        _localized(DEFAULT_PROVISIONAL_OUTPUT, args.language, split_suffix),
    )
    final_output = _path(
        repo_root,
        args.final_output,
        _localized(DEFAULT_FINAL_OUTPUT, args.language, split_suffix),
    )
    derived_evidence = _path(
        repo_root,
        args.derived_evidence,
        DEFAULT_DERIVED_EVIDENCE.with_name(
            f"{DEFAULT_DERIVED_EVIDENCE.stem}{split_suffix}{DEFAULT_DERIVED_EVIDENCE.suffix}"
        ),
    )
    asset_index = _path(
        repo_root,
        args.asset_index,
        DEFAULT_ASSET_INDEX.with_name(
            f"{DEFAULT_ASSET_INDEX.stem}{split_suffix}{DEFAULT_ASSET_INDEX.suffix}"
        ),
    )
    p3_instances = _path(
        repo_root,
        args.p3_instances,
        _localized(DEFAULT_P3_INSTANCES, args.language, split_suffix),
    )
    split_manifest = _path(repo_root, args.split_manifest, DEFAULT_SPLITS)
    report = _path(
        repo_root,
        args.report,
        DEFAULT_REPORT.with_name(
            f"{DEFAULT_REPORT.stem}{split_suffix}{DEFAULT_REPORT.suffix}"
        ),
    )

    write_jsonl(review_queue, result["review_queue"])
    write_jsonl(provisional_output, result["provisional_records"])
    write_jsonl(derived_evidence, result["derived_evidence"])
    write_jsonl(asset_index, result["asset_index"])
    write_jsonl(p3_instances, result["p3_instances"])
    write_jsonl(split_manifest, result["splits"])
    if not result["errors"]:
        write_jsonl(final_output, result["records"])

    report.parent.mkdir(parents=True, exist_ok=True)
    report_payload = dict(result["report"])
    report_payload["skipped"] = result["skipped"]
    report_payload["errors"] = result["errors"]
    report.write_text(
        json.dumps(report_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"mode={result['report']['generation_mode']}")
    print(f"videos={result['report']['video_count']}")
    print(f"review_queue={result['report']['review_queue_count']}")
    print(f"provisional={result['report']['provisional_candidate_count']}")
    print(f"final={result['report']['final_candidate_count']}")
    print(f"derived_evidence={result['report']['qa_derived_evidence_count']}")
    print(f"assets={result['report']['asset_count']}")
    print(f"p3_instances={result['report']['p3_instance_count']}")
    print(f"errors={len(result['errors'])}")
    print(f"skipped={len(result['skipped'])}")
    print(f"review_queue_path={review_queue}")
    print(f"provisional_path={provisional_output}")
    print(f"final_path={final_output}")
    print(f"derived_evidence_path={derived_evidence}")
    print(f"asset_index={asset_index}")
    print(f"p3_instances_path={p3_instances}")
    print(f"split_manifest={split_manifest}")
    print(f"report={report}")
    if result["errors"]:
        print(json.dumps(result["errors"][:20], ensure_ascii=False, indent=2))
        return 1
    if review_rows is None:
        print("automatic rule-gold release generation complete")
    else:
        print("manual-review override release generation complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
