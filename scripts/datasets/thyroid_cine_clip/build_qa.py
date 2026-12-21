"""Generate rule-derived thyroid cine-clip P1-P4 QA artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from usvqa.datasets.thyroid_cine_clip.qa import (  # noqa: E402
    DEFAULT_AUDIT_OUTPUT,
    DEFAULT_ASSET_INDEX,
    DEFAULT_FINAL_OUTPUT,
    DEFAULT_P3_INSTANCES,
    DEFAULT_REPORT,
    DEFAULT_SPLITS,
    build_thyroid_qa,
)
from usvqa.qa.jsonl import read_jsonl, write_jsonl  # noqa: E402


def _path(repo_root: Path, value: Path | None, default: Path) -> Path:
    target = value or default
    return target if target.is_absolute() else repo_root / target


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--language", choices=("zh", "en"), default="zh")
    parser.add_argument("--split", action="append", choices=("train", "test"), dest="splits")
    parser.add_argument("--profile", default="thyroid_p1_p3_v1", dest="profile_id")
    parser.add_argument("--template", dest="template_filter")
    parser.add_argument("--limit-videos", type=int)
    parser.add_argument("--p3-plans", type=Path, required=True)
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--audit-output", type=Path)
    parser.add_argument("--final-output", type=Path)
    parser.add_argument("--asset-index", type=Path)
    parser.add_argument("--p3-instances", type=Path)
    parser.add_argument("--split-manifest", type=Path)
    parser.add_argument("--report", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = args.repo_root.resolve()
    p3_plans_path = args.p3_plans if args.p3_plans.is_absolute() else repo_root / args.p3_plans
    result = build_thyroid_qa(
        repo_root,
        language=args.language,
        profile_id=args.profile_id,
        splits=set(args.splits) if args.splits else None,
        template_filter=args.template_filter,
        limit_videos=args.limit_videos,
        p3_plans=read_jsonl(p3_plans_path),
        asset_root=args.asset_root,
    )
    selected_splits = set(result["report"]["splits"])
    suffix = ".train" if selected_splits == {"train"} else ""
    audit_output = _path(
        repo_root,
        args.audit_output,
        DEFAULT_AUDIT_OUTPUT.with_name(f"qa_rule_audit.{args.language}{suffix}.jsonl"),
    )
    final_output = _path(
        repo_root,
        args.final_output,
        DEFAULT_FINAL_OUTPUT.with_name(f"qa.{args.language}{suffix}.jsonl"),
    )
    asset_index = _path(repo_root, args.asset_index, DEFAULT_ASSET_INDEX.with_name(f"qa_asset_index{suffix}.jsonl"))
    p3_instances = _path(
        repo_root,
        args.p3_instances,
        DEFAULT_P3_INSTANCES.with_name(f"p3_instances.{args.language}{suffix}.jsonl"),
    )
    split_manifest = _path(repo_root, args.split_manifest, DEFAULT_SPLITS)
    report = _path(repo_root, args.report, DEFAULT_REPORT.with_name(f"qa_generation_report{suffix}.json"))

    write_jsonl(audit_output, result["audit_rows"])
    write_jsonl(asset_index, result["asset_index"])
    write_jsonl(p3_instances, result["p3_instances"])
    write_jsonl(split_manifest, result["splits"])
    if not result["errors"]:
        write_jsonl(final_output, result["records"])

    report.parent.mkdir(parents=True, exist_ok=True)
    report_payload = dict(result["report"])
    report_payload["skipped"] = result["skipped"]
    report_payload["errors"] = result["errors"]
    report.write_text(json.dumps(report_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"mode={result['report']['generation_mode']}")
    print(f"videos={result['report']['video_count']}")
    print(f"qa={result['report']['qa_count']}")
    print(f"rule_audit={result['report']['rule_audit_count']}")
    print(f"unresolved_answers={result['report']['unresolved_answer_count']}")
    print(f"assets={result['report']['asset_set_count']}")
    print(f"p3_instances={result['report']['p3_instance_count']}")
    print(f"errors={len(result['errors'])}")
    print(f"skipped={len(result['skipped'])}")
    print(f"candidates={final_output}")
    print(f"rule_audit_path={audit_output}")
    print(f"asset_index={asset_index}")
    print(f"p3_instances_path={p3_instances}")
    print(f"split_manifest={split_manifest}")
    print(f"report={report}")
    if result["errors"]:
        print(json.dumps(result["errors"][:20], ensure_ascii=False, indent=2))
        return 1
    print("automatic rule-gold generation complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
