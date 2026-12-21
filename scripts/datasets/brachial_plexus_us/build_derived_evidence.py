"""Materialize Brachial Plexus US evidence required by QA generation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from usvqa.datasets.brachial_plexus_us.evidence import DEFAULT_OUTPUT, build_derived_evidence  # noqa: E402
from usvqa.qa.jsonl import write_jsonl  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--profile", default="brachial_all_5s3w_v1")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    repo_root = args.repo_root.resolve()
    profile_path = repo_root / "configs/datasets/brachial_plexus_us/qa_profiles.json"
    profiles = json.loads(profile_path.read_text(encoding="utf-8"))["profiles"]
    profile = next((item for item in profiles if item["profile_id"] == args.profile), None)
    if profile is None:
        print(f"unknown profile: {args.profile}", file=sys.stderr)
        return 1
    rows, report = build_derived_evidence(repo_root, profile)
    output = args.output or DEFAULT_OUTPUT
    if not output.is_absolute():
        output = repo_root / output
    report_path = args.report or Path("data/annotations/benchmark_v1.4/_build_artifacts/brachial_plexus_us/runs/derived_evidence_build.json")
    if not report_path.is_absolute():
        report_path = repo_root / report_path
    write_jsonl(output, rows)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({**report, "output": output.relative_to(repo_root).as_posix()}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
