"""Precompute Brachial Plexus US P3 runtime S4 overlay choices.

The default scope is the six with-needle videos. Use ``--track no_needle`` only
for an explicit full batch instead of the profile's on-demand cache strategy.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from usvqa.datasets.brachial_plexus_us.runtime_assets import (  # noqa: E402
    DEFAULT_RUNTIME_ASSET_INDEX,
    DEFAULT_RUNTIME_ASSET_REPORT,
    build_p3_runtime_assets,
)
from usvqa.qa.jsonl import write_jsonl  # noqa: E402


def _path(repo_root: Path, value: Path | None, default: Path) -> Path:
    target = value or default
    return target if target.is_absolute() else repo_root / target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--profile", default="brachial_all_5s3w_v1", dest="profile_id")
    parser.add_argument("--split", action="append", choices=("train", "val", "test"), dest="splits")
    parser.add_argument("--track", action="append", choices=("no_needle", "with_needle"), dest="tracks")
    parser.add_argument("--limit-videos", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    result = build_p3_runtime_assets(
        repo_root,
        profile_id=args.profile_id,
        splits=set(args.splits) if args.splits else None,
        tracks=set(args.tracks) if args.tracks else None,
        limit_videos=args.limit_videos,
    )
    output = _path(repo_root, args.output, DEFAULT_RUNTIME_ASSET_INDEX)
    report = _path(repo_root, args.report, DEFAULT_RUNTIME_ASSET_REPORT)
    write_jsonl(output, result["asset_index"])
    report.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(result["report"])
    payload["skipped"] = result["skipped"]
    payload["errors"] = result["errors"]
    report.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({**result["report"], "output": str(output), "report": str(report)}, ensure_ascii=False, indent=2))
    if result["errors"]:
        print(json.dumps(result["errors"][:20], ensure_ascii=False, indent=2))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
