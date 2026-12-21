#!/usr/bin/env python3
"""Build a self-contained UTEval 1.5 train or test release."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from usvqa.release.builder import build_release, plan_release  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--status",
        choices=("release_candidate", "final"),
        default="release_candidate",
        help="Release status to build after enforcing its governance gates.",
    )
    parser.add_argument(
        "--split",
        choices=("train", "test"),
        default="test",
        help="Dataset split to publish (default: test).",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Release directory (default derived from split and status).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate registries and print the planned release size without copying files.",
    )
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Replace an existing release directory after a new staging build succeeds.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    suffix = "" if args.status == "final" else "_rc"
    output_root = args.output_root or (
        REPO_ROOT / f"data/releases/uteval_v1.5_{args.split}{suffix}"
    )
    if not output_root.is_absolute():
        output_root = REPO_ROOT / output_root

    if args.dry_run:
        plan = asdict(plan_release(REPO_ROOT, output_root, args.split))
        plan["output_root"] = str(plan["output_root"])
        print(json.dumps(plan, ensure_ascii=False, sort_keys=True, indent=2))
        return 0

    manifest = build_release(
        REPO_ROOT,
        output_root,
        split=args.split,
        replace=args.replace,
        release_status=args.status,
    )
    print(json.dumps({
        "release_root": str(output_root),
        "release_id": manifest["release_id"],
        "release_status": manifest["release_status"],
        "split": manifest["split"],
        "counts": manifest["counts"],
        "data_release_digest": manifest["data_release_digest"],
        "formal_release_blockers": manifest["formal_release_blockers"],
    }, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
