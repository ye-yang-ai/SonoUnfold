"""Generate and validate IUGC2024 overlay assets without publishing QA."""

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
    build_iugc_qa,
)
from usvqa.datasets.maternal_fetal_iugc2024.overlays import prune_unreferenced_asset_dirs  # noqa: E402
from usvqa.qa.jsonl import read_jsonl, write_jsonl  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Build IUGC2024 v1.4 overlay and future-candidate assets.")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--split", action="append", choices=("val", "test"), dest="splits")
    parser.add_argument("--limit-videos", type=int)
    parser.add_argument("--seed", type=int, default=20260910)
    parser.add_argument("--asset-index", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--prune", action="store_true", help="Remove generated overlay directories absent from the new asset index.")
    args = parser.parse_args()
    repo_root = args.repo_root.resolve()
    result = build_iugc_qa(
        repo_root,
        language="zh",
        splits=set(args.splits or ["val", "test"]),
        limit_videos=args.limit_videos,
        seed=args.seed,
    )
    asset_path = args.asset_index or DEFAULT_ASSET_INDEX
    if not asset_path.is_absolute():
        asset_path = repo_root / asset_path
    report_path = args.report or Path("data/annotations/benchmark_v1.4/_build_artifacts/maternal_fetal_iugc2024/runs/asset_generation_report.json")
    if not report_path.is_absolute():
        report_path = repo_root / report_path
    write_jsonl(asset_path, result["asset_index"])
    removed: list[str] = []
    if args.prune and not result["errors"]:
        keep_ids = {str(row["overlay_set_id"]) for row in result["asset_index"]}
        train_index = repo_root / DEFAULT_ASSET_INDEX.with_name("qa_asset_index.train.jsonl")
        if train_index.is_file():
            keep_ids.update(str(row["overlay_set_id"]) for row in read_jsonl(train_index))
        removed.extend(
            prune_unreferenced_asset_dirs(
                repo_root,
                repo_root / "data/annotations/benchmark_v1.4/maternal_fetal_iugc2024/assets/P1_P2_P4/overlays",
                keep_ids,
                expected_prefix="os_",
            )
        )
        removed.extend(
            prune_unreferenced_asset_dirs(
                repo_root,
                repo_root / "data/annotations/benchmark_v1.4/maternal_fetal_iugc2024/assets/P1_P2_P4/P4_future_candidates",
                keep_ids,
                expected_prefix="fs_",
            )
        )
    report = dict(result["report"])
    report["mode"] = "assets_only"
    report["pruned_asset_set_count"] = len(removed)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"videos={report['video_count']}")
    print(f"asset_sets={report['asset_set_count']}")
    print(f"errors={len(result['errors'])}")
    print(f"pruned={len(removed)}")
    print(f"asset_index={asset_path}")
    print(f"report={report_path}")
    return 1 if result["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
