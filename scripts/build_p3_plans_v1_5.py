#!/usr/bin/env python3
"""Derive and audit UTEval 1.5 model-triggered P3 plans without building QA."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import uuid
from collections import Counter
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from usvqa.qa.frozen_splits import frozen_splits  # noqa: E402
from usvqa.qa.jsonl import read_jsonl  # noqa: E402
from usvqa.qa.p3_plan import (  # noqa: E402
    audit_p3_plans,
    derive_p3_plan,
    frame_evidence_from_records,
)
from usvqa.runtime.schemas import validate_contract  # noqa: E402


POLICY_CONFIG = Path("configs/p3_optimized_v1/trigger_policies.json")
DATASET_CONFIG = {
    "maternal_fetal_iugc2024": {
        "videos": Path("data/manifests/frames_v1/maternal_fetal_iugc2024/videos.jsonl"),
        "evidence": [Path("data/annotations/benchmark_v1.4/_build_artifacts/maternal_fetal_iugc2024/evidence.jsonl")],
        "templates": Path("configs/datasets/maternal_fetal_iugc2024/qa_templates.json"),
    },
    "busv_breastvid": {
        "videos": Path("data/manifests/frames_v1/busv_breastvid/videos.jsonl"),
        "evidence": [Path("data/annotations/benchmark_v1.4/_build_artifacts/busv_breastvid/evidence.jsonl")],
        "templates": Path("configs/datasets/busv_breastvid/qa_templates.json"),
    },
    "thyroid_cine_clip": {
        "videos": Path("data/manifests/frames_v1/thyroid_cine_clip/videos.jsonl"),
        "evidence": [Path("data/annotations/benchmark_v1.4/_build_artifacts/thyroid_cine_clip/evidence.jsonl")],
        "templates": Path("configs/datasets/thyroid_cine_clip/qa_templates.json"),
    },
    "brachial_plexus_us": {
        "videos": Path("data/manifests/frames_v1/brachial_plexus_us/videos.jsonl"),
        "evidence": [
            Path("data/annotations/benchmark_v1.4/_build_artifacts/brachial_plexus_us/evidence.jsonl"),
            Path("data/annotations/benchmark_v1.4/_build_artifacts/brachial_plexus_us/derived_evidence.jsonl"),
        ],
        "templates": Path("configs/datasets/brachial_plexus_us/qa_templates.json"),
    },
}


def build_plans(
    repo_root: Path,
    *,
    language: str,
    datasets: list[str] | None = None,
    limit_videos: int | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Build plans in memory only; callers decide whether to persist them."""
    if language not in {"en", "zh"}:
        raise ValueError(f"Unsupported P3 language: {language}")
    selected = datasets or list(DATASET_CONFIG)
    unknown = sorted(set(selected) - set(DATASET_CONFIG))
    if unknown:
        raise ValueError(f"Unknown P3 datasets: {unknown}")

    policy_document = _object(repo_root / POLICY_CONFIG)
    policy_by_dataset = {
        dataset: {str(row["policy_id"]): row for row in rows}
        for dataset, rows in policy_document["p3_dataset_policies"].items()
    }
    plans_by_dataset: dict[str, list[dict[str, Any]]] = {}
    all_videos: dict[str, dict[str, Any]] = {}
    excluded: Counter[str] = Counter()

    for dataset in selected:
        config = DATASET_CONFIG[dataset]
        raw_videos = read_jsonl(repo_root / config["videos"])
        assignments = {
            row["video_id"]: row for row in frozen_splits(repo_root, dataset, raw_videos)
        }
        videos = [
            {**row, "dataset_id": dataset, "split": assignments[str(row["video_id"])]["split"]}
            for row in raw_videos
        ]
        videos.sort(key=lambda row: str(row["video_id"]))
        if limit_videos is not None:
            videos = videos[:limit_videos]
        all_videos.update({str(row["video_id"]): row for row in videos})

        evidence = [
            row
            for path in config["evidence"]
            for row in read_jsonl(repo_root / path)
        ]
        templates = _object(repo_root / config["templates"])["templates"]
        dataset_plans: list[dict[str, Any]] = []
        for video in videos:
            video_id = str(video["video_id"])
            policy_id = _policy_for_video(dataset, video_id, evidence)
            policy = policy_by_dataset[dataset][policy_id]
            template_ids = sorted(
                str(row["template_id"])
                for row in templates
                if row.get("enabled", True)
                and row.get("protocol") == "P3"
                and row.get("trigger_policy_id") == policy_id
            )
            frame_evidence = frame_evidence_from_records(
                video_id=video_id,
                policy_id=policy_id,
                evidence_records=evidence,
            )
            plan = derive_p3_plan(
                video=video,
                policy_id=policy_id,
                event_type=str(policy["event_code"]),
                gate_question=str(policy["event_gate"]["question"][language]),
                template_ids=template_ids,
                frame_evidence=frame_evidence,
            )
            if plan is None:
                excluded[f"{dataset}:no_positive_interval"] += 1
                continue
            validate_contract(repo_root, "p3_instance", plan)
            dataset_plans.append(plan)
        plans_by_dataset[dataset] = dataset_plans

    combined = [plan for dataset in selected for plan in plans_by_dataset[dataset]]
    errors = audit_p3_plans(combined, all_videos)
    if errors:
        raise ValueError("P3 plan audit failed: " + "; ".join(errors[:20]))
    report = {
        "schema_version": "p3_plan_build_report.v1",
        "benchmark_version": "1.5",
        "language": language,
        "execution_tracks": ["model_triggered"],
        "instance_count": len(combined),
        "counts_by_dataset": {
            dataset: len(plans_by_dataset[dataset]) for dataset in selected
        },
        "counts_by_policy": dict(
            sorted(Counter(str(row["trigger_policy_id"]) for row in combined).items())
        ),
        "excluded": dict(sorted(excluded.items())),
        "status": "passed",
    }
    return plans_by_dataset, report


def _policy_for_video(
    dataset: str, video_id: str, evidence: list[dict[str, Any]]
) -> str:
    if dataset != "busv_breastvid":
        return {
            "maternal_fetal_iugc2024": "p3.iugc.standard_plane_onset",
            "thyroid_cine_clip": "p3.thyroid.high_mask_area_onset",
            "brachial_plexus_us": "p3.brachial.no_needle_high_mask_area_onset",
        }[dataset]
    instances = {
        (row.get("annotation") or {}).get("instance_id")
        for row in evidence
        if row.get("video_id") == video_id and row.get("evidence_type") == "lesion_roi"
    }
    instances.discard(None)
    return (
        "p3.busv.multi_first_confirmed_window"
        if len(instances) > 1
        else "p3.busv.single_high_bbox_area_onset"
    )


def _object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _render(rows: list[dict[str, Any]]) -> bytes:
    return b"".join(
        (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        for row in rows
    )


def _atomic_write(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_bytes(content)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--language", action="append", choices=("en", "zh"), dest="languages")
    parser.add_argument("--dataset", action="append", choices=tuple(DATASET_CONFIG), dest="datasets")
    parser.add_argument("--limit-videos", type=int)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--output-root", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.limit_videos is not None and args.limit_videos <= 0:
        raise ValueError("--limit-videos must be positive")
    if args.write != (args.output_root is not None):
        raise ValueError("Writing requires both --write and --output-root")
    repo_root = args.repo_root.resolve()
    languages = list(dict.fromkeys(args.languages or ["en", "zh"]))
    reports: dict[str, Any] = {}
    payloads: dict[Path, bytes] = {}
    for language in languages:
        plans_by_dataset, report = build_plans(
            repo_root,
            language=language,
            datasets=args.datasets,
            limit_videos=args.limit_videos,
        )
        reports[language] = report
        combined = [
            plan for dataset in (args.datasets or list(DATASET_CONFIG))
            for plan in plans_by_dataset[dataset]
        ]
        if args.output_root is not None:
            root = args.output_root if args.output_root.is_absolute() else repo_root / args.output_root
            payloads[root / f"p3_instances.{language}.jsonl"] = _render(combined)
            for dataset, plans in plans_by_dataset.items():
                payloads[root / dataset / f"p3_instances.{language}.jsonl"] = _render(plans)
    if args.write:
        root = args.output_root if args.output_root.is_absolute() else repo_root / args.output_root
        if root.exists():
            raise FileExistsError(f"Refusing to replace P3 staging root: {root}")
        for path, content in payloads.items():
            _atomic_write(path, content)
        manifest = {
            "schema_version": "p3_plan_staging_manifest.v1",
            "benchmark_version": "1.5",
            "reports": reports,
            "artifacts": {
                path.relative_to(root).as_posix(): {
                    "bytes": len(content),
                    "sha256": hashlib.sha256(content).hexdigest(),
                }
                for path, content in sorted(payloads.items())
            },
        }
        _atomic_write(root / "p3_plan_manifest.json", (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(json.dumps({"action": "written" if args.write else "audited_in_memory", "reports": reports}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
