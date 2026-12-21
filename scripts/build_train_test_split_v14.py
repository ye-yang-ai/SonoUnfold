"""Build the v1.4 train/test split and derived QA JSONL files.

The source media manifests remain unchanged.  This script assigns one final
split per video, then applies that assignment to every QA row for the video.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


DATASETS = (
    "brachial_plexus_us",
    "busv_breastvid",
    "covid_blues",
    "covidx_us",
    "maternal_fetal_iugc2024",
    "pocovid_pocus",
    "thyroid_cine_clip",
)
PROTOCOLS = ("P1", "P2", "P3", "P4")
LANGUAGES = ("en", "zh")
DEFAULT_RATIO = 0.10
ASSIGNMENT_VERSION = "benchmark_v1.4_train_test_90_10_20261017"
RATIO_LABEL = "9:1"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number} is not an object")
            rows.append(value)
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def stable_unit(value: str, seed: int) -> float:
    digest = hashlib.sha256(f"{seed}:{value}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(2**64)


def source_rows(root: Path) -> tuple[dict[str, dict[str, dict[str, Any]]], dict[str, dict[str, str]]]:
    videos: dict[str, dict[str, dict[str, Any]]] = {}
    source_groups: dict[str, dict[str, str]] = {}
    for dataset in DATASETS:
        rows = read_jsonl(root / "data/manifests/frames_v1" / dataset / "videos.jsonl")
        videos[dataset] = {str(row["video_id"]): row for row in rows}
        groups = {}
        for row in read_jsonl(root / "data/manifests/frames_v1" / dataset / "qa_splits.jsonl"):
            if row.get("video_id"):
                groups[str(row["video_id"])] = str(row.get("split_group_id") or row["video_id"])
        source_groups[dataset] = groups
    return videos, source_groups


def load_all_qa(root: Path) -> dict[str, dict[str, list[dict[str, Any]]]]:
    result: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for dataset in DATASETS:
        result[dataset] = {}
        for language in LANGUAGES:
            paths = [root / "data/annotations/benchmark_v1.4" / dataset / f"qa.{language}.jsonl"]
            if dataset == "maternal_fetal_iugc2024":
                paths.append(root / "data/annotations/benchmark_v1.4" / dataset / f"qa.{language}.train.jsonl")
            rows: list[dict[str, Any]] = []
            seen: set[str] = set()
            for path in paths:
                for row in read_jsonl(path):
                    qa_id = str(row.get("qa_id", ""))
                    if qa_id and qa_id in seen:
                        continue
                    if qa_id:
                        seen.add(qa_id)
                    rows.append(row)
            result[dataset][language] = rows
    return result


def rare_video_ids(dataset: str, rows: list[dict[str, Any]]) -> tuple[set[str], dict[str, set[str]]]:
    by_video: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        template_id = str(row.get("template_id", ""))
        video_id = str(row.get("video_id", ""))
        if video_id and (template_id.startswith("multi_") or template_id.startswith("with_needle_")):
            by_video[video_id].add(template_id)
    return set(by_video), by_video


def template_base(template_id: str) -> str:
    """Collapse generated checkpoint/variant suffixes to the configured template."""
    parts = template_id.split("__")
    return "__".join(part for part in parts if not part.isdigit() and part not in {"25", "50", "75"})


def assign(
    root: Path,
    ratio: float,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, dict[str, Any]]]]:
    videos, groups = source_rows(root)
    all_qa = load_all_qa(root)
    assignments: list[dict[str, Any]] = []
    assignment_map: dict[str, dict[str, dict[str, Any]]] = {}
    for dataset in DATASETS:
        dataset_rows = all_qa[dataset]["en"]
        rare_ids, rare_templates = rare_video_ids(dataset, dataset_rows)
        dataset_map: dict[str, dict[str, Any]] = {}
        group_to_ids: dict[str, list[str]] = defaultdict(list)
        for video_id, video in videos[dataset].items():
            source_split = str(video.get("split", "unassigned"))
            group_id = groups[dataset].get(video_id, video_id)
            group_to_ids[group_id].append(video_id)

        forced_test_groups: set[str] = set()
        for video_id in rare_ids:
            if video_id in videos[dataset]:
                forced_test_groups.add(groups[dataset].get(video_id, video_id))

        # Preserve the two explicitly specified source partitions first.
        for group_id, video_ids in sorted(group_to_ids.items()):
            group_rows = [videos[dataset][video_id] for video_id in video_ids]
            source_splits = {str(row.get("split", "unassigned")) for row in group_rows}
            if dataset == "maternal_fetal_iugc2024":
                final_split = "train" if source_splits == {"train"} else "test"
                reason = "official_source_train" if final_split == "train" else "official_source_val_test"
            elif dataset == "busv_breastvid":
                if "val" in source_splits or group_id in forced_test_groups:
                    final_split = "test"
                    reason = "official_source_val" if "val" in source_splits else "rare_template_multi_instance"
                else:
                    final_split = "train"
                    reason = "official_source_train_remaining"
            elif dataset == "brachial_plexus_us" and group_id in forced_test_groups:
                final_split = "test"
                reason = "rare_template_with_needle"
            else:
                final_split = "test" if stable_unit(group_id, seed) < ratio else "train"
                reason = "deterministic_group_hash_90_10"
            for video_id in video_ids:
                source_split = str(videos[dataset][video_id].get("split", "unassigned"))
                template_ids = sorted(rare_templates.get(video_id, set()))
                row = {
                    "dataset_id": dataset,
                    "video_id": video_id,
                    "group_id": group_id,
                    "source_split": source_split,
                    "data_split": final_split,
                    "assignment_reason": reason,
                    "rare_template_ids": template_ids,
                    "video_manifest": f"data/manifests/frames_v1/{dataset}/videos.jsonl",
                    "frame_manifest": f"data/manifests/frames_v1/{dataset}/frame_index.jsonl",
                    "frame_dir": videos[dataset][video_id].get("frame_dir"),
                    "source_media_path": videos[dataset][video_id].get("source_path"),
                    "media_type": videos[dataset][video_id].get("media_type", "frame_sequence"),
                    "num_frames": videos[dataset][video_id].get("num_frames"),
                    "assignment_version": ASSIGNMENT_VERSION,
                }
                assignments.append(row)
                dataset_map[video_id] = row
        assignment_map[dataset] = dataset_map
    assignments.sort(key=lambda row: (row["dataset_id"], row["video_id"]))
    return assignments, assignment_map


def augment_row(row: dict[str, Any], assignment: dict[str, Any]) -> dict[str, Any]:
    output = dict(row)
    output["dataset_id"] = assignment["dataset_id"]
    output["split"] = assignment["data_split"]
    output["data_split"] = assignment["data_split"]
    output["source_split"] = assignment["source_split"]
    output["split_assignment_id"] = f"{assignment['dataset_id']}::{assignment['video_id']}"
    runtime = dict(output.get("runtime_input") or {})
    runtime.setdefault("frame_manifest", assignment["frame_manifest"])
    runtime.setdefault("frame_dir", assignment.get("frame_dir"))
    runtime.setdefault("source_media_path", assignment.get("source_media_path"))
    runtime.setdefault("media_type", assignment.get("media_type", "frame_sequence"))
    output["runtime_input"] = runtime
    return output


def build_audits(
    root: Path,
    assignments: list[dict[str, Any]],
    assignment_map: dict[str, dict[str, dict[str, Any]]],
    all_qa: dict[str, dict[str, list[dict[str, Any]]]],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    coverage: dict[str, Any] = {"version": ASSIGNMENT_VERSION, "datasets": {}}
    leakage: dict[str, Any] = {"version": coverage["version"], "datasets": {}}
    stats: dict[str, Any] = {"version": coverage["version"], "ratio": RATIO_LABEL, "datasets": {}}
    for dataset in DATASETS:
        mapping = assignment_map[dataset]
        group_splits: dict[str, set[str]] = defaultdict(set)
        for row in assignments:
            if row["dataset_id"] == dataset:
                group_splits[row["group_id"]].add(row["data_split"])
        leakage["datasets"][dataset] = {
            "cross_split_group_count": sum(len(splits) > 1 for splits in group_splits.values()),
            "groups": len(group_splits),
        }
        counts = {"videos": Counter(), "qa": Counter()}
        templates: dict[str, dict[str, Any]] = defaultdict(lambda: {"videos": {"train": set(), "test": set()}, "qa": Counter()})
        for video_id, assignment in mapping.items():
            counts["videos"][assignment["data_split"]] += 1
        for row in all_qa[dataset]["en"]:
            assignment = mapping.get(str(row.get("video_id")))
            if assignment is None:
                continue
            split = assignment["data_split"]
            counts["qa"][split] += 1
            template = template_base(str(row.get("template_id", "")))
            templates[template]["videos"][split].add(str(row["video_id"]))
            templates[template]["qa"][split] += 1
        coverage["datasets"][dataset] = {
            "templates": {
                template: {
                    "train_videos": len(values["videos"]["train"]),
                    "test_videos": len(values["videos"]["test"]),
                    "train_qa": values["qa"]["train"],
                    "test_qa": values["qa"]["test"],
                    "status": (
                        "TRAIN_ONLY"
                        if dataset == "maternal_fetal_iugc2024" and template.startswith("train_")
                        else ("PASS" if values["videos"]["test"] else "FAIL")
                    ),
                }
                for template, values in sorted(templates.items())
            }
        }
        stats["datasets"][dataset] = {
            "videos": dict(counts["videos"]),
            "qa": dict(counts["qa"]),
            "qa_by_protocol_split": {},
        }
        for row in all_qa[dataset]["en"]:
            assignment = mapping.get(str(row.get("video_id")))
            if assignment is None:
                continue
            key = f"{assignment['data_split']}::{row.get('protocol', 'UNKNOWN')}"
            stats["datasets"][dataset]["qa_by_protocol_split"][key] = stats["datasets"][dataset]["qa_by_protocol_split"].get(key, 0) + 1
    return coverage, leakage, stats


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--test-ratio", type=float, default=DEFAULT_RATIO)
    parser.add_argument("--seed", type=int, default=20261016)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if not 0 < args.test_ratio < 1:
        raise ValueError("--test-ratio must be between 0 and 1")
    root = args.repo_root.resolve()
    assignments, assignment_map = assign(root, args.test_ratio, args.seed)
    all_qa = load_all_qa(root)
    coverage, leakage, stats = build_audits(root, assignments, assignment_map, all_qa)
    output_root = root / "data/annotations/benchmark_v1.4"
    if args.write:
        write_jsonl(output_root / "split_assignments.jsonl", assignments)
        for dataset in DATASETS:
            for language in LANGUAGES:
                rows = []
                for row in all_qa[dataset][language]:
                    assignment = assignment_map[dataset].get(str(row.get("video_id")))
                    if assignment is None:
                        raise ValueError(f"QA video is absent from assignments: {dataset}/{row.get('video_id')}")
                    rows.append(augment_row(row, assignment))
                rows.sort(key=lambda row: str(row.get("qa_id", "")))
                write_jsonl(output_root / dataset / f"qa.{language}.jsonl", rows)
                write_jsonl(
                    output_root / dataset / f"p1_p2_p4_qa.{language}.jsonl",
                    [row for row in rows if str(row.get("protocol")) in {"P1", "P2", "P4"}],
                )
                write_jsonl(
                    output_root / dataset / f"p3_qa.{language}.jsonl",
                    [row for row in rows if str(row.get("protocol")) == "P3"],
                )
                for split in ("train", "test"):
                    split_rows = [row for row in rows if row["data_split"] == split]
                    write_jsonl(
                        output_root / dataset / f"qa.{language}.{split}.jsonl",
                        split_rows,
                    )
                    write_jsonl(output_root / dataset / f"p1_p2_p4_qa.{language}.{split}.jsonl", [row for row in split_rows if str(row.get("protocol")) in {"P1", "P2", "P4"}])
                    write_jsonl(output_root / dataset / f"p3_qa.{language}.{split}.jsonl", [row for row in split_rows if str(row.get("protocol")) == "P3"])
        for language in LANGUAGES:
            merged = []
            for dataset in DATASETS:
                merged.extend(read_jsonl(output_root / dataset / f"qa.{language}.jsonl"))
            merged.sort(key=lambda row: str(row.get("qa_id", "")))
            write_jsonl(output_root / f"qa.{language}.jsonl", merged)
            write_jsonl(output_root / f"p1_p2_p4_qa.{language}.jsonl", [row for row in merged if str(row.get("protocol")) in {"P1", "P2", "P4"}])
            write_jsonl(output_root / f"p3_qa.{language}.jsonl", [row for row in merged if str(row.get("protocol")) == "P3"])
            for split in ("train", "test"):
                split_rows = [row for row in merged if row["data_split"] == split]
                write_jsonl(output_root / f"qa.{language}.{split}.jsonl", split_rows)
                write_jsonl(output_root / f"p1_p2_p4_qa.{language}.{split}.jsonl", [row for row in split_rows if str(row.get("protocol")) in {"P1", "P2", "P4"}])
                write_jsonl(output_root / f"p3_qa.{language}.{split}.jsonl", [row for row in split_rows if str(row.get("protocol")) == "P3"])
        artifact_root = output_root / "_build_artifacts" / "global"
        artifact_root.mkdir(parents=True, exist_ok=True)
        (artifact_root / "template_coverage_audit.json").write_text(json.dumps(coverage, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (artifact_root / "leakage_audit.json").write_text(json.dumps(leakage, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (output_root / "split_statistics.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"assignments": len(assignments), "coverage": coverage, "leakage": leakage, "stats": stats}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
