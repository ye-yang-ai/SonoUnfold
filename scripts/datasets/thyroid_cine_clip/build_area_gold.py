"""Derive auditable P1/P2 area-comparison gold without visual review."""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from collections import Counter, defaultdict
from pathlib import Path


DATASET = "thyroid_cine_clip"
REPO_ROOT = Path(__file__).resolve().parents[3]
CHECKPOINTS = (("25_percent", 1, 4), ("50_percent", 1, 2), ("75_percent", 3, 4))


def phase_gold(areas: list[int]) -> tuple[str | None, str | None, int | None]:
    if not areas or any(area <= 0 for area in areas):
        return None, "missing_or_empty_mask", None
    peak_frame = max(range(len(areas)), key=lambda index: (areas[index], -index))
    phase = min(2, 3 * peak_frame // len(areas))
    other_max = max(
        (area for index, area in enumerate(areas) if min(2, 3 * index // len(areas)) != phase),
        default=0,
    )
    if 20 * other_max >= 19 * areas[peak_frame]:
        return None, "cross_phase_peak_margin_under_5pct", peak_frame
    return "ABC"[phase], None, peak_frame


def comparison_gold(current: int, prior: int) -> tuple[str | None, str | None]:
    if current <= 0 or prior <= 0:
        return None, "missing_or_empty_mask"
    if 4 * current >= 5 * prior:
        return "A", None
    if 4 * current <= 3 * prior:
        return "C", None
    if 20 * current >= 17 * prior and 20 * current <= 23 * prior:
        return "B", None
    return None, "area_ratio_in_ambiguity_band"


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def build(repo_root: Path) -> list[dict]:
    videos = _read_jsonl(repo_root / "data/manifests/frames_v1" / DATASET / "videos.jsonl")
    evidence = _read_jsonl(repo_root / "data/annotations/benchmark_v1.4" / DATASET / "evidence.jsonl")
    frames: dict[str, dict[int, dict]] = defaultdict(dict)
    references: dict[str, dict] = {}
    for row in evidence:
        video_id = row["video_id"]
        if row["evidence_type"] == "lesion_segmentation":
            index = row["frame_start"]
            if index in frames[video_id] or index != row["frame_end"]:
                raise ValueError(f"Duplicate or non-frame segmentation: {video_id} frame {index}")
            frames[video_id][index] = row
        elif row["evidence_type"] == "lesion_max_area_reference_frame":
            if video_id in references:
                raise ValueError(f"Duplicate max-area reference: {video_id}")
            references[video_id] = row

    rows: list[dict] = []
    for video in videos:
        video_id = video["video_id"]
        num_frames = video["num_frames"]
        if set(frames[video_id]) != set(range(num_frames)):
            raise ValueError(f"Incomplete segmentation: {video_id}")
        frame_rows = [frames[video_id][index] for index in range(num_frames)]
        areas = [row["annotation"]["mask_area_pixels"] for row in frame_rows]
        answer, skip, peak = phase_gold(areas)
        reference = references.get(video_id)
        if peak is not None and (reference is None or reference["frame_start"] != peak):
            raise ValueError(f"Reference frame disagrees with segmentation maximum: {video_id}")
        rows.append({
            "video_id": video_id,
            "template_id": "p1_s3_peak_area_phase",
            "status": "ready" if answer else "skipped",
            "answer_id": answer,
            "skip_reason": skip,
            "peak_frame_index": peak,
            "peak_area_pixels": areas[peak] if peak is not None else None,
            "reference_evidence_id": reference["evidence_id"] if reference else None,
            "gold_visibility": "offline_only",
        })
        for checkpoint, numerator, denominator in CHECKPOINTS:
            query_frame = numerator * (num_frames - 1) // denominator
            prior_frame = query_frame // 2
            answer, skip = comparison_gold(areas[query_frame], areas[prior_frame])
            rows.append({
                "video_id": video_id,
                "template_id": "p2_s3_area_vs_prefix",
                "checkpoint": checkpoint,
                "query_frame_index": query_frame,
                "prior_frame_index": prior_frame,
                "status": "ready" if answer else "skipped",
                "answer_id": answer,
                "skip_reason": skip,
                "current_area_pixels": areas[query_frame],
                "prior_area_pixels": areas[prior_frame],
                "gold_visibility": "offline_only",
            })
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        rows = build(args.repo_root.resolve())
        if not args.dry_run:
            output = args.repo_root / "data/annotations/benchmark_v1.4" / DATASET / "runs/area_gold_candidates.jsonl"
            output.parent.mkdir(parents=True, exist_ok=True)
            temporary = output.with_name(f".{output.name}.{uuid.uuid4().hex}.tmp")
            try:
                with temporary.open("w", encoding="utf-8", newline="\n") as handle:
                    for row in rows:
                        handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                temporary.replace(output)
            finally:
                temporary.unlink(missing_ok=True)
        print(json.dumps({
            "status": "dry_run" if args.dry_run else "complete",
            "rows": len(rows),
            "by_template_and_status": {
                f"{template}:{status}": count
                for (template, status), count in sorted(Counter(
                    (row["template_id"], row["status"]) for row in rows
                ).items())
            },
        }, ensure_ascii=False))
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"Area gold generation failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
