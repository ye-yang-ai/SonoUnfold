"""Build Benchmark v1.4 Thyroid P3 high-mask-area onset gold."""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from collections import defaultdict
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from usvqa.qa.p3 import derive_high_information_interval  # noqa: E402


DATASET = "thyroid_cine_clip"
POLICY_ID = "p3.thyroid.high_mask_area_onset"


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def build(repo_root: Path) -> list[dict]:
    videos = _read_jsonl(repo_root / "data/manifests/frames_v1" / DATASET / "videos.jsonl")
    evidence = _read_jsonl(
        repo_root
        / "data/annotations/benchmark_v1.4/_build_artifacts"
        / DATASET
        / "evidence.jsonl"
    )
    areas_by_video: dict[str, dict[int, int]] = defaultdict(dict)
    evidence_by_video_frame: dict[str, dict[int, str]] = defaultdict(dict)
    for row in evidence:
        if row["evidence_type"] == "lesion_segmentation":
            areas_by_video[row["video_id"]][row["frame_start"]] = row["annotation"]["mask_area_pixels"]
            evidence_by_video_frame[row["video_id"]][row["frame_start"]] = row["evidence_id"]

    rows: list[dict] = []
    for video in videos:
        video_id = video["video_id"]
        areas = areas_by_video[video_id]
        if set(areas) != set(range(video["num_frames"])):
            raise ValueError(f"Incomplete segmentation sequence: {video_id}")
        interval = derive_high_information_interval(sorted(areas.items()))
        if interval is None:
            raise ValueError(f"No positive high-information interval: {video_id}")
        c = interval.event_start_frame
        b = interval.event_end_frame
        rows.append({
            "p3_instance_id": f"{video_id}__p3__high_mask_area_onset",
            "video_id": video_id,
            "trigger_policy_id": POLICY_ID,
            "gold_event": {
                "event_id": f"{video_id}__p3__lesion_high_mask_area_onset__f{c:06d}",
                "event_start_frame": c,
                "confirmation_frame": c,
                "event_end_frame": b,
                "valid_detection_window": {"start_frame": c, "end_frame": b},
                "evidence_ids": [evidence_by_video_frame[video_id][c]],
                "gold_before_confirmation": "No",
                "gold_at_confirmation": "Yes",
            },
            "gold_derivation": interval.as_dict(),
            "model_input_visibility": {
                "visible_range_at_t": "frames_0_through_t",
                "hidden": ["confirmation_frame", "mask", "mask_area_pixels", "future_frames", "total_frames"],
            },
            "stop_conditions": ["first_model_positive", "video_end"],
            "semantic_scope": "dataset_defined_roi_high_area_interval_not_clinical_standard_plane",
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
            output = args.repo_root / "data/annotations/benchmark_v1.4" / DATASET / "runs/p3_trigger_gold.jsonl"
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
            "policy_id": POLICY_ID,
            "instances": len(rows),
        }, ensure_ascii=False))
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"P3 trigger gold generation failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
