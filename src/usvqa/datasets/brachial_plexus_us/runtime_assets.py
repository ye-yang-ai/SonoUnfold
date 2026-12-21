"""Precompute P3 runtime S4 assets for every eligible query frame."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image

from usvqa.paths import repository_path
from usvqa.qa.frozen_splits import frozen_splits
from usvqa.qa.jsonl import read_jsonl

from .evidence import DEFAULT_FRAMES, DEFAULT_OUTPUT as DEFAULT_DERIVED_EVIDENCE, DEFAULT_VIDEOS
from .qa import (
    DATASET_ID,
    _group_evidence,
    _overlay,
    _p3_confirmation,
    _read_profile,
    _track,
    DEFAULT_PROFILES,
)


DEFAULT_RUNTIME_ASSET_INDEX = Path(
    "data/annotations/benchmark_v1.4/brachial_plexus_us/p3_runtime_asset_index.jsonl"
)
DEFAULT_RUNTIME_ASSET_REPORT = Path(
    "data/annotations/benchmark_v1.4/_build_artifacts/brachial_plexus_us/runs/p3_runtime_asset_report.json"
)


def build_p3_runtime_assets(
    repo_root: Path,
    *,
    profile_id: str = "brachial_all_5s3w_v1",
    splits: set[str] | None = None,
    tracks: set[str] | None = None,
    limit_videos: int | None = None,
) -> dict[str, Any]:
    """Render deterministic S4 choices for every eligible P3 runtime frame."""
    repo_root = repo_root.resolve()
    profile = _read_profile(repo_root / DEFAULT_PROFILES, profile_id)
    videos = read_jsonl(repo_root / DEFAULT_VIDEOS)
    frames = read_jsonl(repo_root / DEFAULT_FRAMES)
    derived = read_jsonl(repo_root / DEFAULT_DERIVED_EVIDENCE)
    grouped = _group_evidence(derived)
    split_rows = frozen_splits(repo_root, DATASET_ID, videos)
    assigned = {str(row["video_id"]): str(row["split"]) for row in split_rows}
    selected_splits = splits or set(profile["output_splits"])
    selected_tracks = tracks or {"with_needle"}
    selected_videos = [
        dict(video, split=assigned[str(video["video_id"])])
        for video in videos
        if assigned[str(video["video_id"])] in selected_splits and _track(video) in selected_tracks
    ]
    selected_videos.sort(key=lambda row: str(row["video_id"]))
    if limit_videos is not None:
        selected_videos = selected_videos[:limit_videos]
    frame_map = {(str(row["video_id"]), int(row["frame_index"])): row for row in frames}

    rows: dict[str, dict[str, Any]] = {}
    skipped: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    for video in selected_videos:
        video_id = str(video["video_id"])
        track = _track(video)
        by_type = grouped[video_id]
        if _p3_confirmation(by_type, track) is None:
            skipped.append({"video_id": video_id, "reason": "no_stable_confirmation"})
            continue
        geometry_type = "needle_target_geometry" if track == "with_needle" else "nerve_target_geometry"
        state_key = "joint_clear_state" if track == "with_needle" else "localizable_state"
        asset_type = (
            "needle_target_overlay_with_reference_frame"
            if track == "with_needle"
            else "nerve_target_overlay_with_reference_frame"
        )
        for geometry in by_type.get(geometry_type, []):
            if geometry["annotation"].get(state_key) != 1:
                counts[f"{track}_ineligible_frames"] += 1
                continue
            frame = int(geometry["frame_start"])
            assets, answer, reference = _overlay(
                repo_root=repo_root,
                video_id=video_id,
                frame=frame,
                track=track,
                frame_row=frame_map[(video_id, frame)],
                geometry=geometry,
                asset_type=asset_type,
                asset_rows=rows,
            )
            overlay_set_id = next(iter({Path(path).parent.name for path in assets.values()}))
            rows[overlay_set_id].update(
                {
                    "runtime_lookup_key": f"{video_id}+{frame}+{asset_type}",
                    "choice_assets": assets,
                    "answer": answer,
                    "reference_asset": reference,
                    "execution_tracks": ["model_triggered"],
                    "ineligible_query_frame_behavior": "skip_s4_without_frame_substitution",
                }
            )
            counts[f"{track}_eligible_frames"] += 1

    asset_rows = [rows[key] for key in sorted(rows)]
    errors: list[dict[str, Any]] = []
    for row in asset_rows:
        choices = row["choice_assets"]
        if set(choices) != {"A", "B"} or row["answer"] != row["correct_choice"]:
            errors.append({"overlay_set_id": row["overlay_set_id"], "message": "invalid choices or answer"})
            continue
        reference = repository_path(repo_root, row["reference_asset"])
        if not reference.is_file():
            errors.append({"overlay_set_id": row["overlay_set_id"], "message": "missing reference asset"})
            continue
        with Image.open(reference) as source:
            expected_size = source.size
        for choice, relative in choices.items():
            path = repository_path(repo_root, relative)
            if not path.is_file():
                errors.append({"overlay_set_id": row["overlay_set_id"], "choice": choice, "message": "missing choice asset"})
                continue
            with Image.open(path) as source:
                if source.size != expected_size:
                    errors.append(
                        {
                            "overlay_set_id": row["overlay_set_id"],
                            "choice": choice,
                            "message": "choice size differs from reference",
                        }
                    )
    report = {
        "dataset": DATASET_ID,
        "profile_id": profile_id,
        "splits": sorted(selected_splits),
        "tracks": sorted(selected_tracks),
        "default_scope": "precompute_all_joint_geometry_eligible_frames",
        "video_count": len(selected_videos),
        "asset_set_count": len(asset_rows),
        "counts": dict(sorted(counts.items())),
        "skipped_count": len(skipped),
        "error_count": len(errors),
    }
    return {"asset_index": asset_rows, "report": report, "errors": errors, "skipped": skipped}
