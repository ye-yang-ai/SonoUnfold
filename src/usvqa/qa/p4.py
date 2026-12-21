"""Shared temporal primitives for Benchmark v1.4 P4 generation."""

from __future__ import annotations

import bisect
from collections import Counter
import hashlib
import itertools
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from PIL import Image, ImageOps


@dataclass(frozen=True)
class P4TimingSpec:
    history_seconds: float
    sampling_fps: float
    horizon_seconds: float
    bins_seconds: tuple[tuple[float, float], ...]
    track: str

    @property
    def sample_count(self) -> int:
        intervals = self.history_seconds * self.sampling_fps
        if not math.isclose(intervals, round(intervals), abs_tol=1e-9):
            raise ValueError("P4 history_seconds * sampling_fps must be an integer")
        return int(round(intervals)) + 1


def stable_rank(seed: int, *parts: object) -> str:
    payload = "|".join((str(seed), *(str(part) for part in parts)))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_timeline(
    video: dict[str, Any],
    frame_rows: Iterable[dict[str, Any]],
) -> tuple[list[int], list[float]] | None:
    """Return an ordered, complete real-time axis or None when time is unavailable."""
    rows = sorted(frame_rows, key=lambda row: int(row["frame_index"]))
    expected_count = int(video.get("num_frames") or 0)
    if expected_count <= 0 or len(rows) != expected_count:
        return None
    indices = [int(row["frame_index"]) for row in rows]
    if indices != list(range(expected_count)):
        return None

    raw_timestamps = [row.get("timestamp_sec") for row in rows]
    if all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in raw_timestamps):
        timestamps = [float(value) for value in raw_timestamps]
    else:
        fps = video.get("fps")
        if not isinstance(fps, (int, float)) or isinstance(fps, bool) or float(fps) <= 0:
            return None
        timestamps = [index / float(fps) for index in indices]

    if any(not math.isfinite(value) for value in timestamps):
        return None
    if any(right <= left for left, right in zip(timestamps, timestamps[1:])):
        return None
    return indices, timestamps


def build_benchmark_timeline(
    video: dict[str, Any],
    frame_rows: Iterable[dict[str, Any]],
    benchmark_fps: float,
) -> tuple[list[int], list[float]] | None:
    """Assign a reproducible presentation clock to a complete ordered frame sequence."""
    if benchmark_fps <= 0:
        raise ValueError("benchmark_fps must be positive")
    rows = sorted(frame_rows, key=lambda row: int(row["frame_index"]))
    expected_count = int(video.get("num_frames") or 0)
    if expected_count <= 0 or len(rows) != expected_count:
        return None
    indices = [int(row["frame_index"]) for row in rows]
    if indices != list(range(expected_count)):
        return None
    return indices, [position / benchmark_fps for position in range(expected_count)]


def source_time_audit(
    video: dict[str, Any],
    frame_rows: Iterable[dict[str, Any]],
    *,
    query_frame: int,
    target_frame: int | None,
) -> dict[str, Any]:
    """Record source timing when available without using it for benchmark gold."""
    timeline = build_timeline(video, frame_rows)
    if timeline is None:
        return {"role": "audit_only", "available": False}
    _, timestamps = timeline
    result: dict[str, Any] = {
        "role": "audit_only",
        "available": True,
        "source_fps": video.get("fps"),
        "timestamp_source": video.get("timestamp_source"),
        "query_timestamp_sec": round(timestamps[query_frame], 6),
    }
    if target_frame is not None:
        result.update(
            {
                "target_timestamp_sec": round(timestamps[target_frame], 6),
                "time_to_target_seconds": round(
                    timestamps[target_frame] - timestamps[query_frame], 6
                ),
            }
        )
    return result


def complete_window(
    timestamps: list[float],
    query_frame: int,
    spec: P4TimingSpec,
) -> bool:
    if query_frame < 0 or query_frame >= len(timestamps):
        return False
    query_time = timestamps[query_frame]
    return (
        query_time - timestamps[0] >= spec.history_seconds - 1e-9
        and timestamps[-1] - query_time >= spec.horizon_seconds - 1e-9
    )


def frames_in_window(
    timestamps: list[float],
    start_time: float,
    end_time: float,
) -> range:
    """Return frame positions whose timestamps lie in the closed time window."""
    start = bisect.bisect_left(timestamps, start_time - 1e-9)
    end = bisect.bisect_right(timestamps, end_time + 1e-9)
    return range(start, end)


def first_future_target(
    timestamps: list[float],
    query_frame: int,
    target_frames: Iterable[int],
    horizon_seconds: float,
) -> int | None:
    query_time = timestamps[query_frame]
    limit = query_time + horizon_seconds
    eligible = [
        frame
        for frame in target_frames
        if 0 <= frame < len(timestamps)
        and query_time < timestamps[frame] <= limit + 1e-9
    ]
    return min(eligible, key=lambda frame: (timestamps[frame], frame)) if eligible else None


def time_to_bin(
    delta_seconds: float,
    bins_seconds: tuple[tuple[float, float], ...],
) -> int:
    """Map a positive delta to frozen (lower, upper] bins."""
    for index, (lower, upper) in enumerate(bins_seconds):
        if float(lower) < delta_seconds <= float(upper) + 1e-9:
            return index
    raise ValueError(f"P4 delta {delta_seconds:.9f}s is outside configured bins")


def fixed_history_query(
    *,
    video_id: str,
    query_frame: int,
    indices: list[int],
    timestamps: list[float],
    spec: P4TimingSpec,
    seed: int,
) -> dict[str, Any]:
    """Build the model-visible fixed-rate history description for one query."""
    if not complete_window(timestamps, query_frame, spec):
        raise ValueError(f"Incomplete P4 window for {video_id} frame {query_frame}")
    query_time = timestamps[query_frame]
    requested = [
        -spec.history_seconds + offset / spec.sampling_fps
        for offset in range(spec.sample_count)
    ]
    sampled_positions: list[int] = []
    for relative in requested[:-1]:
        target = query_time + relative
        insertion = bisect.bisect_left(timestamps, target)
        candidates = [position for position in (insertion - 1, insertion) if 0 <= position <= query_frame]
        if not candidates:
            raise ValueError(f"No source frame near requested P4 time {target:.6f}s")
        sampled_positions.append(min(candidates, key=lambda position: (abs(timestamps[position] - target), position)))
    sampled_positions.append(query_frame)
    if len(set(sampled_positions)) != spec.sample_count:
        raise ValueError(f"Source cadence cannot support {spec.sampling_fps:g} FPS sampling for {video_id}")
    if sampled_positions != sorted(sampled_positions):
        raise ValueError(f"P4 sampled frames are not chronological for {video_id}")

    return {
        "frame": query_frame,
        "trigger": "future_forecast",
        "mode": "future_forecast",
        "input_policy": "fixed_history_window",
        "time_basis": "frame_index",
        "p4_track": spec.track,
        "history_frame_count": spec.sample_count,
        "visible_frame_start": indices[sampled_positions[0]],
        "visible_frame_end": query_frame,
        "sampled_frame_indices": [indices[position] for position in sampled_positions],
        "time_metadata_visible_to_model": False,
        "forecast_frame_count": int(round(spec.horizon_seconds * spec.sampling_fps)),
        "future_gold_visibility": "evaluator_only",
        "selection_seed": seed,
        "end_of_stream": False,
        "source_end_known": False,
    }


def enumerate_single_target_cases(
    *,
    video: dict[str, Any],
    frame_rows: list[dict[str, Any]],
    target_frame: int,
    spec: P4TimingSpec,
) -> tuple[dict[int, list[dict[str, Any]]], list[dict[str, Any]]]:
    """Enumerate pre-target benchmark-clock queries for one deterministic target."""
    timeline = build_benchmark_timeline(video, frame_rows, spec.sampling_fps)
    if timeline is None:
        return {}, []
    indices, timestamps = timeline
    if target_frame not in indices:
        return {}, []
    positive: dict[int, list[dict[str, Any]]] = {
        index: [] for index in range(len(spec.bins_seconds))
    }
    negative: list[dict[str, Any]] = []
    for query in indices:
        if query >= target_frame or not complete_window(timestamps, query, spec):
            continue
        delta = timestamps[target_frame] - timestamps[query]
        case: dict[str, Any] = {
            "query": query,
            "sequence_target_frame": target_frame,
            "timeline_indices": indices,
            "timeline_timestamps": timestamps,
        }
        if delta <= spec.horizon_seconds + 1e-9:
            bin_index = time_to_bin(delta, spec.bins_seconds)
            case.update(
                {
                    "positive": True,
                    "target": target_frame,
                    "bin": bin_index,
                    "delta_seconds": delta,
                }
            )
            positive[bin_index].append(case)
        else:
            case.update(
                {"positive": False, "target": None, "bin": None, "delta_seconds": None}
            )
            negative.append(case)
    return {key: value for key, value in positive.items() if value}, negative


def generate_future_candidate_set(
    *,
    repo_root: Path,
    correct_frame_path: Path,
    negative_frame_paths: list[Path],
    output_dir: Path,
    seed_key: str,
) -> tuple[dict[str, str], str, dict[str, str]]:
    """Create a deterministic W3 image pair with one same-video distractor."""
    if len(negative_frame_paths) != 1:
        raise ValueError("P4 future candidate sets require exactly one negative")
    with Image.open(correct_frame_path) as source:
        correct = source.convert("RGB")
    variants: list[tuple[str, Image.Image]] = [("correct", correct)]
    for index, path in enumerate(negative_frame_paths, start=1):
        with Image.open(path) as source:
            image = ImageOps.fit(
                source.convert("RGB"), correct.size, method=Image.Resampling.LANCZOS
            )
        variants.append((f"hard_negative_{index}", image))
    variants.sort(key=lambda item: stable_rank(0, seed_key, item[0]))
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    variant_by_choice: dict[str, str] = {}
    correct_choice = ""
    for choice, (variant, image) in zip(("A", "B"), variants):
        path = output_dir / f"{choice}.png"
        image.save(path, format="PNG")
        paths[choice] = path.resolve().relative_to(repo_root.resolve()).as_posix()
        variant_by_choice[choice] = variant
        if variant == "correct":
            correct_choice = choice
    return paths, correct_choice, variant_by_choice


def select_distinct_video_frame_candidates(
    *,
    correct_frame_path: Path,
    ordered_candidates: list[tuple[str, int, Path]],
    count: int = 3,
) -> list[tuple[str, int, Path]]:
    """Choose pixel-distinct distractors from distinct source videos."""
    with Image.open(correct_frame_path) as source:
        target_size = source.size

    def digest(path: Path) -> str:
        with Image.open(path) as source:
            normalized = ImageOps.fit(
                source.convert("RGB"), target_size, method=Image.Resampling.LANCZOS
            )
        return hashlib.sha256(normalized.tobytes()).hexdigest()

    seen_hashes = {digest(correct_frame_path)}
    seen_videos: set[str] = set()
    selected: list[tuple[str, int, Path]] = []
    for video_id, frame, path in ordered_candidates:
        if video_id in seen_videos:
            continue
        image_digest = digest(path)
        if image_digest in seen_hashes:
            continue
        seen_videos.add(video_id)
        seen_hashes.add(image_digest)
        selected.append((video_id, frame, path))
        if len(selected) == count:
            break
    return selected


def select_same_video_non_history_candidate(
    *,
    correct_frame_path: Path,
    candidates: list[tuple[int, Path]],
    history_frames: set[int],
    query_frame: int,
    seed_key: str,
) -> tuple[int, Path, str] | None:
    """Select one pixel-distinct same-video non-target frame with audited fallback."""
    with Image.open(correct_frame_path) as source:
        target_size = source.size
        correct_digest = hashlib.sha256(source.convert("RGB").tobytes()).hexdigest()

    eligible: list[tuple[int, Path]] = []
    for frame, path in candidates:
        if frame in history_frames or not path.is_file():
            continue
        with Image.open(path) as source:
            normalized = ImageOps.fit(
                source.convert("RGB"), target_size, method=Image.Resampling.LANCZOS
            )
        if hashlib.sha256(normalized.tobytes()).hexdigest() == correct_digest:
            continue
        eligible.append((frame, path))
    preferred = [item for item in eligible if item[0] < query_frame]
    pool = preferred or eligible
    if not pool:
        return None
    frame, path = min(pool, key=lambda item: stable_rank(0, seed_key, item[0], item[1]))
    policy = (
        "same_video_pre_query_non_history_non_target"
        if preferred
        else "same_video_non_history_non_target_fallback"
    )
    return frame, path, policy


def future_candidate_asset_row(
    *,
    candidate_set_id: str,
    video_id: str,
    target_frame: int,
    source_evidence_ids: list[str],
    correct_choice: str,
    variant_by_choice: dict[str, str],
    negative_video_ids: list[str],
    negative_frame_indices: list[int],
    candidate_source_policy: str,
) -> dict[str, Any]:
    if negative_video_ids != [video_id] or len(negative_frame_indices) != 1:
        raise ValueError("P4 W3 requires one same-video distractor")
    if candidate_source_policy not in {
        "same_video_pre_query_non_history_non_target",
        "same_video_non_history_non_target_fallback",
    }:
        raise ValueError("P4 W3 candidate source policy is invalid")
    return {
        "overlay_set_id": candidate_set_id,
        "video_id": video_id,
        "frame": target_frame,
        "asset_type": "future_target_frame_candidates",
        "reference_asset": None,
        "source_evidence_ids": source_evidence_ids,
        "generator_version": "benchmark_clock_p4_future_candidates_v2_same_video_pair",
        "correct_choice": correct_choice,
        "variant_by_choice": variant_by_choice,
        "negative_video_ids": negative_video_ids,
        "negative_frame_indices": negative_frame_indices,
        "candidate_source_policy": candidate_source_policy,
        "validation_status": "passed",
    }


def _balanced_capacities(total: int, bin_count: int) -> list[tuple[int, ...]]:
    base, remainder = divmod(total, bin_count)
    values = [base + 1] * remainder + [base] * (bin_count - remainder)
    return sorted(set(itertools.permutations(values)), reverse=True)


def _capacity_match(
    support: dict[str, set[int]],
    capacities: tuple[int, ...],
    seed: int,
) -> dict[str, int]:
    assigned: list[list[str]] = [[] for _ in capacities]

    def place(video_id: str, visited_videos: set[str], visited_bins: set[int]) -> bool:
        if video_id in visited_videos:
            return False
        visited_videos.add(video_id)
        bins = sorted(support[video_id], key=lambda value: stable_rank(seed, "bin", video_id, value))
        for bin_index in bins:
            if bin_index in visited_bins or capacities[bin_index] == 0:
                continue
            visited_bins.add(bin_index)
            if len(assigned[bin_index]) < capacities[bin_index]:
                assigned[bin_index].append(video_id)
                return True
            occupants = sorted(
                assigned[bin_index],
                key=lambda value: stable_rank(seed, "move", bin_index, value),
            )
            for occupant in occupants:
                if place(occupant, visited_videos, visited_bins):
                    assigned[bin_index].remove(occupant)
                    assigned[bin_index].append(video_id)
                    return True
        return False

    order = sorted(
        support,
        key=lambda video_id: (len(support[video_id]), stable_rank(seed, "video", video_id)),
    )
    for video_id in order:
        place(video_id, set(), set())
    return {
        video_id: bin_index
        for bin_index, video_ids in enumerate(assigned)
        for video_id in video_ids
    }


def select_balanced_positive_cases(
    candidates_by_video: dict[str, dict[int, list[dict[str, Any]]]],
    *,
    bin_count: int,
    seed: int,
) -> dict[str, dict[str, Any]]:
    """Select at most one positive case per video with maximally balanced W2 bins."""
    support = {
        video_id: {bin_index for bin_index, rows in by_bin.items() if rows}
        for video_id, by_bin in candidates_by_video.items()
    }
    support = {video_id: bins for video_id, bins in support.items() if bins}
    assignment: dict[str, int] = {}
    for total in range(len(support), 0, -1):
        for capacities in _balanced_capacities(total, bin_count):
            candidate = _capacity_match(support, capacities, seed)
            if len(candidate) == total:
                assignment = candidate
                break
        if assignment:
            break

    selected: dict[str, dict[str, Any]] = {}
    for video_id, bin_index in assignment.items():
        rows = candidates_by_video[video_id][bin_index]
        selected[video_id] = min(
            rows,
            key=lambda row: stable_rank(
                seed,
                "query",
                video_id,
                bin_index,
                row.get("query"),
                row.get("target"),
            ),
        )
    return selected


def complete_positive_chain_audit(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Audit P4 chains without inferring completeness from the number of W1 rows.

    Gold choice IDs are canonical, before runtime choice permutation. A formal
    chain needs exactly one of each stage and an explicitly positive W1.
    """
    p4_rows = [row for row in records if row.get("protocol") == "P4"]
    stage_counts = Counter(str(row.get("forecast_step")) for row in p4_rows)
    w2_bins = Counter(
        str((row.get("p4_selection") or {}).get("w2_bin_index"))
        for row in p4_rows if row.get("forecast_step") == "W2"
    )
    chains: dict[str, list[dict[str, Any]]] = {}
    missing_chain_id = 0
    for row in p4_rows:
        chain_id = row.get("chain_id")
        if not isinstance(chain_id, str) or not chain_id:
            missing_chain_id += 1
            continue
        chains.setdefault(chain_id, []).append(row)

    complete_count = 0
    positive_w1_count = 0
    errors: list[dict[str, Any]] = []
    for chain_id, rows in sorted(chains.items()):
        by_stage = Counter(str(row.get("forecast_step")) for row in rows)
        reasons: list[str] = []
        if by_stage != Counter({"W1": 1, "W2": 1, "W3": 1}):
            reasons.append("stages_not_exactly_w1_w2_w3")
        w1s = [row for row in rows if row.get("forecast_step") == "W1"]
        if len(w1s) == 1:
            w1 = w1s[0]
            answer = w1.get("answer")
            choice = (w1.get("choices") or {}).get(answer)
            yes = isinstance(choice, str) and choice.strip().casefold() in {"yes", "是", "会"}
            if yes:
                positive_w1_count += 1
            else:
                reasons.append("w1_gold_not_yes")
        else:
            reasons.append("w1_not_unique")
        for stage in ("W2", "W3"):
            stage_rows = [row for row in rows if row.get("forecast_step") == stage]
            if len(stage_rows) != 1:
                continue
            stage_row = stage_rows[0]
            choices = stage_row.get("choices")
            if not isinstance(choices, dict) or stage_row.get("answer") not in choices:
                reasons.append(f"{stage.lower()}_gold_missing_or_invalid")
            if stage == "W3":
                assets = stage_row.get("choice_assets")
                if (not isinstance(assets, dict) or not isinstance(choices, dict)
                        or len(assets) != 2 or set(assets) != set(choices)
                        or any(not isinstance(value, str) or not value for value in assets.values())
                        or len(set(assets.values())) != 2):
                    reasons.append("w3_candidate_references_missing_or_invalid")
        for key in ("video_id", "dataset_id", "split"):
            values = {str(row[key]) for row in rows if row.get(key) is not None}
            if len(values) > 1:
                reasons.append(f"inconsistent_{key}")
        if reasons:
            errors.append({"chain_id": chain_id, "reasons": reasons})
        else:
            complete_count += 1
    return {
        "generated_stage_counts": dict(sorted(stage_counts.items())),
        "generated_complete_chain_count": complete_count,
        "generated_w1_yes_count": positive_w1_count,
        "generated_w2_bins": dict(sorted(w2_bins.items())),
        "missing_chain_id_rows": missing_chain_id,
        "invalid_chains": errors,
    }


def select_formal_p4_chains(
    records: Iterable[dict[str, Any]], *, repo_root: Path
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select complete positive P4 chains without creating or modifying assets.

    Exclusion is reported per chain. This is one build-time gate, not a
    substitute for evidence, bilingual, privacy or split audits.
    """
    rows = [row for row in records if row.get("protocol") == "P4"]
    structural = complete_positive_chain_audit(rows)
    invalid = {item["chain_id"]: list(item["reasons"]) for item in structural["invalid_chains"]}
    chains: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        chain_id = row.get("chain_id")
        if isinstance(chain_id, str) and chain_id:
            chains.setdefault(chain_id, []).append(row)
    qa_id_counts = Counter(str(row["qa_id"]) for row in rows if row.get("qa_id"))
    root = repo_root.resolve()
    accepted: list[dict[str, Any]] = []
    exclusions = []
    for chain_id, chain in sorted(chains.items()):
        reasons = invalid.get(chain_id, [])
        stages = {str(row.get("forecast_step")): row for row in chain}
        if not reasons:
            w1, w2, w3 = (stages[stage] for stage in ("W1", "W2", "W3"))
            dataset = str(w1.get("dataset_id", ""))
            if (dataset not in {"maternal_fetal_iugc2024", "brachial_plexus_us", "busv_breastvid", "thyroid_cine_clip"}
                    or any(row.get("dataset_id") != dataset or not row.get("video_id")
                           or row.get("video_id") != w1.get("video_id")
                           or row.get("split") not in {"train", "test"}
                           or row.get("split") != w1.get("split") for row in chain)):
                reasons.append("invalid_dataset_video_or_split")
            ids = [row.get("qa_id") for row in chain]
            if (any(not isinstance(value, str) or not value for value in ids)
                    or len(set(ids)) != 3 or any(qa_id_counts[str(value)] != 1 for value in ids)):
                reasons.append("missing_or_duplicate_qa_id")
            expected_track = "P4-short" if dataset == "maternal_fetal_iugc2024" else "P4-Core"
            expected_history, expected_future = (3, 4) if expected_track == "P4-short" else (13, 12)
            for row in (w1, w2, w3):
                query = row.get("query") or {}
                frame = query.get("frame")
                history = query.get("sampled_frame_indices")
                if (query.get("p4_track") != expected_track or query.get("history_frame_count") != expected_history
                        or query.get("forecast_frame_count") != expected_future or not isinstance(frame, int)
                        or frame < expected_history - 1 or history != list(range(frame - expected_history + 1, frame + 1))):
                    reasons.append("invalid_p4_window")
                    break
            if len({(row.get("query") or {}).get("frame") for row in (w1, w2, w3)}) != 1:
                reasons.append("inconsistent_query_frame")
            for stage, row in stages.items():
                if not (row.get("forecast_target_evidence_ids") or row.get("answer_evidence_ids")):
                    reasons.append(f"{stage.lower()}_missing_future_evidence")
            digests: list[str] = []
            for asset in w3.get("choice_assets", {}).values():
                asset_path = Path(str(asset))
                path = (root / asset_path).resolve()
                if asset_path.is_absolute() or not path.is_relative_to(root) or not path.is_file():
                    reasons.append("w3_asset_missing_or_outside_root")
                    continue
                digests.append(hashlib.sha256(path.read_bytes()).hexdigest())
            if len(digests) == 2 and digests[0] == digests[1]:
                reasons.append("w3_candidate_duplicate_content")
        if reasons:
            exclusions.append({"chain_id": chain_id, "reasons": sorted(set(reasons))})
        else:
            accepted.extend(stages[stage] for stage in ("W1", "W2", "W3"))
    return accepted, {"candidate_chains": len(chains), "accepted_chains": len(chains) - len(exclusions),
                      "excluded_chains": exclusions, "missing_chain_id_rows": structural["missing_chain_id_rows"]}
