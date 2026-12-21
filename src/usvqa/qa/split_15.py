"""Build and audit the public UTEval 1.5 train/test assignment."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from typing import Any, Iterable

from PIL import Image

from usvqa.qa.frozen_splits import FROZEN_ASSIGNMENT_SHA256
from usvqa.qa.jsonl import read_jsonl
from usvqa.runtime.schemas import validate_contract


ASSIGNMENT_VERSION = "benchmark_v1.4_train_test_90_10_20261017"
BENCHMARK_VERSION = "1.5"
DATASETS = (
    "brachial_plexus_us",
    "busv_breastvid",
    "covid_blues",
    "covidx_us",
    "maternal_fetal_iugc2024",
    "pocovid_pocus",
    "thyroid_cine_clip",
)
UNTRUSTED_SOURCE_HASH_BASES = {
    "annotation_json",
    "clean_frame_and_mask_inventory_path_size",
}
PAIR_FIELDS = (
    "dataset_id",
    "video_id",
    "split",
    "protocol",
    "chain_id",
    "template_id",
    "response_type",
    "answer",
    "depends_on",
    "context_from",
    "query",
    "choice_assets",
    "reference_asset",
    "answer_evidence_ids",
    "forecast_target_evidence_ids",
)
P3_PAIR_FIELDS = (
    "video_id",
    "trigger_policy_id",
    "trigger_policy_type",
    "evaluation_type",
    "stream",
    "gold_event",
    "gold_derivation",
    "execution_tracks",
    "s_chain_template_ids",
)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def public_id(kind: str, *parts: str) -> str:
    payload = "\x1f".join(("uteval-1.5", kind, *parts)).encode("utf-8")
    prefix = "sg" if kind == "split-group" else "sample"
    return f"{prefix}_{sha256_bytes(payload)[:24]}"


def _load_assignment(repo_root: Path) -> tuple[list[dict[str, Any]], bytes]:
    path = repo_root / "data/annotations/benchmark_v1.4/split_assignments.jsonl"
    raw = path.read_bytes()
    if sha256_bytes(raw) != FROZEN_ASSIGNMENT_SHA256:
        raise ValueError("Frozen split assignment digest mismatch")
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    return rows, raw


def _load_videos(repo_root: Path) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[tuple[str, str], list[dict[str, Any]]]]:
    videos: dict[tuple[str, str], dict[str, Any]] = {}
    frames: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for dataset in DATASETS:
        base = repo_root / "data/manifests/frames_v1" / dataset
        for row in read_jsonl(base / "videos.jsonl"):
            key = (dataset, str(row["video_id"]))
            if key in videos:
                raise ValueError(f"Duplicate canonical video: {key}")
            videos[key] = row
        for row in read_jsonl(base / "frame_index.jsonl"):
            key = (dataset, str(row["video_id"]))
            frames[key].append(row)
    for key, rows in frames.items():
        rows.sort(key=lambda row: int(row["frame_index"]))
    return videos, frames


def _index_unique(rows: Iterable[dict[str, Any]], field: str, label: str, errors: list[str]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        value = row.get(field)
        if not isinstance(value, str) or not value:
            errors.append(f"{label}: missing {field}")
        elif value in result:
            errors.append(f"{label}: duplicate {field} {value}")
        else:
            result[value] = row
    return result


def _audit_bilingual(
    english: list[dict[str, Any]],
    chinese: list[dict[str, Any]],
    *,
    id_field: str,
    fields: tuple[str, ...],
    label: str,
    errors: list[str],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    en = _index_unique(english, id_field, f"{label}/en", errors)
    zh = _index_unique(chinese, id_field, f"{label}/zh", errors)
    if set(en) != set(zh):
        errors.append(f"{label}: bilingual identity sets differ")
    for item_id in sorted(set(en) & set(zh)):
        for field in fields:
            if en[item_id].get(field) != zh[item_id].get(field):
                errors.append(f"{label}/{item_id}: bilingual {field} differs")
    return en, zh


def _flat_image(path: Path) -> bool:
    with Image.open(path) as image:
        low, high = image.convert("L").getextrema()
    return high - low <= 1


def _dhash(path: Path) -> int:
    with Image.open(path) as image:
        pixels = image.convert("L").resize((9, 8)).tobytes()
    value = 0
    for row in range(8):
        offset = row * 9
        for column in range(8):
            value = (value << 1) | int(pixels[offset + column] > pixels[offset + column + 1])
    return value


def _sample_paths(repo_root: Path, rows: list[dict[str, Any]], count: int = 9) -> list[Path]:
    if not rows:
        return []
    positions = sorted({round(index * (len(rows) - 1) / (count - 1)) for index in range(count)})
    return [repo_root / str(rows[position]["path"]) for position in positions]


def audit_media(
    repo_root: Path,
    videos: dict[tuple[str, str], dict[str, Any]],
    frames: dict[tuple[str, str], list[dict[str, Any]]],
    split_by_video: dict[tuple[str, str], str],
) -> tuple[dict[str, Any], dict[tuple[str, str], str]]:
    frame_digests: dict[str, dict[str, set[tuple[str, str]]]] = defaultdict(lambda: defaultdict(set))
    sequence_digests: dict[str, dict[str, set[tuple[str, str]]]] = defaultdict(lambda: defaultdict(set))
    source_digests: dict[str, dict[str, set[tuple[str, str]]]] = defaultdict(lambda: defaultdict(set))
    sequence_by_video: dict[tuple[str, str], str] = {}
    source_hashes_excluded = Counter()

    for key, video in sorted(videos.items()):
        split = split_by_video[key]
        digests: list[str] = []
        rows = frames.get(key, [])
        if len(rows) != int(video.get("num_frames", -1)):
            raise ValueError(f"Canonical frame count mismatch: {key}")
        for expected, row in enumerate(rows):
            if int(row["frame_index"]) != expected:
                raise ValueError(f"Non-contiguous canonical frame index: {key}")
            path = repo_root / str(row["path"])
            digest = sha256_file(path)
            digests.append(digest)
            frame_digests[digest][split].add(key)
        sequence = sha256_bytes("".join(f"{value}\n" for value in digests).encode("ascii"))
        sequence_by_video[key] = sequence
        sequence_digests[sequence][split].add(key)

        source_digest = video.get("source_sha256")
        basis = video.get("source_hash_basis")
        if isinstance(source_digest, str) and source_digest:
            if basis in UNTRUSTED_SOURCE_HASH_BASES:
                source_hashes_excluded[str(basis)] += 1
            else:
                source_digests[source_digest][split].add(key)

    def crossing(index: dict[str, dict[str, set[tuple[str, str]]]]) -> dict[str, dict[str, set[tuple[str, str]]]]:
        return {digest: value for digest, value in index.items() if value.get("train") and value.get("test")}

    source_cross = crossing(source_digests)
    sequence_cross = crossing(sequence_digests)
    frame_cross = crossing(frame_digests)
    informative: dict[str, dict[str, set[tuple[str, str]]]] = {}
    flat: dict[str, dict[str, set[tuple[str, str]]]] = {}
    for digest, value in frame_cross.items():
        sample_key = next(iter(value["train"]))
        sample_row = next(row for row in frames[sample_key]
                          if sha256_file(repo_root / str(row["path"])) == digest)
        (flat if _flat_image(repo_root / str(sample_row["path"])) else informative)[digest] = value

    conflict_pairs: Counter[tuple[tuple[str, str], tuple[str, str]]] = Counter()
    for value in informative.values():
        for train_key in value["train"]:
            for test_key in value["test"]:
                conflict_pairs[(train_key, test_key)] += 1
    affected_train = {pair[0] for pair in conflict_pairs}
    affected_test = {pair[1] for pair in conflict_pairs}

    signatures: dict[tuple[str, str], tuple[int, ...]] = {}
    for key, rows in frames.items():
        signatures[key] = tuple(_dhash(path) for path in _sample_paths(repo_root, rows))
    near_pairs: list[dict[str, Any]] = []
    by_dataset: dict[str, dict[str, list[tuple[str, str]]]] = defaultdict(lambda: defaultdict(list))
    for key, split in split_by_video.items():
        by_dataset[key[0]][split].append(key)
    for dataset, split_keys in by_dataset.items():
        for train_key in split_keys["train"]:
            left = signatures[train_key]
            for test_key in split_keys["test"]:
                right = signatures[test_key]
                if len(left) != len(right) or len(left) < 3:
                    continue
                distances = [(a ^ b).bit_count() for a, b in zip(left, right)]
                if median(distances) <= 2 and max(distances) <= 6:
                    near_pairs.append({
                        "dataset_id": dataset,
                        "train_video_id": train_key[1],
                        "test_video_id": test_key[1],
                        "median_dhash_distance": median(distances),
                        "max_dhash_distance": max(distances),
                    })

    def examples(values: dict[str, dict[str, set[tuple[str, str]]]], limit: int = 50) -> list[dict[str, Any]]:
        result = []
        for digest, item in sorted(values.items()):
            result.append({
                "digest": digest,
                "train": [list(key) for key in sorted(item["train"])],
                "test": [list(key) for key in sorted(item["test"])],
            })
            if len(result) == limit:
                break
        return result

    report = {
        "canonical_frames_hashed": sum(len(rows) for rows in frames.values()),
        "trusted_source_digest_cross_split_count": len(source_cross),
        "untrusted_source_hashes_excluded": dict(sorted(source_hashes_excluded.items())),
        "canonical_sequence_digest_cross_split_count": len(sequence_cross),
        "informative_frame_digest_cross_split_count": len(informative),
        "informative_frame_conflict_pair_count": len(conflict_pairs),
        "informative_frame_affected_train_video_count": len(affected_train),
        "informative_frame_affected_test_video_count": len(affected_test),
        "informative_frame_affected_videos_by_dataset": dict(sorted(Counter(
            key[0] for key in affected_train | affected_test
        ).items())),
        "flat_frame_digest_cross_split_count": len(flat),
        "near_duplicate_video_pair_count": len(near_pairs),
        "trusted_source_digest_conflicts": examples(source_cross),
        "canonical_sequence_digest_conflicts": examples(sequence_cross),
        "informative_frame_digest_conflicts": examples(informative),
        "informative_frame_conflict_pairs": [
            {
                "dataset_id": train_key[0],
                "train_video_id": train_key[1],
                "test_video_id": test_key[1],
                "shared_informative_frame_count": count,
            }
            for (train_key, test_key), count in sorted(
                conflict_pairs.items(), key=lambda item: (-item[1], item[0])
            )
        ],
        "flat_frame_digest_conflicts": examples(flat),
        "near_duplicate_video_pairs": near_pairs[:100],
    }
    return report, sequence_by_video


def build_split_bundle(
    repo_root: Path,
    *,
    signer_digest: str,
    governance_digest: str,
    qa_git_commit: str,
    qa_manifest_input_digest: str,
) -> dict[str, Any]:
    assignment, assignment_raw = _load_assignment(repo_root)
    videos, frames = _load_videos(repo_root)
    errors: list[str] = []
    assignment_index: dict[tuple[str, str], dict[str, Any]] = {}
    group_splits: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in assignment:
        key = (str(row.get("dataset_id")), str(row.get("video_id")))
        split = row.get("data_split")
        group = row.get("group_id")
        if key in assignment_index:
            errors.append(f"duplicate frozen assignment: {key}")
        elif split not in {"train", "test"} or not isinstance(group, str) or not group:
            errors.append(f"invalid frozen assignment: {key}")
        else:
            assignment_index[key] = row
            group_splits[(key[0], group)].add(str(split))
    if set(assignment_index) != set(videos):
        errors.append("frozen assignment and canonical video identity sets differ")
    crossing_groups = [key for key, values in group_splits.items() if len(values) != 1]
    if crossing_groups:
        errors.append(f"{len(crossing_groups)} frozen groups cross splits")
    versions = {row.get("assignment_version") for row in assignment}
    if versions != {ASSIGNMENT_VERSION}:
        errors.append(f"unexpected assignment versions: {sorted(map(str, versions))}")
    split_by_video = {key: str(row["data_split"]) for key, row in assignment_index.items()}

    qa_root = repo_root / "data/annotations/benchmark_v1.5"
    qa_en_rows = read_jsonl(qa_root / "qa/qa.en.jsonl")
    qa_zh_rows = read_jsonl(qa_root / "qa/qa.zh.jsonl")
    qa_en, qa_zh = _audit_bilingual(
        qa_en_rows, qa_zh_rows, id_field="qa_id", fields=PAIR_FIELDS, label="qa", errors=errors
    )
    qa_by_video: Counter[tuple[str, str]] = Counter()
    for qa_id, row in qa_en.items():
        key = (str(row.get("dataset_id")), str(row.get("video_id")))
        if key not in split_by_video:
            errors.append(f"qa/{qa_id}: unknown video")
        elif row.get("split") != split_by_video[key]:
            errors.append(f"qa/{qa_id}: split differs from frozen assignment")
        qa_by_video[key] += 1

    p3_en_rows = read_jsonl(qa_root / "p3/p3_instances.en.jsonl")
    p3_zh_rows = read_jsonl(qa_root / "p3/p3_instances.zh.jsonl")
    p3_en, p3_zh = _audit_bilingual(
        p3_en_rows,
        p3_zh_rows,
        id_field="p3_instance_id",
        fields=P3_PAIR_FIELDS,
        label="p3",
        errors=errors,
    )
    p3_by_video: Counter[tuple[str, str]] = Counter()
    p3_registered_by_video: Counter[tuple[str, str]] = Counter()
    for instance_id, row in p3_en.items():
        video_id = str(row.get("video_id"))
        matches = [key for key in split_by_video if key[1] == video_id]
        if len(matches) != 1:
            errors.append(f"p3/{instance_id}: unknown or ambiguous video")
            continue
        key = matches[0]
        p3_by_video[key] += 1
        templates = row.get("s_chain_template_ids") or []
        p3_registered_by_video[key] += 1 + len(templates)

    asset_rows = read_jsonl(qa_root / "asset_semantic_index.jsonl")
    asset_index_rows = read_jsonl(qa_root / "asset_index.jsonl")
    for row in asset_rows:
        video_id = str(row.get("video_id"))
        qa_ids = row.get("qa_ids") or []
        for qa_id in qa_ids:
            qa = qa_en.get(str(qa_id))
            if qa is None or str(qa.get("video_id")) != video_id:
                errors.append(f"semantic asset {row.get('overlay_set_id')}: QA/video provenance mismatch")
    for row in asset_index_rows:
        item_splits = {qa_en[str(qa_id)]["split"] for qa_id in row.get("qa_ids") or [] if str(qa_id) in qa_en}
        if len(item_splits) > 1:
            errors.append(f"asset {row.get('path')}: referenced across splits")

    media, sequence_by_video = audit_media(repo_root, videos, frames, split_by_video)
    content_observations = any(
        media[field]
        for field in (
            "trusted_source_digest_cross_split_count",
            "canonical_sequence_digest_cross_split_count",
            "informative_frame_digest_cross_split_count",
            "flat_frame_digest_cross_split_count",
            "near_duplicate_video_pair_count",
        )
    )
    warnings = []
    if content_observations:
        warnings.append(
            "Cross-split content duplication is recorded as a non-blocking known limitation; "
            "frozen per-video membership is unchanged"
        )

    public_rows: list[dict[str, Any]] = []
    for key, assignment_row in sorted(assignment_index.items()):
        dataset, video_id = key
        row = {
            "schema_version": "uteval_split_assignment.v1",
            "benchmark_version": BENCHMARK_VERSION,
            "assignment_version": ASSIGNMENT_VERSION,
            "dataset_id": dataset,
            "video_id": video_id,
            "split_group_id": public_id("split-group", dataset, str(assignment_row["group_id"])),
            "release_sample_id": public_id("release-sample", dataset, video_id),
            "split": split_by_video[key],
            "assignment_basis": str(assignment_row.get("assignment_reason")),
            "num_frames": int(videos[key]["num_frames"]),
            "canonical_frame_sequence_sha256": sequence_by_video[key],
            "qa_eligible": bool(qa_by_video[key] or p3_by_video[key]),
            "static_qa_pairs_per_language": qa_by_video[key],
            "p3_instances_per_language": p3_by_video[key],
            "p3_registered_qa_pairs_per_language": p3_registered_by_video[key],
        }
        validate_contract(repo_root, "split_assignment", row)
        public_rows.append(row)

    statistics = _statistics(public_rows)
    checks = {
        "frozen_assignment_digest": "passed",
        "unique_video_assignment": "passed" if len(assignment_index) == len(assignment) else "failed",
        "canonical_video_coverage": "passed" if set(assignment_index) == set(videos) else "failed",
        "cross_split_group_count": len(crossing_groups),
        "bilingual_static_qa_identity": "passed" if set(qa_en) == set(qa_zh) else "failed",
        "bilingual_p3_identity": "passed" if set(p3_en) == set(p3_zh) else "failed",
        "asset_split_inheritance": "passed" if not any("asset " in error for error in errors) else "failed",
        "content_duplicate_audit": "passed_with_observations" if content_observations else "passed",
        "content_duplicate_policy": "report_only_preserve_frozen_video_membership",
        "release_issued": False,
    }
    audit = {
        "schema_version": "uteval_split_audit.v1",
        "benchmark_version": BENCHMARK_VERSION,
        "assignment_version": ASSIGNMENT_VERSION,
        "status": "failed" if errors else "passed",
        "checks": checks,
        "media": media,
        "errors": errors,
        "warnings": warnings,
    }
    assignment_jsonl = b"".join(
        (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        for row in public_rows
    )
    statistics_raw = (json.dumps(statistics, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    audit_raw = (json.dumps(audit, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    manifest = {
        "schema_version": "uteval_split_manifest.v1",
        "benchmark_version": BENCHMARK_VERSION,
        "status": "split_final_audited" if not errors else "split_blocked",
        "assignment_version": ASSIGNMENT_VERSION,
        "formal_evaluation_split": "test",
        "splits": ["train", "test"],
        "frozen_assignment_sha256": sha256_bytes(assignment_raw),
        "public_assignment_sha256": sha256_bytes(assignment_jsonl),
        "split_statistics_sha256": sha256_bytes(statistics_raw),
        "split_audit_sha256": sha256_bytes(audit_raw),
        "qa_git_commit": qa_git_commit,
        "qa_manifest_input_sha256": qa_manifest_input_digest,
        "split_signer_sha256": signer_digest,
        "governance_bundle_sha256": governance_digest,
        "counts": statistics["totals"],
        "release_issued": False,
    }
    validate_contract(repo_root, "split_manifest", manifest)
    manifest_raw = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    return {
        "rows": public_rows,
        "statistics": statistics,
        "audit": audit,
        "manifest": manifest,
        "raw": {
            "split_manifest.jsonl": assignment_jsonl,
            "split_statistics.json": statistics_raw,
            "split_audit.json": audit_raw,
            "split_manifest.json": manifest_raw,
        },
    }


def _statistics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def aggregate(values: list[dict[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {
            "videos": Counter(),
            "qa_eligible_videos": Counter(),
            "static_qa_pairs_per_language": Counter(),
            "p3_instances_per_language": Counter(),
            "p3_registered_qa_pairs_per_language": Counter(),
            "total_registered_qa_pairs_per_language": Counter(),
        }
        for row in values:
            split = row["split"]
            result["videos"][split] += 1
            result["qa_eligible_videos"][split] += int(row["qa_eligible"])
            for field in ("static_qa_pairs_per_language", "p3_instances_per_language", "p3_registered_qa_pairs_per_language"):
                result[field][split] += int(row[field])
            result["total_registered_qa_pairs_per_language"][split] += (
                int(row["static_qa_pairs_per_language"]) + int(row["p3_registered_qa_pairs_per_language"])
            )
        for value in result.values():
            value["total"] = value["train"] + value["test"]
        result["split_groups"] = len({row["split_group_id"] for row in values})
        return {key: dict(value) if isinstance(value, Counter) else value for key, value in result.items()}

    return {
        "schema_version": "uteval_split_statistics.v1",
        "benchmark_version": BENCHMARK_VERSION,
        "assignment_version": ASSIGNMENT_VERSION,
        "totals": aggregate(rows),
        "by_dataset": {
            dataset: aggregate([row for row in rows if row["dataset_id"] == dataset])
            for dataset in DATASETS
        },
    }
