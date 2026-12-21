"""Build self-contained UTEval 1.5 train and test release candidates."""

from __future__ import annotations

import hashlib
import gzip
import json
import os
import shutil
import subprocess
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

import yaml

BENCHMARK_VERSION = "1.5"
LANGUAGES = ("en", "zh")
GENERAL_RELEASE_PROMPT_FILENAMES = (
    "direct_en_v3.txt",
    "conditioned_en_v3.txt",
    "direct_zh_v3.txt",
    "conditioned_zh_v3.txt",
)
P3_GATE_RELEASE_PROMPT_FILENAMES = (
    "p3_gate_iugc_en_v2.txt",
    "p3_gate_iugc_zh_v2.txt",
    "p3_gate_brachial_en_v1.txt",
    "p3_gate_brachial_zh_v1.txt",
    "p3_gate_busv_single_en_v1.txt",
    "p3_gate_busv_single_zh_v1.txt",
    "p3_gate_busv_multi_en_v1.txt",
    "p3_gate_busv_multi_zh_v1.txt",
    "p3_gate_thyroid_en_v1.txt",
    "p3_gate_thyroid_zh_v1.txt",
)
RELEASE_PROMPT_FILENAMES = (
    *GENERAL_RELEASE_PROMPT_FILENAMES,
    *P3_GATE_RELEASE_PROMPT_FILENAMES,
)
P3_GATE_PROMPT_MANIFEST_FILENAME = "p3_gate_manifest.json"
P3_GATE_PROMPT_PROFILES = (
    (
        "maternal_fetal_iugc2024",
        "standard_plane_onset",
        "en",
        "p3_gate_iugc_en_v2",
    ),
    (
        "maternal_fetal_iugc2024",
        "standard_plane_onset",
        "zh",
        "p3_gate_iugc_zh_v2",
    ),
    (
        "brachial_plexus_us",
        "nerve_target_high_mask_area_onset",
        "en",
        "p3_gate_brachial_en_v1",
    ),
    (
        "brachial_plexus_us",
        "nerve_target_high_mask_area_onset",
        "zh",
        "p3_gate_brachial_zh_v1",
    ),
    (
        "busv_breastvid",
        "single_instance_high_bbox_area_onset",
        "en",
        "p3_gate_busv_single_en_v1",
    ),
    (
        "busv_breastvid",
        "single_instance_high_bbox_area_onset",
        "zh",
        "p3_gate_busv_single_zh_v1",
    ),
    (
        "busv_breastvid",
        "multi_instance_first_confirmed_window",
        "en",
        "p3_gate_busv_multi_en_v1",
    ),
    (
        "busv_breastvid",
        "multi_instance_first_confirmed_window",
        "zh",
        "p3_gate_busv_multi_zh_v1",
    ),
    (
        "thyroid_cine_clip",
        "lesion_high_mask_area_onset",
        "en",
        "p3_gate_thyroid_en_v1",
    ),
    (
        "thyroid_cine_clip",
        "lesion_high_mask_area_onset",
        "zh",
        "p3_gate_thyroid_zh_v1",
    ),
)
P2_VARIANTS = {
    "25_percent": "prefix25",
    "50_percent": "prefix50",
    "75_percent": "prefix75",
}
QUESTION_FORBIDDEN_FIELDS = {
    "answer",
    "reference_answer",
    "answer_rule",
    "answer_policy_ref",
    "answer_evidence_ids",
    "observed_evidence_ids",
    "forecast_target_evidence_ids",
    "scoring_rubric",
    "gold_derivation",
    "runtime_gold_policy",
    "p4_selection",
    "trigger_event_id",
    "trigger_policy_id",
    "overlay_set_id",
    "source_split",
    "split_assignment_id",
    "source_media_path",
    "review_status",
    "publication_review_required",
    "per_item_review_required",
    "generation_status",
}


@dataclass(frozen=True)
class ReleasePlan:
    output_root: Path
    split: str
    qa_count_by_language: dict[str, int]
    sample_count: int
    dataset_counts: dict[str, int]
    protocol_counts: dict[str, int]
    p3_instance_count: int


def plan_release(repo_root: Path, output_root: Path, split: str) -> ReleasePlan:
    _validate_split(split)
    repo_root = repo_root.resolve()
    output_root = output_root.resolve()
    qa_by_language = {language: _load_qa(repo_root, language, split) for language in LANGUAGES}
    _validate_bilingual_qa(qa_by_language, split)
    english = qa_by_language["en"]
    sample_ids = {str(row["video_id"]) for row in english}
    datasets = Counter(str(row["dataset_id"]) for row in english)
    sample_datasets = {
        str(row["video_id"]): str(row["dataset_id"])
        for row in english
    }
    p3_instances = _load_p3_instances(repo_root, "en", sample_ids, sample_datasets)
    return ReleasePlan(
        output_root=output_root,
        split=split,
        qa_count_by_language={language: len(rows) for language, rows in qa_by_language.items()},
        sample_count=len(sample_ids),
        dataset_counts=dict(sorted(Counter(sample_datasets.values()).items())),
        protocol_counts=dict(sorted(Counter(str(row["protocol"]) for row in english).items())),
        p3_instance_count=len(p3_instances),
    )


def plan_test_release(repo_root: Path, output_root: Path) -> ReleasePlan:
    return plan_release(repo_root, output_root, "test")


def build_release(
    repo_root: Path,
    output_root: Path,
    *,
    split: str,
    replace: bool = False,
    release_status: str = "release_candidate",
) -> dict[str, Any]:
    _validate_split(split)
    if release_status not in {"release_candidate", "final"}:
        raise ValueError(f"Unsupported release status: {release_status!r}")
    repo_root = repo_root.resolve()
    output_root = output_root.resolve()
    _require_within(output_root, repo_root, "release output")
    if output_root.exists() and not replace:
        raise FileExistsError(f"Release output already exists: {output_root}")

    qa_by_language = {language: _load_qa(repo_root, language, split) for language in LANGUAGES}
    _validate_bilingual_qa(qa_by_language, split)
    english_rows = qa_by_language["en"]
    test_video_ids = {str(row["video_id"]) for row in english_rows}
    dataset_by_video = _dataset_by_video(english_rows)

    all_qa_by_language = {
        language: _read_jsonl(_qa_path(repo_root, language, split))
        for language in LANGUAGES
    }
    all_qa_ids = {
        language: [str(row["qa_id"]) for row in rows]
        for language, rows in all_qa_by_language.items()
    }
    if all_qa_ids["en"] != all_qa_ids["zh"]:
        raise ValueError("Full English and Chinese QA registries differ")
    all_english_rows = all_qa_by_language["en"]
    all_dataset_by_video = _dataset_by_video(all_english_rows)
    all_video_ids = set(all_dataset_by_video)
    all_p3_by_language = {
        language: _load_p3_instances(
            repo_root, language, all_video_ids, all_dataset_by_video
        )
        for language in LANGUAGES
    }
    _validate_bilingual_p3(all_p3_by_language)
    p3_by_language = {
        language: [
            row for row in rows if str(row["video_id"]) in test_video_ids
        ]
        for language, rows in all_p3_by_language.items()
    }
    _validate_bilingual_p3(p3_by_language)

    # Public IDs are allocated once over the complete 1.5 registry. Allocating
    # independently per split would create train/test collisions.
    sample_id_map = _numbered_map(all_video_ids, "sample")
    qa_id_map = _numbered_map(
        (str(row["qa_id"]) for row in all_english_rows), "qa"
    )
    p3_id_map = _numbered_map(
        (
            str(row["p3_instance_id"])
            for row in all_p3_by_language["en"]
        ),
        "p3",
    )
    chain_ids = {
        str(row["chain_id"])
        for rows in all_qa_by_language.values()
        for row in rows
    }
    for rows in all_p3_by_language.values():
        for row in rows:
            for track in (row.get("execution_tracks") or {}).values():
                if isinstance(track, dict) and track.get("chain_id"):
                    chain_ids.add(str(track["chain_id"]))
    chain_id_map = _numbered_map(chain_ids, "chain")

    source_root = repo_root / "data/annotations/benchmark_v1.5"
    source_manifest = json.loads(
        (source_root / "qa_manifest.json").read_text(encoding="utf-8")
    )
    git_state = _git_state(repo_root)
    governance = _load_release_governance(repo_root)
    formal_blockers = _formal_release_blockers(
        repo_root=repo_root,
        source_manifest=source_manifest,
        governance=governance,
        git_state=git_state,
    )
    if release_status == "final" and formal_blockers:
        raise ValueError(
            "Final release prerequisites are not satisfied: " + ", ".join(formal_blockers)
        )

    output_root.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{output_root.name}.staging-", dir=output_root.parent)
    ).resolve()
    known_hashes: dict[str, tuple[str, int]] = {}
    try:
        _make_release_directories(staging)
        media = _materialize_media(
            repo_root=repo_root,
            release_root=staging,
            test_video_ids=test_video_ids,
            dataset_by_video=dataset_by_video,
            sample_id_map=sample_id_map,
            known_hashes=known_hashes,
            split=split,
        )
        question_rows: dict[str, list[dict[str, Any]]] = {}
        gold_rows: dict[str, list[dict[str, Any]]] = {}
        runtime_rows: dict[str, list[dict[str, Any]]] = {}
        asset_sources: dict[str, Path] = {}
        for language in LANGUAGES:
            transformed_questions: list[dict[str, Any]] = []
            transformed_gold: list[dict[str, Any]] = []
            transformed_runtime: list[dict[str, Any]] = []
            for row in qa_by_language[language]:
                question, gold = _transform_qa(
                    row=row,
                    repo_root=repo_root,
                    release_root=staging,
                    sample_id_map=sample_id_map,
                    qa_id_map=qa_id_map,
                    chain_id_map=chain_id_map,
                    p3_id_map=p3_id_map,
                    frame_path_map=media["frame_path_map"],
                    video_path_map=media["video_path_map"],
                    asset_sources=asset_sources,
                    known_hashes=known_hashes,
                    split=split,
                )
                transformed_questions.append(question)
                transformed_gold.append(gold)
                runtime = _p3_runtime_answer_row(row, question, gold, p3_id_map)
                if runtime is not None:
                    transformed_runtime.append(runtime)
            question_rows[language] = transformed_questions
            gold_rows[language] = transformed_gold
            runtime_rows[language] = transformed_runtime
            _write_jsonl(staging / f"questions/{split}.{language}.jsonl", transformed_questions)
            _write_jsonl(staging / f"gold/answers.{language}.jsonl", transformed_gold)
            _write_jsonl(
                staging / f"gold/p3_runtime_answers.{language}.jsonl",
                transformed_runtime,
            )

        for language in LANGUAGES:
            protocols = [
                _transform_p3_protocol(row, sample_id_map, p3_id_map, chain_id_map)
                for row in p3_by_language[language]
            ]
            _write_jsonl(staging / f"protocols/p3.{language}.jsonl", protocols)
        p3_events = [
            _transform_p3_gold(row, p3_id_map)
            for row in p3_by_language["en"]
        ]
        _write_jsonl(staging / "gold/p3_events.jsonl", p3_events)

        _write_p3_runtime_bundle(
            repo_root=repo_root,
            release_root=staging,
            selected_video_ids=test_video_ids,
            sample_id_map=sample_id_map,
            p3_id_map=p3_id_map,
            p3_rows=p3_by_language["en"],
            frame_path_map=media["frame_path_map"],
            known_hashes=known_hashes,
        )

        _write_jsonl(staging / "manifests/samples.jsonl", media["samples"])
        _write_jsonl(staging / "manifests/frames.jsonl", media["frames"])
        _write_jsonl(staging / "manifests/videos.jsonl", media["videos"])
        _write_release_support_files(
            repo_root=repo_root,
            release_root=staging,
            question_rows=question_rows,
            gold_rows=gold_rows,
            split=split,
            release_status=release_status,
        )

        shutil.copy2(
            source_root / "qa_manifest.json",
            staging / "manifests/source_qa_manifest.json",
        )
        shutil.copy2(
            source_root / "splits/split_manifest.json",
            staging / "manifests/split_manifest.json",
        )
        approval_source = repo_root / "configs/release/redistribution_approval.v1.5.json"
        if approval_source.is_file():
            shutil.copy2(
                approval_source,
                staging / "manifests/redistribution_approval.json",
            )
        else:
            _write_json(staging / "manifests/redistribution_approval.json", governance)
        payload_inventory = _inventory(
            staging,
            known_hashes,
            excluded={"release.json", "manifests/files.jsonl", "SHA256SUMS"},
        )
        release_fingerprint = _canonical_digest(payload_inventory)
        file_inventory = _inventory(
            staging,
            known_hashes,
            excluded={"release.json", "manifests/files.jsonl", "SHA256SUMS"},
        )
        _write_jsonl(staging / "manifests/files.jsonl", file_inventory)
        _write_sha256sums(staging)
        data_members = sorted(
            path.relative_to(staging).as_posix()
            for path in staging.rglob("*")
            if path.is_file() and path.name != "release.json"
        )
        data_bundle = _bundle_manifest(staging, data_members)
        identity_bundles = {
            "schema_digest": _bundle_for_prefixes(staging, ("schemas/",)),
            "prompt_bundle_digest": _bundle_for_prefixes(
                staging, ("evaluation/prompts/",)
            ),
            "selection_digest": _bundle_manifest(
                staging, ["manifests/split_manifest.json"]
            ),
            "scorer_digest": _bundle_manifest(
                staging,
                [
                    "evaluation/metric_config.json",
                    "evaluation/score.py",
                    "gold/scoring_manifest.json",
                ],
            ),
        }
        release_manifest = _release_manifest(
            source_manifest=source_manifest,
            question_rows=question_rows,
            sample_rows=media["samples"],
            p3_events=p3_events,
            p3_protocol_rows=p3_by_language["en"],
            payload_inventory=payload_inventory,
            release_fingerprint=release_fingerprint,
            split=split,
            data_bundle=data_bundle,
            identity_bundles=identity_bundles,
            git_state=git_state,
            release_status=release_status,
            formal_blockers=formal_blockers,
            governance=governance,
        )
        _write_json(staging / "release.json", release_manifest)
        _validate_built_release(staging, split)

        if output_root.exists():
            shutil.rmtree(output_root)
        staging.replace(output_root)
        return release_manifest
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def build_test_release(
    repo_root: Path,
    output_root: Path,
    *,
    replace: bool = False,
    release_status: str = "release_candidate",
) -> dict[str, Any]:
    return build_release(
        repo_root,
        output_root,
        split="test",
        replace=replace,
        release_status=release_status,
    )


def _validate_split(split: str) -> None:
    if split not in {"train", "test"}:
        raise ValueError(f"Unsupported release split: {split!r}")


def _qa_path(repo_root: Path, language: str, split: str) -> Path:
    del split
    return repo_root / f"data/annotations/benchmark_v1.5/qa/qa.{language}.jsonl"


def _load_qa(repo_root: Path, language: str, split: str) -> list[dict[str, Any]]:
    return [
        row
        for row in _read_jsonl(_qa_path(repo_root, language, split))
        if row.get("split") == split
    ]


def _dataset_by_video(rows: Iterable[dict[str, Any]]) -> dict[str, str]:
    result: dict[str, str] = {}
    for row in rows:
        video_id = str(row["video_id"])
        dataset = str(row["dataset_id"])
        previous = result.setdefault(video_id, dataset)
        if previous != dataset:
            raise ValueError(f"Video belongs to multiple datasets: {video_id}")
    return result


def _validate_bilingual_qa(rows: dict[str, list[dict[str, Any]]], split: str) -> None:
    identifiers = {language: [str(row["qa_id"]) for row in values] for language, values in rows.items()}
    if identifiers["en"] != identifiers["zh"]:
        raise ValueError(f"English and Chinese {split} QA IDs or order differ")
    if len(identifiers["en"]) != len(set(identifiers["en"])):
        raise ValueError(f"{split.title()} QA IDs are not unique")
    for language, values in rows.items():
        non_split = [row["qa_id"] for row in values if row.get("data_split", row.get("split")) != split]
        if non_split:
            raise ValueError(f"{language} {split} registry contains non-{split} QA: {non_split[:3]}")


def _validate_bilingual_p3(rows: dict[str, list[dict[str, Any]]]) -> None:
    ids = {
        language: [str(row["p3_instance_id"]) for row in values]
        for language, values in rows.items()
    }
    if ids["en"] != ids["zh"]:
        raise ValueError("English and Chinese P3 instance IDs or order differ")


def _load_p3_instances(
    repo_root: Path,
    language: str,
    test_video_ids: set[str],
    dataset_by_video: dict[str, str],
) -> list[dict[str, Any]]:
    root = repo_root / "data/annotations/benchmark_v1.5/p3"
    rows: list[dict[str, Any]] = []
    for row in _read_jsonl(root / f"p3_instances.{language}.jsonl"):
        video_id = str(row["video_id"])
        if video_id in test_video_ids:
            enriched = dict(row)
            enriched["dataset_id"] = dataset_by_video[video_id]
            rows.append(enriched)
    rows.sort(key=lambda row: str(row["p3_instance_id"]))
    return rows


def _numbered_map(values: Iterable[str], prefix: str) -> dict[str, str]:
    unique = sorted(set(values))
    width = max(6, len(str(len(unique))))
    return {value: f"{prefix}_{index:0{width}d}" for index, value in enumerate(unique, 1)}


def _make_release_directories(root: Path) -> None:
    for relative in (
        "questions",
        "protocols",
        "gold",
        "manifests",
        "media",
        "assets",
        "schemas",
        "evaluation",
        "examples",
    ):
        (root / relative).mkdir(parents=True, exist_ok=True)


def _materialize_media(
    *,
    repo_root: Path,
    release_root: Path,
    test_video_ids: set[str],
    dataset_by_video: dict[str, str],
    sample_id_map: dict[str, str],
    known_hashes: dict[str, tuple[str, int]],
    split: str = "test",
) -> dict[str, Any]:
    samples: list[dict[str, Any]] = []
    frames: list[dict[str, Any]] = []
    videos: list[dict[str, Any]] = []
    frame_path_map: dict[str, str] = {}
    video_path_map: dict[tuple[str, str], str] = {}
    by_dataset: dict[str, set[str]] = {}
    for video_id in test_video_ids:
        by_dataset.setdefault(dataset_by_video[video_id], set()).add(video_id)

    for dataset in sorted(by_dataset):
        selected = by_dataset[dataset]
        internal_videos = {
            str(row["video_id"]): row
            for row in _read_jsonl(
                repo_root / f"data/manifests/frames_v1/{dataset}/videos.jsonl"
            )
            if str(row["video_id"]) in selected
        }
        missing = sorted(selected - internal_videos.keys())
        if missing:
            raise ValueError(f"Missing video manifest rows for {dataset}: {missing[:5]}")
        variants_by_video: dict[str, list[dict[str, Any]]] = {video_id: [] for video_id in selected}
        for row in _read_jsonl(
            repo_root / f"data/manifests/p1_videos_v1/{dataset}/video_variants.jsonl"
        ):
            video_id = str(row["video_id"])
            if video_id in selected:
                variants_by_video[video_id].append(row)

        frame_rows = [
            row
            for row in _read_jsonl(
                repo_root / f"data/manifests/frames_v1/{dataset}/frame_index.jsonl"
            )
            if str(row["video_id"]) in selected
        ]
        frame_rows.sort(key=lambda row: (str(row["video_id"]), int(row["frame_index"])))
        for row in frame_rows:
            video_id = str(row["video_id"])
            sample_id = sample_id_map[video_id]
            frame_index = int(row["frame_index"])
            source_rel = _normalize_repo_path(repo_root, str(row["path"]))
            suffix = source_rel.suffix.lower()
            destination_rel = PurePosixPath(
                f"media/{dataset}/{sample_id}/frames/{frame_index:06d}{suffix}"
            ).as_posix()
            digest, byte_count = _copy_with_hash(
                repo_root / source_rel,
                release_root / destination_rel,
            )
            known_hashes[destination_rel] = (digest, byte_count)
            frame_path_map[source_rel.as_posix()] = destination_rel
            frames.append(
                {
                    "schema_version": "usvqa.release_frame.v1",
                    "sample_id": sample_id,
                    "frame_index": frame_index,
                    "path": destination_rel,
                    "sha256": digest,
                    "byte_count": byte_count,
                    "width": _optional_int(row.get("width"), internal_videos[video_id].get("width")),
                    "height": _optional_int(row.get("height"), internal_videos[video_id].get("height")),
                }
            )

        for video_id in sorted(selected):
            sample_id = sample_id_map[video_id]
            variant_rows = sorted(variants_by_video[video_id], key=lambda row: str(row["variant"]))
            variants = [str(row["variant"]) for row in variant_rows]
            required = {"full", "prefix25", "prefix50", "prefix75"}
            if set(variants) != required:
                raise ValueError(f"Video variants are incomplete for {video_id}: {variants}")
            for row in variant_rows:
                variant = str(row["variant"])
                source_rel = _normalize_repo_path(repo_root, str(row["output_path"]))
                destination_rel = f"media/{dataset}/{sample_id}/videos/{variant}.mp4"
                digest, byte_count = _copy_with_hash(
                    repo_root / source_rel,
                    release_root / destination_rel,
                )
                expected = row.get("output_sha256")
                if expected and digest != expected:
                    raise ValueError(f"Video digest mismatch: {source_rel}")
                known_hashes[destination_rel] = (digest, byte_count)
                video_path_map[(video_id, variant)] = destination_rel
                videos.append(
                    {
                        "schema_version": "usvqa.release_video.v1",
                        "sample_id": sample_id,
                        "variant": variant,
                        "path": destination_rel,
                        "sha256": digest,
                        "byte_count": byte_count,
                        "num_frames": int(row["num_frames"]),
                        "width": int(row["width"]),
                        "height": int(row["height"]),
                        "fps": _fps_float(row.get("fps")),
                        "audio_streams": int(row.get("audio_streams", 0)),
                    }
                )
            source = internal_videos[video_id]
            frame_dir = f"media/{dataset}/{sample_id}/frames"
            samples.append(
                {
                    "schema_version": "usvqa.release_sample.v1",
                    "sample_id": sample_id,
                    "dataset_id": dataset,
                    "split": split,
                    "media_type": "frame_sequence",
                    "num_frames": int(source["num_frames"]),
                    "width": int(source["width"]),
                    "height": int(source["height"]),
                    "fps": _fps_float(source.get("fps")),
                    "frames_dir": frame_dir,
                    "video_variants": ["full", "prefix25", "prefix50", "prefix75"],
                }
            )
    samples.sort(key=lambda row: str(row["sample_id"]))
    frames.sort(key=lambda row: (str(row["sample_id"]), int(row["frame_index"])))
    videos.sort(key=lambda row: (str(row["sample_id"]), str(row["variant"])))
    return {
        "samples": samples,
        "frames": frames,
        "videos": videos,
        "frame_path_map": frame_path_map,
        "video_path_map": video_path_map,
    }


def _transform_qa(
    *,
    row: dict[str, Any],
    repo_root: Path,
    release_root: Path,
    sample_id_map: dict[str, str],
    qa_id_map: dict[str, str],
    chain_id_map: dict[str, str],
    p3_id_map: dict[str, str],
    frame_path_map: dict[str, str],
    video_path_map: dict[tuple[str, str], str],
    asset_sources: dict[str, Path],
    known_hashes: dict[str, tuple[str, int]],
    split: str = "test",
) -> tuple[dict[str, Any], dict[str, Any]]:
    internal_qa_id = str(row["qa_id"])
    qa_id = qa_id_map[internal_qa_id]
    video_id = str(row["video_id"])
    protocol = str(row["protocol"])
    query = row["query"]
    input_spec: dict[str, Any] = {
        "transport": "native_video" if protocol in {"P1", "P2"} else "multi_image",
        "query_frame": int(query["frame"]),
        "end_of_stream": bool(query.get("end_of_stream", False)),
        "source_end_known": bool(query.get("source_end_known", False)),
    }
    if protocol == "P1":
        input_spec["video_variant"] = "full"
        input_spec["video_path"] = video_path_map[(video_id, "full")]
    elif protocol == "P2":
        try:
            variant = P2_VARIANTS[str(query["checkpoint"])]
        except KeyError as error:
            raise ValueError(f"Unsupported P2 checkpoint for {internal_qa_id}") from error
        input_spec["video_variant"] = variant
        input_spec["video_path"] = video_path_map[(video_id, variant)]
    else:
        indices = (
            [int(value) for value in query.get("sampled_frame_indices", [])]
            if protocol == "P4"
            else _uniform_indices(
                int(query.get("visible_frame_start", 0)),
                int(query["frame"]),
                8,
            )
        )
        input_spec["frame_indices"] = indices
        dataset = str(row["dataset_id"])
        sample_id = sample_id_map[video_id]
        input_spec["frame_paths"] = [
            f"media/{dataset}/{sample_id}/frames/{index:06d}.png" for index in indices
        ]

    question: dict[str, Any] = {
        "schema_version": "usvqa.release_question.v2",
        "qa_id": qa_id,
        "sample_id": sample_id_map[video_id],
        "dataset_id": str(row["dataset_id"]),
        "split": split,
        "protocol": protocol,
        "stage": str((row.get("cot") or {}).get("stage") or row.get("skill") or row.get("forecast_step")),
        "template_id": str(row["template_id"]),
        "chain_id": chain_id_map[str(row["chain_id"])],
        "step": int(row["step"]),
        "depends_on": [qa_id_map[str(value)] for value in row.get("depends_on", [])],
        "context_from": [qa_id_map[str(value)] for value in row.get("context_from", [])],
        "state_projection": dict((row.get("cot") or {})["state_projection"]),
        "question": str(row["question"]),
        "response_type": str(row["response_type"]),
        "choices": dict(row.get("choices") or {}),
        "input": input_spec,
    }
    if row.get("execution_track"):
        question["execution_track"] = str(row["execution_track"])
    if row.get("p3_instance_id"):
        question["p3_id"] = p3_id_map[str(row["p3_instance_id"])]

    reference = row.get("reference_asset")
    if reference:
        normalized = _normalize_repo_path(repo_root, str(reference)).as_posix()
        if normalized in frame_path_map:
            question["reference_asset"] = frame_path_map[normalized]
        else:
            question["reference_asset"] = _copy_qa_asset(
                source=repo_root / normalized,
                destination_rel=f"assets/{qa_id}/reference{Path(normalized).suffix.lower()}",
                release_root=release_root,
                asset_sources=asset_sources,
                known_hashes=known_hashes,
            )
    if row.get("choice_assets"):
        choices: dict[str, str] = {}
        for choice, source_value in sorted(row["choice_assets"].items()):
            source_rel = _normalize_repo_path(repo_root, str(source_value))
            destination_rel = f"assets/{qa_id}/choice_{choice}{source_rel.suffix.lower()}"
            choices[str(choice)] = _copy_qa_asset(
                source=repo_root / source_rel,
                destination_rel=destination_rel,
                release_root=release_root,
                asset_sources=asset_sources,
                known_hashes=known_hashes,
            )
        question["choice_assets"] = choices

    if QUESTION_FORBIDDEN_FIELDS & question.keys():
        raise AssertionError(f"Gold field leaked into question {qa_id}")
    gold: dict[str, Any] = {
        "schema_version": "usvqa.release_answer.v1",
        "qa_id": qa_id,
        "response_type": str(row["response_type"]),
    }
    if row.get("response_type") == "free_text":
        gold["reference_answer"] = str(row["reference_answer"])
        gold["scoring_rubric"] = row["scoring_rubric"]
    else:
        gold["answer"] = str(row["answer"])
    return question, gold


def _copy_qa_asset(
    *,
    source: Path,
    destination_rel: str,
    release_root: Path,
    asset_sources: dict[str, Path],
    known_hashes: dict[str, tuple[str, int]],
) -> str:
    source = source.resolve()
    previous = asset_sources.setdefault(destination_rel, source)
    if previous != source:
        raise ValueError(f"Languages reference different assets for {destination_rel}")
    if destination_rel not in known_hashes:
        digest, byte_count = _copy_with_hash(source, release_root / destination_rel)
        known_hashes[destination_rel] = (digest, byte_count)
    return destination_rel


def _p3_runtime_answer_row(
    source: dict[str, Any],
    question: dict[str, Any],
    gold: dict[str, Any],
    p3_id_map: dict[str, str],
) -> dict[str, Any] | None:
    if source.get("protocol") != "P3" or not source.get("p3_instance_id"):
        return None
    frame = int(source["query"]["frame"])
    row = {
        "schema_version": "usvqa.p3_runtime_answer.v1",
        "p3_id": p3_id_map[str(source["p3_instance_id"])],
        "qa_id": question["qa_id"],
        "frame_start": frame,
        "frame_end": frame,
        "response_type": gold["response_type"],
        "coverage": "frozen_formal_query",
    }
    if "answer" in gold:
        row["answer"] = gold["answer"]
    else:
        row["reference_answer"] = gold["reference_answer"]
    return row


def _transform_p3_protocol(
    row: dict[str, Any],
    sample_id_map: dict[str, str],
    p3_id_map: dict[str, str],
    chain_id_map: dict[str, str],
) -> dict[str, Any]:
    tracks: dict[str, Any] = {}
    for name, value in sorted((row.get("execution_tracks") or {}).items()):
        track = dict(value)
        if track.get("chain_id"):
            track["chain_id"] = chain_id_map[str(track["chain_id"])]
        if name == "model_triggered":
            if track.get("run_s_chain") is not True:
                raise ValueError("P3 model-triggered track must run its S-chain")
            track["release_s_chain_support"] = "dynamic_at_first_model_positive_frame"
        else:
            raise ValueError(f"Unsupported UTEval 1.5 P3 execution track: {name}")
        tracks[str(name)] = track
    stream = dict(row.get("stream") or {})
    stream.pop("gold_stream_label", None)
    return {
        "schema_version": "usvqa.release_p3_protocol.v1",
        "p3_id": p3_id_map[str(row["p3_instance_id"])],
        "sample_id": sample_id_map[str(row["video_id"])],
        "dataset_id": str(row["dataset_id"]),
        "evaluation_type": str(row["evaluation_type"]),
        "event_type": str(row["event_type"]),
        "trigger_policy_type": str(row["trigger_policy_type"]),
        "event_gate": row.get("event_gate"),
        "stream": stream or None,
        "execution_tracks": tracks,
        "s_chain_template_ids": list(row.get("s_chain_template_ids") or []),
    }


def _transform_p3_gold(row: dict[str, Any], p3_id_map: dict[str, str]) -> dict[str, Any]:
    event = row["gold_event"]
    return {
        "schema_version": "usvqa.release_p3_event.v1",
        "p3_id": p3_id_map[str(row["p3_instance_id"])],
        "evaluation_type": str(row["evaluation_type"]),
        "status": str(event["status"]),
        "event_start_frame": event.get("event_start_frame"),
        "confirmation_frame": event.get("confirmation_frame"),
        "event_end_frame": event.get("event_end_frame"),
        "valid_detection_window": event.get("valid_detection_window"),
    }


def _write_release_support_files(
    *,
    repo_root: Path,
    release_root: Path,
    question_rows: dict[str, list[dict[str, Any]]],
    gold_rows: dict[str, list[dict[str, Any]]],
    split: str,
    release_status: str,
) -> None:
    _write_json(release_root / "schemas/question.schema.json", _question_schema(split))
    _write_json(release_root / "schemas/answer.schema.json", _answer_schema())
    _write_json(release_root / "schemas/prediction.schema.json", _prediction_schema())
    _write_json(release_root / "schemas/sample.schema.json", _simple_manifest_schema("sample"))
    _write_json(release_root / "schemas/frame.schema.json", _simple_manifest_schema("frame"))
    _write_json(release_root / "schemas/video.schema.json", _simple_manifest_schema("video"))
    _write_json(release_root / "schemas/p3_protocol.schema.json", _simple_manifest_schema("p3_protocol"))
    _write_json(release_root / "schemas/metric_result.schema.json", _simple_manifest_schema("metric_result"))
    _write_json(
        release_root / "gold/scoring_manifest.json",
        {
            "schema_version": "usvqa.release_scoring_manifest.v1",
            "choice_scoring": "canonical_choice_exact_match",
            "numeric_interval_scoring": "canonical_choice_exact_match",
            "missing_predictions_in_denominator": True,
            "invalid_predictions_in_denominator": True,
            "free_text_scoring": "requires_rubric_judge",
            "free_text_in_choice_accuracy": False,
            "p3_gate_scoring": "valid_detection_window_v1",
            "p3_s_chain_coverage": "dynamic_first_model_positive_frame",
            "p3_model_triggered_s_chain": "materialize_at_runtime_from_released_instance_plan",
        },
    )
    _write_json(
        release_root / "evaluation/metric_config.json",
        {
            "schema_version": "usvqa.release_metric_config.v1",
            "breakdowns": ["dataset_id", "protocol", "stage", "response_type"],
            "choice_response_types": ["single_choice", "numeric_interval"],
            "free_text_policy": "reported_requires_judge",
        },
    )
    for source_name, destination in (
        ("score_test_release.py", "evaluation/score.py"),
        ("validate_test_release.py", "evaluation/validate_release.py"),
    ):
        shutil.copy2(repo_root / "scripts/releases" / source_name, release_root / destination)
    version = "1.5" if release_status == "final" else "1.5-rc"
    (release_root / "VERSION").write_text(f"{version}\n", encoding="utf-8")
    (release_root / "README.md").write_text(
        _release_readme(split, release_status), encoding="utf-8"
    )
    (release_root / "DATASET_CARD.md").write_text(_dataset_card(split), encoding="utf-8")
    (release_root / "LICENSES.md").write_text(
        _licenses_document(release_status), encoding="utf-8"
    )
    (release_root / "CITATION.cff").write_text(
        _citation(release_status), encoding="utf-8"
    )
    (release_root / "evaluation/README.md").write_text(_evaluation_readme(), encoding="utf-8")
    write_release_prompt_snapshot(repo_root, release_root)
    examples = []
    answers = {row["qa_id"]: row for row in gold_rows["en"]}
    for question in question_rows["en"]:
        gold = answers[question["qa_id"]]
        if "answer" in gold:
            examples.append(
                {
                    "schema_version": "usvqa.release_prediction.v1",
                    "qa_id": question["qa_id"],
                    "prediction": gold["answer"],
                    "status": "answered",
                }
            )
        if len(examples) == 3:
            break
    _write_jsonl(release_root / "examples/predictions.example.jsonl", examples)
    (release_root / "examples/score_command.sh").write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        "python evaluation/score.py --release-root . --language en "
        "--predictions examples/predictions.example.jsonl --output-dir example_score\n",
        encoding="utf-8",
    )


P3_RUNTIME_DATASETS = (
    "brachial_plexus_us",
    "busv_breastvid",
    "maternal_fetal_iugc2024",
    "thyroid_cine_clip",
)

P3_RUNTIME_FORBIDDEN_TOKENS = (
    "Ultrasound video dataset",
    "data/raw/",
    "data/sources/",
    "_build_artifacts",
)

P3_RUNTIME_CONFIG_FILES = (
    "configs/benchmark_v1.4/p3_optimized_trigger_policies.json",
    "configs/eval/schemas/p3_instance.schema.json",
    "configs/datasets/brachial_plexus_us/qa_profiles.json",
    "configs/datasets/brachial_plexus_us/qa_templates.json",
    "configs/datasets/busv_breastvid/qa_profiles.json",
    "configs/datasets/busv_breastvid/qa_templates.json",
    "configs/datasets/maternal_fetal_iugc2024/qa_templates.json",
    "configs/datasets/thyroid_cine_clip/qa_profiles.json",
    "configs/datasets/thyroid_cine_clip/qa_templates.json",
)

P3_RUNTIME_JSONL_FILES = (
    "data/annotations/benchmark_v1.4/split_assignments.jsonl",
    "data/annotations/benchmark_v1.4/_build_artifacts/brachial_plexus_us/evidence.jsonl",
    "data/annotations/benchmark_v1.4/_build_artifacts/brachial_plexus_us/derived_evidence.jsonl",
    "data/annotations/benchmark_v1.4/_build_artifacts/busv_breastvid/evidence.jsonl",
    "data/annotations/benchmark_v1.4/_build_artifacts/busv_breastvid/trigger_events.jsonl",
    "data/annotations/benchmark_v1.4/_build_artifacts/maternal_fetal_iugc2024/evidence.jsonl",
    "data/annotations/benchmark_v1.4/_build_artifacts/thyroid_cine_clip/evidence.jsonl",
    "data/annotations/benchmark_v1.4/_build_artifacts/thyroid_cine_clip/runs/area_gold_candidates.jsonl",
)

P3_RUNTIME_RESOURCE_ROLES = {
    "configs/benchmark_v1.4/p3_optimized_trigger_policies.json": "trigger_policies",
    "configs/eval/schemas/p3_instance.schema.json": "p3_instance_schema",
    "configs/datasets/brachial_plexus_us/qa_profiles.json": "brachial_profiles",
    "configs/datasets/brachial_plexus_us/qa_templates.json": "brachial_templates",
    "configs/datasets/busv_breastvid/qa_profiles.json": "busv_profiles",
    "configs/datasets/busv_breastvid/qa_templates.json": "busv_templates",
    "configs/datasets/maternal_fetal_iugc2024/qa_templates.json": "iugc_templates",
    "configs/datasets/thyroid_cine_clip/qa_profiles.json": "thyroid_profiles",
    "configs/datasets/thyroid_cine_clip/qa_templates.json": "thyroid_templates",
    "data/annotations/benchmark_v1.4/split_assignments.jsonl": "split_assignments",
    "data/annotations/benchmark_v1.4/_build_artifacts/brachial_plexus_us/evidence.jsonl": "brachial_evidence",
    "data/annotations/benchmark_v1.4/_build_artifacts/brachial_plexus_us/derived_evidence.jsonl": "brachial_derived_evidence",
    "data/annotations/benchmark_v1.4/_build_artifacts/busv_breastvid/evidence.jsonl": "busv_evidence",
    "data/annotations/benchmark_v1.4/_build_artifacts/busv_breastvid/trigger_events.jsonl": "busv_trigger_events",
    "data/annotations/benchmark_v1.4/_build_artifacts/maternal_fetal_iugc2024/evidence.jsonl": "iugc_evidence",
    "data/annotations/benchmark_v1.4/_build_artifacts/thyroid_cine_clip/evidence.jsonl": "thyroid_evidence",
    "data/annotations/benchmark_v1.4/_build_artifacts/thyroid_cine_clip/runs/area_gold_candidates.jsonl": "thyroid_area_gold",
}
for _p3_dataset in P3_RUNTIME_DATASETS:
    P3_RUNTIME_RESOURCE_ROLES[
        f"data/manifests/frames_v1/{_p3_dataset}/frame_index.jsonl"
    ] = f"{_p3_dataset}_frames"
    P3_RUNTIME_RESOURCE_ROLES[
        f"data/manifests/frames_v1/{_p3_dataset}/videos.jsonl"
    ] = f"{_p3_dataset}_videos"


def _write_p3_runtime_bundle(
    *,
    repo_root: Path,
    release_root: Path,
    selected_video_ids: set[str],
    sample_id_map: dict[str, str],
    p3_id_map: dict[str, str],
    p3_rows: list[dict[str, Any]],
    frame_path_map: dict[str, str],
    known_hashes: dict[str, tuple[str, int]],
) -> None:
    """Freeze evaluator-only inputs needed to materialize P3 at first Yes."""
    bundle_root = release_root / "evaluation/p3_runtime"
    resource_root = bundle_root / "resources"
    resource_root.mkdir(parents=True, exist_ok=True)
    resource_rows: list[dict[str, str]] = []

    for relative in P3_RUNTIME_CONFIG_FILES:
        source = repo_root / relative
        if not source.is_file():
            raise FileNotFoundError(f"P3 runtime config is missing: {source}")
        role = P3_RUNTIME_RESOURCE_ROLES[relative]
        release_path = f"evaluation/p3_runtime/resources/{role}{source.suffix}.gz"
        value = json.loads(source.read_text(encoding="utf-8"))
        payload = json.dumps(
            _sanitize_internal_strings(value),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        _write_gzip_bytes(release_root / release_path, payload)
        resource_rows.append({"role": role, "release_path": release_path})

    filtered_rows: dict[str, list[dict[str, Any]]] = {}
    for relative in P3_RUNTIME_JSONL_FILES:
        source_rows = _read_jsonl(repo_root / relative)
        rows = [
            row
            for row in source_rows
            if str(row.get("video_id")) in selected_video_ids
        ]
        filtered_rows[relative] = rows

    for dataset in P3_RUNTIME_DATASETS:
        for filename in ("frame_index.jsonl", "videos.jsonl"):
            relative = f"data/manifests/frames_v1/{dataset}/{filename}"
            rows = [
                row
                for row in _read_jsonl(repo_root / relative)
                if str(row.get("video_id")) in selected_video_ids
            ]
            filtered_rows[relative] = rows

    path_aliases: dict[str, str] = {}
    asset_rows: list[dict[str, Any]] = []
    for source_path, release_path in sorted(frame_path_map.items()):
        alias = f"p3_assets/frames/{hashlib.sha256(source_path.encode()).hexdigest()}.png"
        path_aliases[source_path] = alias
        asset_rows.append(
            {"role": "frame", "workspace_path": alias, "release_path": release_path}
        )

    mask_paths: set[str] = set()
    for rows in filtered_rows.values():
        for row in rows:
            mask_paths.update(_nested_paths(row, "mask_path"))
    copied_masks: dict[str, str] = {}
    for source_value in sorted(mask_paths):
        source_rel = _normalize_repo_path(repo_root, source_value).as_posix()
        source = repo_root / source_rel
        if not source.is_file():
            raise FileNotFoundError(f"P3 runtime mask is missing: {source}")
        digest = _sha256_file(source)
        suffix = source.suffix.lower() or ".bin"
        release_path = copied_masks.get(digest)
        if release_path is None:
            release_path = f"evaluation/p3_runtime/assets/masks/{digest}{suffix}"
            byte_count = source.stat().st_size
            destination = release_root / release_path
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            known_hashes[release_path] = (digest, byte_count)
            copied_masks[digest] = release_path
        alias = f"p3_assets/masks/{digest}{suffix}"
        path_aliases[source_rel] = alias
        asset_rows.append(
            {"role": "mask", "workspace_path": alias, "release_path": release_path}
        )

    for relative, rows in filtered_rows.items():
        role = P3_RUNTIME_RESOURCE_ROLES[relative]
        release_path = f"evaluation/p3_runtime/resources/{role}.jsonl.gz"
        rewritten = [
            _sanitize_internal_strings(_rewrite_exact_paths(row, path_aliases))
            for row in rows
        ]
        payload = _jsonl_bytes(rewritten)
        _write_gzip_bytes(release_root / release_path, payload)
        resource_rows.append({"role": role, "release_path": release_path})

    source_rows = []
    for row in p3_rows:
        video_id = str(row["video_id"])
        internal_p3_id = str(row["p3_instance_id"])
        source_rows.append(
            {
                "schema_version": "uteval.p3_runtime_source.v1",
                "p3_id": p3_id_map[internal_p3_id],
                "sample_id": sample_id_map[video_id],
                "dataset_id": str(row["dataset_id"]),
                "internal_video_id": video_id,
                "internal_p3_instance_id": internal_p3_id,
                "plan": row,
            }
        )
    _write_jsonl(bundle_root / "sources.en.jsonl", source_rows)

    asset_rows.sort(key=lambda row: (str(row["workspace_path"]), str(row["role"])))
    resource_rows.sort(key=lambda row: row["role"])
    _write_jsonl(bundle_root / "asset_map.jsonl", asset_rows)
    _write_jsonl(bundle_root / "resource_map.jsonl", resource_rows)
    _write_json(
        bundle_root / "manifest.json",
        {
            "schema_version": "uteval.p3_runtime_bundle.v1",
            "language": "en",
            "execution_track": "model_triggered",
            "materialization_policy": "first_valid_yes_full_prefix_v1",
            "source_count": len(source_rows),
            "frame_mapping_count": sum(row["role"] == "frame" for row in asset_rows),
            "mask_mapping_count": sum(row["role"] == "mask" for row in asset_rows),
            "unique_mask_count": len(copied_masks),
            "resource_count": len(resource_rows),
        },
    )


def _nested_paths(value: Any, key_name: str) -> set[str]:
    result: set[str] = set()
    if isinstance(value, dict):
        for key, child in value.items():
            if key == key_name and isinstance(child, str):
                result.add(child)
            result.update(_nested_paths(child, key_name))
    elif isinstance(value, list):
        for child in value:
            result.update(_nested_paths(child, key_name))
    return result


def _rewrite_exact_paths(value: Any, aliases: dict[str, str]) -> Any:
    if isinstance(value, dict):
        return {key: _rewrite_exact_paths(child, aliases) for key, child in value.items()}
    if isinstance(value, list):
        return [_rewrite_exact_paths(child, aliases) for child in value]
    if isinstance(value, str):
        return aliases.get(value, value)
    return value


def _sanitize_internal_strings(value: Any) -> Any:
    """Replace non-runtime internal provenance while preserving public semantics."""
    if isinstance(value, dict):
        return {key: _sanitize_internal_strings(child) for key, child in value.items()}
    if isinstance(value, list):
        return [_sanitize_internal_strings(child) for child in value]
    if isinstance(value, str) and any(
        token in value for token in P3_RUNTIME_FORBIDDEN_TOKENS
    ):
        digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
        return f"release_redacted:{digest}"
    return value


def _jsonl_bytes(rows: Iterable[dict[str, Any]]) -> bytes:
    lines = [
        json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        for row in rows
    ]
    return (("\n".join(lines) + "\n") if lines else "").encode("utf-8")


def _write_gzip_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as handle:
            handle.write(payload)


def _release_manifest(
    *,
    source_manifest: dict[str, Any],
    question_rows: dict[str, list[dict[str, Any]]],
    sample_rows: list[dict[str, Any]],
    p3_events: list[dict[str, Any]],
    p3_protocol_rows: list[dict[str, Any]],
    payload_inventory: list[dict[str, Any]],
    release_fingerprint: str,
    split: str,
    data_bundle: dict[str, Any],
    identity_bundles: dict[str, dict[str, Any]],
    git_state: dict[str, Any],
    release_status: str,
    formal_blockers: list[str],
    governance: dict[str, Any],
) -> dict[str, Any]:
    english = question_rows["en"]
    p3_registered_questions = sum(
        1 + len(row.get("s_chain_template_ids") or []) for row in p3_protocol_rows
    )
    return {
        "schema_version": "uteval.release_manifest.v1",
        "release_id": (
            f"uteval_v1.5_{split}"
            if release_status == "final"
            else f"uteval_v1.5_{split}_rc"
        ),
        "benchmark_version": BENCHMARK_VERSION,
        "release_type": f"complete_{split}_with_public_gold",
        "split": split,
        "release_status": release_status,
        "license_status": (
            "redistribution_approved"
            if governance.get("status") == "approved"
            else "redistribution_review_required"
        ),
        "formal_release_blockers": formal_blockers,
        "redistribution_approval": {
            "status": governance.get("status"),
            "basis": governance.get("approval_basis"),
            "attested_at": governance.get("attested_at"),
            "manifest_path": "manifests/redistribution_approval.json",
        },
        "source_qa_status": source_manifest.get("status"),
        "source_qa_content_frozen": source_manifest.get("qa_content_frozen"),
        "source_release_eligible": source_manifest.get("release_eligible"),
        "source_release_issued": source_manifest.get("release_issued"),
        "git_commit": git_state["git_commit"],
        "working_tree_dirty": git_state["working_tree_dirty"],
        "languages": list(LANGUAGES),
        "protocols": ["P1", "P2", "P3", "P4"],
        "id_policy": "sorted_internal_id_to_fixed_width_release_id_v1",
        "path_policy": "release_root_relative_posix_v1",
        "capabilities": {
            "objective_qa_scoring": True,
            "free_text_reference_and_rubric": True,
            "free_text_automatic_judge": False,
            "p3_gate_scoring": True,
            "p3_frozen_formal_s_chain_scoring": True,
            "p3_model_triggered_dynamic_s_chain": True,
            "frozen_prompt_snapshot": True,
            "frozen_p3_gate_prompts": True,
        },
        "counts": {
            "questions": {language: len(rows) for language, rows in question_rows.items()},
            "static_questions_per_language": len(english),
            "p3_registered_questions_per_language": p3_registered_questions,
            "registered_questions_per_language": len(english) + p3_registered_questions,
            "samples": len(sample_rows),
            "p3_instances": len(p3_events),
            "by_dataset": dict(sorted(Counter(row["dataset_id"] for row in sample_rows).items())),
            "by_protocol": dict(sorted(Counter(row["protocol"] for row in english).items())),
            "by_response_type": dict(
                sorted(Counter(row["response_type"] for row in english).items())
            ),
        },
        "payload": {
            "file_count": len(payload_inventory),
            "byte_count": sum(int(row["byte_count"]) for row in payload_inventory),
        },
        "prompt_snapshot": release_prompt_snapshot_metadata(),
        "release_fingerprint": release_fingerprint,
        "data_release_digest": data_bundle["digest"],
        "data_bundle": data_bundle,
        "schema_digest": identity_bundles["schema_digest"]["digest"],
        "schema_bundle": identity_bundles["schema_digest"],
        "prompt_bundle_digest": identity_bundles["prompt_bundle_digest"]["digest"],
        "prompt_bundle": identity_bundles["prompt_bundle_digest"],
        "selection_digest": identity_bundles["selection_digest"]["digest"],
        "selection_bundle": identity_bundles["selection_digest"],
        "scorer_digest": identity_bundles["scorer_digest"]["digest"],
        "scorer_bundle": identity_bundles["scorer_digest"],
    }


def _inventory(
    root: Path,
    known_hashes: dict[str, tuple[str, int]],
    *,
    excluded: set[str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        relative = path.relative_to(root).as_posix()
        if relative in excluded:
            continue
        digest, byte_count = known_hashes.get(relative, (None, None))
        if digest is None:
            digest = _sha256_file(path)
            byte_count = path.stat().st_size
        rows.append(
            {
                "relative_path": relative,
                "sha256": digest,
                "byte_count": int(byte_count),
                "file_role": _file_role(relative),
            }
        )
    return rows


def _write_sha256sums(root: Path) -> None:
    lines = []
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        relative = path.relative_to(root).as_posix()
        if relative in {"SHA256SUMS", "release.json"}:
            continue
        lines.append(f"{_sha256_file(path)}  {relative}")
    (root / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _validate_built_release(root: Path, split: str) -> None:
    questions = {language: _read_jsonl(root / f"questions/{split}.{language}.jsonl") for language in LANGUAGES}
    answers = {language: _read_jsonl(root / f"gold/answers.{language}.jsonl") for language in LANGUAGES}
    for language in LANGUAGES:
        question_ids = [row["qa_id"] for row in questions[language]]
        answer_ids = [row["qa_id"] for row in answers[language]]
        if question_ids != answer_ids:
            raise ValueError(f"Question/gold join differs for {language}")
        for row in questions[language]:
            leaked = QUESTION_FORBIDDEN_FIELDS & row.keys()
            if leaked:
                raise ValueError(f"Question contains gold fields: {row['qa_id']}: {sorted(leaked)}")
            for path in _question_paths(row):
                _validate_release_path(root, path)
    sample_ids = {row["sample_id"] for row in _read_jsonl(root / "manifests/samples.jsonl")}
    if any(row["sample_id"] not in sample_ids for row in questions["en"]):
        raise ValueError("A release question references an unknown sample")
    protocols = _read_jsonl(root / "protocols/p3.en.jsonl")
    events = _read_jsonl(root / "gold/p3_events.jsonl")
    if [row["p3_id"] for row in protocols] != [row["p3_id"] for row in events]:
        raise ValueError("P3 protocol/gold IDs differ")
    for row in protocols:
        tracks = row.get("execution_tracks") or {}
        if set(tracks) != {"model_triggered"}:
            raise ValueError("P3 release must contain only the model-triggered track")
        track = tracks["model_triggered"]
        if (
            track.get("run_s_chain") is not True
            or track.get("query_frame_source") != "first_model_positive_frame"
        ):
            raise ValueError("P3 release does not preserve dynamic first-Yes S-chain semantics")
    runtime_manifest = json.loads(
        (root / "evaluation/p3_runtime/manifest.json").read_text(encoding="utf-8")
    )
    if runtime_manifest.get("source_count") != len(protocols):
        raise ValueError("P3 runtime bundle source count differs from protocol count")
    runtime_sources = _read_jsonl(root / "evaluation/p3_runtime/sources.en.jsonl")
    if [row["p3_id"] for row in runtime_sources] != [row["p3_id"] for row in protocols]:
        raise ValueError("P3 runtime source IDs differ from protocol IDs")
    for map_name, path_key in (
        ("asset_map.jsonl", "release_path"),
        ("resource_map.jsonl", "release_path"),
    ):
        rows = _read_jsonl(root / f"evaluation/p3_runtime/{map_name}")
        if not rows:
            raise ValueError(f"P3 runtime {map_name} is empty")
        for row in rows:
            _validate_release_path(root, str(row[path_key]))
    forbidden_tokens = ("Ultrasound video dataset", "data/raw/", "data/sources/", "_build_artifacts")
    for path in root.rglob("*.jsonl"):
        text = path.read_text(encoding="utf-8")
        if any(token in text for token in forbidden_tokens):
            raise ValueError(f"Internal path leaked into release JSONL: {path}")


def _question_paths(row: dict[str, Any]) -> Iterable[str]:
    input_spec = row["input"]
    if input_spec.get("video_path"):
        yield str(input_spec["video_path"])
    for value in input_spec.get("frame_paths", []):
        yield str(value)
    if row.get("reference_asset"):
        yield str(row["reference_asset"])
    for value in (row.get("choice_assets") or {}).values():
        yield str(value)


def _validate_release_path(root: Path, value: str) -> None:
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or "\\" in value:
        raise ValueError(f"Unsafe release path: {value}")
    if not (root / path).is_file():
        raise FileNotFoundError(f"Release path is missing: {value}")


def _normalize_repo_path(repo_root: Path, value: str) -> Path:
    candidate = Path(value)
    absolute = candidate.resolve() if candidate.is_absolute() else (repo_root / candidate).resolve()
    _require_within(absolute, repo_root, "source path")
    if not absolute.is_file() and not absolute.is_dir():
        raise FileNotFoundError(absolute)
    return absolute.relative_to(repo_root)


def _require_within(path: Path, root: Path, label: str) -> None:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError as error:
        raise ValueError(f"{label} escapes repository: {path}") from error


def _copy_with_hash(source: Path, destination: Path) -> tuple[str, int]:
    if not source.is_file():
        raise FileNotFoundError(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    byte_count = 0
    with source.open("rb") as source_handle, destination.open("wb") as destination_handle:
        while True:
            block = source_handle.read(1024 * 1024)
            if not block:
                break
            destination_handle.write(block)
            digest.update(block)
            byte_count += len(block)
    shutil.copystat(source, destination)
    return digest.hexdigest(), byte_count


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"JSONL row is not an object: {path}:{line_number}")
            rows.append(row)
    return rows


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
            handle.write("\n")


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_digest(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _bundle_for_prefixes(root: Path, prefixes: tuple[str, ...]) -> dict[str, Any]:
    members = sorted(
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file()
        and path.relative_to(root).as_posix().startswith(prefixes)
    )
    return _bundle_manifest(root, members)


def _bundle_manifest(root: Path, members: Iterable[str]) -> dict[str, Any]:
    paths = sorted(members)
    if not paths or len(paths) != len(set(paths)):
        raise ValueError("Bundle members must be nonempty and unique")
    entries: list[dict[str, str]] = []
    for name in paths:
        relative = PurePosixPath(name)
        if relative.is_absolute() or ".." in relative.parts or "\\" in name:
            raise ValueError(f"Invalid bundle member: {name!r}")
        target = root.joinpath(*relative.parts)
        if not target.is_file() or target.is_symlink():
            raise ValueError(f"Bundle member is not a regular file: {name!r}")
        entries.append({"path": name, "sha256": _sha256_file(target)})
    return {
        "algorithm": "sha256-jcs-v1",
        "members": entries,
        "digest": _canonical_digest(entries),
    }


def _git_state(repo_root: Path) -> dict[str, Any]:
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repo_root, text=True
    ).strip()
    status = subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=repo_root, text=True
    )
    return {"git_commit": commit, "working_tree_dirty": bool(status.strip())}


def _load_release_governance(repo_root: Path) -> dict[str, Any]:
    path = repo_root / "configs/release/redistribution_approval.v1.5.json"
    if not path.is_file():
        return {"status": "missing"}
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("benchmark_version") != BENCHMARK_VERSION:
        raise ValueError("Redistribution approval manifest is invalid")
    return value


def _formal_release_blockers(
    *,
    repo_root: Path,
    source_manifest: dict[str, Any],
    governance: dict[str, Any],
    git_state: dict[str, Any],
) -> list[str]:
    blockers: list[str] = []
    if source_manifest.get("qa_content_frozen") is not True:
        blockers.append("source_qa_manifest.qa_content_frozen_is_false")
    if source_manifest.get("release_eligible") is not True:
        blockers.append("source_qa_manifest.release_eligible_is_false")
    if source_manifest.get("release_issued") is not True:
        blockers.append("source_qa_manifest.release_issued_is_false")
    if governance.get("status") != "approved":
        blockers.append("redistribution_review_required")
    registry_path = repo_root / "configs/prompts/registry.yaml"
    registry = yaml.safe_load(registry_path.read_text(encoding="utf-8"))
    entries = registry.get("entries") if isinstance(registry, dict) else None
    if not isinstance(entries, list) or not entries:
        blockers.append("canonical_prompt_registry_is_invalid")
    elif any(row.get("status") != "final" for row in entries if isinstance(row, dict)):
        blockers.append("canonical_prompt_configs_are_draft")
    else:
        for row in entries:
            config_path = repo_root / str(row["config_path"])
            config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
            if isinstance(config, dict) and "status" in config and config["status"] != "final":
                blockers.append("canonical_prompt_configs_are_draft")
                break
    if git_state["working_tree_dirty"]:
        blockers.append("working_tree_dirty")
    return blockers


def _uniform_indices(start: int, end: int, count: int) -> list[int]:
    if start > end:
        raise ValueError(f"Invalid frame interval: {start}>{end}")
    length = end - start + 1
    if length <= count:
        return list(range(start, end + 1))
    return sorted({start + round(index * (length - 1) / (count - 1)) for index in range(count)})


def _optional_int(primary: Any, fallback: Any) -> int:
    value = primary if primary is not None else fallback
    return int(value)


def _fps_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value)
    if "/" in text:
        numerator, denominator = text.split("/", 1)
        return float(numerator) / float(denominator)
    return float(text)


def _file_role(relative: str) -> str:
    return relative.split("/", 1)[0] if "/" in relative else "release_metadata"


def _question_schema(split: str) -> dict[str, Any]:
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "USVQA Release Question",
        "type": "object",
        "required": [
            "schema_version", "qa_id", "sample_id", "dataset_id", "split", "protocol",
            "stage", "template_id", "chain_id", "step", "depends_on", "context_from",
            "question", "response_type", "choices", "state_projection", "input",
        ],
        "properties": {
            "schema_version": {"const": "usvqa.release_question.v2"},
            "qa_id": {"type": "string", "pattern": "^qa_[0-9]{6,}$"},
            "sample_id": {"type": "string", "pattern": "^sample_[0-9]{6,}$"},
            "dataset_id": {"type": "string", "minLength": 1},
            "split": {"const": split},
            "protocol": {"enum": ["P1", "P2", "P3", "P4"]},
            "stage": {"type": "string", "minLength": 1},
            "template_id": {"type": "string", "minLength": 1},
            "chain_id": {"type": "string", "pattern": "^chain_[0-9]{6,}$"},
            "step": {"type": "integer", "minimum": 1},
            "depends_on": {"type": "array", "items": {"type": "string"}},
            "context_from": {"type": "array", "items": {"type": "string"}},
            "state_projection": {"type": "object"},
            "question": {"type": "string", "minLength": 1},
            "response_type": {"enum": ["single_choice", "numeric_interval", "free_text"]},
            "choices": {"type": "object"},
            "input": {"type": "object"},
            "reference_asset": {"type": "string"},
            "choice_assets": {"type": "object"},
            "execution_track": {"type": "string"},
            "p3_id": {"type": "string"},
        },
        "additionalProperties": False,
    }


def _answer_schema() -> dict[str, Any]:
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "USVQA Release Answer",
        "type": "object",
        "required": ["schema_version", "qa_id", "response_type"],
        "properties": {
            "schema_version": {"const": "usvqa.release_answer.v1"},
            "qa_id": {"type": "string"},
            "response_type": {"enum": ["single_choice", "numeric_interval", "free_text"]},
            "answer": {"type": "string"},
            "reference_answer": {"type": "string"},
            "scoring_rubric": {"type": "object"},
        },
        "additionalProperties": False,
    }


def _prediction_schema() -> dict[str, Any]:
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "USVQA Release Prediction",
        "type": "object",
        "required": ["schema_version", "qa_id", "status", "prediction"],
        "properties": {
            "schema_version": {"const": "usvqa.release_prediction.v1"},
            "qa_id": {"type": "string"},
            "status": {"enum": ["answered", "failed"]},
            "prediction": {"type": ["string", "null"]},
            "raw_response": {"type": ["string", "null"]},
            "model_id": {"type": "string"},
            "input_digest": {"type": "string"},
        },
        "additionalProperties": False,
    }


def _simple_manifest_schema(name: str) -> dict[str, Any]:
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": f"USVQA Release {name}",
        "type": "object",
    }


def _release_readme(split: str, release_status: str) -> str:
    label = "Final Release" if release_status == "final" else "Release Candidate"
    status_text = (
        "This is the signed final reproducibility release with public gold."
        if release_status == "final"
        else "This is a reproducibility release candidate with public gold."
    )
    return f"""# UTEval 1.5 {split.title()} {label}

This package contains the complete {split} media, bilingual static questions, public gold,
P3 instance plans and event gold, schemas, frozen prompt snapshots, and a local scorer.
{status_text} It is not a hidden-answer leaderboard. Train and test
are independent packages and must never be merged for evaluation.

The model runner must read `questions/`, `protocols/`, `manifests/`, `media/`, and
`assets/`. It must not load `gold/` while constructing model inputs. The scorer reads
predictions and `gold/` after inference.

The frozen objective-QA and P3 event-gate prompt templates are in
`evaluation/prompts/`. Start with `evaluation/prompts/README.md`; train and test use
the same templates. The four benchmark protocols differ by visible evidence and
execution timing, not by four independent objective-QA prompt templates:

- P1: complete native video with an explicit end-of-sequence signal, evaluated through S1-S4.
- P2: causal video prefix without revealing the checkpoint or future duration.
- P3: framewise event gate, followed by an S1-S5 chain at the trigger frame.
- P4: fixed causal history followed by the W1-W3 future-forecasting chain.

Validate the package:

```bash
python evaluation/validate_release.py --release-root . --verify-hashes
```

Score canonical-choice predictions:

```bash
python evaluation/score.py --release-root . --language en \\
  --predictions /path/to/predictions.jsonl --output-dir /path/to/score
```

P1 terminates at S4. Legacy free-text P1 S5 questions are not part of this release and
must not be merged into the new protocol's denominator.

P3 framewise gate results are scored against the public event windows. At the first valid
model `Yes`, the evaluator dynamically materializes S1-S5 at that exact frame using the
complete causal prefix. A miss at EOS does not create an S-chain.
"""


def _dataset_card(split: str) -> str:
    return f"""# Dataset Card

UTEval 1.5 evaluates non-cardiac ultrasound video understanding under four protocols:
full-video retrospective QA (P1), causal-prefix QA (P2), framewise evidence detection
(P3), and future-aware forecasting (P4). Questions use the 5S3W reasoning structure.

This {split} release contains normalized media from seven source datasets. It is intended
for research evaluation and reproducibility only. It is not a clinical device and must
not be used for diagnosis, treatment, or patient-care decisions.

Answers are public. Reported results are therefore self-evaluated and should record
the exact release fingerprint, model version, prompt, decoding policy, and input mode.
"""


def _licenses_document(release_status: str) -> str:
    if release_status == "final":
        header = """# Licensing And Redistribution

Distribution permission for the UTEval 1.5 train and test packages was confirmed by the
benchmark owner on 2026-10-30. The signed approval record is included at
`manifests/redistribution_approval.json`. This package does not replace or broaden any
upstream license; downstream users must continue to follow all applicable source terms.
"""
        footer = "\nThe release manifest records `license_status=redistribution_approved`.\n"
    else:
        header = """# Licensing And Redistribution Review

This locally built release candidate does not relicense upstream media. Redistribution
must be approved separately for every source dataset before the archive is shared.
"""
        footer = """
Until this review is completed, `release.json` marks the package as a local release
candidate rather than an approved public redistribution artifact.
"""
    return header + """

- Brachial Plexus US: upstream non-commercial data-use terms apply.
- BUSV: upstream non-commercial research/education terms apply.
- COVID-BLUeS: local source metadata records CC-BY-NC-ND-4.0.
- COVIDx-US: mixed per-source terms; consult the upstream LICENSE and README.
- Maternal-Fetal IUGC2024: applicable redistribution and ethics terms apply.
- POCOVID POCUS: licensing is recorded per media item.
- Thyroid Cine-clip: applicable upstream redistribution terms apply.
""" + footer


def _citation(release_status: str) -> str:
    title = "UTEval 1.5 Final Release" if release_status == "final" else "UTEval 1.5 Release Candidate"
    version = "1.5" if release_status == "final" else "1.5-rc"
    return f"""cff-version: 1.2.0
message: "Please cite the USVQA benchmark and all applicable upstream datasets."
title: "{title}"
type: dataset
version: "{version}"
authors:
  - name: "USVQA Benchmark Contributors"
"""


def _evaluation_readme() -> str:
    return """# Evaluation

`score.py` performs deterministic exact-match scoring for `single_choice` and
`numeric_interval` records and reports missing/failed predictions in the denominator.
It also scores submitted P3 trigger frames when gate-result records are present.

P1 terminates at S4; no P1 S5 free-text rows are included in this release.

The P3 instance plan is frozen, while S1-S5 questions, answers, and assets are dynamically
materialized at the model's first valid positive frame. EOS misses do not run S1-S5.

See `prompts/README.md` for the frozen prompt profiles, rendering contract, protocol
mapping, and known coverage limits.
"""


def write_release_prompt_snapshot(repo_root: Path, release_root: Path) -> None:
    """Copy frozen objective-QA and P3 gate templates into a release."""
    source_root = repo_root / "configs/eval/legacy/prompts"
    destination_root = release_root / "evaluation/prompts"
    destination_root.mkdir(parents=True, exist_ok=True)
    retained = {
        "README.md",
        P3_GATE_PROMPT_MANIFEST_FILENAME,
        *RELEASE_PROMPT_FILENAMES,
    }
    for existing in destination_root.iterdir():
        if existing.is_file() and existing.name not in retained:
            existing.unlink()
    for filename in RELEASE_PROMPT_FILENAMES:
        source = source_root / filename
        destination = destination_root / filename
        shutil.copy2(source, destination)
    _write_json(
        destination_root / P3_GATE_PROMPT_MANIFEST_FILENAME,
        _p3_gate_prompt_manifest(),
    )
    (destination_root / "README.md").write_text(
        _release_prompt_readme(), encoding="utf-8"
    )
    canonical_root = destination_root / "canonical"
    if canonical_root.exists():
        shutil.rmtree(canonical_root)
    shutil.copytree(
        repo_root / "configs/prompts",
        canonical_root,
    )


def release_prompt_snapshot_metadata() -> dict[str, Any]:
    return {
        "directory": "evaluation/prompts",
        "scope": "objective_qa_and_p3_gate_templates",
        "split_invariant": True,
        "templates": sorted(RELEASE_PROMPT_FILENAMES),
        "p3_gate_manifest": P3_GATE_PROMPT_MANIFEST_FILENAME,
        "canonical_registry": "evaluation/prompts/canonical/registry.yaml",
    }


def _p3_gate_prompt_manifest() -> dict[str, Any]:
    return {
        "schema_version": "usvqa.release_p3_gate_prompt_manifest.v1",
        "answer_format": "binary_gate_json_v1",
        "allowed_answers": ["No", "Yes"],
        "media_policy": "full_prefix",
        "profiles": [
            {
                "dataset_id": dataset_id,
                "event_type": event_type,
                "language": language,
                "template_id": template_id,
                "template_path": f"{template_id}.txt",
            }
            for dataset_id, event_type, language, template_id in P3_GATE_PROMPT_PROFILES
        ],
    }


def _release_prompt_readme() -> str:
    return """# Frozen Prompt Templates

This directory is a frozen release snapshot of the split-invariant UTEval 1.5
objective-QA and P3 event-gate prompt templates. The repository's `configs/prompts/`
tree is the authoring source of truth. Within this self-contained package,
`canonical/registry.yaml` records the snapshotted registry; the flat text files remain
compatibility snapshots.

## Objective-QA Templates

- `direct_en_v3.txt`: English Direct template.
- `conditioned_en_v3.txt`: shared English semantic-state template for Model-conditioned and
  Gold-conditioned runs.
- `direct_zh_v3.txt`: Chinese Direct template, semantically aligned with
  `direct_en_v3.txt`.
- `conditioned_zh_v3.txt`: shared Chinese semantic-state template for Model-conditioned and
  Gold-conditioned runs.

These are four files, but only two template types per language. Model-conditioned and
Gold-conditioned use identical prompt wording; the runner changes only the source of
`{prior_context}`.

## Three Reasoning Modes

- Direct: render the Direct template with no prior-stage state or prior-stage images.
- Model-conditioned: deterministically project the nearest completed stage's model
  answers into semantic states and carry that stage's actual image inputs.
- Gold-conditioned: use the same projection and media transport with the nearest
  completed stage's gold answers. This mode applies to P1-P3 only.

## Render A Prompt

1. Select the template by language and reasoning mode.
2. Replace `{question}` with the released question text.
3. Replace `{choices}` with displayed choice IDs and texts, preserving the exact
   post-permutation order shown to the model.
4. Replace `{media_context}` with a description of the media actually supplied under
   the P1-P4 visibility contract.
5. Replace `{prior_context}` with no prior-stage state for Direct, or render the one
   `semantic_stage_bundle.v1` named by `context_from` for a conditioned mode. Do not
   expose QA IDs or option letters in the rendered state block.

Do not read `gold/` while constructing Direct or model-conditioned inputs. A
gold-conditioned runner may read only completed earlier-stage gold answers named by
`context_from`; it must never expose the current answer or future-stage answers. P4
does not run Gold-conditioned.

## Four Protocols

- P1 supplies the complete native video and an explicit end-of-sequence signal.
- P2 supplies only the causal prefix through the query frame and hides future length.
- P3 asks a framewise event gate, then runs S1-S5 at the selected trigger frame.
- P4 supplies fixed causal history and evaluates W1 Whether, W2 When, and W3 What.

The four protocols change media visibility and execution timing. The same general
Direct/conditioned templates are reused across their objective questions.

## P3 Event-Gate Templates

Select the gate template with `p3_gate_manifest.json` using the protocol row's
`dataset_id`, `event_type`, and language. The five bilingual profiles are:

| Dataset / event | English | Chinese |
| --- | --- | --- |
| `maternal_fetal_iugc2024` / `standard_plane_onset` | `p3_gate_iugc_en_v2.txt` | `p3_gate_iugc_zh_v2.txt` |
| `brachial_plexus_us` / `nerve_target_high_mask_area_onset` | `p3_gate_brachial_en_v1.txt` | `p3_gate_brachial_zh_v1.txt` |
| `busv_breastvid` / `single_instance_high_bbox_area_onset` | `p3_gate_busv_single_en_v1.txt` | `p3_gate_busv_single_zh_v1.txt` |
| `busv_breastvid` / `multi_instance_first_confirmed_window` | `p3_gate_busv_multi_en_v1.txt` | `p3_gate_busv_multi_zh_v1.txt` |
| `thyroid_cine_clip` / `lesion_high_mask_area_onset` | `p3_gate_thyroid_en_v1.txt` | `p3_gate_thyroid_zh_v1.txt` |

For each `streaming_event` row in `protocols/p3.<language>.jsonl`:

1. Starting at `stream.start_frame`, submit the complete causal prefix through the
   current frame at `stream.frame_stride`; the last image is the current frame.
2. Do not expose a future frame, source duration, or end-of-stream signal.
3. Replace `{gate_question}` with `event_gate.question`.
4. Replace `{media_context}` with the following fixed language-specific text:
   - English: `Images are provided in chronological order; the last image is the current latest frame and all preceding images are previously visible history. The video is still in progress; no future frame or end-of-stream signal is provided.`
   - Chinese: `图像按时间先后顺序提供；最后一张是当前最新帧，其余是此前可见历史。视频仍在进行中，未提供任何未来帧或结束信号。`
5. Accept only `{"answer":"No"}` or `{"answer":"Yes"}` and stop at the first Yes
   or the released stream end.

## Scope And Exclusions

These templates cover objective `single_choice` and `numeric_interval` questions in
P1-P4, including the P3 S-chain after a trigger, plus every dataset-specific P3 event
gate present in this release. Legacy P1 S5 prompts, rubric-judge prompts, model chat
templates, decoding settings, and media preprocessing are intentionally not included.
"""
