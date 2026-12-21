"""Deterministic merge, audit, and freeze helpers for unified Benchmark v1.4."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Iterable

from usvqa.qa.jsonl import read_jsonl
from usvqa.qa.p3_optimized_build import DATASETS as P3_DATASETS
from usvqa.qa.semantic_state import validate_state_projection


RELEASE_VERSION = "1.4"
RELEASE_ROOT = Path("data/annotations/benchmark_v1.4")
BUILD_ARTIFACTS_ROOT = RELEASE_ROOT / "_build_artifacts"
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
P124_PROTOCOLS = {"P1", "P2", "P4"}
LANGUAGES = ("en", "zh")
_PROTOCOL_ORDER = {protocol: index for index, protocol in enumerate(PROTOCOLS, 1)}
_SECONDS_EN = re.compile(r"\bseconds?\b", flags=re.IGNORECASE)
_MEDIA_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".mha", ".mhd", ".mp4", ".nii", ".png", ".tif", ".tiff"}


@dataclass(frozen=True)
class LanguageArtifacts:
    rows_by_dataset: dict[str, list[dict[str, Any]]]
    source_records: list[dict[str, Any]]

    @property
    def rows(self) -> list[dict[str, Any]]:
        return [row for dataset in DATASETS for row in self.rows_by_dataset[dataset]]


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def render_jsonl(rows: Iterable[dict[str, Any]]) -> bytes:
    return b"".join(
        (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        for row in rows
    )


def _stage(row: dict[str, Any]) -> str:
    return str((row.get("cot") or {}).get("stage") or row.get("skill") or row.get("forecast_step") or "")


def _sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    query = row.get("query") or {}
    frame = query.get("frame")
    frame_key = (0, float(frame)) if isinstance(frame, (int, float)) else (1, str(frame or ""))
    return (
        str(row.get("video_id", "")),
        _PROTOCOL_ORDER.get(str(row.get("protocol")), 99),
        frame_key,
        str(row.get("chain_id", "")),
        int(row.get("step", 0)),
        _stage(row),
        str(row.get("qa_id", "")),
    )


def _source_record(path: Path, repo_root: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    selected = render_jsonl(rows)
    return {
        "path": path.relative_to(repo_root).as_posix(),
        "file_sha256": sha256_file(path),
        "selected_rows": len(rows),
        "selected_rows_sha256": sha256_bytes(selected),
    }


def _merge_derived_metadata(
    canonical_rows: list[dict[str, Any]], merged_rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Keep canonical QA content while carrying forward derived split metadata."""
    merged_by_id = {str(row.get("qa_id")): row for row in merged_rows}
    result: list[dict[str, Any]] = []
    for canonical in canonical_rows:
        output = dict(canonical)
        derived = merged_by_id[str(canonical.get("qa_id"))]
        for key in (
            "dataset_id",
            "split",
            "data_split",
            "source_split",
            "split_assignment_id",
        ):
            if key in derived:
                output[key] = derived[key]
        runtime = dict(output.get("runtime_input") or {})
        derived_runtime = derived.get("runtime_input") or {}
        for key in ("frame_manifest", "frame_dir", "source_media_path", "media_type"):
            if key in derived_runtime:
                runtime.setdefault(key, derived_runtime[key])
        if runtime:
            output["runtime_input"] = runtime
        result.append(output)
    return result


def build_language(repo_root: Path, language: str) -> LanguageArtifacts:
    if language not in LANGUAGES:
        raise ValueError(f"unsupported language: {language}")
    root = repo_root.resolve()
    rows_by_dataset: dict[str, list[dict[str, Any]]] = {}
    source_records: list[dict[str, Any]] = []
    for dataset in DATASETS:
        p124_path = root / RELEASE_ROOT / dataset / f"p1_p2_p4_qa.{language}.jsonl"
        p124_rows = read_jsonl(p124_path)
        if any(row.get("protocol") not in P124_PROTOCOLS for row in p124_rows):
            raise ValueError(f"non-P1/P2/P4 row found in {p124_path}")
        source_records.append(_source_record(p124_path, root, p124_rows))

        p3_rows: list[dict[str, Any]] = []
        if dataset in P3_DATASETS:
            p3_path = root / RELEASE_ROOT / dataset / f"p3_qa.{language}.jsonl"
            p3_rows = read_jsonl(p3_path)
            source_records.append(_source_record(p3_path, root, p3_rows))

        rows = p124_rows + p3_rows
        rows.sort(key=_sort_key)
        # The train/test builder enriches the unified compatibility shard with
        # split assignment and runtime media fields. Preserve that derived
        # representation when it contains exactly the same QA IDs; otherwise
        # fall back to the protocol-source merge above.
        merged_path = root / RELEASE_ROOT / dataset / f"qa.{language}.jsonl"
        if merged_path.is_file():
            merged_rows = read_jsonl(merged_path)
            if {str(row.get("qa_id")) for row in merged_rows} == {str(row.get("qa_id")) for row in rows}:
                rows = _merge_derived_metadata(rows, merged_rows)
        rows_by_dataset[dataset] = rows
    return LanguageArtifacts(rows_by_dataset=rows_by_dataset, source_records=source_records)


def _require_text(row: dict[str, Any], field: str, errors: list[str]) -> str:
    value = row.get(field)
    if not isinstance(value, str) or not value.strip():
        errors.append(f"{row.get('qa_id')}: {field} must be non-empty text")
        return ""
    return value


def _iter_media_paths(row: dict[str, Any]) -> Iterable[str]:
    reference = row.get("reference_asset")
    if isinstance(reference, str):
        yield reference
    choices = row.get("choice_assets") or {}
    if isinstance(choices, dict):
        yield from (value for value in choices.values() if isinstance(value, str))
    runtime = row.get("runtime_input") or {}
    manifest = runtime.get("frame_manifest")
    if isinstance(manifest, str):
        yield manifest
    for field in ("designated_frames", "sampled_frames"):
        for item in runtime.get(field) or []:
            if isinstance(item, dict) and isinstance(item.get("path"), str):
                yield item["path"]


def _audit_row(dataset: str, row: dict[str, Any], errors: list[str]) -> None:
    qa_id = _require_text(row, "qa_id", errors)
    video_id = _require_text(row, "video_id", errors)
    _require_text(row, "template_id", errors)
    question = _require_text(row, "question", errors)
    protocol = row.get("protocol")
    if protocol not in PROTOCOLS:
        errors.append(f"{qa_id}: invalid protocol {protocol!r}")
    if qa_id and not qa_id.startswith(f"{dataset}__"):
        errors.append(f"{qa_id}: QA ID does not match dataset {dataset}")
    if video_id and not video_id.startswith(f"{dataset}__"):
        errors.append(f"{qa_id}: video ID does not match dataset {dataset}")
    if row.get("dataset") not in (None, dataset):
        errors.append(f"{qa_id}: declared dataset differs from shard")
    if not isinstance(row.get("depends_on"), list) or not isinstance(row.get("context_from"), list):
        errors.append(f"{qa_id}: dependency fields must be arrays")
    try:
        validate_state_projection(row)
    except ValueError as error:
        errors.append(f"{qa_id}: {error}")

    response_type = row.get("response_type")
    choices = row.get("choices")
    answer = row.get("answer")
    if response_type in {"single_choice", "numeric_interval"}:
        if not isinstance(choices, dict) or len(choices) < 2:
            errors.append(f"{qa_id}: {response_type} requires at least two choices")
        elif answer not in choices:
            errors.append(f"{qa_id}: answer is not a choice key")
    elif response_type == "free_text":
        if choices not in (None, {}):
            errors.append(f"{qa_id}: free_text must not expose choices")
        reference_answer = row.get("reference_answer")
        if not isinstance(reference_answer, str) or not reference_answer.strip():
            errors.append(f"{qa_id}: free_text requires reference_answer")
        if not isinstance(row.get("scoring_rubric"), dict):
            errors.append(f"{qa_id}: free_text requires scoring_rubric")
    else:
        errors.append(f"{qa_id}: unsupported response_type {response_type!r}")

    choice_assets = row.get("choice_assets")
    if choice_assets is not None:
        if not isinstance(choice_assets, dict) or len(choice_assets) != 2:
            errors.append(f"{qa_id}: image-option question must have exactly two assets")
        elif set(choice_assets) != {"A", "B"}:
            errors.append(f"{qa_id}: image-option keys must be exactly A and B")
        elif isinstance(choices, dict) and set(choice_assets) != set(choices):
            errors.append(f"{qa_id}: image option keys differ from text choice keys")

    if protocol == "P1" and _stage(row) == "S5":
        errors.append(f"{qa_id}: P1 S5 has been removed; P1 must end at S4")
    if protocol == "P2":
        visible_text = "\n".join([question, *(choices or {}).values()]) if isinstance(choices, dict) else question
        if "checkpoint" in visible_text.lower():
            errors.append(f"{qa_id}: model-visible P2 text contains checkpoint")
    if protocol == "P4":
        visible_text = "\n".join([question, *(choices or {}).values()]) if isinstance(choices, dict) else question
        if "秒" in visible_text or _SECONDS_EN.search(visible_text):
            errors.append(f"{qa_id}: model-visible P4 text contains seconds")
        query = row.get("query") or {}
        history_count = query.get("history_frame_count")
        forecast_count = query.get("forecast_frame_count")
        sampled_frames = query.get("sampled_frame_indices")
        if not isinstance(history_count, int) or history_count < 1:
            errors.append(f"{qa_id}: P4 history_frame_count must be positive")
        if not isinstance(forecast_count, int) or forecast_count < 1:
            errors.append(f"{qa_id}: P4 forecast_frame_count must be positive")
        if isinstance(sampled_frames, list) and len(sampled_frames) != history_count:
            errors.append(f"{qa_id}: P4 sampled history does not match declared frame count")
        if query.get("time_metadata_visible_to_model") is not False:
            errors.append(f"{qa_id}: P4 time metadata must be hidden")
    template_id = str(row.get("template_id", "")).lower()
    is_spatial_question = any(
        marker in template_id for marker in ("location", "position", "quadrant", "relation")
    )
    if is_spatial_question and ("截至当前帧" in question or "up to the current frame" in question.lower()):
        errors.append(f"{qa_id}: spatial wording still describes the full visible prefix")
    if row.get("template_id") == "multi_p2_s4_relation":
        expected = "位置偏右的目标" if "当前帧" in question else "rightward target"
        if expected not in question:
            errors.append(f"{qa_id}: multi_p2_s4_relation wording is not current-frame/rightward-target based")

    if protocol == "P3":
        query = row.get("query") or {}
        visible_end = query.get("visible_frame_end", query.get("frame"))
        runtime = row.get("runtime_input") or {}
        runtime_end = runtime.get("visible_frame_end", visible_end)
        if isinstance(visible_end, int) and isinstance(runtime_end, int) and runtime_end > visible_end:
            errors.append(f"{qa_id}: P3 runtime exposes frames after query visibility")
        for item in runtime.get("designated_frames") or []:
            frame = item.get("frame_index") if isinstance(item, dict) else None
            if isinstance(frame, int) and isinstance(visible_end, int) and frame > visible_end:
                errors.append(f"{qa_id}: P3 designated frame exceeds visible prefix")

    serialized = json.dumps(row, ensure_ascii=False)
    if "benchmark_v1.2" in serialized:
        errors.append(f"{qa_id}: v1.4 row retains a benchmark_v1.2 reference")


def audit_language(repo_root: Path, language: str, artifacts: LanguageArtifacts) -> dict[str, Any]:
    errors: list[str] = []
    rows = artifacts.rows
    seen: set[str] = set()
    dependencies: list[tuple[str, str]] = []
    media_paths: set[str] = set()
    for dataset in DATASETS:
        for row in artifacts.rows_by_dataset[dataset]:
            _audit_row(dataset, row, errors)
            qa_id = str(row.get("qa_id"))
            if qa_id in seen:
                errors.append(f"duplicate qa_id: {qa_id}")
            seen.add(qa_id)
            for field in ("depends_on", "context_from"):
                dependencies.extend((qa_id, str(target)) for target in row.get(field) or [])
            media_paths.update(_iter_media_paths(row))
    for qa_id, target in dependencies:
        if target not in seen:
            errors.append(f"{qa_id}: missing dependency {target}")

    root = repo_root.resolve()
    missing_media = [path for path in sorted(media_paths) if not (root / path).is_file()]
    errors.extend(f"missing media: {path}" for path in missing_media[:100])
    if errors:
        raise ValueError("Unified v1.4 audit failed: " + "; ".join(errors[:30]))

    return {
        "status": "passed",
        "qa_count": len(rows),
        "unique_qa_ids": len(seen),
        "unique_videos": len({str(row["video_id"]) for row in rows}),
        "counts_by_dataset": {dataset: len(artifacts.rows_by_dataset[dataset]) for dataset in DATASETS},
        "counts_by_protocol": dict(sorted(Counter(str(row["protocol"]) for row in rows).items())),
        "counts_by_response_type": dict(sorted(Counter(str(row["response_type"]) for row in rows).items())),
        "media_paths_checked": len(media_paths),
        "missing_media": 0,
        "source_records": artifacts.source_records,
    }


def audit_bilingual(english: LanguageArtifacts, chinese: LanguageArtifacts) -> dict[str, Any]:
    en = {str(row["qa_id"]): row for row in english.rows}
    zh = {str(row["qa_id"]): row for row in chinese.rows}
    errors: list[str] = []
    if set(en) != set(zh):
        errors.append(f"QA ID sets differ: en_only={len(set(en) - set(zh))}, zh_only={len(set(zh) - set(en))}")
    invariant_fields = ("video_id", "template_id", "protocol", "chain_id", "step", "response_type")
    for qa_id in sorted(set(en) & set(zh)):
        for field in invariant_fields:
            if en[qa_id].get(field) != zh[qa_id].get(field):
                errors.append(f"{qa_id}: bilingual {field} differs")
        if list((en[qa_id].get("choices") or {}).keys()) != list((zh[qa_id].get("choices") or {}).keys()):
            errors.append(f"{qa_id}: bilingual choice keys differ")
        if en[qa_id].get("response_type") != "free_text" and en[qa_id].get("answer") != zh[qa_id].get("answer"):
            errors.append(f"{qa_id}: bilingual objective answer differs")
    if errors:
        raise ValueError("Unified v1.4 bilingual audit failed: " + "; ".join(errors[:30]))
    return {"status": "passed", "paired_qa_count": len(en), "invariant_fields_checked": list(invariant_fields)}


def generated_media_fingerprint(repo_root: Path, artifacts: dict[str, LanguageArtifacts]) -> dict[str, Any]:
    root = repo_root.resolve()
    paths = {
        path
        for language_artifacts in artifacts.values()
        for row in language_artifacts.rows
        for path in _iter_media_paths(row)
        if path.startswith("data/annotations/") and Path(path).suffix.lower() in _MEDIA_SUFFIXES
    }
    digest = hashlib.sha256()
    byte_count = 0
    for relative in sorted(paths):
        path = root / relative
        size = path.stat().st_size
        file_digest = sha256_file(path)
        byte_count += size
        digest.update(f"{relative}\t{size}\t{file_digest}\n".encode("utf-8"))
    return {
        "policy": "sorted_relative_path_tab_byte_count_tab_sha256_lf",
        "file_count": len(paths),
        "byte_count": byte_count,
        "sha256": digest.hexdigest(),
    }


def audit_asset_directories(
    repo_root: Path,
    artifacts: dict[str, LanguageArtifacts],
    *,
    prune_unreferenced: bool = False,
) -> dict[str, Any]:
    root = repo_root.resolve()
    referenced = {
        path
        for language_artifacts in artifacts.values()
        for row in language_artifacts.rows
        for path in (row.get("choice_assets") or {}).values()
        if isinstance(path, str) and "/assets/" in path
    }
    materialized_paths = {
        path.relative_to(root).as_posix(): path
        for dataset in DATASETS
        for path in (root / RELEASE_ROOT / dataset / "assets").rglob("*")
        if path.is_file()
    }
    materialized = set(materialized_paths)
    missing = sorted(referenced - materialized)
    unreferenced = sorted(materialized - referenced)
    if prune_unreferenced:
        for relative in unreferenced:
            materialized_paths[relative].unlink()
        for dataset in DATASETS:
            asset_root = root / RELEASE_ROOT / dataset / "assets"
            for directory in sorted(
                (path for path in asset_root.rglob("*") if path.is_dir()),
                key=lambda path: len(path.parts),
                reverse=True,
            ):
                try:
                    directory.rmdir()
                except OSError:
                    pass
        materialized -= set(unreferenced)
        unreferenced = []
    if missing or unreferenced:
        raise ValueError(
            "Release asset directory audit failed: "
            f"missing={missing[:5]}, unreferenced={unreferenced[:5]}"
        )
    return {
        "status": "passed",
        "referenced_file_count": len(referenced),
        "materialized_file_count": len(materialized),
        "unreferenced_file_count": 0,
    }


def artifact_record(path: Path, content: bytes, repo_root: Path) -> dict[str, Any]:
    return {
        "path": path.relative_to(repo_root).as_posix(),
        "byte_count": len(content),
        "sha256": sha256_bytes(content),
    }


def release_fingerprint(manifest: dict[str, Any]) -> str:
    payload = {key: value for key, value in manifest.items() if key not in {"frozen_at", "release_fingerprint"}}
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256_bytes(encoded)
