#!/usr/bin/env python3
"""Validate a self-contained UTEval 1.5 train or test release."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import sys
from pathlib import Path, PurePosixPath
from typing import Any, Iterable


SUPPORTED_LANGUAGES = ("en", "zh")
SCRIPT_PATH = Path(__file__).resolve()
REPO_ROOT = SCRIPT_PATH.parents[2]
DEFAULT_RELEASE_ROOT = (
    SCRIPT_PATH.parents[1]
    if SCRIPT_PATH.parent.name == "evaluation"
    else REPO_ROOT / "data/releases/uteval_v1.5_test_public"
)
FORBIDDEN_QUESTION_FIELDS = {
    "answer", "reference_answer", "answer_rule", "answer_policy_ref",
    "answer_evidence_ids", "observed_evidence_ids", "forecast_target_evidence_ids",
    "scoring_rubric", "gold_derivation", "runtime_gold_policy", "p4_selection",
    "trigger_event_id", "trigger_policy_id", "overlay_set_id", "source_split",
    "split_assignment_id", "source_media_path", "review_status",
    "publication_review_required", "per_item_review_required", "generation_status",
}
FORBIDDEN_STRUCTURED_TOKENS = (
    "Ultrasound video dataset", "data/raw/", "data/sources/", "_build_artifacts",
)
GENERAL_PROMPT_FILENAMES = {
    "direct_en_v3.txt", "conditioned_en_v3.txt",
    "direct_zh_v3.txt", "conditioned_zh_v3.txt",
}
P3_GATE_PROMPT_FILENAMES = {
    "p3_gate_iugc_en_v2.txt", "p3_gate_iugc_zh_v2.txt",
    "p3_gate_brachial_en_v1.txt", "p3_gate_brachial_zh_v1.txt",
    "p3_gate_busv_single_en_v1.txt", "p3_gate_busv_single_zh_v1.txt",
    "p3_gate_busv_multi_en_v1.txt", "p3_gate_busv_multi_zh_v1.txt",
    "p3_gate_thyroid_en_v1.txt", "p3_gate_thyroid_zh_v1.txt",
}
PROMPT_FILENAMES = {
    "README.md", "p3_gate_manifest.json",
    *GENERAL_PROMPT_FILENAMES, *P3_GATE_PROMPT_FILENAMES,
}
REQUIRED_FILES = {
    "README.md", "DATASET_CARD.md", "LICENSES.md", "CITATION.cff", "VERSION",
    "release.json", "SHA256SUMS", "gold/scoring_manifest.json",
    "evaluation/p3_runtime/manifest.json",
    "evaluation/p3_runtime/sources.en.jsonl",
    "evaluation/p3_runtime/asset_map.jsonl",
    "evaluation/p3_runtime/resource_map.jsonl",
    "gold/p3_events.jsonl", "manifests/samples.jsonl", "manifests/frames.jsonl",
    "manifests/videos.jsonl", "manifests/files.jsonl", "evaluation/score.py",
    "evaluation/validate_release.py", "evaluation/metric_config.json",
    "evaluation/prompts/canonical/registry.yaml",
    "manifests/source_qa_manifest.json", "manifests/split_manifest.json",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--release-root",
        type=Path,
        default=DEFAULT_RELEASE_ROOT,
        help="Release directory (default: the containing package when bundled).",
    )
    parser.add_argument("--verify-hashes", action="store_true")
    parser.add_argument(
        "--other-release-root",
        type=Path,
        help="Optional opposite split package for cross-release ID isolation checks.",
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON at {path}:{line_number}: {error}") from error
            if not isinstance(row, dict):
                raise ValueError(f"JSONL row is not an object: {path}:{line_number}")
            rows.append(row)
    return rows


def release_split(root: Path) -> str:
    manifest = root / "release.json"
    if manifest.is_file():
        value = json.loads(manifest.read_text(encoding="utf-8")).get("split", "test")
        if value in {"train", "test"}:
            return value
    return "test"


def _safe_file(root: Path, value: str) -> Path:
    relative = PurePosixPath(value)
    if relative.is_absolute() or ".." in relative.parts or "\\" in value:
        raise ValueError(f"Unsafe release-relative path: {value!r}")
    target = root.joinpath(*relative.parts)
    if not target.is_file() or target.is_symlink():
        raise FileNotFoundError(f"Missing or non-regular release file: {value}")
    return target


def _question_paths(row: dict[str, Any]) -> Iterable[str]:
    input_spec = row.get("input") or {}
    if input_spec.get("video_path"):
        yield str(input_spec["video_path"])
    for value in input_spec.get("frame_paths", []):
        yield str(value)
    if row.get("reference_asset"):
        yield str(row["reference_asset"])
    for value in (row.get("choice_assets") or {}).values():
        yield str(value)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _forbidden_gzip_token(path: Path) -> str | None:
    overlap = max(len(token) for token in FORBIDDEN_STRUCTURED_TOKENS) - 1
    carry = ""
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        while chunk := handle.read(1024 * 1024):
            text = carry + chunk
            token = next(
                (value for value in FORBIDDEN_STRUCTURED_TOKENS if value in text),
                None,
            )
            if token:
                return token
            carry = text[-overlap:]
    return None


def _validate_hashes(root: Path) -> int:
    entries: dict[str, str] = {}
    pattern = re.compile(r"^([0-9a-f]{64})  (.+)$")
    for line_number, line in enumerate((root / "SHA256SUMS").read_text(encoding="utf-8").splitlines(), 1):
        match = pattern.fullmatch(line)
        if not match:
            raise ValueError(f"Malformed SHA256SUMS line {line_number}")
        digest, relative = match.groups()
        if relative in entries:
            raise ValueError(f"Duplicate SHA256SUMS path: {relative}")
        entries[relative] = digest
    expected_paths = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and path.name not in {"SHA256SUMS", "release.json"}
    }
    if set(entries) != expected_paths:
        missing = sorted(expected_paths - set(entries))[:5]
        extra = sorted(set(entries) - expected_paths)[:5]
        raise ValueError(f"SHA256SUMS coverage mismatch; missing={missing}, extra={extra}")
    for relative, expected in entries.items():
        actual = _sha256(_safe_file(root, relative))
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch: {relative}")
    return len(entries)


def _validate_data_bundle(root: Path, bundle: dict[str, Any]) -> None:
    entries = bundle["members"]
    for entry in entries:
        relative = str(entry.get("path"))
        if _sha256(_safe_file(root, relative)) != entry.get("sha256"):
            raise ValueError(f"Data bundle hash mismatch: {relative}")
    payload = json.dumps(
        entries, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    if hashlib.sha256(payload).hexdigest() != bundle.get("digest"):
        raise ValueError("Data bundle digest is invalid")


def validate_release(root: Path, *, verify_hashes: bool = False) -> dict[str, Any]:
    root = root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    release = json.loads((root / "release.json").read_text(encoding="utf-8"))
    languages = tuple(release.get("languages", ()))
    if languages not in {("en",), ("en", "zh")}:
        raise ValueError(f"Unsupported release languages: {languages}")
    general_prompt_filenames = {
        name for name in GENERAL_PROMPT_FILENAMES
        if "_zh_" not in name or "zh" in languages
    }
    p3_gate_prompt_filenames = {
        name for name in P3_GATE_PROMPT_FILENAMES
        if "_zh_" not in name or "zh" in languages
    }
    prompt_filenames = {
        "README.md", "p3_gate_manifest.json",
        *general_prompt_filenames, *p3_gate_prompt_filenames,
    }
    symlinks = [path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_symlink()]
    if symlinks:
        raise ValueError(f"Release contains symlinks: {symlinks[:5]}")
    for relative in REQUIRED_FILES:
        _safe_file(root, relative)
    prompt_root = root / "evaluation/prompts"
    actual_prompt_files = {path.name for path in prompt_root.iterdir() if path.is_file()}
    if actual_prompt_files != prompt_filenames:
        raise ValueError("Prompt directory contains missing or unexpected files")
    for template_name in sorted(general_prompt_filenames):
        path = _safe_file(root, f"evaluation/prompts/{template_name}")
        text = path.read_text(encoding="utf-8")
        required_placeholders = {"{question}", "{choices}", "{media_context}", "{prior_context}"}
        missing = sorted(value for value in required_placeholders if value not in text)
        if missing:
            raise ValueError(f"Prompt template {template_name} is missing {missing}")
    for template_name in sorted(p3_gate_prompt_filenames):
        path = _safe_file(root, f"evaluation/prompts/{template_name}")
        text = path.read_text(encoding="utf-8")
        required_placeholders = {"{gate_question}", "{media_context}"}
        missing = sorted(value for value in required_placeholders if value not in text)
        if missing:
            raise ValueError(f"P3 gate prompt {template_name} is missing {missing}")
    gate_manifest = json.loads(
        (prompt_root / "p3_gate_manifest.json").read_text(encoding="utf-8")
    )
    if (
        gate_manifest.get("answer_format") != "binary_gate_json_v1"
        or gate_manifest.get("allowed_answers") != ["No", "Yes"]
        or gate_manifest.get("media_policy") != "full_prefix"
    ):
        raise ValueError("P3 gate prompt manifest has an invalid runtime contract")
    gate_profiles = gate_manifest.get("profiles")
    if not isinstance(gate_profiles, list) or len(gate_profiles) != 5 * len(languages):
        raise ValueError("P3 gate prompt manifest profile count differs from languages")
    gate_profile_map: dict[tuple[str, str, str], str] = {}
    for profile in gate_profiles:
        key = (
            str(profile.get("dataset_id")),
            str(profile.get("event_type")),
            str(profile.get("language")),
        )
        template_path = str(profile.get("template_path"))
        if key in gate_profile_map or template_path not in p3_gate_prompt_filenames:
            raise ValueError("P3 gate prompt manifest has a duplicate or invalid profile")
        if profile.get("template_id") != template_path.removesuffix(".txt"):
            raise ValueError("P3 gate prompt template ID/path mismatch")
        gate_profile_map[key] = template_path
    split = release_split(root)
    for language in languages:
        _safe_file(root, f"questions/{split}.{language}.jsonl")
        _safe_file(root, f"gold/answers.{language}.jsonl")
        _safe_file(root, f"gold/p3_runtime_answers.{language}.jsonl")
        _safe_file(root, f"protocols/p3.{language}.jsonl")

    questions = {language: read_jsonl(root / f"questions/{split}.{language}.jsonl") for language in languages}
    answers = {language: read_jsonl(root / f"gold/answers.{language}.jsonl") for language in languages}
    for language in languages:
        question_ids = [str(row.get("qa_id")) for row in questions[language]]
        answer_ids = [str(row.get("qa_id")) for row in answers[language]]
        if question_ids != answer_ids or len(question_ids) != len(set(question_ids)):
            raise ValueError(f"Question/gold join is not one-to-one for {language}")
        for row in questions[language]:
            leaked = FORBIDDEN_QUESTION_FIELDS & row.keys()
            if leaked:
                raise ValueError(f"Gold fields in question {row.get('qa_id')}: {sorted(leaked)}")
            if row.get("split") != split:
                raise ValueError(f"Non-{split} question: {row.get('qa_id')}")
            for value in _question_paths(row):
                _safe_file(root, value)
    if "zh" in languages and [row["qa_id"] for row in questions["en"]] != [row["qa_id"] for row in questions["zh"]]:
        raise ValueError("Bilingual question IDs/order differ")

    samples = read_jsonl(root / "manifests/samples.jsonl")
    frames = read_jsonl(root / "manifests/frames.jsonl")
    videos = read_jsonl(root / "manifests/videos.jsonl")
    sample_ids = {str(row["sample_id"]) for row in samples}
    if len(sample_ids) != len(samples):
        raise ValueError("Duplicate sample IDs")
    for row in frames + videos:
        if str(row.get("sample_id")) not in sample_ids:
            raise ValueError(f"Manifest references unknown sample: {row.get('sample_id')}")
        path = _safe_file(root, str(row["path"]))
        if path.stat().st_size != int(row["byte_count"]):
            raise ValueError(f"Byte count mismatch: {row['path']}")

    protocols = {language: read_jsonl(root / f"protocols/p3.{language}.jsonl") for language in languages}
    events = read_jsonl(root / "gold/p3_events.jsonl")
    event_ids = [str(row["p3_id"]) for row in events]
    for language in languages:
        if [str(row["p3_id"]) for row in protocols[language]] != event_ids:
            raise ValueError(f"P3 protocol/gold IDs differ for {language}")
        for row in protocols[language]:
            tracks = row.get("execution_tracks") or {}
            if set(tracks) != {"model_triggered"}:
                raise ValueError("P3 release must contain only model_triggered execution")
            model_track = tracks["model_triggered"]
            if (
                model_track.get("run_s_chain") is not True
                or model_track.get("query_frame_source") != "first_model_positive_frame"
            ):
                raise ValueError("P3 dynamic first-Yes S-chain contract is invalid")
            if row.get("trigger_policy_type") != "streaming_event":
                continue
            key = (str(row["dataset_id"]), str(row["event_type"]), language)
            if key not in gate_profile_map:
                raise ValueError(f"P3 streaming protocol has no released gate prompt: {key}")
        runtime = read_jsonl(root / f"gold/p3_runtime_answers.{language}.jsonl")
        for row in runtime:
            if str(row.get("p3_id")) not in set(event_ids):
                raise ValueError(f"Runtime answer references unknown P3: {row.get('p3_id')}")
            if row.get("coverage") != "frozen_formal_query" or row.get("frame_start") != row.get("frame_end"):
                raise ValueError("Runtime answers must declare frozen formal-query coverage")

    runtime_root = root / "evaluation/p3_runtime"
    runtime_manifest = json.loads(
        (runtime_root / "manifest.json").read_text(encoding="utf-8")
    )
    runtime_sources = read_jsonl(runtime_root / "sources.en.jsonl")
    asset_rows = read_jsonl(runtime_root / "asset_map.jsonl")
    resource_rows = read_jsonl(runtime_root / "resource_map.jsonl")
    if runtime_manifest.get("materialization_policy") != "first_valid_yes_full_prefix_v1":
        raise ValueError("P3 runtime materialization policy is not frozen")
    if [row.get("p3_id") for row in runtime_sources] != event_ids:
        raise ValueError("P3 runtime source IDs differ from protocol IDs")
    expected_runtime_counts = {
        "source_count": len(runtime_sources),
        "frame_mapping_count": sum(row.get("role") == "frame" for row in asset_rows),
        "mask_mapping_count": sum(row.get("role") == "mask" for row in asset_rows),
        "unique_mask_count": len({
            str(row.get("release_path"))
            for row in asset_rows
            if row.get("role") == "mask"
        }),
        "resource_count": len(resource_rows),
    }
    for key, expected in expected_runtime_counts.items():
        if runtime_manifest.get(key) != expected:
            raise ValueError(f"P3 runtime {key} mismatch")
    resource_roles = [str(row.get("role")) for row in resource_rows]
    if len(resource_roles) != len(set(resource_roles)):
        raise ValueError("P3 runtime resource roles are not unique")
    for row in asset_rows:
        _safe_file(root, str(row.get("release_path")))
        workspace_path = str(row.get("workspace_path"))
        relative = PurePosixPath(workspace_path)
        if relative.is_absolute() or ".." in relative.parts or "\\" in workspace_path:
            raise ValueError(f"Unsafe P3 workspace path: {workspace_path!r}")
    for row in resource_rows:
        path = _safe_file(root, str(row.get("release_path")))
        token = _forbidden_gzip_token(path)
        if token:
            raise ValueError(
                f"Internal source token {token!r} leaked into compressed P3 resource "
                f"{path.relative_to(root)}"
            )

    if release.get("benchmark_version") != "1.5":
        raise ValueError("Release is not UTEval 1.5")
    if release.get("release_status") not in {"release_candidate", "final"}:
        raise ValueError("Release status is neither release_candidate nor final")
    if release.get("split") != split:
        raise ValueError("release.json split does not match the payload")
    if release.get("capabilities", {}).get("p3_frozen_formal_s_chain_scoring") is not True:
        raise ValueError("Release does not freeze formal P3 S-chain scoring")
    if release.get("release_status") == "final":
        if release.get("formal_release_blockers") != []:
            raise ValueError("Final release still declares formal blockers")
        if release.get("license_status") != "redistribution_approved":
            raise ValueError("Final release lacks redistribution approval")
        if release.get("source_release_eligible") is not True:
            raise ValueError("Final release source is not release eligible")
        if release.get("source_release_issued") is not True:
            raise ValueError("Final release source is not issued")
    bundle = release.get("data_bundle")
    if not isinstance(bundle, dict) or bundle.get("algorithm") != "sha256-jcs-v1":
        raise ValueError("Release data bundle is missing or invalid")
    members = bundle.get("members")
    if not isinstance(members, list):
        raise ValueError("Release data bundle member list is invalid")
    bundle_paths = [str(row.get("path")) for row in members]
    expected_bundle_paths = sorted(
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and path.name != "release.json"
    )
    if bundle_paths != expected_bundle_paths:
        raise ValueError("Release data bundle does not cover the complete payload")
    if release.get("data_release_digest") != bundle.get("digest"):
        raise ValueError("Release data digest does not match its bundle")
    counts = release.get("counts") or {}
    expected_counts = {
        "questions": {language: len(questions[language]) for language in languages},
        "samples": len(samples),
        "p3_instances": len(events),
    }
    for key, expected in expected_counts.items():
        if counts.get(key) != expected:
            raise ValueError(f"release.json count mismatch for {key}: {counts.get(key)} != {expected}")

    structured_suffixes = {".json", ".jsonl"}
    for path in root.rglob("*"):
        if path.is_file() and path.suffix in structured_suffixes:
            text = path.read_text(encoding="utf-8")
            token = next((value for value in FORBIDDEN_STRUCTURED_TOKENS if value in text), None)
            if token:
                raise ValueError(f"Internal source token {token!r} leaked into {path.relative_to(root)}")

    inventory = read_jsonl(root / "manifests/files.jsonl")
    inventory_paths = {str(row["relative_path"]) for row in inventory}
    expected_inventory = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and path.relative_to(root).as_posix() not in {
            "release.json", "SHA256SUMS", "manifests/files.jsonl"
        }
    }
    if inventory_paths != expected_inventory:
        raise ValueError("manifests/files.jsonl coverage differs from release contents")

    hash_count = _validate_hashes(root) if verify_hashes else None
    if verify_hashes:
        _validate_data_bundle(root, bundle)
    return {
        "status": "passed",
        "release_root": str(root),
        "questions": {language: len(questions[language]) for language in languages},
        "samples": len(samples),
        "frames": len(frames),
        "videos": len(videos),
        "p3_instances": len(events),
        "inventory_files": len(inventory),
        "verified_hashes": hash_count,
    }


def validate_cross_release(root: Path, other_root: Path) -> dict[str, Any]:
    roots = [root.resolve(), other_root.resolve()]
    manifests = [
        json.loads((value / "release.json").read_text(encoding="utf-8"))
        for value in roots
    ]
    if {manifest.get("split") for manifest in manifests} != {"train", "test"}:
        raise ValueError("Cross-release audit requires one train and one test package")
    if manifests[0].get("selection_digest") != manifests[1].get("selection_digest"):
        raise ValueError("Train/test releases do not use the same split manifest")

    def identifiers(release_root: Path, manifest: dict[str, Any]) -> dict[str, set[str]]:
        split = str(manifest["split"])
        return {
            "sample_id": {
                str(row["sample_id"])
                for row in read_jsonl(release_root / "manifests/samples.jsonl")
            },
            "qa_id": {
                str(row["qa_id"])
                for row in read_jsonl(release_root / f"questions/{split}.en.jsonl")
            },
            "p3_id": {
                str(row["p3_id"])
                for row in read_jsonl(release_root / "protocols/p3.en.jsonl")
            },
        }

    left = identifiers(roots[0], manifests[0])
    right = identifiers(roots[1], manifests[1])
    overlaps = {name: sorted(left[name] & right[name]) for name in left}
    nonempty = {name: values[:5] for name, values in overlaps.items() if values}
    if nonempty:
        raise ValueError(f"Train/test public ID collision: {nonempty}")
    return {
        "status": "passed",
        "splits": sorted(str(manifest["split"]) for manifest in manifests),
        "sample_id_overlap": 0,
        "qa_id_overlap": 0,
        "p3_id_overlap": 0,
    }


def main() -> int:
    args = parse_args()
    report = validate_release(args.release_root, verify_hashes=args.verify_hashes)
    if args.other_release_root is not None:
        report["cross_release"] = validate_cross_release(
            args.release_root, args.other_release_root
        )
    print(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2) from error
