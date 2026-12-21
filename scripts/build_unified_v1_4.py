#!/usr/bin/env python3
"""Build, audit, and freeze the unified bilingual Benchmark v1.4 release."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import uuid

from jsonschema import Draft202012Validator, FormatChecker


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from usvqa.qa.unified_v1_4 import (  # noqa: E402
    DATASETS,
    LANGUAGES,
    RELEASE_ROOT,
    RELEASE_VERSION,
    artifact_record,
    audit_asset_directories,
    audit_bilingual,
    audit_language,
    build_language,
    generated_media_fingerprint,
    release_fingerprint,
    render_jsonl,
    sha256_file,
)


P3_COMPONENT_FILES = (
    "p3_instances.en.jsonl",
    "p3_instances.zh.jsonl",
    "p3_qa.en.jsonl",
    "p3_qa.zh.jsonl",
)


def _atomic_write(path: Path, content: bytes, *, replace: bool) -> None:
    if path.exists() and not replace:
        raise FileExistsError(f"Refusing to replace existing unified artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_bytes(content)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _build_payloads(
    repo_root: Path, *, prune_assets: bool = False
) -> tuple[dict[Path, bytes], dict[str, object]]:
    root = repo_root.resolve()
    release_root = root / RELEASE_ROOT
    artifacts = {language: build_language(root, language) for language in LANGUAGES}
    language_reports = {
        language: audit_language(root, language, artifacts[language]) for language in LANGUAGES
    }
    bilingual_report = audit_bilingual(artifacts["en"], artifacts["zh"])
    asset_audit = audit_asset_directories(
        root, artifacts, prune_unreferenced=prune_assets
    )

    payloads: dict[Path, bytes] = {}
    for language in LANGUAGES:
        item = artifacts[language]
        payloads[release_root / f"qa.{language}.jsonl"] = render_jsonl(item.rows)
        for dataset in DATASETS:
            payloads[release_root / dataset / f"qa.{language}.jsonl"] = render_jsonl(
                item.rows_by_dataset[dataset]
            )

    output_records = [
        artifact_record(path, content, root)
        for path, content in sorted(payloads.items(), key=lambda item: item[0].as_posix())
    ]
    report: dict[str, object] = {
        "schema_version": "usvqa.benchmark_v1.4.unified_build_report.v1",
        "benchmark_version": RELEASE_VERSION,
        "scope": "P1_P2_P3_P4",
        "status": "passed",
        "self_contained": True,
        "composition": {
            "P1": "benchmark_v1.4_canonical_p3_interval_regenerated_20261017",
            "P2": "benchmark_v1.4_canonical_p3_interval_regenerated_20261017",
            "P3": "benchmark_v1.4_canonical_p3_interval_regenerated_20261017",
            "P4": "benchmark_v1.4_canonical_p3_interval_regenerated_20261017",
        },
        "language_reports": language_reports,
        "bilingual_audit": bilingual_report,
        "asset_directory_audit": asset_audit,
        "generated_media_inventory": generated_media_fingerprint(root, artifacts),
        "outputs": output_records,
    }
    report_bytes = (json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    payloads[release_root / "_build_artifacts" / "global" / "build_report.json"] = report_bytes
    return payloads, report


def _release_paths(repo_root: Path, payloads: dict[Path, bytes]) -> list[Path]:
    root = repo_root.resolve()
    release_root = root / RELEASE_ROOT
    paths = set(payloads)
    paths.add(release_root / "README.md")
    paths.add(root / "configs/benchmark.yaml")
    for name in (
        "p3_instance_schema_v1.json",
        "p3_optimized_trigger_policies.json",
        "qa_template_schema_v2.json",
        "release_manifest.schema.json",
        "trigger_policies_v2.json",
        "trigger_policy_schema_v2.json",
    ):
        paths.add(root / "configs/benchmark_v1.4" / name)
    paths.add(root / "configs/benchmark_v1.4/trigger_policies_v2.json")
    paths.add(release_root / "split_assignments.jsonl")
    paths.add(release_root / "split_statistics.json")
    for name in P3_COMPONENT_FILES:
        paths.add(release_root / name)
    for prefix in ("qa", "p1_p2_p4_qa", "p3_qa"):
        for language in LANGUAGES:
            paths.add(release_root / f"{prefix}.{language}.jsonl")
            for split in ("train", "test"):
                paths.add(release_root / f"{prefix}.{language}.{split}.jsonl")
    for dataset in DATASETS:
        dataset_root = release_root / dataset
        for name in (
            "qa.en.jsonl",
            "qa.zh.jsonl",
            "p3_instances.en.jsonl",
            "p3_instances.zh.jsonl",
            "p3_qa.en.jsonl",
            "p3_qa.zh.jsonl",
        ):
            path = dataset_root / name
            if path.is_file():
                paths.add(path)
        for prefix in ("qa", "p1_p2_p4_qa", "p3_qa"):
            for language in LANGUAGES:
                for suffix in ("", ".train", ".test"):
                    path = dataset_root / f"{prefix}.{language}{suffix}.jsonl"
                    if path.is_file():
                        paths.add(path)
    build_artifacts = release_root / "_build_artifacts"
    if build_artifacts.is_dir():
        paths.update(path for path in build_artifacts.rglob("*") if path.is_file())
    return sorted(paths, key=lambda path: path.as_posix())


def _build_manifest(repo_root: Path, payloads: dict[Path, bytes], report: dict[str, object]) -> dict[str, object]:
    root = repo_root.resolve()
    manifest: dict[str, object] = {
        "schema_version": "usvqa.benchmark_v1.4.release_manifest.v1",
        "release_id": "usvqa-benchmark-v1.4-unified-bilingual",
        "benchmark_version": RELEASE_VERSION,
        "release_status": "frozen",
        "frozen_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "release_fingerprint": "0" * 64,
        "languages": list(LANGUAGES),
        "protocols": ["P1", "P2", "P3", "P4"],
        "composition": report["composition"],
        "counts": {
            language: report["language_reports"][language]["counts_by_protocol"]  # type: ignore[index]
            for language in LANGUAGES
        },
        "artifacts": [
            {
                "path": path.relative_to(root).as_posix(),
                "byte_count": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for path in _release_paths(root, payloads)
        ],
        "audit_summary": {
            "build": report["status"],
            "bilingual": report["bilingual_audit"]["status"],  # type: ignore[index]
            "media": "passed",
            "p3_component": "passed",
            "asset_directories": "passed",
        },
        "generated_media_inventory": report["generated_media_inventory"],
    }
    manifest["release_fingerprint"] = release_fingerprint(manifest)
    _validate_manifest(root, manifest)
    return manifest


def _validate_manifest(repo_root: Path, manifest: dict[str, object]) -> None:
    schema_path = repo_root / "configs/benchmark_v1.4/release_manifest.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema, format_checker=FormatChecker())
    errors = sorted(validator.iter_errors(manifest), key=lambda error: list(error.absolute_path))
    if errors:
        details = "; ".join(
            f"{'.'.join(str(part) for part in error.absolute_path) or '<root>'}: {error.message}"
            for error in errors[:10]
        )
        raise ValueError(f"v1.4 release manifest schema failed: {details}")


def _check_manifest(repo_root: Path, report: dict[str, object]) -> dict[str, object]:
    root = repo_root.resolve()
    path = root / RELEASE_ROOT / "release_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    _validate_manifest(root, manifest)
    if manifest.get("release_status") != "frozen":
        raise ValueError("v1.4 release manifest is not frozen")
    if manifest.get("release_fingerprint") != release_fingerprint(manifest):
        raise ValueError("v1.4 release fingerprint mismatch")
    if manifest.get("composition") != report.get("composition"):
        raise ValueError("v1.4 release composition differs from current build")
    expected_counts = {
        language: report["language_reports"][language]["counts_by_protocol"]  # type: ignore[index]
        for language in LANGUAGES
    }
    if manifest.get("counts") != expected_counts:
        raise ValueError("v1.4 frozen counts differ from current build")
    if manifest.get("generated_media_inventory") != report.get("generated_media_inventory"):
        raise ValueError("v1.4 generated media inventory changed")
    for artifact in manifest.get("artifacts", []):
        artifact_path = root / artifact["path"]
        if not artifact_path.is_file():
            raise FileNotFoundError(f"Frozen artifact missing: {artifact['path']}")
        if artifact_path.stat().st_size != artifact["byte_count"]:
            raise ValueError(f"Frozen artifact byte count changed: {artifact['path']}")
        if sha256_file(artifact_path) != artifact["sha256"]:
            raise ValueError(f"Frozen artifact digest changed: {artifact['path']}")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--replace", action="store_true")
    parser.add_argument("--check", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if sum((args.write, args.check)) > 1:
        raise SystemExit("choose only one of --write or --check")
    if args.replace and not args.write:
        raise SystemExit("--replace requires --write")
    root = args.repo_root.resolve()
    raise SystemExit("Blocked: the 1.4 builder is retired; use the verified 1.5 builder when available.")
    payloads, report = _build_payloads(root, prune_assets=args.write)
    if args.check:
        mismatches = [
            path.relative_to(root).as_posix()
            for path, content in payloads.items()
            if not path.is_file() or path.read_bytes() != content
        ]
        if mismatches:
            raise ValueError(f"Published unified v1.4 artifacts differ: {mismatches[:10]}")
        manifest = _check_manifest(root, report)
        action = "match"
    elif args.write:
        for path, content in payloads.items():
            _atomic_write(path, content, replace=args.replace)
        manifest = _build_manifest(root, payloads, report)
        manifest_path = root / RELEASE_ROOT / "release_manifest.json"
        _atomic_write(
            manifest_path,
            (json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8"),
            replace=args.replace,
        )
        action = "written_and_frozen"
    else:
        manifest = None
        action = "dry_run_passed"
    print(
        json.dumps(
            {
                "artifacts": action,
                "status": report["status"],
                "counts": {
                    language: report["language_reports"][language]["counts_by_protocol"]  # type: ignore[index]
                    for language in LANGUAGES
                },
                "release_fingerprint": manifest.get("release_fingerprint") if manifest else None,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
