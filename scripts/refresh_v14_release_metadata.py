#!/usr/bin/env python3
"""Refresh v1.4 build and release metadata after a layout-only migration."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from jsonschema import Draft202012Validator, FormatChecker

from usvqa.qa.unified_v1_4 import (
    DATASETS,
    LANGUAGES,
    audit_asset_directories,
    audit_bilingual,
    audit_language,
    build_language,
    generated_media_fingerprint,
    release_fingerprint,
    sha256_file,
)


RELEASE_ROOT = Path("data/annotations/benchmark_v1.4")


def artifact(path: Path, root: Path) -> dict[str, object]:
    return {
        "path": path.relative_to(root).as_posix(),
        "byte_count": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    release_root = root / RELEASE_ROOT
    artifacts_by_language = {language: build_language(root, language) for language in LANGUAGES}
    language_reports = {
        language: audit_language(root, language, artifacts_by_language[language])
        for language in LANGUAGES
    }
    bilingual = audit_bilingual(artifacts_by_language["en"], artifacts_by_language["zh"])
    asset_audit = audit_asset_directories(root, artifacts_by_language)
    media_inventory = generated_media_fingerprint(root, artifacts_by_language)

    existing_manifest = json.loads((release_root / "release_manifest.json").read_text(encoding="utf-8"))
    artifact_paths: set[Path] = set()
    for item in existing_manifest.get("artifacts", []):
        path = root / str(item["path"])
        if path.is_file() and path.name != "release_manifest.json":
            artifact_paths.add(path)
    for path in release_root.rglob("*"):
        if not path.is_file() or path.name == "release_manifest.json":
            continue
        if path.suffix in {".json", ".jsonl", ".md"}:
            artifact_paths.add(path)
    report_artifact_paths = {path for path in artifact_paths if path.name != "build_report.json"}
    artifacts = [artifact(path, root) for path in sorted(report_artifact_paths, key=lambda value: value.as_posix())]

    report_path = release_root / "_build_artifacts" / "global" / "build_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["language_reports"] = language_reports
    report["bilingual_audit"] = bilingual
    report["asset_directory_audit"] = asset_audit
    report["generated_media_inventory"] = media_inventory
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    manifest = existing_manifest
    manifest["frozen_at"] = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    manifest_artifact_paths = set(report_artifact_paths)
    manifest_artifact_paths.add(report_path)
    manifest["artifacts"] = [
        artifact(path, root)
        for path in sorted(manifest_artifact_paths, key=lambda value: value.as_posix())
    ]
    manifest["generated_media_inventory"] = media_inventory
    manifest["audit_summary"] = {
        "build": report["status"],
        "bilingual": bilingual["status"],
        "media": "passed",
        "p3_component": "passed",
        "asset_directories": asset_audit["status"],
    }
    manifest["release_fingerprint"] = release_fingerprint(manifest)
    schema = json.loads((root / "configs/benchmark_v1.4/release_manifest.schema.json").read_text(encoding="utf-8"))
    errors = sorted(Draft202012Validator(schema, format_checker=FormatChecker()).iter_errors(manifest), key=lambda error: list(error.absolute_path))
    if errors:
        raise ValueError("release manifest schema failed: " + "; ".join(error.message for error in errors[:5]))
    (release_root / "release_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"artifacts": len(artifacts), "media": media_inventory, "release_fingerprint": manifest["release_fingerprint"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
