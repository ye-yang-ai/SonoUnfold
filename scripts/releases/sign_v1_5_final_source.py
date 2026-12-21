#!/usr/bin/env python3
"""Finalize canonical prompts and authorize the frozen QA source for release."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
QA_MANIFEST = REPO_ROOT / "data/annotations/benchmark_v1.5/qa_manifest.json"
GOVERNANCE = REPO_ROOT / "configs/release/redistribution_approval.v1.5.json"
PROMPT_REGISTRY = REPO_ROOT / "configs/prompts/registry.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Write the signed source state; otherwise perform a read-only audit.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    governance = _read_json(GOVERNANCE)
    if governance.get("status") != "approved":
        raise ValueError("Redistribution approval is not recorded")
    manifest = _read_json(QA_MANIFEST)
    if manifest.get("qa_content_frozen") is not True:
        raise ValueError("QA content is not frozen")
    _verify_qa_artifacts(manifest)

    registry = _read_yaml(PROMPT_REGISTRY)
    entries = registry.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Canonical prompt registry is empty")
    prompt_documents: dict[Path, dict[str, Any]] = {}
    for entry in entries:
        if not isinstance(entry, dict) or "config_path" not in entry:
            raise ValueError("Canonical prompt registry entry is invalid")
        entry["status"] = "final"
        path = REPO_ROOT / str(entry["config_path"])
        document = _read_yaml(path)
        if "status" in document:
            document["status"] = "final"
        prompt_documents[path] = document
    for path in sorted((REPO_ROOT / "configs/prompts/qa").rglob("manifest.yaml")):
        document = _read_yaml(path)
        document["status"] = "final"
        document["blocked_by"] = []
        prompt_documents[path] = document

    issued_at = _now()
    manifest.update(
        status="qa_final_release_issued",
        release_eligible=True,
        release_issued=True,
        release_authorization={
            "status": "approved",
            "governance_path": GOVERNANCE.relative_to(REPO_ROOT).as_posix(),
            "issued_at": issued_at,
        },
    )
    print(f"qa_artifacts_verified={len(manifest['artifacts'])}")
    print(f"prompt_registry_entries={len(entries)}")
    print(f"prompt_documents={len(prompt_documents)}")
    print(f"execute={args.execute}")
    if not args.execute:
        return 0

    _write_yaml(PROMPT_REGISTRY, registry)
    for path, document in prompt_documents.items():
        _write_yaml(path, document)
    _write_json(QA_MANIFEST, manifest)
    print(f"issued_at={issued_at}")
    return 0


def _verify_qa_artifacts(manifest: dict[str, Any]) -> None:
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict) or not artifacts:
        raise ValueError("QA manifest has no artifact inventory")
    root = QA_MANIFEST.parent
    for relative, expected in artifacts.items():
        path = root / str(relative)
        if not path.is_file():
            raise FileNotFoundError(f"Frozen QA artifact is missing: {path}")
        if path.stat().st_size != int(expected["bytes"]):
            raise ValueError(f"Frozen QA artifact size mismatch: {relative}")
        if _sha256(path) != expected["sha256"]:
            raise ValueError(f"Frozen QA artifact digest mismatch: {relative}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _read_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected YAML object: {path}")
    return value


def _write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    temporary.replace(path)


def _write_yaml(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        yaml.safe_dump(value, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
        newline="\n",
    )
    temporary.replace(path)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"error={type(error).__name__}: {error}", file=sys.stderr)
        raise
