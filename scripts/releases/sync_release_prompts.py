#!/usr/bin/env python3
"""Refresh prompt integrity metadata in an explicitly restored legacy release."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from usvqa.release.builder import (  # noqa: E402
    _bundle_for_prefixes,
    _bundle_manifest,
    _canonical_digest,
    _evaluation_readme,
    _file_role,
    _release_readme,
    _sha256_file,
    _write_jsonl,
    release_prompt_snapshot_metadata,
    write_release_prompt_snapshot,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "release_roots",
        nargs="+",
        type=Path,
        help="One or more restored legacy release directories; no default is assumed.",
    )
    return parser.parse_args()


def _read_inventory(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                rows[str(row["relative_path"])] = row
    return rows


def _inventory_row(
    root: Path,
    path: Path,
    existing: dict[str, dict[str, Any]],
    forced: set[str],
) -> dict[str, Any]:
    relative = path.relative_to(root).as_posix()
    previous = existing.get(relative)
    byte_count = path.stat().st_size
    if previous and relative not in forced and int(previous["byte_count"]) == byte_count:
        digest = str(previous["sha256"])
    else:
        digest = _sha256_file(path)
    return {
        "relative_path": relative,
        "sha256": digest,
        "byte_count": byte_count,
        "file_role": _file_role(relative),
    }


def sync_release(root: Path) -> dict[str, Any]:
    root = root.resolve()
    release_path = root / "release.json"
    inventory_path = root / "manifests/files.jsonl"
    if not release_path.is_file() or not inventory_path.is_file():
        raise FileNotFoundError(f"Not a complete v1.4 release: {root}")
    release = json.loads(release_path.read_text(encoding="utf-8"))
    split = str(release["split"])
    release_status = str(release["release_status"])
    existing = _read_inventory(inventory_path)

    write_release_prompt_snapshot(REPO_ROOT, root)
    (root / "README.md").write_text(
        _release_readme(split, release_status), encoding="utf-8"
    )
    (root / "evaluation/README.md").write_text(_evaluation_readme(), encoding="utf-8")
    shutil.copy2(
        REPO_ROOT / "scripts/releases/validate_test_release.py",
        root / "evaluation/validate_release.py",
    )

    forced = {
        "README.md",
        "evaluation/README.md",
        "evaluation/validate_release.py",
        *(
            path.relative_to(root).as_posix()
            for path in (root / "evaluation/prompts").rglob("*")
            if path.is_file()
        ),
    }
    payload_paths = sorted(
        path
        for path in root.rglob("*")
        if path.is_file()
        and path.relative_to(root).as_posix()
        not in {"release.json", "manifests/files.jsonl", "SHA256SUMS"}
    )
    payload = [_inventory_row(root, path, existing, forced) for path in payload_paths]
    release["release_fingerprint"] = _canonical_digest(payload)
    release["payload"] = {
        "file_count": len(payload),
        "byte_count": sum(int(row["byte_count"]) for row in payload),
    }
    release["prompt_snapshot"] = release_prompt_snapshot_metadata()
    release.setdefault("capabilities", {})["frozen_prompt_snapshot"] = True
    release["capabilities"]["frozen_p3_gate_prompts"] = True
    _write_jsonl(inventory_path, payload)
    inventory_digest = _sha256_file(inventory_path)
    checksums = {
        str(row["relative_path"]): str(row["sha256"])
        for row in payload
    }
    checksums["manifests/files.jsonl"] = inventory_digest
    (root / "SHA256SUMS").write_text(
        "".join(f"{digest}  {relative}\n" for relative, digest in sorted(checksums.items())),
        encoding="utf-8",
    )

    data_members = sorted(
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and path.name != "release.json"
    )
    data_bundle = _bundle_manifest(root, data_members)
    identity_bundles = {
        "schema_digest": _bundle_for_prefixes(root, ("schemas/",)),
        "prompt_bundle_digest": _bundle_for_prefixes(
            root, ("evaluation/prompts/",)
        ),
        "selection_digest": _bundle_manifest(
            root, ["manifests/split_manifest.json"]
        ),
        "scorer_digest": _bundle_manifest(
            root,
            [
                "evaluation/metric_config.json",
                "evaluation/score.py",
                "gold/scoring_manifest.json",
            ],
        ),
    }
    release["data_bundle"] = data_bundle
    release["data_release_digest"] = data_bundle["digest"]
    for field, bundle in identity_bundles.items():
        release[field] = bundle["digest"]
    release["git_commit"] = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
    ).strip()
    release_path.write_text(
        json.dumps(release, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "release_root": str(root),
        "release_fingerprint": release["release_fingerprint"],
        "payload_files": len(payload),
        "prompt_files": len(list((root / "evaluation/prompts").iterdir())),
    }


def main() -> int:
    reports = []
    for value in parse_args().release_roots:
        root = value if value.is_absolute() else REPO_ROOT / value
        reports.append(sync_release(root))
    print(json.dumps(reports, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
