#!/usr/bin/env python3
"""Derive self-contained English-only testing packages from signed releases."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from usvqa.release import builder  # noqa: E402


SOURCES = {
    "train": "uteval_v1.5_train",
    "test-public": "uteval_v1.5_test_public",
    "test-holdout": "uteval_v1.5_test_holdout_private",
}
DESTINATIONS = {
    "train": "sonounfold_v1.5_train_en",
    "test-public": "sonounfold_v1.5_test_public_en",
    "test-holdout": "sonounfold_v1.5_test_holdout_private_en",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_text(path: Path, content: str) -> None:
    temporary = path.with_name(path.name + ".en-export.tmp")
    temporary.write_text(content, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def atomic_json(path: Path, value: object) -> None:
    atomic_text(path, json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n")


def excluded(relative: str) -> bool:
    parts = Path(relative).parts
    name = parts[-1]
    return (
        "zh" in parts
        or ".zh." in name
        or "_zh_" in name
        or name.startswith("zh.")
        or name.endswith("_zh.txt")
    )


def require_source(source: Path) -> tuple[dict, dict[str, dict]]:
    release = json.loads((source / "release.json").read_text(encoding="utf-8"))
    if release.get("release_status") != "final" or release.get("languages") != ["en", "zh"]:
        raise ValueError(f"Expected signed bilingual final source: {source}")
    inventory = {}
    for line in (source / "manifests/files.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        inventory[row["relative_path"]] = row
    if not inventory:
        raise ValueError(f"Empty source inventory: {source}")
    return release, inventory


def copy_payload(source: Path, staging: Path, inventory: dict[str, dict]) -> None:
    for relative in sorted(inventory):
        if excluded(relative):
            continue
        origin = source / relative
        if not origin.is_file() or origin.is_symlink():
            raise ValueError(f"Missing or unsafe source payload: {relative}")
        destination = staging / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(origin, destination)


def bundle(paths: list[str], hashes: dict[str, str]) -> dict:
    members = [{"path": path, "sha256": hashes[path]} for path in sorted(paths)]
    return {
        "algorithm": "sha256-jcs-v1",
        "members": members,
        "digest": builder._canonical_digest(members),
    }


def build_one(role: str, output_base: Path) -> dict:
    source = ROOT / "data/releases" / SOURCES[role]
    destination = output_base / DESTINATIONS[role]
    staging = output_base / (DESTINATIONS[role] + ".staging")
    if destination.exists() or staging.exists():
        raise FileExistsError(f"Output already exists: {destination} or {staging}")
    source_release, source_inventory = require_source(source)
    staging.mkdir(parents=True)
    try:
        copy_payload(source, staging, source_inventory)
        shutil.copy2(ROOT / "scripts/releases/validate_test_release.py", staging / "evaluation/validate_release.py")
        prompt_root = staging / "evaluation/prompts"
        gate_path = prompt_root / "p3_gate_manifest.json"
        gate = json.loads(gate_path.read_text(encoding="utf-8"))
        gate["profiles"] = [row for row in gate["profiles"] if row["language"] == "en"]
        atomic_json(gate_path, gate)
        registry_path = prompt_root / "canonical/registry.yaml"
        registry = yaml.safe_load(registry_path.read_text(encoding="utf-8"))
        registry["entries"] = [row for row in registry["entries"] if row["language"] == "en"]
        atomic_text(registry_path, yaml.safe_dump(registry, sort_keys=False, allow_unicode=True))

        counts = dict(source_release["counts"])
        counts["questions"] = {"en": counts["questions"]["en"]}
        readme = (
            f"# SonoUnfold 1.5 {role} (English only)\n\n"
            f"Derived from signed `{SOURCES[role]}` without regenerating questions or changing IDs.\n"
            f"This package contains {counts['samples']} videos and "
            f"{counts['registered_questions_per_language']} registered English questions.\n\n"
            "Use `questions/*.en.jsonl`, `protocols/p3.en.jsonl`, media, and assets as model inputs. "
            "The `gold/` directory is evaluator-only during inference.\n\n"
            "Run `python evaluation/validate_release.py --release-root . --verify-hashes` "
            "before testing. Score predictions with `python evaluation/score.py "
            "--release-root . --language en --predictions predictions.jsonl "
            "--output-dir score`.\n\n"
            "The source datasets retain their own terms; read `LICENSES.md`. "
            "This is research data, not a clinical decision tool.\n\n"
            "`manifests/source_qa_manifest.json` records provenance for the original "
            "bilingual build. This export contains only English question and prompt files.\n"
        )
        if role == "test-holdout":
            readme += "\nPRIVATE HOLDOUT: Do not publish or use for model selection or tuning.\n"
        atomic_text(staging / "README.md", readme)
        atomic_text(
            staging / "DATASET_CARD.md",
            f"# SonoUnfold {role} English-only release\n\n"
            f"{counts['samples']} videos, {counts['registered_questions_per_language']} "
            "registered English questions. See `README.md` and `LICENSES.md`.\n",
        )

        # The source QA manifest describes the signed bilingual build and is retained
        # as provenance; the export's own release.json is authoritative for languages.
        changed = {
            "README.md", "DATASET_CARD.md",
            "evaluation/prompts/p3_gate_manifest.json",
            "evaluation/prompts/canonical/registry.yaml",
            "evaluation/validate_release.py",
        }
        hashes = {
            path: (sha256(staging / path) if path in changed else row["sha256"])
            for path, row in source_inventory.items()
            if not excluded(path)
        }
        inventory = []
        for path in sorted(hashes):
            inventory.append({
                "relative_path": path,
                "sha256": hashes[path],
                "byte_count": (staging / path).stat().st_size,
                "file_role": source_inventory[path]["file_role"],
            })
        atomic_text(
            staging / "manifests/files.jsonl",
            "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in inventory),
        )
        hashes["manifests/files.jsonl"] = sha256(staging / "manifests/files.jsonl")
        atomic_text(
            staging / "SHA256SUMS",
            "".join(f"{hashes[path]}  {path}\n" for path in sorted(hashes)),
        )
        hashes["SHA256SUMS"] = sha256(staging / "SHA256SUMS")

        release = dict(source_release)
        release["release_id"] = DESTINATIONS[role]
        release["languages"] = ["en"]
        release["counts"] = counts
        release["parent_release"] = {
            "release_id": source_release["release_id"],
            "data_release_digest": source_release["data_release_digest"],
            "release_fingerprint": source_release["release_fingerprint"],
        }
        release["source_release_derived"] = True
        release["release_fingerprint"] = builder._canonical_digest(inventory)
        release["payload"] = {
            "byte_count": sum(row["byte_count"] for row in inventory),
            "file_count": len(inventory),
        }
        release["prompt_snapshot"] = dict(release["prompt_snapshot"])
        release["prompt_snapshot"]["templates"] = [
            name for name in release["prompt_snapshot"]["templates"]
            if not excluded(name)
        ]
        paths = sorted(hashes)
        release["data_bundle"] = bundle(paths, hashes)
        release["data_release_digest"] = release["data_bundle"]["digest"]
        for prefix, key in (
            ("schemas/", "schema"),
            ("evaluation/prompts/", "prompt"),
        ):
            release[f"{key}_bundle"] = bundle([p for p in paths if p.startswith(prefix)], hashes)
            release[f"{key}_digest" if key == "schema" else "prompt_bundle_digest"] = release[f"{key}_bundle"]["digest"]
        release["scorer_bundle"] = bundle(
            ["evaluation/metric_config.json", "evaluation/score.py", "gold/scoring_manifest.json"], hashes
        )
        release["scorer_digest"] = release["scorer_bundle"]["digest"]
        atomic_json(staging / "release.json", release)
        staging.rename(destination)
        return {"role": role, "path": str(destination), "samples": counts["samples"],
                "registered_en_questions": counts["registered_questions_per_language"],
                "data_release_digest": release["data_release_digest"]}
    except Exception:
        # Keep staging for inspection and retry; never touch signed source releases.
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-base", type=Path, default=ROOT / "data/releases")
    parser.add_argument("--role", choices=tuple(SOURCES), action="append", required=True)
    args = parser.parse_args()
    for role in args.role:
        print(json.dumps(build_one(role, args.output_base.resolve()), sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
