#!/usr/bin/env python3
"""Audit and sign the UTEval 1.5 split without building a data release."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
for value in (REPO_ROOT, SRC_ROOT):
    if str(value) not in sys.path:
        sys.path.insert(0, str(value))

from usvqa.qa.split_15 import build_split_bundle, sha256_bytes  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--write", action="store_true")
    return parser.parse_args()


def _git(repo_root: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=repo_root, text=True).strip()


def _signer_digest(repo_root: Path) -> str:
    paths = (
        repo_root / "scripts/sign_split_v1_5.py",
        repo_root / "src/usvqa/qa/split_15.py",
        repo_root / "configs/eval/schemas/split_assignment.schema.json",
        repo_root / "configs/eval/schemas/split_manifest.schema.json",
    )
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.relative_to(repo_root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _governance_digest(repo_root: Path) -> str:
    root = repo_root / "docs/benchmark"
    paths = sorted(path for path in root.rglob("*") if path.is_file())
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.relative_to(repo_root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _verify_qa_inputs(repo_root: Path) -> tuple[dict[str, Any], str]:
    qa_root = repo_root / "data/annotations/benchmark_v1.5"
    manifest_path = qa_root / "qa_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("qa_content_frozen") is not True or manifest.get("release_issued") is not False:
        raise ValueError("QA manifest is not a frozen pre-release artifact")
    changed = _git(repo_root, "status", "--porcelain", "--", str(qa_root.relative_to(repo_root)))
    if changed:
        raise ValueError("QA input tree differs from HEAD; commit or restore it before signing")
    for relative, expected in manifest.get("artifacts", {}).items():
        path = qa_root / relative
        if not path.is_file() or path.stat().st_size != expected.get("bytes"):
            raise ValueError(f"QA artifact missing or size mismatch: {relative}")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected.get("sha256"):
            raise ValueError(f"QA artifact digest mismatch: {relative}")
    return manifest, hashlib.sha256(manifest_path.read_bytes()).hexdigest()


def _atomic_write(path: Path, value: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_bytes(value)
    os.replace(temporary, path)


def _artifact(value: bytes) -> dict[str, Any]:
    return {"bytes": len(value), "sha256": sha256_bytes(value)}


def main() -> int:
    args = parse_args()
    repo_root = args.repo_root.resolve()
    qa_manifest, qa_manifest_input_digest = _verify_qa_inputs(repo_root)
    qa_git_commit = _git(repo_root, "rev-parse", "HEAD")
    signer_digest = _signer_digest(repo_root)
    governance_digest = _governance_digest(repo_root)
    result = build_split_bundle(
        repo_root,
        signer_digest=signer_digest,
        governance_digest=governance_digest,
        qa_git_commit=qa_git_commit,
        qa_manifest_input_digest=qa_manifest_input_digest,
    )

    summary = {
        "action": "split_preflight" if not args.write else "split_signing",
        "status": result["audit"]["status"],
        "videos": result["statistics"]["totals"]["videos"],
        "errors": result["audit"]["errors"],
        "warnings": result["audit"]["warnings"],
        "release_issued": False,
    }
    if not args.write:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0 if result["audit"]["status"] == "passed" else 2

    build_root = repo_root / "outputs" / f".split_v1_5_build_{uuid.uuid4().hex[:12]}"
    build_root.mkdir(parents=True)
    for name, value in result["raw"].items():
        target = build_root / ("reports" if name == "split_audit.json" else "splits") / name
        _atomic_write(target, value)
    if result["audit"]["status"] != "passed":
        _atomic_write(
            build_root / "SPLIT_FAILED.json",
            (json.dumps(summary, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
        )
        summary["staging_root"] = build_root.relative_to(repo_root).as_posix()
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 2

    qa_root = repo_root / "data/annotations/benchmark_v1.5"
    formal_splits = qa_root / "splits"
    formal_audit = qa_root / "reports/split_audit.json"
    if formal_splits.exists() or formal_audit.exists():
        raise FileExistsError("Refusing to replace an existing formal split artifact")
    os.replace(build_root / "splits", formal_splits)
    os.replace(build_root / "reports/split_audit.json", formal_audit)
    (build_root / "reports").rmdir()
    build_root.rmdir()

    artifacts = qa_manifest.setdefault("artifacts", {})
    for relative in ("splits/split_manifest.jsonl", "splits/split_manifest.json", "splits/split_statistics.json"):
        artifacts[relative] = _artifact((qa_root / relative).read_bytes())
    artifacts["reports/split_audit.json"] = _artifact(formal_audit.read_bytes())
    qa_manifest.update({
        "status": "qa_final_split_audited",
        "split_manifest_issued": True,
        "split_manifest_digest": artifacts["splits/split_manifest.json"]["sha256"],
        "split_assignment_digest": artifacts["splits/split_manifest.jsonl"]["sha256"],
        "split_audit_digest": artifacts["reports/split_audit.json"]["sha256"],
        "split_governance_digest": result["manifest"]["governance_bundle_sha256"],
        "release_eligible": False,
        "release_issued": False,
    })
    _atomic_write(
        qa_root / "qa_manifest.json",
        (json.dumps(qa_manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
    )
    summary["action"] = "split_signed"
    summary["split_manifest_digest"] = qa_manifest["split_manifest_digest"]
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
