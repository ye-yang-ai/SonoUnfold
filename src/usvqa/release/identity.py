"""Building blocks for the UTEval 1.5 identity.

Bundle members are explicit relative paths. Their content hashes and relative
names are canonicalized in sorted order. No output manifest may include itself.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable

from usvqa.runtime.hashing import canonical_digest, sha256_file

DIGEST_FIELDS = (
    "data_release_digest", "schema_digest", "prompt_bundle_digest",
    "selection_digest", "scorer_digest",
)
_HEX256 = re.compile(r"^[0-9a-f]{64}$")
_COMMIT = re.compile(r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")


def bundle_manifest(root: Path, members: Iterable[str]) -> dict[str, Any]:
    """Hash a nonempty, explicit set of regular files below root."""
    root = root.resolve(strict=True)
    paths = list(members)
    if not paths or len(paths) != len(set(paths)):
        raise ValueError("Bundle members must be nonempty and unique")
    entries = []
    for name in sorted(paths):
        candidate = Path(name)
        if not name or candidate.is_absolute() or candidate.as_posix() != name or any(
            part in {".", ".."} for part in name.split("/")
        ):
            raise ValueError(f"Invalid bundle member: {name!r}")
        path = (root / candidate).resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Bundle member is not a file below root: {name!r}")
        entries.append({"path": name, "sha256": sha256_file(path)})
    return {"algorithm": "sha256-jcs-v1", "members": entries,
            "digest": canonical_digest(entries)}


def validate_identity(identity: dict[str, Any]) -> None:
    """Reject incomplete or malformed 1.5 identities; verification is separate."""
    if identity.get("benchmark_version") != "1.5":
        raise ValueError("Formal benchmark identity must use version 1.5")
    commit = identity.get("git_commit")
    if not isinstance(commit, str) or not _COMMIT.fullmatch(commit):
        raise ValueError("git_commit must be a full lowercase Git object ID")
    for field in DIGEST_FIELDS:
        value = identity.get(field)
        if not isinstance(value, str) or not _HEX256.fullmatch(value):
            raise ValueError(f"Invalid or missing {field}")


def verify_bundle(root: Path, manifest: dict[str, Any]) -> None:
    """Recompute all listed members and reject tampering or malformed manifests."""
    if manifest.get("algorithm") != "sha256-jcs-v1":
        raise ValueError("Unsupported bundle digest algorithm")
    members = manifest.get("members")
    if not isinstance(members, list) or any(not isinstance(x, dict) or set(x) != {"path", "sha256"} for x in members):
        raise ValueError("Invalid bundle member list")
    recomputed = bundle_manifest(root, [entry["path"] for entry in members])
    if manifest != recomputed:
        raise ValueError("Bundle manifest or file digest mismatch")


def build_identity(git_commit: str, bundles: dict[str, dict[str, Any]]) -> dict[str, str]:
    """Compose an identity from five already-built content inventories."""
    if set(bundles) != set(DIGEST_FIELDS):
        raise ValueError("All five and only the five required digest bundles are required")
    identity = {"benchmark_version": "1.5", "git_commit": git_commit}
    for field in DIGEST_FIELDS:
        manifest = bundles[field]
        if not isinstance(manifest, dict):
            raise ValueError(f"Invalid bundle: {field}")
        identity[field] = manifest.get("digest")
    validate_identity(identity)
    return identity


def verify_identity(
    identity: dict[str, Any],
    bundles: dict[str, dict[str, Any]],
    roots: dict[str, Path],
    expected_members: dict[str, Iterable[str]],
) -> None:
    """Verify each file inventory against an independently supplied coverage policy.

    The caller must derive expected_members from the frozen release/run policy,
    never from the bundle being verified. Paths are relative to the matching root.
    """
    validate_identity(identity)
    fields = set(DIGEST_FIELDS)
    if set(bundles) != fields or set(roots) != fields or set(expected_members) != fields:
        raise ValueError("Identity verification requires all five digest categories")
    for field in DIGEST_FIELDS:
        manifest = bundles[field]
        if not isinstance(manifest, dict):
            raise ValueError(f"Invalid bundle: {field}")
        verify_bundle(roots[field], manifest)
        expected = list(expected_members[field])
        actual = [entry["path"] for entry in manifest["members"]]
        if len(expected) != len(set(expected)) or sorted(expected) != actual:
            raise ValueError(f"Bundle member coverage differs from frozen policy: {field}")
        if identity[field] != manifest["digest"]:
            raise ValueError(f"Identity digest does not match bundle: {field}")
