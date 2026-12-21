"""Resolve project-approved P3 Gate migrations without scheduling a retest."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from usvqa.eval.config_layout import ACTIVE_MODEL_ROOTS, load_yaml_object
from usvqa.runtime.schemas import validate_contract


DEFAULT_REGISTRY_PATH = Path("configs/eval/migrations/p3_gate_v14_to_v15.yaml")
DEFAULT_REGISTRY_PATHS = (
    DEFAULT_REGISTRY_PATH,
    Path("configs/eval/migrations/p3_gate_v14_to_v15_test_public.yaml"),
)


@dataclass(frozen=True)
class MigratedP3Gate:
    model_id: str
    gate_dir: Path
    migration_policy_id: str
    experiment_id: str
    instance_count: int


def load_p3_gate_migration_registry(
    repo_root: Path,
    registry_path: Path = DEFAULT_REGISTRY_PATH,
) -> dict[str, Any]:
    repo_root = repo_root.resolve()
    path = _repo_path(repo_root, registry_path)
    expected_root = repo_root / "configs/eval/migrations"
    if not path.is_relative_to(expected_root):
        raise ValueError(f"P3 Gate migration registry is outside {expected_root}")
    registry = load_yaml_object(path)
    validate_contract(repo_root, "p3_gate_migration_registry", registry)

    model_ids: set[str] = set()
    model_profiles: set[str] = set()
    gate_runs: set[str] = set()
    experiment_root = str(registry["experiment"]["root"]).rstrip("/")
    for entry in registry["models"]:
        model_id = str(entry["model_id"])
        model_profile = str(entry["model_profile"])
        gate_run = str(entry["gate_run"])
        if model_id in model_ids:
            raise ValueError(f"Duplicate migrated P3 model_id: {model_id}")
        if model_profile in model_profiles:
            raise ValueError(f"Duplicate migrated P3 model profile: {model_profile}")
        if gate_run in gate_runs:
            raise ValueError(f"Duplicate migrated P3 Gate run: {gate_run}")
        model_ids.add(model_id)
        model_profiles.add(model_profile)
        gate_runs.add(gate_run)

        profile_path = _repo_path(repo_root, Path(model_profile))
        if not profile_path.is_file() or not any(
            profile_path.is_relative_to(repo_root / root)
            for root in ACTIVE_MODEL_ROOTS.values()
        ):
            raise ValueError(f"Migrated P3 model profile is not active: {model_profile}")
        expected_prefix = f"{experiment_root}/runs/{model_id}/P3/gate/"
        if not gate_run.startswith(expected_prefix):
            raise ValueError(
                f"Migrated P3 Gate path does not match its experiment/model: {gate_run}"
            )
    return registry


def resolve_migrated_p3_gate(
    repo_root: Path,
    *,
    model_id: str,
    model_profile: Path,
    release_id: str,
    data_release_digest: str,
    selection_digest: str,
    split: str,
    language: str,
    registry_path: Path | None = None,
) -> MigratedP3Gate | None:
    """Return the approved Gate artifact for an exact target, or None if unregistered."""
    repo_root = repo_root.resolve()
    requested_target = {
        "release_id": release_id,
        "data_release_digest": data_release_digest,
        "selection_digest": selection_digest,
        "split": split,
        "language": language,
    }
    registry_paths = (
        (registry_path,) if registry_path is not None else DEFAULT_REGISTRY_PATHS
    )
    matches: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for candidate in registry_paths:
        registry = load_p3_gate_migration_registry(repo_root, candidate)
        entry = next(
            (row for row in registry["models"] if row["model_id"] == model_id),
            None,
        )
        if entry is None:
            continue
        target = registry["target"]
        if all(target[key] == value for key, value in requested_target.items()):
            matches.append((registry, entry))
    if not matches:
        return None
    if len(matches) != 1:
        policies = sorted(registry["migration_policy_id"] for registry, _ in matches)
        raise ValueError(
            f"Multiple P3 Gate migrations match {model_id}: {policies}"
        )

    registry, entry = matches[0]
    target = registry["target"]

    profile_path = _repo_path(repo_root, model_profile)
    relative_profile = profile_path.relative_to(repo_root).as_posix()
    if relative_profile != entry["model_profile"]:
        raise ValueError(
            f"Registered P3 model {model_id} must use {entry['model_profile']}, "
            f"not {relative_profile}"
        )

    gate_dir = _repo_path(repo_root, Path(str(entry["gate_run"])))
    manifest_path = gate_dir / "run_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"P3 Gate for {model_id} is registered as completed_migrated but its "
            f"artifact is missing: {gate_dir}. Restore the registered artifact; "
            "do not schedule a retest."
        )
    manifest = _read_object(manifest_path)
    identity = manifest.get("identity", {})
    expected = {
        "status": "completed",
        "model_profile": entry["model_profile"],
        "selection_digest": target["selection_digest"],
        "instance_count": entry["instance_count"],
    }
    mismatches = [key for key, value in expected.items() if manifest.get(key) != value]
    if identity.get("benchmark_version") != target["benchmark_version"]:
        mismatches.append("identity.benchmark_version")
    if identity.get("data_release_digest") != target["data_release_digest"]:
        mismatches.append("identity.data_release_digest")
    if identity.get("selection_digest") != target["selection_digest"]:
        mismatches.append("identity.selection_digest")
    if mismatches:
        raise ValueError(
            f"Registered migrated P3 Gate artifact has identity mismatches for "
            f"{model_id}: {sorted(mismatches)}"
        )
    return MigratedP3Gate(
        model_id=model_id,
        gate_dir=gate_dir,
        migration_policy_id=str(registry["migration_policy_id"]),
        experiment_id=str(registry["experiment"]["experiment_id"]),
        instance_count=int(entry["instance_count"]),
    )


def _repo_path(repo_root: Path, path: Path) -> Path:
    resolved = (path if path.is_absolute() else repo_root / path).resolve()
    if not resolved.is_relative_to(repo_root):
        raise ValueError(f"Path must stay below the repository: {resolved}")
    return resolved


def _read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value
