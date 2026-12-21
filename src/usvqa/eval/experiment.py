"""Create and extend one manifest-owned experiment root."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from usvqa.runtime.schemas import validate_contract


MANAGED_OUTPUT_ROOTS = (
    Path("outputs/experiments"),
    Path("outputs/closedv1.5/experiments"),
)


def register_prepared_run(
    *,
    repo_root: Path,
    experiment_root: Path,
    experiment_id: str,
    run_config: dict[str, Any],
    protocol: str,
    reasoning_mode: str,
) -> dict[str, Any]:
    run_path = (repo_root / run_config["output_dir"]).resolve()
    return register_experiment_run(
        repo_root=repo_root,
        experiment_root=experiment_root,
        experiment_id=experiment_id,
        purpose=str(run_config["selection"]["purpose"]),
        suite_manifest=str(run_config["selection"]["suite_manifest"]),
        release_root=str(run_config["benchmark"]["release_root"]),
        release_status=str(run_config["benchmark"]["release_status"]),
        identity=dict(run_config["benchmark"]["identity"]),
        selection_source=repo_root / run_config["selection"]["selection_manifest"],
        selection_digest=str(run_config["selection"]["selection_digest"]),
        entry={
            "run_id": run_config["run_id"],
            "path": run_path.relative_to(repo_root).as_posix(),
            "model_profile": run_config["model"]["profile_path"],
            "protocol": protocol,
            "reasoning_mode": reasoning_mode,
            "status": "prepared",
        },
    )


def register_experiment_run(
    *,
    repo_root: Path,
    experiment_root: Path,
    experiment_id: str,
    purpose: str,
    suite_manifest: str,
    release_root: str,
    release_status: str,
    identity: dict[str, Any],
    selection_source: Path,
    selection_digest: str,
    entry: dict[str, Any],
) -> dict[str, Any]:
    relative_root = experiment_root.resolve().relative_to(repo_root.resolve())
    if not any(relative_root.parent == root for root in MANAGED_OUTPUT_ROOTS):
        allowed = ", ".join(path.as_posix() for path in MANAGED_OUTPUT_ROOTS)
        raise ValueError(f"Experiment root must be below one of: {allowed}")
    manifest_path = experiment_root / "experiment_manifest.json"
    selection_target = experiment_root / "selection.json"
    _copy_immutable(selection_source, selection_target)

    now = _now()
    fixed = {
        "purpose": purpose,
        "suite_manifest": suite_manifest,
        "release_root": release_root,
        "release_status": release_status,
        "identity": identity,
        "selection_manifest": selection_target.relative_to(repo_root).as_posix(),
        "selection_digest": selection_digest,
    }
    if manifest_path.exists():
        manifest = _read_object(manifest_path)
        if manifest.get("experiment_id") != experiment_id:
            raise ValueError("Experiment directory belongs to a different experiment ID")
        mismatches = [key for key, value in fixed.items() if manifest.get(key) != value]
        if mismatches:
            raise ValueError(f"Experiment identity mismatch: {mismatches}")
    else:
        manifest = {
            "schema_version": "uteval.experiment.v1",
            "experiment_id": experiment_id,
            "created_at": now,
            "updated_at": now,
            "status": "prepared",
            **fixed,
            "runs": [],
        }
    matches = [row for row in manifest["runs"] if row["run_id"] == entry["run_id"]]
    if matches and matches != [entry]:
        raise ValueError("Run ID already exists with a different experiment entry")
    if not matches:
        if any(row["path"] == entry["path"] for row in manifest["runs"]):
            raise ValueError("Experiment run path is already registered")
        manifest["runs"].append(entry)
        manifest["runs"].sort(key=lambda row: row["path"])
    manifest["updated_at"] = now
    validate_contract(repo_root, "experiment_manifest", manifest)
    _write_object(manifest_path, manifest)
    return manifest


def update_experiment_run_status(
    *, repo_root: Path, run_dir: Path, status: str
) -> dict[str, Any]:
    """Update a registered run without discovering runs by directory scan."""
    if status not in {"prepared", "running", "completed", "failed", "blocked"}:
        raise ValueError(f"Unsupported experiment run status: {status}")
    repo_root = repo_root.resolve()
    run_dir = run_dir.resolve()
    relative = run_dir.relative_to(repo_root)
    experiment_root = _experiment_root_for_run(repo_root, relative)
    manifest_path = experiment_root / "experiment_manifest.json"
    manifest = _read_object(manifest_path)
    run_path = relative.as_posix()
    matches = [row for row in manifest["runs"] if row["path"] == run_path]
    if len(matches) != 1:
        raise ValueError(f"Experiment manifest has no unique run path: {run_path}")
    matches[0]["status"] = status
    statuses = {str(row["status"]) for row in manifest["runs"]}
    if "failed" in statuses:
        manifest["status"] = "failed"
    elif "running" in statuses:
        manifest["status"] = "running"
    elif statuses == {"completed"}:
        manifest["status"] = "completed"
    elif statuses == {"blocked"}:
        manifest["status"] = "blocked"
    else:
        manifest["status"] = "prepared"
    manifest["updated_at"] = _now()
    validate_contract(repo_root, "experiment_manifest", manifest)
    _write_object(manifest_path, manifest)

    run_manifest_path = run_dir / "run_manifest.json"
    if run_manifest_path.is_file():
        run_manifest = _read_object(run_manifest_path)
        run_manifest["status"] = status
        run_manifest["updated_at"] = manifest["updated_at"]
        _write_object(run_manifest_path, run_manifest)
    return manifest


def _copy_immutable(source: Path, target: Path) -> None:
    content = source.read_bytes()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if target.read_bytes() != content:
            raise FileExistsError(f"Experiment selection differs: {target}")
        return
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_bytes(content)
    temporary.replace(target)


def _experiment_root_for_run(repo_root: Path, relative_run: Path) -> Path:
    for managed_root in MANAGED_OUTPUT_ROOTS:
        root_parts = managed_root.parts
        if (
            len(relative_run.parts) > len(root_parts)
            and relative_run.parts[: len(root_parts)] == root_parts
        ):
            return repo_root.joinpath(*relative_run.parts[: len(root_parts) + 1])
    allowed = ", ".join(path.as_posix() for path in MANAGED_OUTPUT_ROOTS)
    raise ValueError(f"Managed run must be below one of: {allowed}")


def _read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _write_object(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    temporary.replace(path)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
