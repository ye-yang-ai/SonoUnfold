"""Release-owned dynamic P3 S-chain materialization."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from usvqa.datasets.brachial_plexus_us.qa import build_brachial_qa
from usvqa.datasets.busv_breastvid.qa import build_busv_qa
from usvqa.datasets.maternal_fetal_iugc2024.p3_runtime import (
    materialize_iugc_p3_s_chain,
)
from usvqa.datasets.thyroid_cine_clip.qa import build_thyroid_qa
from usvqa.qa.jsonl import write_jsonl
from usvqa.runtime.benchmark_loader import QaSourceRecord
from usvqa.runtime.hashing import source_record_digest
from usvqa.runtime.p3_loader import P3InstanceSource

from .builder import P3_RUNTIME_RESOURCE_ROLES
from .runtime import load_verified_release_manifest


class ReleaseP3Materializer:
    """Materialize S1-S5 at each model's first Yes using only release data."""

    def __init__(
        self,
        *,
        repo_root: Path,
        release_root: Path,
        output_root: Path,
        allowed_statuses: Iterable[str] = ("final",),
        verified_manifest: dict[str, Any] | None = None,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.release_root = release_root.resolve()
        self.output_root = output_root.resolve()
        if verified_manifest is None:
            self.manifest = load_verified_release_manifest(
                self.release_root, allowed_statuses=allowed_statuses
            )
        else:
            current = _read_object(self.release_root / "release.json")
            if current != verified_manifest or current.get("release_status") not in set(
                allowed_statuses
            ):
                raise ValueError("Reused verified release manifest differs from P3 materializer")
            self.manifest = verified_manifest
        self.bundle_root = self.release_root / "evaluation/p3_runtime"
        bundle_manifest = _read_object(self.bundle_root / "manifest.json")
        if bundle_manifest.get("materialization_policy") != "first_valid_yes_full_prefix_v1":
            raise ValueError("Release P3 runtime materialization policy is not frozen")
        self.source_rows = {
            str(row["p3_id"]): row
            for row in _read_jsonl(self.bundle_root / "sources.en.jsonl")
        }
        self.asset_rows = _read_jsonl(self.bundle_root / "asset_map.jsonl")
        self.resource_rows = _read_jsonl(self.bundle_root / "resource_map.jsonl")
        self.release_prefix = self.release_root.relative_to(self.repo_root).as_posix()

    def materialize(
        self,
        *,
        sources: Iterable[P3InstanceSource],
        trigger_frames: dict[str, int],
        gate_outcomes: dict[str, str],
        language: str = "en",
    ) -> list[QaSourceRecord]:
        if language != "en":
            raise ValueError("Formal release P3 materialization is English-only")
        public_sources = {source.instance_id: source for source in sources}
        unknown = sorted(set(trigger_frames) - set(public_sources))
        if unknown:
            raise ValueError(f"Trigger map contains unknown release P3 IDs: {unknown[:5]}")
        if set(gate_outcomes) != set(trigger_frames):
            raise ValueError("P3 gate outcomes must describe every materialized trigger")
        if not trigger_frames:
            qa_path = self.output_root / "runtime_qa.evaluator_only.jsonl"
            qa_path.parent.mkdir(parents=True, exist_ok=True)
            write_jsonl(qa_path, [])
            return []
        missing = sorted(set(public_sources) - set(self.source_rows))
        if missing:
            raise ValueError(f"Release P3 runtime sources are missing IDs: {missing[:5]}")
        for p3_id, frame in trigger_frames.items():
            if not isinstance(frame, int) or isinstance(frame, bool) or frame < 0:
                raise ValueError(f"Invalid first-Yes frame for {p3_id}: {frame!r}")

        workspace, assignment_digest = self._prepare_workspace()
        internal_sources: dict[str, P3InstanceSource] = {}
        public_by_internal_video: dict[str, P3InstanceSource] = {}
        query_by_internal_video: dict[str, int] = {}
        for p3_id, frame in trigger_frames.items():
            public = public_sources[p3_id]
            frozen = self.source_rows[p3_id]
            if frozen["sample_id"] != public.video_id or frozen["dataset_id"] != public.dataset:
                raise ValueError(f"Release P3 runtime identity mismatch: {p3_id}")
            plan = dict(frozen["plan"])
            internal = P3InstanceSource(
                dataset=str(frozen["dataset_id"]),
                split=public.split,
                source_path=self.bundle_root / "sources.en.jsonl",
                line_number=0,
                source_digest=public.source_digest,
                data=plan,
            )
            internal_sources[p3_id] = internal
            internal_video = str(frozen["internal_video_id"])
            public_by_internal_video[internal_video] = public
            query_by_internal_video[internal_video] = frame

        runtime_output = workspace / "outputs/runtime_output"
        runtime_output.mkdir(parents=True, exist_ok=True)
        rows = self._materialize_internal(
            workspace=workspace,
            output_root=runtime_output,
            internal_sources=internal_sources,
            query_frames=query_by_internal_video,
            language=language,
            assignment_digest=assignment_digest,
        )
        source_path_map = _release_path_map(
            asset_rows=self.asset_rows,
            resource_rows=self.resource_rows,
        )
        public_qa_ids: dict[str, str] = {}
        for row in rows:
            internal_qa_id = str(row["qa_id"])
            public = public_by_internal_video[str(row["video_id"])]
            template_id = str(row.get("template_id") or row.get("skill") or row["step"])
            public_qa_id = f"{public.instance_id}__{template_id}"
            if internal_qa_id in public_qa_ids or public_qa_id in public_qa_ids.values():
                raise ValueError(f"Duplicate P3 runtime QA identity: {internal_qa_id}")
            public_qa_ids[internal_qa_id] = public_qa_id
        transformed = [
            self._public_row(
                row=row,
                workspace=workspace,
                public=public_by_internal_video[str(row["video_id"])],
                gate_outcome=gate_outcomes[
                    public_by_internal_video[str(row["video_id"])].instance_id
                ],
                source_path_map=source_path_map,
                public_qa_ids=public_qa_ids,
            )
            for row in rows
        ]
        transformed.sort(
            key=lambda row: (str(row["video_id"]), str(row["chain_id"]), int(row["step"]))
        )
        qa_path = self.output_root / "runtime_qa.evaluator_only.jsonl"
        qa_path.parent.mkdir(parents=True, exist_ok=True)
        write_jsonl(qa_path, transformed)
        return materialized_p3_records(transformed, qa_path)

    def _prepare_workspace(self) -> tuple[Path, str]:
        workspace = self.output_root / "_release_p3_workspace"
        if workspace.exists():
            raise FileExistsError(f"Release P3 workspace already exists: {workspace}")
        workspace.mkdir(parents=True)
        path_by_role = {role: path for path, role in P3_RUNTIME_RESOURCE_ROLES.items()}
        for row in self.resource_rows:
            role = str(row["role"])
            if role not in path_by_role:
                raise ValueError(f"Unknown P3 runtime resource role: {role}")
            source = self.release_root / str(row["release_path"])
            if not source.is_file():
                raise FileNotFoundError(f"P3 runtime resource is missing: {source}")
            destination = workspace / path_by_role[role]
            destination.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(source, "rb") as handle:
                destination.write_bytes(handle.read())
        for row in self.asset_rows:
            source_value = str(row["workspace_path"])
            relative = Path(source_value)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Unsafe P3 runtime source path: {source_value}")
            release_value = str(row["release_path"])
            release_relative = Path(release_value)
            if release_relative.is_absolute() or ".." in release_relative.parts:
                raise ValueError(f"Unsafe P3 runtime release path: {release_value}")
            target = self.release_root / release_relative
            if not target.is_file():
                raise FileNotFoundError(f"P3 runtime asset is missing: {target}")
            destination = workspace / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists():
                destination.symlink_to(target)
        assignment = workspace / path_by_role["split_assignments"]
        assignment_digest = hashlib.sha256(assignment.read_bytes()).hexdigest()
        return workspace, assignment_digest

    def _materialize_internal(
        self,
        *,
        workspace: Path,
        output_root: Path,
        internal_sources: dict[str, P3InstanceSource],
        query_frames: dict[str, int],
        language: str,
        assignment_digest: str,
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for source in internal_sources.values():
            if source.dataset != "maternal_fetal_iugc2024":
                continue
            materialized = materialize_iugc_p3_s_chain(
                repo_root=workspace,
                source=source,
                execution_track="model_triggered",
                query_frame=query_frames[source.video_id],
                language=language,
                assets_root=output_root / "runtime_assets/maternal_fetal_iugc2024",
            )
            rows.extend(materialized["records"])

        builders = {
            "brachial_plexus_us": build_brachial_qa,
            "busv_breastvid": build_busv_qa,
            "thyroid_cine_clip": build_thyroid_qa,
        }
        for dataset, builder in builders.items():
            plans = [source.data for source in internal_sources.values() if source.dataset == dataset]
            mapping = {
                source.video_id: query_frames[source.video_id]
                for source in internal_sources.values()
                if source.dataset == dataset
            }
            if not mapping:
                continue
            built = builder(
                workspace,
                language=language,
                splits={source.split for source in internal_sources.values()},
                p3_runtime_query_frames=mapping,
                p3_execution_track="model_triggered",
                p3_plans=plans,
                frozen_assignment_expected_digest=assignment_digest,
                asset_root=(output_root / f"runtime_assets/{dataset}").relative_to(workspace),
            )
            if built["errors"]:
                raise ValueError(
                    f"{dataset} release P3 materialization failed: {built['errors'][:5]}"
                )
            rows.extend(row for row in built["records"] if row["protocol"] == "P3")
        return rows

    def _public_row(
        self,
        *,
        row: dict[str, Any],
        workspace: Path,
        public: P3InstanceSource,
        gate_outcome: str,
        source_path_map: dict[str, str],
        public_qa_ids: dict[str, str],
    ) -> dict[str, Any]:
        result = dict(row)
        internal_qa_id = str(result["qa_id"])
        qa_id = public_qa_ids[internal_qa_id]
        chain = public.data.get("execution_tracks", {}).get("model_triggered", {})
        result["qa_id"] = qa_id
        _rewrite_public_dependencies(result, public_qa_ids)
        result["dataset_id"] = public.dataset
        result["split"] = public.split
        result["video_id"] = public.video_id
        result["p3_instance_id"] = public.instance_id
        result["p3_gate_outcome"] = gate_outcome
        result["chain_id"] = str(chain.get("chain_id") or f"{public.instance_id}__chain")
        result["trigger_event_id"] = (
            f"{public.instance_id}__model_trigger__f{int(result['query']['frame']):06d}"
        )
        if isinstance(result.get("cot"), dict):
            result["cot"] = dict(result["cot"])
            result["cot"]["output_key"] = qa_id
        result["reference_asset"] = self._public_asset(
            result.get("reference_asset"), workspace, source_path_map
        )
        if isinstance(result.get("choice_assets"), dict):
            result["choice_assets"] = {
                key: self._public_asset(value, workspace, source_path_map)
                for key, value in result["choice_assets"].items()
            }
        result["runtime_input"] = _rewrite_paths(
            result.get("runtime_input"),
            workspace=workspace,
            repo_root=self.repo_root,
            release_prefix=self.release_prefix,
            source_path_map=source_path_map,
        )
        return result

    def _public_asset(
        self,
        value: Any,
        workspace: Path,
        source_path_map: dict[str, str],
    ) -> Any:
        if not value:
            return value
        stored = str(value)
        if stored in source_path_map:
            return f"{self.release_prefix}/{source_path_map[stored]}"
        path = Path(stored)
        target = path if path.is_absolute() else workspace / path
        target = target.resolve()
        if target.is_file() and _is_within(target, workspace):
            return target.relative_to(self.repo_root).as_posix()
        return stored


def _release_path_map(
    *,
    asset_rows: Iterable[dict[str, Any]],
    resource_rows: Iterable[dict[str, Any]],
) -> dict[str, str]:
    """Map workspace-local runtime paths to stable release-owned artifacts."""
    result = {
        str(row["workspace_path"]): str(row["release_path"])
        for row in asset_rows
    }
    workspace_path_by_role = {
        role: path for path, role in P3_RUNTIME_RESOURCE_ROLES.items()
    }
    for row in resource_rows:
        role = str(row["role"])
        workspace_path = workspace_path_by_role.get(role)
        if workspace_path is None:
            raise ValueError(f"Unknown P3 runtime resource role: {role}")
        release_path = str(row["release_path"])
        existing = result.get(workspace_path)
        if existing is not None and existing != release_path:
            raise ValueError(
                f"Conflicting P3 runtime release path: {workspace_path}"
            )
        result[workspace_path] = release_path
    return result


def _rewrite_paths(
    value: Any,
    *,
    workspace: Path,
    repo_root: Path,
    release_prefix: str,
    source_path_map: dict[str, str],
) -> Any:
    if isinstance(value, dict):
        return {
            key: _rewrite_paths(
                child,
                workspace=workspace,
                repo_root=repo_root,
                release_prefix=release_prefix,
                source_path_map=source_path_map,
            )
            for key, child in value.items()
        }
    if isinstance(value, list):
        return [
            _rewrite_paths(
                child,
                workspace=workspace,
                repo_root=repo_root,
                release_prefix=release_prefix,
                source_path_map=source_path_map,
            )
            for child in value
        ]
    if isinstance(value, str):
        if value in source_path_map:
            return f"{release_prefix}/{source_path_map[value]}"
        candidate = workspace / value
        if candidate.is_file():
            return candidate.resolve().relative_to(repo_root).as_posix()
    return value


def _rewrite_public_dependencies(
    row: dict[str, Any], public_qa_ids: dict[str, str]
) -> None:
    for field in ("depends_on", "context_from"):
        values = row.get(field) or []
        if not isinstance(values, list):
            raise ValueError(f"P3 runtime {field} must be a list: {row.get('qa_id')}")
        try:
            row[field] = [public_qa_ids[str(value)] for value in values]
        except KeyError as error:
            raise ValueError(
                f"P3 runtime {field} references an unknown materialized QA: {error.args[0]}"
            ) from error


def load_materialized_p3_records(source_path: Path) -> list[QaSourceRecord]:
    return materialized_p3_records(_read_jsonl(source_path), source_path)


def materialized_p3_records(
    rows: list[dict[str, Any]], source_path: Path
) -> list[QaSourceRecord]:
    records: list[QaSourceRecord] = []
    for line_number, row in enumerate(rows, 1):
        raw = (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
        records.append(
            QaSourceRecord(
                dataset=str(row["dataset_id"]),
                split="test",
                source_path=source_path,
                line_number=line_number,
                source_digest=source_record_digest(raw),
                data=row,
            )
        )
    return records


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    result = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"P3 runtime row is not an object: {path}")
                result.append(value)
    return result


def _read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"P3 runtime manifest is not an object: {path}")
    return value


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root.resolve())
    except ValueError:
        return False
    return True
