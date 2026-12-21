"""Runtime loader/compiler for verified UTEval 1.5 releases."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Iterator

from usvqa.eval.prompts import PromptTemplate
from usvqa.release.identity import verify_bundle
from usvqa.runtime.benchmark_loader import QaSourceRecord, record_stage
from usvqa.runtime.hashing import canonical_digest, sha256_file, source_record_digest
from usvqa.runtime.p3_loader import P3InstanceSource
from usvqa.runtime.permutation import ChoicePermutation, build_choice_permutation
from usvqa.runtime.schemas import validate_contract


DEFAULT_RELEASE_ROOT = Path("data/releases/current")


def load_verified_release_manifest(
    release_root: Path,
    *,
    allowed_statuses: Iterable[str] = ("final",),
) -> dict[str, Any]:
    """Load a complete 1.5 manifest and verify its immutable payload."""
    allowed = set(allowed_statuses)
    if not allowed or not allowed <= {"release_candidate", "final"}:
        raise ValueError("Release status policy must contain release_candidate and/or final")
    manifest_path = release_root / "release.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Release manifest is missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("benchmark_version") != "1.5":
        raise ValueError("Only UTEval 1.5 releases are accepted")
    if manifest.get("release_status") not in allowed:
        expected = ", ".join(sorted(allowed))
        raise ValueError(
            f"UTEval 1.5 release status {manifest.get('release_status')!r} is not "
            f"allowed for this run ({expected})"
        )
    if manifest.get("split") not in {"train", "test"}:
        raise ValueError("UTEval release split must be train or test")
    bundle = manifest.get("data_bundle")
    if not isinstance(bundle, dict):
        raise ValueError("UTEval release is missing its data bundle")
    verify_bundle(release_root, bundle)
    if manifest.get("data_release_digest") != bundle["digest"]:
        raise ValueError("UTEval release data digest does not match its bundle")
    actual = []
    for path in release_root.rglob("*"):
        if path.is_symlink():
            raise ValueError("UTEval release payload must not contain symbolic links")
        if path.is_file() and path != manifest_path:
            actual.append(path.relative_to(release_root).as_posix())
    if sorted(actual) != [entry["path"] for entry in bundle["members"]]:
        raise ValueError("UTEval release data bundle does not cover the complete payload")
    return manifest


def _load_verified_release_manifest(release_root: Path) -> dict[str, Any]:
    """Backward-compatible final-release-only verifier."""
    return load_verified_release_manifest(release_root)


class TestReleaseLoader:
    """Expose release questions through the existing benchmark loader contract."""

    benchmark_version = "1.5"

    def __init__(
        self,
        repo_root: Path,
        release_root: Path,
        language: str = "en",
        *,
        include_gold: bool = False,
        allowed_statuses: Iterable[str] = ("final",),
    ) -> None:
        if language not in {"en", "zh"}:
            raise ValueError(f"Unsupported release language: {language}")
        self.repo_root = repo_root.resolve()
        self.release_root = release_root.resolve()
        self.language = language
        self.include_gold = include_gold
        manifest = load_verified_release_manifest(
            self.release_root, allowed_statuses=allowed_statuses
        )
        self.manifest = manifest
        self.split = manifest["split"]
        try:
            self.release_relative_root = self.release_root.relative_to(self.repo_root).as_posix()
        except ValueError as error:
            raise ValueError("Release root must be inside the repository") from error
        self.question_path = self.release_root / f"questions/{self.split}.{language}.jsonl"
        self.gold_path = self.release_root / f"gold/answers.{language}.jsonl"
        self._gold_answers = self._load_gold() if include_gold else None
        self._records_cache: list[QaSourceRecord] | None = None

    def datasets(self) -> list[str]:
        return sorted({record.dataset for record in self._records()})

    def qa_source_digest(self) -> str:
        return sha256_file(self.question_path)

    def iter_records(self, datasets: Iterable[str] | None = None) -> Iterator[QaSourceRecord]:
        selected = set(datasets or [])
        for record in self._records():
            if not selected or record.dataset in selected:
                yield record

    def select_records(
        self,
        *,
        datasets: Iterable[str],
        splits: Iterable[str],
        protocols: Iterable[str],
        stages: Iterable[str],
        video_ids: Iterable[str] | None = None,
        max_videos: int | None = None,
        response_types: Iterable[str] = ("single_choice", "numeric_interval"),
    ) -> list[QaSourceRecord]:
        dataset_set = set(datasets)
        split_set = set(splits)
        protocol_set = set(protocols)
        stage_set = set(stages)
        video_set = set(video_ids or [])
        response_set = set(response_types)
        records = [
            record
            for record in self.iter_records(dataset_set)
            if record.split in split_set
            and str(record.data["protocol"]) in protocol_set
            and record_stage(record.data) in stage_set
            and str(record.data["response_type"]) in response_set
            and (not video_set or str(record.data["video_id"]) in video_set)
        ]
        if max_videos is not None:
            selected_videos = sorted({str(record.data["video_id"]) for record in records})[:max_videos]
            records = [record for record in records if str(record.data["video_id"]) in set(selected_videos)]
        records.sort(key=lambda record: (record.dataset, str(record.data["video_id"]), int(record.data.get("step", 0)), record.qa_id))
        return records

    def records_by_qa_id(self, datasets: Iterable[str] | None = None) -> dict[str, QaSourceRecord]:
        records = self.iter_records(datasets)
        result: dict[str, QaSourceRecord] = {}
        for record in records:
            if record.qa_id in result:
                raise ValueError(f"Duplicate release qa_id: {record.qa_id}")
            result[record.qa_id] = record
        return result

    def _records(self) -> list[QaSourceRecord]:
        if self._records_cache is not None:
            return self._records_cache
        if not self.question_path.is_file():
            raise FileNotFoundError(f"Release questions are missing: {self.question_path}")
        records: list[QaSourceRecord] = []
        with self.question_path.open("rb") as handle:
            for line_number, raw_line in enumerate(handle, 1):
                if not raw_line.strip():
                    continue
                row = json.loads(raw_line.decode("utf-8"))
                if not isinstance(row, dict):
                    raise ValueError(f"Release question is not an object: {self.question_path}:{line_number}")
                if row.get("split") != self.split:
                    raise ValueError(f"Release question is not in {self.split} split: {row.get('qa_id')}")
                data = dict(row)
                if self._gold_answers is not None:
                    try:
                        data.update(self._gold_answers[str(row["qa_id"])])
                    except KeyError as error:
                        raise ValueError(f"Release gold is missing QA: {row['qa_id']}") from error
                data["video_id"] = str(row["sample_id"])
                # The legacy runner resolves stage through skill/forecast_step/cot.
                data["skill"] = str(row["stage"])
                stage = str(row["stage"])
                stage_index = {
                    "S1": 1,
                    "S2": 2,
                    "S3": 3,
                    "S4": 4,
                    "S5": 5,
                    "W1": 1,
                    "W2": 2,
                    "W3": 3,
                }.get(stage)
                if stage_index is None:
                    raise ValueError(f"Unsupported release stage: {stage}")
                # Reconstruct the small legacy chain metadata required by the
                # conditioned runner without exposing any evaluator-only gold.
                data["cot"] = {
                    "stage": stage,
                    "stage_index": stage_index,
                    "stage_item_index": 0,
                    "output_key": str(row["qa_id"]),
                    "propagate_answer": str(row.get("response_type")) != "free_text",
                    "state_projection": dict(row["state_projection"]),
                }
                data["query"] = {
                    "frame": int((row.get("input") or {}).get("query_frame", 0)),
                    "end_of_stream": bool((row.get("input") or {}).get("end_of_stream", False)),
                    "source_end_known": bool((row.get("input") or {}).get("source_end_known", False)),
                    "sampled_frame_indices": list((row.get("input") or {}).get("frame_indices") or []),
                }
                records.append(
                    QaSourceRecord(
                        dataset=str(row["dataset_id"]),
                        split=self.split,
                        source_path=self.question_path,
                        line_number=line_number,
                        source_digest=source_record_digest(raw_line),
                        data=data,
                    )
                )
        self._records_cache = records
        return records

    def _load_gold(self) -> dict[str, dict[str, Any]]:
        if not self.gold_path.is_file():
            raise FileNotFoundError(f"Release gold answers are missing: {self.gold_path}")
        answers: dict[str, dict[str, Any]] = {}
        with self.gold_path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict) or "qa_id" not in row:
                    raise ValueError(f"Invalid release gold row: {self.gold_path}:{line_number}")
                qa_id = str(row["qa_id"])
                if qa_id in answers:
                    raise ValueError(f"Duplicate release gold QA: {qa_id}")
                answers[qa_id] = row
        return answers


class ReleaseP3Loader:
    """Expose release-owned P3 protocols without using internal annotations."""

    benchmark_version = "1.5"

    def __init__(
        self,
        repo_root: Path,
        release_root: Path,
        language: str = "en",
        *,
        include_gold: bool = False,
        allowed_statuses: Iterable[str] = ("final",),
        verified_manifest: dict[str, Any] | None = None,
    ) -> None:
        if language != "en":
            raise ValueError("Active P3 release runs are English-only")
        self.repo_root = repo_root.resolve()
        self.release_root = release_root.resolve()
        self.language = language
        if verified_manifest is None:
            self.manifest = load_verified_release_manifest(
                self.release_root, allowed_statuses=allowed_statuses
            )
        else:
            current = json.loads(
                (self.release_root / "release.json").read_text(encoding="utf-8")
            )
            if current != verified_manifest or current.get("release_status") not in set(
                allowed_statuses
            ):
                raise ValueError("Reused verified release manifest differs from the P3 release")
            self.manifest = verified_manifest
        if self.manifest.get("split") != "test":
            raise ValueError("Active P3 release runs require the test split")
        self.split = "test"
        self.protocol_path = self.release_root / "protocols/p3.en.jsonl"
        self.gold_path = self.release_root / "gold/p3_events.jsonl"
        self._gold = self._load_gold() if include_gold else {}
        self._sources: list[P3InstanceSource] | None = None

    def source_digest(self) -> str:
        return sha256_file(self.protocol_path)

    def datasets(self) -> list[str]:
        return sorted({source.dataset for source in self.iter_instances()})

    def iter_instances(
        self, datasets: Iterable[str] | None = None
    ) -> Iterator[P3InstanceSource]:
        selected = set(datasets or [])
        for source in self._load_sources():
            if not selected or source.dataset in selected:
                yield source

    def select_instances(
        self,
        *,
        p3_ids: Iterable[str],
        datasets: Iterable[str] | None = None,
    ) -> list[P3InstanceSource]:
        requested = list(dict.fromkeys(str(value) for value in p3_ids))
        if not requested:
            return []
        by_id = {
            source.instance_id: source for source in self.iter_instances(datasets)
        }
        missing = [value for value in requested if value not in by_id]
        if missing:
            raise ValueError(f"Selection contains unknown release P3 IDs: {missing[:5]}")
        return [by_id[value] for value in requested]

    def _load_sources(self) -> list[P3InstanceSource]:
        if self._sources is not None:
            return self._sources
        rows: list[P3InstanceSource] = []
        seen: set[str] = set()
        with self.protocol_path.open("rb") as handle:
            for line_number, raw_line in enumerate(handle, 1):
                if not raw_line.strip():
                    continue
                row = json.loads(raw_line.decode("utf-8"))
                if not isinstance(row, dict):
                    raise ValueError(
                        f"Release P3 row is not an object: {self.protocol_path}:{line_number}"
                    )
                p3_id = str(row["p3_id"])
                if p3_id in seen:
                    raise ValueError(f"Duplicate release P3 ID: {p3_id}")
                seen.add(p3_id)
                data = {
                    "schema_version": "p3_instance.release.v1",
                    "p3_instance_id": p3_id,
                    "video_id": str(row["sample_id"]),
                    "dataset_id": str(row["dataset_id"]),
                    "split": "test",
                    "evaluation_type": str(row["evaluation_type"]),
                    "event_type": str(row["event_type"]),
                    "trigger_policy_id": f"release:{row['event_type']}",
                    "trigger_policy_type": str(row["trigger_policy_type"]),
                    "event_gate": dict(row["event_gate"]),
                    "stream": dict(row["stream"]),
                    "execution_tracks": dict(row["execution_tracks"]),
                    "s_chain_template_ids": list(row["s_chain_template_ids"]),
                }
                if self._gold:
                    try:
                        data["gold_event"] = dict(self._gold[p3_id])
                    except KeyError as error:
                        raise ValueError(f"Release P3 gold is missing: {p3_id}") from error
                rows.append(
                    P3InstanceSource(
                        dataset=str(row["dataset_id"]),
                        split="test",
                        source_path=self.protocol_path,
                        line_number=line_number,
                        source_digest=source_record_digest(raw_line),
                        data=data,
                    )
                )
        self._sources = rows
        return rows

    def _load_gold(self) -> dict[str, dict[str, Any]]:
        result: dict[str, dict[str, Any]] = {}
        with self.gold_path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                p3_id = str(row["p3_id"])
                if p3_id in result:
                    raise ValueError(f"Duplicate P3 gold ID: {p3_id}")
                result[p3_id] = {
                    "status": str(row["status"]),
                    "confirmation_frame": row.get("confirmation_frame"),
                    "event_start_frame": row.get("event_start_frame"),
                    "event_end_frame": row.get("event_end_frame"),
                    "valid_detection_window": row.get("valid_detection_window"),
                }
        return result


class ReleaseFrameStore:
    """Resolve P3 frame media strictly from a verified release manifest."""

    def __init__(
        self,
        *,
        repo_root: Path,
        release_root: Path,
        verified_manifest: dict[str, Any],
        runtime_asset_root: Path | None = None,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.release_root = release_root.resolve()
        self.runtime_asset_root = (
            runtime_asset_root.resolve() if runtime_asset_root is not None else None
        )
        self._asset_digest_cache: dict[str, str] = {}
        current = json.loads(
            (self.release_root / "release.json").read_text(encoding="utf-8")
        )
        if current != verified_manifest:
            raise ValueError("Release frame store manifest is not the verified manifest")
        self.release_prefix = self.release_root.relative_to(self.repo_root).as_posix()
        self.samples = {
            str(row["sample_id"]): row
            for row in _read_release_jsonl(self.release_root / "manifests/samples.jsonl")
        }
        frame_rows = _read_release_jsonl(
            self.release_root / "manifests/frames.jsonl"
        )
        self.frames = {
            (str(row["sample_id"]), int(row["frame_index"])): row
            for row in frame_rows
        }
        if len(self.frames) != len(frame_rows):
            raise ValueError("Release frame manifest contains duplicate frame identities")

    def frame_media(
        self,
        *,
        dataset: str,
        video_id: str,
        frame_index: int,
        role: str,
        sequence_index: int,
        relative_timestamp_seconds: float | None,
    ) -> dict[str, Any]:
        row = self.frame(dataset, video_id, frame_index)
        return {
            "media_id": f"{video_id}__frame_{frame_index:06d}",
            "path": f"{self.release_prefix}/{row['path']}",
            "content_digest": str(row["sha256"]),
            "mime_type": "image/png",
            "role": role,
            "sequence_index": sequence_index,
            "upload_name": f"frame_{sequence_index:06d}.png",
            "frame_index": frame_index,
            "choice_id": None,
            "relative_timestamp_seconds": relative_timestamp_seconds,
        }

    def frame(self, dataset: str, video_id: str, frame_index: int) -> dict[str, Any]:
        sample = self.samples.get(video_id)
        if sample is None or sample.get("dataset_id") != dataset:
            raise ValueError(f"Release sample identity mismatch: {dataset}/{video_id}")
        try:
            row = dict(self.frames[(video_id, int(frame_index))])
        except KeyError as error:
            raise FileNotFoundError(
                f"Release frame is missing: {video_id}:{frame_index}"
            ) from error
        row["timestamp_sec"] = None
        return row

    def asset_media(
        self,
        *,
        stored_path: str,
        media_id: str,
        role: str,
        sequence_index: int,
        upload_name: str,
        frame_index: int | None,
        choice_id: str | None,
        relative_timestamp_seconds: float | None = None,
    ) -> dict[str, Any]:
        relative = Path(stored_path)
        if relative.is_absolute() or ".." in relative.parts or "\\" in stored_path:
            raise ValueError(f"Unsafe release runtime asset path: {stored_path}")
        target = (self.repo_root / relative).resolve()
        allowed_roots = [self.release_root]
        if self.runtime_asset_root is not None:
            allowed_roots.append(self.runtime_asset_root)
        if not any(_path_is_within(target, root) for root in allowed_roots):
            raise ValueError(f"Release runtime asset is outside the sealed roots: {stored_path}")
        if not target.is_file():
            raise FileNotFoundError(f"Release runtime asset is missing: {target}")
        suffix = target.suffix.lower()
        mime_types = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}
        if suffix not in mime_types:
            raise ValueError(f"Unsupported release runtime asset type: {stored_path}")
        digest = self._asset_digest_cache.get(stored_path)
        if digest is None:
            digest = sha256_file(target)
            self._asset_digest_cache[stored_path] = digest
        return {
            "media_id": media_id,
            "path": relative.as_posix(),
            "content_digest": digest,
            "mime_type": mime_types[suffix],
            "role": role,
            "sequence_index": sequence_index,
            "upload_name": upload_name,
            "frame_index": frame_index,
            "choice_id": choice_id,
            "relative_timestamp_seconds": relative_timestamp_seconds,
        }


def _read_release_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"Release row is not an object: {path}:{line_number}")
            rows.append(value)
    return rows


def _path_is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root.resolve())
    except ValueError:
        return False
    return True


class TestReleaseInputCompiler:
    """Compile release-relative model inputs into the normal EvalItem contract."""

    def __init__(
        self,
        *,
        repo_root: Path,
        release_root: Path,
        run_config: dict[str, Any],
        prompt_template: PromptTemplate,
        verified_manifest: dict[str, Any] | None = None,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.release_root = release_root.resolve()
        expected_status = run_config.get("benchmark", {}).get("release_status")
        manifest = verified_manifest
        if manifest is None:
            manifest = load_verified_release_manifest(
                self.release_root,
                allowed_statuses=(str(expected_status),),
            )
        else:
            current = json.loads(
                (self.release_root / "release.json").read_text(encoding="utf-8")
            )
            if manifest != current or manifest.get("release_status") != expected_status:
                raise ValueError("Reused verified release manifest differs from the release")
        identity = run_config.get("benchmark", {}).get("identity", {})
        if run_config.get("benchmark", {}).get("version") != "1.5" or identity.get("data_release_digest") != manifest["data_release_digest"]:
            raise ValueError("Run identity does not match the verified 1.5 release")
        self.run_config = run_config
        self.prompt_template = prompt_template
        self.release_prefix = self.release_root.relative_to(self.repo_root).as_posix()
        self._digest_cache: dict[str, str] = {}

    def compile_records(self, records: Iterable[QaSourceRecord]) -> list[dict[str, Any]]:
        return [self.compile_record(record) for record in records]

    def compile_record(self, record: QaSourceRecord) -> dict[str, Any]:
        row = record.data
        question_input = dict(row.get("input") or {})
        protocol = str(row["protocol"])
        permutation = self._permutation(row)
        reasoning_mode = str(self.run_config["prompt"]["reasoning_mode"])
        if protocol == "P4" and reasoning_mode == "gold_conditioned":
            raise ValueError("P4 supports only direct and model_conditioned reasoning modes")
        item_id = f"{row['qa_id']}::causal_video::{reasoning_mode}"
        media = self._media(row, question_input, item_id, permutation)
        item = {
            "schema_version": "1.1",
            "item_id": item_id,
            "qa_id": str(row["qa_id"]),
            "routing": {
                "dataset": record.dataset,
                "split": record.split,
                "protocol": protocol,
                "stage": str(row["stage"]),
                "chain_id": str(row["chain_id"]),
                "query_frame": int(question_input.get("query_frame", 0)),
            },
            "model_input": {
                "response_type": str(row["response_type"]),
                "question": str(row["question"]),
                "choices": permutation.displayed_choices,
                "media": media,
                "visibility": {
                    "end_of_stream": bool(question_input.get("end_of_stream", False)),
                    "source_end_known": bool(question_input.get("source_end_known", False)),
                    "observed_until_frame": int(question_input.get("query_frame", 0)),
                    "time_metadata_visible_to_model": False,
                },
                "conditioned_context": None,
            },
            "audit": {
                "prompt_template_id": self.prompt_template.template_id,
                "input_condition": "causal_video",
                "reasoning_mode": reasoning_mode,
                "choice_permutation_id": permutation.permutation_id,
                "input_digest": "0" * 64,
                "source_record_digest": record.source_digest,
                "conditioned_context_digest": None,
            },
        }
        prompt = self.prompt_template.render(item)
        item["audit"]["input_digest"] = canonical_digest({
            "schema_version": item["schema_version"],
            "item_id": item["item_id"],
            "qa_id": item["qa_id"],
            "routing": item["routing"],
            "prompt": prompt,
            "media": [
                {key: entry[key] for key in ("media_id", "content_digest", "mime_type", "role", "sequence_index", "upload_name", "frame_index", "choice_id", "relative_timestamp_seconds")}
                for entry in media
            ],
            "input_condition": "causal_video",
            "reasoning_mode": reasoning_mode,
            "prompt_template_id": self.prompt_template.template_id,
            "prompt_template_digest": self.prompt_template.digest,
            "choice_permutation_id": permutation.permutation_id,
            "conditioned_context": None,
            "conditioned_context_digest": None,
        })
        validate_contract(self.repo_root, "eval_item", item)
        return item

    def _permutation(self, row: dict[str, Any]) -> ChoicePermutation:
        policy = self.run_config["input_policy"]["choice_permutation"]
        if str(row.get("response_type")) == "free_text":
            return ChoicePermutation(
                permutation_id=canonical_digest({"qa_id": row["qa_id"], "free_text": True}),
                source_to_display={}, display_to_source={}, displayed_choices={},
            )
        return build_choice_permutation(
            row,
            benchmark_version="1.5",
            enabled=bool(policy["enabled"]),
            algorithm=str(policy["algorithm"]),
            version=str(policy["version"]),
            global_seed=str(policy["global_seed"]),
        )

    def _media(
        self,
        row: dict[str, Any],
        question_input: dict[str, Any],
        item_id: str,
        permutation: ChoicePermutation,
    ) -> list[dict[str, Any]]:
        media: list[dict[str, Any]] = []
        video_path = question_input.get("video_path")
        if video_path:
            media.append(self._entry(item_id, str(video_path), "video/mp4", "current", len(media), None, None, "video.mp4"))
        frame_paths = list(question_input.get("frame_paths") or [])
        for index, path in enumerate(frame_paths):
            role = "current" if index == len(frame_paths) - 1 else "history"
            frame_index = (question_input.get("frame_indices") or [])[index] if index < len(question_input.get("frame_indices") or []) else None
            media.append(self._entry(item_id, str(path), "image/png", role, len(media), frame_index, None, f"frame_{index:06d}.png"))
        if row.get("reference_asset"):
            media.append(self._entry(item_id, str(row["reference_asset"]), "image/png", "reference", len(media), None, None, "reference.png"))
        choice_assets = row.get("choice_assets") or {}
        if choice_assets:
            missing = set(permutation.display_to_source.values()) - set(choice_assets)
            if missing:
                raise ValueError(f"Release choice assets are missing options: {sorted(missing)}")
            for display_id in sorted(permutation.display_to_source):
                source_id = permutation.display_to_source[display_id]
                media.append(self._entry(item_id, str(choice_assets[source_id]), "image/png", "choice", len(media), None, display_id, f"choice_{display_id}.png"))
        return media

    def _entry(self, item_id: str, release_path: str, mime_type: str, role: str, sequence_index: int, frame_index: Any, choice_id: str | None, upload_name: str) -> dict[str, Any]:
        relative = Path(release_path)
        if relative.is_absolute() or ".." in relative.parts or "\\" in release_path:
            raise ValueError(f"Unsafe release media path: {release_path}")
        target = self.release_root.joinpath(*relative.parts)
        if not target.is_file():
            raise FileNotFoundError(f"Release media is missing: {target}")
        cache_key = relative.as_posix()
        digest = self._digest_cache.get(cache_key)
        if digest is None:
            digest = sha256_file(target)
            self._digest_cache[cache_key] = digest
        return {
            "media_id": f"{item_id}__media_{sequence_index}",
            "path": f"{self.release_prefix}/{relative.as_posix()}",
            "content_digest": digest,
            "mime_type": mime_type,
            "role": role,
            "sequence_index": sequence_index,
            "upload_name": upload_name,
            "frame_index": None if frame_index is None else int(frame_index),
            "choice_id": choice_id,
            "relative_timestamp_seconds": None,
        }


# New code uses generic names; the old names remain import-compatible.
ReleaseLoader = TestReleaseLoader
ReleaseInputCompiler = TestReleaseInputCompiler
