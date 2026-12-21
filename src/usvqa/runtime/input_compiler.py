"""Compile evaluator-owned QA rows into gold-free model runtime items."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

from usvqa.eval.prompts import PromptTemplate
from usvqa.qa.semantic_state import validate_state_projection

from .benchmark_loader import QaSourceRecord, record_stage
from .frame_store import FrameStore
from .hashing import canonical_digest
from .permutation import ChoicePermutation, build_choice_permutation
from .sampling import deterministic_shuffle, uniform_frame_indices
from .schemas import validate_contract
from .visibility import audit_eval_item
from .video_store import VideoStore, variant_for_query


SUPPORTED_PROTOCOLS = {"P1", "P2", "P3", "P4"}
SUPPORTED_CONDITIONS = {"causal_video", "text_only", "single_frame", "shuffled_frames"}
PROTOCOL_TRANSPORT = {
    "P1": "native_video",
    "P2": "native_video",
    "P3": "multi_image",
    "P4": "multi_image",
}


class InputCompiler:
    def __init__(
        self,
        *,
        repo_root: Path,
        run_config: dict[str, Any],
        prompt_template: PromptTemplate,
        frame_store: FrameStore | None = None,
        video_store: VideoStore | None = None,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.run_config = run_config
        self.prompt_template = prompt_template
        self.frame_store = frame_store or FrameStore(self.repo_root)
        self.video_store = video_store or VideoStore(self.repo_root)
        validate_contract(self.repo_root, "run_config", run_config)
        prompt_config = run_config["prompt"]
        if prompt_config["template_id"] != prompt_template.template_id:
            raise ValueError("Prompt template ID differs from RunConfig")
        if prompt_config["template_digest"] != prompt_template.digest:
            raise ValueError("Prompt template content digest differs from RunConfig")
        if prompt_config["language"] != prompt_template.language:
            raise ValueError("Prompt template language differs from RunConfig")
        self.reasoning_mode = str(prompt_config["reasoning_mode"])

    def compile_records(self, records: Iterable[QaSourceRecord]) -> list[dict[str, Any]]:
        return [self.compile_record(record) for record in records]

    def compile_record(self, record: QaSourceRecord) -> dict[str, Any]:
        row = record.data
        protocol = str(row["protocol"])
        if protocol not in SUPPORTED_PROTOCOLS:
            raise NotImplementedError(f"Protocol {protocol} requires a dedicated runner")
        if protocol == "P1" and record_stage(row) == "S5":
            raise ValueError("P1 S5 has been removed; P1 must end at S4")
        if protocol == "P4" and self.reasoning_mode == "gold_conditioned":
            raise ValueError("P4 supports only direct and model_conditioned reasoning modes")
        if self.reasoning_mode != "direct":
            validate_state_projection(row)
        response_type = str(row.get("response_type"))
        if response_type == "free_text":
            raise ValueError("Free-text runtime input is not enabled in benchmark v1.4")
        if protocol == "P3" and row.get("execution_track") not in {
            "model_triggered",
            "gold_triggered",
        }:
            raise NotImplementedError(
                "P3 QA must be materialized for an explicit execution track before compilation"
            )
        configured_transport = str(self.run_config["model"].get("input_transport"))
        if protocol in {"P1", "P2"} and configured_transport != "native_video":
            raise ValueError(
                f"Benchmark v1.4 {protocol} requires native_video input; "
                f"model declares {configured_transport!r}"
            )
        condition = str(self.run_config["input_policy"]["condition"])
        if condition not in SUPPORTED_CONDITIONS:
            raise NotImplementedError(f"Input condition is not implemented in Phase 1: {condition}")
        if protocol in {"P1", "P2"} and condition != "causal_video":
            raise ValueError(f"Benchmark v1.4 {protocol} requires causal_video input condition")
        permutation = self._response_permutation(row)
        item_id = f"{row['qa_id']}::{condition}::{self.reasoning_mode}"
        media = self._compile_media(record, item_id, permutation, condition)
        query = row["query"]
        text_only = condition == "text_only"
        item = {
            "schema_version": "1.1",
            "item_id": item_id,
            "qa_id": str(row["qa_id"]),
            "routing": {
                "dataset": record.dataset,
                "split": record.split,
                "protocol": protocol,
                "stage": record_stage(row),
                "chain_id": str(row["chain_id"]),
                "query_frame": int(query["frame"]),
            },
            "model_input": {
                "response_type": response_type,
                "question": str(row["question"]),
                "choices": permutation.displayed_choices,
                "media": media,
                "visibility": {
                    "end_of_stream": False if text_only else bool(query.get("end_of_stream", False)),
                    "source_end_known": False if text_only else bool(query.get("source_end_known", False)),
                    "observed_until_frame": None if text_only else int(query["frame"]),
                    "time_metadata_visible_to_model": False
                    if text_only
                    else bool(query.get("time_metadata_visible_to_model", False)),
                },
                "conditioned_context": None,
            },
            "audit": {
                "prompt_template_id": self.prompt_template.template_id,
                "input_condition": condition,
                "reasoning_mode": self.reasoning_mode,
                "choice_permutation_id": permutation.permutation_id,
                "input_digest": "0" * 64,
                "source_record_digest": record.source_digest,
                "conditioned_context_digest": None,
            },
        }
        prompt = self.prompt_template.render(item)
        item["audit"]["input_digest"] = compute_input_digest(
            item,
            prompt=prompt,
            prompt_template_digest=self.prompt_template.digest,
        )
        validate_contract(self.repo_root, "eval_item", item)
        audit_errors = audit_eval_item(item, row, repo_root=self.repo_root)
        if audit_errors:
            raise ValueError(f"EvalItem audit failed for {record.qa_id}: " + "; ".join(audit_errors))
        return item

    def _permutation(self, row: dict[str, Any]) -> ChoicePermutation:
        policy = self.run_config["input_policy"]["choice_permutation"]
        return build_choice_permutation(
            row,
            benchmark_version=str(self.run_config["benchmark"]["version"]),
            enabled=bool(policy["enabled"]),
            algorithm=str(policy["algorithm"]),
            version=str(policy["version"]),
            global_seed=str(policy["global_seed"]),
        )

    def _response_permutation(self, row: dict[str, Any]) -> ChoicePermutation:
        if row.get("response_type") != "free_text":
            return self._permutation(row)
        permutation_id = canonical_digest(
            {
                "benchmark_version": str(self.run_config["benchmark"]["version"]),
                "qa_id": str(row["qa_id"]),
                "response_type": "free_text",
                "choice_permutation": "not_applicable",
            }
        )
        return ChoicePermutation(
            permutation_id=permutation_id,
            source_to_display={},
            display_to_source={},
            displayed_choices={},
        )

    def _compile_media(
        self,
        record: QaSourceRecord,
        item_id: str,
        permutation: ChoicePermutation,
        condition: str,
    ) -> list[dict[str, Any]]:
        if condition == "text_only":
            return []
        row = record.data
        protocol = str(row["protocol"])
        query = row["query"]
        media: list[dict[str, Any]] = []
        query_frame = int(query["frame"])
        required_transport = PROTOCOL_TRANSPORT[protocol]
        use_native_video = condition == "causal_video" and required_transport == "native_video"
        if use_native_video:
            media.append(
                self.video_store.video_media(
                    dataset=record.dataset,
                    video_id=str(row["video_id"]),
                    variant=variant_for_query(protocol, query),
                    role="current",
                    sequence_index=0,
                    frame_index=query_frame,
                )
            )
        else:
            frame_indices = self._frame_indices(row, condition)
            for sequence_index, frame_index in enumerate(frame_indices):
                shuffled = condition == "shuffled_frames"
                media.append(
                    self.frame_store.frame_media(
                        dataset=record.dataset,
                        video_id=str(row["video_id"]),
                        frame_index=frame_index,
                        role="current"
                        if (shuffled and sequence_index == len(frame_indices) - 1)
                        or (not shuffled and frame_index == query_frame)
                        else "history",
                        sequence_index=sequence_index,
                        relative_timestamp_seconds=None,
                    )
                )
        reference_asset = row.get("reference_asset")
        if reference_asset:
            suffix = Path(str(reference_asset)).suffix.lower()
            frame_index = _numeric_stem(str(reference_asset))
            media.append(
                self.frame_store.asset_media(
                    stored_path=str(reference_asset),
                    media_id=f"{item_id}__reference",
                    role="reference",
                    sequence_index=len(media),
                    upload_name=f"reference{suffix}",
                    frame_index=frame_index,
                    choice_id=None,
                )
            )
        choice_assets = row.get("choice_assets")
        if choice_assets is not None:
            if not isinstance(choice_assets, dict) or set(choice_assets) != set(row["choices"]):
                raise ValueError(f"choice_assets do not match choices: {row['qa_id']}")
            for display_id in sorted(permutation.display_to_source):
                source_id = permutation.display_to_source[display_id]
                stored_path = str(choice_assets[source_id])
                suffix = Path(stored_path).suffix.lower()
                media.append(
                    self.frame_store.asset_media(
                        stored_path=stored_path,
                        media_id=f"{item_id}__choice_{display_id}",
                        role="choice",
                        sequence_index=len(media),
                        upload_name=f"choice_{display_id}{suffix}",
                        frame_index=None,
                        choice_id=display_id,
                    )
                )
        return media

    def _frame_indices(self, row: dict[str, Any], condition: str) -> list[int]:
        protocol = str(row["protocol"])
        query = row["query"]
        query_frame = int(query["frame"])
        if protocol == "P3":
            indices = list(range(0, query_frame + 1))
        elif protocol == "P4":
            indices = [int(value) for value in query.get("sampled_frame_indices") or []]
            if not indices or indices[-1] != query_frame:
                raise ValueError(f"P4 sampled frames must end at query.frame: {row['qa_id']}")
        else:
            count_key = {
                "P1": "p1_frame_count",
                "P2": "p2_frame_count",
                "P3": "p3_frame_count",
            }[protocol]
            policy = self.run_config["input_policy"]
            count = int(policy.get(count_key, policy["p2_frame_count"]))
            start = int(query.get("visible_frame_start", 0))
            indices = uniform_frame_indices(start, query_frame, count)
        if condition == "single_frame":
            return [query_frame]
        if condition == "shuffled_frames":
            return deterministic_shuffle(
                indices,
                seed=int(self.run_config["random_seed"]),
                item_id=str(row["qa_id"]),
            )
        return indices


def compute_input_digest(
    item: dict[str, Any],
    *,
    prompt: str,
    prompt_template_digest: str,
) -> str:
    media = [
        {
            key: entry[key]
            for key in (
                "media_id",
                "content_digest",
                "mime_type",
                "role",
                "sequence_index",
                "upload_name",
                "frame_index",
                "choice_id",
                "relative_timestamp_seconds",
            )
        }
        for entry in item["model_input"]["media"]
    ]
    payload = {
        "schema_version": item["schema_version"],
        "item_id": item["item_id"],
        "qa_id": item["qa_id"],
        "routing": item["routing"],
        "prompt": prompt,
        "media": media,
        "input_condition": item["audit"]["input_condition"],
        "reasoning_mode": item["audit"]["reasoning_mode"],
        "prompt_template_id": item["audit"]["prompt_template_id"],
        "prompt_template_digest": prompt_template_digest,
        "choice_permutation_id": item["audit"]["choice_permutation_id"],
        "conditioned_context": item["model_input"]["conditioned_context"],
        "conditioned_context_digest": item["audit"]["conditioned_context_digest"],
    }
    return canonical_digest(payload)


def _numeric_stem(path: str) -> int | None:
    stem = Path(path).stem
    return int(stem) if stem.isdigit() else None
