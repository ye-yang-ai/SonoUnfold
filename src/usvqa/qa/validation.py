"""Validation rules for benchmark v1.4 QA records."""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import math
import re
from pathlib import Path
from typing import Any

from PIL import Image

from usvqa.paths import repository_path
from usvqa.qa.chains import STAGE_ORDERS, stage_name
from usvqa.qa.semantic_state import validate_state_projection


def _intervals_from_choices(choices: dict[str, Any]) -> list[tuple[float, float]]:
    intervals: list[tuple[float, float]] = []
    for text in choices.values():
        numbers = re.findall(r"-?\d+(?:\.\d+)?", str(text))
        if len(numbers) < 2:
            continue
        lower, upper = float(numbers[0]), float(numbers[1])
        intervals.append((lower, upper))
    return intervals


def validate_qa_records(
    records: list[dict[str, Any]],
    videos: dict[str, dict[str, Any]],
    evidence: dict[str, dict[str, Any]],
    *,
    repo_root: Path,
) -> list[dict[str, Any]]:
    errors: list[dict[str, Any]] = []
    ids: set[str] = set()
    by_chain: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        qa_id = row.get("qa_id")
        if not isinstance(qa_id, str) or not qa_id or qa_id in ids:
            errors.append({"qa_id": qa_id, "message": "qa_id is missing or duplicated"})
        ids.add(qa_id)
        video_id = row.get("video_id")
        video = videos.get(video_id)
        if video is None:
            errors.append({"qa_id": qa_id, "message": "unknown video_id"})
            continue
        if video.get("split") not in {"train", "val", "test"}:
            errors.append({"qa_id": qa_id, "message": "QA video has an unsupported split"})
        protocol = row.get("protocol")
        if not isinstance(row.get("template_id"), str) or not row["template_id"]:
            errors.append({"qa_id": qa_id, "message": "template_id is missing"})
        if protocol not in {"P1", "P2", "P3", "P4"}:
            errors.append({"qa_id": qa_id, "message": "invalid protocol"})
        if protocol == "P1":
            if row.get("skill") not in {"S1", "S2", "S3", "S4"}:
                errors.append({"qa_id": qa_id, "message": "P1 requires skill S1-S4; P1 S5 has been removed"})
            if row.get("forecast_step") is not None:
                errors.append({"qa_id": qa_id, "message": "P1 must not define forecast_step"})
        if protocol in {"P2", "P3"}:
            if row.get("skill") not in {"S1", "S2", "S3", "S4", "S5"}:
                errors.append({"qa_id": qa_id, "message": "P2-P3 require skill S1-S5"})
            if row.get("forecast_step") is not None:
                errors.append({"qa_id": qa_id, "message": "P2-P3 must not define forecast_step"})
        if protocol == "P4":
            if row.get("forecast_step") not in {"W1", "W2", "W3"}:
                errors.append({"qa_id": qa_id, "message": "P4 requires forecast_step W1-W3"})
            if row.get("skill") is not None:
                errors.append({"qa_id": qa_id, "message": "P4 must not use skill S1-S5"})
        stage = stage_name(row)
        cot = row.get("cot")
        if not isinstance(cot, dict):
            errors.append({"qa_id": qa_id, "message": "cot stage metadata is missing"})
        else:
            stage_order = STAGE_ORDERS.get(str(protocol), ())
            expected_stage_index = stage_order.index(stage) + 1 if stage in stage_order else None
            if cot.get("stage") != stage or cot.get("stage_index") != expected_stage_index:
                errors.append({"qa_id": qa_id, "message": "cot stage metadata does not match the QA stage"})
            if not isinstance(cot.get("output_key"), str) or not cot["output_key"]:
                errors.append({"qa_id": qa_id, "message": "cot output_key is missing"})
            if not isinstance(cot.get("branch_id"), str) or not cot["branch_id"]:
                errors.append({"qa_id": qa_id, "message": "cot branch_id is missing"})
            if cot.get("propagate_answer") is not True:
                errors.append({"qa_id": qa_id, "message": "every effective stage answer must propagate"})
            if cot.get("within_stage_execution") != "independent" or cot.get("stage_transition") != "barrier":
                errors.append({"qa_id": qa_id, "message": "cot stage execution or barrier policy is invalid"})
            if cot.get("context_policy") != "previous_valid_stage_only":
                errors.append({"qa_id": qa_id, "message": "cot context policy must be previous_valid_stage_only"})
            try:
                validate_state_projection(row)
            except ValueError as error:
                errors.append({"qa_id": qa_id, "message": str(error)})
        response_type = row.get("response_type")
        if response_type not in {"single_choice", "numeric_interval", "free_text"}:
            errors.append(
                {
                    "qa_id": qa_id,
                    "message": "response_type must be single_choice, numeric_interval, or free_text",
                }
            )
        if not isinstance(row.get("question"), str) or not row["question"].strip():
            errors.append({"qa_id": qa_id, "message": "question is empty"})
        if not isinstance(row.get("answer_rule"), str) or not row["answer_rule"].strip():
            errors.append({"qa_id": qa_id, "message": "answer_rule is empty"})
        choices = row.get("choices")
        answer = row.get("answer")
        if response_type in {"single_choice", "numeric_interval"}:
            if not isinstance(choices, dict) or answer not in choices:
                errors.append({"qa_id": qa_id, "message": "answer is not a choice key"})
            elif len(choices) < 2 or len(set(choices.values())) != len(choices):
                errors.append({"qa_id": qa_id, "message": "choice values are missing or duplicated"})
        else:
            errors.append({"qa_id": qa_id, "message": "free_text is not enabled in benchmark v1.4"})
            if choices is not None or answer is not None:
                errors.append({"qa_id": qa_id, "message": "free_text must not expose choices or an answer key"})
            if not isinstance(row.get("reference_answer"), str) or not row["reference_answer"].strip():
                errors.append({"qa_id": qa_id, "message": "free_text reference_answer is missing"})
            rubric = row.get("scoring_rubric")
            if not isinstance(rubric, dict) or not rubric.get("required_conclusion") or not rubric.get("required_evidence"):
                errors.append({"qa_id": qa_id, "message": "free_text scoring_rubric is incomplete"})
        if isinstance(choices, dict) and isinstance(row.get("answer_rule"), str) and (
            "半开区间" in row["answer_rule"] or "half-open interval" in row["answer_rule"]
        ):
            intervals = _intervals_from_choices(choices)
            if len(intervals) != 3:
                errors.append({"qa_id": qa_id, "message": "numeric interval QA must contain three numeric intervals"})
            else:
                widths = {round(upper - lower, 6) for lower, upper in intervals}
                if len(widths) != 1 or any(upper <= lower for lower, upper in intervals):
                    errors.append({"qa_id": qa_id, "message": "numeric intervals have inconsistent width or invalid bounds"})
                ordered = sorted(intervals)
                if any(left[1] > right[0] for left, right in zip(ordered, ordered[1:])):
                    errors.append({"qa_id": qa_id, "message": "numeric intervals overlap"})
        query = row.get("query") or {}
        frame = query.get("frame")
        num_frames = int(video.get("num_frames", 0))
        if not isinstance(frame, int) or frame < 0 or frame >= num_frames:
            errors.append({"qa_id": qa_id, "message": "query.frame is outside video"})
        if protocol == "P1" and frame != num_frames - 1:
            errors.append({"qa_id": qa_id, "message": "P1 query.frame is not the last frame"})
        if protocol == "P1" and query.get("trigger") != "video_end":
            errors.append({"qa_id": qa_id, "message": "P1 query trigger must be video_end"})
        if protocol == "P1" and (query.get("end_of_stream") is not True or query.get("source_end_known") is not True):
            errors.append({"qa_id": qa_id, "message": "P1 must expose EOS and source end"})
        if protocol == "P2" and query.get("checkpoint") not in {"25_percent", "50_percent", "75_percent"}:
            errors.append({"qa_id": qa_id, "message": "P2 query checkpoint is invalid"})
        if protocol == "P2":
            if query.get("end_of_stream") is not False or query.get("source_end_known") is not False:
                errors.append({"qa_id": qa_id, "message": "P2 checkpoint must hide EOS/source end"})
            if query.get("checkpoint_visible_to_model") is not False or query.get("total_frames_visible_to_model") is not False:
                errors.append({"qa_id": qa_id, "message": "P2 must hide checkpoint ratio and total frame count"})
        if protocol in {"P3", "P4"} and not isinstance(query.get("trigger"), str):
            errors.append({"qa_id": qa_id, "message": "P3/P4 query trigger is missing"})
        if protocol == "P3":
            trigger_type = row.get("p3_trigger_type", "streaming_event")
            if trigger_type == "streaming_event":
                execution_track = row.get("execution_track")
                if execution_track != "model_triggered":
                    errors.append({"qa_id": qa_id, "message": "UTEval 1.5 P3 QA must be model-triggered"})
                elif query.get("mode") != "p3_s_chain_anchor" or query.get("frame_role") != "first_model_positive_frame":
                    errors.append({"qa_id": qa_id, "message": "P3 QA must use the model's first-Yes frame"})
                if query.get("end_of_stream") is not False or query.get("source_end_known") is not False:
                    errors.append({"qa_id": qa_id, "message": "streaming P3 must not expose future stream termination"})
            else:
                errors.append({"qa_id": qa_id, "message": "UTEval 1.5 P3 QA must use streaming causal detection"})
            if any(key.startswith("event_gate_") for key in query):
                errors.append({"qa_id": qa_id, "message": "P3 event gate must not be duplicated in an S-chain QA record"})
            if not isinstance(row.get("p3_instance_id"), str) or not row["p3_instance_id"]:
                errors.append({"qa_id": qa_id, "message": "P3 QA is missing p3_instance_id"})
            if not isinstance(row.get("trigger_policy_id"), str) or not row["trigger_policy_id"]:
                errors.append({"qa_id": qa_id, "message": "P3 QA is missing trigger_policy_id"})
            if not isinstance(row.get("trigger_event_id"), str) or not row["trigger_event_id"]:
                errors.append({"qa_id": qa_id, "message": "P3 QA is missing trigger_event_id"})
        if protocol == "P4":
            horizon = query.get("forecast_frame_count")
            if query.get("mode") != "future_forecast" or not isinstance(horizon, int) or horizon <= 0:
                errors.append({"qa_id": qa_id, "message": "P4 requires a positive future forecast horizon"})
            if query.get("end_of_stream") is not False or query.get("source_end_known") is not False:
                errors.append({"qa_id": qa_id, "message": "P4 must not expose EOS/source end"})
            history = query.get("history_frame_count")
            sampled = query.get("sampled_frame_indices")
            if query.get("input_policy") != "fixed_history_window":
                errors.append({"qa_id": qa_id, "message": "P4 must use fixed_history_window input"})
            if query.get("time_basis") != "frame_index":
                errors.append({"qa_id": qa_id, "message": "P4 model-visible time basis must be frame_index"})
            if not isinstance(history, int) or history <= 0:
                errors.append({"qa_id": qa_id, "message": "P4 history frame count is missing or invalid"})
            selection = row.get("p4_selection")
            if not isinstance(selection, dict) or selection.get("time_basis") != "benchmark_clock":
                errors.append({"qa_id": qa_id, "message": "P4 selection must use the benchmark clock"})
            else:
                source_audit = selection.get("source_time_audit")
                if not isinstance(source_audit, dict) or source_audit.get("role") != "audit_only":
                    errors.append({"qa_id": qa_id, "message": "P4 source time must be marked audit-only"})
            expected_count = history if isinstance(history, int) else None
            if not isinstance(sampled, list) or not sampled or any(not isinstance(value, int) for value in sampled):
                errors.append({"qa_id": qa_id, "message": "P4 sampled_frame_indices is missing or invalid"})
            else:
                if expected_count is not None and len(sampled) != expected_count:
                    errors.append({"qa_id": qa_id, "message": "P4 sampled frame count does not match history_frame_count"})
                if sampled != sorted(set(sampled)) or sampled[-1] != frame:
                    errors.append({"qa_id": qa_id, "message": "P4 sampled frames must be unique, chronological, and end at query.frame"})
                if (
                    expected_count is not None
                    and isinstance(frame, int)
                    and sampled != list(range(frame - expected_count + 1, frame + 1))
                ):
                    errors.append({"qa_id": qa_id, "message": "P4 benchmark-clock history must use consecutive frames"})
                if query.get("visible_frame_start") != sampled[0] or query.get("visible_frame_end") != frame:
                    errors.append({"qa_id": qa_id, "message": "P4 visible frame bounds disagree with sampled frames"})
            if query.get("time_metadata_visible_to_model") is not False:
                errors.append({"qa_id": qa_id, "message": "P4 second-based time metadata must be hidden from the model"})
            if query.get("future_gold_visibility") != "evaluator_only":
                errors.append({"qa_id": qa_id, "message": "P4 future gold must be evaluator-only"})
            if isinstance(frame, int):
                if isinstance(history, int) and frame - history + 1 < 0:
                    errors.append({"qa_id": qa_id, "message": "P4 history window is incomplete"})
                if isinstance(horizon, int) and frame + horizon >= num_frames:
                    errors.append({"qa_id": qa_id, "message": "P4 future window is incomplete"})

        if protocol == "P4":
            answer_ids = row.get("observed_evidence_ids")
            if not isinstance(answer_ids, list) or not answer_ids:
                errors.append({"qa_id": qa_id, "message": "P4 observed_evidence_ids is empty"})
            if row.get("answer_evidence_ids") is not None:
                errors.append({"qa_id": qa_id, "message": "P4 must separate observed and future evidence"})
        else:
            answer_ids = row.get("answer_evidence_ids")
            if not isinstance(answer_ids, list) or not answer_ids:
                errors.append({"qa_id": qa_id, "message": "answer_evidence_ids is empty"})
        evidence_at_query = False
        for evidence_id in answer_ids if isinstance(answer_ids, list) else []:
            item = evidence.get(evidence_id)
            if item is None:
                errors.append({"qa_id": qa_id, "message": "unknown answer evidence", "evidence_id": evidence_id})
                continue
            if item.get("video_id") != video_id:
                errors.append({"qa_id": qa_id, "message": "answer evidence belongs to another video"})
            end = item.get("frame_end")
            start = item.get("frame_start")
            if start == frame or end == frame:
                evidence_at_query = True
            uniform = bool(item.get("annotation", {}).get("temporal_resolution") == "video_uniform")
            if protocol in {"P2", "P3", "P4"} and end is not None and end > frame and not uniform:
                errors.append({"qa_id": qa_id, "message": "answer evidence is after query.frame"})
        if protocol == "P3" and row.get("skill") != "S1" and not evidence_at_query:
            errors.append({"qa_id": qa_id, "message": "P3 has no answer evidence at query.frame"})

        if protocol == "P4":
            future_ids = row.get("forecast_target_evidence_ids")
            if not isinstance(future_ids, list):
                errors.append({"qa_id": qa_id, "message": "P4 forecast_target_evidence_ids must be a list"})
                future_ids = []
            positive_w1 = row.get("forecast_step") == "W1" and row.get("answer") == "A"
            if (positive_w1 or row.get("forecast_step") in {"W2", "W3"}) and not future_ids:
                errors.append({"qa_id": qa_id, "message": "positive P4 step is missing future target evidence"})
            if row.get("forecast_step") == "W2" and isinstance(row.get("p4_selection"), dict):
                bin_index = row["p4_selection"].get("w2_bin_index")
                expected_answer = chr(ord("A") + bin_index - 1) if isinstance(bin_index, int) else None
                if expected_answer is None or row.get("answer") != expected_answer:
                    errors.append({"qa_id": qa_id, "message": "P4 W2 answer disagrees with its benchmark-clock bin"})
            horizon_frames = query.get("forecast_frame_count")
            for evidence_id in future_ids:
                item = evidence.get(evidence_id)
                if item is None:
                    errors.append({"qa_id": qa_id, "message": "unknown future target evidence", "evidence_id": evidence_id})
                    continue
                if item.get("video_id") != video_id:
                    errors.append({"qa_id": qa_id, "message": "future target evidence belongs to another video"})
                start = item.get("frame_start")
                if not isinstance(start, int) or not isinstance(frame, int) or start <= frame:
                    errors.append({"qa_id": qa_id, "message": "future target evidence is not after query.frame"})
                if isinstance(horizon_frames, int) and isinstance(start, int) and isinstance(frame, int):
                    delta = start - frame
                    if delta <= 0 or delta > horizon_frames:
                        errors.append({"qa_id": qa_id, "message": "future target evidence is beyond forecast horizon"})
        assets = row.get("choice_assets")
        if assets is not None:
            if not isinstance(assets, dict) or set(assets) != set(choices or {}):
                errors.append({"qa_id": qa_id, "message": "choice_assets keys do not match choices"})
            for relative in assets.values() if isinstance(assets, dict) else []:
                path = repository_path(repo_root, relative)
                if not path.is_file():
                    errors.append({"qa_id": qa_id, "message": "choice asset is missing", "path": relative})
        reference_asset = row.get("reference_asset")
        if row.get("skill") == "S4" and assets is not None and not isinstance(reference_asset, str):
            errors.append({"qa_id": qa_id, "message": "visual S4 question is missing reference_asset"})
        if reference_asset is not None:
            reference_path = repository_path(repo_root, reference_asset)
            if not isinstance(reference_asset, str) or not reference_path.is_file():
                errors.append({"qa_id": qa_id, "message": "reference asset is missing", "path": reference_asset})
        chain_id = row.get("chain_id")
        if not isinstance(chain_id, str) or not chain_id:
            errors.append({"qa_id": qa_id, "message": "chain_id is missing"})
        else:
            by_chain[chain_id].append(row)
        if not isinstance(row.get("depends_on"), list):
            errors.append({"qa_id": qa_id, "message": "depends_on must be a list"})
        if not isinstance(row.get("context_from"), list):
            errors.append({"qa_id": qa_id, "message": "context_from must be a list"})
    for chain_id, rows in by_chain.items():
        row_ids = {row.get("qa_id") for row in rows}
        row_by_id = {row.get("qa_id"): row for row in rows}
        protocols = {row.get("protocol") for row in rows}
        if len(protocols) != 1:
            errors.append({"chain_id": chain_id, "message": "chain contains multiple protocols"})
        if protocols == {"P3"}:
            query_frames = {row.get("query", {}).get("frame") for row in rows}
            instance_ids = {row.get("p3_instance_id") for row in rows}
            policy_ids = {row.get("trigger_policy_id") for row in rows}
            trigger_event_ids = {row.get("trigger_event_id") for row in rows}
            if len(query_frames) != 1:
                errors.append({"chain_id": chain_id, "message": "P3 S-chain uses multiple query frames"})
            if len(instance_ids) != 1:
                errors.append({"chain_id": chain_id, "message": "P3 S-chain uses multiple p3_instance_id values"})
            if len(policy_ids) != 1:
                errors.append({"chain_id": chain_id, "message": "P3 S-chain uses multiple trigger policies"})
            if len(trigger_event_ids) != 1:
                errors.append({"chain_id": chain_id, "message": "P3 S-chain uses multiple trigger events"})
        if protocols == {"P4"}:
            stage_counts = Counter(stage_name(row) for row in rows)
            expected_counts = Counter({"W1": 1, "W2": 1, "W3": 1})
            if stage_counts != expected_counts:
                errors.append(
                    {
                        "chain_id": chain_id,
                        "message": "P4 must contain exactly one W1, W2, and W3 item",
                    }
                )
            w1_rows = [row for row in rows if stage_name(row) == "W1"]
            if len(w1_rows) == 1 and w1_rows[0].get("answer") != "A":
                errors.append(
                    {
                        "qa_id": w1_rows[0].get("qa_id"),
                        "message": "P4 W1 gold must be Yes (choice A)",
                    }
                )
        steps = [row.get("step") for row in rows]
        if any(not isinstance(step, int) for step in steps) or len(set(steps)) != len(steps):
            errors.append({"chain_id": chain_id, "message": "chain steps are missing or duplicated"})
        for row in rows:
            for dependency in row.get("depends_on", []):
                if dependency not in row_ids:
                    errors.append({"qa_id": row.get("qa_id"), "message": "dependency is outside chain"})
                    continue
                parent = row_by_id[dependency]
                if parent.get("step", 0) >= row.get("step", 0):
                    errors.append({"qa_id": row.get("qa_id"), "message": "dependency is not an earlier step"})
            for context_id in row.get("context_from", []):
                if context_id not in row_ids:
                    errors.append({"qa_id": row.get("qa_id"), "message": "context_from references a QA outside the chain"})
                    continue
                context_row = row_by_id[context_id]
                current_stage = stage_name(row)
                context_stage = stage_name(context_row)
                stage_order = STAGE_ORDERS.get(str(row.get("protocol")), ())
                if current_stage not in stage_order or context_stage not in stage_order or stage_order.index(context_stage) >= stage_order.index(current_stage):
                    errors.append({"qa_id": row.get("qa_id"), "message": "context_from must reference an earlier stage"})

        if len(protocols) == 1:
            protocol = str(next(iter(protocols)))
            stage_order = STAGE_ORDERS.get(protocol, ())
            by_stage = {
                stage: sorted(
                    [row for row in rows if stage_name(row) == stage],
                    key=lambda row: int((row.get("cot") or {}).get("stage_item_index", 0)),
                )
                for stage in stage_order
            }
            previous_stage_ids: list[str] = []
            branch_ids = {
                (row.get("cot") or {}).get("branch_id")
                for row in rows
                if isinstance(row.get("cot"), dict)
            }
            if len(branch_ids) != 1:
                errors.append({"chain_id": chain_id, "message": "one chain must use exactly one cot branch"})
            for stage in stage_order:
                stage_rows = by_stage[stage]
                if not stage_rows:
                    continue
                expected_indices = list(range(1, len(stage_rows) + 1))
                actual_indices = [(row.get("cot") or {}).get("stage_item_index") for row in stage_rows]
                counts = {(row.get("cot") or {}).get("stage_item_count") for row in stage_rows}
                output_keys = [(row.get("cot") or {}).get("output_key") for row in stage_rows]
                if actual_indices != expected_indices or counts != {len(stage_rows)}:
                    errors.append({"chain_id": chain_id, "stage": stage, "message": "cot stage item indices or count are invalid"})
                if len(set(output_keys)) != len(output_keys):
                    errors.append({"chain_id": chain_id, "stage": stage, "message": "cot output_key must be unique within a stage"})
                for row in stage_rows:
                    if row.get("depends_on") != previous_stage_ids:
                        errors.append({"qa_id": row.get("qa_id"), "message": "depends_on must contain every answer from the previous effective stage"})
                    if row.get("context_from") != previous_stage_ids:
                        errors.append({"qa_id": row.get("qa_id"), "message": "context_from must contain every answer from the previous effective stage"})
                current_stage_ids = [
                    str(row["qa_id"])
                    for row in stage_rows
                ]
                previous_stage_ids = current_stage_ids
    return errors


def validate_p3_instances(
    instances: list[dict[str, Any]],
    videos: dict[str, dict[str, Any]],
    evidence: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    errors: list[dict[str, Any]] = []
    instance_ids: set[str] = set()
    video_ids: set[str] = set()
    for row in instances:
        instance_id = row.get("p3_instance_id")
        video_id = row.get("video_id")
        if not isinstance(instance_id, str) or not instance_id or instance_id in instance_ids:
            errors.append({"p3_instance_id": instance_id, "message": "p3_instance_id is missing or duplicated"})
        else:
            instance_ids.add(instance_id)
        if not isinstance(video_id, str) or video_id not in videos:
            errors.append({"p3_instance_id": instance_id, "message": "P3 instance has unknown video_id"})
            continue
        if video_id in video_ids:
            errors.append({"video_id": video_id, "message": "video has multiple P3 instances"})
        video_ids.add(video_id)
        if (
            row.get("schema_version") != "p3_instance.v1"
            or row.get("protocol") != "P3"
            or not isinstance(row.get("trigger_policy_id"), str)
        ):
            errors.append({"p3_instance_id": instance_id, "message": "P3 instance protocol or trigger policy is invalid"})
        evaluation_type = row.get("evaluation_type")
        if evaluation_type != "causal_event_detection":
            errors.append({"p3_instance_id": instance_id, "message": "UTEval 1.5 P3 must use causal_event_detection"})
        if not isinstance(row.get("event_type"), str) or not row["event_type"]:
            errors.append({"p3_instance_id": instance_id, "message": "P3 event_type is missing"})
        trigger_type = row.get("trigger_policy_type", "streaming_event")
        if trigger_type == "streaming_event":
            if evaluation_type not in {"causal_event_detection", "hindsight_frame_selection"}:
                errors.append({"p3_instance_id": instance_id, "message": "streaming P3 evaluation_type is incompatible"})
            gate = row.get("event_gate")
            if not isinstance(gate, dict) or not isinstance(gate.get("question"), str) or not gate["question"].strip():
                errors.append({"p3_instance_id": instance_id, "message": "streaming P3 instance must define exactly one event-gate question"})
            elif gate.get("negative_answer") != "No" or gate.get("positive_answer") != "Yes":
                errors.append({"p3_instance_id": instance_id, "message": "P3 event gate must use No/Yes answers"})
            stream = row.get("stream") or {}
            if stream.get("start_frame") != 0 or not isinstance(stream.get("frame_stride"), int) or stream.get("frame_stride", 0) < 1:
                errors.append({"p3_instance_id": instance_id, "message": "P3 stream must start at frame 0 with positive stride"})
            if stream.get("end_of_stream") is not False or stream.get("source_end_known") is not False:
                errors.append({"p3_instance_id": instance_id, "message": "P3 stream must hide source termination"})
            if stream.get("evaluator_end_frame") != int(videos[video_id].get("num_frames", 0)) - 1:
                errors.append({"p3_instance_id": instance_id, "message": "P3 evaluator stream end must match the final video frame"})
        elif trigger_type == "offline_gold_anchor":
            if evaluation_type != "offline_gold_anchor":
                errors.append({"p3_instance_id": instance_id, "message": "offline P3 evaluation_type is incompatible"})
            if row.get("event_gate") is not None or row.get("stream") is not None:
                errors.append({"p3_instance_id": instance_id, "message": "offline P3 anchor must not define an event gate or stream"})
            selection = row.get("offline_selection") or {}
            if selection.get("end_of_stream") is not True or selection.get("source_end_known") is not True:
                errors.append({"p3_instance_id": instance_id, "message": "offline P3 anchor must record completed-source selection"})
            if selection.get("model_triggered_supported") is not False:
                errors.append({"p3_instance_id": instance_id, "message": "offline P3 anchor must disable model-triggered execution"})
        else:
            errors.append({"p3_instance_id": instance_id, "message": "unsupported P3 trigger policy type"})
        gold_event = row.get("gold_event") or {}
        event_status = gold_event.get("status")
        if event_status not in {"present", "absent"}:
            errors.append({"p3_instance_id": instance_id, "message": "P3 gold event status is invalid"})
        if event_status == "absent" and evaluation_type != "causal_event_detection":
            errors.append({"p3_instance_id": instance_id, "message": "only causal event detection may define an absent event"})
        event_start = gold_event.get("event_start_frame")
        confirmation_frame = gold_event.get("confirmation_frame")
        event_end = gold_event.get("event_end_frame")
        valid_window = gold_event.get("valid_detection_window")
        num_frames = int(videos[video_id].get("num_frames", 0))
        if event_status == "present":
            if not all(isinstance(value, int) and 0 <= value < num_frames for value in (event_start, confirmation_frame, event_end)):
                errors.append({"p3_instance_id": instance_id, "message": "P3 gold a/c/b frames are outside video"})
            elif not event_start <= confirmation_frame <= event_end:
                errors.append({"p3_instance_id": instance_id, "message": "P3 gold frames must satisfy a <= c <= b"})
            if evaluation_type == "causal_event_detection":
                if valid_window != {"start_frame": confirmation_frame, "end_frame": event_end}:
                    errors.append({"p3_instance_id": instance_id, "message": "causal P3 valid window must equal [c,b]"})
            elif valid_window is not None or not (event_start == confirmation_frame == event_end):
                errors.append({"p3_instance_id": instance_id, "message": "non-causal P3 reference must use a=c=b and no detection window"})
            if not isinstance(gold_event.get("event_id"), str) or not gold_event["event_id"]:
                errors.append({"p3_instance_id": instance_id, "message": "P3 instance has no gold event ID"})
        elif event_status == "absent":
            if any(value is not None for value in (event_start, confirmation_frame, event_end, valid_window, gold_event.get("event_id"))):
                errors.append({"p3_instance_id": instance_id, "message": "negative P3 stream must use null event ID, a, c, b, and detection window"})
        if gold_event.get("visibility") != "evaluator_only":
            errors.append({"p3_instance_id": instance_id, "message": "P3 gold event must be evaluator-only"})
        supporting_ids = gold_event.get("supporting_evidence_ids")
        if not isinstance(supporting_ids, list) or not supporting_ids:
            errors.append({"p3_instance_id": instance_id, "message": "P3 gold event has no supporting evidence"})
        else:
            for evidence_id in supporting_ids:
                item = evidence.get(evidence_id)
                if item is None or item.get("video_id") != video_id:
                    errors.append({"p3_instance_id": instance_id, "evidence_id": evidence_id, "message": "P3 trigger evidence is missing or belongs to another video"})
                    continue
                start, end = item.get("frame_start"), item.get("frame_end")
                if event_status == "present" and isinstance(confirmation_frame, int) and not (
                    isinstance(start, int) and isinstance(end, int) and start <= confirmation_frame <= end
                ):
                    errors.append({"p3_instance_id": instance_id, "evidence_id": evidence_id, "message": "P3 trigger evidence does not cover the confirmation frame"})
                if event_status == "absent" and not (
                    start == 0
                    and end == num_frames - 1
                    and item.get("annotation", {}).get("complete_auditable_coverage") is True
                ):
                    errors.append({"p3_instance_id": instance_id, "evidence_id": evidence_id, "message": "negative P3 evidence must prove complete auditable video coverage"})
        if trigger_type == "streaming_event":
            expected_stream_label = (
                "negative_stream"
                if event_status == "absent"
                else "hindsight_reference"
                if evaluation_type == "hindsight_frame_selection"
                else "positive_event"
            )
            if (row.get("stream") or {}).get("gold_stream_label") != expected_stream_label:
                errors.append({"p3_instance_id": instance_id, "message": "P3 gold stream label is incompatible with its event status"})
        tracks = row.get("execution_tracks")
        if trigger_type == "streaming_event":
            if not isinstance(tracks, dict) or set(tracks) != {"model_triggered"}:
                errors.append({"p3_instance_id": instance_id, "message": "UTEval 1.5 core P3 must define only model-triggered execution"})
            else:
                model_track = tracks["model_triggered"]
                if model_track.get("gate_execution") != "framewise_from_frame_0":
                    errors.append({"p3_instance_id": instance_id, "message": "P3 model-triggered gate mode is invalid"})
                if model_track.get("query_frame_source") != "first_model_positive_frame":
                    errors.append({"p3_instance_id": instance_id, "message": "P3 model-triggered frame source is invalid"})
                if event_status == "absent" and (
                    model_track.get("run_s_chain") is not False
                    or row.get("s_chain_template_ids") != []
                ):
                    errors.append({"p3_instance_id": instance_id, "message": "negative P3 streams must be gate-only controls"})
        if row.get("same_query_frame_within_track") is not True:
            errors.append({"p3_instance_id": instance_id, "message": "P3 S1-S5 must share one query frame within each track"})
    return errors


def validate_p3_qa_links(
    records: list[dict[str, Any]],
    instances: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    errors: list[dict[str, Any]] = []
    by_instance_id = {row.get("p3_instance_id"): row for row in instances}
    for row in records:
        if row.get("protocol") != "P3":
            continue
        instance = by_instance_id.get(row.get("p3_instance_id"))
        if instance is None:
            errors.append({"qa_id": row.get("qa_id"), "message": "P3 QA references an unknown p3_instance_id"})
            continue
        gold_event = instance.get("gold_event") or {}
        if gold_event.get("status") != "present":
            errors.append({"qa_id": row.get("qa_id"), "message": "P3 QA cannot link to an absent gold event"})
            continue
        if row.get("video_id") != instance.get("video_id"):
            errors.append({"qa_id": row.get("qa_id"), "message": "P3 QA and instance belong to different videos"})
        if row.get("trigger_policy_id") != instance.get("trigger_policy_id"):
            errors.append({"qa_id": row.get("qa_id"), "message": "P3 QA and instance use different trigger policies"})
        execution_track = row.get("execution_track")
        if execution_track == "model_triggered":
            query_frame = row.get("query", {}).get("frame")
            expected_event_id = (
                f"{instance.get('p3_instance_id')}__model_trigger__f{query_frame:06d}"
                if isinstance(query_frame, int)
                else None
            )
            if row.get("trigger_event_id") != expected_event_id:
                errors.append({"qa_id": row.get("qa_id"), "message": "model-triggered P3 QA has an invalid runtime trigger event"})
        else:
            errors.append({"qa_id": row.get("qa_id"), "message": "UTEval 1.5 P3 QA must be model-triggered"})
    return errors


def validate_asset_index(
    asset_rows: list[dict[str, Any]],
    records: list[dict[str, Any]],
    *,
    repo_root: Path,
    expected_size: tuple[int, int] | None = (512, 512),
) -> list[dict[str, Any]]:
    errors: list[dict[str, Any]] = []
    rows_by_id: dict[str, dict[str, Any]] = {}
    for row in asset_rows:
        overlay_id = row.get("overlay_set_id")
        if not isinstance(overlay_id, str) or not overlay_id or overlay_id in rows_by_id:
            errors.append({"overlay_set_id": overlay_id, "message": "overlay_set_id is missing or duplicated"})
            continue
        rows_by_id[overlay_id] = row
        variants = row.get("variant_by_choice")
        correct = row.get("correct_choice")
        if not isinstance(variants, dict) or set(variants) != {"A", "B"}:
            errors.append({"overlay_set_id": overlay_id, "message": "variant_by_choice must contain A-B"})
        elif variants.get(correct) != "correct":
            errors.append({"overlay_set_id": overlay_id, "message": "correct_choice does not identify the correct variant"})

    referenced: set[str] = set()
    for record in records:
        assets = record.get("choice_assets")
        if not isinstance(assets, dict):
            continue
        parents = {Path(str(path)).parent.name for path in assets.values()}
        if len(parents) != 1:
            errors.append({"qa_id": record.get("qa_id"), "message": "choice assets do not share one overlay set"})
            continue
        overlay_id = next(iter(parents))
        referenced.add(overlay_id)
        asset_row = rows_by_id.get(overlay_id)
        if asset_row is None:
            errors.append({"qa_id": record.get("qa_id"), "message": "overlay set is missing from asset index"})
            continue
        if record.get("answer") != asset_row.get("correct_choice"):
            errors.append({"qa_id": record.get("qa_id"), "message": "QA answer disagrees with asset index"})
        if asset_row.get("asset_type") == "future_target_frame_candidates":
            negative_videos = asset_row.get("negative_video_ids")
            negative_frames = asset_row.get("negative_frame_indices")
            if (
                not isinstance(negative_videos, list)
                or negative_videos != [record.get("video_id")]
            ):
                errors.append(
                    {
                        "qa_id": record.get("qa_id"),
                        "message": "P4 W3 distractor must come from the same video",
                    }
                )
            if (
                not isinstance(negative_frames, list)
                or len(negative_frames) != 1
                or any(not isinstance(frame, int) for frame in negative_frames)
            ):
                errors.append(
                    {
                        "qa_id": record.get("qa_id"),
                        "message": "P4 W3 distractor frame provenance is missing",
                    }
                )
            if asset_row.get("candidate_source_policy") not in {
                "same_video_pre_query_non_history_non_target",
                "same_video_non_history_non_target_fallback",
            }:
                errors.append(
                    {
                        "qa_id": record.get("qa_id"),
                        "message": "P4 W3 candidate source policy is missing or invalid",
                    }
                )
        else:
            reference_asset = record.get("reference_asset")
            if reference_asset != asset_row.get("reference_asset"):
                errors.append({"qa_id": record.get("qa_id"), "message": "QA reference asset disagrees with asset index"})
            reference_path = repository_path(repo_root, reference_asset)
            if not isinstance(reference_asset, str) or not reference_path.is_file():
                errors.append({"qa_id": record.get("qa_id"), "message": "overlay reference asset is missing"})
            frame = asset_row.get("frame")
            query_frame = record.get("query", {}).get("visible_frame_end")
            if isinstance(frame, int) and isinstance(query_frame, int) and frame > query_frame:
                errors.append({"qa_id": record.get("qa_id"), "message": "overlay reference frame is after the visible prefix"})
        hashes: set[str] = set()
        choice_sizes: set[tuple[int, int]] = set()
        for key, relative in assets.items():
            path = repository_path(repo_root, relative)
            if path.suffix.casefold() != ".png" or not path.is_file():
                continue
            with Image.open(path) as image:
                choice_sizes.add(image.size)
                if expected_size is not None and image.size != expected_size:
                    errors.append({"qa_id": record.get("qa_id"), "choice": key, "message": "overlay has unexpected dimensions", "size": image.size})
            hashes.add(hashlib.sha256(path.read_bytes()).hexdigest())
        if len(choice_sizes) != 1:
            errors.append({"qa_id": record.get("qa_id"), "message": "overlay choices have inconsistent dimensions", "sizes": sorted(choice_sizes)})
        if expected_size is None and isinstance(record.get("reference_asset"), str):
            reference_path = repository_path(repo_root, record["reference_asset"])
            if reference_path.is_file() and choice_sizes:
                with Image.open(reference_path) as image:
                    if choice_sizes != {image.size}:
                        errors.append({"qa_id": record.get("qa_id"), "message": "overlay dimensions differ from the reference frame", "sizes": sorted(choice_sizes), "reference_size": image.size})
        if len(hashes) != len(assets):
            errors.append({"qa_id": record.get("qa_id"), "message": "overlay choices contain identical images"})
    unreferenced = set(rows_by_id) - referenced
    for overlay_id in sorted(unreferenced):
        errors.append({"overlay_set_id": overlay_id, "message": "asset index row is not referenced by a QA"})
    return errors
