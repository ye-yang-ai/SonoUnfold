"""Read-only integrity checks for final UTEval 1.5 QA records."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from usvqa.qa.frozen_splits import frozen_splits
from usvqa.qa.p3_plan import audit_p3_plans
from usvqa.qa.p4 import select_formal_p4_chains
from usvqa.qa.semantic_state import validate_state_projection
from usvqa.runtime.hashing import canonical_digest
from usvqa.runtime.schemas import ContractError, validate_contract

STAGES = {"P1": {"S1", "S2", "S3", "S4"}, "P2": {"S1", "S2", "S3", "S4", "S5"},
          "P3": {"S1", "S2", "S3", "S4", "S5"}, "P4": {"W1", "W2", "W3"}}
PROTOCOLS_BY_DATASET = {
    "maternal_fetal_iugc2024": {"P1", "P2", "P3", "P4"},
    "brachial_plexus_us": {"P1", "P2", "P3", "P4"},
    "busv_breastvid": {"P1", "P2", "P3", "P4"},
    "thyroid_cine_clip": {"P1", "P2", "P3", "P4"},
    "covid_blues": {"P1"}, "covidx_us": {"P1"}, "pocovid_pocus": {"P1"},
}
P2_FORBIDDEN = ("up to the current", "up to this", "so far", "video segment", "observed prefix",
                "unseen future", "截至当前", "截至目前", "视频片段", "当前前缀", "未来画面")


def audit_qa_records(*, repo_root: Path, qa_by_language: dict[str, list[dict[str, Any]]],
                            p3_plans: list[dict[str, Any]], videos: dict[str, dict[str, Any]],
                            evidence: dict[str, dict[str, Any]], assignment_path: Path | None = None,
                            assignment_digest: str | None = None,
                            p3_plans_zh: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Audit final QA without writing, generating, or silently discarding rows.

    A successful result is one prerequisite, not a release or clinical approval.
    """
    if set(qa_by_language) != {"en", "zh"}:
        raise ValueError("Both en and zh final QA are required")
    errors: list[str] = []
    maps: dict[str, dict[str, dict[str, Any]]] = {}
    assignment_options: dict[str, Any] = {}
    if assignment_path is not None:
        if assignment_digest is None:
            raise ValueError("An explicit assignment fixture requires its digest")
        assignment_options = {"assignment_path": assignment_path, "expected_digest": assignment_digest}
    by_dataset: dict[str, list[dict[str, Any]]] = {}
    schema_root = Path(__file__).resolve().parents[3]
    for video_id, video in videos.items():
        if str(video.get("video_id")) != str(video_id):
            errors.append(f"video {video_id}: inconsistent identity")
            continue
        dataset = video.get("dataset_id", video.get("dataset"))
        if not isinstance(dataset, str) or not dataset:
            errors.append(f"video {video_id}: missing dataset")
            continue
        by_dataset.setdefault(dataset, []).append(video)
    for dataset, dataset_videos in by_dataset.items():
        assigned = {row["video_id"]: row["split"] for row in frozen_splits(repo_root, dataset, dataset_videos, **assignment_options)}
        for video in dataset_videos:
            if video.get("split") != assigned[str(video["video_id"])]:
                errors.append(f"video {video['video_id']}: split differs from frozen assignment")
    for lang, rows in qa_by_language.items():
        index: dict[str, dict[str, Any]] = {}
        if not rows:
            errors.append(f"{lang}: no final QA")
        for row in rows:
            try:
                validate_contract(schema_root, "qa_record", row)
            except ContractError as error:
                errors.append(f"{lang}/{row.get('qa_id')}: {error}")
            qid = row.get("qa_id")
            if not isinstance(qid, str) or not qid or qid in index:
                errors.append(f"{lang}: missing or duplicate qa_id {qid}")
                continue
            index[qid] = row
            video = videos.get(str(row.get("video_id")))
            if video is None:
                errors.append(f"{lang}/{qid}: unknown video")
                continue
            dataset = video.get("dataset_id", video.get("dataset"))
            if row.get("dataset_id") != dataset or row.get("split") != video.get("split"):
                errors.append(f"{lang}/{qid}: dataset or split differs from video")
            protocol = row.get("protocol")
            stage = (row.get("cot") or {}).get("stage") or row.get("skill") or row.get("forecast_step")
            if protocol not in STAGES or stage not in STAGES.get(protocol, set()):
                errors.append(f"{lang}/{qid}: invalid protocol/stage")
            if protocol not in PROTOCOLS_BY_DATASET.get(str(dataset), set()):
                errors.append(f"{lang}/{qid}: dataset does not support protocol")
            if protocol == "P3" and row.get("execution_track") == "gold_triggered":
                errors.append(f"{lang}/{qid}: oracle P3 track is not core")
            if not isinstance(row.get("chain_id"), str) or not row["chain_id"]:
                errors.append(f"{lang}/{qid}: missing chain")
            choices = row.get("choices")
            if row.get("response_type") not in {"single_choice", "numeric_interval"} or not isinstance(choices, dict) or row.get("answer") not in choices:
                errors.append(f"{lang}/{qid}: invalid choices or answer")
            if (row.get("cot") or {}).get("propagate_answer") is not True:
                errors.append(f"{lang}/{qid}: stage answer must propagate")
            try:
                validate_state_projection(row)
            except (ValueError, KeyError, TypeError) as error:
                errors.append(f"{lang}/{qid}: invalid mapping: {error}")
            projection = (row.get("cot") or {}).get("state_projection")
            projection_digest = (row.get("cot") or {}).get("state_projection_digest")
            if isinstance(projection, dict) and projection_digest != canonical_digest(projection):
                errors.append(f"{lang}/{qid}: state projection digest mismatch")
            assets = row.get("choice_assets")
            reference = row.get("reference_asset")
            if assets is not None:
                digests = row.get("choice_asset_digests") or {}
                references = row.get("choice_asset_reference") or {}
                frames = row.get("choice_asset_frames") or {}
                if not isinstance(assets, dict) or len(assets) != 2 or set(assets) != set(choices or {}):
                    errors.append(f"{lang}/{qid}: visual QA must have exactly two choice assets")
                else:
                    actual: dict[str, str] = {}
                    for choice, value in assets.items():
                        path = Path(str(value))
                        resolved = (repo_root.resolve() / path).resolve()
                        if path.is_absolute() or not resolved.is_relative_to(repo_root.resolve()) or not resolved.is_file():
                            errors.append(f"{lang}/{qid}: invalid S4 choice asset {value}")
                            continue
                        actual[str(choice)] = hashlib.sha256(resolved.read_bytes()).hexdigest()
                    if actual != digests:
                        errors.append(f"{lang}/{qid}: S4 choice asset digest mismatch")
                    if len(set(actual.values())) != 2:
                        errors.append(f"{lang}/{qid}: S4 choices are not content-distinct")
                if stage == "S4" and (not isinstance(reference, str) or not reference):
                    errors.append(f"{lang}/{qid}: S4 visual QA reference asset missing")
                if isinstance(reference, str) and reference:
                    reference_path = (repo_root.resolve() / reference).resolve()
                    if not reference_path.is_file() or hashlib.sha256(reference_path.read_bytes()).hexdigest() != row.get("reference_asset_digest"):
                        errors.append(f"{lang}/{qid}: reference asset digest mismatch")
                    if references != {choice: reference for choice in assets}:
                        errors.append(f"{lang}/{qid}: visual choices do not share one reference")
                elif references:
                    errors.append(f"{lang}/{qid}: visual choices reference a missing base asset")
                if protocol == "P2":
                    query_frame = (row.get("query") or {}).get("frame")
                    if not isinstance(query_frame, int) or isinstance(query_frame, bool):
                        errors.append(f"{lang}/{qid}: P2 S4 query frame missing")
                    elif set(frames) != set(assets):
                        errors.append(f"{lang}/{qid}: P2 S4 asset frames missing")
                    elif any(not isinstance(frame, int) or frame > query_frame for frame in frames.values()):
                        errors.append(f"{lang}/{qid}: P2 S4 asset exceeds query frame")
            elif isinstance(reference, str) and reference:
                reference_path = (repo_root.resolve() / reference).resolve()
                if not reference_path.is_file() or hashlib.sha256(reference_path.read_bytes()).hexdigest() != row.get("reference_asset_digest"):
                    errors.append(f"{lang}/{qid}: reference asset digest mismatch")
            if protocol == "P1":
                query = row.get("query") or {}
                if query.get("end_of_stream") is not True or query.get("source_end_known") is not True:
                    errors.append(f"{lang}/{qid}: P1 must mark the complete video")
            if protocol == "P2":
                query = row.get("query") or {}
                frame = query.get("frame")
                count = video.get("num_frames")
                if (not isinstance(frame, int) or isinstance(frame, bool) or not isinstance(count, int)
                        or isinstance(count, bool) or frame < 0 or frame >= count):
                    errors.append(f"{lang}/{qid}: invalid P2 query frame")
                checkpoint = query.get("checkpoint")
                numerator = {"25_percent": 1, "50_percent": 2, "75_percent": 3}.get(checkpoint)
                if (numerator is None or not isinstance(count, int) or isinstance(count, bool)
                        or count <= 0 or frame != numerator * (count - 1) // 4):
                    errors.append(f"{lang}/{qid}: invalid P2 checkpoint")
                if query.get("end_of_stream") is not False or query.get("source_end_known") is not False:
                    errors.append(f"{lang}/{qid}: P2 must hide source end")
                text = " ".join([str(row.get("question", "")), *(str(v) for v in (choices or {}).values())]).casefold()
                if any(term in text for term in P2_FORBIDDEN):
                    errors.append(f"{lang}/{qid}: P2 question or choice hints truncation")
                projection = (row.get("cot") or {}).get("state_projection") or {}
                statements = [entry.get("statement", {}) for entry in (projection.get("by_choice") or {}).values()
                              if isinstance(entry, dict)]
                if isinstance(projection.get("choice_statement_template"), dict):
                    statements.append(projection["choice_statement_template"])
                mapped_text = " ".join(str(value) for statement in statements if isinstance(statement, dict)
                                       for value in statement.values()).casefold()
                if any(term in mapped_text for term in P2_FORBIDDEN):
                    errors.append(f"{lang}/{qid}: P2 mapping hints truncation")
            evidence_ids = row.get("answer_evidence_ids") or row.get("forecast_target_evidence_ids") or []
            if not evidence_ids:
                errors.append(f"{lang}/{qid}: missing gold evidence")
            if protocol == "P4" and not row.get("forecast_target_evidence_ids"):
                errors.append(f"{lang}/{qid}: P4 requires future-target evidence")
            for evidence_id in evidence_ids:
                fact = evidence.get(str(evidence_id))
                if fact is None or str(fact.get("video_id")) != str(row["video_id"]):
                    errors.append(f"{lang}/{qid}: invalid gold evidence {evidence_id}")
                elif protocol == "P2" and isinstance((row.get("query") or {}).get("frame"), int):
                    end = fact.get("frame_end")
                    if isinstance(end, int) and end > row["query"]["frame"]:
                        errors.append(f"{lang}/{qid}: P2 evidence exceeds query")
                elif protocol == "P4":
                    query = row.get("query") or {}
                    frame, horizon = query.get("frame"), query.get("forecast_frame_count")
                    start, end = fact.get("frame_start"), fact.get("frame_end")
                    if not all(isinstance(v, int) and not isinstance(v, bool) for v in (frame, horizon, start, end)) or not (start <= frame + horizon and end >= frame + 1):
                        errors.append(f"{lang}/{qid}: P4 evidence does not overlap the future window")
        chains: dict[str, list[dict[str, Any]]] = {}
        for row in index.values():
            if isinstance(row.get("chain_id"), str):
                chains.setdefault(row["chain_id"], []).append(row)
        for chain_id, chain in chains.items():
            protocols = {row.get("protocol") for row in chain}
            if len(protocols) != 1:
                errors.append(f"{lang}/{chain_id}: mixed protocols in chain")
                continue
            protocol = next(iter(protocols))
            if protocol == "P2" and len({(row.get("query") or {}).get("checkpoint") for row in chain}) != 1:
                errors.append(f"{lang}/{chain_id}: P2 checkpoints share a chain")
            order = ["W1", "W2", "W3"] if protocol == "P4" else ["S1", "S2", "S3", "S4", "S5"]
            stage_groups: dict[str, list[str]] = {}
            for row in chain:
                stage = (row.get("cot") or {}).get("stage") or row.get("skill") or row.get("forecast_step")
                if stage in order:
                    stage_groups.setdefault(stage, []).append(row["qa_id"])
            previous: set[str] = set()
            for stage in order:
                ids = stage_groups.get(stage, [])
                if not ids:
                    continue
                for qid in ids:
                    row = index[qid]
                    context = row.get("context_from") or []
                    if len(context) != len(set(context)) or set(context) != previous:
                        errors.append(f"{lang}/{qid}: context is not complete nearest stage")
                    if set(row.get("depends_on") or []) != previous:
                        errors.append(f"{lang}/{qid}: dependencies do not match nearest stage")
                previous = set(ids)
        maps[lang] = index
        _, p4_report = select_formal_p4_chains(rows, repo_root=repo_root)
        if p4_report["missing_chain_id_rows"]:
            errors.append(f"{lang}: P4 rows missing chain_id")
        for excluded in p4_report["excluded_chains"]:
            errors.append(f"{lang}/{excluded['chain_id']}: P4 invalid: {','.join(excluded['reasons'])}")
    if set(maps["en"]) != set(maps["zh"]):
        errors.append("Bilingual QA identity sets differ")
    for qid in sorted(set(maps["en"]) & set(maps["zh"])):
        en, zh = maps["en"][qid], maps["zh"][qid]
        for field in ("dataset_id", "video_id", "split", "protocol", "chain_id", "template_id", "response_type", "answer", "depends_on", "context_from", "query", "choice_assets", "reference_asset", "answer_evidence_ids", "forecast_target_evidence_ids"):
            if en.get(field) != zh.get(field):
                errors.append(f"{qid}: bilingual {field} differs")
        if set((en.get("choices") or {})) != set((zh.get("choices") or {})):
            errors.append(f"{qid}: bilingual option identities differ")
        if (en.get("cot") or {}) != (zh.get("cot") or {}):
            errors.append(f"{qid}: bilingual chain or mapping differs")
    plan_sets = [("en", p3_plans)]
    if p3_plans_zh is not None:
        plan_sets.append(("zh", p3_plans_zh))
    for lang, plans in plan_sets:
        for plan in plans:
            try:
                validate_contract(schema_root, "p3_instance", plan)
            except ContractError as error:
                errors.append(
                    f"{lang}/{plan.get('p3_instance_id')}: {error}"
                )
    errors.extend(audit_p3_plans(p3_plans, videos))
    for plan in p3_plans:
        for evidence_id in (plan.get("gold_event") or {}).get("supporting_evidence_ids") or []:
            fact = evidence.get(str(evidence_id))
            if fact is None or str(fact.get("video_id")) != str(plan.get("video_id")):
                errors.append(f"{plan.get('p3_instance_id')}: invalid P3 event evidence {evidence_id}")
    if p3_plans_zh is not None:
        errors.extend("zh/" + error for error in audit_p3_plans(p3_plans_zh, videos))
        english_p3 = {str(plan.get("p3_instance_id")): plan for plan in p3_plans}
        chinese_p3 = {str(plan.get("p3_instance_id")): plan for plan in p3_plans_zh}
        if set(english_p3) != set(chinese_p3):
            errors.append("Bilingual P3 instance identity sets differ")
        for instance_id in sorted(set(english_p3) & set(chinese_p3)):
            for field in ("video_id", "trigger_policy_id", "trigger_policy_type", "evaluation_type", "stream",
                          "gold_event", "gold_derivation", "execution_tracks", "s_chain_template_ids"):
                if english_p3[instance_id].get(field) != chinese_p3[instance_id].get(field):
                    errors.append(f"{instance_id}: bilingual P3 {field} differs")
    return {"status": "failed" if errors else "passed", "errors": errors,
            "qa_counts": {lang: len(index) for lang, index in maps.items()}, "p3_instances": len(p3_plans)}
