"""Assemble and audit final UTEval 1.5 QA without writing release files."""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any

from usvqa.qa.qa_audit_15 import audit_qa_records
from usvqa.qa.p4 import select_formal_p4_chains
from usvqa.runtime.hashing import canonical_digest
from usvqa.runtime.schemas import validate_contract


def _asset_digest(repo_root: Path, value: str) -> str:
    path = Path(value)
    resolved = (repo_root.resolve() / path).resolve()
    if path.is_absolute() or not resolved.is_relative_to(repo_root.resolve()) or not resolved.is_file():
        raise ValueError(f"Asset missing or outside workspace: {value}")
    return hashlib.sha256(resolved.read_bytes()).hexdigest()


STATIC_BUILD_POLICY_ID = "uteval15.static_p1_p2_p4.v1"


def _normalize_static_record(
    row: dict[str, Any], *, language: str, schema_root: Path, repo_root: Path
) -> dict[str, Any]:
    if row.get("protocol") == "P3":
        raise ValueError("P3 S-chain QA must be materialized after the model trigger")
    stage = (
        (row.get("cot") or {}).get("stage")
        or row.get("skill")
        or row.get("forecast_step")
    )
    row.update(
        {
            "schema_version": "qa_record.v1",
            "language": language,
            "stage": stage,
            "build_policy_id": STATIC_BUILD_POLICY_ID,
        }
    )
    if not isinstance(row.get("gold_derivation"), dict) or not row["gold_derivation"]:
        answer_rule = row.get("answer_rule")
        if not isinstance(answer_rule, str) or not answer_rule:
            raise ValueError(f"QA has no explicit gold derivation: {row.get('qa_id')}")
        row["gold_derivation"] = {"policy_id": answer_rule, "source": "generator_answer_rule"}
    row["audit"] = {
        **(row.get("audit") or {}),
        "artifact_stage": "qa_final",
        "qa_content_frozen": True,
        "release_eligible": False,
    }
    assets = row.get("choice_assets")
    reference = row.get("reference_asset")
    if assets is not None:
        choices = row.get("choices") or {}
        if not isinstance(assets, dict) or len(assets) != 2 or set(assets) != set(choices):
            raise ValueError(
                f"Visual-choice QA must have exactly two assets matching choices: {row.get('qa_id')}"
            )
        if stage == "S4" and (not isinstance(reference, str) or not reference):
            raise ValueError(f"S4 visual QA requires one reference asset: {row.get('qa_id')}")
        digests = {
            choice: _asset_digest(repo_root, str(path))
            for choice, path in assets.items()
        }
        if len(set(digests.values())) != 2:
            raise ValueError(f"S4 choice assets are content duplicates: {row.get('qa_id')}")
        query_frame = (row.get("query") or {}).get("frame")
        frames = dict(row.get("choice_asset_frames") or {})
        if row.get("protocol") == "P2":
            if not isinstance(query_frame, int) or isinstance(query_frame, bool):
                raise ValueError(f"P2 S4 requires an integer query frame: {row.get('qa_id')}")
            frames = {choice: int(query_frame) for choice in assets}
        row["choice_asset_digests"] = digests
        row["choice_asset_frames"] = frames
        if isinstance(reference, str) and reference:
            row["reference_asset_digest"] = _asset_digest(repo_root, reference)
            row["choice_asset_reference"] = {choice: reference for choice in assets}
    elif isinstance(reference, str) and reference:
        row["reference_asset_digest"] = _asset_digest(repo_root, reference)
    cot = row.get("cot") or {}
    projection = cot.get("state_projection")
    if not isinstance(projection, dict):
        raise ValueError(f"QA has no semantic state projection: {row.get('qa_id')}")
    cot["state_projection_digest"] = canonical_digest(projection)
    row["cot"] = cot
    try:
        validate_contract(schema_root, "qa_record", row)
    except ValueError as error:
        raise ValueError(f"QA contract validation failed for {row.get('qa_id')}: {error}") from error
    return row


def assemble_final_qa(*, repo_root: Path, qa_by_language: dict[str, list[dict[str, Any]]],
                        p3_by_language: dict[str, list[dict[str, Any]]],
                        videos: dict[str, dict[str, Any]], evidence: dict[str, dict[str, Any]],
                        generated_assets: list[str], semantic_assets: list[dict[str, Any]] | None = None,
                        assignment_path: Path | None = None,
                        assignment_digest: str | None = None) -> dict[str, Any]:
    """Filter P4 symmetrically and validate staged inputs; never writes files.

    P3 plans register templates and are materialized only after the model gate.
    The caller remains responsible for producing evidence and isolated assets.
    """
    if set(qa_by_language) != {"en", "zh"} or set(p3_by_language) != {"en", "zh"}:
        raise ValueError("Exactly en and zh QA and P3 plans are required")
    schema_root = Path(__file__).resolve().parents[3]
    for plan in p3_by_language["en"] + p3_by_language["zh"]:
        validate_contract(schema_root, "p3_instance", plan)
    assembled: dict[str, list[dict[str, Any]]] = {}
    exclusions: dict[str, list[dict[str, Any]]] = {}
    for lang in ("en", "zh"):
        rows = copy.deepcopy(qa_by_language[lang])
        for row in rows:
            video = videos.get(str(row.get("video_id")))
            if video is None:
                raise ValueError(f"{lang}: QA references an unknown video: {row.get('qa_id')}")
            dataset = video.get("dataset_id", video.get("dataset"))
            if row.get("dataset_id", dataset) != dataset or row.get("split", video.get("split")) != video.get("split"):
                raise ValueError(f"{lang}: QA split or dataset differs from video: {row.get('qa_id')}")
            row["dataset_id"] = dataset
            row["split"] = video.get("split")
            _normalize_static_record(
                row,
                language=lang,
                schema_root=schema_root,
                repo_root=repo_root,
            )
        selected_p4, p4_report = select_formal_p4_chains(rows, repo_root=repo_root)
        if p4_report["missing_chain_id_rows"]:
            raise ValueError(f"{lang}: final P4 QA missing chain identity")
        assembled[lang] = [row for row in rows if row.get("protocol") != "P4"] + selected_p4
        exclusions[lang] = p4_report["excluded_chains"]
    if exclusions["en"] != exclusions["zh"]:
        raise ValueError("P4 bilingual exclusions differ")
    if len(generated_assets) != len(set(generated_assets)):
        raise ValueError("Duplicate generated asset inventory paths")
    usage_by_asset: dict[str, dict[str, set[str]]] = {}
    visual_usage_by_set: dict[str, list[dict[str, Any]]] = {}
    for rows in assembled.values():
        for row in rows:
            qa_id = str(row["qa_id"])
            choice_assets = row.get("choice_assets") or {}
            if choice_assets:
                asset_set_ids = {Path(str(path)).parent.name for path in choice_assets.values()}
                if len(asset_set_ids) != 1:
                    raise ValueError(f"Visual QA spans multiple asset sets: {qa_id}")
                asset_set_id = next(iter(asset_set_ids))
                visual_usage_by_set.setdefault(asset_set_id, []).append(row)
            for path in choice_assets.values():
                usage = usage_by_asset.setdefault(
                    str(path), {"qa_ids": set(), "roles": set()}
                )
                usage["qa_ids"].add(qa_id)
                usage["roles"].add("choice")
            if row.get("reference_asset"):
                usage = usage_by_asset.setdefault(
                    str(row["reference_asset"]), {"qa_ids": set(), "roles": set()}
                )
                usage["qa_ids"].add(qa_id)
                usage["roles"].add("reference")
    referenced = set(usage_by_asset)
    root = repo_root.resolve()
    for asset in generated_assets:
        path = Path(asset)
        resolved = (root / path).resolve()
        if path.is_absolute() or not resolved.is_relative_to(root) or not resolved.is_file():
            raise ValueError(f"Generated asset missing or outside workspace: {asset}")
    unreferenced = sorted(set(generated_assets) - referenced)
    if unreferenced:
        raise ValueError(f"Generated assets are not referenced: {unreferenced[:5]}")

    semantic_by_id: dict[str, dict[str, Any]] = {}
    for source_row in semantic_assets or []:
        if not isinstance(source_row, dict) or not source_row.get("overlay_set_id"):
            continue
        asset_set_id = str(source_row["overlay_set_id"])
        existing = semantic_by_id.get(asset_set_id)
        if existing is not None and existing != source_row:
            raise ValueError(f"Conflicting semantic asset provenance: {asset_set_id}")
        semantic_by_id[asset_set_id] = copy.deepcopy(source_row)

    semantic_index: list[dict[str, Any]] = []
    provenance_by_path: dict[str, list[dict[str, Any]]] = {}
    allowed_p4_negative_policies = {
        "same_video_pre_query_non_history_non_target",
        "same_video_non_history_non_target_fallback",
    }
    for asset_set_id in sorted(visual_usage_by_set):
        metadata = semantic_by_id.get(asset_set_id)
        if metadata is None:
            raise ValueError(f"Visual asset set has no semantic provenance: {asset_set_id}")
        qa_rows = visual_usage_by_set[asset_set_id]
        canonical_assets = dict(qa_rows[0]["choice_assets"])
        correct_choice = str(metadata.get("correct_choice"))
        variants = metadata.get("variant_by_choice")
        if not isinstance(variants, dict) or set(variants) != set(canonical_assets):
            raise ValueError(f"Asset variants do not match choices: {asset_set_id}")
        if variants.get(correct_choice) != "correct":
            raise ValueError(f"Asset provenance does not mark the gold choice correct: {asset_set_id}")
        for qa_row in qa_rows:
            qa_id = str(qa_row["qa_id"])
            if dict(qa_row["choice_assets"]) != canonical_assets:
                raise ValueError(f"Asset-set paths differ across QA references: {asset_set_id}")
            if str(qa_row.get("answer")) != correct_choice:
                raise ValueError(f"Asset provenance answer differs from QA gold: {qa_id}")
            if str(metadata.get("video_id")) != str(qa_row.get("video_id")):
                raise ValueError(f"Asset provenance video differs from QA: {qa_id}")
            reference = qa_row.get("reference_asset")
            if metadata.get("reference_asset") != reference:
                raise ValueError(f"Asset provenance reference differs from QA: {qa_id}")
            if qa_row.get("protocol") == "P4":
                target = (qa_row.get("p4_selection") or {}).get("target_frame")
                if metadata.get("frame") != target:
                    raise ValueError(f"P4 asset target frame differs from QA: {qa_id}")
                negatives = list(metadata.get("negative_frame_indices") or [])
                negative_videos = list(metadata.get("negative_video_ids") or [])
                query = qa_row.get("query") or {}
                history_start = query.get("visible_frame_start")
                history_end = query.get("visible_frame_end", query.get("frame"))
                policy = metadata.get("candidate_source_policy")
                invalid_history = (
                    not isinstance(history_start, int)
                    or not isinstance(history_end, int)
                    or history_start <= negatives[0] <= history_end
                ) if len(negatives) == 1 else True
                if (
                    len(negatives) != 1
                    or negative_videos != [qa_row["video_id"]]
                    or negatives[0] == target
                    or invalid_history
                    or policy not in allowed_p4_negative_policies
                ):
                    raise ValueError(f"P4 negative provenance is invalid: {qa_id}")
        digests = {
            choice: _asset_digest(repo_root, str(path))
            for choice, path in canonical_assets.items()
        }
        semantic_row = {
            **metadata,
            "choice_assets": canonical_assets,
            "choice_asset_digests": digests,
            "qa_ids": sorted({str(row["qa_id"]) for row in qa_rows}),
        }
        semantic_index.append(semantic_row)
        for choice, path in canonical_assets.items():
            provenance_by_path.setdefault(str(path), []).append(
                {
                    "asset_set_id": asset_set_id,
                    "role": "choice",
                    "choice_id": choice,
                    "variant": variants[choice],
                    "is_correct": choice == correct_choice,
                    "correct_choice": correct_choice,
                    "asset_type": metadata.get("asset_type"),
                    "source_video_id": metadata.get("video_id"),
                    "source_frame": metadata.get("frame"),
                    "source_evidence_ids": list(metadata.get("source_evidence_ids") or []),
                    "generator_version": metadata.get("generator_version"),
                    "negative_video_ids": list(metadata.get("negative_video_ids") or []),
                    "negative_frame_indices": list(metadata.get("negative_frame_indices") or []),
                    "candidate_source_policy": metadata.get("candidate_source_policy"),
                }
            )
        reference = metadata.get("reference_asset")
        if isinstance(reference, str) and reference:
            provenance_by_path.setdefault(reference, []).append(
                {
                    "asset_set_id": asset_set_id,
                    "role": "reference",
                    "asset_type": metadata.get("asset_type"),
                    "source_video_id": metadata.get("video_id"),
                    "source_frame": metadata.get("frame"),
                    "source_evidence_ids": list(metadata.get("source_evidence_ids") or []),
                    "generator_version": metadata.get("generator_version"),
                }
            )
    asset_index: list[dict[str, Any]] = []
    for asset in sorted(referenced):
        usage = usage_by_asset[asset]
        index_row = {
            "path": asset,
            "content_digest": _asset_digest(repo_root, asset),
            "qa_ids": sorted(usage["qa_ids"]),
            "roles": sorted(usage["roles"]),
        }
        if asset in provenance_by_path:
            index_row["semantic_provenance"] = sorted(
                provenance_by_path[asset],
                key=lambda row: (
                    str(row["asset_set_id"]),
                    str(row["role"]),
                    str(row.get("choice_id", "")),
                ),
            )
        asset_index.append(index_row)
    audit = audit_qa_records(repo_root=repo_root, qa_by_language=assembled,
        p3_plans=p3_by_language["en"], p3_plans_zh=p3_by_language["zh"], videos=videos,
        evidence=evidence, assignment_path=assignment_path, assignment_digest=assignment_digest)
    if audit["status"] != "passed":
        raise ValueError("1.5 final QA audit failed: " + "; ".join(audit["errors"][:20]))
    return {"benchmark_version": "1.5", "status": "qa_final_audited", "qa": assembled,
            "p3_plans": copy.deepcopy(p3_by_language), "p4_exclusions": exclusions,
            "generated_assets": sorted(generated_assets), "asset_index": asset_index,
            "asset_semantic_index": semantic_index,
            "asset_provenance_audit": {
                "status": "passed",
                "visual_qa_count": sum(len(rows) for rows in visual_usage_by_set.values()),
                "asset_set_count": len(semantic_index),
                "errors": [],
            },
            "audit": audit}
