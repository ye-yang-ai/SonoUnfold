"""Shared deterministic P1 QA generation for video-level lung evidence."""

from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from usvqa.qa.chains import STAGE_ORDERS, assign_stage_bundle_dependencies, stage_name
from usvqa.qa.frozen_splits import frozen_splits
from usvqa.qa.jsonl import read_jsonl
from usvqa.qa.responses import is_free_text, materialize_response
from usvqa.qa.validation import validate_qa_records


SplitGroupResolver = Callable[[dict[str, Any], dict[str, list[dict[str, Any]]]], str]


@dataclass(frozen=True)
class LungP1Spec:
    dataset_id: str
    default_profile_id: str
    split_group_resolver: SplitGroupResolver
    excluded_answer_evidence_types: tuple[str, ...] = ()

    @property
    def videos_path(self) -> Path:
        return Path(f"data/manifests/frames_v1/{self.dataset_id}/videos.jsonl")

    @property
    def frames_path(self) -> Path:
        return Path(f"data/manifests/frames_v1/{self.dataset_id}/frame_index.jsonl")

    @property
    def splits_path(self) -> Path:
        return Path(f"data/manifests/frames_v1/{self.dataset_id}/qa_splits.jsonl")

    @property
    def evidence_path(self) -> Path:
        return Path(f"data/annotations/benchmark_v1.4/_build_artifacts/{self.dataset_id}/evidence.jsonl")

    @property
    def templates_path(self) -> Path:
        return Path(f"configs/datasets/{self.dataset_id}/qa_templates.json")

    @property
    def profiles_path(self) -> Path:
        return Path(f"configs/datasets/{self.dataset_id}/qa_profiles.json")


@dataclass(frozen=True)
class GoldResult:
    canonical_answer: str
    evidence_ids: tuple[str, ...]
    derivation: dict[str, Any]
    answer_rule: str


class GoldSkip(ValueError):
    def __init__(self, reason: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.details = details or {}


def _stable_token(value: str, length: int = 24) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]


def _normalize_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip().casefold()


def _nested_value(row: dict[str, Any], dotted_path: str) -> Any:
    value: Any = row
    for key in dotted_path.split("."):
        if not isinstance(value, dict) or key not in value:
            raise GoldSkip("evidence_value_path_missing", {"value_path": dotted_path})
        value = value[key]
    return value


def _group_evidence(rows: list[dict[str, Any]]) -> dict[str, dict[str, list[dict[str, Any]]]]:
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[str(row["video_id"])][str(row["evidence_type"])].append(row)
    for by_type in grouped.values():
        for values in by_type.values():
            values.sort(key=lambda item: str(item["evidence_id"]))
    return grouped


def _matches_selector(row: dict[str, Any], selector: dict[str, Any]) -> bool:
    if selector.get("label") is not None and row.get("label") != selector["label"]:
        return False
    labels = selector.get("labels")
    if labels is not None and row.get("label") not in labels:
        return False
    for key, expected in (selector.get("annotation_equals") or {}).items():
        if (row.get("annotation") or {}).get(key) != expected:
            return False
    return True


def _select_unique(
    by_type: dict[str, list[dict[str, Any]]],
    selector: dict[str, Any],
) -> dict[str, Any]:
    evidence_type = str(selector["evidence_type"])
    matches = [row for row in by_type.get(evidence_type, []) if _matches_selector(row, selector)]
    if not matches:
        raise GoldSkip("required_evidence_missing", {"selector": selector})
    if len(matches) != 1:
        raise GoldSkip(
            "required_evidence_not_unique",
            {"selector": selector, "evidence_ids": [row["evidence_id"] for row in matches]},
        )
    row = matches[0]
    if row.get("frame_start") is not None or row.get("frame_end") is not None:
        raise GoldSkip("required_evidence_is_not_video_level", {"evidence_id": row["evidence_id"]})
    return row


def _selector_value(row: dict[str, Any], selector: dict[str, Any]) -> str:
    value = _normalize_scalar(_nested_value(row, str(selector.get("value_path", "label"))))
    allowed = selector.get("allowed_values")
    if allowed is not None and value not in {_normalize_scalar(item) for item in allowed}:
        raise GoldSkip(
            "evidence_value_outside_allowed_set",
            {"evidence_id": row["evidence_id"], "value": value, "allowed_values": allowed},
        )
    return value


def _derive_constant(template: dict[str, Any], by_type: dict[str, list[dict[str, Any]]]) -> GoldResult:
    parameters = template["gold_policy"].get("parameters") or {}
    evidence_rows = []
    values = []
    for selector in parameters.get("selectors", []):
        row = _select_unique(by_type, selector)
        evidence_rows.append(row)
        values.append(_selector_value(row, selector))
    if not evidence_rows:
        raise GoldSkip("gold_policy_has_no_evidence_selector")
    answer = str(parameters["answer_id_before_permutation"])
    return GoldResult(
        canonical_answer=answer,
        evidence_ids=tuple(str(row["evidence_id"]) for row in evidence_rows),
        derivation={"observed_values": values, "canonical_answer": answer},
        answer_rule=f"All required eligibility evidence is present; select canonical option {answer}.",
    )


def _derive_enum(template: dict[str, Any], by_type: dict[str, list[dict[str, Any]]]) -> GoldResult:
    policy = template["gold_policy"]
    selector = (policy.get("parameters") or {})["selector"]
    row = _select_unique(by_type, selector)
    value = _selector_value(row, selector)
    mapping = {_normalize_scalar(key): str(answer) for key, answer in policy["canonical_mapping"].items()}
    answer = mapping.get(value)
    if answer is None:
        raise GoldSkip(
            "evidence_value_has_no_gold_mapping",
            {"evidence_id": row["evidence_id"], "value": value},
        )
    return GoldResult(
        canonical_answer=answer,
        evidence_ids=(str(row["evidence_id"]),),
        derivation={"normalized_value": value, "canonical_answer": answer},
        answer_rule=f"Map normalized evidence value {value!r} to canonical option {answer}.",
    )


def _binary_state(row: dict[str, Any], selector: dict[str, Any]) -> str:
    value = _selector_value(row, selector)
    mapping = {_normalize_scalar(key): str(state) for key, state in selector["state_mapping"].items()}
    state = mapping.get(value)
    if state not in {"present", "absent"}:
        raise GoldSkip(
            "binary_evidence_has_no_state_mapping",
            {"evidence_id": row["evidence_id"], "value": value},
        )
    return state


def _derive_binary_pair(template: dict[str, Any], by_type: dict[str, list[dict[str, Any]]]) -> GoldResult:
    policy = template["gold_policy"]
    parameters = policy.get("parameters") or {}
    left_selector = parameters["left_selector"]
    right_selector = parameters["right_selector"]
    left_row = _select_unique(by_type, left_selector)
    right_row = _select_unique(by_type, right_selector)
    left_state = _binary_state(left_row, left_selector)
    right_state = _binary_state(right_row, right_selector)
    state_key = f"{left_state}_{right_state}"
    answer = policy["canonical_mapping"].get(state_key)
    if answer is None:
        raise GoldSkip("binary_pair_state_has_no_gold_mapping", {"state_key": state_key})
    return GoldResult(
        canonical_answer=str(answer),
        evidence_ids=(str(left_row["evidence_id"]), str(right_row["evidence_id"])),
        derivation={
            "left_state": left_state,
            "right_state": right_state,
            "state_key": state_key,
            "canonical_answer": str(answer),
        },
        answer_rule=f"Map mutually exclusive binary-pair state {state_key!r} to canonical option {answer}.",
    )


GOLD_RULES: dict[str, Callable[[dict[str, Any], dict[str, list[dict[str, Any]]]], GoldResult]] = {
    "constant_choice_from_required_video_evidence": _derive_constant,
    "map_video_level_enum_to_choice": _derive_enum,
    "map_video_level_binary_pair_to_four_way_choice": _derive_binary_pair,
}


def _read_profile(path: Path, profile_id: str) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    profile = next((item for item in payload["profiles"] if item["profile_id"] == profile_id), None)
    if profile is None:
        raise ValueError(f"Unknown lung P1 QA profile: {profile_id}")
    if profile.get("enabled_protocols") != ["P1"]:
        raise ValueError("Lung video-level QA profiles must enable only P1")
    if profile.get("split_policy", {}).get("method") != "frozen_assignment":
        raise ValueError("Lung QA profiles must use the frozen benchmark assignment")
    return profile


def _read_templates(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    templates = [item for item in payload["templates"] if item.get("enabled")]
    if not templates:
        raise ValueError(f"No enabled templates: {path}")
    unknown_rules = sorted({item["gold_policy"]["rule"] for item in templates} - set(GOLD_RULES))
    if unknown_rules:
        raise ValueError(f"Enabled templates use unregistered gold rules: {unknown_rules}")
    if any(item.get("protocol") != "P1" or item.get("trigger_policy_id") != "p1.video_end" for item in templates):
        raise ValueError("Lung video-level templates must use P1 and p1.video_end")
    output_keys: set[tuple[str, str]] = set()
    stage_orders: set[tuple[str, int]] = set()
    for item in templates:
        cot = item.get("cot") or {}
        key = (str(item["skill"]), str(cot.get("output_key")))
        order = (str(item["skill"]), int(cot.get("stage_item_order", 0)))
        if key in output_keys or order in stage_orders:
            raise ValueError(f"Duplicate same-stage cot key or order in {item['template_id']}")
        output_keys.add(key)
        stage_orders.add(order)
    return templates, payload




def _question(template: dict[str, Any], language: str) -> str:
    question = template["question"]
    parts = []
    if isinstance(question.get("legend"), dict) and question["legend"].get(language):
        parts.append(str(question["legend"][language]))
    parts.append(str(question[language]))
    return " ".join(parts)


def _permuted_choices(
    template: dict[str, Any],
    language: str,
    seed_key: str,
    canonical_answer: str,
) -> tuple[dict[str, str], str, dict[str, str]]:
    options = {str(item["id"]): str(item["text"][language]) for item in template["response"]["options"]}
    display_ids = sorted(options)
    canonical_ids = sorted(options, key=lambda option_id: _stable_token(f"{seed_key}|{option_id}", 64))
    canonical_to_display = {canonical_id: display_ids[index] for index, canonical_id in enumerate(canonical_ids)}
    choices = {canonical_to_display[canonical_id]: options[canonical_id] for canonical_id in canonical_ids}
    choices = {key: choices[key] for key in display_ids}
    if canonical_answer not in canonical_to_display:
        raise ValueError(f"Canonical answer {canonical_answer} is not an option in {template['template_id']}")
    return choices, canonical_to_display[canonical_answer], canonical_to_display


def _template_order(template: dict[str, Any]) -> tuple[int, int, str]:
    return (
        STAGE_ORDERS["P1"].index(str(template["skill"])),
        int((template.get("cot") or {}).get("stage_item_order", 1)),
        str(template["template_id"]),
    )


def _validate_generated_policy(
    records: list[dict[str, Any]],
    evidence: dict[str, dict[str, Any]],
    spec: LungP1Spec,
    split_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    errors: list[dict[str, Any]] = []
    excluded = set(spec.excluded_answer_evidence_types)
    for row in records:
        for evidence_id in row["answer_evidence_ids"]:
            item = evidence[evidence_id]
            if item["evidence_type"] in excluded:
                errors.append(
                    {
                        "qa_id": row["qa_id"],
                        "message": "excluded evidence type used as answer evidence",
                        "evidence_type": item["evidence_type"],
                    }
                )
    splits_by_group: dict[str, set[str]] = defaultdict(set)
    for row in split_rows:
        splits_by_group[str(row["split_group_id"])].add(str(row["split"]))
    for group_id, splits in splits_by_group.items():
        if len(splits) != 1:
            errors.append({"split_group_id": group_id, "message": "split group crosses splits"})
    return errors


def build_lung_p1_qa(
    repo_root: Path,
    spec: LungP1Spec,
    *,
    language: str = "zh",
    profile_id: str | None = None,
    splits: set[str] | None = None,
    template_filter: str | None = None,
    limit_videos: int | None = None,
) -> dict[str, Any]:
    repo_root = repo_root.resolve()
    profile_id = profile_id or spec.default_profile_id
    profile = _read_profile(repo_root / spec.profiles_path, profile_id)
    templates, template_payload = _read_templates(repo_root / spec.templates_path)
    if template_filter is not None:
        templates = [item for item in templates if template_filter in str(item["template_id"])]
    templates.sort(key=_template_order)

    videos = read_jsonl(repo_root / spec.videos_path)
    evidence_rows = read_jsonl(repo_root / spec.evidence_path)
    evidence = {str(row["evidence_id"]): row for row in evidence_rows}
    if len(evidence) != len(evidence_rows):
        raise ValueError(f"Duplicate evidence IDs in {spec.evidence_path}")
    grouped = _group_evidence(evidence_rows)
    split_rows = [
        {
            **row,
            "split_group_id": row["group_id"],
            "policy_id": "frozen_assignment",
        }
        for row in frozen_splits(repo_root, spec.dataset_id, videos)
    ]
    assigned = {str(row["video_id"]): str(row["split"]) for row in split_rows}
    selected_splits = splits or set(profile["output_splits"])
    selected_videos = [
        dict(video, split=assigned[str(video["video_id"])])
        for video in videos
        if assigned[str(video["video_id"])] in selected_splits
    ]
    selected_videos.sort(key=lambda row: str(row["video_id"]))
    if limit_videos is not None:
        selected_videos = selected_videos[:limit_videos]
    video_map = {str(video["video_id"]): video for video in selected_videos}

    records: list[dict[str, Any]] = []
    audit_meta: dict[str, dict[str, Any]] = {}
    skipped: list[dict[str, Any]] = []
    for video in selected_videos:
        video_id = str(video["video_id"])
        by_type = grouped.get(video_id, {})
        chain_id = f"{video_id}__p1__chain01"
        video_records: list[dict[str, Any]] = []
        for template in templates:
            template_id = str(template["template_id"])
            rule_id = str(template["gold_policy"]["rule"])
            try:
                gold = GOLD_RULES[rule_id](template, by_type)
            except GoldSkip as exc:
                skipped.append(
                    {
                        "video_id": video_id,
                        "split": video["split"],
                        "template_id": template_id,
                        "skill": template["skill"],
                        "reason": exc.reason,
                        "details": exc.details,
                    }
                )
                continue
            option_seed = (
                f"{profile['option_order']['seed']}|{spec.dataset_id}|{profile_id}|{video_id}|{template_id}"
            )
            choices, answer, permutation = _permuted_choices(
                template, language, option_seed, gold.canonical_answer
            )
            if is_free_text(template):
                answer_rule = (
                    f"{gold.answer_rule} The canonical conclusion is retained as the "
                    "reference answer and scored with the concise visible-evidence rubric."
                )
            else:
                answer_rule = (
                    f"{gold.answer_rule} Deterministic choice permutation maps canonical option "
                    f"{gold.canonical_answer} to displayed option {answer}."
                )
            query_frame = int(video["num_frames"]) - 1
            qa_id = f"{video_id}__{template_id}__end"
            row = {
                "qa_id": qa_id,
                "template_id": template_id,
                "video_id": video_id,
                "split": video["split"],
                "protocol": "P1",
                "skill": template["skill"],
                "chain_id": chain_id,
                "step": 0,
                "depends_on": [],
                "context_from": [],
                "cot": dict(template["cot"]),
                "query": {
                    "frame": query_frame,
                    "trigger": "video_end",
                    "mode": "full_video",
                    "visible_frame_start": 0,
                    "visible_frame_end": query_frame,
                    "end_of_stream": True,
                    "source_end_known": True,
                },
                "runtime_input": {
                    "input_mode": "full_video",
                    "frame_manifest": spec.frames_path.as_posix(),
                    "visible_frame_start": 0,
                    "visible_frame_end": query_frame,
                    "offline_selection_metadata_visible_to_model": False,
                },
                "question": _question(template, language),
                "response_type": template["response"]["type"],
                "choices": choices,
                "answer_evidence_ids": list(gold.evidence_ids),
                "answer_rule": answer_rule,
                "generation_status": "automatic_rule_gold",
            }
            materialize_response(
                row,
                template,
                language,
                gold.canonical_answer if is_free_text(template) else answer,
                reference_answer=choices[answer] if is_free_text(template) else None,
            )
            audit_meta[qa_id] = {
                "gold_policy_id": rule_id,
                "canonical_answer": gold.canonical_answer,
                "choice_permutation": permutation,
                "gold_derivation": gold.derivation,
                "per_item_review_required": False,
            }
            video_records.append(row)
        video_records.sort(key=lambda row: _template_order(next(item for item in templates if item["template_id"] == row["template_id"])))
        for step, row in enumerate(video_records, start=1):
            row["step"] = step
        records.extend(video_records)

    assign_stage_bundle_dependencies(records)
    records.sort(key=lambda row: (str(row["video_id"]), int(row["step"]), str(row["qa_id"])))
    audit_rows = []
    for row in records:
        audit = copy.deepcopy(row)
        audit.update(audit_meta[str(row["qa_id"])])
        audit_rows.append(audit)

    errors = validate_qa_records(records, video_map, evidence, repo_root=repo_root)
    errors.extend(_validate_generated_policy(records, evidence, spec, split_rows))
    stage_patterns = Counter(
        ">".join(
            dict.fromkeys(
                str(stage_name(row))
                for row in sorted(chain_rows, key=lambda item: int(item["step"]))
            )
        )
        for chain_rows in (
            [row for row in records if row["chain_id"] == chain_id]
            for chain_id in sorted({str(row["chain_id"]) for row in records})
        )
    )
    report = {
        "dataset": spec.dataset_id,
        "profile_id": profile_id,
        "language": language,
        "generation_mode": "automatic_rule_gold",
        "template_registry_version": template_payload.get("version"),
        "splits": sorted(selected_splits),
        "canonical_video_count": len(videos),
        "selected_video_count": len(selected_videos),
        "eligible_video_count": len({str(row["video_id"]) for row in records}),
        "qa_count": len(records),
        "rule_audit_count": len(audit_rows),
        "qa_by_skill": dict(sorted(Counter(str(row["skill"]) for row in records).items())),
        "qa_by_template": dict(sorted(Counter(str(row["template_id"]) for row in records).items())),
        "answer_distribution_by_template": {
            template_id: dict(
                sorted(
                    Counter(
                        str(row.get("answer", row.get("reference_answer")))
                        for row in records
                        if row["template_id"] == template_id
                    ).items()
                )
            )
            for template_id in sorted({str(row["template_id"]) for row in records})
        },
        "effective_stage_patterns": dict(sorted(stage_patterns.items())),
        "skipped_count": len(skipped),
        "skipped_by_reason": dict(sorted(Counter(str(row["reason"]) for row in skipped).items())),
        "split_video_counts": dict(sorted(Counter(str(row["split"]) for row in split_rows).items())),
        "split_group_counts": {
            split: len({str(row["split_group_id"]) for row in split_rows if row["split"] == split})
            for split in ("train", "test")
        },
        "excluded_answer_evidence_types": list(spec.excluded_answer_evidence_types),
        "validation_error_count": len(errors),
    }
    return {
        "records": records,
        "audit_rows": audit_rows,
        "splits": split_rows,
        "skipped": skipped,
        "errors": errors,
        "report": report,
    }
