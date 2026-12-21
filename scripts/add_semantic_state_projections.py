#!/usr/bin/env python3
"""Materialize deterministic bilingual semantic projections in QA templates.

This is a one-time migration helper. Runtime execution never synthesizes or
summarizes state text.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


LABELS = {
    "action_selection": ("Workflow action", "工作流动作"),
    "context_classification": ("Examination context", "检查场景"),
    "finding_presence": ("Finding visibility", "征象可见性"),
    "future_occurrence": ("Future target occurrence", "未来目标事件"),
    "future_target_selection": ("Future target image", "未来目标图像"),
    "measurement_interval": ("Measurement interval", "测量区间"),
    "spatial_grounding": ("Spatial localization", "空间定位"),
    "supported_conclusion": ("Supported conclusion", "证据支持结论"),
    "temporal_change": ("Temporal change", "时序变化"),
    "temporal_coverage": ("Temporal coverage", "时序覆盖"),
    "temporal_phase": ("Temporal phase", "时序阶段"),
    "temporal_state": ("Temporal state", "时序状态"),
    "temporal_support": ("Temporal support", "连续时序支持"),
    "time_to_target": ("Predicted arrival range", "预测到达区间"),
    "view_adequacy": ("Evidence adequacy", "证据充分性"),
    "visible_evidence_adequacy": ("Visible-evidence adequacy", "可见证据充分性"),
    "visual_temporal_comparison": ("Visual temporal comparison", "视觉时序比较"),
}

SUBJECTS = {
    "action_selection": {
        "en": "the most appropriate next workflow action {scope}",
        "zh": "{scope}最合适的下一步工作流动作",
    },
    "context_classification": {
        "en": "the ultrasound examination or task context {scope}",
        "zh": "{scope}超声检查或任务场景",
    },
    "finding_presence": {
        "en": "the requested ultrasound-finding visibility profile {scope}",
        "zh": "{scope}所问超声征象的可见性模式",
    },
    "spatial_grounding": {
        "en": "the requested spatial localization {scope}",
        "zh": "{scope}所问目标的空间定位",
    },
    "supported_conclusion": {
        "en": "the conclusion supported by the visible evidence {scope}",
        "zh": "{scope}可见证据支持的结论",
    },
    "temporal_change": {
        "en": "the requested temporal change {scope}",
        "zh": "{scope}所问目标的时序变化",
    },
    "temporal_coverage": {
        "en": "the requested evidence coverage {scope}",
        "zh": "{scope}所问证据的覆盖情况",
    },
    "temporal_phase": {
        "en": "the requested event phase {scope}",
        "zh": "{scope}所问事件所处阶段",
    },
    "temporal_state": {
        "en": "the requested temporal state {scope}",
        "zh": "{scope}所问目标的时序状态",
    },
    "temporal_support": {
        "en": "the consecutive-frame support for the current state {scope}",
        "zh": "{scope}当前状态获得的连续帧支持",
    },
    "view_adequacy": {
        "en": "the adequacy of the requested visual evidence {scope}",
        "zh": "{scope}所问视觉证据的充分性",
    },
    "visible_evidence_adequacy": {
        "en": "the adequacy of the currently visible evidence {scope}",
        "zh": "{scope}当前可见证据的充分性",
    },
    "visual_temporal_comparison": {
        "en": "the requested comparison with earlier visible evidence {scope}",
        "zh": "{scope}当前画面与此前可见证据的比较",
    },
}

SCOPES = {
    "P1": {"en": "across the complete video", "zh": "在完整视频中"},
    "P2": {"en": "in the scan", "zh": "在扫查画面中"},
    "P3": {"en": "at the current event-triggered frame", "zh": "在当前事件触发帧"},
    "P4": {"en": "from the currently observed history", "zh": "基于当前已观察历史"},
}

# These questions use bare Yes/No choices, so their propositions are frozen
# explicitly instead of relying on a generic answer wrapper.
BINARY_PROPOSITIONS = {
    ("busv_breastvid", "single_p1_s2_adequacy"): {
        "en": "continuous ROI evidence is consistently available for the single target throughout the full sequence",
        "zh": "完整序列始终为单个目标提供连续且一致的 ROI 证据",
    },
    ("maternal_fetal_iugc2024", "p1_s2_standard_plane_exists"): {
        "en": "the complete video contains a standard plane suitable for HSD/AOP measurement",
        "zh": "完整视频包含适合 HSD/AOP 测量的标准平面",
    },
    ("maternal_fetal_iugc2024", "p2_s2_plane_status"): {
        "en": "the latest currently visible frame is a standard plane",
        "zh": "当前最新可见帧是标准平面",
    },
    ("maternal_fetal_iugc2024", "p3_s2_plane_status"): {
        "en": "the current trigger frame has reached the standard-plane requirement",
        "zh": "当前触发帧已经达到标准平面要求",
    },
}

P4_EVENTS = {
    "brachial_plexus_us": {
        "noun_en": "the first confirmation that the target nerve is continuously and stably localizable for 4 frames",
        "noun_zh": "目标神经连续稳定可定位 4 帧的首次确认",
        "positive_en": "the target nerve will first be confirmed as continuously and stably localizable for 4 frames",
        "negative_en": "the target nerve will not first be confirmed as continuously and stably localizable for 4 frames",
        "positive_zh": "会首次确认目标神经已连续稳定可定位 4 帧",
        "negative_zh": "不会首次确认目标神经已连续稳定可定位 4 帧",
        "horizon_en": "within the next 12 frames",
        "horizon_zh": "在接下来 12 帧内",
    },
    "busv_breastvid": {
        "noun_en": "arrival at the standard plane with the largest annotated lesion bounding-box area",
        "noun_zh": "到达标注病灶边界框面积最大的标准平面",
        "positive_en": "the sequence will reach the standard plane with the largest annotated lesion bounding-box area",
        "negative_en": "the sequence will not reach the standard plane with the largest annotated lesion bounding-box area",
        "positive_zh": "序列会到达标注病灶边界框面积最大的标准平面",
        "negative_zh": "序列不会到达标注病灶边界框面积最大的标准平面",
        "horizon_en": "within the next 12 frames",
        "horizon_zh": "在接下来 12 帧内",
    },
    "maternal_fetal_iugc2024": {
        "noun_en": "the first appearance of a measurable intrapartum ultrasound standard plane",
        "noun_zh": "可测量产程超声标准平面的首次出现",
        "positive_en": "a measurable intrapartum ultrasound standard plane will appear",
        "negative_en": "a measurable intrapartum ultrasound standard plane will not appear",
        "positive_zh": "会出现可测量的产程超声标准平面",
        "negative_zh": "不会出现可测量的产程超声标准平面",
        "horizon_en": "within the next 4 frames",
        "horizon_zh": "在接下来 4 帧内",
    },
    "thyroid_cine_clip": {
        "noun_en": "arrival at the standard plane with the largest lesion segmentation area",
        "noun_zh": "到达病灶分割面积最大的标准平面",
        "positive_en": "the sequence will reach the standard plane with the largest lesion segmentation area",
        "negative_en": "the sequence will not reach the standard plane with the largest lesion segmentation area",
        "positive_zh": "序列会到达病灶分割面积最大的标准平面",
        "negative_zh": "序列不会到达病灶分割面积最大的标准平面",
        "horizon_en": "within the next 12 frames",
        "horizon_zh": "在接下来 12 帧内",
    },
}


def _sentence(text: str) -> str:
    return text.rstrip("。.!?？")


def _projection(dataset: str, template: dict[str, Any]) -> dict[str, Any]:
    question_type = str(template["question_type"])
    template_id = str(template["template_id"])
    protocol = str(template["protocol"])
    stage = str(template.get("skill") or template.get("forecast_step"))
    state_key = str(template.get("task_variant") or question_type)
    label_en, label_zh = LABELS[question_type]
    projection: dict[str, Any] = {
        "schema_version": "semantic_state_projection.v1",
        "projection_id": f"{dataset}.{protocol.lower()}.{template_id}.v1",
        "state_key": state_key,
        "state_label": {"zh": label_zh, "en": label_en},
    }
    response = template["response"]
    if response["type"] == "numeric_interval":
        projection["choice_statement_template"] = {
            "zh": "前序阶段判断：当前关键帧的 AOP 角度位于 {choice_text}。",
            "en": "The prior stage placed the AOP angle in the current key frame in {choice_text}.",
        }
        return projection

    by_choice: dict[str, Any] = {}
    for option in response["options"]:
        choice_id = str(option["id"])
        choice_en = _sentence(str(option["text"]["en"]))
        choice_zh = _sentence(str(option["text"]["zh"]))
        if protocol == "P4":
            event = P4_EVENTS[dataset]
            if stage == "W1":
                positive = choice_id == "A"
                en = f"The prior stage concluded that {event['positive_en'] if positive else event['negative_en']} {event['horizon_en']}."
                zh = f"前序阶段判断：{event['horizon_zh']}{event['positive_zh'] if positive else event['negative_zh']}。"
            elif stage == "W2":
                en = f"The prior stage placed {event['noun_en']} in {choice_en.lower()}."
                zh = f"前序阶段判断：{event['noun_zh']}的时刻位于{choice_zh}。"
            else:
                en = f"The prior stage selected the candidate identified as selected in the prior visual evidence as corresponding to {event['noun_en']} {event['horizon_en']}."
                zh = f"前序阶段选择前序视觉证据中标记为已选中的候选图，作为{event['horizon_zh']}{event['noun_zh']}对应的图像。"
        elif (dataset, template_id) in BINARY_PROPOSITIONS and choice_en in {"Yes", "No"}:
            proposition = BINARY_PROPOSITIONS[(dataset, template_id)]
            if choice_en == "Yes":
                en = f"The prior stage concluded that {proposition['en']}."
                zh = f"前序阶段判断：{proposition['zh']}。"
            else:
                en = f"The prior stage concluded that it is not the case that {proposition['en']}."
                zh = f"前序阶段判断：并非{proposition['zh']}。"
        else:
            subject_template = SUBJECTS[question_type]
            subject_en = subject_template["en"].format(scope=SCOPES[protocol]["en"])
            subject_zh = subject_template["zh"].format(scope=SCOPES[protocol]["zh"])
            if choice_en in {"Overlay A", "Overlay B"}:
                en = f"For {subject_en}, the prior stage selected the candidate identified as selected in the prior visual evidence as the match."
                zh = f"对于{subject_zh}，前序阶段选择前序视觉证据中标记为已选中的叠加图候选作为匹配结果。"
            else:
                en = f"The prior stage characterized {subject_en} as follows: {choice_en}."
                zh = f"前序阶段判断：{subject_zh}为{choice_zh}。"
        by_choice[choice_id] = {
            "value": True if choice_en == "Yes" else False if choice_en == "No" else choice_id,
            "statement": {"zh": zh, "en": en},
        }
    projection["by_choice"] = by_choice
    return projection


def migrate(path: Path, *, check: bool) -> bool:
    document = json.loads(path.read_text(encoding="utf-8"))
    dataset = str(document["dataset"])
    changed = False
    for template in document["templates"]:
        cot = template.get("cot") or {}
        if not bool(cot.get("propagate_answer", False)):
            continue
        expected = _projection(dataset, template)
        if cot.get("state_projection") != expected:
            changed = True
            cot["state_projection"] = expected
            template["cot"] = cot
    if changed and not check:
        path.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return changed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    paths = sorted((args.repo_root / "configs" / "datasets").glob("*/qa_templates.json"))
    changed = [path for path in paths if migrate(path, check=args.check)]
    if args.check and changed:
        raise SystemExit("semantic state projections are stale: " + ", ".join(map(str, changed)))
    print(f"templates={len(paths)} changed={len(changed)} check={args.check}")


if __name__ == "__main__":
    main()
