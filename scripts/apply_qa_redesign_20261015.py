"""Apply the frozen 2026-10-15 QA template redesign to canonical configs."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = ROOT / "configs" / "datasets"

P4_TEXT = {
    "brachial_plexus_us": {
        "no_needle_p4_w1_whether": {
            "zh": "根据过去 13 帧扫查画面，接下来 12 帧内是否会首次确认目标神经已连续稳定可定位 4 帧？",
            "en": "Based on the past 13 scan frames, will the target nerve first be confirmed as continuously and stably localizable for 4 frames within the next 12 frames?",
        },
        "no_needle_p4_w2_when": {
            "zh": "目标神经首次达到连续稳定可定位 4 帧的确认时刻位于接下来的哪个帧范围？",
            "en": "In which upcoming frame range will the target nerve first be confirmed as continuously and stably localizable for 4 frames?",
        },
        "no_needle_p4_w3_what": {
            "zh": "以下哪张候选图是该序列在接下来 12 帧内实际到达的首次稳定可定位确认帧？",
            "en": "Which candidate image is the first stable-localizability confirmation frame actually reached within the next 12 frames of this sequence?",
        },
        "with_needle_p4_w1_whether": {
            "zh": "根据过去 13 帧扫查画面，接下来 12 帧内是否会出现针路与目标神经关系清晰的视图？",
            "en": "Based on the past 13 scan frames, will a view with a clear needle-to-target relationship appear within the next 12 frames?",
        },
        "with_needle_p4_w2_when": {
            "zh": "针路与目标神经关系清晰的视图最早位于接下来的哪个帧范围？",
            "en": "In which upcoming frame range will a view with a clear needle-to-target relationship first appear?",
        },
        "with_needle_p4_w3_what": {
            "zh": "以下哪张候选图是该序列在接下来 12 帧内实际出现的针路与目标神经关系清晰的视图？",
            "en": "Which candidate image is the view with a clear needle-to-target relationship actually appearing within the next 12 frames of this sequence?",
        },
    },
    "busv_breastvid": {
        "single_p4_w1_whether": {
            "zh": "根据过去 13 帧扫查画面，接下来 12 帧内是否会到达该病灶标注框面积最大的标准平面？",
            "en": "Based on the past 13 scan frames, will the sequence reach the standard plane with the largest annotated lesion bounding-box area within the next 12 frames?",
        },
        "single_p4_w2_when": {
            "zh": "该病灶标注框面积最大的标准平面位于接下来的哪个帧范围？",
            "en": "In which upcoming frame range will the standard plane with the largest annotated lesion bounding-box area occur?",
        },
        "single_p4_w3_what": {
            "zh": "以下哪张候选图是该序列在接下来 12 帧内到达的病灶标注框面积最大标准平面？",
            "en": "Which candidate image is the standard plane with the largest annotated lesion bounding-box area reached within the next 12 frames?",
        },
        "multi_p4_w1_whether": {
            "zh": "根据过去 13 帧扫查画面，接下来 12 帧内是否会出现多病灶稳定目标视图？",
            "en": "Based on the past 13 scan frames, will a stable multi-lesion target view appear within the next 12 frames?",
        },
        "multi_p4_w2_when": {
            "zh": "多病灶稳定目标视图最早位于接下来的哪个帧范围？",
            "en": "In which upcoming frame range will the stable multi-lesion target view first appear?",
        },
        "multi_p4_w3_what": {
            "zh": "以下哪张候选图是该序列在接下来 12 帧内实际出现的多病灶稳定目标视图？",
            "en": "Which candidate image is the stable multi-lesion target view actually appearing within the next 12 frames of this sequence?",
        },
    },
    "maternal_fetal_iugc2024": {
        "p4_w1_whether": {
            "zh": "根据过去 3 帧扫查画面，接下来 4 帧内是否会出现可测量的产程超声标准平面？",
            "en": "Based on the past 3 scan frames, will a measurable intrapartum ultrasound standard plane appear within the next 4 frames?",
        },
        "p4_w2_when": {
            "zh": "可测量标准切面最早位于接下来的哪个帧范围？",
            "en": "In which upcoming frame range will the first measurable standard plane appear?",
        },
        "p4_w3_what": {
            "zh": "以下哪张候选图是该序列在接下来 4 帧内首先出现的可测量标准平面？",
            "en": "Which candidate image is the first measurable standard plane appearing within the next 4 frames of this sequence?",
        },
    },
    "thyroid_cine_clip": {
        "p4_w1_whether": {
            "zh": "根据过去 13 帧扫查画面，接下来 12 帧内是否会到达本段序列中病灶分割面积最大的标准平面？",
            "en": "Based on the past 13 scan frames, will the sequence reach its standard plane with the largest lesion segmentation area within the next 12 frames?",
        },
        "p4_w2_when": {
            "zh": "病灶分割面积最大的标准平面位于接下来的哪个帧范围？",
            "en": "In which upcoming frame range will the standard plane with the largest lesion segmentation area occur?",
        },
        "p4_w3_what": {
            "zh": "以下哪张候选图是该序列在接下来 12 帧内到达的病灶分割面积最大标准平面？",
            "en": "Which candidate image is the standard plane with the largest lesion segmentation area reached within the next 12 frames?",
        },
    },
}

SPATIAL_TEXT = {
    "single_p2_s4_location": {
        "zh": "在当前帧中，单个目标区域的中心点位于哪个图像区域？",
        "en": "In the current frame, which image region contains the center of the single target region?",
    },
    "multi_p2_s4_relation": {
        "zh": "在当前帧中，位置偏右的目标，其中心点位于哪个图像区域？",
        "en": "In the current frame, which image region contains the center of the more rightward target?",
    },
    "p1_s4_lesion_quadrant": {
        "zh": "在给定目标帧中，病灶区域的中心点位于哪个图像区域？",
        "en": "In the given target frame, which image region contains the center of the lesion region?",
    },
}

W2_OPTIONS = {
    "brachial_plexus_us": [("接下来第 1-4 帧", "Upcoming frames 1-4"), ("接下来第 5-8 帧", "Upcoming frames 5-8"), ("接下来第 9-12 帧", "Upcoming frames 9-12")],
    "busv_breastvid": [("接下来第 1-4 帧", "Upcoming frames 1-4"), ("接下来第 5-8 帧", "Upcoming frames 5-8"), ("接下来第 9-12 帧", "Upcoming frames 9-12")],
    "thyroid_cine_clip": [("接下来第 1-4 帧", "Upcoming frames 1-4"), ("接下来第 5-8 帧", "Upcoming frames 5-8"), ("接下来第 9-12 帧", "Upcoming frames 9-12")],
    "maternal_fetal_iugc2024": [("接下来第 1 帧", "Upcoming frame 1"), ("接下来第 2 帧", "Upcoming frame 2"), ("接下来第 3-4 帧", "Upcoming frames 3-4")],
}


def is_visual_choice(template: dict) -> bool:
    asset_type = str((template.get("asset_policy") or {}).get("asset_type", ""))
    return "overlay" in asset_type or asset_type == "future_target_frame_candidates"


def main() -> None:
    for path in sorted(CONFIG_ROOT.glob("*/qa_templates.json")):
        dataset = path.parent.name
        payload = json.loads(path.read_text(encoding="utf-8"))
        for template in payload["templates"]:
            template_id = template["template_id"]
            if template.get("protocol") == "P1" and template.get("skill") == "S5":
                template["response"]["type"] = "free_text"
                suffixes = {
                    "zh": "请给出简短结论，并用一句话说明可见画面依据。",
                    "en": "Give a concise conclusion and briefly state one visible image or video observation supporting it.",
                }
                for language, suffix in suffixes.items():
                    text = template["question"].get(language)
                    if text and suffix not in text:
                        template["question"][language] = f"{text} {suffix}"

            replacement = P4_TEXT.get(dataset, {}).get(template_id)
            if replacement:
                template["question"].update(replacement)

            if template.get("protocol") == "P4" and template.get("forecast_step") == "W2":
                for option, (zh, en) in zip(template["response"]["options"], W2_OPTIONS[dataset]):
                    option["text"] = {"zh": zh, "en": en}

            if is_visual_choice(template):
                template["response"]["options"] = template["response"]["options"][:2]
                template["asset_policy"]["candidate_count"] = 2
                if template.get("forecast_step") == "W3":
                    template["asset_policy"]["parameters"]["hard_negative_policy"] = (
                        "same_video_non_history_non_target_pre_query_with_same_video_fallback"
                    )

            if dataset in {"busv_breastvid", "thyroid_cine_clip"} and template_id in SPATIAL_TEXT:
                template["question"].update(SPATIAL_TEXT[template_id])
            if dataset == "busv_breastvid" and template_id == "single_p2_s4_location":
                template.setdefault("scope", {})["query_scope"] = "current_frame"
            if dataset == "busv_breastvid" and template_id == "multi_p2_s4_relation":
                template["gold_policy"]["rule"] = "current_frame_rightward_target_center_quadrant"
                template["gold_policy"]["parameters_ref"] = (
                    "spatial_gold_policies.current_frame_unique_rightward_target_v1"
                )
                template.setdefault("scope", {})["query_scope"] = "current_frame"
                template.setdefault("asset_policy", {}).setdefault("parameters", {})[
                    "target_selection_policy"
                ] = "current_frame_unique_rightward_target"
                template.setdefault("generation_constraints", {})[
                    "implementation_status"
                ] = "ready_from_current_frame_unique_rightward_target"

        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    for path in sorted(CONFIG_ROOT.glob("*/qa_profiles.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        changed = False
        for profile in payload.get("profiles", []):
            if "p4_w3_distractor_video_policy" in profile:
                profile["p4_w3_distractor_video_policy"] = (
                    "same_video_non_history_non_target_pre_query_with_same_video_fallback"
                )
                changed = True
        if changed:
            path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
