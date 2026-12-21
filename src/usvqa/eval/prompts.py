"""Prompt templates that render only model-visible runtime fields."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from usvqa.runtime.hashing import sha256_file


@dataclass(frozen=True)
class PromptTemplate:
    template_id: str
    path: Path
    content: str
    digest: str
    language: str

    @classmethod
    def load(
        cls,
        template_id: str,
        path: Path,
        language: str = "zh",
        reasoning_mode: str | None = None,
    ) -> "PromptTemplate":
        if language not in {"zh", "en"}:
            raise ValueError(f"Unsupported prompt language: {language}")
        if not path.is_file():
            raise FileNotFoundError(f"Prompt template is missing: {path}")
        content = path.read_text(encoding="utf-8")
        required = {"{question}", "{media_context}"}
        if reasoning_mode != "direct":
            required.add("{prior_context}")
        missing = sorted(token for token in required if token not in content)
        if missing:
            raise ValueError(f"Prompt template is missing placeholders: {missing}")
        return cls(
            template_id=template_id,
            path=path,
            content=content,
            digest=sha256_file(path),
            language=language,
        )

    def render(self, item: dict[str, Any]) -> str:
        model_input = item["model_input"]
        choices = "\n".join(
            f"{choice_id}. {text}" for choice_id, text in model_input["choices"].items()
        )
        replacements = {
            "{question}": str(model_input["question"]),
            "{choices}": choices,
            "{media_context}": _media_context(item, self.language),
            "{prior_context}": _prior_context(
                model_input["conditioned_context"],
                self.language,
            ),
        }
        rendered = self.content
        for token, value in replacements.items():
            rendered = rendered.replace(token, value)
        return rendered.strip()


@dataclass(frozen=True)
class P3GatePromptTemplate:
    template_id: str
    path: Path
    content: str
    digest: str
    language: str
    answer_format: str

    @classmethod
    def load(
        cls,
        template_id: str,
        path: Path,
        language: str = "zh",
        answer_format: str = "binary_gate_json_v1",
    ) -> "P3GatePromptTemplate":
        if language not in {"zh", "en"}:
            raise ValueError(f"Unsupported P3 gate prompt language: {language}")
        if not path.is_file():
            raise FileNotFoundError(f"P3 gate prompt template is missing: {path}")
        content = path.read_text(encoding="utf-8")
        required = {"{gate_question}", "{media_context}"}
        missing = sorted(token for token in required if token not in content)
        if missing:
            raise ValueError(f"P3 gate prompt template is missing placeholders: {missing}")
        return cls(
            template_id=template_id,
            path=path,
            content=content,
            digest=sha256_file(path),
            language=language,
            answer_format=answer_format,
        )

    def render(self, item: dict[str, Any]) -> str:
        replacements = {
            "{gate_question}": str(item["model_input"]["question"]),
            "{media_context}": _p3_gate_media_context(item, self.language),
        }
        rendered = self.content
        for token, value in replacements.items():
            rendered = rendered.replace(token, value)
        return rendered.strip()


def _media_context(item: dict[str, Any], language: str) -> str:
    model_input = item["model_input"]
    media = model_input["media"]
    condition = item["audit"]["input_condition"]
    if condition == "text_only" or not media:
        return "No visual input is provided for this question." if language == "en" else "本题不提供视觉输入。"
    visible_time = model_input["visibility"]["time_metadata_visible_to_model"]
    prior_media = [entry for entry in media if entry["role"] == "prior_stage_evidence"]
    current_media = [entry for entry in media if entry["role"] != "prior_stage_evidence"]
    selected_prior_media = {
        str(visual_item["selected_media_id"])
        for visual_item in (
            (model_input.get("conditioned_context") or {})
            .get("prior_visual_bundle", {})
            .get("items", [])
        )
        if visual_item.get("selected_media_id") is not None
    }
    lines: list[str] = []
    if prior_media:
        lines.append("Current-stage visual input:" if language == "en" else "当前阶段视觉输入：")
    else:
        lines.append(
            "Visual files are provided in the following order:"
            if language == "en"
            else "视觉文件按以下顺序提供："
        )
    lines.extend(_describe_media(current_media, language, visible_time, set()))
    if prior_media:
        lines.append("Prior-stage visual evidence:" if language == "en" else "前序阶段视觉证据：")
        lines.extend(_describe_media(prior_media, language, visible_time, selected_prior_media))
    visibility = model_input["visibility"]
    if item["routing"]["protocol"] != "P2" and visibility["end_of_stream"]:
        lines.append(
            "This is the complete sequence and the end of the sequence has been reached."
            if language == "en"
            else "这是完整序列，当前已到达序列结束。"
        )
    elif item["routing"]["protocol"] != "P2" and any(
        entry["role"] in {"history", "current"} for entry in current_media
    ):
        if item["routing"]["protocol"] == "P4":
            lines.append(
                "History and current-frame files are observed evidence. Candidate images, if present, "
                "are answer alternatives rather than observed continuation. Forecast the unseen future "
                "requested by the question from the observed temporal trajectory."
                if language == "en"
                else "历史帧和当前帧是已观察证据。候选图像（如有）是答案选项，而不是已观察到的后续序列。"
                "请根据已观察到的时间轨迹预测题目所要求的未见未来。"
            )
        else:
            lines.append(
                "Answer only from the currently visible frames; do not infer unseen future frames."
                if language == "en"
                else "只依据当前可见画面回答，不推断未提供的未来画面。"
            )
    return "\n".join(lines)


def _describe_media(
    media: list[dict[str, Any]],
    language: str,
    visible_time: bool,
    selected_media_ids: set[str],
) -> list[str]:
    lines: list[str] = []
    for entry in media:
        role = entry["role"]
        is_video = str(entry.get("mime_type", "")).startswith("video/")
        if language == "en":
            if role == "choice":
                description = f"candidate image for option {entry['choice_id']}"
            elif role == "reference":
                description = "reference frame specified by the question"
            elif role == "current":
                description = "scan video" if is_video else "current observed frame"
            elif role == "history":
                description = "previously observed frame"
            elif role == "prior_stage_evidence":
                description = (
                    "candidate image selected by the nearest prior stage"
                    if entry["media_id"] in selected_media_ids
                    else "candidate image considered by the nearest prior stage"
                    if "_candidate_" in str(entry["upload_name"])
                    else "visual evidence used by the nearest prior stage"
                )
            else:
                description = "diagnostic oracle media"
        else:
            if role == "choice":
                description = f"选项 {entry['choice_id']} 的候选图"
            elif role == "reference":
                description = "题目指定的参考帧"
            elif role == "current":
                description = "扫查视频" if is_video else "当前观察帧"
            elif role == "history":
                description = "历史观察帧"
            elif role == "prior_stage_evidence":
                description = (
                    "最近前序阶段选中的候选图"
                    if entry["media_id"] in selected_media_ids
                    else "最近前序阶段考虑的候选图"
                    if "_candidate_" in str(entry["upload_name"])
                    else "最近前序阶段使用的视觉证据"
                )
            else:
                description = "诊断用 oracle 媒体"
        if visible_time and entry["relative_timestamp_seconds"] is not None:
            if language == "en":
                description += (
                    f", {entry['relative_timestamp_seconds']:+g} seconds relative to the current time"
                )
            else:
                description += f"，相对当前时刻 {entry['relative_timestamp_seconds']:+g} 秒"
        separator = ": " if language == "en" else "："
        lines.append(f"- {entry['upload_name']}{separator}{description}")
    return lines


def _prior_context(context: dict[str, Any] | None, language: str) -> str:
    if context is None:
        return "No prior-stage chain state." if language == "en" else "无前序阶段状态。"
    bundle = context["semantic_stage_bundle"]
    stage = str(bundle["stage"])
    lines: list[str] = []
    for item in bundle["items"]:
        lines.append(f"[{stage}]")
        if item["status"] == "available":
            lines.append(str(item["statement"]))
        else:
            lines.append("Prior-stage answer unavailable or invalid." if language == "en" else "前序阶段答案缺失或无效。")
    return "\n".join(lines)


def _p3_gate_media_context(item: dict[str, Any], language: str) -> str:
    media = item["model_input"]["media"]
    if not media or media[-1]["role"] != "current":
        raise ValueError("P3 gate input must end with exactly one current frame")
    if any(entry["role"] not in {"history", "current"} for entry in media):
        raise ValueError("P3 gate input contains an unsupported media role")
    if language == "en":
        return (
            "Images are provided in chronological order; the last image is the current latest "
            "frame and all preceding images are previously visible history. The video is still "
            "in progress; no future frame or end-of-stream signal is provided."
        )
    return (
        "图像按时间先后顺序提供；最后一张是当前最新帧，其余是此前可见历史。"
        "视频仍在进行中，未提供任何未来帧或结束信号。"
    )
