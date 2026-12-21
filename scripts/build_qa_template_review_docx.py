"""Build a review booklet with one instantiated QA per enabled template."""

from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_ROOT = ROOT / "configs" / "datasets"
QA_ROOT = ROOT / "data" / "annotations" / "benchmark_v1.4"
OUTPUT = ROOT / "outputs" / "reports" / "七个数据集题型汇编.docx"
FONT = "Microsoft YaHei"
P2_CHECKPOINTS = ("25_percent", "50_percent", "75_percent")


CANONICAL_POLICY_DESCRIPTIONS = {
    "p1": "完整视频中的目标出现、代表阶段、关键帧可用性和动作结论由最终 P3 valid_detection_window 派生。",
    "p2": "查询帧按最终 P3 valid_detection_window 判为 before、active 或 after；历史是否出现与当前是否可用分别计算。",
    "p3": "触发帧、有效窗口及触发后的当前状态使用同一最终 P3 valid_detection_window，并在运行时查询帧重新计算。",
    "p4": "W1/W2/W3 使用 query 之后的最终 P3 valid_detection_window onset 与区间内代表帧；未来信息仅供 evaluator 使用。",
}


def load_selected(dataset: str, templates: list[dict]) -> dict[str, list[dict]]:
    wanted = {item["template_id"] for item in templates}
    selected: dict[str, dict[str | None, dict]] = {}
    base = QA_ROOT / dataset
    for name in (
        "p1_p2_p4_qa.zh.jsonl",
        "p1_p2_p4_qa.zh.train.jsonl",
        "p3_qa.zh.jsonl",
        "p3_qa.zh.train.jsonl",
    ):
        path = base / name
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                qa = json.loads(line)
                generated_key = str(qa.get("template_id", ""))
                key = (
                    generated_key
                    if generated_key in wanted
                    else generated_key.split("__", 1)[0]
                )
                if key not in wanted:
                    continue
                checkpoint = (
                    (qa.get("query") or {}).get("checkpoint")
                    if qa.get("protocol") == "P2"
                    else None
                )
                if checkpoint in selected.get(key, {}):
                    continue
                choices = qa.get("choices") or {}
                answer = qa.get("answer")
                free_text = qa.get("response_type") == "free_text"
                if not qa.get("question") or not qa.get("answer_rule"):
                    continue
                if free_text and not qa.get("reference_answer"):
                    continue
                if not free_text and answer not in choices:
                    continue
                assets = list((qa.get("choice_assets") or {}).values())
                if qa.get("reference_asset"):
                    assets.append(qa["reference_asset"])
                if any(not (ROOT / asset).is_file() for asset in assets):
                    continue
                if qa.get("choice_assets") and set(qa["choice_assets"]) != set(choices):
                    continue
                selected.setdefault(key, {})[checkpoint] = qa

    checkpoint_order = {value: index for index, value in enumerate(P2_CHECKPOINTS)}
    return {
        key: [
            qa
            for _, qa in sorted(
                variants.items(),
                key=lambda item: checkpoint_order.get(item[0], len(checkpoint_order)),
            )
        ]
        for key, variants in selected.items()
    }


def set_font(style, size: float, bold: bool = False, color=(0, 0, 0)) -> None:
    style.font.name = FONT
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.color.rgb = RGBColor(*color)
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.rFonts
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    for attr in ("ascii", "hAnsi", "eastAsia", "cs"):
        rfonts.set(qn(f"w:{attr}"), FONT)


def configure(doc: Document) -> None:
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(0.68)
    section.bottom_margin = Inches(0.68)
    section.left_margin = Inches(0.75)
    section.right_margin = Inches(0.75)

    styles = doc.styles
    for name, size, bold in (
        ("Normal", 9.5, False),
        ("Title", 19, True),
        ("Heading 1", 14, True),
        ("Heading 2", 10.5, True),
    ):
        set_font(styles[name], size, bold)
    styles["Normal"].paragraph_format.space_after = Pt(3)
    styles["Normal"].paragraph_format.line_spacing = 1.14
    styles["Title"].paragraph_format.space_after = Pt(13)
    styles["Heading 1"].paragraph_format.space_before = Pt(14)
    styles["Heading 1"].paragraph_format.space_after = Pt(8)
    styles["Heading 2"].paragraph_format.space_before = Pt(12)
    styles["Heading 2"].paragraph_format.space_after = Pt(5)


def add_rule_line(paragraph, label: str, value: str, *, small=False) -> None:
    if paragraph.runs:
        paragraph.add_run().add_break()
    label_run = paragraph.add_run(label)
    label_run.bold = True
    value_run = paragraph.add_run(value)
    if small:
        label_run.font.size = Pt(8.3)
        value_run.font.size = Pt(8.3)


def add_picture(paragraph, relative_path: str, max_width: float, max_height: float) -> None:
    path = ROOT / relative_path
    with Image.open(path) as im:
        width, height = im.size
    scale = min(max_width / width, max_height / height)
    paragraph.add_run().add_picture(str(path), width=Inches(width * scale), height=Inches(height * scale))


def add_images(doc: Document, qa: dict) -> None:
    reference = qa.get("reference_asset")
    if reference:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(2)
        p.add_run("参考原图").bold = True
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(5)
        add_picture(p, reference, 3.45, 1.35)

    assets = qa.get("choice_assets") or {}
    if not assets:
        return
    keys = list(qa["choices"])
    for start in range(0, len(keys), 2):
        table = doc.add_table(rows=1, cols=2)
        table.autofit = False
        for i, key in enumerate(keys[start : start + 2]):
            cell = table.cell(0, i)
            cell.width = Inches(3.48)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(2)
            p.add_run(key).bold = True
            p = cell.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(3)
            add_picture(p, assets[key], 3.15, 1.48)
        for cell in table.rows[0].cells:
            cell._tc.get_or_add_tcPr()
        spacer = doc.add_paragraph()
        spacer.paragraph_format.space_after = Pt(0)
        spacer.paragraph_format.line_spacing = 0.1
        spacer.add_run(" ").font.size = Pt(1)


def describe_policy(policy: dict) -> str:
    fields = []
    for key, value in policy.items():
        if key in ("rule", "answer_source"):
            continue
        rendered = json.dumps(value, ensure_ascii=False, separators=(", ", ": "))
        fields.append(f"{key}: {rendered}")
    return "；".join(fields)


def effective_policy_id(qa: dict) -> str:
    derivation = qa.get("gold_derivation") or {}
    return str(derivation.get("policy_id") or qa["answer_rule"])


def canonical_policy_description(qa: dict) -> str | None:
    derivation = qa.get("gold_derivation") or {}
    policy_id = str(derivation.get("policy_id") or "")
    if "window_start_frame" not in derivation:
        return None
    protocol = str(qa.get("protocol", "")).lower()
    return CANONICAL_POLICY_DESCRIPTIONS.get(protocol) if "interval" in policy_id else None


def describe_derivation(qa: dict) -> str:
    derivation = qa.get("gold_derivation") or {}
    fields = []
    interval_keys = (
        ("query_frame", "query"),
        ("window_start_frame", "window_start"),
        ("window_end_frame", "window_end"),
        ("interval_state", "state"),
        ("entered_by_query", "entered_by_query"),
        ("current_frame_in_window", "current_in_window"),
        ("trigger_policy_id", "trigger_policy"),
    )
    for key, label in interval_keys:
        if key in derivation:
            fields.append(f"{label}={derivation[key]}")

    selection = qa.get("p4_selection") or {}
    for key, label in (
        ("target_definition", "target"),
        ("target_frame", "target_frame"),
        ("w2_bin_index", "W2_bin"),
    ):
        if key in selection and selection[key] is not None:
            fields.append(f"{label}={selection[key]}")
    return "；".join(fields)


def add_question(doc: Document, number: int, template: dict, qa: dict) -> None:
    images = bool(qa.get("choice_assets"))
    h = doc.add_paragraph(style="Heading 2")
    h.paragraph_format.keep_with_next = True
    if images:
        h.paragraph_format.page_break_before = True
    heading = f"第 {number} 题  {template.get('protocol', qa['protocol'])}  {template.get('skill', qa.get('skill', ''))}"
    checkpoint = (qa.get("query") or {}).get("checkpoint")
    if qa.get("protocol") == "P2" and checkpoint:
        heading += f"  检查点 {checkpoint.replace('_percent', '%')}"
    h.add_run(heading)

    p = doc.add_paragraph()
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_after = Pt(5)
    r = p.add_run(f"模板 {template['template_id']}    题目 {qa['qa_id']}")
    r.font.size = Pt(7.5)
    r.font.color.rgb = RGBColor(90, 90, 90)

    p = doc.add_paragraph()
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_after = Pt(6)
    p.add_run(qa["question"])
    legend = (template.get("question") or {}).get("legend")
    if legend and legend.get("zh") and legend["zh"] not in qa["question"]:
        p.add_run("\n" + legend["zh"])

    choices = qa.get("choices") or {}
    if images:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.16)
        p.paragraph_format.space_after = Pt(4)
        p.add_run("    ".join(f"{key}. {value}" for key, value in choices.items()))
    elif choices:
        for index, (key, value) in enumerate(choices.items()):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.16)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.keep_with_next = True
            p.add_run(f"{key}.  {value}")
    add_images(doc, qa)

    policy = template.get("gold_policy") or {}
    gold = doc.add_paragraph()
    gold.paragraph_format.keep_together = True
    gold.paragraph_format.space_after = Pt(9)
    effective_rule = effective_policy_id(qa)
    template_rule = str(policy.get("rule", "未标注"))
    add_rule_line(gold, "生效 Gold policy  ", effective_rule)
    description = canonical_policy_description(qa)
    if description:
        add_rule_line(gold, "跨协议规则  ", description, small=True)
    add_rule_line(gold, "本题答案推导  ", qa["answer_rule"])
    derivation_details = describe_derivation(qa)
    if derivation_details:
        add_rule_line(gold, "实际派生状态  ", derivation_details, small=True)
    template_label = "模板基础规则  "
    if description:
        template_label = "原模板规则（由上述 policy 覆盖）  "
    add_rule_line(
        gold,
        template_label,
        f"{template_rule}  |  answer_source: {policy.get('answer_source', '未标注')}",
        small=True,
    )
    details = describe_policy(policy)
    if details and not description:
        add_rule_line(gold, "模板规则细则  ", details, small=True)
    if qa.get("response_type") == "free_text":
        add_rule_line(gold, "参考回答  ", qa["reference_answer"])
        rubric = qa.get("scoring_rubric") or {}
        add_rule_line(
            gold,
            "评分要点  ",
            f"结论：{rubric.get('required_conclusion', '')}；依据：{rubric.get('required_evidence', '')}",
            small=True,
        )
    else:
        add_rule_line(gold, "正确答案  ", f"{qa['answer']}. {choices[qa['answer']]}")


def main() -> None:
    datasets = OrderedDict()
    missing = []
    for directory in sorted(TEMPLATE_ROOT.iterdir()):
        path = directory / "qa_templates.json"
        if not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        templates = [item for item in payload["templates"] if item.get("enabled") is True]
        selected = load_selected(directory.name, templates)
        datasets[directory.name] = [
            (item, qa)
            for item in templates
            for qa in selected.get(item["template_id"], [])
        ]
        missing.extend((directory.name, item) for item in templates if item["template_id"] not in selected)

    doc = Document()
    configure(doc)
    doc.add_paragraph("七个数据集题型汇编", style="Title")
    doc.add_paragraph(
        f"从七个数据集的启用模板中选取已生成的真实题目，共 {sum(map(len, datasets.values()))} 题。"
        "P2 通用模板分别展示 25%、50% 和 75% 三个检查点；检查点专属模板展示其对应实例。"
        "每题依次列出题目、选项、Gold 规则和正确答案；图像选项展示选项图片，有参考原图时一并展示。"
    )
    manifest = json.loads((QA_ROOT / "release_manifest.json").read_text(encoding="utf-8"))
    counts = manifest["counts"]["zh"]
    doc.add_paragraph(
        "同步版本：Benchmark v1.4 当前冻结发布（中文 QA "
        f"{sum(counts.values()):,} 条；P1 {counts['P1']:,}、P2 {counts['P2']:,}、"
        f"P3 {counts['P3']:,}、P4 {counts['P4']:,}）。"
        "凡记录含 gold_derivation，正文优先展示实际生效的派生 policy；历史模板规则仅作为审计来源。"
    )
    if missing:
        doc.add_paragraph(f"另有 {len(missing)} 个启用模板暂无可核对的生成实例，列于文末。")

    number = 0
    for index, (dataset, pairs) in enumerate(datasets.items()):
        h = doc.add_paragraph(dataset, style="Heading 1")
        if index:
            h.paragraph_format.page_break_before = True
        doc.add_paragraph(f"{len(pairs)} 道代表题")
        for template, qa in pairs:
            number += 1
            add_question(doc, number, template, qa)

    if missing:
        h = doc.add_paragraph("暂无生成实例的启用模板", style="Heading 1")
        h.paragraph_format.page_break_before = True
        for dataset, template in missing:
            p = doc.add_paragraph()
            p.add_run(f"{dataset}  |  {template['template_id']}  |  ").bold = True
            p.add_run((template.get("question") or {}).get("zh", ""))

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUTPUT)
    print(f"output={OUTPUT}")
    print(f"questions={number}; image_questions={sum(bool(q.get('choice_assets')) for pairs in datasets.values() for _, q in pairs)}")
    print("missing=" + ", ".join(f"{dataset}/{item['template_id']}" for dataset, item in missing))


if __name__ == "__main__":
    main()
