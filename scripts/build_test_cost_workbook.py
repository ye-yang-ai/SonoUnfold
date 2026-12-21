#!/usr/bin/env python3
"""Build the editable Benchmark v1.4 API cost and model-selection workbook."""

from __future__ import annotations

from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation


REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = REPO_ROOT / "outputs" / "reports" / "test_api_cost_model_selection.xlsx"

NAVY = "17324D"
BLUE = "2F75B5"
LIGHT_BLUE = "D9EAF7"
PALE_BLUE = "EAF3F8"
GREEN = "548235"
LIGHT_GREEN = "E2F0D9"
AMBER = "BF7B00"
LIGHT_AMBER = "FFF2CC"
RED = "C00000"
LIGHT_RED = "FCE4D6"
GRAY = "66717E"
LIGHT_GRAY = "E7EBEF"
WHITE = "FFFFFF"
THIN_GRAY = Side(style="thin", color="C8D0D8")


DATASETS = [
    ("brachial_plexus_us", 42, 209, 603, 175, 53),
    ("busv_breastvid", 45, 216, 663, 105, 78),
    ("covid_blues", 42, 126, 0, 0, 0),
    ("covidx_us", 26, 72, 0, 0, 0),
    ("maternal_fetal_iugc2024", 340, 2040, 4475, 1558, 731),
    ("pocovid_pocus", 21, 119, 0, 0, 0),
    ("thyroid_cine_clip", 27, 202, 402, 134, 63),
]

# Low estimate is anchored to the completed Qwen3-VL experiments. P3 includes
# the all-stream gate estimate plus a conservative allowance for the S-chain.
LOW_INPUT = {
    "P1": 9_390_848,
    "P2": 18_698_028,
    "P3": 455_000_000,
    "P4": 6_694_814,
}
OUTPUT_BUDGET = {"P1": 80_000, "P2": 38_000, "P3": 176_000, "P4": 6_000}


MODELS = [
    (
        "Qwen3.8-Max",
        "商业API旗舰",
        12.0,
        36.0,
        "不建议全量；保守估计可能单模型超预算",
        "官方原生视频；ChatAnywhere 视频负载仍需 smoke 验证",
    ),
    (
        "Gemini 3.1 Pro Preview",
        "闭源旗舰",
        8.0,
        48.0,
        "能力上界；建议只跑统一高价值子集",
        "官方原生视频；第三方接口需验证文件上传/URL透传",
    ),
    (
        "Gemini 3.8 Flash",
        "闭源主力",
        3.0,
        15.0,
        "核心主力，优先完整测试",
        "官方原生视频；正式比较建议 static 模式",
    ),
    (
        "Kimi K2.6",
        "开放权重/API",
        4.55,
        18.9,
        "通过视频透传 smoke 后再决定是否完整测试",
        "视觉能力已公布；ChatAnywhere 的 K2.6 视频透传未明确",
    ),
    (
        "MiniMax M3",
        "开放权重/API",
        1.68,
        6.72,
        "低成本长视频基线，建议完整测试",
        "官方声明原生图像和视频；第三方接口需 smoke 验证",
    ),
    (
        "Qwen3.5 Plus",
        "商业API主力",
        2.8,
        16.8,
        "Qwen 全量性价比代表；当前按最高阶梯价预算",
        "官方支持视频；实际阶梯输入价为 0.56/1.4/2.8 CA/M",
    ),
    (
        "GPT-6.1 Sol",
        "闭源均衡旗舰",
        2.0,
        10.0,
        "仅计算 P3+P4；使用 ChatAnywhere 低价组 API",
        "低价组已通过有序多图与 P4 smoke；超过 272k 输入 token 后采用更高阶梯价",
    ),
    (
        "Claude Sonnet 5.5",
        "闭源均衡旗舰",
        4.0,
        20.0,
        "仅计算 P3+P4；使用 ChatAnywhere 低价组 API",
        "低价组已通过有序多图与 P4 smoke；不支持原生视频",
    ),
    (
        "GPT-5.6 Luna",
        "GPT低成本主力",
        1.4,
        8.4,
        "仅计算 P3+P4；低成本高并发代表，建议纳入低成本对照",
        "ChatAnywhere价格页：1.4/8.4 CA/M；支持图像，不支持原生视频",
    ),
    (
        "Claude Haiku 5.5",
        "Claude低成本主力",
        0.5,
        2.5,
        "仅计算 P3+P4；价格暂按官方Haiku 5.5美元价×5 CA估算，需ChatAnywhere接口确认",
        "ChatAnywhere公开目录暂未确认该型号；必须先做多图透传和usage smoke",
    ),
]

P3_P4_ONLY_MODELS = {
    "GPT-6.1 Sol",
    "Claude Sonnet 5.5",
    "GPT-5.6 Luna",
    "Claude Haiku 5.5",
}


P3_GATE_REQUESTS = 26_877
P3_FULL_PREFIX_IMAGES = 1_679_764
P3_IMAGE_TOKENS = 267
P3_FIXED_PROMPT_TOKENS = 255
P3_GATE_OUTPUT_TOKENS = 6
P3_SCHAIN_QA = 1_972
P3_REASONING_MODES = 3
P3_EXECUTION_TRACKS = 2
P3_SCHAIN_FIXED_INPUT_TOKENS = 350
P3_SCHAIN_OUTPUT_TOKENS = 30
P3_SCHAIN_CHOICE_IMAGES = 388
P3_FULL_GOLD_SCHAIN_FRAMES = 41_789
P3_FULL_MODEL_SCHAIN_FRAMES = 112_407

PLANS = [
    (
        "A 推荐均衡",
        "3个完整模型 + 2个旗舰只跑P1/P2/P4",
        "最推荐：兼顾完整排名、旗舰上界和预算余量",
        [
            ("Gemini 3.8 Flash", 1, 1, 1, 1),
            ("Qwen3.5 Plus", 1, 1, 1, 1),
            ("MiniMax M3", 1, 1, 1, 1),
            ("Gemini 3.1 Pro Preview", 1, 1, 0, 1),
            ("Qwen3.8-Max", 1, 1, 0, 1),
        ],
    ),
    (
        "B 原始三模型",
        "Gemini Flash + Kimi + MiniMax 全量",
        "预算贴线；Kimi 必须先通过视频透传验证",
        [
            ("Gemini 3.8 Flash", 1, 1, 1, 1),
            ("Kimi K2.6", 1, 1, 1, 1),
            ("MiniMax M3", 1, 1, 1, 1),
        ],
    ),
    (
        "C 质量优先",
        "Gemini Flash + Gemini Pro + MiniMax 全量",
        "保守情形超预算，不建议直接启动",
        [
            ("Gemini 3.8 Flash", 1, 1, 1, 1),
            ("Gemini 3.1 Pro Preview", 1, 1, 1, 1),
            ("MiniMax M3", 1, 1, 1, 1),
        ],
    ),
    (
        "D 最稳全量",
        "Gemini Flash + Qwen3.5 Plus + MiniMax 全量",
        "三个完整结果，预算余量最大",
        [
            ("Gemini 3.8 Flash", 1, 1, 1, 1),
            ("Qwen3.5 Plus", 1, 1, 1, 1),
            ("MiniMax M3", 1, 1, 1, 1),
        ],
    ),
]


def scaled_input(total: int) -> dict[str, int]:
    low_total = sum(LOW_INPUT.values())
    result = {}
    for protocol in ("P1", "P2", "P4"):
        result[protocol] = round(LOW_INPUT[protocol] / low_total * total)
    result["P3"] = total - sum(result.values())
    return result


SCENARIOS = [
    ("低估", LOW_INPUT, "Qwen3-VL 等价低位；用于理解理论下界"),
    ("基准", scaled_input(720_000_000), "用于初步选型；总输入固定为 7.2 亿"),
    ("保守", scaled_input(950_000_000), "覆盖已观察到的跨模型视觉 token 差异"),
]


def apply_title(ws, title: str, subtitle: str, end_col: int) -> None:
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=end_col)
    cell = ws.cell(1, 1, title)
    cell.font = Font(name="Microsoft YaHei", size=18, bold=True, color=WHITE)
    cell.fill = PatternFill("solid", fgColor=NAVY)
    cell.alignment = Alignment(vertical="center")
    ws.row_dimensions[1].height = 34
    ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=end_col)
    cell = ws.cell(2, 1, subtitle)
    cell.font = Font(name="Microsoft YaHei", size=10, color=GRAY)
    cell.alignment = Alignment(wrap_text=True, vertical="center")
    ws.row_dimensions[2].height = 30


def style_header(ws, row: int, start_col: int, end_col: int, fill: str = BLUE) -> None:
    for col in range(start_col, end_col + 1):
        cell = ws.cell(row, col)
        cell.fill = PatternFill("solid", fgColor=fill)
        cell.font = Font(name="Microsoft YaHei", bold=True, color=WHITE)
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = Border(bottom=THIN_GRAY)
    ws.row_dimensions[row].height = 34


def style_table(ws, min_row: int, max_row: int, min_col: int, max_col: int) -> None:
    for row in ws.iter_rows(
        min_row=min_row, max_row=max_row, min_col=min_col, max_col=max_col
    ):
        for cell in row:
            cell.font = Font(name="Microsoft YaHei", size=10)
            cell.alignment = Alignment(vertical="center", wrap_text=True)
            cell.border = Border(bottom=THIN_GRAY)
    for row in range(min_row, max_row + 1):
        if (row - min_row) % 2:
            for col in range(min_col, max_col + 1):
                ws.cell(row, col).fill = PatternFill("solid", fgColor=PALE_BLUE)


def set_widths(ws, widths: dict[str, float]) -> None:
    for column, width in widths.items():
        ws.column_dimensions[column].width = width


def add_number_formats(ws, ranges: list[tuple[int, int, int, int]], fmt: str) -> None:
    for min_row, max_row, min_col, max_col in ranges:
        for row in ws.iter_rows(
            min_row=min_row, max_row=max_row, min_col=min_col, max_col=max_col
        ):
            for cell in row:
                cell.number_format = fmt


def build_statistics_sheet(wb: Workbook) -> None:
    ws = wb.active
    ws.title = "01_统计说明"
    apply_title(
        ws,
        "Benchmark v1.4 Test 成本估算说明",
        "黄色单元格为可调整假设；当前估算基于已完成 smoke/199题实验和 P3 Gate 实验。",
        12,
    )

    headers = ["数据集", "Test视频", "P1 QA", "P2 QA", "P3 QA", "P4 QA", "QA合计"]
    for col, value in enumerate(headers, 1):
        ws.cell(5, col, value)
    style_header(ws, 5, 1, len(headers))

    for row_idx, dataset in enumerate(DATASETS, 6):
        name, videos, p1, p2, p3, p4 = dataset
        values = [name, videos, p1, p2, p3, p4, p1 + p2 + p3 + p4]
        for col, value in enumerate(values, 1):
            ws.cell(row_idx, col, value)
    total_row = 6 + len(DATASETS)
    ws.cell(total_row, 1, "总计")
    for col in range(2, 8):
        letter = get_column_letter(col)
        ws.cell(total_row, col, f"=SUM({letter}6:{letter}{total_row - 1})")
    style_table(ws, 6, total_row, 1, 7)
    for cell in ws[total_row]:
        cell.font = Font(name="Microsoft YaHei", bold=True, color=NAVY)
        cell.fill = PatternFill("solid", fgColor=LIGHT_BLUE)

    ws.cell(16, 1, "Token 预算场景")
    ws.cell(16, 1).font = Font(name="Microsoft YaHei", size=14, bold=True, color=NAVY)
    scenario_headers = [
        "场景",
        "P1输入(M)",
        "P1输出(M)",
        "P2输入(M)",
        "P2输出(M)",
        "P3输入(M)",
        "P3输出(M)",
        "P4输入(M)",
        "P4输出(M)",
        "总输入(M)",
        "总输出(M)",
        "说明",
    ]
    for col, value in enumerate(scenario_headers, 1):
        ws.cell(17, col, value)
    style_header(ws, 17, 1, len(scenario_headers))
    for row_idx, (scenario, input_budget, note) in enumerate(SCENARIOS, 18):
        values = [
            scenario,
            input_budget["P1"] / 1_000_000,
            OUTPUT_BUDGET["P1"] / 1_000_000,
            input_budget["P2"] / 1_000_000,
            OUTPUT_BUDGET["P2"] / 1_000_000,
            input_budget["P3"] / 1_000_000,
            OUTPUT_BUDGET["P3"] / 1_000_000,
            input_budget["P4"] / 1_000_000,
            OUTPUT_BUDGET["P4"] / 1_000_000,
            f"=SUM(B{row_idx},D{row_idx},F{row_idx},H{row_idx})",
            f"=SUM(C{row_idx},E{row_idx},G{row_idx},I{row_idx})",
            note,
        ]
        for col, value in enumerate(values, 1):
            ws.cell(row_idx, col, value)
    style_table(ws, 18, 20, 1, 12)
    for col in range(2, 12):
        ws.cell(19, col).fill = PatternFill("solid", fgColor=LIGHT_AMBER)
    add_number_formats(ws, [(6, total_row, 2, 7)], "#,##0")
    add_number_formats(ws, [(18, 20, 2, 11)], '0.000 "M"')

    notes = [
        "口径：仅 test；535 个视频、12,024 个 QA，不包含 train。",
        "P1/P2/P4：根据 Qwen3-VL 199题的逐请求 usage，按数据集×协议分层外推，覆盖 direct/model-conditioned/gold-conditioned 三种模式。",
        "P3：全流跑到底共 26,877 次 Gate 请求、累计 1,679,764 张可见图；按实测 267 token/图 + 255 token/请求，Qwen3-VL 等价 Gate 输入为 455.351M。",
        "跨模型差异：同一 199题 direct 实验输入分别约 0.332M、0.486M、0.968M，视觉 token 化最大相差约 2.9 倍。",
        "输出预算统一按 0.30M 计，费用主体是输入；实际输出对总价影响很小。",
        "正式横向比较建议固定视频处理策略；不要只对 Gemini 开启 agentic video，否则不同模型看到的证据不等价。",
        "表中所有 token 数量统一使用 M token（百万 token）；最终结算必须以供应商返回的 usage.prompt_tokens / usage.completion_tokens 为准。",
    ]
    ws.cell(23, 1, "估算依据与限制")
    ws.cell(23, 1).font = Font(name="Microsoft YaHei", size=14, bold=True, color=NAVY)
    for index, note in enumerate(notes, 24):
        ws.merge_cells(start_row=index, start_column=1, end_row=index, end_column=12)
        ws.cell(index, 1, f"{index - 23}. {note}")
        ws.cell(index, 1).alignment = Alignment(wrap_text=True, vertical="center")
        ws.cell(index, 1).font = Font(name="Microsoft YaHei", size=10, color=GRAY)
        ws.row_dimensions[index].height = 29

    ws.cell(32, 1, "已完成实验的跨模型 token 差异（199题 direct）")
    ws.cell(32, 1).font = Font(name="Microsoft YaHei", size=14, bold=True, color=NAVY)
    sample_headers = ["模型", "输入token(M)", "输出token(M)", "相对Qwen3输入倍率"]
    for col, value in enumerate(sample_headers, 1):
        ws.cell(33, col, value)
    style_header(ws, 33, 1, 4, fill=GRAY)
    samples = [
        ("Qwen3-VL-8B", 332_156 / 1_000_000, 398 / 1_000_000, 1.0),
        ("Qwen2.5-VL-7B", 485_608 / 1_000_000, 398 / 1_000_000, 485_608 / 332_156),
        ("GLM-4.6V-Flash", 968_276 / 1_000_000, 398 / 1_000_000, 968_276 / 332_156),
    ]
    for row_idx, values in enumerate(samples, 34):
        for col, value in enumerate(values, 1):
            ws.cell(row_idx, col, value)
    style_table(ws, 34, 36, 1, 4)
    add_number_formats(ws, [(34, 36, 2, 3)], '0.000000 "M"')
    add_number_formats(ws, [(34, 36, 4, 4)], "0.00x")

    ws.freeze_panes = "B6"
    ws.auto_filter.ref = f"A5:G{total_row}"
    set_widths(
        ws,
        {
            "A": 30,
            "B": 15,
            "C": 15,
            "D": 15,
            "E": 15,
            "F": 15,
            "G": 15,
            "H": 15,
            "I": 15,
            "J": 17,
            "K": 17,
            "L": 54,
        },
    )
    ws.sheet_view.showGridLines = False


def scenario_formula(column: str, row: int, token_factor: bool) -> str:
    multiplier = f"*$E{row}" if token_factor else ""
    return (
        f"=ROUND(INDEX('01_统计说明'!${column}$18:${column}$20,"
        f"MATCH($B$3,'01_统计说明'!$A$18:$A$20,0)){multiplier},6)"
    )


def build_cost_sheet(wb: Workbook) -> None:
    ws = wb.create_sheet("02_费用计算")
    apply_title(
        ws,
        "模型费用计算器",
        "修改黄色单元格即可重算。价格单位均为 CA / 百万 token；默认每个模型完整运行 P1-P4。",
        24,
    )
    ws["A3"] = "当前场景"
    ws["A3"].font = Font(name="Microsoft YaHei", bold=True, color=NAVY)
    ws["B3"] = "基准"
    ws["B3"].fill = PatternFill("solid", fgColor=LIGHT_AMBER)
    ws["B3"].font = Font(name="Microsoft YaHei", bold=True)
    validation = DataValidation(type="list", formula1='"低估,基准,保守"', allow_blank=False)
    ws.add_data_validation(validation)
    validation.add(ws["B3"])
    ws["D3"] = "预算上限"
    ws["E3"] = 10_000
    ws["E3"].number_format = '#,##0.00 "CA"'
    ws["E3"].fill = PatternFill("solid", fgColor=LIGHT_AMBER)

    headers = [
        "模型",
        "模型属性",
        "输入价",
        "输出价",
        "输入token倍率",
        "P1输入token(M)",
        "P1输出token(M)",
        "P1费用CA",
        "P2输入token(M)",
        "P2输出token(M)",
        "P2费用CA",
        "P3输入token(M)",
        "P3输出token(M)",
        "P3费用CA",
        "P4输入token(M)",
        "P4输出token(M)",
        "P4费用CA",
        "总输入token(M)",
        "总输出token(M)",
        "P124费用CA",
        "总费用CA",
        "预算状态",
        "选型结论",
        "视频/API备注",
    ]
    for col, value in enumerate(headers, 1):
        ws.cell(5, col, value)
    style_header(ws, 5, 1, len(headers))

    protocol_columns = {
        "P1": ("B", "C", "F", "G", "H"),
        "P2": ("D", "E", "I", "J", "K"),
        "P3": ("F", "G", "L", "M", "N"),
        "P4": ("H", "I", "O", "P", "Q"),
    }
    for row_idx, model in enumerate(MODELS, 6):
        name, kind, input_price, output_price, conclusion, video_note = model
        ws.cell(row_idx, 1, name)
        ws.cell(row_idx, 2, kind)
        ws.cell(row_idx, 3, input_price)
        ws.cell(row_idx, 4, output_price)
        ws.cell(row_idx, 5, 1.0)
        for protocol, (input_col, output_col, dest_in, dest_out, dest_cost) in protocol_columns.items():
            enabled = name not in P3_P4_ONLY_MODELS or protocol in {"P3", "P4"}
            ws[f"{dest_in}{row_idx}"] = scenario_formula(input_col, row_idx, True) if enabled else 0
            ws[f"{dest_out}{row_idx}"] = scenario_formula(output_col, row_idx, False) if enabled else 0
            ws[f"{dest_cost}{row_idx}"] = (
                f"={dest_in}{row_idx}*$C{row_idx}+"
                f"{dest_out}{row_idx}*$D{row_idx}"
            )
        ws[f"R{row_idx}"] = f"=SUM(F{row_idx},I{row_idx},L{row_idx},O{row_idx})"
        ws[f"S{row_idx}"] = f"=SUM(G{row_idx},J{row_idx},M{row_idx},P{row_idx})"
        ws[f"T{row_idx}"] = f"=SUM(H{row_idx},K{row_idx},Q{row_idx})"
        ws[f"U{row_idx}"] = f"=SUM(H{row_idx},K{row_idx},N{row_idx},Q{row_idx})"
        ws[f"V{row_idx}"] = f'=IF(U{row_idx}<=$E$3,"预算内","超预算")'
        ws[f"W{row_idx}"] = conclusion
        ws[f"X{row_idx}"] = video_note

    first_model_row = 6
    last_model_row = first_model_row + len(MODELS) - 1
    style_table(ws, first_model_row, last_model_row, 1, 24)
    for row in range(first_model_row, last_model_row + 1):
        for col in range(3, 6):
            ws.cell(row, col).fill = PatternFill("solid", fgColor=LIGHT_AMBER)
    add_number_formats(ws, [(first_model_row, last_model_row, 3, 4)], "0.00")
    add_number_formats(ws, [(first_model_row, last_model_row, 5, 5)], "0.00")
    add_number_formats(
        ws,
        [
            (first_model_row, last_model_row, 6, 7),
            (first_model_row, last_model_row, 9, 10),
            (first_model_row, last_model_row, 12, 13),
            (first_model_row, last_model_row, 15, 16),
            (first_model_row, last_model_row, 18, 19),
        ],
        '0.000 "M"',
    )
    add_number_formats(
        ws,
        [
            (first_model_row, last_model_row, 8, 8),
            (first_model_row, last_model_row, 11, 11),
            (first_model_row, last_model_row, 14, 14),
            (first_model_row, last_model_row, 17, 17),
            (first_model_row, last_model_row, 20, 21),
        ],
        '#,##0.00 "CA"',
    )
    ws.conditional_formatting.add(
        f"U{first_model_row}:U{last_model_row}",
        CellIsRule(operator="greaterThan", formula=["$E$3"], fill=PatternFill("solid", fgColor=LIGHT_RED)),
    )
    ws.conditional_formatting.add(
        f"U{first_model_row}:U{last_model_row}",
        CellIsRule(operator="lessThanOrEqual", formula=["$E$3"], fill=PatternFill("solid", fgColor=LIGHT_GREEN)),
    )

    note_row = last_model_row + 2
    ws.merge_cells(start_row=note_row, start_column=1, end_row=note_row, end_column=24)
    ws.cell(note_row, 1, (
        "使用方法：场景控制全表 token；输入token倍率用于填入 smoke 后观察到的模型差异。"
        "Qwen3.5 Plus 当前按最高阶梯价预算，因此结果偏保守。GPT/Claude 的 P1、P2 固定为 0，"
        "仅计算 P3、P4，并假设最低可用 thinking 与严格短输出。"
        "本页P3仍是早期汇总口径；包含两条轨道和三种mode的最终P3费用请以Sheet4、Sheet5为准。"
    ))
    ws.cell(note_row, 1).fill = PatternFill("solid", fgColor=LIGHT_BLUE)
    ws.cell(note_row, 1).font = Font(name="Microsoft YaHei", color=NAVY)
    ws.cell(note_row, 1).alignment = Alignment(wrap_text=True, vertical="center")
    ws.row_dimensions[note_row].height = 38

    ws.freeze_panes = "F6"
    ws.auto_filter.ref = f"A5:X{last_model_row}"
    widths = {"A": 27, "B": 17, "C": 11, "D": 11}
    for col in ("E",):
        widths[col] = 12
    for col in ("F", "G", "I", "J", "L", "M", "O", "P", "R", "S"):
        widths[col] = 16
    for col in ("H", "K", "N", "Q", "T", "U"):
        widths[col] = 14
    widths.update({"V": 13, "W": 35, "X": 50})
    set_widths(ws, widths)
    ws.sheet_view.showGridLines = False


def model_row(name: str) -> int:
    for index, model in enumerate(MODELS, 6):
        if model[0] == name:
            return index
    raise KeyError(name)


def plan_cost_formula(row: int, scenario_row: int) -> str:
    parts = []
    mapping = [("B", "C", "E"), ("D", "E", "F"), ("F", "G", "G"), ("H", "I", "H")]
    for input_col, output_col, factor_col in mapping:
        parts.append(
            f"('01_统计说明'!${input_col}${scenario_row}*$C{row}+"
            f"'01_统计说明'!${output_col}${scenario_row}*$D{row})*${factor_col}{row}"
        )
    return "=" + "+".join(parts)


def build_plan_sheet(wb: Workbook) -> None:
    ws = wb.create_sheet("03_最佳搭配")
    apply_title(
        ws,
        "10,000 CA 内的模型搭配",
        "组合成本使用同一 token 场景计算，并在保守成本上增加 10% 的失败重试与供应商波动预留。",
        11,
    )
    ws["A3"] = "总预算"
    ws["B3"] = 10_000
    ws["B3"].number_format = '#,##0.00 "CA"'
    ws["B3"].fill = PatternFill("solid", fgColor=LIGHT_AMBER)
    ws["D3"] = "预留比例"
    ws["E3"] = 0.10
    ws["E3"].number_format = "0%"
    ws["E3"].fill = PatternFill("solid", fgColor=LIGHT_AMBER)

    summary_headers = [
        "方案",
        "组成",
        "基准成本",
        "保守成本",
        "保守+预留",
        "预算状态",
        "剩余预算",
        "建议",
    ]
    for col, value in enumerate(summary_headers, 1):
        ws.cell(5, col, value)
    style_header(ws, 5, 1, len(summary_headers))

    detail_start = 13
    detail_rows: list[tuple[str, int, int]] = []
    current_row = detail_start
    for plan_name, description, recommendation, entries in PLANS:
        start = current_row
        for name, p1, p2, p3, p4 in entries:
            source_row = model_row(name)
            ws.cell(current_row, 1, plan_name)
            ws.cell(current_row, 2, name)
            ws.cell(current_row, 3, f"='02_费用计算'!C{source_row}")
            ws.cell(current_row, 4, f"='02_费用计算'!D{source_row}")
            ws.cell(current_row, 5, p1)
            ws.cell(current_row, 6, p2)
            ws.cell(current_row, 7, p3)
            ws.cell(current_row, 8, p4)
            ws.cell(current_row, 9, plan_cost_formula(current_row, 19))
            ws.cell(current_row, 10, plan_cost_formula(current_row, 20))
            current_row += 1
        detail_rows.append((plan_name, start, current_row - 1))

    for summary_row, ((plan_name, description, recommendation, _), (_, start, end)) in enumerate(
        zip(PLANS, detail_rows), 6
    ):
        ws.cell(summary_row, 1, plan_name)
        ws.cell(summary_row, 2, description)
        ws.cell(summary_row, 3, f"=SUM(I{start}:I{end})")
        ws.cell(summary_row, 4, f"=SUM(J{start}:J{end})")
        ws.cell(summary_row, 5, f"=D{summary_row}*(1+$E$3)")
        ws.cell(summary_row, 6, f'=IF(E{summary_row}<=$B$3,"预算内","超预算")')
        ws.cell(summary_row, 7, f"=$B$3-E{summary_row}")
        ws.cell(summary_row, 8, recommendation)

    summary_end = 5 + len(PLANS)
    style_table(ws, 6, summary_end, 1, 8)
    for col in range(1, 9):
        ws.cell(6, col).fill = PatternFill("solid", fgColor=LIGHT_GREEN)
    add_number_formats(ws, [(6, summary_end, 3, 5), (6, summary_end, 7, 7)], '#,##0.00 "CA"')
    ws.conditional_formatting.add(
        f"E6:E{summary_end}",
        CellIsRule(operator="greaterThan", formula=["$B$3"], fill=PatternFill("solid", fgColor=LIGHT_RED)),
    )
    ws.conditional_formatting.add(
        f"E6:E{summary_end}",
        CellIsRule(operator="lessThanOrEqual", formula=["$B$3"], fill=PatternFill("solid", fgColor=LIGHT_GREEN)),
    )

    detail_headers = [
        "方案",
        "模型",
        "输入价",
        "输出价",
        "P1系数",
        "P2系数",
        "P3系数",
        "P4系数",
        "基准成本",
        "保守成本",
    ]
    for col, value in enumerate(detail_headers, 1):
        ws.cell(12, col, value)
    style_header(ws, 12, 1, 10, fill=GRAY)
    style_table(ws, detail_start, current_row - 1, 1, 10)
    add_number_formats(ws, [(detail_start, current_row - 1, 3, 4)], "0.00")
    add_number_formats(ws, [(detail_start, current_row - 1, 9, 10)], '#,##0.00 "CA"')

    note_row = current_row + 2
    ws.merge_cells(start_row=note_row, start_column=1, end_row=note_row, end_column=11)
    ws.cell(note_row, 1, (
        "执行门槛：每个第三方模型先跑覆盖 P1-P4 的小型 smoke，确认视频、多图、usage 字段和失败率；"
        "再把实测 token 倍率填入 Sheet2。Kimi K2.6 未通过视频透传验证时，不进入正式全量组合。"
        "本页保留初始组合对照；全P3最终推荐及完整两轨三mode成本以Sheet5为准。"
    ))
    ws.cell(note_row, 1).fill = PatternFill("solid", fgColor=LIGHT_AMBER)
    ws.cell(note_row, 1).alignment = Alignment(wrap_text=True, vertical="center")
    ws.cell(note_row, 1).font = Font(name="Microsoft YaHei", color=NAVY)
    ws.row_dimensions[note_row].height = 42

    chart = BarChart()
    chart.type = "bar"
    chart.style = 10
    chart.title = "各方案保守成本（含10%预留）"
    chart.x_axis.title = "CA"
    chart.y_axis.title = "方案"
    data = Reference(ws, min_col=5, min_row=5, max_row=summary_end)
    categories = Reference(ws, min_col=1, min_row=6, max_row=summary_end)
    chart.add_data(data, titles_from_data=True)
    chart.set_categories(categories)
    chart.height = 7
    chart.width = 14
    ws.add_chart(chart, "J5")

    ws.freeze_panes = "C6"
    ws.auto_filter.ref = f"A12:J{current_row - 1}"
    set_widths(
        ws,
        {
            "A": 20,
            "B": 48,
            "C": 16,
            "D": 16,
            "E": 16,
            "F": 14,
            "G": 16,
            "H": 46,
            "I": 16,
            "J": 16,
            "K": 3,
        },
    )
    ws.sheet_view.showGridLines = False


def build_p3_full_sheet(wb: Workbook) -> None:
    ws = wb.create_sheet("04_P3全量")
    apply_title(
        ws,
        "P3完整成本：Gate + 两条轨道 × 三种Mode",
        "逐帧Gate只运行一次；触发后的S-chain分别计算model-triggered和gold-triggered，每条轨道均运行direct、model-conditioned、gold-conditioned。",
        15,
    )

    assumption_pairs = [
        ("A3", "Gate请求数", "B3", P3_GATE_REQUESTS),
        ("C3", "每图输入token", "D3", P3_IMAGE_TOKENS),
        ("E3", "Gate固定输入/请求", "F3", P3_FIXED_PROMPT_TOKENS),
        ("G3", "Gate输出/请求", "H3", P3_GATE_OUTPUT_TOKENS),
        ("I3", "S-chain基础QA", "J3", P3_SCHAIN_QA),
        ("K3", "Reasoning modes", "L3", P3_REASONING_MODES),
        ("M3", "Execution tracks", "N3", P3_EXECUTION_TRACKS),
        ("A4", "Model轨道覆盖率", "B4", 1.0),
        ("C4", "S-chain固定输入/请求", "D4", P3_SCHAIN_FIXED_INPUT_TOKENS),
        ("E4", "S-chain输出/请求", "F4", P3_SCHAIN_OUTPUT_TOKENS),
        ("G4", "选项图片/轨道/mode", "H4", P3_SCHAIN_CHOICE_IMAGES),
        (
            "I4",
            "跨模型保守输入倍率",
            "J4",
            f"='01_统计说明'!$F$20/(({P3_FULL_PREFIX_IMAGES}*$D$3+$B$3*$F$3)/1000000)",
        ),
        ("K4", "费用模型", "L4", "Gemini 3.8 Flash"),
    ]
    for label_cell, label, value_cell, value in assumption_pairs:
        ws[label_cell] = label
        ws[label_cell].font = Font(name="Microsoft YaHei", bold=True, color=NAVY)
        ws[value_cell] = value
        ws[value_cell].fill = PatternFill("solid", fgColor=LIGHT_AMBER)
    ws["B4"].number_format = "0%"
    ws["J4"].number_format = "0.00x"

    model_validation = DataValidation(
        type="list",
        formula1='"' + ",".join(model[0] for model in MODELS) + '"',
        allow_blank=False,
    )
    ws.add_data_validation(model_validation)
    model_validation.add(ws["L4"])

    pricing_pairs = [
        (
            "A5",
            "输入价CA/M",
            "B5",
            "=INDEX('02_费用计算'!$C$6:$C$15,MATCH($L$4,'02_费用计算'!$A$6:$A$15,0))",
        ),
        (
            "C5",
            "输出价CA/M",
            "D5",
            "=INDEX('02_费用计算'!$D$6:$D$15,MATCH($L$4,'02_费用计算'!$A$6:$A$15,0))",
        ),
        (
            "E5",
            "输入token倍率",
            "F5",
            "=INDEX('02_费用计算'!$E$6:$E$15,MATCH($L$4,'02_费用计算'!$A$6:$A$15,0))",
        ),
        ("G5", "Gate输出token(M)", "H5", "=$B$3*$H$3/1000000"),
        ("I5", "S-chain请求数", "J5", "=$J$3*$L$3*(1+$B$4)"),
        ("K5", "S-chain输出token(M)", "L5", "=$J$5*$F$4/1000000"),
        (
            "M5",
            "P124保守费用CA",
            "N5",
            '=IF(OR($L$4="GPT-6.1 Sol",$L$4="Claude Sonnet 5.5"),'
            "'01_统计说明'!$H$20*$B$5*$F$5+'01_统计说明'!$I$20*$D$5,"
            "('01_统计说明'!$B$20+'01_统计说明'!$D$20+'01_统计说明'!$H$20)*$B$5*$F$5+"
            "('01_统计说明'!$C$20+'01_统计说明'!$E$20+'01_统计说明'!$I$20)*$D$5)",
        ),
    ]
    for label_cell, label, value_cell, value in pricing_pairs:
        ws[label_cell] = label
        ws[label_cell].font = Font(name="Microsoft YaHei", bold=True, color=NAVY)
        ws[value_cell] = value
    add_number_formats(ws, [(5, 5, 2, 6)], "0.00")
    ws["H5"].number_format = '0.000 "M"'
    ws["J5"].number_format = "#,##0"
    ws["L5"].number_format = '0.000 "M"'
    ws["N5"].number_format = '#,##0.00 "CA"'

    headers = [
        "方案",
        "保留前序帧",
        "每次最多可见帧",
        "Gate累计图片张次",
        "Gold轨道S帧张次/mode",
        "Model轨道S帧上界/mode",
        "Gate输入token(M)",
        "S-chain输入token(M)",
        "P3输入合计·Qwen等价(M)",
        "P3保守输入token(M)",
        "P3输出token(M)",
        "节省输入token(M)",
        "节省比例",
        "最终P3价格CA",
        "总价格CA",
    ]
    for col, value in enumerate(headers, 1):
        ws.cell(8, col, value)
    style_header(ws, 8, 1, len(headers))

    baseline_row = 9
    baseline_values = [
        "完整历史（基准）",
        "全部历史",
        "随流长度增长",
        P3_FULL_PREFIX_IMAGES,
        P3_FULL_GOLD_SCHAIN_FRAMES,
        P3_FULL_MODEL_SCHAIN_FRAMES,
        f"=(D{baseline_row}*$D$3+$B$3*$F$3)/1000000",
        f"=((((E{baseline_row}+$H$4)*$L$3)+((F{baseline_row}+$H$4)*$L$3*$B$4))*$D$3+"
        f"$J$3*$L$3*(1+$B$4)*$D$4)/1000000",
        f"=G{baseline_row}+H{baseline_row}",
        f"=I{baseline_row}*$J$4",
        "=$H$5+$L$5",
        0,
        0,
        f"=J{baseline_row}*$B$5*$F$5+K{baseline_row}*$D$5",
        f"=N{baseline_row}+$N$5",
    ]
    for col, value in enumerate(baseline_values, 1):
        ws.cell(baseline_row, col, value)

    last_row = baseline_row
    style_table(ws, baseline_row, last_row, 1, 15)
    for col in range(1, 16):
        ws.cell(baseline_row, col).fill = PatternFill("solid", fgColor=LIGHT_BLUE)
    add_number_formats(ws, [(baseline_row, last_row, 4, 6)], "#,##0")
    add_number_formats(ws, [(baseline_row, last_row, 7, 12)], '0.000 "M"')
    add_number_formats(ws, [(baseline_row, last_row, 13, 13)], "0.00%")
    add_number_formats(ws, [(baseline_row, last_row, 14, 15)], '#,##0.00 "CA"')

    note_row = last_row + 3
    ws.cell(note_row, 1, "口径说明")
    ws.cell(note_row, 1).font = Font(name="Microsoft YaHei", size=14, bold=True, color=NAVY)
    notes = [
        "这里仅使用完整历史（基准）口径，不再比较前4/8/16/32/64帧等有限记忆方案。",
        "S-chain包含direct、model-conditioned、gold-conditioned三种mode，并同时预算model-triggered与gold-triggered两条轨道。",
        "Gold轨道帧张次按test的真实confirmation frame精确统计；Model轨道默认按100%触发且触发较晚的上界估算，可在B4调整覆盖率。",
        "S-chain固定输入默认350 token/请求，用于覆盖问题文本和conditioned历史答案；选项图片已单独计入，每条轨道每种mode共388张。",
        "P3输出同时包含Gate输出和两条轨道的三种mode输出；此前仅有的0.176M输出预算主要覆盖Gate，现已纠正。",
        "P3保守输入在Qwen等价结构成本上应用跨模型保守倍率；价格再乘Sheet2中可编辑的模型token倍率。",
        "总价格=P3完整价格+保守场景P124费用；GPT/Claude的P124只计算P4。",
        "完整历史会保留每条视频的全部前缀帧，因此这是P3输入token的上界式基准。",
    ]
    for offset, note in enumerate(notes, 1):
        row = note_row + offset
        ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=15)
        ws.cell(row, 1, f"{offset}. {note}")
        ws.cell(row, 1).alignment = Alignment(wrap_text=True, vertical="center")
        ws.cell(row, 1).font = Font(name="Microsoft YaHei", size=10, color=GRAY)
        ws.row_dimensions[row].height = 28

    ws.freeze_panes = "D9"
    ws.auto_filter.ref = f"A8:O{last_row}"
    set_widths(
        ws,
        {
            "A": 25,
            "B": 15,
            "C": 18,
            "D": 19,
            "E": 21,
            "F": 23,
            "G": 18,
            "H": 20,
            "I": 24,
            "J": 21,
            "K": 18,
            "L": 20,
            "M": 14,
            "N": 18,
            "O": 18,
        },
    )
    ws.sheet_view.showGridLines = False


def build_final_recommendation_sheet(wb: Workbook) -> None:
    ws = wb.create_sheet("05_最终推荐")
    apply_title(
        ws,
        "10,000 CA 内且 P3 全覆盖的最终推荐",
        "四供应商主方案采用完整历史 P3；完整计入1次Gate、2条execution track和每轨3种reasoning mode，Kimi须先通过多图透传smoke。",
        10,
    )

    controls = [
        ("A3", "预算上限", "B3", 10_000),
        ("D3", "预留比例", "E3", 0.10),
        ("G3", "P3口径", "H3", "完整历史（基准）"),
        (
            "I3",
            "保守P3输入token(M)",
            "J3",
            "='04_P3全量'!$J$9",
        ),
    ]
    for label_cell, label, value_cell, value in controls:
        ws[label_cell] = label
        ws[label_cell].font = Font(name="Microsoft YaHei", bold=True, color=NAVY)
        ws[value_cell] = value
        ws[value_cell].fill = PatternFill("solid", fgColor=LIGHT_AMBER)
    ws["B3"].number_format = '#,##0.00 "CA"'
    ws["E3"].number_format = "0%"
    ws["J3"].number_format = '0.000 "M"'

    headers = [
        "模型",
        "定位",
        "输入价CA/M",
        "输出价CA/M",
        "输入token倍率",
        "P124费用CA",
        "最终P3价格CA",
        "单模型总价格CA",
        "P3覆盖/准入",
        "选择理由",
    ]
    for col, value in enumerate(headers, 1):
        ws.cell(5, col, value)
    style_header(ws, 5, 1, 10)

    selected_models = [
        ("Gemini 3.8 Flash", "性价比主力", "主力模型，成本低且代表性强"),
        ("Kimi K2.6", "国产多样性", "覆盖Moonshot；通过多图透传smoke后准入"),
        ("Qwen3.5 Plus", "国产主流对照", "Qwen系列性价比代表"),
        ("MiniMax M3", "低成本基线", "低成本长视频基线"),
    ]
    for row_idx, (name, positioning, reason) in enumerate(selected_models, 6):
        source_row = model_row(name)
        ws.cell(row_idx, 1, name)
        ws.cell(row_idx, 2, positioning)
        ws.cell(row_idx, 3, f"='02_费用计算'!C{source_row}")
        ws.cell(row_idx, 4, f"='02_费用计算'!D{source_row}")
        ws.cell(row_idx, 5, f"='02_费用计算'!E{source_row}")
        ws.cell(
            row_idx,
            6,
            f"=(('01_统计说明'!$B$20+'01_统计说明'!$D$20+"
            f"'01_统计说明'!$H$20)*C{row_idx}*E{row_idx})+"
            f"(('01_统计说明'!$C$20+'01_统计说明'!$E$20+"
            f"'01_统计说明'!$I$20)*D{row_idx})",
        )
        ws.cell(
            row_idx,
            7,
            f"=$J$3*C{row_idx}*E{row_idx}+'04_P3全量'!$K$9*D{row_idx}",
        )
        ws.cell(row_idx, 8, f"=F{row_idx}+G{row_idx}")
        ws.cell(
            row_idx,
            9,
            "447/447；smoke后准入" if name == "Kimi K2.6" else "447/447 test流",
        )
        ws.cell(row_idx, 10, reason)

    first_row = 6
    last_row = first_row + len(selected_models) - 1
    style_table(ws, first_row, last_row, 1, 10)
    add_number_formats(ws, [(first_row, last_row, 3, 5)], "0.00")
    add_number_formats(ws, [(first_row, last_row, 6, 8)], '#,##0.00 "CA"')

    summary_rows = {
        12: ("四模型合计", f"=SUM(H{first_row}:H{last_row})"),
        13: ("含10%预留", "=B12*(1+$E$3)"),
        14: ("预算状态", '=IF(B13<=$B$3,"预算内","超预算")'),
        15: ("剩余预算", "=$B$3-B13"),
    }
    for row, (label, formula) in summary_rows.items():
        ws.cell(row, 1, label)
        ws.cell(row, 2, formula)
        ws.cell(row, 1).font = Font(name="Microsoft YaHei", bold=True, color=NAVY)
        ws.cell(row, 2).fill = PatternFill(
            "solid", fgColor=LIGHT_GREEN if row != 14 else LIGHT_BLUE
        )
    for row in (12, 13, 15):
        ws.cell(row, 2).number_format = '#,##0.00 "CA"'

    notes = [
        "最终推荐：Gemini Flash、Kimi K2.6、Qwen3.5 Plus、MiniMax M3，覆盖四家供应商并完整运行P3。",
        "费用已经完整计入一次Gate，以及model-triggered/gold-triggered两条轨道各自的三种reasoning mode。",
        "Kimi准入smoke依次测试1、5、17、33和35张图片，检查图片顺序、无静默丢图、usage字段、请求限制与连续稳定性。",
        "Kimi多图smoke只验证P3/P4；P1/P2原生视频上传必须单独验证，不能用多图通过结果替代。",
        "若Kimi smoke失败，则由Gemini 3.1 Pro Preview替补；替补费用应按本页完整历史公式重新计算。",
        "不选Qwen3.8-Max：成本较高且与Qwen3.5 Plus代表性重叠；不选GPT/Claude：不能运行P1/P2且P3/P4成本较高。",
        "Model-triggered默认按100%触发的成本上界；实际漏检或未触发时对应S-chain会跳过，因此实际费用可能更低。",
        "本页展示六个模型：视频模型完整计算 P1-P4，GPT/Claude 只计算 P3/P4。",
    ]
    note_start = 18
    for offset, note in enumerate(notes):
        row = note_start + offset
        ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=10)
        ws.cell(row, 1, f"{offset + 1}. {note}")
        ws.cell(row, 1).font = Font(name="Microsoft YaHei", size=10, color=GRAY)
        ws.cell(row, 1).alignment = Alignment(wrap_text=True, vertical="center")
        ws.row_dimensions[row].height = 30

    ws.freeze_panes = "A6"
    set_widths(
        ws,
        {
            "A": 27,
            "B": 20,
            "C": 15,
            "D": 15,
            "E": 16,
            "F": 17,
            "G": 18,
            "H": 19,
            "I": 17,
            "J": 48,
        },
    )
    ws.sheet_view.showGridLines = False


def build_video_models_sheet(wb: Workbook) -> None:
    ws = wb.create_sheet("06_六模型费用")
    apply_title(
        ws,
        "六模型：按输入能力计算 P1-P4 费用",
        "支持视频输入的模型计算 P1-P4；GPT/Claude 不支持原生视频输入，仅计算 P3/P4。P3 使用完整历史（基准）口径。",
        20,
    )

    controls = [
        ("A3", "预算上限", "B3", 10_000),
        ("D3", "预留比例", "E3", 0.10),
        ("G3", "P1输入token(M)", "H3", "='01_统计说明'!$B$20"),
        ("I3", "P1输出token(M)", "J3", "='01_统计说明'!$C$20"),
        ("K3", "P2输入token(M)", "L3", "='01_统计说明'!$D$20"),
        ("M3", "P2输出token(M)", "N3", "='01_统计说明'!$E$20"),
        ("A4", "P3输入token(M)", "B4", "='04_P3全量'!$J$9"),
        ("C4", "P3输出token(M)", "D4", "='04_P3全量'!$K$9"),
        ("E4", "P4输入token(M)", "F4", "='01_统计说明'!$H$20"),
        ("G4", "P4输出token(M)", "H4", "='01_统计说明'!$I$20"),
    ]
    for label_cell, label, value_cell, value in controls:
        ws[label_cell] = label
        ws[label_cell].font = Font(name="Microsoft YaHei", bold=True, color=NAVY)
        ws[value_cell] = value
        ws[value_cell].fill = PatternFill("solid", fgColor=LIGHT_AMBER)
    ws["B3"].number_format = '#,##0.00 "CA"'
    ws["E3"].number_format = "0%"
    for cell in ("H3", "J3", "L3", "N3", "B4", "D4", "F4", "H4"):
        ws[cell].number_format = '0.000 "M"'

    headers = [
        "模型",
        "定位",
        "输入价CA/M",
        "输出价CA/M",
        "P1输入token(M)",
        "P1输出token(M)",
        "P1费用CA",
        "P2输入token(M)",
        "P2输出token(M)",
        "P2费用CA",
        "P3输入token(M)",
        "P3输出token(M)",
        "P3费用CA",
        "P4输入token(M)",
        "P4输出token(M)",
        "P4费用CA",
        "P1+P2+P3+P4合计CA",
        "含10%预留CA",
        "测评范围",
        "价格/准入说明",
    ]
    for col, value in enumerate(headers, 1):
        ws.cell(5, col, value)
    style_header(ws, 5, 1, len(headers), fill=GRAY)

    models = [
        ("GPT-5.6 Luna", "GPT低成本主力", False, "ChatAnywhere公开价格：1.4/8.4 CA/M；支持图像，不支持原生视频"),
        ("Claude Haiku 5.5", "Claude低成本主力", False, "暂按官方0.10/0.50美元×5 CA估算；ChatAnywhere公开目录需确认"),
        ("Gemini 3.8 Flash", "性价比主力", True, "ChatAnywhere参考价：3/15 CA/M；原生视频能力需按接口 smoke 确认"),
        ("Qwen3.5 Plus", "国产主流对照", True, "按当前表中最高阶梯输入价 2.8/16.8 CA/M；官方视频能力需 smoke 确认"),
        ("Kimi K2.6", "国产多样性", True, "4.55/18.9 CA/M；必须先完成多图透传和 usage smoke"),
        ("MiniMax M3", "低成本视频基线", True, "1.68/6.72 CA/M；官方视频声明，第三方视频透传需 smoke 确认"),
    ]
    for row_idx, (name, positioning, supports_video, note) in enumerate(models, 6):
        source_row = model_row(name)
        ws.cell(row_idx, 1, name)
        ws.cell(row_idx, 2, positioning)
        ws.cell(row_idx, 3, f"='02_费用计算'!C{source_row}")
        ws.cell(row_idx, 4, f"='02_费用计算'!D{source_row}")
        ws.cell(row_idx, 5, f"=$H$3*'02_费用计算'!E{source_row}" if supports_video else 0)
        ws.cell(row_idx, 6, "=$J$3" if supports_video else 0)
        ws.cell(row_idx, 7, f"=E{row_idx}*C{row_idx}+F{row_idx}*D{row_idx}" if supports_video else 0)
        ws.cell(row_idx, 8, f"=$L$3*'02_费用计算'!E{source_row}" if supports_video else 0)
        ws.cell(row_idx, 9, "=$N$3" if supports_video else 0)
        ws.cell(row_idx, 10, f"=H{row_idx}*C{row_idx}+I{row_idx}*D{row_idx}" if supports_video else 0)
        ws.cell(row_idx, 11, f"=$B$4*'02_费用计算'!E{source_row}")
        ws.cell(row_idx, 12, "=$D$4")
        ws.cell(row_idx, 13, f"=K{row_idx}*C{row_idx}+L{row_idx}*D{row_idx}")
        ws.cell(row_idx, 14, "=$F$4")
        ws.cell(row_idx, 15, "=$H$4")
        ws.cell(row_idx, 16, f"=N{row_idx}*C{row_idx}+O{row_idx}*D{row_idx}")
        ws.cell(row_idx, 17, f"=G{row_idx}+J{row_idx}+M{row_idx}+P{row_idx}")
        ws.cell(row_idx, 18, f"=Q{row_idx}*(1+$E$3)")
        ws.cell(row_idx, 19, "P1-P4" if supports_video else "仅P3/P4；P1/P2不测")
        ws.cell(row_idx, 20, note)

    last_model_row = 5 + len(models)
    style_table(ws, 6, last_model_row, 1, 20)
    add_number_formats(ws, [(6, last_model_row, 3, 4)], "0.00")
    add_number_formats(ws, [(6, last_model_row, 5, 6), (6, last_model_row, 8, 9), (6, last_model_row, 11, 12), (6, last_model_row, 14, 15)], '0.000 "M"')
    add_number_formats(ws, [(6, last_model_row, 7, 7), (6, last_model_row, 10, 10), (6, last_model_row, 13, 13), (6, last_model_row, 16, 18)], '#,##0.00 "CA"')

    summary_rows = [
        (14, "六模型最低费用", f"=MIN(Q6:Q{last_model_row})"),
        (15, "含10%预留", "=B14*(1+$E$3)"),
        (16, "预算状态", '=IF(B15<=$B$3,"预算内","超预算")'),
    ]
    for row, label, formula in summary_rows:
        ws.cell(row, 1, label)
        ws.cell(row, 2, formula)
        ws.cell(row, 1).font = Font(name="Microsoft YaHei", bold=True, color=NAVY)
        ws.cell(row, 2).fill = PatternFill("solid", fgColor=LIGHT_GREEN if row != 16 else LIGHT_BLUE)
    for row in (14, 15):
        ws.cell(row, 2).number_format = '#,##0.00 "CA"'

    ws.cell(19, 1, "口径说明")
    ws.cell(19, 1).font = Font(name="Microsoft YaHei", size=14, bold=True, color=NAVY)
    notes = [
        "P3 使用 Sheet4 的完整历史（基准）输入和输出，包含一次 Gate、model-triggered/gold-triggered 两条轨道，以及每条轨道的三种 reasoning mode。",
        "支持视频输入的四个模型使用 Sheet1 的保守 P1/P2/P4 token；GPT/Claude 的 P1/P2 token 和费用固定为 0，仅计算 P3/P4。",
        "GPT-5.6 Luna 和 Claude Haiku 5.5 当前不支持原生视频输入，但仍保留作为 P3/P4 的非视频模型对照；如通过第三方视频透传验证，可另行调整范围。",
        "所有 token 数量统一为 M（百万 token）；Excel 打开时会自动重算公式。",
    ]
    for offset, note in enumerate(notes, 1):
        row = 19 + offset
        ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=20)
        ws.cell(row, 1, f"{offset}. {note}")
        ws.cell(row, 1).font = Font(name="Microsoft YaHei", size=10, color=GRAY)
        ws.cell(row, 1).alignment = Alignment(wrap_text=True, vertical="center")
        ws.row_dimensions[row].height = 30

    ws.freeze_panes = "C6"
    ws.auto_filter.ref = f"A5:T{last_model_row}"
    set_widths(
        ws,
        {
            "A": 24,
            "B": 20,
            "C": 14,
            "D": 14,
            "E": 16,
            "F": 16,
            "G": 15,
            "H": 16,
            "I": 16,
            "J": 15,
            "K": 16,
            "L": 16,
            "M": 15,
            "N": 16,
            "O": 16,
            "P": 15,
            "Q": 18,
            "R": 18,
            "S": 22,
            "T": 62,
        },
    )
    ws.sheet_view.showGridLines = False


def build_workbook() -> Path:
    wb = Workbook()
    wb.calculation.calcMode = "auto"
    wb.calculation.fullCalcOnLoad = True
    wb.calculation.forceFullCalc = True
    build_statistics_sheet(wb)
    build_cost_sheet(wb)
    build_plan_sheet(wb)
    build_p3_full_sheet(wb)
    build_final_recommendation_sheet(wb)
    build_video_models_sheet(wb)
    wb.properties.title = "Benchmark v1.4 Test API Cost and Model Selection"
    wb.properties.subject = "Token estimates, CA cost calculator, and plans under 10,000 CA"
    wb.properties.creator = "Codex"
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    wb.save(OUTPUT_PATH)

    # Reopen once so generation fails immediately if the xlsx package is invalid.
    check = load_workbook(OUTPUT_PATH, data_only=False)
    assert check.sheetnames == [
        "01_统计说明",
        "02_费用计算",
        "03_最佳搭配",
        "04_P3全量",
        "05_最终推荐",
        "06_六模型费用",
    ]
    check.close()
    return OUTPUT_PATH


if __name__ == "__main__":
    print(build_workbook())
