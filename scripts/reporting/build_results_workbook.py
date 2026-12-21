#!/usr/bin/env python3
"""Build the USVQA experiment-results Markdown report."""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = REPO_ROOT / "outputs/results/legacy_reference_experiment_results.md"
P3_GATE_MIGRATION = (
    REPO_ROOT / "configs/eval/legacy/pilots/p3_gate_binary_label_en_v1_migration.yaml"
)
MODES = ("direct", "model_conditioned", "gold_conditioned")
PROTOCOLS = ("P1", "P2", "P3", "P4")
STAGES = ("S1", "S2", "S3", "S4", "S5", "W1", "W2", "W3")


@dataclass(frozen=True)
class ModelDef:
    key: str
    display_name: str
    category: str
    aliases: tuple[str, ...]
    source: str


MODEL_DEFS = (
    ModelDef("gpt-5.6-luna", "GPT-5.6 Luna", "商用闭源", ("gpt-5.6-luna",), "ChatAnywhere"),
    ModelDef(
        "claude-haiku-5.5",
        "Claude Haiku 5.5",
        "商用闭源",
        ("claude-haiku-5-5", "claude haiku 5.5"),
        "ChatAnywhere",
    ),
    ModelDef(
        "gemini-3.8-flash",
        "Gemini 3.8 Flash",
        "商用闭源",
        ("gemini-3.8-flash",),
        "ChatAnywhere",
    ),
    ModelDef("qwen3.5-plus", "Qwen3.5 Plus", "商用闭源", ("qwen3.5-plus",), "ChatAnywhere"),
    ModelDef("kimi-k2.6", "Kimi K2.6", "商用闭源", ("kimi-k2.6",), "ChatAnywhere"),
    ModelDef("minimax-m3", "MiniMax M3", "商用闭源", ("minimax-m3",), "ChatAnywhere"),
    ModelDef(
        "qwen2.5-vl-7b",
        "Qwen2.5-VL-7B-Instruct",
        "通用开源",
        ("qwen2-5-vl-7b", "qwen2.5-vl-7b"),
        "local_transformers",
    ),
    ModelDef(
        "qwen3-vl-8b",
        "Qwen3-VL-8B-Instruct",
        "通用开源",
        ("qwen3-vl-8b",),
        "local_transformers",
    ),
    ModelDef(
        "qwen3-vl-30b-a3b",
        "Qwen3-VL-30B-A3B-Instruct",
        "通用开源",
        ("qwen3-vl-30b-a3b",),
        "local_transformers",
    ),
    ModelDef(
        "minicpm-v-4.5",
        "MiniCPM-V-4.5",
        "通用开源",
        ("minicpm-v-4-5", "minicpm-v-4_5", "minicpm-v-4.5"),
        "local_transformers",
    ),
    ModelDef(
        "llava-onevision-1.5-8b",
        "LLaVA-OneVision-1.5-8B",
        "通用开源",
        ("llava-onevision-1-5-8b", "llava-onevision-1.5-8b"),
        "local_transformers",
    ),
    ModelDef(
        "glm-4.6v-flash",
        "GLM-4.6V-Flash",
        "通用开源",
        ("glm-4-6v-flash", "glm-4.6v-flash"),
        "local_transformers",
    ),
    ModelDef(
        "internvl3.5-8b",
        "InternVL3.5-8B",
        "通用开源",
        ("internvl3-5-8b", "internvl3_5-8b", "internvl3.5-8b"),
        "local_transformers",
    ),
    ModelDef(
        "gemma-3-27b-it",
        "Gemma 3 27B IT",
        "通用开源",
        ("gemma-3-27b-it", "gemma-3-27b"),
        "local_transformers",
    ),
    ModelDef(
        "medgemma-1.5-4b",
        "MedGemma 1.5 4B",
        "医学开源",
        ("medgemma-1-5-4b", "medgemma-1.5-4b"),
        "local_transformers",
    ),
    ModelDef(
        "medgemma-27b",
        "MedGemma-27B-IT",
        "医学开源",
        ("medgemma-27b",),
        "local_transformers",
    ),
    ModelDef(
        "huatuogpt-vision-7b",
        "HuatuoGPT-Vision-7B",
        "医学开源",
        ("huatuogpt-vision-7b",),
        "local_transformers",
    ),
    ModelDef(
        "lingshu-i-8b",
        "Lingshu-I-8B",
        "医学开源",
        ("lingshu-i-8b",),
        "local_transformers",
    ),
    ModelDef(
        "lingshu-32b",
        "Lingshu-32B",
        "医学开源",
        ("lingshu-32b",),
        "local_transformers",
    ),
    ModelDef(
        "llava-med-7b",
        "LLaVA-Med",
        "医学开源",
        ("llava-med-7b", "llava-med"),
        "local_transformers",
    ),
)
MODEL_BY_KEY = {model.key: model for model in MODEL_DEFS}
NATIVE_VIDEO_MODEL_KEYS = {
    "gemini-3.8-flash",
    "qwen3.5-plus",
    "kimi-k2.6",
    "minimax-m3",
    "qwen2.5-vl-7b",
    "qwen3-vl-8b",
    "qwen3-vl-30b-a3b",
    "minicpm-v-4.5",
    "llava-onevision-1.5-8b",
    "glm-4.6v-flash",
    "lingshu-32b",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--legacy-reference", action="store_true", help="Generate a legacy-only diagnostic report; not a UTEval 1.5 result.")
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_number}")
            rows.append(value)
    return rows


def match_model(*values: Any) -> ModelDef | None:
    text = " ".join(str(value) for value in values if value is not None).lower().replace("_", "-")
    # Match more specific aliases first so Lingshu-I is not confused with other Lingshu runs.
    for model in sorted(MODEL_DEFS, key=lambda item: max(map(len, item.aliases)), reverse=True):
        if any(alias.lower().replace("_", "-") in text for alias in model.aliases):
            return model
    return None


def yaml_scalar(text: str, section: str, key: str) -> str | None:
    in_section = False
    section_indent = 0
    for raw_line in text.splitlines():
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip())
        stripped = raw_line.strip()
        if stripped == f"{section}:":
            in_section = True
            section_indent = indent
            continue
        if in_section and indent <= section_indent:
            in_section = False
        if in_section:
            match = re.match(rf"{re.escape(key)}:\s*(.*?)\s*$", stripped)
            if match:
                return match.group(1).strip("'\"")
    return None


def normalize_mode(value: str | None, run_id: str) -> str | None:
    candidate = (value or run_id).lower().replace("-", "_")
    for mode in ("gold_conditioned", "model_conditioned", "direct"):
        if mode in candidate:
            return mode
    return None


def macro_f1(rows: Iterable[dict[str, Any]]) -> float | None:
    objective = [row for row in rows if row.get("scored", True)]
    labels = sorted({str(row.get("gold_answer")) for row in objective if row.get("gold_answer") is not None})
    if not labels:
        return None
    scores = []
    for label in labels:
        tp = sum(row.get("gold_answer") == label and row.get("prediction") == label for row in objective)
        fp = sum(row.get("gold_answer") != label and row.get("prediction") == label for row in objective)
        fn = sum(row.get("gold_answer") == label and row.get("prediction") != label for row in objective)
        denominator = 2 * tp + fp + fn
        scores.append(2 * tp / denominator if denominator else 0.0)
    return sum(scores) / len(scores)


def wilson_interval(correct: int, total: int) -> tuple[float | None, float | None]:
    if total <= 0:
        return None, None
    z = 1.959963984540054
    proportion = correct / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total)) / denominator
    return max(0.0, center - margin), min(1.0, center + margin)


def video_id_from_input(row: dict[str, Any]) -> str:
    media = (row.get("model_input") or {}).get("media") or []
    for item in media:
        path = str(item.get("path", "")).replace("\\", "/")
        marker = "/media/"
        if marker in path:
            suffix = path.split(marker, 1)[1].split("/")
            if len(suffix) >= 2:
                return "/".join(suffix[:2])
    routing = row.get("routing") or {}
    return str(routing.get("chain_id") or row.get("qa_id") or "unknown")


def mean_or_none(values: Iterable[float | None]) -> float | None:
    clean = [value for value in values if value is not None]
    return sum(clean) / len(clean) if clean else None


@dataclass
class QaRun:
    path: Path
    model: ModelDef
    mode: str
    metrics: dict[str, Any]
    results: list[dict[str, Any]]
    inputs: dict[str, dict[str, Any]]
    predictions: dict[str, dict[str, Any]]

    @property
    def run_id(self) -> str:
        return self.path.name

    @property
    def protocols(self) -> tuple[str, ...]:
        return tuple(sorted({str(row.get("protocol")) for row in self.results if row.get("protocol")}))

    def subset(self, protocol: str | None = None, stage: str | None = None) -> list[dict[str, Any]]:
        return [
            row
            for row in self.results
            if (protocol is None or row.get("protocol") == protocol)
            and (stage is None or row.get("stage") == stage)
        ]

    def summary(self, protocol: str | None = None, stage: str | None = None) -> dict[str, Any]:
        rows = self.subset(protocol, stage)
        objective = [row for row in rows if row.get("scored", True)]
        correct = sum(bool(row.get("correct")) for row in objective)
        total = len(objective)
        low, high = wilson_interval(correct, total)
        by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
        by_video: dict[str, list[dict[str, Any]]] = defaultdict(list)
        chance_values: list[float] = []
        for row in objective:
            by_dataset[str(row.get("dataset_id", "unknown"))].append(row)
            input_row = self.inputs.get(str(row.get("qa_id")))
            if input_row:
                by_video[video_id_from_input(input_row)].append(row)
                choices = (input_row.get("model_input") or {}).get("choices") or {}
                if choices:
                    chance_values.append(1 / len(choices))
        dataset_accuracies = [
            sum(bool(row.get("correct")) for row in group) / len(group)
            for group in by_dataset.values()
            if group
        ]
        video_accuracies = [
            sum(bool(row.get("correct")) for row in group) / len(group)
            for group in by_video.values()
            if group
        ]
        statuses = defaultdict(int)
        for row in objective:
            statuses[str(row.get("status", "unknown"))] += 1
        chance = mean_or_none(chance_values)
        accuracy = correct / total if total else None
        chance_normalized = None
        if accuracy is not None and chance is not None and chance < 1:
            chance_normalized = (accuracy - chance) / (1 - chance)
        qa_ids = {str(row.get("qa_id")) for row in objective}
        predictions = [self.predictions[qa_id] for qa_id in qa_ids if qa_id in self.predictions]
        latencies = [float(row["latency_ms"]) for row in predictions if row.get("latency_ms") is not None]
        total_input_tokens = sum(int((row.get("usage") or {}).get("input_tokens") or 0) for row in predictions)
        total_output_tokens = sum(int((row.get("usage") or {}).get("output_tokens") or 0) for row in predictions)
        return {
            "correct": correct,
            "total": total,
            "accuracy": accuracy,
            "macro_f1": macro_f1(objective),
            "ci_low": low,
            "ci_high": high,
            "dataset_macro": mean_or_none(dataset_accuracies),
            "video_macro": mean_or_none(video_accuracies),
            "dataset_count": len(by_dataset),
            "video_count": len(by_video),
            "worst_dataset": min(dataset_accuracies) if dataset_accuracies else None,
            "chance": chance,
            "chance_normalized": chance_normalized,
            "answered_rate": statuses.get("answered", 0) / total if total else None,
            "failure_rate": 1 - statuses.get("answered", 0) / total if total else None,
            "mean_latency_ms": mean_or_none(latencies),
            "total_input_tokens": total_input_tokens,
            "total_output_tokens": total_output_tokens,
        }

    def chain_summary(self, protocol: str) -> dict[str, Any]:
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in self.subset(protocol=protocol):
            input_row = self.inputs.get(str(row.get("qa_id")))
            chain_id = str(((input_row or {}).get("routing") or {}).get("chain_id") or "")
            if chain_id:
                groups[chain_id].append(row)
        exact = sum(bool(group) and all(bool(row.get("correct")) for row in group) for group in groups.values())
        total = len(groups)
        return {"exact": exact, "total": total, "accuracy": exact / total if total else None}


def discover_qa_runs() -> list[QaRun]:
    runs: list[QaRun] = []
    for path in sorted((REPO_ROOT / "outputs/runs").iterdir()):
        if not path.is_dir() or "full" not in path.name.lower() or "smoke" in path.name.lower():
            continue
        required = (path / "metrics.json", path / "per_item_results.jsonl", path / "compiled_inputs.jsonl")
        if not all(item.is_file() for item in required):
            continue
        metrics = read_json(path / "metrics.json")
        if metrics.get("split") != "test" or metrics.get("language") != "en":
            continue
        config_text = (path / "run_config.yaml").read_text(encoding="utf-8") if (path / "run_config.yaml").is_file() else ""
        model_name = yaml_scalar(config_text, "model", "name")
        model = match_model(path.name, model_name)
        mode = normalize_mode(yaml_scalar(config_text, "prompt", "reasoning_mode"), path.name)
        if model is None or mode not in MODES:
            continue
        results = read_jsonl(path / "per_item_results.jsonl")
        inputs = {str(row.get("qa_id")): row for row in read_jsonl(path / "compiled_inputs.jsonl")}
        predictions_path = path / "predictions.jsonl"
        predictions = (
            {str(row.get("qa_id")): row for row in read_jsonl(predictions_path)}
            if predictions_path.is_file()
            else {}
        )
        runs.append(QaRun(path, model, mode, metrics, results, inputs, predictions))
    return runs


def select_protocol_runs(runs: Iterable[QaRun]) -> dict[tuple[str, str, str], QaRun]:
    selected: dict[tuple[str, str, str], QaRun] = {}
    for run in runs:
        for protocol in run.protocols:
            key = (run.model.key, run.mode, protocol)
            existing = selected.get(key)
            score = (run.summary(protocol)["total"], run.run_id)
            existing_score = (
                (existing.summary(protocol)["total"], existing.run_id) if existing else (-1, "")
            )
            if score > existing_score:
                selected[key] = run
    return selected


def invalid_p3_gate_run_prefixes() -> set[str]:
    if not P3_GATE_MIGRATION.is_file():
        return set()
    migration = yaml.safe_load(P3_GATE_MIGRATION.read_text(encoding="utf-8"))
    if not isinstance(migration, dict):
        raise ValueError(f"Expected P3 protocol migration object: {P3_GATE_MIGRATION}")
    rows = migration.get("invalid_gate_runs") or []
    if not isinstance(rows, list):
        raise ValueError("P3 protocol migration invalid_gate_runs must be a list")
    return {
        str(row["run_prefix"])
        for row in rows
        if isinstance(row, dict) and row.get("status") == "invalid_output_protocol"
    }


def discover_p3_gate_reports() -> list[dict[str, Any]]:
    reports: list[dict[str, Any]] = []
    invalid_prefixes = invalid_p3_gate_run_prefixes()
    report_roots = (
        REPO_ROOT / "outputs/reports/p3_v1_4_en",
        REPO_ROOT / "outputs/reports/p3_v1_4_en_binary_label_v1",
        REPO_ROOT / "outputs/reports/p3_v1_4_en_binary_choice_v1",
        REPO_ROOT / "outputs/reports/p3_v1_4_en_binary_choice_xy_v1",
    )
    paths = sorted(path for root in report_roots for path in root.glob("*.gate.json"))
    for path in paths:
        try:
            data = read_json(path)
        except (json.JSONDecodeError, ValueError):
            continue
        schema = str(data.get("schema_version", ""))
        if schema != "p3_full_gate_summary.v1":
            continue
        run_group = str(data.get("run_group_id", path.stem)).lower()
        if "en-test-447" not in run_group:
            continue
        if run_group in invalid_prefixes:
            continue
        instance_count = int(data.get("instance_count") or 0)
        if instance_count != 447 or (data.get("split_counts") or {}).get("test") != 447:
            continue
        rates = data.get("rates") or {}
        if float(rates.get("system_failure_rate") or 0.0) != 0.0:
            continue
        model = match_model(data.get("model"), run_group)
        if model is None:
            continue
        reports.append(
            {"path": path, "data": data, "model": model, "scope": "test-447 跨数据集", "language": "en"}
        )
    return reports


def discover_p3_chains() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    invalid_gate_prefixes = invalid_p3_gate_run_prefixes()
    pattern = "p3-*-v1-4-en-test-447-*-s-chain/batch_state.json"
    for state_path in sorted((REPO_ROOT / "outputs/runs").glob(pattern)):
        root = state_path.parent
        gate_prefix = root.name.removesuffix("-s-chain")
        if gate_prefix in invalid_gate_prefixes:
            continue
        state = read_json(state_path)
        if state.get("status") != "completed" or int(state.get("instance_count") or 0) != 447:
            continue
        model = match_model(state.get("model"), root.name)
        if model is None:
            continue
        for track in state.get("tracks") or ():
            track_dir = root / str(track)
            source_path = track_dir / "runtime_qa.evaluator_only.jsonl"
            if not source_path.is_file():
                continue
            sources = {str(item["qa_id"]): item for item in read_jsonl(source_path)}
            for mode in state.get("modes") or ():
                mode = str(mode)
                run_state = (state.get("runs") or {}).get(f"{track}:{mode}") or {}
                run_dir = track_dir / mode
                if mode not in MODES or run_state.get("status") != "completed":
                    continue
                metrics = read_json(run_dir / "metrics.json")
                compiled = {
                    str(item["qa_id"]): item for item in read_jsonl(run_dir / "compiled_inputs.jsonl")
                }
                predictions = {
                    str(item["qa_id"]): item for item in read_jsonl(run_dir / "predictions.jsonl")
                }
                chain_results: dict[str, list[bool]] = defaultdict(list)
                for qa_id, source in sources.items():
                    gold_text = (source.get("choices") or {}).get(str(source.get("answer")))
                    displayed_choices = (compiled[qa_id].get("model_input") or {}).get("choices") or {}
                    displayed_gold = [key for key, text in displayed_choices.items() if text == gold_text]
                    if len(displayed_gold) != 1:
                        raise ValueError(f"Cannot resolve displayed gold choice for {qa_id}")
                    prediction = predictions.get(qa_id) or {}
                    is_correct = (
                        prediction.get("status") == "completed"
                        and prediction.get("prediction") == displayed_gold[0]
                    )
                    chain_results[str(source.get("chain_id"))].append(is_correct)

                counts = metrics.get("counts") or {}
                item_count = int(counts.get("scored_items") or 0)
                correct = int(counts.get("correct_items") or 0)
                computed_correct = sum(sum(results) for results in chain_results.values())
                if item_count != len(sources) or correct != computed_correct:
                    raise ValueError(f"P3 item count mismatch in {run_dir}")

                stage_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
                for breakdown in metrics.get("breakdowns") or []:
                    stage = str((breakdown.get("dimensions") or {}).get("stage") or "")
                    if not stage:
                        continue
                    breakdown_counts = breakdown.get("counts") or {}
                    stage_counts[stage][0] += int(breakdown_counts.get("correct_items") or 0)
                    stage_counts[stage][1] += int(breakdown_counts.get("scored_items") or 0)

                rows.append(
                    {
                        "model": model,
                        "run_group": root.name,
                        "track": str(track),
                        "mode": mode,
                        "chains": len(chain_results),
                        "exact": sum(all(results) for results in chain_results.values()),
                        "items": item_count,
                        "correct": correct,
                        "failures": int(counts.get("api_failures") or 0)
                        + int(counts.get("parse_failures") or 0)
                        + int(counts.get("missing_predictions") or 0),
                        "macro_f1_values": [float((metrics.get("metrics") or {}).get("macro_f1"))],
                        "stage_counts": stage_counts,
                        "path": state_path,
                    }
                )
    return rows


def status_text(available: bool) -> str:
    return "已完成" if available else "待完成"


def build_sheets(
    runs: list[QaRun],
    selected: dict[tuple[str, str, str], QaRun],
    p3_reports: list[dict[str, Any]],
    p3_chains: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    generated = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    notes_rows = [
        ["生成时间", generated],
        ["主口径", "Benchmark v1.4 / test / English；只纳入带完整评分文件的 full run。"],
        ["排除项", "smoke、199题 pilot、val、未完成 run 不进入主结果；P3 仅纳入英文 test-447、无 system failure 且双轨六组均完成的正式结果。"],
        ["Reasoning mode", "Direct=无历史；Model-conditioned=模型自身上游答案；Gold-conditioned=gold 上游答案（oracle 诊断，不是可部署主分）。"],
        ["P3口径", "Gate 用 event-window recall 等事件检测指标；两条链分别是 model_triggered 与 gold_triggered，不与普通 QA accuracy 混为一个总分。"],
        ["推荐主指标", "Item accuracy + Wilson 95% CI、macro-F1、video macro、dataset macro、chain exact、失败率。"],
        ["P3推荐指标", "Event-window recall、early false trigger、missed event、delay、negative specificity（有负样本时）、S-chain item/chain exact。"],
        ["效率指标", "平均请求延迟、输入/输出 token、P3 请求数与累计可见图像数；闭源模型另记录实际费用和缓存命中率。"],
        ["更新命令", "python3 scripts/reporting/build_results_workbook.py"],
        ["输出文件", str(DEFAULT_OUTPUT.relative_to(REPO_ROOT))],
    ]

    gate_models = {report["model"].key for report in p3_reports}
    chain_models = {row["model"].key for row in p3_chains}
    overview_rows = []
    for model in MODEL_DEFS:
        direct_protocols = {
            protocol
            for protocol in ("P1", "P2", "P4")
            if (model.key, "direct", protocol) in selected
        }
        notes = []
        if model.category == "商用闭源":
            notes.append("预留行；当前审批规范禁止未授权收费测试")
        if model.key in chain_models:
            notes.append("已发现 P3 两条 S-chain")
        overview_rows.append(
            [
                model.category,
                model.display_name,
                model.source,
                status_text("P1" in direct_protocols)
                if model.key in NATIVE_VIDEO_MODEL_KEYS
                else "不适用",
                status_text("P2" in direct_protocols)
                if model.key in NATIVE_VIDEO_MODEL_KEYS
                else "不适用",
                status_text(model.key in gate_models),
                status_text("P4" in direct_protocols),
                "；".join(notes),
            ]
        )

    main_rows = []
    for model in MODEL_DEFS:
        for mode in MODES:
            summaries: dict[str, dict[str, Any]] = {}
            for protocol in ("P1", "P2", "P4"):
                run = selected.get((model.key, mode, protocol))
                if run:
                    summaries[protocol] = run.summary(protocol)
            total = sum(summary["total"] for summary in summaries.values())
            correct = sum(summary["correct"] for summary in summaries.values())
            low, high = wilson_interval(correct, total)
            direct_total = direct_correct = 0
            for protocol in summaries:
                direct_run = selected.get((model.key, "direct", protocol))
                if direct_run:
                    direct_summary = direct_run.summary(protocol)
                    direct_total += direct_summary["total"]
                    direct_correct += direct_summary["correct"]
            delta = None
            if total and direct_total and total == direct_total:
                delta = correct / total - direct_correct / direct_total
            main_rows.append(
                [
                    model.category,
                    model.display_name,
                    mode,
                    summaries.get("P1", {}).get("accuracy"),
                    summaries.get("P1", {}).get("total"),
                    summaries.get("P2", {}).get("accuracy"),
                    summaries.get("P2", {}).get("total"),
                    summaries.get("P4", {}).get("accuracy"),
                    summaries.get("P4", {}).get("total"),
                    correct / total if total else None,
                    total or None,
                    low,
                    high,
                    delta,
                    ",".join(summaries) if summaries else "待完成",
                ]
            )

    stage_rows = []
    chain_rows = []
    diagnostic_rows = []
    dataset_rows = []
    used_runs: dict[str, QaRun] = {}
    for (model_key, mode, protocol), run in sorted(selected.items()):
        used_runs[run.run_id] = run
        model = MODEL_BY_KEY[model_key]
        for stage in STAGES:
            if mode != "direct" and stage in {"S1", "W1"}:
                continue
            summary = run.summary(protocol, stage)
            if not summary["total"]:
                continue
            stage_rows.append(
                [
                    model.category,
                    model.display_name,
                    mode,
                    protocol,
                    stage,
                    summary["accuracy"],
                    summary["correct"],
                    summary["total"],
                    summary["macro_f1"],
                    run.run_id,
                ]
            )
        chain = run.chain_summary(protocol)
        chain_rows.append(
            [
                model.category,
                model.display_name,
                mode,
                protocol,
                chain["accuracy"],
                chain["exact"],
                chain["total"],
                run.run_id,
            ]
        )
        summary = run.summary(protocol)
        diagnostic_rows.append(
            [
                model.category,
                model.display_name,
                mode,
                protocol,
                summary["accuracy"],
                summary["macro_f1"],
                summary["ci_low"],
                summary["ci_high"],
                summary["video_macro"],
                summary["video_count"],
                summary["dataset_macro"],
                summary["dataset_count"],
                summary["worst_dataset"],
                summary["chance"],
                summary["chance_normalized"],
                summary["answered_rate"],
                summary["failure_rate"],
                summary["mean_latency_ms"],
                summary["total_input_tokens"],
                summary["total_output_tokens"],
                run.run_id,
            ]
        )
        by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in run.subset(protocol=protocol):
            by_dataset[str(row.get("dataset_id", "unknown"))].append(row)
        for dataset, rows in sorted(by_dataset.items()):
            correct = sum(bool(row.get("correct")) for row in rows)
            dataset_rows.append(
                [
                    model.category,
                    model.display_name,
                    mode,
                    protocol,
                    dataset,
                    correct / len(rows) if rows else None,
                    correct,
                    len(rows),
                    macro_f1(rows),
                    run.run_id,
                ]
            )

    p3_gate_rows = []
    for report in sorted(p3_reports, key=lambda item: (item["model"].display_name, item["scope"])):
        data = report["data"]
        rates = data.get("rates") or {}
        delay = data.get("delay_frames_on_window_hits") or {}
        resources = data.get("resources") or {}
        p3_gate_rows.append(
            [
                report["model"].category,
                report["model"].display_name,
                report["scope"],
                report["language"],
                data.get("instance_count"),
                data.get("positive_instance_count"),
                data.get("negative_instance_count"),
                rates.get("exact_onset_accuracy"),
                rates.get("event_window_recall"),
                rates.get("early_false_trigger_rate"),
                rates.get("late_outside_window_rate"),
                rates.get("missed_event_rate"),
                rates.get("negative_stream_specificity"),
                rates.get("negative_false_trigger_rate"),
                rates.get("system_failure_rate"),
                delay.get("mean"),
                delay.get("median"),
                resources.get("gate_request_count"),
                resources.get("total_visible_images"),
                resources.get("mean_request_latency_ms"),
                str(report["path"].relative_to(REPO_ROOT)),
            ]
        )

    p3_chain_rows = []
    for row in sorted(p3_chains, key=lambda item: (item["model"].display_name, item["track"], item["mode"])):
        stage_values: list[Any] = []
        for stage in ("S1", "S2", "S3", "S4", "S5"):
            if row["mode"] != "direct" and stage == "S1":
                stage_values.extend([None, None])
                continue
            correct, total = row["stage_counts"].get(stage, (0, 0))
            stage_values.extend([correct / total if total else None, total or None])
        p3_chain_rows.append(
            [
                row["model"].category,
                row["model"].display_name,
                row["track"],
                row["mode"],
                row["correct"] / row["items"] if row["items"] else None,
                row["correct"],
                row["items"],
                row["exact"] / row["chains"] if row["chains"] else None,
                row["exact"],
                row["chains"],
                mean_or_none(row["macro_f1_values"]),
                row["failures"],
                *stage_values,
                row["run_group"],
            ]
        )

    run_index_rows = []
    for run in sorted(used_runs.values(), key=lambda item: item.run_id):
        run_index_rows.append(
            [
                "普通QA",
                run.model.category,
                run.model.display_name,
                run.mode,
                ",".join(run.protocols),
                len(run.results),
                "已纳入",
                str(run.path.relative_to(REPO_ROOT)),
            ]
        )
    for report in p3_reports:
        run_index_rows.append(
            [
                "P3 Gate",
                report["model"].category,
                report["model"].display_name,
                "gate",
                "P3",
                report["data"].get("instance_count"),
                "已纳入",
                str(report["path"].relative_to(REPO_ROOT)),
            ]
        )
    for row in p3_chains:
        run_index_rows.append(
            [
                "P3 S-chain",
                row["model"].category,
                row["model"].display_name,
                f"{row['track']} / {row['mode']}",
                "P3",
                row["items"],
                "已纳入",
                str(row["path"].relative_to(REPO_ROOT)),
            ]
        )

    return [
        sheet("00_说明", "USVQA 实验结果报告", "口径、指标定义与更新方式。", ["项目", "说明"], notes_rows, [22, 105]),
        sheet(
            "01_模型总览",
            "模型与完成状态",
            "状态按 Direct 正式 full test 结果判断；conditioned 结果见主结果表。",
            ["类别", "模型", "来源/Provider", "P1", "P2", "P3 Gate", "P4", "备注"],
            overview_rows,
            [14, 30, 20, 12, 12, 12, 12, 45],
        ),
        sheet(
            "02_主结果",
            "P1 / P2 / P4 主结果",
            "准确率均为 item micro；已完成协议 Micro 只汇总该行已有协议，Coverage 列必须同时阅读。Gold-conditioned 是 oracle 诊断。",
            ["类别", "模型", "Mode", "P1 Acc", "P1 N", "P2 Acc", "P2 N", "P4 Acc", "P4 N", "已完成协议 Micro", "总N", "95%CI Low", "95%CI High", "相对Direct", "Coverage"],
            main_rows,
            [14, 30, 20, 12, 10, 12, 10, 12, 10, 18, 10, 12, 12, 12, 18],
            percent_columns={3, 5, 7, 9, 11, 12, 13},
        ),
        sheet(
            "03_阶段准确率",
            "各协议 Stage 准确率",
            "Direct 展示 P1/P2 S1-S5 与 P4 W1-W3；conditioned 仅展示实际接收前序信息的 S2+ / W2+。",
            ["类别", "模型", "Mode", "Protocol", "Stage", "Accuracy", "Correct", "N", "Macro-F1", "Run ID"],
            stage_rows,
            [14, 30, 20, 11, 9, 12, 10, 10, 12, 64],
            percent_columns={5, 8},
        ),
        sheet(
            "04_3Chain",
            "P1 / P2 / P4 完整 Chain Exact",
            "一个 chain 只有在其全部题目均答对时才计为 exact；三种 reasoning mode 分开报告。",
            ["类别", "模型", "Mode", "Protocol", "Chain Exact", "Exact Chains", "Chains", "Run ID"],
            chain_rows,
            [14, 30, 20, 11, 14, 14, 10, 64],
            percent_columns={4},
        ),
        sheet(
            "05_P3_Gate",
            "P3 Gate 事件检测结果",
            "P3 不使用普通 QA accuracy。主看 event-window recall，同时检查 early trigger、miss、delay 和负样本 specificity。"
            "Qwen2.5-VL 的 thyroid_cine_clip__annot_184 在第 265/293 帧 CUDA OOM；按实验负责人 2026-10-26 决定，后续帧按 No 处理并归为 missed_event。"
            "Lingshu-I-8B 的同一实例在第 184/293 帧 CUDA OOM；按同日决定，第 184-292 帧按 No 处理并归为 missed_event。"
            "两者的原始失败与人工覆盖均保留在 run artifact 中。",
            ["类别", "模型", "范围", "语言", "Instances", "Positive", "Negative", "Exact Onset", "Window Recall", "Early Trigger", "Late Outside", "Missed", "Negative Specificity", "Negative False Trigger", "System Failure", "Mean Delay(fr)", "Median Delay(fr)", "Requests", "Visible Images", "Mean Latency(ms)", "来源"],
            p3_gate_rows,
            [14, 30, 18, 9, 11, 10, 10, 13, 14, 14, 14, 12, 18, 20, 14, 14, 15, 12, 14, 17, 72],
            percent_columns={7, 8, 9, 10, 11, 12, 13, 14},
        ),
        sheet(
            "06_P3_两条链",
            "P3 Model-triggered / Gold-triggered S-chain",
            "Model-triggered 只统计实际触发实例；Gold-triggered 使用 evaluator-only gold confirmation frame。",
            ["类别", "模型", "Execution Track", "Mode", "Item Acc", "Correct", "Items", "Chain Exact", "Exact Chains", "Chains", "Mean Chain Macro-F1", "Failures", "S1 Acc", "S1 N", "S2 Acc", "S2 N", "S3 Acc", "S3 N", "S4 Acc", "S4 N", "S5 Acc", "S5 N", "Run Group"],
            p3_chain_rows,
            [14, 30, 19, 20, 12, 10, 10, 14, 14, 10, 20, 10, 11, 9, 11, 9, 11, 9, 11, 9, 11, 9, 64],
            percent_columns={4, 7, 10, 12, 14, 16, 18, 20},
        ),
        sheet(
            "07_诊断指标",
            "稳健性、校准替代项与效率",
            "Video macro 按发布媒体 sample 聚合；confidence 当前为空，因此暂不计算 ECE/Brier/AUROC。",
            ["类别", "模型", "Mode", "Protocol", "Accuracy", "Macro-F1", "95%CI Low", "95%CI High", "Video Macro", "Videos", "Dataset Macro", "Datasets", "Worst Dataset", "Chance", "Chance-normalized", "Answered Rate", "Failure Rate", "Mean Latency(ms)", "Input Tokens", "Output Tokens", "Run ID"],
            diagnostic_rows,
            [14, 30, 20, 11, 12, 12, 12, 12, 14, 10, 15, 10, 15, 12, 18, 14, 14, 18, 16, 16, 64],
            percent_columns={4, 5, 6, 7, 8, 10, 12, 13, 14, 15, 16},
        ),
        sheet(
            "08_数据集分层",
            "数据集分层结果",
            "用于识别总体分数被单一数据集或题量主导的情况。",
            ["类别", "模型", "Mode", "Protocol", "Dataset", "Accuracy", "Correct", "N", "Macro-F1", "Run ID"],
            dataset_rows,
            [14, 30, 20, 11, 28, 12, 10, 10, 12, 64],
            percent_columns={5, 8},
        ),
        sheet(
            "09_运行索引",
            "纳入结果的来源索引",
            "所有数值均可追溯到以下 run/report；路径相对仓库根目录。",
            ["类型", "类别", "模型", "Mode/Track", "Protocol", "记录数", "状态", "来源路径"],
            run_index_rows,
            [14, 14, 30, 34, 14, 12, 12, 90],
        ),
    ]


def sheet(
    name: str,
    title: str,
    note: str,
    headers: list[str],
    rows: list[list[Any]],
    widths: list[float],
    percent_columns: set[int] | None = None,
) -> dict[str, Any]:
    return {
        "name": name,
        "title": title,
        "note": note,
        "headers": headers,
        "rows": rows,
        "widths": widths,
        "percent_columns": percent_columns or set(),
    }


def markdown_value(value: Any, is_percent: bool = False) -> str:
    if value is None or value == "":
        return "-"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if not math.isfinite(value):
            return "-"
        if is_percent:
            return f"{value:.2%}"
        return f"{value:.4f}".rstrip("0").rstrip(".")
    text = str(value).replace("\\", "\\\\").replace("|", "\\|")
    return text.replace("\r\n", "<br>").replace("\n", "<br>").replace("\r", "<br>")


def write_markdown(path: Path, sheets: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Legacy reference — not UTEval 1.5 results",
        "",
        "This report is generated from completed, scored runs. Do not edit result tables manually.",
        "",
    ]
    for config in sheets:
        lines.extend(
            [
                f"## {config['name']} - {config['title']}",
                "",
                config["note"],
                "",
            ]
        )
        headers = config["headers"]
        lines.append("| " + " | ".join(markdown_value(value) for value in headers) + " |")
        lines.append("| " + " | ".join("---" for _ in headers) + " |")
        percent_columns = config["percent_columns"]
        for row in config["rows"]:
            values = [
                markdown_value(value, column in percent_columns)
                for column, value in enumerate(row)
            ]
            lines.append("| " + " | ".join(values) + " |")
        if not config["rows"]:
            lines.append("| " + " | ".join(["暂无已评分结果", *([""] * (len(headers) - 1))]) + " |")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = parse_args()
    if not args.legacy_reference:
        raise SystemExit("Blocked: this legacy report scans old runs and is not a UTEval 1.5 aggregator; use --legacy-reference only for historical diagnostics.")
    output = args.output if args.output.is_absolute() else REPO_ROOT / args.output
    runs = discover_qa_runs()
    selected = select_protocol_runs(runs)
    p3_reports = discover_p3_gate_reports()
    p3_chains = discover_p3_chains()
    sheets = build_sheets(runs, selected, p3_reports, p3_chains)
    write_markdown(output, sheets)
    print(f"output={output}")
    print(f"qa_runs={len(runs)} selected_protocol_results={len(selected)}")
    print(f"p3_gate_reports={len(p3_reports)} p3_chain_rows={len(p3_chains)}")
    print("sheets=" + ",".join(config["name"] for config in sheets))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
