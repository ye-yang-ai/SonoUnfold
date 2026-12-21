#!/usr/bin/env python3
"""Publish completed test-public P1/P2/P4 runs into authoritative documents."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs/benchmark/09_final_results.md"
FINAL_CSV = ROOT / "docs/benchmark/tables/final_results.csv"
MATRIX_CSV = ROOT / "docs/benchmark/tables/experiment_matrix.csv"
ROSTER_CSV = ROOT / "docs/benchmark/tables/model_roster.csv"
MODEL_DOC = ROOT / "docs/benchmark/08_experiments_and_models.md"
PARTITION_DOC = ROOT / "docs/benchmark/13_public_holdout_partition.md"
RESULT_ROOT = ROOT / "outputs/results_v1.5"

EXPERIMENTS = (
    "formal-p12-test-public-en-20261101-01",
    "formal-p12-test-public-en-20261101-02",
    "formal-p4-test-public-open14-en-20261102-01",
)
EXPECTED_SELECTIONS = {
    "P1": "3a1f44795a9fe5aa968ff97e2b0821917a40266394436a91535e50c7917b2c9c",
    "P2": "3a1f44795a9fe5aa968ff97e2b0821917a40266394436a91535e50c7917b2c9c",
    "P4": "3661f1f3df368efebe9713d405c4de1d12362d07939de7acc94d13c8498b9fc4",
}
EXPECTED_ITEMS = {"P1": 921, "P2": 2215, "P4": 279}
EXPECTED_RUNS = {"P1": 21, "P2": 18, "P4": 28}
WITHHELD_RESULTS = {
    ("lingshu_32b", "P1"),
    ("qwen3_vl_30b_a3b_instruct", "P1"),
    ("qwen3_vl_30b_a3b_instruct", "P2"),
}
NATIVE_MODELS = {
    "qwen3_vl_8b_instruct",
    "qwen3_vl_30b_a3b_instruct",
    "glm_4_6v_flash",
    "llava_onevision_1_5_8b_instruct",
    "minicpm_v_4_5",
    "qwen2_5_vl_7b",
    "lingshu_32b",
}
DOC_LABELS = {
    "qwen3_vl_8b_instruct": "Qwen3-VL-8B-Instruct",
    "qwen3_vl_30b_a3b_instruct": "Qwen3-VL-30B-A3B-Instruct",
    "internvl3_5_8b": "InternVL3.5-8B$^{\\dagger}$",
    "glm_4_6v_flash": "GLM-4.6V-Flash",
    "llava_onevision_1_5_8b_instruct": "LLaVA-OneVision-1.5-8B-Instruct",
    "minicpm_v_4_5": "MiniCPM-V 4.5",
    "gemma_3_27b_it": "Gemma 3 27B IT$^{\\dagger}$",
    "qwen2_5_vl_7b": "Qwen2.5-VL-7B",
    "medgemma_1_5_4b": "MedGemma 1.5 4B$^{\\dagger}$",
    "lingshu_i_8b": "Lingshu-I-8B$^{\\dagger}$",
    "huatuogpt_vision_7b": "HuatuoGPT-Vision-7B$^{\\dagger}$",
    "medgemma_27b_it": "MedGemma-27B-IT$^{\\dagger}$",
    "lingshu_32b": "Lingshu-32B",
    "llava_med_7b": "LLaVA-Med$^{\\dagger}$",
}
FINAL_FIELDS = (
    "run_id", "model_id", "model_revision", "protocol", "component", "stage",
    "stratum", "reasoning_mode", "dataset", "split", "language", "eligible",
    "status", "n_items", "n_answered", "n_default_incorrect", "n_correct",
    "accuracy", "macro_f1", "metric_name", "metric_value", "selection_digest",
    "prompt_digest", "data_digest", "code_commit",
)


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected object: {path}")
    return value


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected object: {path}")
    return value


def fmt(value: float) -> str:
    return f"{value:.12g}"


def pct(value: float | None) -> str:
    return "TBD" if value is None else f"{100 * value:.2f}%"


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    answered = sum(row.get("status") == "answered" for row in rows)
    # Technical failures and P4 gate skips both remain in the fixed denominator.
    default_incorrect = sum(row.get("status") != "answered" for row in rows)
    correct = sum(bool(row.get("correct")) for row in rows)
    return {
        "n_items": n,
        "n_answered": answered,
        "n_default_incorrect": default_incorrect,
        "n_correct": correct,
        "accuracy": correct / n if n else 0.0,
    }


def make_row(
    common: dict[str, Any], stage: str, dataset: str, values: dict[str, Any],
    metric_name: str, metric_value: float, macro_f1: Any = "",
) -> dict[str, Any]:
    return {
        **common,
        "stage": stage,
        "dataset": dataset,
        **{key: values[key] for key in ("n_items", "n_answered", "n_default_incorrect", "n_correct")},
        "accuracy": fmt(values["accuracy"]),
        "macro_f1": "" if macro_f1 == "" else fmt(float(macro_f1)),
        "metric_name": metric_name,
        "metric_value": fmt(metric_value),
    }


def discover() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    table_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    counts: dict[str, int] = defaultdict(int)
    for experiment_id in EXPERIMENTS:
        experiment_root = ROOT / "outputs/experiments" / experiment_id
        experiment = load_json(experiment_root / "experiment_manifest.json")
        for run_dir in sorted((experiment_root / "runs").glob("*/P[124]/*/attempt-01")):
            required = (
                run_dir / "run_config.yaml", run_dir / "run_manifest.json",
                run_dir / "metrics.json", run_dir / "per_item_results.jsonl",
                run_dir / "failures.jsonl",
            )
            if not all(path.is_file() for path in required):
                continue
            config = load_yaml(run_dir / "run_config.yaml")
            manifest = load_json(run_dir / "run_manifest.json")
            if manifest.get("status") != "completed":
                continue
            model_id = str(config["model"]["profile_id"])
            protocol = str(config["selection"]["protocols"][0])
            mode = str(config["prompt"]["reasoning_mode"])
            key = (model_id, protocol, mode)
            if key in seen:
                raise ValueError(f"Duplicate completed formal result: {key}")
            seen.add(key)
            if str(config["selection"]["selection_digest"]) != EXPECTED_SELECTIONS[protocol]:
                raise ValueError(f"Non-public selection: {run_dir}")
            if str(config["selection"]["selection_manifest"]).find("public") < 0:
                raise ValueError(f"Selection path is not public: {run_dir}")
            items = load_jsonl(run_dir / "per_item_results.jsonl")
            if len(items) != EXPECTED_ITEMS[protocol]:
                raise ValueError(f"Unexpected item count: {run_dir} ({len(items)})")
            failures = load_jsonl(run_dir / "failures.jsonl")
            failed_items = sum(item.get("status") == "failed" for item in items)
            if failed_items != len(failures):
                raise ValueError(
                    f"Failure ledger differs from scored rows: {run_dir} "
                    f"({len(failures)} != {failed_items})"
                )
            counts[protocol] += 1
            metrics = load_json(run_dir / "metrics.json")
            identity = dict(config["benchmark"]["identity"])
            common = {
                "run_id": str(config["run_id"]),
                "model_id": model_id,
                "model_revision": str(config["model"].get("requested_version", "")),
                "protocol": protocol,
                "component": "forecast_chain" if protocol == "P4" else "qa",
                "stratum": "all",
                "reasoning_mode": mode,
                "split": "test-public",
                "language": str(config["prompt"]["language"]),
                "eligible": "true",
                "status": "completed_audited",
                "selection_digest": str(config["selection"]["selection_digest"]),
                "prompt_digest": str(config["prompt"]["template_digest"]),
                "data_digest": str(identity["data_release_digest"]),
                "code_commit": str(identity["git_commit"]),
            }
            grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
            for item in items:
                grouped[(str(item["stage"]), str(item["dataset_id"]))].append(item)
            stage_accuracies: dict[str, float] = {}
            for stage in sorted({stage for stage, _ in grouped}):
                stage_items: list[dict[str, Any]] = []
                for dataset in sorted(dataset for candidate, dataset in grouped if candidate == stage):
                    values = aggregate(grouped[(stage, dataset)])
                    stage_items.extend(grouped[(stage, dataset)])
                    table_rows.append(make_row(common, stage, dataset, values, "item_accuracy", values["accuracy"]))
                stage_values = aggregate(stage_items)
                stage_accuracies[stage] = stage_values["accuracy"]
                table_rows.append(
                    make_row(
                        common, stage, "ALL", stage_values,
                        "item_micro_accuracy", stage_values["accuracy"],
                    )
                )
            overall = aggregate(items)
            table_rows.append(
                make_row(
                    common, "ALL", "ALL", overall, "item_micro_accuracy",
                    overall["accuracy"], metrics["overall"].get("macro_f1", ""),
                )
            )
            summaries.append(
                {
                    **common,
                    "experiment_id": experiment_id,
                    "display_name": str(config["model"]["display_name"]),
                    "stage_accuracies": stage_accuracies,
                    "protocol_accuracy": overall["accuracy"],
                    "n_items": len(items),
                    "failure_count": len(failures),
                    "source_path": run_dir.relative_to(ROOT).as_posix(),
                    "schema_digest": str(identity["schema_digest"]),
                    "prompt_bundle_digest": str(identity["prompt_bundle_digest"]),
                    "scorer_digest": str(identity["scorer_digest"]),
                }
            )
    if dict(counts) != EXPECTED_RUNS:
        raise ValueError(f"Completed run matrix differs: {dict(counts)} != {EXPECTED_RUNS}")
    return table_rows, summaries


def replace_row(text: str, start: str, end: str, label: str, row: str) -> str:
    start_index = text.index(start)
    end_index = text.index(end, start_index)
    section = text[start_index:end_index]
    pattern = re.compile(rf"^\| {re.escape(label)} \|.*$", re.MULTILINE)
    section, count = pattern.subn(lambda _: row, section, count=1)
    if count != 1:
        raise ValueError(f"Could not find table row: {label} in {start}")
    return text[:start_index] + section + text[end_index:]


def summary_index(summaries: list[dict[str, Any]]) -> dict[tuple[str, str, str], dict[str, Any]]:
    return {(row["model_id"], row["protocol"], row["reasoning_mode"]): row for row in summaries}


def table3_row(model: str, label: str, index: dict[tuple[str, str, str], dict[str, Any]]) -> str:
    cells: list[str] = []
    for protocol, stages in (("P1", ("S1", "S2", "S3", "S4")), ("P2", ("S1", "S2", "S3", "S4", "S5"))):
        result = index.get((model, protocol, "direct"))
        if result:
            cells.extend(pct(result["stage_accuracies"][stage]) for stage in stages)
        else:
            cells.extend((["TBD"] if model in NATIVE_MODELS else ["-"]) * len(stages))
    cells.extend(["TBD"] * 11)
    cells.append("TBD")
    return f"| {label} | " + " | ".join(cells) + " |"


def table4_row(model: str, label: str, index: dict[tuple[str, str, str], dict[str, Any]]) -> str:
    cells: list[str] = []
    for protocol in ("P1", "P2"):
        for mode in ("direct", "model_conditioned", "gold_conditioned"):
            result = index.get((model, protocol, mode))
            cells.append(pct(result["protocol_accuracy"]) if result else ("TBD" if model in NATIVE_MODELS else "-"))
    cells.extend(["TBD"] * 6)
    return f"| {label} | " + " | ".join(cells) + " |"


def table5_row(model: str, label: str, index: dict[tuple[str, str, str], dict[str, Any]]) -> str:
    cells: list[str] = []
    direct = index[(model, "P4", "direct")]
    model_conditioned = index[(model, "P4", "model_conditioned")]
    cells.extend(pct(direct["stage_accuracies"][stage]) for stage in ("W1", "W2", "W3"))
    cells.extend(pct(model_conditioned["stage_accuracies"][stage]) for stage in ("W2", "W3"))
    return f"| {label} | " + " | ".join(cells) + " |"


def update_result_document(summaries: list[dict[str, Any]]) -> None:
    text = DOC.read_text(encoding="utf-8")
    generated_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    status = f"""```yaml
result_status: partial_test_public_results_available
formal_scope: test-public
formal_p1_status: published_for_5_models_2_withheld
formal_p2_status: published_for_5_models_lingshu_32b_pending_qwen3_vl_30b_withheld
formal_p3_status: pending
formal_p4_status: completed_for_14_models
formal_published_run_count: 58
formal_audit: passed_for_published_runs
numeric_source: tables/final_results.csv
generated_at: {generated_at}
```"""
    text, count = re.subn(r"```yaml\nresult_status:.*?```", status, text, count=1, flags=re.DOTALL)
    if count != 1:
        raise ValueError("Could not replace result status")
    p12_failures = sum(row["failure_count"] for row in summaries if row["protocol"] in {"P1", "P2"})
    if p12_failures:
        raise ValueError(f"Published P1/P2 runs contain {p12_failures} technical failures")
    note = f"""<!-- BEGIN GENERATED TEST-PUBLIC RESULT NOTE -->
本次正式数字全部来自冻结 `test-public`：P1 为 921 QA、P2 为 2,215 QA、P4 为 279 QA。
P1/P2 selection digest 为 `3a1f4479...`；P4 在相同 223 个 public sample membership 上绑定当前
P4 prompt release，selection digest 为 `3661f1f3...`。当前发布 P1 15 个 run（5 模型×3 mode）、
P2 15 个 run（5 模型×3 mode）和 P4 28 个 run（14 模型×2 mode），共 58 个 audited run。
Lingshu-32B P1 与 Qwen3-VL-30B-A3B-Instruct P1/P2 因技术失败暂不进入最终数字；两者 P4 结果保留。
P4 的 W2/W3 仅在同一次 Direct run 的 W1=Yes cohort 上报告；Model-conditioned 不重复请求 W1。
<!-- END GENERATED TEST-PUBLIC RESULT NOTE -->"""
    marker = re.compile(
        re.escape("<!-- BEGIN GENERATED TEST-PUBLIC RESULT NOTE -->") + r".*?" +
        re.escape("<!-- END GENERATED TEST-PUBLIC RESULT NOTE -->"), re.DOTALL,
    )
    if marker.search(text):
        text = marker.sub(note, text)
    else:
        text = text.replace("## 2. 数据规模表", note + "\n\n## 2. 数据规模表")
    old_formal = re.compile(
        re.escape("<!-- BEGIN GENERATED FORMAL RESULT NOTE -->") + r".*?" +
        re.escape("<!-- END GENERATED FORMAL RESULT NOTE -->"), re.DOTALL,
    )
    text = old_formal.sub(
        "<!-- BEGIN GENERATED FORMAL RESULT NOTE -->\n"
        "表中已填写值均为 `test-public` 全量实测，不包含 sampled estimate；P3、Lingshu-32B P1/P2 "
        "与 Qwen3-VL-30B-A3B-Instruct P1/P2 保持 TBD。\n<!-- END GENERATED FORMAL RESULT NOTE -->",
        text,
    )
    index = summary_index(summaries)
    for model, label in DOC_LABELS.items():
        text = replace_row(text, "## 4. Table 3：Direct 全能力结果", "## 5. Table 4：CoT 结果", label, table3_row(model, label, index))
        text = replace_row(text, "## 5. Table 4：CoT 结果", "## 6. Table 5：P4 世界模型结果", label, table4_row(model, label, index))
        text = replace_row(text, "## 6. Table 5：P4 世界模型结果", "## 7.", label, table5_row(model, label, index))
    DOC.write_text(text, encoding="utf-8", newline="\n")


def write_final_csv(rows: list[dict[str, Any]]) -> None:
    rows.sort(key=lambda row: (row["model_id"], row["protocol"], row["reasoning_mode"], row["stage"], row["dataset"]))
    with FINAL_CSV.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=FINAL_FIELDS, extrasaction="ignore", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def update_matrix() -> None:
    with MATRIX_CSV.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
        fields = handle.seek(0) or list(rows[0].keys())
    updates = {
        "p1_direct": ("partial_published_test_public", "5 models; Qwen3-VL-30B and Lingshu-32B withheld"),
        "p1_model": ("partial_published_test_public", "5 models; Qwen3-VL-30B and Lingshu-32B withheld"),
        "p1_gold": ("partial_published_test_public", "5 models; Qwen3-VL-30B and Lingshu-32B withheld"),
        "p2_direct": ("partial_published_test_public", "5 models; Qwen3-VL-30B withheld; Lingshu-32B paused"),
        "p2_model": ("partial_published_test_public", "5 models; Qwen3-VL-30B withheld; Lingshu-32B paused"),
        "p2_gold": ("partial_published_test_public", "5 models; Qwen3-VL-30B withheld; Lingshu-32B paused"),
        "p4_direct": ("completed_open14_test_public", "14 models; 279 QA/model; formal-p4-test-public-open14-en-20261102-01"),
        "p4_model": ("invalidated_pending_rerun", "must reuse the matching Direct W1=Yes cohort; W1 is not rerun"),
    }
    for row in rows:
        if row["experiment_id"] in updates:
            row["status"], row["notes"] = updates[row["experiment_id"]]
    with MATRIX_CSV.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def update_roster() -> dict[str, dict[str, str]]:
    with ROSTER_CSV.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    by_model: dict[str, dict[str, str]] = {}
    completed_p12 = NATIVE_MODELS - {"lingshu_32b", "qwen3_vl_30b_a3b_instruct"}
    for row in rows:
        model_id = Path(row["config_path"]).stem if row["config_path"] else ""
        if model_id in DOC_LABELS:
            row["p4"] = "completed_test_public"
            if model_id in completed_p12:
                row["p1"] = "completed_test_public"
                row["p2"] = "completed_test_public"
                note = "test-public P1/P2/P4 completed and audited 2026-11-02"
            elif model_id == "lingshu_32b":
                row["p1"] = "withheld_technical_failures"
                row["p2"] = "paused_pending"
                note = "test-public P1 withheld for technical failures; P2 paused; P4 completed 2026-11-02"
            elif model_id == "qwen3_vl_30b_a3b_instruct":
                row["p1"] = "withheld_technical_failures"
                row["p2"] = "withheld_technical_failures"
                note = "test-public P1/P2 withheld for technical failures; P4 completed 2026-11-02"
            else:
                note = "test-public P4 completed and audited 2026-11-02"
            existing_notes = [
                part.strip() for part in row["notes"].split(";")
                if part.strip()
                and not part.strip().startswith("test-public")
                and not part.strip().startswith("P1/P2 withheld")
                and not part.strip().startswith("P1 withheld")
                and not part.strip().startswith("P2 paused")
                and not part.strip().startswith("P4 completed")
            ]
            row["notes"] = "; ".join([*existing_notes, note])
            by_model[model_id] = row
    with ROSTER_CSV.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return by_model


def update_model_doc(roster: dict[str, dict[str, str]]) -> None:
    text = MODEL_DOC.read_text(encoding="utf-8")
    display = {
        "completed_test_public": "completed test-public",
        "paused_pending": "paused",
        "withheld_technical_failures": "withheld",
        "not_eligible": "-",
    }
    for model, row in roster.items():
        label = DOC_LABELS[model]
        p1 = display.get(row["p1"], row["p1"].replace("_", " "))
        p2 = display.get(row["p2"], row["p2"].replace("_", " "))
        p3 = display.get(row["p3"], row["p3"].replace("_", " "))
        p4 = display.get(row["p4"], row["p4"].replace("_", " "))
        if model == "lingshu_32b":
            state = "test-public P1 因技术失败暂不发布；P2 按指令暂停；P4 已完成并审计；P3 待测"
        elif model == "qwen3_vl_30b_a3b_instruct":
            state = "test-public P1/P2 因技术失败暂不发布；P4 已完成并审计；P3 待测"
        elif model in NATIVE_MODELS:
            state = "test-public P1/P2/P4 已完成并审计；P3 状态保持不变"
        else:
            state = "test-public P4 已完成并审计；P1/P2 不具备准入资格；P3 状态保持不变"
        start = text.index("### 3.2 最终模型名单")
        end = text.index("### 3.3", start)
        table = text[start:end]
        pattern = re.compile(
            rf"^(\| [^|]+ \| ){re.escape(label)} \|.*$", re.MULTILINE,
        )
        table, count = pattern.subn(
            lambda match: (
                f"{match.group(1)}{label} | {p1} | {p2} | {p3} | {p4} | {state} |"
            ),
            table,
            count=1,
        )
        if count != 1:
            raise ValueError(f"Could not find model table row: {label}")
        text = text[:start] + table + text[end:]
    MODEL_DOC.write_text(text, encoding="utf-8", newline="\n")


def update_partition_doc() -> None:
    text = PARTITION_DOC.read_text(encoding="utf-8")
    section = """<!-- BEGIN GENERATED TEST-PUBLIC FORMAL RESULTS -->
## 7. 已完成的正式 test-public 结果

截至 2026-11-02，以下正式实验已完成并进入权威结果表：

| Experiment | Protocol | Published runs | Per-run denominator | Selection digest | Data digest |
| --- | --- | ---: | ---: | --- | --- |
| `formal-p12-test-public-en-20261101-01` | P1/P2 | 24 | P1 921; P2 2,215 | `3a1f4479...` | `77e98c92...` |
| `formal-p12-test-public-en-20261101-02` | P1/P2 (LLaVA-OneVision) | 6 | P1 921; P2 2,215 | `3a1f4479...` | `77e98c92...` |
| `formal-p4-test-public-open14-en-20261102-01` | P4 | 28 | 279 | `3661f1f3...` | `69664366...` |

P4 selection 是在同一冻结 223-sample public membership 上重新绑定包含 P4 prompt 的当前 release
identity；没有改变 public/holdout membership。权威数字位于 `tables/final_results.csv`，人类可读表位于
`09_final_results.md`。Lingshu-32B P1/P2 与 Qwen3-VL-30B-A3B-Instruct P1/P2 暂不发布；两者 P4 保留。
<!-- END GENERATED TEST-PUBLIC FORMAL RESULTS -->"""
    pattern = re.compile(
        re.escape("<!-- BEGIN GENERATED TEST-PUBLIC FORMAL RESULTS -->") + r".*?" +
        re.escape("<!-- END GENERATED TEST-PUBLIC FORMAL RESULTS -->"), re.DOTALL,
    )
    text = pattern.sub(section, text) if pattern.search(text) else text.rstrip() + "\n\n" + section + "\n"
    PARTITION_DOC.write_text(text, encoding="utf-8", newline="\n")


def section(text: str, start: str, end: str) -> str:
    a = text.index(start)
    b = text.index(end, a)
    return text[a:b].rstrip() + "\n"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def update_result_bundle(
    summaries: list[dict[str, Any]], all_summaries: list[dict[str, Any]],
) -> None:
    if not RESULT_ROOT.is_dir():
        return
    (RESULT_ROOT / "README.md").write_text(
        """# Benchmark v1.5 test-public 结果发布目录

本目录保存正式 `test-public` P1/P2/P4 主表、构建清单和来源索引。原始运行产物仍保存在
`outputs/experiments/`，不复制到这里。

- 机器可读权威长表：`docs/benchmark/tables/final_results.csv`
- 人类可读权威结果：`docs/benchmark/09_final_results.md`
- 已发布：P1 5 模型、P2 5 模型、P4 14 模型，共 58 个 audited run
- 暂不发布：Lingshu-32B P1/P2、Qwen3-VL-30B-A3B-Instruct P1/P2
- 尚未完成：P3，以及 Lingshu-32B P2 正式补测

`provenance/included_runs.jsonl` 列出已发布 run；`excluded_runs.jsonl` 保留因技术失败暂缓的 run。
P4 W2/W3 只统计匹配 Direct W1=Yes 的共享 cohort；被准入规则排除的样本不进入下游分母。
""",
        encoding="utf-8", newline="\n",
    )
    document = DOC.read_text(encoding="utf-8")
    (RESULT_ROOT / "tables/table3_direct.md").write_text("# Table 3: Direct Results\n\n" + section(document, "## 4. Table 3", "## 5. Table 4"), encoding="utf-8")
    (RESULT_ROOT / "tables/table4_cot.md").write_text("# Table 4: CoT Results\n\n" + section(document, "## 5. Table 4", "## 6. Table 5"), encoding="utf-8")
    (RESULT_ROOT / "tables/table5_p4_world_model.md").write_text("# Table 5: P4 World Model Results\n\n" + section(document, "## 6. Table 5", "## 7."), encoding="utf-8")
    now = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    models_by_protocol = {p: len({r["model_id"] for r in summaries if r["protocol"] == p}) for p in ("P1", "P2", "P4")}
    status = f"""# Benchmark v1.5 Results Status

Last updated: {now}

## Release state

`partial / test-public P1, P2 and P4 results available; P3 pending`

| Protocol | Completed models | Completed runs | Scope |
| --- | ---: | ---: | --- |
| P1 | {models_by_protocol['P1']} | {sum(r['protocol'] == 'P1' for r in summaries)} | test-public, 921 QA/run |
| P2 | {models_by_protocol['P2']} | {sum(r['protocol'] == 'P2' for r in summaries)} | test-public, 2,215 QA/run |
| P4 | {models_by_protocol['P4']} | {sum(r['protocol'] == 'P4' for r in summaries)} | test-public, 279 QA/run |
| P3 | 0 | 0 | pending |

All listed runs are completed, scored and audited. Lingshu-32B P1/P2 and Qwen3-VL-30B
P1/P2 are not published; their P4 results remain included.
"""
    (RESULT_ROOT / "status.md").write_text(status, encoding="utf-8", newline="\n")
    included = [
        {
            "run_id": row["run_id"], "experiment_id": row["experiment_id"],
            "model_id": row["model_id"], "protocol": row["protocol"],
            "reasoning_mode": row["reasoning_mode"], "result_scope": "formal_test_public",
            "publication_status": "completed_audited", "selection_digest": row["selection_digest"],
            "source_path": row["source_path"],
        }
        for row in sorted(summaries, key=lambda r: (r["model_id"], r["protocol"], r["reasoning_mode"]))
    ]
    with (RESULT_ROOT / "provenance/included_runs.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for row in included:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    published_keys = {
        (row["model_id"], row["protocol"], row["reasoning_mode"])
        for row in summaries
    }
    excluded = [
        {
            "run_id": row["run_id"], "experiment_id": row["experiment_id"],
            "model_id": row["model_id"], "protocol": row["protocol"],
            "reasoning_mode": row["reasoning_mode"],
            "publication_status": "withheld_technical_failures",
            "failure_count": row["failure_count"], "source_path": row["source_path"],
        }
        for row in all_summaries
        if (row["model_id"], row["protocol"], row["reasoning_mode"]) not in published_keys
    ]
    with (RESULT_ROOT / "provenance/excluded_runs.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for row in excluded:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    digests = {
        "schema_version": "results_v1_5.digests.v2",
        "benchmark_version": "1.5",
        "status": "partial_test_public",
        "selection_digests": {"P1_P2": EXPECTED_SELECTIONS["P1"], "P4": EXPECTED_SELECTIONS["P4"]},
        "data_digests": sorted({row["data_digest"] for row in summaries}),
        "result_digest": sha256(FINAL_CSV),
        "generated_at": now,
    }
    (RESULT_ROOT / "provenance/digests.json").write_text(json.dumps(digests, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest_path = RESULT_ROOT / "build_manifest.json"
    previous_manifest = load_json(manifest_path)
    manifest = {
        "schema_version": "results_v1_5.build_manifest.v1",
        "benchmark_version": "1.5",
        "release_status": "partial_test_public",
        "created_at": previous_manifest.get("created_at", "2026-11-02"),
        "updated_at": now,
        "builder": "scripts/reporting/update_test_public_results.py",
        "authoritative_table": "docs/benchmark/tables/final_results.csv",
        "included_run_count": len(included),
        "excluded_run_count": len(excluded),
        "selection_digests": {
            "P1_P2": EXPECTED_SELECTIONS["P1"], "P4": EXPECTED_SELECTIONS["P4"],
        },
        "artifacts": [
            "README.md", "status.md", "tables/table3_direct.md",
            "tables/table4_cot.md", "tables/table5_p4_world_model.md",
            "provenance/included_runs.jsonl", "provenance/excluded_runs.jsonl",
            "provenance/digests.json", "进度/实验进度_2026-11-02.md",
        ],
        "notes": [
            "P1/P2/P4 values are completed test-public measurements, not full-test results.",
            "Lingshu-32B P1/P2 and Qwen3-VL-30B P1/P2 are not published.",
            "P4 downstream metrics use only the matching Direct W1=Yes cohort.",
        ],
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    progress = RESULT_ROOT / "进度/实验进度_2026-11-02.md"
    progress.write_text(
        f"# Benchmark v1.5 test-public 实验进度\n\n快照时间：{now}\n\n"
        "- P1：发布 5 模型、15 run；Lingshu-32B 与 Qwen3-VL-30B 暂不发布；\n"
        "- P2：发布 5 模型、15 run；Qwen3-VL-30B 暂不发布，Lingshu-32B 暂停；\n"
        "- P4：14 模型，28 run，已完成并审计；\n"
        "- P3：待完成；\n"
        "- 权威长表：`docs/benchmark/tables/final_results.csv`。\n",
        encoding="utf-8", newline="\n",
    )


def main() -> int:
    raise RuntimeError(
        "Legacy test-public conditioned results are invalid under the corrected Direct-anchor protocol; "
        "rerun Model-conditioned downstream stages before publishing."
    )
    all_rows, all_summaries = discover()
    summaries = [
        row for row in all_summaries
        if (row["model_id"], row["protocol"]) not in WITHHELD_RESULTS
    ]
    published_keys = {
        (row["model_id"], row["protocol"], row["reasoning_mode"])
        for row in summaries
    }
    rows = [
        row for row in all_rows
        if (row["model_id"], row["protocol"], row["reasoning_mode"]) in published_keys
    ]
    write_final_csv(rows)
    update_result_document(summaries)
    update_matrix()
    roster = update_roster()
    update_model_doc(roster)
    update_partition_doc()
    update_result_bundle(summaries, all_summaries)
    print(f"completed_runs={len(summaries)}")
    print(f"csv_rows={len(rows)}")
    print(f"models={len({row['model_id'] for row in summaries})}")
    print(f"result_digest={sha256(FINAL_CSV)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
