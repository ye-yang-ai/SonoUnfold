#!/usr/bin/env python3
"""Publish validated P3 test-public-en Gate and three-condition results."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import yaml


ROOT = Path(__file__).resolve().parents[2]
SELECTION = "436ad3dcc4a6ca28cedc6c93865af6855b73451fda471cb262fb2fe18a166c05"
PROMPT_BUNDLE = "2aa07361fa98e68d30d15cdd553dae1f37c25d736c24413a8d62defb82edf518"
DATA_DIGEST = "6b00b069ba541f8c7e24aed6520a02612c641892cd18950f522209377ca90e5c"
CHAIN_COMMIT = "62064dd74f91bd45de57b1c48340072736f4b7de"
CHAIN_EXPERIMENT = "formal-p3-3condition-test-public-en-20261110-gpu1-r3"
MIGRATED_GATE_EXPERIMENT = "p3-gate-v14-migrated-v15-test-public-20261103-01"
LLAVA_GATE_EXPERIMENT = "p3-test-public-en-open6-20261103-w1"
MEDGEMMA_GATE_EXPERIMENT = "p3-test-public-en-open6-20261103-w2"
HIT_OUTCOMES = frozenset({"exact_onset", "detected_with_delay"})
WRONG_OUTCOMES = frozenset({"early_false_trigger", "late_outside_window"})
MODES = ("direct", "model_conditioned", "gold_conditioned")
STAGES = ("S1", "S2", "S3", "S4", "S5")
DOWNSTREAM_STAGES = ("S2", "S3", "S4", "S5")
FIELDS = (
    "run_id", "model_id", "model_revision", "protocol", "component", "stage",
    "stratum", "reasoning_mode", "dataset", "split", "language", "eligible",
    "status", "n_items", "n_answered", "n_default_incorrect", "n_correct",
    "accuracy", "macro_f1", "metric_name", "metric_value", "selection_digest",
    "prompt_digest", "data_digest", "code_commit",
)

MODELS = {
    "qwen3_vl_8b_instruct": "Qwen3-VL-8B-Instruct",
    "internvl3_5_8b": "InternVL3.5-8B$^{\\dagger}$",
    "glm_4_6v_flash": "GLM-4.6V-Flash",
    "minicpm_v_4_5": "MiniCPM-V 4.5",
    "qwen2_5_vl_7b": "Qwen2.5-VL-7B",
    "lingshu_i_8b": "Lingshu-I-8B$^{\\dagger}$",
    "huatuogpt_vision_7b": "HuatuoGPT-Vision-7B$^{\\dagger}$",
    "llava_med_7b": "LLaVA-Med$^{\\dagger}$",
}
NO_TRIGGER_MODEL = "llava_onevision_1_5_8b_instruct"
INCOMPLETE_MODEL = "medgemma_1_5_4b"
EXTRA_LABELS = {
    NO_TRIGGER_MODEL: "LLaVA-OneVision-1.5-8B-Instruct",
    INCOMPLETE_MODEL: "MedGemma 1.5 4B$^{\\dagger}$",
}
ALL_P3_MODELS = frozenset({*MODELS, *EXTRA_LABELS})


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def roster_revisions() -> dict[str, str]:
    path = ROOT / "docs/benchmark/tables/model_roster.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    result: dict[str, str] = {}
    for row in rows:
        if row["config_path"]:
            result[Path(row["config_path"]).stem] = row["revision"]
    assert ALL_P3_MODELS <= result.keys()
    return result


def aggregate_breakdowns(
    run: dict[str, Any], outcomes: frozenset[str], stages: Iterable[str]
) -> tuple[int, int]:
    wanted_stages = set(stages)
    counts = []
    for breakdown in run["metrics"]["breakdowns"]:
        dimensions = breakdown["dimensions"]
        if set(dimensions) != {"p3_gate_outcome", "stage"}:
            continue
        if dimensions["p3_gate_outcome"] in outcomes and dimensions["stage"] in wanted_stages:
            counts.append(breakdown["counts"])
    n_items = sum(int(row["selected_items"]) for row in counts)
    n_correct = sum(int(row["correct_items"]) for row in counts)
    return n_items, n_correct


def checked_chain_runs() -> dict[tuple[str, str], dict[str, Any]]:
    experiment = ROOT / "outputs/experiments" / CHAIN_EXPERIMENT
    manifest = read_json(experiment / "experiment_manifest.json")
    assert manifest["status"] == "completed" and len(manifest["runs"]) == 24
    runs: dict[tuple[str, str], dict[str, Any]] = {}
    for model in MODELS:
        for mode in MODES:
            path = experiment / "runs" / model / "P3" / mode / "attempt-01"
            required = (
                "run_config.yaml", "run_manifest.json", "compiled_inputs.jsonl",
                "predictions.jsonl", "failures.jsonl", "metrics.json", "audit_report.json",
                "p3_gate_outcomes.jsonl",
            )
            assert all((path / name).is_file() for name in required), path
            config = yaml.safe_load((path / "run_config.yaml").read_text(encoding="utf-8"))
            run_manifest = read_json(path / "run_manifest.json")
            metrics = read_json(path / "metrics.json")
            audit = read_json(path / "audit_report.json")
            identity = config["benchmark"]["identity"]
            assert run_manifest["status"] == "completed", path
            assert audit["status"] == "passed" and not audit.get("errors"), path
            assert audit.get("error_count", 0) == 0, path
            assert config["model"]["profile_id"] == model, path
            assert config["prompt"]["reasoning_mode"] == mode, path
            assert config["prompt"]["language"] == "en", path
            assert config["selection"]["protocols"] == ["P3"], path
            assert identity == metrics["identity"] == run_manifest["identity"], path
            assert identity["git_commit"] == CHAIN_COMMIT, path
            assert identity["selection_digest"] == SELECTION, path
            assert identity["prompt_bundle_digest"] == PROMPT_BUNDLE, path
            assert identity["data_release_digest"] == DATA_DIGEST, path
            assert not read_jsonl(path / "failures.jsonl"), path
            assert len(read_jsonl(path / "predictions.jsonl")) == metrics["resource_usage"]["requests"]
            for name, expected in audit["artifact_digests"].items():
                assert sha256(path / name) == expected, (path, name)
            runs[model, mode] = {
                "path": path, "config": config, "metrics": metrics, "audit": audit,
            }
    assert len(runs) == 24
    for model in MODELS:
        counts = [aggregate_breakdowns(runs[model, mode], HIT_OUTCOMES, DOWNSTREAM_STAGES)[0]
                  for mode in MODES]
        assert len(set(counts)) == 1 and counts[0] > 0, (model, counts)
    return runs


def read_detailed_gate(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]], int]:
    manifest = read_json(path / "run_manifest.json")
    metrics_paths = sorted((path / "instances").glob("*/gate_metric.json"))
    metrics = [read_json(metric_path) for metric_path in metrics_paths]
    failures = sum(
        bool(failure_path.read_text(encoding="utf-8").strip())
        for failure_path in (path / "instances").glob("*/gate_failures.jsonl")
    )
    assert manifest["status"] == "completed"
    assert manifest["instance_count"] == manifest["completed_instance_count"] == len(metrics) == 154
    assert len({metric["p3_instance_id"] for metric in metrics}) == 154
    identity = manifest["identity"]
    assert identity["selection_digest"] == SELECTION
    assert identity["prompt_bundle_digest"] == PROMPT_BUNDLE
    assert identity["data_release_digest"] == DATA_DIGEST
    return manifest, metrics, failures


def gate_record(
    model: str, path: Path, manifest: dict[str, Any], metrics: list[dict[str, Any]],
    revision: str, status: str,
) -> dict[str, Any]:
    outcomes = Counter(str(metric["outcome"]) for metric in metrics)
    return {
        "model": model,
        "path": path,
        "manifest": manifest,
        "metrics": metrics,
        "outcomes": outcomes,
        "window_hits": sum(outcomes[name] for name in HIT_OUTCOMES),
        "revision": revision,
        "status": status,
    }


def checked_gates() -> dict[str, dict[str, Any]]:
    revisions = roster_revisions()
    result: dict[str, dict[str, Any]] = {}
    migrated_root = ROOT / "outputs/experiments" / MIGRATED_GATE_EXPERIMENT
    report = read_json(migrated_root / "migration_report.json")
    assert report["model_count"] == 8 and report["selection_digest"] == SELECTION
    report_models = {entry["model_id"]: entry for entry in report["models"]}
    assert report_models.keys() == MODELS.keys()
    for model in MODELS:
        path = migrated_root / "runs" / model / "P3/gate/attempt-01"
        manifest = read_json(path / "run_manifest.json")
        metrics = read_jsonl(path / "gate_metrics.jsonl")
        entry = report_models[model]
        assert manifest["status"] == "completed" and manifest["s_chain_status"] == "available"
        assert manifest["instance_count"] == manifest["completed_instance_count"] == len(metrics) == 154
        assert manifest["identity"]["selection_digest"] == SELECTION
        assert manifest["identity"]["prompt_bundle_digest"] == PROMPT_BUNDLE
        assert manifest["identity"]["data_release_digest"] == DATA_DIGEST
        outcomes = Counter(str(metric["outcome"]) for metric in metrics)
        assert outcomes.get("system_failure", 0) == 0
        assert sum(outcomes[name] for name in HIT_OUTCOMES) == entry["window_hits"]
        assert all(outcomes[name] == count for name, count in entry["outcome_counts"].items())
        result[model] = gate_record(
            model, path, manifest, metrics, revisions[model], "completed_migrated_validated"
        )

    llava_path = (ROOT / "outputs/experiments" / LLAVA_GATE_EXPERIMENT / "runs" /
                  NO_TRIGGER_MODEL / "P3/gate/attempt-01")
    llava_manifest, llava_metrics, llava_failures = read_detailed_gate(llava_path)
    assert llava_failures == 0
    assert Counter(metric["outcome"] for metric in llava_metrics) == {"missed_event": 154}
    result[NO_TRIGGER_MODEL] = gate_record(
        NO_TRIGGER_MODEL, llava_path, llava_manifest, llava_metrics,
        revisions[NO_TRIGGER_MODEL], "completed_validated_no_trigger",
    )

    medgemma_path = (ROOT / "outputs/experiments" / MEDGEMMA_GATE_EXPERIMENT / "runs" /
                     INCOMPLETE_MODEL / "P3/gate/attempt-01")
    medgemma_manifest, medgemma_metrics, medgemma_failures = read_detailed_gate(medgemma_path)
    assert medgemma_failures == 1
    assert Counter(metric["outcome"] for metric in medgemma_metrics) == {
        "missed_event": 153, "system_failure": 1,
    }
    result[INCOMPLETE_MODEL] = gate_record(
        INCOMPLETE_MODEL, medgemma_path, medgemma_manifest, medgemma_metrics,
        revisions[INCOMPLETE_MODEL], "incomplete_gate_system_failure",
    )
    assert result.keys() == ALL_P3_MODELS
    return result


def metric_row(
    *, common: dict[str, Any], stage: str, stratum: str, n_items: int | str,
    n_answered: int | str, n_default: int | str, n_correct: int | str,
    accuracy: float | None, metric_name: str,
) -> dict[str, Any]:
    formatted = "" if accuracy is None else f"{accuracy:.12g}"
    return {
        **common, "stage": stage, "stratum": stratum, "dataset": "ALL",
        "n_items": n_items, "n_answered": n_answered,
        "n_default_incorrect": n_default, "n_correct": n_correct,
        "accuracy": formatted, "macro_f1": "", "metric_name": metric_name,
        "metric_value": formatted,
    }


def gate_csv_rows(gates: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for model, gate in gates.items():
        manifest = gate["manifest"]
        identity = manifest["identity"]
        common = {
            "run_id": manifest["run_id"], "model_id": model,
            "model_revision": gate["revision"], "protocol": "P3",
            "component": "event_gate", "reasoning_mode": "direct",
            "split": "test-public", "language": "en", "eligible": "true",
            "status": gate["status"], "selection_digest": SELECTION,
            "prompt_digest": identity["prompt_bundle_digest"],
            "data_digest": identity["data_release_digest"],
            "code_commit": identity["git_commit"],
        }
        incomplete = model == INCOMPLETE_MODEL
        n_items = len(gate["metrics"])
        rows.append(metric_row(
            common=common, stage="S0", stratum="all", n_items=n_items,
            n_answered=n_items - gate["outcomes"].get("system_failure", 0),
            n_default=gate["outcomes"].get("system_failure", 0),
            n_correct="" if incomplete else gate["window_hits"],
            accuracy=None if incomplete else gate["window_hits"] / n_items,
            metric_name="s0_window_hit_rate",
        ))
    return rows


def chain_csv_rows(runs: dict[tuple[str, str], dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for (model, mode), run in runs.items():
        config = run["config"]
        common = {
            "run_id": config["run_id"], "model_id": model,
            "model_revision": config["model"]["requested_version"], "protocol": "P3",
            "component": "qa", "reasoning_mode": mode, "split": "test-public",
            "language": "en", "eligible": "true", "status": "completed_audited",
            "selection_digest": SELECTION,
            "prompt_digest": config["prompt"]["template_digest"],
            "data_digest": DATA_DIGEST, "code_commit": CHAIN_COMMIT,
        }
        mode_stages = STAGES if mode == "direct" else DOWNSTREAM_STAGES
        for stage in mode_stages:
            n_items, n_correct = aggregate_breakdowns(run, HIT_OUTCOMES, (stage,))
            if n_items:
                rows.append(metric_row(
                    common=common, stage=stage, stratum="s0_hit", n_items=n_items,
                    n_answered=n_items, n_default=0, n_correct=n_correct,
                    accuracy=n_correct / n_items, metric_name="item_micro_accuracy",
                ))
        if mode == "direct":
            for stage in STAGES:
                n_items, n_correct = aggregate_breakdowns(run, WRONG_OUTCOMES, (stage,))
                if n_items:
                    rows.append(metric_row(
                        common=common, stage=stage, stratum="s0_wrong_trigger",
                        n_items=n_items, n_answered=n_items, n_default=0,
                        n_correct=n_correct, accuracy=n_correct / n_items,
                        metric_name="diagnostic_item_micro_accuracy",
                    ))
        n_items, n_correct = aggregate_breakdowns(run, HIT_OUTCOMES, DOWNSTREAM_STAGES)
        rows.append(metric_row(
            common=common, stage="ALL", stratum="s0_hit", n_items=n_items,
            n_answered=n_items, n_default=0, n_correct=n_correct,
            accuracy=n_correct / n_items, metric_name="paired_item_micro_accuracy",
        ))
    return rows


def stat(runs: dict[tuple[str, str], dict[str, Any]], model: str, mode: str,
         outcomes: frozenset[str], stages: Iterable[str]) -> tuple[int, int, float | None]:
    n_items, n_correct = aggregate_breakdowns(runs[model, mode], outcomes, stages)
    return n_items, n_correct, n_correct / n_items if n_items else None


def pct(value: float | None) -> str:
    return "N/A" if value is None else f"{100 * value:.2f}%"


def update_table_cells(text: str, start: str, end: str, label: str,
                       first: int, values: list[str]) -> str:
    a, b = text.index(start), text.index(end, text.index(start) + len(start))
    section = text[a:b]
    pattern = re.compile(rf"^\| {re.escape(label)} \|.*$", re.MULTILINE)
    match = pattern.search(section)
    assert match, label
    parts = [part.strip() for part in match.group(0).split("|")][1:-1]
    assert parts[0] == label
    cells = parts[1:]
    assert first + len(values) <= len(cells), (label, len(cells))
    cells[first:first + len(values)] = values
    replacement = f"| {label} | " + " | ".join(cells) + " |"
    section = section[:match.start()] + replacement + section[match.end():]
    return text[:a] + section + text[b:]


def replace_marker(text: str, begin: str, end: str, content: str) -> str:
    block = begin + "\n" + content.rstrip() + "\n" + end
    pattern = re.compile(re.escape(begin) + r".*?" + re.escape(end), re.DOTALL)
    if pattern.search(text):
        return pattern.sub(lambda _: block, text, count=1)
    return text.replace(end, end + "\n\n" + block, 1)


def update_result_document(runs: dict[tuple[str, str], dict[str, Any]],
                           gates: dict[str, dict[str, Any]], now: str) -> None:
    path = ROOT / "docs/benchmark/09_final_results.md"
    text = path.read_text(encoding="utf-8")
    for model, label in MODELS.items():
        p3_cells = [pct(gates[model]["window_hits"] / 154)]
        for stage in STAGES:
            p3_cells.append(pct(stat(runs, model, "direct", HIT_OUTCOMES, (stage,))[2]))
            p3_cells.append(pct(stat(runs, model, "direct", WRONG_OUTCOMES, (stage,))[2]))
        text = update_table_cells(text, "## 4. Table 3", "## 5. Table 4", label, 9, p3_cells)
        cot_cells = [pct(stat(runs, model, mode, HIT_OUTCOMES, DOWNSTREAM_STAGES)[2])
                     for mode in MODES]
        text = update_table_cells(text, "## 5. Table 4", "## 6. Table 5", label, 6, cot_cells)

    text = update_table_cells(
        text, "## 4. Table 3", "## 5. Table 4", EXTRA_LABELS[NO_TRIGGER_MODEL], 9,
        ["0.00%", *("N/A" for _ in range(10))],
    )
    text = update_table_cells(
        text, "## 5. Table 4", "## 6. Table 5", EXTRA_LABELS[NO_TRIGGER_MODEL], 6,
        ["N/A", "N/A", "N/A"],
    )
    text = update_table_cells(
        text, "## 4. Table 3", "## 5. Table 4", EXTRA_LABELS[INCOMPLETE_MODEL], 9,
        ["TBD"] * 11,
    )
    text = update_table_cells(
        text, "## 5. Table 4", "## 6. Table 5", EXTRA_LABELS[INCOMPLETE_MODEL], 6,
        ["TBD", "TBD", "TBD"],
    )

    comparisons = []
    pooled = {mode: [0, 0] for mode in MODES}
    for model, label in MODELS.items():
        values = []
        n_items = None
        for mode in MODES:
            n, correct, accuracy = stat(runs, model, mode, HIT_OUTCOMES, DOWNSTREAM_STAGES)
            n_items = n if n_items is None else n_items
            assert n == n_items and accuracy is not None
            pooled[mode][0] += n
            pooled[mode][1] += correct
            values.append(100 * accuracy)
        comparisons.append(
            f"- {label} P3: Indep. {values[0]:.2f}%, Pred. {values[1]:.2f}%, "
            f"Oracle {values[2]:.2f}%, Pred.-Indep. {values[1]-values[0]:+.2f} pp, "
            f"Oracle-Indep. {values[2]-values[0]:+.2f} pp, n={n_items}."
        )
    pooled_values = [100 * pooled[mode][1] / pooled[mode][0] for mode in MODES]
    p3_note = (
        "正式 P3 三条件只汇总 S0 window hit（`exact_onset` 或 `detected_with_delay`）实例的 "
        "S2-S5；三种模式逐模型使用相同 QA 集合。24 个 chain run 均零失败且审计通过：\n\n"
        + "\n".join(comparisons)
        + f"\n- Pooled item-micro：Indep. {pooled_values[0]:.2f}%, Pred. {pooled_values[1]:.2f}%, "
          f"Oracle {pooled_values[2]:.2f}%, n={pooled['direct'][0]}/condition.\n"
        + "- LLaVA-OneVision-1.5-8B-Instruct：154 个 Gate 全部 `missed_event`，S0=0.00%，"
          "无 S-chain，三条件为 N/A。\n"
        + "- MedGemma 1.5 4B：153 个 `missed_event`、1 个 Gate `system_failure`（OOM），"
          "保持 TBD/incomplete，不发布 0 分或 N/A。"
    )
    begin = "<!-- BEGIN GENERATED P3 COT COMPARISON -->"
    end = "<!-- END GENERATED P3 COT COMPARISON -->"
    if begin in text:
        text = replace_marker(text, begin, end, p3_note)
    else:
        anchor = "<!-- END GENERATED P12 COT COMPARISON -->"
        text = text.replace(anchor, anchor + "\n\n" + begin + "\n" + p3_note + "\n" + end, 1)

    replacements = {
        r"result_status: .*": "result_status: partial_corrected_p1234_results_available",
        r"formal_p3_status: .*": "formal_p3_status: gate_final_for_9_models_3condition_audited_for_8_models_1_gate_incomplete",
        r"formal_published_run_count: .*": "formal_published_run_count: 115",
        r"formal_audit: .*": "formal_audit: passed_for_106_audited_runs_and_9_validated_gate_runs",
        r"generated_at: .*": f"generated_at: {now}",
    }
    for pattern, replacement in replacements.items():
        text, count = re.subn(pattern, replacement, text, count=1)
        assert count == 1, pattern
    note = (
        "修正 CoT 的 `test-public-en` P1/P2 已有 7 个原生视频开源模型的三模式结果；"
        "P3 已发布 9 个有效 Gate（其中 LLaVA-OneVision 零触发）以及 8 个模型的 24 个三条件 "
        "S-chain run，chain run 均零失败且审计通过。MedGemma 1.5 4B 因一条 Gate OOM 保持 "
        "incomplete。P4 已有 14 个开源及 6 个闭源模型的两模式结果。"
    )
    text = replace_marker(
        text, "<!-- BEGIN GENERATED TEST-PUBLIC RESULT NOTE -->",
        "<!-- END GENERATED TEST-PUBLIC RESULT NOTE -->", note,
    )
    path.write_text(text, encoding="utf-8", newline="\n")


def write_final_csv(rows: list[dict[str, Any]]) -> None:
    path = ROOT / "docs/benchmark/tables/final_results.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        existing = list(csv.DictReader(handle))
    existing = [row for row in existing if not (
        row["protocol"] == "P3" and row["model_id"] in ALL_P3_MODELS
    )]
    ordered = sorted(rows, key=lambda row: (
        row["model_id"], row["component"], row["reasoning_mode"], row["stage"], row["stratum"]
    ))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(existing + ordered)


def without_generated_p3_notes(notes: str) -> str:
    prefixes = ("P3 ", "S-chain N/A", "no S-chain")
    parts = [
        part.strip()
        for part in notes.split(";")
        if part.strip() and not part.strip().startswith(prefixes)
    ]
    return "; ".join(parts)


def update_scope_documents(now: str) -> None:
    matrix_path = ROOT / "docs/benchmark/tables/experiment_matrix.csv"
    with matrix_path.open(encoding="utf-8", newline="") as handle:
        matrix = list(csv.DictReader(handle))
    for row in matrix:
        if row["experiment_id"] == "p3_s0":
            row["status"] = "partial_published_test_public"
            row["notes"] = "9 final Gate results; MedGemma 1.5 4B incomplete after 1 OOM"
        elif row["experiment_id"] in {"p3_direct", "p3_model", "p3_gold"}:
            row["status"] = "partial_published_test_public"
            row["notes"] = "8 models audited; LLaVA-OneVision no-trigger N/A; MedGemma incomplete"
    with matrix_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(matrix[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(matrix)

    roster_path = ROOT / "docs/benchmark/tables/model_roster.csv"
    with roster_path.open(encoding="utf-8", newline="") as handle:
        roster = list(csv.DictReader(handle))
    for row in roster:
        model = Path(row["config_path"]).stem if row["config_path"] else ""
        if model in MODELS:
            row["p3"] = "completed_test_public_3condition"
            row["notes"] = without_generated_p3_notes(row["notes"])
            row["notes"] += ("; " if row["notes"] else "") + (
                "P3 Gate validated and Direct/Model/Gold audited 2026-11-10"
            )
        elif model == NO_TRIGGER_MODEL:
            row["p3"] = "completed_test_public_no_trigger"
            row["notes"] = without_generated_p3_notes(row["notes"])
            row["notes"] += ("; " if row["notes"] else "") + (
                "P3 Gate completed with 0/154 window hits; S-chain N/A 2026-11-10"
            )
        elif model == INCOMPLETE_MODEL:
            row["p3"] = "incomplete_gate_oom"
            row["notes"] = without_generated_p3_notes(row["notes"])
            row["notes"] += ("; " if row["notes"] else "") + (
                "P3 Gate incomplete after 1 terminal OOM; no S-chain 2026-11-10"
            )
    with roster_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(roster[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(roster)

    model_doc_path = ROOT / "docs/benchmark/08_experiments_and_models.md"
    model_doc = model_doc_path.read_text(encoding="utf-8")
    statuses = {
        **{model: "Gate validated; Direct + Model + Gold audited" for model in MODELS},
        NO_TRIGGER_MODEL: "Gate completed; no-trigger N/A",
        INCOMPLETE_MODEL: "incomplete: one Gate OOM",
    }
    labels = {**MODELS, **EXTRA_LABELS}
    for model, status in statuses.items():
        label = labels[model]
        pattern = re.compile(rf"^\| (Open-source|Medical) \| {re.escape(label)} \|.*$", re.MULTILINE)
        match = pattern.search(model_doc)
        assert match, label
        parts = match.group(0).split("|")
        assert len(parts) == 9
        parts[5] = f" {status} "
        existing_state = parts[7].strip()
        existing_state = re.sub(r"；?P3[^；]*", "", existing_state).rstrip("；")
        if model in MODELS:
            p3_state = "P3 Gate 已验证，三模式 S-chain 已完成并审计"
        elif model == NO_TRIGGER_MODEL:
            p3_state = "P3 Gate 完成但零触发，S-chain 为 N/A"
        else:
            p3_state = "P3 Gate 有一条终止 OOM，保持 incomplete"
        parts[7] = f" {existing_state}；{p3_state} "
        model_doc = model_doc[:match.start()] + "|".join(parts) + model_doc[match.end():]
    section = f"""<!-- BEGIN GENERATED P3 TEST-PUBLIC RESULTS -->
### 3.8 P3 test-public-en Gate 与三条件结果（2026-11-10）

8 个具有有效 first-Yes 的模型已完成 Stage-independent、Prediction-conditioned 和
Oracle-conditioned 三条件 S-chain，共 24 个 run、7,558 条实际请求；失败数为 0，24 份审计均通过。
正式 chain 实验为 `{CHAIN_EXPERIMENT}`，代码提交 `{CHAIN_COMMIT}`。Gate 与 chain 使用同一冻结
selection `{SELECTION}` 和 prompt bundle `{PROMPT_BUNDLE}`。

LLaVA-OneVision-1.5-8B-Instruct 的 154 个 Gate 全部为 `missed_event`，因此 S-chain 合法地为 N/A。
MedGemma 1.5 4B 有 153 个 `missed_event` 和 1 个 Gate `system_failure`（OOM），保持 incomplete，
不得发布为 0 分或 N/A。机器可读数字位于 `tables/final_results.csv`，展示结果位于
`09_final_results.md`；修复前的无后缀与 `r2` chain 目录不进入发布结果。
<!-- END GENERATED P3 TEST-PUBLIC RESULTS -->"""
    begin = "<!-- BEGIN GENERATED P3 TEST-PUBLIC RESULTS -->"
    end = "<!-- END GENERATED P3 TEST-PUBLIC RESULTS -->"
    if begin in model_doc:
        model_doc = replace_marker(model_doc, begin, end, section.split("\n", 1)[1].rsplit("\n", 1)[0])
    else:
        model_doc = model_doc.replace("## 4. 正式运行矩阵", section + "\n\n## 4. 正式运行矩阵", 1)
    model_doc_path.write_text(model_doc, encoding="utf-8", newline="\n")

    partition_path = ROOT / "docs/benchmark/13_public_holdout_partition.md"
    partition = partition_path.read_text(encoding="utf-8")
    paragraph = (
        "\n截至 2026-11-10，P3 已发布 9 个有效 `test-public-en` Gate 结果和 8 个模型的 "
        "Direct/Model-conditioned/Gold-conditioned S-chain（24 run）；LLaVA-OneVision 为合法零触发 "
        "N/A，MedGemma 1.5 4B 因一条 Gate OOM 保持 incomplete。"
    )
    marker = "<!-- END GENERATED TEST-PUBLIC FORMAL RESULTS -->"
    generated = partition[partition.index("<!-- BEGIN GENERATED TEST-PUBLIC FORMAL RESULTS -->"):partition.index(marker)]
    if "截至 2026-11-10，P3" not in generated:
        partition = partition.replace(marker, paragraph + "\n" + marker, 1)
    partition_path.write_text(partition, encoding="utf-8", newline="\n")


def update_result_bundle(runs: dict[tuple[str, str], dict[str, Any]],
                         gates: dict[str, dict[str, Any]], now: str) -> None:
    bundle = ROOT / "outputs/results_v1.5"
    included_path = bundle / "provenance/included_runs.jsonl"
    included = [row for row in read_jsonl(included_path) if row["protocol"] != "P3"]
    for model, gate in sorted(gates.items()):
        if model == INCOMPLETE_MODEL:
            continue
        path = gate["path"]
        included.append({
            "run_id": gate["manifest"]["run_id"],
            "experiment_id": path.parents[4].name,
            "model_id": model, "protocol": "P3", "reasoning_mode": "direct_gate",
            "result_scope": "formal_test_public_p3_gate",
            "publication_status": gate["status"], "selection_digest": SELECTION,
            "source_commit": gate["manifest"]["identity"]["git_commit"],
            "source_path": path.relative_to(ROOT).as_posix(),
        })
    for (model, mode), run in sorted(runs.items()):
        path = run["path"]
        included.append({
            "run_id": run["config"]["run_id"], "experiment_id": CHAIN_EXPERIMENT,
            "model_id": model, "protocol": "P3", "reasoning_mode": mode,
            "result_scope": "formal_test_public_p3_3condition",
            "publication_status": "completed_audited", "selection_digest": SELECTION,
            "source_commit": CHAIN_COMMIT, "source_path": path.relative_to(ROOT).as_posix(),
            "audit_report_digest": sha256(path / "audit_report.json"),
            "result_digest": sha256(path / "metrics.json"),
        })
    assert len(included) == 115
    with included_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in included:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    excluded_path = bundle / "provenance/excluded_runs.jsonl"
    excluded = [row for row in read_jsonl(excluded_path) if not (
        row["protocol"] == "P3" and row["model_id"] == INCOMPLETE_MODEL
    )]
    gate = gates[INCOMPLETE_MODEL]
    excluded.append({
        "run_id": gate["manifest"]["run_id"],
        "experiment_id": MEDGEMMA_GATE_EXPERIMENT,
        "model_id": INCOMPLETE_MODEL, "protocol": "P3", "reasoning_mode": "direct_gate",
        "result_scope": "formal_test_public_p3_gate",
        "publication_status": "incomplete_gate_system_failure",
        "selection_digest": SELECTION, "source_artifact_available": True,
        "system_failure_count": 1, "source_path": gate["path"].relative_to(ROOT).as_posix(),
    })
    with excluded_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in excluded:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    document = (ROOT / "docs/benchmark/09_final_results.md").read_text(encoding="utf-8")
    table_specs = (
        ("table3_direct.md", "# Table 3: Direct Results\n\n", "## 4. Table 3", "## 5. Table 4"),
        ("table4_cot.md", "# Table 4: CoT Results\n\n", "## 5. Table 4", "## 6. Table 5"),
    )
    for name, title, start, end in table_specs:
        section = document[document.index(start):document.index(end)].rstrip() + "\n"
        (bundle / "tables" / name).write_text(title + section, encoding="utf-8", newline="\n")

    (bundle / "README.md").write_text(
        "# Benchmark v1.5 test-public 结果发布目录\n\n"
        "已发布 P1/P2 七模型三模式、P3 九个有效 Gate 与八模型三条件 S-chain，以及 P4 二十模型"
        "双模式结果。P3 的 24 个 chain run 均零失败且审计通过；LLaVA-OneVision 零触发，"
        "S-chain 为 N/A；MedGemma 1.5 4B 因一条 Gate OOM 保持 incomplete。权威长表为 "
        "`docs/benchmark/tables/final_results.csv`。\n",
        encoding="utf-8", newline="\n",
    )
    (bundle / "status.md").write_text(
        f"# Benchmark v1.5 Results Status\n\nLast updated: {now}\n\n## Release state\n\n"
        "`Corrected P1/P2 results available for 7 models; P3 Gate final for 9 models and "
        "three-condition results for 8 models; P4 Direct/Model results available for 20 models`\n\n"
        "- Included runs: 115\n- Excluded or pending runs: 76\n"
        "- Published P1/P2 runs: 42\n- Published P3 Gate runs: 9\n"
        "- Published P3 chain runs: 24 (8 Direct, 8 Model-conditioned, 8 Gold-conditioned)\n"
        "- Published P4 runs: 40\n- P3 chain inference failures: 0\n"
        "- P3 unresolved: MedGemma 1.5 4B, one Gate OOM\n",
        encoding="utf-8", newline="\n",
    )
    progress = bundle / "进度/实验进度_2026-11-02.md"
    progress.write_text(
        f"# Benchmark v1.5 test-public 实验进度\n\n快照时间：{now}\n\n"
        "- P1/P2：七模型三模式，42 run，全部通过审计；\n"
        "- P3：九个有效 Gate；八模型三条件，24 个 chain run 全部通过审计；"
        "LLaVA-OneVision 零触发 N/A；MedGemma 1.5 4B 一条 Gate OOM，未完成；\n"
        "- P4：二十模型两模式，40 run；\n"
        "- 权威长表：`docs/benchmark/tables/final_results.csv`。\n",
        encoding="utf-8", newline="\n",
    )

    manifest_path = bundle / "build_manifest.json"
    manifest = read_json(manifest_path)
    manifest.update(
        release_status="partial_corrected_p1234_results_available", updated_at=now,
        builder="scripts/reporting/publish_p3_results.py", included_run_count=115,
        excluded_run_count=len(excluded), published_p3_run_count=33,
        published_p3_gate_run_count=9, published_p3_chain_run_count=24,
        published_p3_direct_run_count=8,
        published_p3_model_conditioned_run_count=8,
        published_p3_gold_conditioned_run_count=8,
        p3_gate_experiment_ids=[MIGRATED_GATE_EXPERIMENT, LLAVA_GATE_EXPERIMENT],
        p3_chain_experiment_id=CHAIN_EXPERIMENT,
    )
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    digest_path = bundle / "provenance/digests.json"
    digests = read_json(digest_path)
    digests.update(
        status="partial_corrected_p1234_results_available",
        result_digest=sha256(ROOT / "docs/benchmark/tables/final_results.csv"),
        generated_at=now,
    )
    digest_path.write_text(
        json.dumps(digests, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


def verify_published(rows: list[dict[str, Any]]) -> None:
    csv_path = ROOT / "docs/benchmark/tables/final_results.csv"
    with csv_path.open(encoding="utf-8", newline="") as handle:
        published = [row for row in csv.DictReader(handle)
                     if row["protocol"] == "P3" and row["model_id"] in ALL_P3_MODELS]
    expected = {(row["run_id"], row["stage"], row["stratum"], row["reasoning_mode"])
                for row in rows}
    actual = {(row["run_id"], row["stage"], row["stratum"], row["reasoning_mode"])
              for row in published}
    assert len(published) == len(rows) and actual == expected
    assert len(read_jsonl(ROOT / "outputs/results_v1.5/provenance/included_runs.jsonl")) == 115
    medgemma = [row for row in published if row["model_id"] == INCOMPLETE_MODEL]
    assert len(medgemma) == 1 and not medgemma[0]["accuracy"]
    doc = (ROOT / "docs/benchmark/09_final_results.md").read_text(encoding="utf-8")
    assert "formal_published_run_count: 115" in doc
    assert "<!-- BEGIN GENERATED P3 COT COMPARISON -->" in doc


def publication_timestamp() -> str:
    bundle = ROOT / "outputs/results_v1.5"
    manifest = read_json(bundle / "build_manifest.json")
    digests = read_json(bundle / "provenance/digests.json")
    recorded_at = digests.get("generated_at")
    if (
        isinstance(recorded_at, str)
        and manifest.get("builder") == "scripts/reporting/publish_p3_results.py"
        and manifest.get("updated_at") == recorded_at
        and digests.get("result_digest")
        == sha256(ROOT / "docs/benchmark/tables/final_results.csv")
    ):
        return recorded_at
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="Validate source artifacts without writing.")
    args = parser.parse_args()
    runs = checked_chain_runs()
    gates = checked_gates()
    rows = gate_csv_rows(gates) + chain_csv_rows(runs)
    print(f"validated_chain_runs={len(runs)} validated_gates={len(gates)} csv_rows={len(rows)}")
    if args.check:
        return
    write_final_csv(rows)
    now = publication_timestamp()
    update_result_document(runs, gates, now)
    update_scope_documents(now)
    update_result_bundle(runs, gates, now)
    verify_published(rows)
    print("published_p3_included_runs=33 total_included_runs=115 medgemma_status=incomplete")


if __name__ == "__main__":
    main()
