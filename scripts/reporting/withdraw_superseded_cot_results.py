#!/usr/bin/env python3
"""Publish corrected, audited P1/P2 Direct and Model-conditioned results."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[2]
REPORTING_ROOT = ROOT / "scripts/reporting"
if str(REPORTING_ROOT) not in sys.path:
    sys.path.insert(0, str(REPORTING_ROOT))

import update_test_public_results as legacy  # noqa: E402


DOC = ROOT / "docs/benchmark/09_final_results.md"
PARTITION_DOC = ROOT / "docs/benchmark/13_public_holdout_partition.md"
MODEL_DOC = ROOT / "docs/benchmark/08_experiments_and_models.md"
SPEC_README = ROOT / "docs/benchmark/README.md"
FINAL_CSV = ROOT / "docs/benchmark/tables/final_results.csv"
ROSTER_CSV = ROOT / "docs/benchmark/tables/model_roster.csv"
MATRIX_CSV = ROOT / "docs/benchmark/tables/experiment_matrix.csv"
RESULT_ROOT = ROOT / "outputs/results_v1.5"
EXPECTED_ITEMS = {"P1": 921, "P2": 2215}
EXPECTED_CONDITIONED_ITEMS = {"P1": 632, "P2": 1738}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direct-experiment-id", required=True)
    parser.add_argument(
        "--model-conditioned-experiment-id",
        action="append",
        required=True,
        help="Experiment containing completed audited Model-conditioned runs.",
    )
    parser.add_argument(
        "--gold-conditioned-experiment-id",
        action="append",
        required=True,
        help="Experiment containing migrated, audited Gold-conditioned runs.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected object: {path}")
    return value


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def discover_audited_direct(
    experiment_id: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    root = ROOT / "outputs/experiments" / experiment_id
    rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for run_dir in sorted(root.glob("runs/*/P[12]/direct/attempt-01")):
        required = (
            "run_config.yaml",
            "run_manifest.json",
            "compiled_inputs.jsonl",
            "predictions.jsonl",
            "metrics.json",
            "per_item_results.jsonl",
            "failures.jsonl",
            "audit_report.json",
        )
        if not all((run_dir / name).is_file() for name in required):
            continue
        config = yaml.safe_load((run_dir / "run_config.yaml").read_text(encoding="utf-8"))
        manifest = load_json(run_dir / "run_manifest.json")
        audit = load_json(run_dir / "audit_report.json")
        if manifest.get("status") != "completed" or audit.get("status") != "passed":
            continue
        if config["prompt"]["reasoning_mode"] != "direct":
            raise ValueError(f"Non-Direct run in anchor publication: {run_dir}")
        for name in ("run_config.yaml", "run_manifest.json", "compiled_inputs.jsonl", "predictions.jsonl"):
            if audit.get("artifact_digests", {}).get(name) != sha256(run_dir / name):
                raise ValueError(f"Audit digest mismatch for {name}: {run_dir}")
        model_id = str(config["model"]["profile_id"])
        protocol = str(config["selection"]["protocols"][0])
        key = (model_id, protocol)
        if key in seen:
            raise ValueError(f"Duplicate audited Direct anchor: {key}")
        seen.add(key)
        items = load_jsonl(run_dir / "per_item_results.jsonl")
        if len(items) != EXPECTED_ITEMS[protocol]:
            raise ValueError(f"Unexpected Direct item count: {run_dir}")
        failures = load_jsonl(run_dir / "failures.jsonl")
        metrics = load_json(run_dir / "metrics.json")
        identity = dict(config["benchmark"]["identity"])
        common = {
            "run_id": str(config["run_id"]),
            "model_id": model_id,
            "model_revision": str(config["model"].get("requested_version", "")),
            "protocol": protocol,
            "component": "qa",
            "stratum": "all",
            "reasoning_mode": "direct",
            "split": "test-public",
            "language": str(config["prompt"]["language"]),
            "eligible": "true",
            "status": "completed_audited",
            "selection_digest": str(config["selection"]["selection_digest"]),
            "prompt_digest": str(config["prompt"]["template_digest"]),
            "data_digest": str(identity["data_release_digest"]),
            "code_commit": str(identity["git_commit"]),
        }
        grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for item in items:
            grouped.setdefault((str(item["stage"]), str(item["dataset_id"])), []).append(item)
        stage_accuracies: dict[str, float] = {}
        for stage in sorted({stage for stage, _ in grouped}):
            stage_items: list[dict[str, Any]] = []
            for dataset in sorted(dataset for candidate, dataset in grouped if candidate == stage):
                values = legacy.aggregate(grouped[(stage, dataset)])
                stage_items.extend(grouped[(stage, dataset)])
                rows.append(legacy.make_row(common, stage, dataset, values, "item_accuracy", values["accuracy"]))
            values = legacy.aggregate(stage_items)
            stage_accuracies[stage] = values["accuracy"]
            rows.append(legacy.make_row(common, stage, "ALL", values, "item_micro_accuracy", values["accuracy"]))
        overall = legacy.aggregate(items)
        rows.append(
            legacy.make_row(
                common,
                "ALL",
                "ALL",
                overall,
                "item_micro_accuracy",
                overall["accuracy"],
                metrics["overall"].get("macro_f1", ""),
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
            }
        )
    models_by_protocol = {
        protocol: {row["model_id"] for row in summaries if row["protocol"] == protocol}
        for protocol in ("P1", "P2")
    }
    if not models_by_protocol["P1"] or models_by_protocol["P1"] != models_by_protocol["P2"]:
        raise ValueError(f"Audited Direct anchors are not paired across P1/P2: {models_by_protocol}")
    return rows, summaries


def discover_audited_conditioned(
    experiment_ids: list[str],
    direct_summaries: list[dict[str, Any]],
    mode: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if mode not in {"model_conditioned", "gold_conditioned"}:
        raise ValueError(f"Unsupported conditioned mode: {mode}")
    direct_index = {
        (row["model_id"], row["protocol"]): row for row in direct_summaries
    }
    rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for experiment_id in experiment_ids:
        root = ROOT / "outputs/experiments" / experiment_id
        for run_dir in sorted(root.glob(f"runs/*/P[12]/{mode}/attempt-01")):
            required = (
                "run_config.yaml",
                "run_manifest.json",
                "compiled_inputs.jsonl",
                "predictions.jsonl",
                "metrics.json",
                "per_item_results.jsonl",
                "failures.jsonl",
                "audit_report.json",
            )
            if mode == "model_conditioned":
                required = (*required, "conditioned_context_audit.jsonl")
            if not all((run_dir / name).is_file() for name in required):
                continue
            config = yaml.safe_load(
                (run_dir / "run_config.yaml").read_text(encoding="utf-8")
            )
            manifest = load_json(run_dir / "run_manifest.json")
            audit = load_json(run_dir / "audit_report.json")
            if manifest.get("status") != "completed" or audit.get("status") != "passed":
                continue
            if config["prompt"]["reasoning_mode"] != mode:
                raise ValueError(f"Unexpected reasoning mode: {run_dir}")
            audited_names = [
                "run_config.yaml",
                "run_manifest.json",
                "compiled_inputs.jsonl",
                "predictions.jsonl",
                "metrics.json",
            ]
            if mode == "model_conditioned":
                audited_names.append("conditioned_context_audit.jsonl")
            for name in audited_names:
                if audit.get("artifact_digests", {}).get(name) != sha256(run_dir / name):
                    raise ValueError(f"Audit digest mismatch for {name}: {run_dir}")
            model_id = str(config["model"]["profile_id"])
            protocol = str(config["selection"]["protocols"][0])
            key = (model_id, protocol)
            if key in seen:
                raise ValueError(f"Duplicate audited {mode} run: {key}")
            direct = direct_index.get(key)
            if direct is None:
                raise ValueError(f"Conditioned run has no published Direct cohort: {key}")
            if mode == "model_conditioned":
                anchor = config.get("direct_anchor") or {}
                if anchor.get("run_id") != direct["run_id"]:
                    raise ValueError(f"Model-conditioned run references another Direct anchor: {run_dir}")
            if config["selection"]["selection_digest"] != direct["selection_digest"]:
                raise ValueError(f"Conditioned selection differs from Direct: {run_dir}")
            seen.add(key)
            items = load_jsonl(run_dir / "per_item_results.jsonl")
            if len(items) != EXPECTED_CONDITIONED_ITEMS[protocol]:
                raise ValueError(f"Unexpected {mode} item count: {run_dir}")
            compiled = load_jsonl(run_dir / "compiled_inputs.jsonl")
            if {str(row["qa_id"]) for row in compiled} != {
                str(row["qa_id"]) for row in items
            }:
                raise ValueError(f"Scored {mode} items differ from inputs: {run_dir}")
            if mode == "model_conditioned":
                context_audit = load_jsonl(run_dir / "conditioned_context_audit.jsonl")
                if len(context_audit) != len(items):
                    raise ValueError(f"Conditioned context audit count differs: {run_dir}")
            failures = load_jsonl(run_dir / "failures.jsonl")
            failed_items = sum(row.get("status") != "answered" for row in items)
            if failed_items != len(failures):
                raise ValueError(f"Failure ledger differs from scored rows: {run_dir}")
            metrics = load_json(run_dir / "metrics.json")
            identity = dict(config["benchmark"]["identity"])
            common = {
                "run_id": str(config["run_id"]),
                "model_id": model_id,
                "model_revision": str(config["model"].get("requested_version", "")),
                "protocol": protocol,
                "component": "qa",
                "stratum": "conditioned_downstream",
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
            grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
            for item in items:
                grouped.setdefault(
                    (str(item["stage"]), str(item["dataset_id"])), []
                ).append(item)
            stage_accuracies: dict[str, float] = {}
            for stage in sorted({stage for stage, _ in grouped}):
                stage_items: list[dict[str, Any]] = []
                for dataset in sorted(
                    dataset for candidate, dataset in grouped if candidate == stage
                ):
                    values = legacy.aggregate(grouped[(stage, dataset)])
                    stage_items.extend(grouped[(stage, dataset)])
                    rows.append(
                        legacy.make_row(
                            common,
                            stage,
                            dataset,
                            values,
                            "item_accuracy",
                            values["accuracy"],
                        )
                    )
                values = legacy.aggregate(stage_items)
                stage_accuracies[stage] = values["accuracy"]
                rows.append(
                    legacy.make_row(
                        common,
                        stage,
                        "ALL",
                        values,
                        "item_micro_accuracy",
                        values["accuracy"],
                    )
                )
            overall = legacy.aggregate(items)
            rows.append(
                legacy.make_row(
                    common,
                    "ALL",
                    "ALL",
                    overall,
                    "item_micro_accuracy",
                    overall["accuracy"],
                    metrics["overall"].get("macro_f1", ""),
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
                    "qa_ids": {str(row["qa_id"]) for row in items},
                }
            )
    if seen != set(direct_index):
        raise ValueError(
            f"Audited {mode} matrix differs from Direct cohorts: "
            f"conditioned={seen}, direct={set(direct_index)}"
        )
    return rows, summaries


def build_paired_direct(
    direct_summaries: list[dict[str, Any]],
    conditioned_summaries: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    direct_index = {
        (row["model_id"], row["protocol"]): row for row in direct_summaries
    }
    rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    for conditioned in conditioned_summaries:
        key = (conditioned["model_id"], conditioned["protocol"])
        direct = direct_index[key]
        direct_items = load_jsonl(ROOT / direct["source_path"] / "per_item_results.jsonl")
        paired = [
            row for row in direct_items if str(row["qa_id"]) in conditioned["qa_ids"]
        ]
        if len(paired) != conditioned["n_items"]:
            raise ValueError(f"Paired Direct cohort differs for {key}")
        values = legacy.aggregate(paired)
        common = {
            key: direct[key]
            for key in (
                "run_id",
                "model_id",
                "model_revision",
                "protocol",
                "component",
                "reasoning_mode",
                "split",
                "language",
                "eligible",
                "status",
                "selection_digest",
                "prompt_digest",
                "data_digest",
                "code_commit",
            )
        }
        common["stratum"] = "conditioned_downstream"
        rows.append(
            legacy.make_row(
                common,
                "ALL",
                "ALL",
                values,
                "paired_item_micro_accuracy",
                values["accuracy"],
            )
        )
        summaries.append(
            {
                **common,
                "display_name": direct["display_name"],
                "protocol_accuracy": values["accuracy"],
                "n_items": len(paired),
            }
        )
    return rows, summaries


def corrected_table4_row(
    model: str,
    label: str,
    paired_index: dict[tuple[str, str, str], dict[str, Any]],
    conditioned_index: dict[tuple[str, str, str], dict[str, Any]],
) -> str:
    cells: list[str] = []
    for protocol in ("P1", "P2"):
        if model not in legacy.NATIVE_MODELS:
            cells.extend(["-", "-", "-"])
            continue
        direct = paired_index.get((model, protocol, "direct"))
        conditioned = conditioned_index.get((model, protocol, "model_conditioned"))
        gold = conditioned_index.get((model, protocol, "gold_conditioned"))
        cells.extend(
            [
                legacy.pct(direct["protocol_accuracy"]) if direct else "TBD",
                legacy.pct(conditioned["protocol_accuracy"]) if conditioned else "TBD",
                legacy.pct(gold["protocol_accuracy"]) if gold else "TBD",
            ]
        )
    cells.extend(["TBD"] * 6)
    return f"| {label} | " + " | ".join(cells) + " |"


def update_document(
    direct_summaries: list[dict[str, Any]],
    conditioned_summaries: list[dict[str, Any]],
    paired_direct_summaries: list[dict[str, Any]],
) -> None:
    text = DOC.read_text(encoding="utf-8")
    now = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    published_run_count = len(direct_summaries) + len(conditioned_summaries)
    status = f"""```yaml
result_status: partial_corrected_p12_results_available
formal_scope: test-public
formal_p1_status: direct_model_and_gold_audited_for_2_models
formal_p2_status: direct_model_and_gold_audited_for_2_models
formal_p3_status: pending
formal_p4_status: direct_w1_migration_and_conditioned_retest_pending
formal_published_run_count: {published_run_count}
formal_audit: passed_for_listed_direct_model_and_gold_runs
numeric_source: tables/final_results.csv
generated_at: {now}
```"""
    text, count = re.subn(r"```yaml\nresult_status:.*?```", status, text, count=1, flags=re.DOTALL)
    if count != 1:
        raise ValueError("Could not replace result status")
    note = """<!-- BEGIN GENERATED TEST-PUBLIC RESULT NOTE -->
当前发布能够定位到原始产物并通过修正后审计的 P1/P2 Direct anchor，以及 Qwen3-VL-8B-Instruct
和 Qwen2.5-VL-7B 的 P1/P2 Model-conditioned 重测结果及迁移审计后的 Gold-conditioned 结果。
旧 Model-conditioned run 继续保留在 excluded provenance，不得用于论文或结论。Gold-conditioned
复用既有逐题预测并按当前真实链根口径重新评分；P4 下游仍等待共享 W1 cohort 重测。
<!-- END GENERATED TEST-PUBLIC RESULT NOTE -->"""
    marker = re.compile(
        re.escape("<!-- BEGIN GENERATED TEST-PUBLIC RESULT NOTE -->") + r".*?" +
        re.escape("<!-- END GENERATED TEST-PUBLIC RESULT NOTE -->"), re.DOTALL,
    )
    text = marker.sub(note, text) if marker.search(text) else text.replace("## 2. 数据规模表", note + "\n\n## 2. 数据规模表")
    direct_index = legacy.summary_index(direct_summaries)
    conditioned_index = legacy.summary_index(conditioned_summaries)
    paired_index = legacy.summary_index(paired_direct_summaries)
    for model, label in legacy.DOC_LABELS.items():
        text = legacy.replace_row(text, "## 4. Table 3：Direct 全能力结果", "## 5. Table 4：CoT 结果", label, legacy.table3_row(model, label, direct_index))
        text = legacy.replace_row(
            text,
            "## 5. Table 4：CoT 结果",
            "## 6. Table 5：P4 世界模型结果",
            label,
            corrected_table4_row(model, label, paired_index, conditioned_index),
        )
        text = legacy.replace_row(text, "## 6. Table 5：P4 世界模型结果", "## 7.", label, f"| {label} | TBD | TBD | TBD | TBD | TBD |")
    comparison_lines = []
    for direct in sorted(
        paired_direct_summaries,
        key=lambda row: (row["model_id"], row["protocol"]),
    ):
        key = (direct["model_id"], direct["protocol"])
        conditioned = conditioned_index[(*key, "model_conditioned")]
        gold = conditioned_index[(*key, "gold_conditioned")]
        model_delta = 100 * (
            conditioned["protocol_accuracy"] - direct["protocol_accuracy"]
        )
        gold_delta = 100 * (
            gold["protocol_accuracy"] - direct["protocol_accuracy"]
        )
        comparison_lines.append(
            f"- {direct['display_name']} {direct['protocol']}："
            f"Indep. {legacy.pct(direct['protocol_accuracy'])}, Pred. "
            f"{legacy.pct(conditioned['protocol_accuracy'])}, "
            f"Oracle {legacy.pct(gold['protocol_accuracy'])}, "
            f"Pred.-Indep. {model_delta:+.2f} pp, "
            f"Oracle-Indep. {gold_delta:+.2f} pp, n={conditioned['n_items']}."
        )
    comparison = (
        "<!-- BEGIN GENERATED P12 COT COMPARISON -->\n"
        "本次 Model-conditioned 使用修正后的 Direct 链根重测；Gold-conditioned 不读取 Direct 预测，\n"
        "复用已测逐题结果并绑定当前 release 重新审计。三种模式均在完全相同的下游 QA ID 上配对计算。\n"
        "公开 P2 selection 包含 477 条链根，其中 474 条为 S1、3 条合法地从 S2 开始；\n"
        "提交 `10f2984` 将锚点选择由硬编码 S1/W1 修正为每条链的真实根节点，因此 P2 conditioned\n"
        "分母为 1,738 个下游题：\n\n"
        + "\n".join(comparison_lines)
        + "\n<!-- END GENERATED P12 COT COMPARISON -->"
    )
    comparison_pattern = re.compile(
        re.escape("<!-- BEGIN GENERATED P12 COT COMPARISON -->")
        + r".*?"
        + re.escape("<!-- END GENERATED P12 COT COMPARISON -->"),
        re.DOTALL,
    )
    if comparison_pattern.search(text):
        text = comparison_pattern.sub(comparison, text)
    else:
        text = text.replace(
            "- CoT 配对只汇总真正接收前序信息的阶段：",
            comparison + "\n\n- CoT 配对只汇总真正接收前序信息的阶段：",
            1,
        )
    DOC.write_text(text, encoding="utf-8", newline="\n")


def superseded_status(row: dict[str, Any]) -> str:
    mode = str(row.get("reasoning_mode", ""))
    protocol = str(row.get("protocol", ""))
    current = str(row.get("publication_status", ""))
    if mode == "model_conditioned":
        return "superseded_invalid_direct_anchor_flow"
    if mode == "gold_conditioned":
        return "pending_downstream_migration_audit"
    if protocol == "P4":
        return "pending_shared_w1_cohort_reaggregation"
    if current.startswith("withheld_"):
        return current
    if mode == "direct" and protocol in {"P1", "P2"}:
        return "superseded_legacy_direct_anchor"
    return current or "source_artifact_missing_direct_anchor_recovery_pending"


def write_bundle(
    direct_summaries: list[dict[str, Any]],
    conditioned_summaries: list[dict[str, Any]],
    gold_summaries: list[dict[str, Any]],
    direct_experiment_id: str,
    conditioned_experiment_ids: list[str],
    gold_experiment_ids: list[str],
) -> None:
    old_included = load_jsonl(RESULT_ROOT / "provenance/included_runs.jsonl")
    old_excluded = load_jsonl(RESULT_ROOT / "provenance/excluded_runs.jsonl")
    summaries = [*direct_summaries, *conditioned_summaries, *gold_summaries]
    included = [
        {
            "run_id": row["run_id"],
            "experiment_id": row["experiment_id"],
            "model_id": row["model_id"],
            "protocol": row["protocol"],
            "reasoning_mode": row["reasoning_mode"],
            "result_scope": (
                "formal_test_public_direct_anchor"
                if row["reasoning_mode"] == "direct"
                else f"formal_test_public_{row['reasoning_mode']}"
            ),
            "publication_status": "completed_audited",
            "selection_digest": row["selection_digest"],
            "source_path": row["source_path"],
        }
        for row in sorted(
            summaries,
            key=lambda value: (
                value["model_id"],
                value["protocol"],
                value["reasoning_mode"],
            ),
        )
    ]
    included_ids = {row["run_id"] for row in included}
    excluded_by_id: dict[str, dict[str, Any]] = {}
    for source in [*old_included, *old_excluded]:
        run_id = str(source.get("run_id", ""))
        if not run_id or run_id in included_ids:
            continue
        row = dict(source)
        row["publication_status"] = superseded_status(row)
        source_path = ROOT / str(row.get("source_path", ""))
        row["source_artifact_available"] = source_path.exists()
        excluded_by_id[run_id] = row
    current_root = ROOT / "outputs/experiments" / direct_experiment_id
    for run_dir in sorted(current_root.glob("runs/*/P[12]/direct/attempt-01")):
        config_path = run_dir / "run_config.yaml"
        if not config_path.is_file():
            continue
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        run_id = str(config["run_id"])
        if run_id in included_ids:
            continue
        excluded_by_id[run_id] = {
            "run_id": run_id,
            "experiment_id": direct_experiment_id,
            "model_id": str(config["model"]["profile_id"]),
            "protocol": str(config["selection"]["protocols"][0]),
            "reasoning_mode": "direct",
            "publication_status": "direct_anchor_recovery_pending_supplement",
            "source_artifact_available": True,
            "source_path": run_dir.relative_to(ROOT).as_posix(),
        }
    for experiment_id in conditioned_experiment_ids:
        conditioned_root = ROOT / "outputs/experiments" / experiment_id
        for run_dir in sorted(
            conditioned_root.glob("runs/*/P[12]/model_conditioned/attempt-01")
        ):
            config_path = run_dir / "run_config.yaml"
            if not config_path.is_file():
                continue
            config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
            run_id = str(config["run_id"])
            if run_id in included_ids:
                continue
            manifest = load_json(run_dir / "run_manifest.json")
            excluded_by_id[run_id] = {
                "run_id": run_id,
                "experiment_id": experiment_id,
                "model_id": str(config["model"]["profile_id"]),
                "protocol": str(config["selection"]["protocols"][0]),
                "reasoning_mode": "model_conditioned",
                "publication_status": (
                    "superseded_failed_chain_root_preflight"
                    if manifest.get("status") == "failed"
                    else "conditioned_retest_incomplete"
                ),
                "source_artifact_available": True,
                "source_path": run_dir.relative_to(ROOT).as_posix(),
            }
    excluded = [excluded_by_id[key] for key in sorted(excluded_by_id)]
    for path, values in (
        (RESULT_ROOT / "provenance/included_runs.jsonl", included),
        (RESULT_ROOT / "provenance/excluded_runs.jsonl", excluded),
    ):
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            for row in values:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    document = DOC.read_text(encoding="utf-8")
    (RESULT_ROOT / "tables/table3_direct.md").write_text("# Table 3: Direct Results\n\n" + legacy.section(document, "## 4. Table 3", "## 5. Table 4"), encoding="utf-8")
    (RESULT_ROOT / "tables/table4_cot.md").write_text("# Table 4: CoT Results\n\n" + legacy.section(document, "## 5. Table 4", "## 6. Table 5"), encoding="utf-8")
    (RESULT_ROOT / "tables/table5_p4_world_model.md").write_text("# Table 5: P4 World Model Results\n\n" + legacy.section(document, "## 6. Table 5", "## 7."), encoding="utf-8")
    now = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    model_count = len({row["model_id"] for row in direct_summaries})
    conditioned_count = len(conditioned_summaries)
    gold_count = len(gold_summaries)
    (RESULT_ROOT / "README.md").write_text(
        "# Benchmark v1.5 test-public 结果发布目录\n\n"
        "当前发布可追溯且通过修正后审计的 P1/P2 Direct anchor，以及同模型、同公开 selection "
        "上的 Model-conditioned 重测。旧 Model-conditioned run 保留在 provenance/excluded_runs.jsonl "
        "中，不进入发布表。Gold-conditioned 复用既有逐题预测，并按当前 release 与真实链根口径重新审计。\n\n"
        f"- 已发布：{model_count} 个模型的 4 个 Direct run 和 {conditioned_count} 个 Model-conditioned run。\n"
        f"- 已发布 Gold-conditioned：{gold_count} 个 run。\n"
        "- 待完成：其余模型的 P1/P2 三模式重测、P4 共享门控重测和 P3。\n",
        encoding="utf-8", newline="\n",
    )
    (RESULT_ROOT / "status.md").write_text(
        "# Benchmark v1.5 Results Status\n\n"
        f"Last updated: {now}\n\n"
        "## Release state\n\n"
        "`Corrected P1/P2 Direct, Model-conditioned and Gold-conditioned results available for 2 models`\n\n"
        f"- Audited Direct models: {model_count}\n- Included Direct runs: {len(direct_summaries)}\n"
        f"- Included runs: {len(included)}\n- Excluded or pending runs: {len(excluded)}\n"
        f"- Published Model-conditioned runs: {conditioned_count}\n"
        f"- Published Gold-conditioned runs: {gold_count}\n",
        encoding="utf-8", newline="\n",
    )
    digest_payload = {
        "schema_version": "results_v1_5.digests.v3",
        "benchmark_version": "1.5",
        "status": "partial_corrected_p12_results_available",
        "result_digest": sha256(FINAL_CSV),
        "generated_at": now,
    }
    (RESULT_ROOT / "provenance/digests.json").write_text(json.dumps(digest_payload, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "schema_version": "results_v1_5.build_manifest.v2",
        "benchmark_version": "1.5",
        "release_status": "partial_corrected_p12_results_available",
        "updated_at": now,
        "builder": "scripts/reporting/withdraw_superseded_cot_results.py",
        "authoritative_table": "docs/benchmark/tables/final_results.csv",
        "included_run_count": len(included),
        "excluded_run_count": len(excluded),
        "published_model_conditioned_run_count": conditioned_count,
        "published_gold_conditioned_run_count": gold_count,
        "direct_experiment_id": direct_experiment_id,
        "model_conditioned_experiment_ids": conditioned_experiment_ids,
        "gold_conditioned_experiment_ids": gold_experiment_ids,
    }
    (RESULT_ROOT / "build_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    progress = RESULT_ROOT / "进度/实验进度_2026-11-02.md"
    progress.write_text(
        f"# Benchmark v1.5 test-public 实验进度\n\n快照时间：{now}\n\n"
        f"- P1/P2：{model_count} 个模型的 Direct anchor 已恢复并审计；\n"
        f"- Model-conditioned：{conditioned_count} 个修正后 run 已重测并通过审计；旧结果继续排除；\n"
        f"- Gold-conditioned：{gold_count} 个既有逐题结果已绑定当前 release 并通过迁移审计；\n"
        "- P4：等待共享 W1 cohort 重聚合和下游重测；\n- P3：待完成。\n",
        encoding="utf-8", newline="\n",
    )


def update_partition_document(
    direct_summaries: list[dict[str, Any]],
    conditioned_summaries: list[dict[str, Any]],
    gold_summaries: list[dict[str, Any]],
    direct_experiment_id: str,
    conditioned_experiment_ids: list[str],
    gold_experiment_ids: list[str],
) -> None:
    text = PARTITION_DOC.read_text(encoding="utf-8")
    total = len(direct_summaries) + len(conditioned_summaries) + len(gold_summaries)
    conditioned_list = "`, `".join(conditioned_experiment_ids)
    gold_list = "`, `".join(gold_experiment_ids)
    section = f"""<!-- BEGIN GENERATED TEST-PUBLIC FORMAL RESULTS -->
## 7. 当前可发布的正式 test-public 结果

当前纳入 `{direct_experiment_id}` 的 P1/P2 Direct anchor，以及
`{conditioned_list}` 中完成重测并通过修正后审计的 Model-conditioned 结果，共 {total} 个 run。
`{gold_list}` 中的 Gold-conditioned 逐题结果已绑定当前 release 并通过迁移审计。
所有 run 使用同一公开 selection digest；Table 4 的 Direct/Model/Gold 比较按相同下游 QA ID 配对。
旧 conditioned run 已转入 excluded provenance；P4 下游等待共享 W1 cohort 重测，
因此不在当前发布数字中。
<!-- END GENERATED TEST-PUBLIC FORMAL RESULTS -->"""
    pattern = re.compile(
        re.escape("<!-- BEGIN GENERATED TEST-PUBLIC FORMAL RESULTS -->") + r".*?" +
        re.escape("<!-- END GENERATED TEST-PUBLIC FORMAL RESULTS -->"), re.DOTALL,
    )
    text = pattern.sub(section, text) if pattern.search(text) else text.rstrip() + "\n\n" + section + "\n"
    PARTITION_DOC.write_text(text, encoding="utf-8", newline="\n")


def update_model_status_documents() -> None:
    model_text = MODEL_DOC.read_text(encoding="utf-8")
    replacements = {
        "Qwen3-VL-8B-Instruct": (
            "| Open-source | Qwen3-VL-8B-Instruct | Direct + Model + Gold audited | "
            "Direct + Model + Gold audited | completed migrated | correction pending | "
            "P1/P2 三模式均通过当前口径审计；P4 待重测 |"
        ),
        "Qwen2.5-VL-7B": (
            "| Open-source | Qwen2.5-VL-7B | Direct + Model + Gold audited | "
            "Direct + Model + Gold audited | completed migrated | correction pending | "
            "P1/P2 三模式均通过当前口径审计；P4 待重测 |"
        ),
    }
    for label, replacement in replacements.items():
        model_text, count = re.subn(
            rf"^\| Open-source \| {re.escape(label)} \|.*$",
            replacement,
            model_text,
            count=1,
            flags=re.MULTILINE,
        )
        if count != 1:
            raise ValueError(f"Could not update model status row: {label}")
    MODEL_DOC.write_text(model_text, encoding="utf-8", newline="\n")

    with ROSTER_CSV.open(encoding="utf-8", newline="") as handle:
        roster = list(csv.DictReader(handle))
        fields = list(roster[0])
    target_models = {"qwen3_vl_8b_instruct", "qwen2_5_vl_7b"}
    updated: set[str] = set()
    for row in roster:
        model_id = Path(row["config_path"]).stem if row["config_path"] else ""
        if model_id not in target_models:
            continue
        row["p1"] = "direct_model_and_gold_audited"
        row["p2"] = "direct_model_and_gold_audited"
        row["notes"] = (
            "public P1/P2 Direct, corrected Model-conditioned, and migrated Gold-conditioned "
            "runs audited 2026-11-02; P4 retest pending"
        )
        updated.add(model_id)
    if updated != target_models:
        raise ValueError(f"Could not update roster models: {target_models - updated}")
    with ROSTER_CSV.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(roster)

    with MATRIX_CSV.open(encoding="utf-8", newline="") as handle:
        matrix = list(csv.DictReader(handle))
        matrix_fields = list(matrix[0])
    matrix_updates = {
        "p1_direct": (
            "partial_published_corrected_test_public",
            "Qwen3-VL-8B-Instruct and Qwen2.5-VL-7B audited",
        ),
        "p2_direct": (
            "partial_published_corrected_test_public",
            "Qwen3-VL-8B-Instruct and Qwen2.5-VL-7B audited",
        ),
        "p1_model": (
            "partial_published_corrected_test_public",
            "2 models audited; paired to the same downstream Direct QA IDs",
        ),
        "p2_model": (
            "partial_published_corrected_test_public",
            "2 models audited; 474 S1 roots and 3 valid S2 roots",
        ),
        "p1_gold": (
            "partial_published_corrected_test_public",
            "2 models migrated from existing per-item results and audited on the current release",
        ),
        "p2_gold": (
            "partial_published_corrected_test_public",
            "2 models migrated from existing per-item results and audited on the current release",
        ),
    }
    updated_matrix: set[str] = set()
    for row in matrix:
        values = matrix_updates.get(row["experiment_id"])
        if values is None:
            continue
        row["status"], row["notes"] = values
        updated_matrix.add(row["experiment_id"])
    if updated_matrix != set(matrix_updates):
        raise ValueError(
            f"Could not update experiment matrix: {set(matrix_updates) - updated_matrix}"
        )
    with MATRIX_CSV.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=matrix_fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(matrix)

    readme = SPEC_README.read_text(encoding="utf-8")
    readme = readme.replace(
        "formal_experiments: p12_direct_and_model_conditioned_audited_2_of_5_models",
        "formal_experiments: p12_direct_model_and_gold_audited_2_of_5_models",
    )
    old = (
        "当前修正后的 runner、anchor 审计和发布撤回流程已经落地。正式 conditioned run 只能针对已经恢复并\n"
        "通过新审计的 Direct anchor 启动；缺少完整 anchor 的模型必须先补齐 Direct，不得用聚合分数或旧\n"
        "Model-conditioned 结果代替。最终结果发布仍须通过 [12_final_audit.md](12_final_audit.md)。"
    )
    new = (
        "当前修正后的 runner、anchor 审计和发布流程已经落地。Qwen3-VL-8B-Instruct 与\n"
        "Qwen2.5-VL-7B 的 P1/P2 Direct anchor 及 Model-conditioned 重测均已通过新审计；其余模型\n"
        "仍必须先补齐 Direct，不得用聚合分数或旧 Model-conditioned 结果代替。Gold-conditioned\n"
        "完全不依赖 Direct 预测，本次未因 Direct-anchor 修复而重测。最终结果发布仍须通过\n"
        "[12_final_audit.md](12_final_audit.md)。"
    )
    if old in readme:
        readme = readme.replace(old, new)
    elif new not in readme:
        raise ValueError("Could not update benchmark migration status")
    readme = readme.replace(
        new,
        "当前修正后的 runner、anchor 审计和发布流程已经落地。Qwen3-VL-8B-Instruct 与\n"
        "Qwen2.5-VL-7B 的 P1/P2 Direct、修正后 Model-conditioned 重测及迁移后的 Gold-conditioned\n"
        "结果均已通过当前 release 审计；其余模型必须按同一口径重测，不得用聚合分数或旧\n"
        "Model-conditioned 结果代替。最终结果发布仍须通过\n"
        "[12_final_audit.md](12_final_audit.md)。",
    )
    SPEC_README.write_text(readme, encoding="utf-8", newline="\n")


def main() -> int:
    args = parse_args()
    direct_rows, direct_summaries = discover_audited_direct(
        args.direct_experiment_id
    )
    conditioned_rows, conditioned_summaries = discover_audited_conditioned(
        args.model_conditioned_experiment_id,
        direct_summaries,
        "model_conditioned",
    )
    gold_rows, gold_summaries = discover_audited_conditioned(
        args.gold_conditioned_experiment_id,
        direct_summaries,
        "gold_conditioned",
    )
    paired_rows, paired_summaries = build_paired_direct(
        direct_summaries,
        conditioned_summaries,
    )
    rows = [*direct_rows, *conditioned_rows, *gold_rows, *paired_rows]
    legacy.write_final_csv(rows)
    update_document(direct_summaries, [*conditioned_summaries, *gold_summaries], paired_summaries)
    write_bundle(
        direct_summaries,
        conditioned_summaries,
        gold_summaries,
        args.direct_experiment_id,
        args.model_conditioned_experiment_id,
        args.gold_conditioned_experiment_id,
    )
    update_partition_document(
        direct_summaries,
        conditioned_summaries,
        gold_summaries,
        args.direct_experiment_id,
        args.model_conditioned_experiment_id,
        args.gold_conditioned_experiment_id,
    )
    update_model_status_documents()
    print(f"published_direct_runs={len(direct_summaries)}")
    print(f"published_model_conditioned_runs={len(conditioned_summaries)}")
    print(f"published_gold_conditioned_runs={len(gold_summaries)}")
    print(f"csv_rows={len(rows)}")
    print(f"result_digest={sha256(FINAL_CSV)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
