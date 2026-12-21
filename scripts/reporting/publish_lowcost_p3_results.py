#!/usr/bin/env python3
"""Publish audited low-cost P3 gate and three-condition results."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import yaml

from publish_p3_results import (
    DOWNSTREAM_STAGES,
    FIELDS,
    HIT_OUTCOMES,
    MODES,
    STAGES,
    WRONG_OUTCOMES,
    aggregate_breakdowns,
    metric_row,
    pct,
    update_table_cells,
)


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = "formal-p3-3chain-chatanywhere-lowcost-en-20261111-01"
SELECTION = "436ad3dcc4a6ca28cedc6c93865af6855b73451fda471cb262fb2fe18a166c05"
PROMPT = "2aa07361fa98e68d30d15cdd553dae1f37c25d736c24413a8d62defb82edf518"
DATA = "6b00b069ba541f8c7e24aed6520a02612c641892cd18950f522209377ca90e5c"
COMMIT = "d3c86453f6cfeb11979575227ef29b18128e3855"
MODELS = {
    "gpt_6_1_sol": ("GPT 6.1 sol", "formal-p3-gpt-6-1-sol-en-20261106-01", "p3_000137"),
    "claude_sonnet_5_5": ("Claude Sonnet 5.5", "formal-p3-claude-sonnet-5-5-en-20261106-01", "p3_000210"),
}
DOC = ROOT / "docs/benchmark/09_final_results.md"
CSV = ROOT / "docs/benchmark/tables/final_results.csv"
ROSTER = ROOT / "docs/benchmark/tables/model_roster.csv"
MATRIX = ROOT / "docs/benchmark/tables/experiment_matrix.csv"
MODEL_DOC = ROOT / "docs/benchmark/08_experiments_and_models.md"
PARTITION = ROOT / "docs/benchmark/13_public_holdout_partition.md"
BUNDLE = ROOT / "outputs/results_v1.5"


def obj(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_text(value: dict) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2) + "\n"


def csv_text(fields: list[str], rows: list[dict]) -> str:
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def replace_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise ValueError(f"Expected one occurrence: {old[:100]}")
    return text.replace(old, new, 1)


def replace_line(text: str, prefix: str, replacement: str) -> str:
    updated, count = re.subn(
        rf"^{re.escape(prefix)}.*$", lambda _: replacement, text,
        count=1, flags=re.MULTILINE,
    )
    if count != 1:
        raise ValueError(f"Expected one line: {prefix}")
    return updated


def section(text: str, start: str, end: str) -> str:
    return text[text.index(start):text.index(end, text.index(start) + len(start))]


def checked_sources() -> tuple[dict, dict]:
    root = ROOT / "outputs/experiments" / EXPERIMENT
    experiment = obj(root / "experiment_manifest.json")
    assert experiment["status"] == "completed" and len(experiment["runs"]) == 6
    gates, runs = {}, {}
    for model, (_, gate_exp, manual_id) in MODELS.items():
        gate = ROOT / "outputs/experiments" / gate_exp / "runs" / model / "P3/gate/attempt-01"
        manifest = obj(gate / "run_manifest.json")
        metrics = [obj(path) for path in sorted((gate / "instances").glob("*/gate_metric.json"))]
        assert manifest["status"] == "completed"
        assert manifest["instance_count"] == manifest["completed_instance_count"] == len(metrics) == 154
        assert len({row["p3_instance_id"] for row in metrics}) == 154
        assert manifest["identity"]["selection_digest"] == SELECTION
        assert manifest["identity"]["prompt_bundle_digest"] == PROMPT
        assert manifest["identity"]["data_release_digest"] == DATA
        assert not any(path.read_text(encoding="utf-8").strip()
                       for path in (gate / "instances").glob("*/gate_failures.jsonl")
                       if path.parent.name != manual_id)
        manual = obj(gate / "manual_dispositions" / f"{manual_id}.json")
        assert manual_id in json.dumps(manual) and any(
            row["p3_instance_id"] == manual_id and row["outcome"] == "missed_event"
            for row in metrics
        )
        outcomes = Counter(row["outcome"] for row in metrics)
        assert not outcomes.get("system_failure")
        gates[model] = {"path": gate, "manifest": manifest, "metrics": metrics,
                        "outcomes": outcomes, "hits": sum(outcomes[x] for x in HIT_OUTCOMES),
                        "manual": manual_id}

        for mode in MODES:
            path = root / "runs" / model / "P3" / mode / "attempt-01"
            config = yaml.safe_load((path / "run_config.yaml").read_text(encoding="utf-8"))
            run_manifest, scored, audit = (obj(path / name) for name in
                                           ("run_manifest.json", "metrics.json", "audit_report.json"))
            identity = config["benchmark"]["identity"]
            assert identity == run_manifest["identity"] == scored["identity"]
            assert identity["git_commit"] == COMMIT
            assert identity["selection_digest"] == SELECTION
            assert identity["prompt_bundle_digest"] == PROMPT
            assert identity["data_release_digest"] == DATA
            assert config["selection"]["protocols"] == ["P3"]
            assert config["prompt"]["reasoning_mode"] == mode
            assert config["prompt"]["language"] == "en"
            assert config["model"]["profile_id"] == model
            assert config["run_id"] == run_manifest["run_id"] == scored["run_id"] == audit["run_id"]
            assert run_manifest["status"] == "completed" and audit["status"] == "passed"
            assert not audit.get("errors") and audit.get("error_count", 0) == 0
            assert not lines(path / "failures.jsonl")
            predictions, inputs = lines(path / "predictions.jsonl"), lines(path / "compiled_inputs.jsonl")
            assert len(predictions) == len(inputs) == run_manifest["item_count"]
            assert len(predictions) == {"direct": {"gpt_6_1_sol": 430, "claude_sonnet_5_5": 531},
                                        "model_conditioned": {"gpt_6_1_sol": 321, "claude_sonnet_5_5": 394},
                                        "gold_conditioned": {"gpt_6_1_sol": 321, "claude_sonnet_5_5": 394}}[mode][model]
            assert all(pred["status"] == "completed" and pred["parse_status"] == "ok"
                       and pred["item_id"] == item["item_id"] and
                       pred["input_digest"] == item["audit"]["input_digest"]
                       for pred, item in zip(predictions, inputs))
            for name, expected in audit["artifact_digests"].items():
                assert digest(path / name) == expected, (path, name)
            runs[model, mode] = {"path": path, "config": config, "manifest": run_manifest,
                                 "metrics": scored, "audit": audit}

        paired = [aggregate_breakdowns(runs[model, mode], HIT_OUTCOMES, DOWNSTREAM_STAGES)[0]
                  for mode in MODES]
        assert paired == [paired[0]] * 3 and paired[0] > 0
        assert paired[0] == {"gpt_6_1_sol": 78, "claude_sonnet_5_5": 112}[model]
        direct_ids = {item["qa_id"] for item in lines(runs[model, "direct"]["path"] / "compiled_inputs.jsonl")
                      if item["routing"]["stage"] in DOWNSTREAM_STAGES}
        conditioned_ids = [
            {item["qa_id"] for item in lines(runs[model, mode]["path"] / "compiled_inputs.jsonl")}
            for mode in MODES[1:]
        ]
        assert conditioned_ids[0] == conditioned_ids[1]
        assert conditioned_ids[0] <= direct_ids
        assert direct_ids - conditioned_ids[0] == {"p3_000858__p3_s2_roi_trigger_readiness"}
    return gates, runs


def publication_rows(gates: dict, runs: dict, revisions: dict[str, str]) -> list[dict]:
    rows = []
    for model, gate in gates.items():
        identity = gate["manifest"]["identity"]
        common = {"run_id": gate["manifest"]["run_id"], "model_id": model,
                  "model_revision": revisions[model], "protocol": "P3", "component": "event_gate",
                  "reasoning_mode": "direct", "split": "test-public", "language": "en",
                  "eligible": "true", "status": "completed_validated_manual_miss",
                  "selection_digest": SELECTION, "prompt_digest": identity["prompt_bundle_digest"],
                  "data_digest": identity["data_release_digest"], "code_commit": identity["git_commit"]}
        rows.append(metric_row(common=common, stage="S0", stratum="all", n_items=154,
                               n_answered=154, n_default=0, n_correct=gate["hits"],
                               accuracy=gate["hits"] / 154, metric_name="s0_window_hit_rate"))
        for mode in MODES:
            run = runs[model, mode]
            config = run["config"]
            common = {"run_id": config["run_id"], "model_id": model,
                      "model_revision": config["model"]["requested_version"], "protocol": "P3",
                      "component": "qa", "reasoning_mode": mode, "split": "test-public",
                      "language": "en", "eligible": "true", "status": "completed_audited",
                      "selection_digest": SELECTION, "prompt_digest": config["prompt"]["template_digest"],
                      "data_digest": DATA, "code_commit": run["manifest"]["identity"]["git_commit"]}
            for stage in (STAGES if mode == "direct" else DOWNSTREAM_STAGES):
                n, correct = aggregate_breakdowns(run, HIT_OUTCOMES, (stage,))
                if n:
                    rows.append(metric_row(common=common, stage=stage, stratum="s0_hit",
                                           n_items=n, n_answered=n, n_default=0, n_correct=correct,
                                           accuracy=correct / n, metric_name="item_micro_accuracy"))
            if mode == "direct":
                for stage in STAGES:
                    n, correct = aggregate_breakdowns(run, WRONG_OUTCOMES, (stage,))
                    if n:
                        rows.append(metric_row(common=common, stage=stage, stratum="s0_wrong_trigger",
                                               n_items=n, n_answered=n, n_default=0, n_correct=correct,
                                               accuracy=correct / n,
                                               metric_name="diagnostic_item_micro_accuracy"))
            n, correct = aggregate_breakdowns(run, HIT_OUTCOMES, DOWNSTREAM_STAGES)
            rows.append(metric_row(common=common, stage="ALL", stratum="s0_hit", n_items=n,
                                   n_answered=n, n_default=0, n_correct=correct,
                                   accuracy=correct / n, metric_name="paired_item_micro_accuracy"))
    return rows


def render(gates: dict, runs: dict) -> dict[Path, str]:
    now = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    with ROSTER.open(encoding="utf-8", newline="") as handle:
        roster_reader = csv.DictReader(handle)
        roster_fields, roster = roster_reader.fieldnames, list(roster_reader)
    assert roster_fields
    revisions = {Path(row["config_path"]).stem: row["revision"] for row in roster if row["config_path"]}
    additions = publication_rows(gates, runs, revisions)
    with CSV.open(encoding="utf-8", newline="") as handle:
        csv_reader = csv.DictReader(handle)
        fields, existing = csv_reader.fieldnames, list(csv_reader)
    assert tuple(fields or ()) == FIELDS
    assert not any(row["protocol"] == "P3" and row["model_id"] in MODELS for row in existing)
    final_csv = csv_text(fields, existing + additions)

    doc = DOC.read_text(encoding="utf-8")
    for model, (label, _, _) in MODELS.items():
        gate = gates[model]
        direct = runs[model, "direct"]
        values = [pct(gate["hits"] / 154)]
        for stage in STAGES:
            for outcomes in (HIT_OUTCOMES, WRONG_OUTCOMES):
                n, correct = aggregate_breakdowns(direct, outcomes, (stage,))
                values.append(pct(correct / n if n else None))
        doc = update_table_cells(doc, "## 4. Table 3", "## 5. Table 4", label, 9, values)
        cot = []
        for mode in MODES:
            n, correct = aggregate_breakdowns(runs[model, mode], HIT_OUTCOMES, DOWNSTREAM_STAGES)
            cot.append(pct(correct / n))
        doc = update_table_cells(doc, "## 5. Table 4", "## 6. Table 5", label, 6, cot)
    doc = replace_line(doc, "formal_p3_status:",
                       "formal_p3_status: gate_final_for_11_models_3condition_audited_for_10_models_1_gate_incomplete")
    doc = replace_line(doc, "formal_published_run_count:", "formal_published_run_count: 147")
    doc = replace_line(doc, "formal_audit:",
                       "formal_audit: passed_for_136_audited_runs_and_11_validated_gate_runs")
    doc = replace_line(doc, "generated_at:", f"generated_at: {now}")
    note = section(doc, "<!-- BEGIN GENERATED TEST-PUBLIC RESULT NOTE -->",
                   "<!-- END GENERATED TEST-PUBLIC RESULT NOTE -->")
    note = note.replace("9 个有效 Gate", "11 个有效 Gate").replace("8 个模型的 24 个", "10 个模型的 30 个")
    doc = replace_once(doc, section(doc, "<!-- BEGIN GENERATED TEST-PUBLIC RESULT NOTE -->",
                                    "<!-- END GENERATED TEST-PUBLIC RESULT NOTE -->"), note)
    cot_block = section(doc, "<!-- BEGIN GENERATED P3 COT COMPARISON -->",
                        "<!-- END GENERATED P3 COT COMPARISON -->")
    assert "24 个 chain run" in cot_block
    cot_block = cot_block.replace("24 个 chain run", "30 个 chain run")
    comparisons = []
    for model, (label, _, _) in MODELS.items():
        values = []
        n_items = None
        for mode in MODES:
            n, correct = aggregate_breakdowns(runs[model, mode], HIT_OUTCOMES, DOWNSTREAM_STAGES)
            n_items = n if n_items is None else n_items
            assert n == n_items
            values.append(100 * correct / n)
        comparisons.append(
            f"- {label} P3: Indep. {values[0]:.2f}%, Pred. {values[1]:.2f}%, "
            f"Oracle {values[2]:.2f}%, Pred.-Indep. {values[1]-values[0]:+.2f} pp, "
            f"Oracle-Indep. {values[2]-values[0]:+.2f} pp, n={n_items}."
        )
    cot_block = replace_once(cot_block, "- Pooled item-micro：", "\n".join(comparisons) + "\n- Pooled item-micro：")
    published = existing + additions
    pooled = []
    for mode in MODES:
        selected = [r for r in published if r["protocol"] == "P3" and r["component"] == "qa"
                    and r["reasoning_mode"] == mode and r["stage"] == "ALL" and
                    r["stratum"] == "s0_hit" and r["status"] == "completed_audited"]
        n = sum(int(r["n_items"]) for r in selected)
        correct = sum(int(r["n_correct"]) for r in selected)
        assert len(selected) == 10 and n == 765
        pooled.append((n, correct))
    cot_block = re.sub(r"- Pooled item-micro：[^\n]*", lambda _: (
        f"- Pooled item-micro：Indep. {100*pooled[0][1]/765:.2f}%, "
        f"Pred. {100*pooled[1][1]/765:.2f}%, Oracle {100*pooled[2][1]/765:.2f}%, "
        "n=765/condition."
    ), cot_block, count=1)
    cot_block = cot_block.replace("\n- LLaVA-OneVision", "\n- GPT 6.1 sol 的 p3_000137 与 Claude Sonnet 5.5 的 p3_000210 为用户指定的人工 missed_event；原失败和处置记录保留，非模型自然 miss。\n- LLaVA-OneVision")
    doc = replace_once(doc, section(doc, "<!-- BEGIN GENERATED P3 COT COMPARISON -->",
                                    "<!-- END GENERATED P3 COT COMPARISON -->"), cot_block)

    for row in roster:
        model = Path(row["config_path"]).stem if row["config_path"] else ""
        if model in MODELS:
            assert row["p3"] == "planned"
            row["p3"] = "completed_test_public_3condition"
            row["notes"] = row["notes"].replace("; P3 pending", "")
            row["notes"] += "; P3 Gate and Direct/Model/Gold audited 2026-11-11; one manual gate miss"
    model_doc = MODEL_DOC.read_text(encoding="utf-8")
    for row in roster:
        model = Path(row["config_path"]).stem if row["config_path"] else ""
        if model in MODELS:
            label = MODELS[model][0]
            pattern = re.compile(rf"^\| Commercial \| {re.escape(label)} \|.*$", re.MULTILINE)
            match = pattern.search(model_doc)
            assert match
            parts = match.group(0).split("|")
            assert len(parts) == 9
            parts[5] = " Gate + Direct + Model + Gold audited "
            parts[7] = parts[7].rstrip() + "；P3 Gate 与三链已审计，1 例人工 miss "
            model_doc = model_doc[:match.start()] + "|".join(parts) + model_doc[match.end():]
    detail = (
        "### 3.9 低价组 P3 test-public-en Gate 与三条件结果（2026-11-11）\n\n"
        "GPT 6.1 sol 与 Claude Sonnet 5.5 各完成 154 个 Gate 实例；S0 窗口命中分别为 "
        "25/154 与 37/154。两模型的 Direct、Model-conditioned、Gold-conditioned 共 6 个 "
        "S-chain run 均在各自 S0 命中 cohort 上完成评分并通过审计；正式数值见 "
        "`tables/final_results.csv` 和 `09_final_results.md` 的 Table 3、Table 4。\n\n"
        "GPT p3_000137 与 Claude p3_000210 由用户指定为人工 `missed_event`，原始失败结果、"
        "账本和 `manual_dispositions` 均保留，不作为模型自然 miss。原始无效链预测经定向补测，"
        "`failure_attempts.jsonl` 保留历史；最终 6 个 run 无剩余失败。正式三链实验为 "
        f"`{EXPERIMENT}`，代码身份 `{COMMIT}`。\n\n"
    )
    assert "### 3.9 低价组 P3" not in model_doc
    model_doc = replace_once(model_doc, "## 4. 正式运行矩阵", detail + "## 4. 正式运行矩阵")

    with MATRIX.open(encoding="utf-8", newline="") as handle:
        matrix_reader = csv.DictReader(handle)
        matrix_fields, matrix = matrix_reader.fieldnames, list(matrix_reader)
    assert matrix_fields
    for row in matrix:
        if row["experiment_id"] == "p3_s0":
            row["notes"] = "11 final Gate results; 2 manual misses; MedGemma 1.5 4B incomplete after 1 OOM"
        elif row["experiment_id"] in {"p3_direct", "p3_model", "p3_gold"}:
            row["notes"] = "10 models audited; LLaVA-OneVision no-trigger N/A; MedGemma incomplete"
    partition = PARTITION.read_text(encoding="utf-8")
    partition = partition.replace("P3 已发布 9 个有效 `test-public-en` Gate 结果和 8 个模型的",
                                  "P3 已发布 11 个有效 `test-public-en` Gate 结果和 10 个模型的")
    partition = partition.replace("S-chain（24 run）", "S-chain（30 run）")

    included_path = BUNDLE / "provenance/included_runs.jsonl"
    included = lines(included_path)
    assert len(included) == 115
    existing_ids = {row["run_id"] for row in included}
    for model, gate in gates.items():
        path = gate["path"]
        assert gate["manifest"]["run_id"] not in existing_ids
        included.append({"run_id": gate["manifest"]["run_id"],
                         "experiment_id": MODELS[model][1], "model_id": model,
                         "protocol": "P3", "reasoning_mode": "direct_gate",
                         "result_scope": "formal_test_public_p3_gate",
                         "publication_status": "completed_validated_manual_miss",
                         "selection_digest": SELECTION,
                         "source_commit": gate["manifest"]["identity"]["git_commit"],
                         "source_path": path.relative_to(ROOT).as_posix(),
                         "manual_disposition": f"manual_dispositions/{gate['manual']}.json",
                         "manual_disposition_digest": digest(path / "manual_dispositions" / f"{gate['manual']}.json")})
        for mode in MODES:
            run = runs[model, mode]
            path = run["path"]
            assert run["config"]["run_id"] not in existing_ids
            included.append({"run_id": run["config"]["run_id"],
                             "experiment_id": EXPERIMENT, "model_id": model,
                             "protocol": "P3", "reasoning_mode": mode,
                             "result_scope": "formal_test_public_p3_3condition",
                             "publication_status": "completed_audited",
                             "selection_digest": SELECTION,
                             "source_commit": run["manifest"]["identity"]["git_commit"],
                             "source_path": path.relative_to(ROOT).as_posix(),
                             "audit_report_digest": digest(path / "audit_report.json"),
                             "result_digest": digest(path / "metrics.json"),
                             "prediction_digest": digest(path / "predictions.jsonl")})
    assert len(included) == 123 and len({row["run_id"] for row in included}) == 123
    included_text = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                            for row in included)

    build = obj(BUNDLE / "build_manifest.json")
    assert build["included_run_count"] == 115 and build["published_p3_run_count"] == 33
    build.update(updated_at=now, builder="scripts/reporting/publish_lowcost_p3_results.py",
                 included_run_count=123, published_p3_run_count=41,
                 published_p3_gate_run_count=11, published_p3_chain_run_count=30,
                 published_p3_direct_run_count=10,
                 published_p3_model_conditioned_run_count=10,
                 published_p3_gold_conditioned_run_count=10,
                 p3_gate_experiment_ids=[*build["p3_gate_experiment_ids"],
                                         *(MODELS[m][1] for m in MODELS)],
                 p3_chain_experiment_ids=[build["p3_chain_experiment_id"], EXPERIMENT])
    status = (BUNDLE / "status.md").read_text(encoding="utf-8")
    status = replace_line(status, "Last updated:", f"Last updated: {now}")
    status = status.replace("P3 Gate final for 9 models and three-condition results for 8 models",
                            "P3 Gate final for 11 models and three-condition results for 10 models")
    status = status.replace("- Included runs: 115", "- Included runs: 123")
    status = status.replace("- Published P3 Gate runs: 9", "- Published P3 Gate runs: 11")
    status = status.replace("- Published P3 chain runs: 24 (8 Direct, 8 Model-conditioned, 8 Gold-conditioned)",
                            "- Published P3 chain runs: 30 (10 Direct, 10 Model-conditioned, 10 Gold-conditioned)")
    status += ("\nThe authoritative CSV contains 24 previously published closed P1/P2 runs whose "
               "source artifacts are unavailable in this result bundle; they are not fabricated "
               "in included_runs.jsonl.\n")
    readme = (BUNDLE / "README.md").read_text(encoding="utf-8")
    readme = readme.replace("P3 九个有效 Gate 与八模型三条件 S-chain",
                            "P3 十一个有效 Gate 与十模型三条件 S-chain")
    readme = readme.replace("P3 的 24 个 chain run", "P3 的 30 个 chain run")
    digests = obj(BUNDLE / "provenance/digests.json")
    digests.update(result_digest=hashlib.sha256(final_csv.encode("utf-8")).hexdigest(),
                   generated_at=now)
    table3 = section(doc, "## 4. Table 3", "## 5. Table 4")
    table4 = section(doc, "## 5. Table 4", "## 6. Table 5")
    outputs = {
        CSV: final_csv, DOC: doc, ROSTER: csv_text(roster_fields, roster),
        MATRIX: csv_text(matrix_fields, matrix), MODEL_DOC: model_doc, PARTITION: partition,
        BUNDLE / "tables/table3_direct.md": "# Table 3: Direct Results\n\n" + table3.rstrip() + "\n",
        BUNDLE / "tables/table4_cot.md": "# Table 4: CoT Results\n\n" + table4.rstrip() + "\n",
        included_path: included_text, BUNDLE / "build_manifest.json": json_text(build),
        BUNDLE / "status.md": status, BUNDLE / "README.md": readme,
        BUNDLE / "provenance/digests.json": json_text(digests),
    }
    return outputs


def verify_published() -> None:
    with CSV.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    included = lines(BUNDLE / "provenance/included_runs.jsonl")
    build = obj(BUNDLE / "build_manifest.json")
    expected_by_builder = {
        "scripts/reporting/publish_lowcost_p3_results.py": (123, 41, 147),
        "scripts/reporting/publish_closed_p3_four_models.py": (139, 57, 163),
    }
    assert build["builder"] in expected_by_builder
    included_count, p3_count, published_count = expected_by_builder[build["builder"]]
    assert len(included) == build["included_run_count"] == included_count
    assert sum(row["protocol"] == "P3" for row in included) == build["published_p3_run_count"] == p3_count
    assert obj(BUNDLE / "provenance/digests.json")["result_digest"] == digest(CSV)
    doc = DOC.read_text(encoding="utf-8")
    for model, (label, _, _) in MODELS.items():
        selected = [row for row in rows if row["protocol"] == "P3" and row["model_id"] == model]
        assert sum(row["component"] == "event_gate" for row in selected) == 1
        assert sum(row["stage"] == "ALL" and row["stratum"] == "s0_hit" for row in selected) == 3
        assert all(row["code_commit"] for row in selected)
        assert f"| {label} |" in section(doc, "## 4. Table 3", "## 5. Table 4")
        assert f"| {label} |" in section(doc, "## 5. Table 4", "## 6. Table 5")
    assert f"formal_published_run_count: {published_count}" in doc
    for name, title, start, end in (
        ("table3_direct.md", "# Table 3: Direct Results\n\n", "## 4. Table 3", "## 5. Table 4"),
        ("table4_cot.md", "# Table 4: CoT Results\n\n", "## 5. Table 4", "## 6. Table 5"),
    ):
        assert (BUNDLE / "tables" / name).read_text(encoding="utf-8") == (
            title + section(doc, start, end).rstrip() + "\n"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--verify-published", action="store_true")
    args = parser.parse_args()
    if args.verify_published:
        verify_published()
        print("verified low-cost P3 publication")
        return
    gates, runs = checked_sources()
    outputs = render(gates, runs)
    if args.publish:
        for path, content in outputs.items():
            temporary = path.with_name(path.name + ".lowcost-p3.tmp")
            temporary.write_text(content, encoding="utf-8", newline="\n")
            temporary.replace(path)
        verify_published()
    print(json.dumps({"status": "published" if args.publish else "validated",
                      "gate_runs": len(gates), "chain_runs": len(runs),
                      "files": [str(path.relative_to(ROOT)) for path in outputs]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
