#!/usr/bin/env python3
"""Publish audited low-cost ChatAnywhere P4 runs to authoritative results."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
MODELS = {
    "gpt_6_1_sol": {
        "label": "GPT 6.1 sol",
        "direct": "formal-p4-w1-chatanywhere-lowcost-en-20261104-01",
        "model_conditioned": "formal-p4-model-gpt-6-1-sol-en-20261105-01",
    },
    "claude_sonnet_5_5": {
        "label": "Claude Sonnet 5.5",
        "direct": "formal-p4-w1-claude-sonnet-5-5-en-20261104-01",
        "model_conditioned": "formal-p4-model-claude-sonnet-5-5-en-20261105-01",
    },
}
SELECTION = "436ad3dcc4a6ca28cedc6c93865af6855b73451fda471cb262fb2fe18a166c05"
PROMPT = "2aa07361fa98e68d30d15cdd553dae1f37c25d736c24413a8d62defb82edf518"
CSV_PATH = ROOT / "docs/benchmark/tables/final_results.csv"
DOC_PATH = ROOT / "docs/benchmark/09_final_results.md"
MODEL_DOC_PATH = ROOT / "docs/benchmark/08_experiments_and_models.md"
ROSTER_PATH = ROOT / "docs/benchmark/tables/model_roster.csv"
MATRIX_PATH = ROOT / "docs/benchmark/tables/experiment_matrix.csv"
BUNDLE = ROOT / "outputs/results_v1.5"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_text(value: dict) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2) + "\n"


def replace_line(content: str, prefix: str, replacement: str) -> str:
    updated, count = re.subn(rf"^{re.escape(prefix)}.*$", lambda _: replacement,
                             content, count=1, flags=re.MULTILINE)
    if count != 1:
        raise ValueError(f"Expected one line beginning with {prefix!r}")
    return updated


def run_dir(model: str, mode: str) -> Path:
    return ROOT / "outputs/experiments" / MODELS[model][mode] / "runs" / model / "P4" / mode / "attempt-01"


def checked_run(model: str, mode: str) -> dict:
    path = run_dir(model, mode)
    required = ("run_config.yaml", "run_manifest.json", "compiled_inputs.jsonl",
                "predictions.jsonl", "failures.jsonl", "metrics.json",
                "per_item_results.jsonl", "audit_report.json")
    if not all((path / name).is_file() for name in required):
        raise ValueError(f"Incomplete result run: {path}")
    config = yaml.safe_load((path / "run_config.yaml").read_text(encoding="utf-8"))
    manifest = read_json(path / "run_manifest.json")
    metrics = read_json(path / "metrics.json")
    audit = read_json(path / "audit_report.json")
    identity = config["benchmark"]["identity"]
    assert config["run_id"] == manifest["run_id"] == metrics["run_id"] == audit["run_id"]
    assert config["model"]["profile_id"] == model
    assert config["prompt"]["reasoning_mode"] == mode and config["prompt"]["language"] == "en"
    assert config["selection"]["protocols"] == ["P4"]
    assert config["selection"]["selection_digest"] == identity["selection_digest"] == SELECTION
    assert identity["prompt_bundle_digest"] == PROMPT
    assert config["benchmark"]["release_root"] == "data/releases/uteval_v1.5_test_public"
    assert config["benchmark"]["release_status"] == "final"
    assert identity == manifest["identity"] == metrics["identity"]
    assert identity["git_commit"] == config["code"]["git_commit"]
    assert manifest["status"] == "completed" and audit["status"] == "passed"
    assert metrics["split"] == "test" and metrics["language"] == "en"
    assert not read_jsonl(path / "failures.jsonl")
    for name, expected in audit["artifact_digests"].items():
        assert sha(path / name) == expected, (path, name)
    experiment = read_json(path.parents[4] / "experiment_manifest.json")
    assert experiment["identity"] == identity and experiment["selection_digest"] == SELECTION
    assert any(row["run_id"] == config["run_id"] and row["status"] == "completed"
               and row["path"] == path.relative_to(ROOT).as_posix() for row in experiment["runs"])

    inputs = read_jsonl(path / "compiled_inputs.jsonl")
    predictions = read_jsonl(path / "predictions.jsonl")
    items = read_jsonl(path / "per_item_results.jsonl")
    assert len(inputs) == len(predictions) == len(items) == metrics["overall"]["item_count"]
    assert all(pred["status"] == "completed" and pred["parse_status"] == "ok"
               and pred["item_id"] == item["item_id"]
               and pred["input_digest"] == item["audit"]["input_digest"]
               for pred, item in zip(predictions, inputs))
    assert all(item["status"] == "answered" and item["protocol"] == "P4" for item in items)
    by_stage = defaultdict(list)
    for item in items:
        by_stage[item["stage"]].append(item)
    assert set(by_stage) == ({"W1", "W2", "W3"} if mode == "direct" else {"W2", "W3"})
    for stage, rows in by_stage.items():
        assert len(rows) == metrics["by_stage"][stage]["item_count"]
        assert sum(bool(item["correct"]) for item in rows) == metrics["by_stage"][stage]["correct_count"]
    assert sum(bool(item["correct"]) for item in items) == metrics["overall"]["correct_count"]
    return {"path": path, "config": config, "manifest": manifest,
            "metrics": metrics, "items": items, "by_stage": by_stage}


def collect() -> dict:
    result = {}
    for model in MODELS:
        direct = checked_run(model, "direct")
        conditioned = checked_run(model, "model_conditioned")
        anchor = conditioned["manifest"]["direct_anchor"]
        assert anchor == conditioned["config"]["direct_anchor"]
        assert anchor["run_id"] == direct["config"]["run_id"]
        for key, filename in (("run_config_digest", "run_config.yaml"),
                              ("compiled_inputs_digest", "compiled_inputs.jsonl"),
                              ("predictions_digest", "predictions.jsonl"),
                              ("audit_report_digest", "audit_report.json")):
            assert anchor[key] == sha(direct["path"] / filename), (model, key)
        assert anchor["selection_digest"] == SELECTION and anchor["anchor_stage"] == "W1"
        gate = direct["metrics"]["by_stage"]["W1"]["correct_count"]
        assert len(direct["by_stage"]["W1"]) == 93
        for stage in ("W2", "W3"):
            assert len(direct["by_stage"][stage]) == len(conditioned["by_stage"][stage]) == gate
            assert {item["qa_id"] for item in direct["by_stage"][stage]} == {
                item["qa_id"] for item in conditioned["by_stage"][stage]}
        assert len(read_jsonl(conditioned["path"] / "conditioned_context_audit.jsonl")) == 2 * gate
        result[model] = {"direct": direct, "model_conditioned": conditioned}
    return result


def pct(correct: int, count: int) -> str:
    return f"{100 * correct / count:.2f}%"


def stage_value(run: dict, stage: str) -> tuple[int, int]:
    value = run["metrics"]["by_stage"][stage]
    return value["correct_count"], value["item_count"]


def csv_additions(models: dict, fields: list[str]) -> str:
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=fields, lineterminator="\n")
    for model, runs in models.items():
        for mode, run in runs.items():
            config = run["config"]
            identity = run["manifest"]["identity"]
            for stage in list(run["by_stage"]) + ["ALL"]:
                stage_items = run["items"] if stage == "ALL" else run["by_stage"][stage]
                grouped = defaultdict(list)
                for item in stage_items:
                    grouped[item["dataset_id"]].append(item)
                for dataset, items in [*sorted(grouped.items()), ("ALL", stage_items)]:
                    n = len(items)
                    correct = sum(bool(item["correct"]) for item in items)
                    accuracy = f"{correct / n:.12g}"
                    writer.writerow({
                        "run_id": config["run_id"], "model_id": model,
                        "model_revision": config["model"]["requested_version"],
                        "protocol": "P4", "component": "forecast_chain", "stage": stage,
                        "stratum": "all" if stage == "W1" else "direct_w1_yes",
                        "reasoning_mode": mode, "dataset": dataset, "split": "test-public",
                        "language": "en", "eligible": "true", "status": "completed_audited",
                        "n_items": n, "n_answered": n, "n_default_incorrect": 0,
                        "n_correct": correct, "accuracy": accuracy, "macro_f1": "",
                        "metric_name": "item_micro_accuracy" if dataset == "ALL" else "item_accuracy",
                        "metric_value": accuracy, "selection_digest": SELECTION,
                        "prompt_digest": config["prompt"]["template_digest"],
                        "data_digest": identity["data_release_digest"],
                        "code_commit": identity["git_commit"],
                    })
    return out.getvalue()


def csv_render(path: Path, fields: list[str], rows: list[dict]) -> str:
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def render(models: dict) -> dict[Path, str]:
    now = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    original_csv = CSV_PATH.read_text(encoding="utf-8")
    fields = next(csv.reader([original_csv.splitlines()[0]]))
    existing = list(csv.DictReader(io.StringIO(original_csv)))
    assert not any(row["protocol"] == "P4" and row["model_id"] in MODELS for row in existing)
    new_csv = original_csv.rstrip("\n") + "\n" + csv_additions(models, fields)

    doc = DOC_PATH.read_text(encoding="utf-8")
    assert "formal_p4_status: direct_and_model_audited_for_18_models" in doc
    doc = doc.replace("formal_p4_status: direct_and_model_audited_for_18_models",
                      "formal_p4_status: direct_and_model_audited_for_20_models", 1)
    doc = doc.replace("formal_published_run_count: 78", "formal_published_run_count: 82", 1)
    doc = doc.replace("formal_audit: passed_for_all_78_published_runs",
                      "formal_audit: passed_for_all_82_published_runs", 1)
    doc = replace_line(doc, "generated_at:", f"generated_at: {now}")
    doc = doc.replace("P4 已有 14 个开源模型的 Direct、Model-conditioned 两模式结果，共 28 个 run；",
                      "P4 已有 14 个开源及 6 个闭源模型的 Direct、Model-conditioned 两模式结果，共 40 个 run；", 1)
    section_start = doc.index("## 6. Table 5")
    section_end = doc.index("## 7.", section_start)
    section = doc[section_start:section_end]
    cohort_rows = []
    for model, runs in models.items():
        label = MODELS[model]["label"]
        direct, conditioned = runs["direct"], runs["model_conditioned"]
        values = [stage_value(direct, stage) for stage in ("W1", "W2", "W3")]
        values += [stage_value(conditioned, stage) for stage in ("W2", "W3")]
        section = replace_line(section, f"| {label} |",
                               f"| {label} | " + " | ".join(pct(*v) for v in values) + " |")
        cohort_rows.append(f"| {label} | {values[0][0]}/93 | {pct(*values[0])} |\n")
    marker = "| Model | Direct W1=Yes cohort | Gate rate |\n| --- | ---: | ---: |\n"
    assert marker in section
    section = section.replace(marker, marker + "".join(cohort_rows), 1)
    section = section.replace("14 个开源及 4 个闭源模型、36 个 run",
                              "14 个开源及 6 个闭源模型、40 个 run", 1)
    doc = doc[:section_start] + section + doc[section_end:]
    note = ("两款低价组模型 GPT 6.1 sol 与 Claude Sonnet 5.5 的 P4 Direct 和 Model-conditioned "
            "结果已纳入 Table 5。两模型均在冻结 `test-public-en` selection 上执行，共享各自的 "
            "Direct W1=Yes cohort；失败项补测后四个 run 均零失败且审计通过。四个 run 的 "
            "`git_commit` 分别保留于 `tables/final_results.csv` 和结果包 provenance，"
            "不将不同代码提交合并成一个虚构的 run 身份。\n\n")
    doc = doc.replace("## 2. 数据规模表", note + "## 2. 数据规模表", 1)

    model_doc = MODEL_DOC_PATH.read_text(encoding="utf-8")
    for model, runs in models.items():
        label = MODELS[model]["label"]
        gate = stage_value(runs["direct"], "W1")[0]
        pattern = rf"^\| Commercial \| {re.escape(label)} \|.*$"
        match = re.search(pattern, model_doc, flags=re.MULTILINE)
        assert match, label
        parts = match.group().split("|")
        parts[6] = " Direct + Model audited "
        parts[7] = f" W1 {gate}/93 Yes；W2/W3 双链零失败，补测审计通过 "
        model_doc = model_doc[:match.start()] + "|".join(parts) + model_doc[match.end():]
    details = ["### 3.7 两款低价组模型 P4 完整双链结果（2026-11-05）", "",
               "正式输入为英文 `test-public-en`；两模型各有 93 条 Direct W1。GPT 6.1 sol 的",
               "Direct W1=Yes cohort 为 75/93，Claude Sonnet 5.5 为 53/93。W2/W3 的 Direct",
               "与 Model-conditioned 在各自相同的 QA 集合上配对，四个 run 补测后均零失败且审计通过。",
               "Claude Model-conditioned 的两条 W2 失败恢复后，对应 W3 按更新后的 W2 上下文重测。",
               "逐阶段结果以 `tables/final_results.csv` 为准。", "",
               "本组 Direct 与 Model-conditioned 分别登记在独立实验目录；下列每个 run 保留自己的代码身份：", ""]
    for model, runs in models.items():
        for mode, run in runs.items():
            details.append(f"- {MODELS[model]['label']} {mode}: "
                           f"`{run['config']['run_id']}`，代码 `{run['manifest']['identity']['git_commit']}`。")
    details += ["", "模型条件分支的 Direct 锚点已在下游失败项补测后重新核验，W1 预测逐条未变化；",
                "结果包 provenance 记录每个 run 的路径、代码身份与最终预测摘要。", ""]
    assert "### 3.7 两款低价组模型 P4 完整双链结果" not in model_doc
    model_doc = model_doc.replace("## 4. 正式运行矩阵", "\n".join(details) + "\n## 4. 正式运行矩阵", 1)

    with ROSTER_PATH.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        roster_fields, roster = reader.fieldnames, list(reader)
    assert roster_fields
    for row in roster:
        model = Path(row["config_path"]).stem
        if model in MODELS:
            assert row["p4"] == "smoke_passed"
            row["revision"] = models[model]["direct"]["config"]["model"]["requested_version"]
            row["p4"] = "completed_test_public_corrected"
            row["notes"] = "P4 Direct/Model formal runs audited after targeted retry 2026-11-05; P3 pending"

    with MATRIX_PATH.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        matrix_fields, matrix = reader.fieldnames, list(reader)
    assert matrix_fields
    for row in matrix:
        if row["experiment_id"] in {"p4_direct", "p4_model"}:
            row["notes"] = "20 models audited; Direct W1=Yes shared cohort; low-cost group 2026-11-05"

    included_path = BUNDLE / "provenance/included_runs.jsonl"
    included = included_path.read_text(encoding="utf-8")
    included_rows = read_jsonl(included_path)
    assert len(included_rows) == 78 and not any(row["run_id"] in {
        run["config"]["run_id"] for runs in models.values() for run in runs.values()
    } for row in included_rows)
    for model, runs in models.items():
        for mode, run in runs.items():
            path = run["path"]
            record = {
                "run_id": run["config"]["run_id"],
                "experiment_id": MODELS[model][mode],
                "model_id": model, "protocol": "P4", "reasoning_mode": mode,
                "result_scope": "formal_test_public_lowcost_p4",
                "publication_status": "completed_audited", "selection_digest": SELECTION,
                "source_path": path.relative_to(ROOT).as_posix(),
                "result_path": path.relative_to(ROOT).as_posix(),
                "source_commit": run["manifest"]["identity"]["git_commit"],
                "result_digest": sha(path / "predictions.jsonl"),
                "audit_report_digest": sha(path / "audit_report.json"),
            }
            included += json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"

    build = read_json(BUNDLE / "build_manifest.json")
    assert build["included_run_count"] == 78 and build["published_p4_run_count"] == 36
    build.update(updated_at=now, builder="scripts/reporting/publish_lowcost_p4_results.py",
                 included_run_count=82, published_p4_run_count=40,
                 lowcost_p4_experiment_ids=sorted({MODELS[m][mode] for m in MODELS
                                                  for mode in ("direct", "model_conditioned")}))
    status = (BUNDLE / "status.md").read_text(encoding="utf-8")
    status = status.replace("P4 Direct/Model results available for 18 models",
                            "P4 Direct/Model results available for 20 models", 1)
    status = status.replace("Included Direct runs: 32", "Included Direct runs: 34", 1)
    status = status.replace("Included runs: 78", "Included runs: 82", 1)
    status = status.replace("Published Model-conditioned runs: 32", "Published Model-conditioned runs: 34", 1)
    status = status.replace("Published corrected-CoT P4: 18 models, 36 Direct/Model-conditioned runs;",
                            "Published corrected-CoT P4: 20 models, 40 Direct/Model-conditioned runs;", 1)
    status = replace_line(status, "Last updated:", f"Last updated: {now}")
    digests = read_json(BUNDLE / "provenance/digests.json")
    digests.update(result_digest=hashlib.sha256(new_csv.encode("utf-8")).hexdigest(), generated_at=now)
    return {
        CSV_PATH: new_csv, DOC_PATH: doc, MODEL_DOC_PATH: model_doc,
        ROSTER_PATH: csv_render(ROSTER_PATH, roster_fields, roster),
        MATRIX_PATH: csv_render(MATRIX_PATH, matrix_fields, matrix),
        BUNDLE / "tables/table5_p4_world_model.md": "# Table 5: P4 World Model Results\n\n" + section.rstrip() + "\n",
        included_path: included, BUNDLE / "build_manifest.json": json_text(build),
        BUNDLE / "status.md": status,
        BUNDLE / "provenance/digests.json": json_text(digests),
    }


def verify_published(models: dict) -> None:
    rows = list(csv.DictReader(CSV_PATH.open(encoding="utf-8", newline="")))
    included = read_jsonl(BUNDLE / "provenance/included_runs.jsonl")
    build = read_json(BUNDLE / "build_manifest.json")
    assert len(included) == build["included_run_count"] == 82
    assert sum(row["protocol"] == "P4" for row in included) == build["published_p4_run_count"] == 40
    assert len({row["run_id"] for row in included}) == 82
    assert read_json(BUNDLE / "provenance/digests.json")["result_digest"] == sha(CSV_PATH)
    doc = DOC_PATH.read_text(encoding="utf-8")
    section = doc[doc.index("## 6. Table 5"):doc.index("## 7.", doc.index("## 6. Table 5"))]
    assert (BUNDLE / "tables/table5_p4_world_model.md").read_text(encoding="utf-8") == (
        "# Table 5: P4 World Model Results\n\n" + section.rstrip() + "\n")
    for model, runs in models.items():
        label = MODELS[model]["label"]
        direct, conditioned = runs["direct"], runs["model_conditioned"]
        values = [stage_value(direct, stage) for stage in ("W1", "W2", "W3")]
        values += [stage_value(conditioned, stage) for stage in ("W2", "W3")]
        assert f"| {label} | " + " | ".join(pct(*v) for v in values) + " |" in section
        assert f"| {label} | {values[0][0]}/93 | {pct(*values[0])} |" in section
        for mode, run in runs.items():
            run_id = run["config"]["run_id"]
            entry = [row for row in included if row["run_id"] == run_id]
            assert len(entry) == 1 and entry[0]["result_digest"] == sha(run["path"] / "predictions.jsonl")
            assert entry[0]["source_commit"] == run["manifest"]["identity"]["git_commit"]
            for stage, items in run["by_stage"].items():
                matches = [row for row in rows if row["run_id"] == run_id and row["stage"] == stage
                           and row["reasoning_mode"] == mode and row["dataset"] == "ALL"]
                assert len(matches) == 1 and int(matches[0]["n_items"]) == len(items)
                assert int(matches[0]["n_answered"]) == len(items)
                assert int(matches[0]["n_correct"]) == sum(bool(item["correct"]) for item in items)
                assert matches[0]["code_commit"] == run["manifest"]["identity"]["git_commit"]
            if mode == "model_conditioned":
                assert not any(row["run_id"] == run_id and row["stage"] == "W1" for row in rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--verify-published", action="store_true")
    args = parser.parse_args()
    models = collect()
    if args.verify_published:
        verify_published(models)
        print(json.dumps({"status": "verified", "models": len(models), "runs": 4}))
        return
    outputs = render(models)
    if args.publish:
        for path, content in outputs.items():
            temporary = path.with_name(path.name + ".lowcost-p4.tmp")
            temporary.write_text(content, encoding="utf-8", newline="\n")
            temporary.replace(path)
        verify_published(models)
    print(json.dumps({"status": "published" if args.publish else "validated",
                      "models": len(models), "runs": 4,
                      "files": [str(path.relative_to(ROOT)) for path in outputs]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
