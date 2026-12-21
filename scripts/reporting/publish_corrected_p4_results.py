#!/usr/bin/env python3
"""Publish audited corrected-CoT P4 runs without changing P1/P2 results."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = tuple(f"formal-open-p124-new-cot-test-public-en-20261102-w{i}" for i in range(3))
COMMIT = "7ae3a752acc21eba4bc3d301e24818cdfb55f931"
SELECTION = "436ad3dcc4a6ca28cedc6c93865af6855b73451fda471cb262fb2fe18a166c05"
PROMPT = "2aa07361fa98e68d30d15cdd553dae1f37c25d736c24413a8d62defb82edf518"
DOC = ROOT / "docs/benchmark/09_final_results.md"
CSV = ROOT / "docs/benchmark/tables/final_results.csv"
BUNDLE = ROOT / "outputs/results_v1.5"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_run(path: Path, mode: str) -> dict:
    required = ("run_config.yaml", "run_manifest.json", "compiled_inputs.jsonl", "predictions.jsonl",
                "failures.jsonl", "metrics.json", "per_item_results.jsonl", "audit_report.json")
    assert all((path / name).is_file() for name in required), path
    config = yaml.safe_load((path / "run_config.yaml").read_text(encoding="utf-8"))
    manifest = read_json(path / "run_manifest.json")
    metrics = read_json(path / "metrics.json")
    audit = read_json(path / "audit_report.json")
    identity = config["benchmark"]["identity"]
    assert manifest["status"] == "completed" and audit["status"] == "passed", path
    assert audit.get("error_count", 0) == 0 and not audit.get("errors"), path
    assert config["selection"]["protocols"] == ["P4"], path
    assert config["prompt"]["reasoning_mode"] == mode, path
    assert config["prompt"]["language"] == metrics["language"] == "en", path
    assert metrics["split"] == "test", path
    assert config["benchmark"]["release_root"] == "data/releases/uteval_v1.5_test_public", path
    assert "public.release.selection.json" in config["selection"]["selection_manifest"], path
    assert identity == manifest["identity"] == metrics["identity"], path
    assert identity["git_commit"] == config["code"]["git_commit"] == COMMIT, path
    assert identity["selection_digest"] == config["selection"]["selection_digest"] == SELECTION, path
    assert identity["prompt_bundle_digest"] == PROMPT, path
    for name, expected in audit["artifact_digests"].items():
        assert digest(path / name) == expected, (path, name)
    assert not read_jsonl(path / "failures.jsonl"), path
    items = read_jsonl(path / "per_item_results.jsonl")
    by_stage = defaultdict(list)
    for item in items:
        assert item["protocol"] == "P4" and item["status"] == "answered", path
        by_stage[item["stage"]].append(item)
    expected_stages = {"W1", "W2", "W3"} if mode == "direct" else {"W2", "W3"}
    assert set(by_stage) == expected_stages, path
    for stage, stage_items in by_stage.items():
        reported = metrics["by_stage"][stage]
        assert len(stage_items) == reported["item_count"], path
        assert sum(bool(item["correct"]) for item in stage_items) == reported["correct_count"], path
    assert len(items) == metrics["overall"]["item_count"], path
    assert len(read_jsonl(path / "predictions.jsonl")) == len(items), path
    return {"path": path, "config": config, "manifest": manifest, "metrics": metrics,
            "items": items, "by_stage": by_stage}


def discover(source: Path) -> dict[str, dict[str, dict]]:
    models = defaultdict(dict)
    for experiment in EXPERIMENTS:
        for path in sorted((source / "outputs/experiments" / experiment).glob("runs/*/P4/*/attempt-01")):
            mode = path.parent.name
            assert mode in {"direct", "model_conditioned"}, path
            model = path.parents[2].name
            assert mode not in models[model], (model, mode)
            models[model][mode] = checked_run(path, mode)
    assert len(models) == 14 and all(set(runs) == {"direct", "model_conditioned"} for runs in models.values())
    for model, runs in models.items():
        direct, conditioned = runs["direct"], runs["model_conditioned"]
        anchor = conditioned["manifest"]["direct_anchor"]
        assert anchor["run_id"] == direct["config"]["run_id"], model
        assert anchor["audit_report_digest"] == digest(direct["path"] / "audit_report.json"), model
        assert anchor["selection_digest"] == SELECTION and anchor["anchor_stage"] == "W1", model
        assert anchor["run_config_digest"] == digest(direct["path"] / "run_config.yaml"), model
        assert anchor["predictions_digest"] == digest(direct["path"] / "predictions.jsonl"), model
        assert len(direct["by_stage"]["W1"]) == 93, model
        gate = sum(bool(item["correct"]) for item in direct["by_stage"]["W1"])
        for stage in ("W2", "W3"):
            assert len(direct["by_stage"][stage]) == len(conditioned["by_stage"][stage]) == gate, model
            assert {item["qa_id"] for item in direct["by_stage"][stage]} == {
                item["qa_id"] for item in conditioned["by_stage"][stage]}, model
    return models


def percent(correct: int, count: int) -> str:
    return f"{100 * correct / count:.2f}%"


def stage_cell(run: dict, stage: str) -> str:
    value = run["metrics"]["by_stage"][stage]
    return percent(value["correct_count"], value["item_count"])


def add_csv_rows(models: dict) -> None:
    lines = CSV.read_text(encoding="utf-8").splitlines()
    fields = next(csv.reader([lines[0]]))
    protocol_index = fields.index("protocol")
    retained = [lines[0]] + [line for line in lines[1:]
                             if next(csv.reader([line]))[protocol_index] != "P4"]
    rows = []
    for model, runs in sorted(models.items()):
        for mode in ("direct", "model_conditioned"):
            run = runs[mode]
            config = run["config"]
            identity = config["benchmark"]["identity"]
            grouped = defaultdict(list)
            for item in run["items"]:
                grouped[(item["stage"], item["dataset_id"])].append(item)
            all_items = run["items"]
            for stage in sorted(run["by_stage"]):
                datasets = sorted(dataset for candidate, dataset in grouped if candidate == stage)
                groups = [(dataset, grouped[(stage, dataset)]) for dataset in datasets]
                groups.append(("ALL", run["by_stage"][stage]))
                for dataset, items in groups:
                    rows.append(make_row(config, identity, stage, dataset, mode, items,
                                         "item_micro_accuracy" if dataset == "ALL" else "item_accuracy"))
            rows.append(make_row(config, identity, "ALL", "ALL", mode, all_items, "item_micro_accuracy"))
    CSV.write_text("\n".join(retained) + "\n", encoding="utf-8", newline="\n")
    with CSV.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writerows(rows)


def make_row(config: dict, identity: dict, stage: str, dataset: str,
             mode: str, items: list[dict], metric_name: str) -> dict:
    n = len(items)
    correct = sum(bool(item["correct"]) for item in items)
    accuracy = f"{correct / n:.12g}"
    return {"run_id": config["run_id"], "model_id": config["model"]["profile_id"],
            "model_revision": config["model"]["requested_version"], "protocol": "P4",
            "component": "forecast_chain", "stage": stage,
            "stratum": "all" if stage == "W1" else "direct_w1_yes",
            "reasoning_mode": mode, "dataset": dataset, "split": "test-public",
            "language": "en", "eligible": "true", "status": "completed_audited",
            "n_items": n, "n_answered": n, "n_default_incorrect": 0, "n_correct": correct,
            "accuracy": accuracy, "macro_f1": "", "metric_name": metric_name,
            "metric_value": accuracy, "selection_digest": SELECTION,
            "prompt_digest": config["prompt"]["template_digest"],
            "data_digest": identity["data_release_digest"], "code_commit": COMMIT}


def publish(models: dict) -> None:
    now = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    doc = DOC.read_text(encoding="utf-8")
    start, end = doc.index("## 6. Table 5"), doc.index("## 7.", doc.index("## 6. Table 5"))
    section = doc[start:end]
    labels = __import__("update_test_public_results").DOC_LABELS
    cohorts = []
    for model, runs in sorted(models.items()):
        direct, conditioned = runs["direct"], runs["model_conditioned"]
        label = labels[model]
        cells = [stage_cell(direct, stage) for stage in ("W1", "W2", "W3")]
        cells += [stage_cell(conditioned, stage) for stage in ("W2", "W3")]
        line = f"| {label} | " + " | ".join(cells) + " |"
        section, count = re.subn(rf"^\| {re.escape(label)} \|.*$", lambda _: line, section,
                                 count=1, flags=re.MULTILINE)
        assert count == 1, label
        gate = len(direct["by_stage"]["W2"])
        cohorts.append((label, gate))
    cohort_table = "\n".join(["| Model | Direct W1=Yes cohort | Gate rate |",
                               "| --- | ---: | ---: |",
                               *(f"| {name} | {n}/93 | {percent(n, 93)} |" for name, n in cohorts)])
    marker = "Table 5 沿用 Table 4 的论文展示名称"
    assert marker in section
    if "本次修正 CoT 的 `test-public-en` P4 正式重测" in section:
        a = section.index("本次修正 CoT 的 `test-public-en` P4 正式重测")
        b = section.index(marker, a)
        section = section[:a] + section[b:]
    section = section.replace(marker,
        "本次修正 CoT 的 `test-public-en` P4 正式重测共 14 个开源模型、28 个 run；全部零失败且审计通过。\n"
        "下表给出共享 Direct W1 门控的实际通过人数与比例；W2/W3 的 Direct 和 Model-conditioned\n"
        "均使用同一个模型对应的 cohort。\n\n" + cohort_table + "\n\n" + marker, 1)
    doc = doc[:start] + section + doc[end:]
    doc = doc.replace("formal_p4_status: direct_w1_migration_and_conditioned_retest_pending",
                      "formal_p4_status: direct_and_model_audited_for_14_models", 1)
    doc = doc.replace("formal_published_run_count: 12", "formal_published_run_count: 40", 1)
    doc = doc.replace("result_status: partial_corrected_p12_results_available",
                      "result_status: partial_corrected_p124_results_available", 1)
    doc = doc.replace("formal_audit: passed_for_listed_direct_model_and_gold_runs",
                      "formal_audit: passed_for_all_40_published_runs", 1)
    doc = doc.replace("P4 下游仍等待共享 W1 cohort 重测。",
                      "P4 的 14 个开源模型已在共享 Direct W1=Yes cohort 上重测并审计通过。", 1)
    doc = re.sub(r"generated_at: [^\n]+", f"generated_at: {now}", doc, count=1)
    DOC.write_text(doc, encoding="utf-8", newline="\n")
    (BUNDLE / "tables/table5_p4_world_model.md").write_text(
        "# Table 5: P4 World Model Results\n\n" + section.rstrip() + "\n", encoding="utf-8", newline="\n")
    included_path = BUNDLE / "provenance/included_runs.jsonl"
    prior = [line for line in included_path.read_text(encoding="utf-8").splitlines()
             if json.loads(line)["protocol"] != "P4"]
    included_path.write_text("\n".join(prior) + "\n", encoding="utf-8", newline="\n")
    with included_path.open("a", encoding="utf-8", newline="\n") as handle:
        for model, runs in sorted(models.items()):
            for mode, run in sorted(runs.items()):
                path = run["path"]
                record = {"run_id": run["config"]["run_id"], "experiment_id": path.parents[4].name,
                          "model_id": model, "protocol": "P4", "reasoning_mode": mode,
                          "result_scope": "formal_test_public_corrected_p4",
                          "publication_status": "completed_audited", "selection_digest": SELECTION,
                          "source_path": path.relative_to(Path(args.source_repo)).as_posix()}
                handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    manifest_path = BUNDLE / "build_manifest.json"
    manifest = read_json(manifest_path)
    manifest.update(release_status="partial_corrected_p124_results_available",
                    updated_at=now, builder="scripts/reporting/publish_corrected_p4_results.py",
                    included_run_count=40, published_p4_run_count=28,
                    p4_experiment_ids=list(EXPERIMENTS))
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    digest_path = BUNDLE / "provenance/digests.json"
    digests = read_json(digest_path)
    digests.update(status="partial_corrected_p124_results_available", result_digest=digest(CSV),
                   generated_at=now)
    digest_path.write_text(json.dumps(digests, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    status_path = BUNDLE / "status.md"
    status = status_path.read_text(encoding="utf-8")
    status = re.sub(r"Last updated: .*", f"Last updated: {now}", status, count=1)
    status = status.replace("- Included runs: 12", "- Included runs: 40")
    status = status.replace("- Included Direct runs: 4", "- Included Direct runs: 18")
    status = status.replace("- Published Model-conditioned runs: 4", "- Published Model-conditioned runs: 18")
    status = re.sub(r"\n- Published corrected-CoT P4:.*\n", "\n", status)
    status = status.rstrip() + "\n- Published corrected-CoT P4: 14 models, 28 Direct/Model-conditioned runs; all audited, 0 failures.\n"
    status_path.write_text(status, encoding="utf-8", newline="\n")
    update_status_tables(models)


def update_status_tables(models: dict) -> None:
    matrix_path = ROOT / "docs/benchmark/tables/experiment_matrix.csv"
    with matrix_path.open(encoding="utf-8", newline="") as handle:
        matrix = list(csv.DictReader(handle))
        fields = list(matrix[0])
    for row in matrix:
        if row["experiment_id"] in {"p4_direct", "p4_model"}:
            row["status"] = "completed_published_corrected_test_public"
            row["notes"] = "14 models audited; Direct W1=Yes shared cohort; 2026-11-03"
    with matrix_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(matrix)
    roster_path = ROOT / "docs/benchmark/tables/model_roster.csv"
    with roster_path.open(encoding="utf-8", newline="") as handle:
        roster = list(csv.DictReader(handle))
        fields = list(roster[0])
    for row in roster:
        if Path(row["config_path"]).stem in models:
            row["p4"] = "completed_test_public_corrected"
            notes = re.sub(r"(?:; )?P4 [^;]*", "", row["notes"]).rstrip("; ")
            row["notes"] = notes + "; P4 Direct/Model audited 2026-11-03"
    with roster_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(roster)
    model_path = ROOT / "docs/benchmark/08_experiments_and_models.md"
    model_doc = model_path.read_text(encoding="utf-8")
    labels = __import__("update_test_public_results").DOC_LABELS
    for model in models:
        label = labels[model]
        pattern = rf"^(\| (?:Open-source|Medical) \| {re.escape(label)} \|.*)$"
        match = re.search(pattern, model_doc, re.MULTILINE)
        assert match, label
        parts = match.group(1).split("|")
        assert parts[6].strip() in {"correction pending", "Direct + Model audited"}, label
        parts[6] = " Direct + Model audited "
        parts[7] = " " + re.sub(r"P4 [^；|]*", "P4 两模式完成并审计", parts[7].strip()) + " "
        model_doc = model_doc[:match.start()] + "|".join(parts) + model_doc[match.end():]
    model_path.write_text(model_doc, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-repo", type=Path, required=True)
    args = parser.parse_args()
    models = discover(args.source_repo.resolve())
    add_csv_rows(models)
    publish(models)
    print(f"published_p4_models={len(models)} runs={sum(map(len, models.values()))}")
