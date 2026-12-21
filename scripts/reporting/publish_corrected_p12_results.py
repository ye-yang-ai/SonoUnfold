#!/usr/bin/env python3
"""Publish audited corrected-CoT P1/P2 runs while preserving published P4."""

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


COMMIT = "7ae3a752acc21eba4bc3d301e24818cdfb55f931"
SELECTION = "436ad3dcc4a6ca28cedc6c93865af6855b73451fda471cb262fb2fe18a166c05"
PROMPT = "2aa07361fa98e68d30d15cdd553dae1f37c25d736c24413a8d62defb82edf518"
MODELS = {
    "glm_4_6v_flash": "GLM-4.6V-Flash",
    "lingshu_32b": "Lingshu-32B",
    "llava_onevision_1_5_8b_instruct": "LLaVA-OneVision-1.5-8B-Instruct",
    "minicpm_v_4_5": "MiniCPM-V 4.5",
    "qwen3_vl_30b_a3b_instruct": "Qwen3-VL-30B-A3B-Instruct",
}
MODES = ("direct", "model_conditioned", "gold_conditioned")
COUNTS = {"P1": {"direct": 921, "model_conditioned": 632, "gold_conditioned": 632},
          "P2": {"direct": 2215, "model_conditioned": 1738, "gold_conditioned": 1738}}
EXPERIMENTS = tuple(f"formal-open-p124-new-cot-test-public-en-20261102-w{i}" for i in range(3))
FIELDS = ("run_id", "model_id", "model_revision", "protocol", "component", "stage", "stratum",
          "reasoning_mode", "dataset", "split", "language", "eligible", "status", "n_items",
          "n_answered", "n_default_incorrect", "n_correct", "accuracy", "macro_f1",
          "metric_name", "metric_value", "selection_digest", "prompt_digest", "data_digest", "code_commit")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_run(path: Path, protocol: str, mode: str) -> dict:
    required = ("run_config.yaml", "run_manifest.json", "compiled_inputs.jsonl", "predictions.jsonl",
                "failures.jsonl", "metrics.json", "per_item_results.jsonl", "audit_report.json")
    assert all((path / name).is_file() for name in required), path
    config = yaml.safe_load((path / "run_config.yaml").read_text(encoding="utf-8"))
    manifest, metrics, audit = (read_json(path / name) for name in
                                ("run_manifest.json", "metrics.json", "audit_report.json"))
    identity = config["benchmark"]["identity"]
    assert manifest["status"] == "completed" and audit["status"] == "passed", path
    assert not audit.get("errors") and audit.get("error_count", 0) == 0, path
    assert config["selection"]["protocols"] == [protocol], path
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
    assert len(items) == COUNTS[protocol][mode] == metrics["overall"]["item_count"], path
    assert len(read_jsonl(path / "predictions.jsonl")) == len(items), path
    assert all(item["protocol"] == protocol for item in items), path
    expected_stages = {"S1", "S2", "S3", "S4"} if protocol == "P1" else {"S1", "S2", "S3", "S4", "S5"}
    if mode != "direct":
        expected_stages.remove("S1")
    by_stage = defaultdict(list)
    for item in items:
        by_stage[item["stage"]].append(item)
    assert set(by_stage) == expected_stages, path
    for stage, stage_items in by_stage.items():
        reported = metrics["by_stage"][stage]
        assert len(stage_items) == reported["item_count"], path
        assert sum(bool(item["correct"]) for item in stage_items) == reported["correct_count"], path
    return {"path": path, "config": config, "manifest": manifest, "metrics": metrics,
            "items": items, "by_stage": by_stage}


def discover(source: Path) -> dict[tuple[str, str, str], dict]:
    runs = {}
    for experiment in EXPERIMENTS:
        for path in sorted((source / "outputs/experiments" / experiment).glob("runs/*/P[12]/*/attempt-01")):
            model, protocol, mode = path.parents[2].name, path.parents[1].name, path.parent.name
            assert model in MODELS and mode in MODES, path
            key = model, protocol, mode
            assert key not in runs, key
            runs[key] = checked_run(path, protocol, mode)
    expected = {(model, protocol, mode) for model in MODELS for protocol in COUNTS for mode in MODES}
    assert set(runs) == expected, (sorted(expected - set(runs)), sorted(set(runs) - expected))
    for model in MODELS:
        for protocol in COUNTS:
            direct = runs[model, protocol, "direct"]
            direct_ids = {item["qa_id"] for item in direct["items"]}
            conditioned_ids = {item["qa_id"] for item in runs[model, protocol, "model_conditioned"]["items"]}
            assert len(conditioned_ids) == COUNTS[protocol]["model_conditioned"]
            assert conditioned_ids <= direct_ids, (model, protocol)
            for mode in ("model_conditioned", "gold_conditioned"):
                run = runs[model, protocol, mode]
                assert {item["qa_id"] for item in run["items"]} == conditioned_ids, (model, protocol, mode)
            conditioned = runs[model, protocol, "model_conditioned"]
            anchor = conditioned["manifest"]["direct_anchor"]
            direct_path = direct["path"]
            assert anchor["run_id"] == direct["config"]["run_id"], (model, protocol)
            assert anchor["anchor_stage"] == ("S1" if protocol == "P1" else "chain_first"), (model, protocol)
            assert anchor["selection_digest"] == SELECTION, (model, protocol)
            for field, file in (("run_config_digest", "run_config.yaml"),
                                ("predictions_digest", "predictions.jsonl"),
                                ("audit_report_digest", "audit_report.json")):
                assert anchor[field] == digest(direct_path / file), (model, protocol, field)
    return runs


def score(items: list[dict]) -> tuple[int, int, int, float]:
    n = len(items)
    correct = sum(bool(item["correct"]) for item in items)
    answered = sum(item["status"] == "answered" for item in items)
    return n, answered, correct, correct / n


def csv_rows(run: dict, protocol: str, mode: str, runs: dict) -> list[dict]:
    config, items = run["config"], run["items"]
    common = dict(run_id=config["run_id"], model_id=config["model"]["profile_id"],
                  model_revision=config["model"]["requested_version"], protocol=protocol,
                  component="qa", reasoning_mode=mode, split="test-public", language="en",
                  eligible="true", status="completed_audited", selection_digest=SELECTION,
                  prompt_digest=config["prompt"]["template_digest"],
                  data_digest=config["benchmark"]["identity"]["data_release_digest"],
                  code_commit=COMMIT)
    rows = []

    def add(stage: str, dataset: str, group: list[dict], stratum: str = "all",
            metric: str = "item_micro_accuracy", macro_f1: str = "") -> None:
        n, answered, correct, accuracy = score(group)
        assert n > 0
        rows.append({**common, "stage": stage, "dataset": dataset, "stratum": stratum,
                     "n_items": n, "n_answered": answered, "n_default_incorrect": n - answered,
                     "n_correct": correct, "accuracy": f"{accuracy:.12g}", "macro_f1": macro_f1,
                     "metric_name": metric, "metric_value": f"{accuracy:.12g}"})

    for stage, stage_items in sorted(run["by_stage"].items()):
        by_dataset = defaultdict(list)
        for item in stage_items:
            by_dataset[item["dataset_id"]].append(item)
        for dataset, group in sorted(by_dataset.items()):
            add(stage, dataset, group, metric="item_accuracy")
        add(stage, "ALL", stage_items)
    add("ALL", "ALL", items, macro_f1=f"{run['metrics']['overall']['macro_f1']:.12g}")
    if mode == "direct":
        # The P2 public selection has three chains rooted at S2, which are excluded
        # from the paired downstream cohort despite their stage label.
        conditioned = runs[config["model"]["profile_id"], protocol, "model_conditioned"]
        paired_ids = {item["qa_id"] for item in conditioned["items"]}
        downstream = [item for item in items if item["qa_id"] in paired_ids]
        add("ALL", "ALL", downstream, stratum="conditioned_downstream",
            metric="paired_item_micro_accuracy")
    return rows


def replace_row(section: str, label: str, cells: list[str]) -> str:
    replacement = f"| {label} | " + " | ".join(cells) + " |"
    result, count = re.subn(rf"^\| {re.escape(label)} \|.*$", lambda _: replacement,
                            section, count=1, flags=re.MULTILINE)
    assert count == 1, label
    return result


def percent(group: list[dict]) -> str:
    return f"{100 * score(group)[3]:.2f}%"


def update_document(root: Path, runs: dict) -> str:
    doc_path = root / "docs/benchmark/09_final_results.md"
    text = doc_path.read_text(encoding="utf-8")
    a, b = text.index("## 4. Table 3"), text.index("## 5. Table 4")
    section3 = text[a:b]
    for model, label in MODELS.items():
        cells = [percent(runs[model, protocol, "direct"]["by_stage"][stage])
                 for protocol, stages in (("P1", ("S1", "S2", "S3", "S4")),
                                          ("P2", ("S1", "S2", "S3", "S4", "S5")))
                 for stage in stages]
        section3 = replace_row(section3, label, cells + ["TBD"] * 12)
    text = text[:a] + section3 + text[b:]
    a, b = text.index("## 5. Table 4"), text.index("## 6. Table 5")
    section4 = text[a:b]
    for model, label in MODELS.items():
        cells = [percent(runs[model, protocol, mode]["items"])
                 for protocol in ("P1", "P2") for mode in MODES]
        if len(cells) != 6:
            raise AssertionError(model)
        for index, protocol in ((0, "P1"), (3, "P2")):
            paired_ids = {item["qa_id"] for item in runs[model, protocol, "model_conditioned"]["items"]}
            cells[index] = percent([item for item in runs[model, protocol, "direct"]["items"]
                                    if item["qa_id"] in paired_ids])
        section4 = replace_row(section4, label, cells + ["TBD"] * 6)
    comparison = []
    for model, label in sorted(MODELS.items(), key=lambda pair: pair[1]):
        for protocol in ("P1", "P2"):
            m = runs[model, protocol, "model_conditioned"]["items"]
            g = runs[model, protocol, "gold_conditioned"]["items"]
            paired_ids = {item["qa_id"] for item in m}
            d = [item for item in runs[model, protocol, "direct"]["items"] if item["qa_id"] in paired_ids]
            da, ma, ga = (100 * score(group)[3] for group in (d, m, g))
            comparison.append(f"- {label} {protocol}: Indep. {da:.2f}%, Pred. {ma:.2f}%, "
                              f"Oracle {ga:.2f}%, Pred.-Indep. {ma-da:+.2f} pp, "
                              f"Oracle-Indep. {ga-da:+.2f} pp, n={len(m)}.")
    marker = "<!-- END GENERATED P12 COT COMPARISON -->"
    assert section4.count(marker) == 1
    for label in MODELS.values():
        section4 = re.sub(rf"^- {re.escape(label)} P[12]:.*\n", "", section4, flags=re.MULTILINE)
    section4 = section4.replace(marker, "\n".join(comparison) + "\n" + marker)
    text = text[:a] + section4 + text[b:]
    now = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    updates = {
        "formal_p1_status: direct_model_and_gold_audited_for_2_models": "formal_p1_status: direct_model_and_gold_audited_for_7_models",
        "formal_p2_status: direct_model_and_gold_audited_for_2_models": "formal_p2_status: direct_model_and_gold_audited_for_7_models",
        "formal_published_run_count: 40": "formal_published_run_count: 70",
        "formal_audit: passed_for_all_40_published_runs": "formal_audit: passed_for_all_70_published_runs",
    }
    for old, new in updates.items():
        assert old in text or new in text, old
        text = text.replace(old, new, 1)
    text = re.sub(r"generated_at: [^\n]+", f"generated_at: {now}", text, count=1)
    note_start = "<!-- BEGIN GENERATED TEST-PUBLIC RESULT NOTE -->"
    note_end = "<!-- END GENERATED TEST-PUBLIC RESULT NOTE -->"
    start, end = text.index(note_start), text.index(note_end) + len(note_end)
    text = text[:start] + (note_start + "\n"
        "修正 CoT 的 `test-public-en` P1/P2 已有 7 个原生视频开源模型的 Direct、"
        "Model-conditioned、Gold-conditioned 三模式结果，共 42 个 run，均零失败且审计通过。"
        "其中此前发布的 Qwen3-VL-8B-Instruct 和 Qwen2.5-VL-7B 结果保留。"
        "Model-conditioned 使用同一 Direct run 的真实链根，三模式在同一组下游 QA ID 上配对。"
        "P4 已有 14 个开源模型的 Direct、Model-conditioned 两模式结果，共 28 个 run；"
        "P4 不设 Gold-conditioned。\n" + note_end) + text[end:]
    doc_path.write_text(text, encoding="utf-8", newline="\n")
    for name, section in (("table3_direct.md", section3), ("table4_cot.md", section4)):
        title = "# Table 3: Direct Results\n\n" if name == "table3_direct.md" else "# Table 4: CoT Results\n\n"
        (root / "outputs/results_v1.5/tables" / name).write_text(title + section.rstrip() + "\n", encoding="utf-8", newline="\n")
    return now


def update_metadata(root: Path, runs: dict, now: str, new_rows: list[dict]) -> None:
    csv_path = root / "docs/benchmark/tables/final_results.csv"
    with csv_path.open(encoding="utf-8", newline="") as handle:
        existing = list(csv.DictReader(handle))
    existing = [row for row in existing if row["protocol"] not in COUNTS or row["model_id"] not in MODELS]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(existing + sorted(new_rows, key=lambda row: tuple(row[key] for key in
                             ("model_id", "protocol", "reasoning_mode", "stage", "dataset"))))
    bundle = root / "outputs/results_v1.5"
    included_path = bundle / "provenance/included_runs.jsonl"
    prior = [row for row in read_jsonl(included_path)
             if row["protocol"] not in COUNTS or row["model_id"] not in MODELS]
    assert len(prior) == 40
    with included_path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in prior:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        for (model, protocol, mode), run in sorted(runs.items()):
            path = run["path"]
            record = dict(run_id=run["config"]["run_id"], experiment_id=path.parents[4].name,
                          model_id=model, protocol=protocol, reasoning_mode=mode,
                          result_scope="formal_test_public_corrected_p12", publication_status="completed_audited",
                          selection_digest=SELECTION,
                          source_path=path.relative_to(args.source_repo).as_posix())
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    manifest_path = bundle / "build_manifest.json"
    manifest = read_json(manifest_path)
    manifest.update(release_status="partial_corrected_p124_results_available", updated_at=now,
                    builder="scripts/reporting/publish_corrected_p12_results.py",
                    included_run_count=70, published_p12_run_count=42,
                    published_model_conditioned_run_count=14,
                    published_gold_conditioned_run_count=14,
                    p12_experiment_ids=list(EXPERIMENTS))
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    digests_path = bundle / "provenance/digests.json"
    digests = read_json(digests_path)
    digests.update(result_digest=digest(csv_path), generated_at=now)
    digests_path.write_text(json.dumps(digests, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    status_path = bundle / "status.md"
    status = status_path.read_text(encoding="utf-8")
    status = status.replace("for 2 models", "for 7 models")
    status = status.replace("Audited Direct models: 2", "Audited Direct models: 7")
    for old, new in (("Included Direct runs: 18", "Included Direct runs: 28"),
                     ("Included runs: 40", "Included runs: 70"),
                     ("Published Model-conditioned runs: 18", "Published Model-conditioned runs: 28"),
                     ("Published Gold-conditioned runs: 4", "Published Gold-conditioned runs: 14")):
        assert old in status or new in status, old
        status = status.replace(old, new, 1)
    status = re.sub(r"Last updated: [^\n]+", f"Last updated: {now}", status, count=1)
    status_path.write_text(status, encoding="utf-8", newline="\n")


def update_scope_documents(root: Path, now: str) -> None:
    matrix_path = root / "docs/benchmark/tables/experiment_matrix.csv"
    with matrix_path.open(encoding="utf-8", newline="") as handle:
        matrix = list(csv.DictReader(handle))
    fields = list(matrix[0])
    for row in matrix:
        if row["experiment_id"] in {f"p{p}_{mode}" for p in (1, 2)
                                    for mode in ("direct", "model", "gold")}:
            row["status"] = "completed_published_corrected_test_public"
            row["notes"] = "7 native-video models, Direct/Model/Gold audited"
            if row["protocol"] == "P2":
                row["notes"] += "; 3 S2-root chains"
    with matrix_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(matrix)

    roster_path = root / "docs/benchmark/tables/model_roster.csv"
    with roster_path.open(encoding="utf-8", newline="") as handle:
        roster = list(csv.DictReader(handle))
    fields = list(roster[0])
    for row in roster:
        if Path(row["config_path"]).stem in MODELS:
            row["p1"] = row["p2"] = "completed_test_public_corrected"
            notes = re.sub(r"(?:P1/P2|P1|P2) [^;]*;? ?", "", row["notes"])
            row["notes"] = notes.rstrip("; ") + "; P1/P2 Direct/Model/Gold audited 2026-11-03"
    with roster_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(roster)

    model_path = root / "docs/benchmark/08_experiments_and_models.md"
    model_doc = model_path.read_text(encoding="utf-8")
    for label in MODELS.values():
        pattern = rf"^(\| (?:Open-source|Medical) \| {re.escape(label)} \|.*)$"
        match = re.search(pattern, model_doc, re.MULTILINE)
        assert match, label
        parts = match.group(1).split("|")
        parts[3] = parts[4] = " Direct + Model + Gold audited "
        parts[7] = " P1/P2 三模式均通过修正口径审计；P4 两模式完成并审计 "
        model_doc = model_doc[:match.start()] + "|".join(parts) + model_doc[match.end():]
    model_path.write_text(model_doc, encoding="utf-8", newline="\n")

    partition_path = root / "docs/benchmark/13_public_holdout_partition.md"
    partition = partition_path.read_text(encoding="utf-8")
    start_marker = "<!-- BEGIN GENERATED TEST-PUBLIC FORMAL RESULTS -->"
    end_marker = "<!-- END GENERATED TEST-PUBLIC FORMAL RESULTS -->"
    start, end = partition.index(start_marker), partition.index(end_marker) + len(end_marker)
    partition = partition[:start] + (start_marker + "\n## 7. 当前可发布的正式 test-public 结果\n\n"
        "P1/P2 已发布 7 个开源模型的 Direct、Model-conditioned 和 Gold-conditioned 三模式结果，"
        "共 42 个 run；P4 已发布 14 个开源模型的 Direct 与 Model-conditioned，共 28 个 run。"
        "全部使用冻结的公开 selection，并通过修正 CoT 合同审计。P1/P2 三模式在相同下游 QA ID "
        "上配对，Model-conditioned 绑定同一次 Direct 的真实链根；P4 的 W2/W3 使用同一次 Direct "
        "W1=Yes cohort，且不设 Gold-conditioned。旧 run 保留在 excluded provenance，不进入发布数字。\n"
        + end_marker) + partition[end:]
    partition_path.write_text(partition, encoding="utf-8", newline="\n")

    readme_path = root / "outputs/results_v1.5/README.md"
    readme_path.write_text(
        "# Benchmark v1.5 test-public 结果发布目录\n\n"
        "已发布七个原生视频开源模型的 P1/P2 Direct、Model-conditioned、Gold-conditioned 三模式"
        "（42 run），以及十四个开源模型的 P4 Direct、Model-conditioned（28 run）。"
        "所有结果来自修正 CoT 合同，失败数和审计错误数均为零。P4 不设 Gold-conditioned；"
        "P3 仍待完成。旧 run 保留在 provenance/excluded_runs.jsonl 中，不进入发布表。\n",
        encoding="utf-8", newline="\n")
    progress_path = root / "outputs/results_v1.5/进度/实验进度_2026-11-02.md"
    progress_path.write_text(
        f"# Benchmark v1.5 test-public 实验进度\n\n快照时间：{now}\n\n"
        "- P1/P2：七模型三模式，42 run，全部通过审计；\n"
        "- P4：十四模型两模式，28 run，全部通过审计；\n"
        "- P3：待完成；\n"
        "- 权威长表：`docs/benchmark/tables/final_results.csv`。\n",
        encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-repo", type=Path, required=True)
    args = parser.parse_args()
    args.source_repo = args.source_repo.resolve()
    root = Path(__file__).resolve().parents[2]
    runs = discover(args.source_repo)
    new_rows = [row for (model, protocol, mode), run in runs.items()
                for row in csv_rows(run, protocol, mode, runs)]
    now = update_document(root, runs)
    update_metadata(root, runs, now, new_rows)
    update_scope_documents(root, now)
    print(f"published_p12_new_runs={len(runs)} total_runs=70 csv_new_rows={len(new_rows)}")
