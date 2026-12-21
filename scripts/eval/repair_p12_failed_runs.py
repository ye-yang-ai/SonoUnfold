#!/usr/bin/env python3
"""Prepare and atomically merge targeted repairs for failed formal P1/P2 runs."""

from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from usvqa.eval.config import load_jsonl, load_run_config, write_run_config  # noqa: E402
from usvqa.qa.jsonl import write_jsonl  # noqa: E402
from usvqa.runtime.hashing import sha256_file  # noqa: E402
from usvqa.runtime.schemas import validate_contract  # noqa: E402


EXPERIMENT_ID = "formal-p12-test-public-en-20261101-01"
TARGETS = (
    ("lingshu_32b", "P1", "direct"),
    ("lingshu_32b", "P1", "model_conditioned"),
    ("lingshu_32b", "P1", "gold_conditioned"),
    ("qwen3_vl_30b_a3b_instruct", "P1", "direct"),
    ("qwen3_vl_30b_a3b_instruct", "P1", "model_conditioned"),
    ("qwen3_vl_30b_a3b_instruct", "P1", "gold_conditioned"),
    ("qwen3_vl_30b_a3b_instruct", "P2", "gold_conditioned"),
)


def now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected object: {path}")
    return value


def write_object(path: Path, value: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def atomic_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    tmp = path.with_name(path.name + ".tmp-repair")
    write_jsonl(tmp, rows)
    os.replace(tmp, path)


def target_dir(model: str, protocol: str, mode: str) -> Path:
    return (
        REPO_ROOT / "outputs/experiments" / EXPERIMENT_ID / "runs"
        / model / protocol / mode / "attempt-01"
    )


def repair_dir(run_dir: Path, tag: str, smoke: bool = False) -> Path:
    suffix = f"{tag}-smoke" if smoke else tag
    return run_dir / "repairs" / suffix


def base_items(run_dir: Path, mode: str) -> list[dict[str, Any]]:
    base = run_dir / "compiled_inputs.base.jsonl"
    return load_jsonl(base if mode != "direct" and base.is_file() else run_dir / "compiled_inputs.jsonl")


def failed_ids(run_dir: Path) -> set[str]:
    return {
        str(row["item_id"])
        for row in load_jsonl(run_dir / "predictions.jsonl")
        if row.get("status") != "completed" or row.get("parse_status") != "ok"
    }


def selected_repair_items(
    items: list[dict[str, Any]], failed: set[str], mode: str,
) -> tuple[list[dict[str, Any]], list[str]]:
    if mode == "direct":
        selected = [row for row in items if str(row["item_id"]) in failed]
        chains = sorted({str(row["routing"]["chain_id"]) for row in selected})
        return selected, chains
    affected = {
        str(row["routing"]["chain_id"])
        for row in items if str(row["item_id"]) in failed
    }
    return (
        [row for row in items if str(row["routing"]["chain_id"]) in affected],
        sorted(affected),
    )


def smoke_items(items: list[dict[str, Any]], mode: str) -> list[dict[str, Any]]:
    if mode == "direct":
        return items[:1]
    chain = str(items[0]["routing"]["chain_id"])
    return [row for row in items if str(row["routing"]["chain_id"]) == chain]


def create_run(
    *, run_dir: Path, output: Path, tag: str, items: list[dict[str, Any]],
    failed: set[str], chains: list[str], mode: str, smoke: bool,
) -> None:
    if output.exists():
        manifest = output / "repair_manifest.json"
        if manifest.is_file():
            print(f"exists={output.relative_to(REPO_ROOT)}")
            return
        raise FileExistsError(output)
    output.mkdir(parents=True)
    target_config = load_run_config(REPO_ROOT, run_dir)
    config = copy.deepcopy(target_config)
    suffix = f"__{tag.replace('-', '_')}" + ("_smoke" if smoke else "")
    config["run_id"] = str(target_config["run_id"]) + suffix
    config["output_dir"] = output.relative_to(REPO_ROOT).as_posix()
    runtime_override = None
    if str(config["model"]["profile_id"]) == "lingshu_32b":
        runtime_override = {
            "field": "model.max_gpu_memory_gib",
            "from": config["model"].get("max_gpu_memory_gib"),
            "to": 60,
            "reason": "run one Lingshu instance per visible A100 80GB",
        }
        config["model"]["max_gpu_memory_gib"] = 60
    if isinstance(config.get("cache"), dict):
        config["cache"]["namespace"] = config["run_id"]
    write_run_config(output / "run_config.yaml", config)
    write_jsonl(output / "compiled_inputs.jsonl", items)
    if mode != "direct":
        write_jsonl(output / "compiled_inputs.base.jsonl", items)
    write_object(
        output / "run_manifest.json",
        {
            "schema_version": "uteval.run_manifest.v1",
            "run_id": config["run_id"],
            "status": "prepared",
            "created_at": now(),
            "identity": config["benchmark"]["identity"],
            "protocol": config["selection"]["protocols"][0],
            "reasoning_mode": mode,
            "model_profile": config["model"]["profile_path"],
            "item_count": len(items),
            "repair_for": target_config["run_id"],
        },
    )
    write_object(
        output / "repair_manifest.json",
        {
            "schema_version": "uteval.failed_run_repair.v1",
            "created_at": now(),
            "tag": tag,
            "smoke": smoke,
            "target_run_dir": run_dir.relative_to(REPO_ROOT).as_posix(),
            "target_run_id": target_config["run_id"],
            "model_id": target_config["model"]["profile_id"],
            "protocol": target_config["selection"]["protocols"][0],
            "reasoning_mode": mode,
            "selection_digest": target_config["selection"]["selection_digest"],
            "source_prediction_digest": sha256_file(run_dir / "predictions.jsonl"),
            "failed_item_ids": sorted(failed),
            "affected_chain_ids": chains,
            "replacement_item_ids": [str(row["item_id"]) for row in items],
            "runtime_override": runtime_override,
            "status": "prepared",
        },
    )
    print(
        f"prepared={output.relative_to(REPO_ROOT)} items={len(items)} "
        f"failed={len(failed)} chains={len(chains)}"
    )


def patch_lingshu_p2_supplements(tag: str) -> None:
    for mode in ("direct", "model_conditioned", "gold_conditioned"):
        supplement = target_dir("lingshu_32b", "P2", mode) / "supplement"
        config_path = supplement / "run_config.yaml"
        config = load_run_config(REPO_ROOT, supplement)
        previous = config["model"].get("max_gpu_memory_gib")
        if previous == 60:
            continue
        backup = supplement / f"run_config.pre-{tag}-single-gpu.yaml"
        if not backup.exists():
            shutil.copy2(config_path, backup)
        config["model"]["max_gpu_memory_gib"] = 60
        write_run_config(config_path, config)
        write_object(
            supplement / f"runtime_override.{tag}.json",
            {
                "created_at": now(), "field": "model.max_gpu_memory_gib",
                "from": previous, "to": 60,
                "reason": "run one Lingshu instance per visible A100 80GB",
            },
        )
        print(f"runtime_override={supplement.relative_to(REPO_ROOT)} {previous}->60")


def prepare(tag: str) -> None:
    patch_lingshu_p2_supplements(tag)
    for model, protocol, mode in TARGETS:
        run_dir = target_dir(model, protocol, mode)
        failed = failed_ids(run_dir)
        if not failed:
            raise ValueError(f"Target has no failures: {run_dir}")
        items, chains = selected_repair_items(base_items(run_dir, mode), failed, mode)
        if not items or not failed.issubset({str(row["item_id"]) for row in items}):
            raise ValueError(f"Repair selection does not cover failures: {run_dir}")
        create_run(
            run_dir=run_dir, output=repair_dir(run_dir, tag), tag=tag,
            items=items, failed=failed, chains=chains, mode=mode, smoke=False,
        )
        smoke = smoke_items(items, mode)
        create_run(
            run_dir=run_dir, output=repair_dir(run_dir, tag, smoke=True), tag=tag,
            items=smoke, failed=failed, chains=chains, mode=mode, smoke=True,
        )


def backup_original(run_dir: Path, tag: str) -> Path:
    backup = run_dir / "repair_backups" / tag
    if backup.exists():
        return backup
    backup.mkdir(parents=True)
    for name in (
        "compiled_inputs.jsonl", "predictions.jsonl", "failures.jsonl",
        "metrics.json", "per_item_results.jsonl", "score_report.md",
        "conditioned_context_audit.jsonl",
    ):
        source = run_dir / name
        if source.is_file():
            shutil.copy2(source, backup / name)
    return backup


def finalize_one(run_dir: Path, tag: str) -> None:
    repair = repair_dir(run_dir, tag)
    manifest_path = repair / "repair_manifest.json"
    manifest = read_object(manifest_path)
    if manifest.get("status") == "finalized":
        print(f"already_finalized={run_dir.relative_to(REPO_ROOT)}")
        return
    repair_predictions = load_jsonl(repair / "predictions.jsonl")
    repair_items = load_jsonl(repair / "compiled_inputs.jsonl")
    replacement_ids = set(map(str, manifest["replacement_item_ids"]))
    if len(repair_predictions) != len(replacement_ids) or len(repair_items) != len(replacement_ids):
        raise ValueError(f"Incomplete repair: {repair}")
    if any(row.get("status") != "completed" or row.get("parse_status") != "ok" for row in repair_predictions):
        raise ValueError(f"Repair still contains failures: {repair}")
    if {str(row["item_id"]) for row in repair_predictions} != replacement_ids:
        raise ValueError(f"Repair prediction IDs differ: {repair}")
    if {str(row["item_id"]) for row in repair_items} != replacement_ids:
        raise ValueError(f"Repair item IDs differ: {repair}")

    mode = str(manifest["reasoning_mode"])
    original_base = base_items(run_dir, mode)
    original_items = {str(row["item_id"]): row for row in load_jsonl(run_dir / "compiled_inputs.jsonl")}
    original_predictions = {str(row["item_id"]): row for row in load_jsonl(run_dir / "predictions.jsonl")}
    repair_item_map = {str(row["item_id"]): row for row in repair_items}
    repair_prediction_map = {str(row["item_id"]): row for row in repair_predictions}
    target_run_id = str(manifest["target_run_id"])
    merged_items: list[dict[str, Any]] = []
    merged_predictions: list[dict[str, Any]] = []
    for base in original_base:
        item_id = str(base["item_id"])
        item = repair_item_map.get(item_id, original_items[item_id])
        prediction = copy.deepcopy(repair_prediction_map.get(item_id, original_predictions[item_id]))
        prediction["run_id"] = target_run_id
        if str(item["audit"]["input_digest"]) != str(prediction["input_digest"]):
            raise ValueError(f"Input digest mismatch after repair: {item_id}")
        validate_contract(REPO_ROOT, "eval_item", item)
        validate_contract(REPO_ROOT, "prediction", prediction)
        merged_items.append(item)
        merged_predictions.append(prediction)
    if len(merged_predictions) != len(original_base):
        raise ValueError("Merged repair changed the fixed denominator")
    failures = [
        row for row in merged_predictions
        if row.get("status") != "completed" or row.get("parse_status") != "ok"
    ]
    if failures:
        raise ValueError(f"Merged target still contains {len(failures)} failures: {run_dir}")
    backup = backup_original(run_dir, tag)
    atomic_jsonl(run_dir / "compiled_inputs.jsonl", merged_items)
    atomic_jsonl(run_dir / "predictions.jsonl", merged_predictions)
    atomic_jsonl(run_dir / "failures.jsonl", [])
    manifest.update(
        status="finalized", finalized_at=now(), backup_dir=backup.relative_to(REPO_ROOT).as_posix(),
        repaired_prediction_digest=sha256_file(repair / "predictions.jsonl"),
    )
    write_object(manifest_path, manifest)
    print(
        f"finalized={run_dir.relative_to(REPO_ROOT)} replaced={len(replacement_ids)} "
        f"denominator={len(merged_predictions)}"
    )


def finalize(tag: str) -> None:
    for model, protocol, mode in TARGETS:
        finalize_one(target_dir(model, protocol, mode), tag)


def status(tag: str) -> None:
    for model, protocol, mode in TARGETS:
        run_dir = target_dir(model, protocol, mode)
        repair = repair_dir(run_dir, tag)
        predictions = load_jsonl(repair / "predictions.jsonl") if (repair / "predictions.jsonl").is_file() else []
        failures = sum(row.get("status") != "completed" or row.get("parse_status") != "ok" for row in predictions)
        expected = len(read_object(repair / "repair_manifest.json")["replacement_item_ids"])
        print(f"{model}\t{protocol}\t{mode}\t{len(predictions)}/{expected}\tfailures={failures}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "finalize", "status"))
    parser.add_argument("--tag", default="repair-20261102-01")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    {"prepare": prepare, "finalize": finalize, "status": status}[args.command](args.tag)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
