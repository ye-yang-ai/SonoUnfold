"""Compare paired Chinese and English stateless benchmark runs."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
SCRIPT_ROOT = Path(__file__).resolve().parent
for path in (SRC_ROOT, SCRIPT_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from summarize_stateless_runs import _load_run  # noqa: E402
from usvqa.eval.comparison import exact_mcnemar_p  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zh-run-dir", action="append", type=Path, required=True)
    parser.add_argument("--en-run-dir", action="append", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = _repo_path(args.output_dir)
    if output_dir.exists() and not args.overwrite:
        raise FileExistsError(f"Comparison output directory already exists: {output_dir}")

    zh_runs = _runs_by_model(args.zh_run_dir, expected_language="zh")
    en_runs = _runs_by_model(args.en_run_dir, expected_language="en")
    if set(zh_runs) != set(en_runs):
        raise ValueError(
            "Chinese and English model sets differ: "
            f"zh_only={sorted(set(zh_runs) - set(en_runs))}, "
            f"en_only={sorted(set(en_runs) - set(zh_runs))}"
        )

    comparisons = [
        _compare_pair(zh_runs[model], en_runs[model]) for model in sorted(zh_runs)
    ]
    comparisons.sort(key=lambda row: (-row["en_accuracy"], row["model"]))
    drift_item_ids = comparisons[0]["choice_asset_digest_drift_item_ids"]
    if any(row["choice_asset_digest_drift_item_ids"] != drift_item_ids for row in comparisons):
        raise ValueError("Language-pair asset digest drift differs across model runs")
    total = sum(row["total"] for row in comparisons)
    zh_correct = sum(row["zh_correct"] for row in comparisons)
    en_correct = sum(row["en_correct"] for row in comparisons)
    zh_only = sum(row["zh_only_correct"] for row in comparisons)
    en_only = sum(row["en_only_correct"] for row in comparisons)
    strict_total = sum(row["strict_visual_pair_total"] for row in comparisons)
    strict_zh_correct = sum(row["strict_visual_pair_zh_correct"] for row in comparisons)
    strict_en_correct = sum(row["strict_visual_pair_en_correct"] for row in comparisons)
    strict_zh_only = sum(row["strict_visual_pair_zh_only_correct"] for row in comparisons)
    strict_en_only = sum(row["strict_visual_pair_en_only_correct"] for row in comparisons)
    payload = {
        "schema_version": "1.0",
        "benchmark_version": "1.2",
        "design": {
            "languages": ["zh", "en"],
            "models": len(comparisons),
            "paired_items_per_model": comparisons[0]["total"],
            "pairing_controls": [
                "qa_id and item_id",
                "routing and visibility",
                "ordered media paths, frame indices, and roles",
                "choice permutation",
                "source gold answer",
            ],
            "content_digest_control": {
                "strict_visual_pair_items_per_model": comparisons[0][
                    "strict_visual_pair_total"
                ],
                "regenerated_choice_asset_items_per_model": comparisons[0][
                    "choice_asset_digest_drift_items"
                ],
                "regenerated_choice_asset_item_ids": drift_item_ids,
                "interpretation": (
                    "The complete 108-item comparison is a current English-versus-historical "
                    "Chinese reference. The strict visual sensitivity subset excludes generated "
                    "choice-image items whose PNG content digest changed between builds."
                ),
            },
            "primary_language": "en",
            "reference_language": "zh",
        },
        "aggregate": {
            "paired_predictions": total,
            "zh_correct": zh_correct,
            "en_correct": en_correct,
            "zh_accuracy": zh_correct / total,
            "en_accuracy": en_correct / total,
            "en_minus_zh_accuracy": (en_correct - zh_correct) / total,
            "zh_only_correct": zh_only,
            "en_only_correct": en_only,
            "exact_mcnemar_p_two_sided": exact_mcnemar_p(zh_only, en_only),
            "strict_visual_pair": {
                "paired_predictions": strict_total,
                "zh_correct": strict_zh_correct,
                "en_correct": strict_en_correct,
                "zh_accuracy": strict_zh_correct / strict_total,
                "en_accuracy": strict_en_correct / strict_total,
                "en_minus_zh_accuracy": (strict_en_correct - strict_zh_correct)
                / strict_total,
                "zh_only_correct": strict_zh_only,
                "en_only_correct": strict_en_only,
                "exact_mcnemar_p_two_sided": exact_mcnemar_p(
                    strict_zh_only, strict_en_only
                ),
            },
        },
        "models": comparisons,
    }
    output_dir.mkdir(parents=True, exist_ok=args.overwrite)
    (output_dir / "comparison.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    _write_csv(output_dir / "comparison.csv", comparisons)
    (output_dir / "report.md").write_text(
        _render_markdown(payload), encoding="utf-8"
    )
    print(f"models={len(comparisons)}")
    print(f"paired_items_per_model={comparisons[0]['total']}")
    print(f"paired_predictions={total}")
    print(f"output_dir={output_dir}")
    return 0


def _runs_by_model(paths: list[Path], *, expected_language: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for path in paths:
        run = _load_run(_repo_path(path))
        language = str(run["config"]["prompt"]["language"])
        if language != expected_language:
            raise ValueError(
                f"Expected {expected_language} run, got {language}: {run['run_dir']}"
            )
        model = str(run["config"]["model"]["name"])
        if model in result:
            raise ValueError(f"Duplicate {expected_language} run for model {model}")
        result[model] = run
    return result


def _compare_pair(zh_run: dict[str, Any], en_run: dict[str, Any]) -> dict[str, Any]:
    digest_drift_item_ids = _validate_pair(zh_run, en_run)
    zh_by_id = {entry["item_id"]: entry for entry in zh_run["entries"]}
    en_by_id = {entry["item_id"]: entry for entry in en_run["entries"]}
    paired = [(zh_by_id[item_id], en_by_id[item_id]) for item_id in zh_by_id]
    zh_correct = sum(zh["correct"] for zh, _ in paired)
    en_correct = sum(en["correct"] for _, en in paired)
    zh_only = sum(zh["correct"] and not en["correct"] for zh, en in paired)
    en_only = sum(en["correct"] and not zh["correct"] for zh, en in paired)
    strict_paired = [
        (zh, en) for zh, en in paired if zh["item_id"] not in digest_drift_item_ids
    ]
    strict_zh_correct = sum(zh["correct"] for zh, _ in strict_paired)
    strict_en_correct = sum(en["correct"] for _, en in strict_paired)
    strict_zh_only = sum(
        zh["correct"] and not en["correct"] for zh, en in strict_paired
    )
    strict_en_only = sum(
        en["correct"] and not zh["correct"] for zh, en in strict_paired
    )
    model = str(zh_run["config"]["model"]["name"])
    total = len(paired)
    return {
        "model": model,
        "model_version": zh_run["config"]["model"]["requested_version"],
        "zh_run_id": str(zh_run["config"]["run_id"]),
        "en_run_id": str(en_run["config"]["run_id"]),
        "total": total,
        "zh_correct": zh_correct,
        "en_correct": en_correct,
        "zh_accuracy": zh_correct / total,
        "en_accuracy": en_correct / total,
        "en_minus_zh_accuracy": (en_correct - zh_correct) / total,
        "both_correct": sum(zh["correct"] and en["correct"] for zh, en in paired),
        "zh_only_correct": zh_only,
        "en_only_correct": en_only,
        "both_wrong": sum(not zh["correct"] and not en["correct"] for zh, en in paired),
        "prediction_agreement": sum(
            zh["source_predicted"] == en["source_predicted"] for zh, en in paired
        )
        / total,
        "exact_mcnemar_p_two_sided": exact_mcnemar_p(zh_only, en_only),
        "choice_asset_digest_drift_items": len(digest_drift_item_ids),
        "choice_asset_digest_drift_item_ids": sorted(digest_drift_item_ids),
        "strict_visual_pair_total": len(strict_paired),
        "strict_visual_pair_zh_correct": strict_zh_correct,
        "strict_visual_pair_en_correct": strict_en_correct,
        "strict_visual_pair_zh_accuracy": strict_zh_correct / len(strict_paired),
        "strict_visual_pair_en_accuracy": strict_en_correct / len(strict_paired),
        "strict_visual_pair_en_minus_zh_accuracy": (
            strict_en_correct - strict_zh_correct
        )
        / len(strict_paired),
        "strict_visual_pair_zh_only_correct": strict_zh_only,
        "strict_visual_pair_en_only_correct": strict_en_only,
        "strict_visual_pair_exact_mcnemar_p_two_sided": exact_mcnemar_p(
            strict_zh_only, strict_en_only
        ),
        "by_protocol": _stratified(paired, "protocol"),
        "by_dataset": _stratified(paired, "dataset"),
        "by_stage": _stratified(paired, "stage"),
    }


def _validate_pair(zh_run: dict[str, Any], en_run: dict[str, Any]) -> set[str]:
    zh_config = zh_run["config"]
    en_config = en_run["config"]
    for path in (
        ("benchmark", "version"),
        ("model", "name"),
        ("model", "requested_version"),
        ("prompt", "reasoning_mode"),
        ("input_policy",),
        ("output_policy",),
        ("random_seed",),
    ):
        zh_value = _nested(zh_config, path)
        en_value = _nested(en_config, path)
        if zh_value != en_value:
            raise ValueError(
                f"Run settings differ at {'.'.join(path)} for "
                f"{zh_config['model']['name']}: zh={zh_value!r}, en={en_value!r}"
            )

    zh_items = zh_run["items"]
    en_items = en_run["items"]
    if len(zh_items) != len(en_items):
        raise ValueError(f"Paired run sizes differ for {zh_config['model']['name']}")
    digest_drift_item_ids: set[str] = set()
    for zh_item, en_item in zip(zh_items, en_items, strict=True):
        for key in ("item_id", "qa_id", "routing"):
            if zh_item[key] != en_item[key]:
                raise ValueError(
                    f"Paired inputs differ at {key}: {zh_item['item_id']} / {en_item['item_id']}"
                )
        if zh_item["model_input"]["visibility"] != en_item["model_input"]["visibility"]:
            raise ValueError(f"Visibility differs for {zh_item['item_id']}")
        zh_media = zh_item["model_input"]["media"]
        en_media = en_item["model_input"]["media"]
        if len(zh_media) != len(en_media):
            raise ValueError(f"Media count differs for {zh_item['item_id']}")
        for zh_medium, en_medium in zip(zh_media, en_media, strict=True):
            zh_without_digest = {
                key: value for key, value in zh_medium.items() if key != "content_digest"
            }
            en_without_digest = {
                key: value for key, value in en_medium.items() if key != "content_digest"
            }
            if zh_without_digest != en_without_digest:
                raise ValueError(f"Ordered media metadata differ for {zh_item['item_id']}")
            if zh_medium["content_digest"] != en_medium["content_digest"]:
                if zh_medium["role"] != "choice":
                    raise ValueError(
                        f"Non-choice media content differs for {zh_item['item_id']}"
                    )
                digest_drift_item_ids.add(str(zh_item["item_id"]))
        if (
            zh_item["audit"]["choice_permutation_id"]
            != en_item["audit"]["choice_permutation_id"]
        ):
            raise ValueError(f"Choice permutation differs for {zh_item['item_id']}")

    for zh_entry, en_entry in zip(zh_run["entries"], en_run["entries"], strict=True):
        if zh_entry["item_id"] != en_entry["item_id"]:
            raise ValueError("Entry order differs after loading paired runs")
        if zh_entry["source_gold"] != en_entry["source_gold"]:
            raise ValueError(f"Gold answer differs for {zh_entry['item_id']}")
    return digest_drift_item_ids


def _nested(value: dict[str, Any], path: tuple[str, ...]) -> Any:
    result: Any = value
    for key in path:
        result = result[key]
    return result


def _stratified(
    paired: list[tuple[dict[str, Any], dict[str, Any]]], field: str
) -> dict[str, dict[str, float | int]]:
    grouped: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for pair in paired:
        grouped[str(pair[0][field])].append(pair)
    result = {}
    for key, rows in sorted(grouped.items()):
        total = len(rows)
        zh_correct = sum(zh["correct"] for zh, _ in rows)
        en_correct = sum(en["correct"] for _, en in rows)
        result[key] = {
            "total": total,
            "zh_correct": zh_correct,
            "en_correct": en_correct,
            "zh_accuracy": zh_correct / total,
            "en_accuracy": en_correct / total,
            "en_minus_zh_accuracy": (en_correct - zh_correct) / total,
        }
    return result


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "model",
        "total",
        "zh_correct",
        "en_correct",
        "zh_accuracy",
        "en_accuracy",
        "en_minus_zh_accuracy",
        "both_correct",
        "zh_only_correct",
        "en_only_correct",
        "both_wrong",
        "prediction_agreement",
        "exact_mcnemar_p_two_sided",
        "choice_asset_digest_drift_items",
        "strict_visual_pair_total",
        "strict_visual_pair_zh_correct",
        "strict_visual_pair_en_correct",
        "strict_visual_pair_zh_accuracy",
        "strict_visual_pair_en_accuracy",
        "strict_visual_pair_en_minus_zh_accuracy",
        "strict_visual_pair_zh_only_correct",
        "strict_visual_pair_en_only_correct",
        "strict_visual_pair_exact_mcnemar_p_two_sided",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row[field] for field in fields} for row in rows)


def _render_markdown(payload: dict[str, Any]) -> str:
    aggregate = payload["aggregate"]
    strict = aggregate["strict_visual_pair"]
    digest_control = payload["design"]["content_digest_control"]
    lines = [
        "# Paired Chinese-English P1/P2/P4 Direct comparison",
        "",
        "English is the primary benchmark language; Chinese is a paired diagnostic reference.",
        "All pairs use the same QA identity, ordered media paths, visibility boundary, option permutation, and gold answer.",
        f"The full 108-item comparison includes {digest_control['regenerated_choice_asset_items_per_model']} generated choice-image items whose PNG content digest changed between builds; the strict visual subset excludes them.",
        "",
        "| Model | English | Chinese | En - Zh | Prediction agreement | Zh-only | En-only | McNemar p |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload["models"]:
        lines.append(
            f"| {row['model']} | {row['en_correct']}/{row['total']} ({_pct(row['en_accuracy'])}) | "
            f"{row['zh_correct']}/{row['total']} ({_pct(row['zh_accuracy'])}) | "
            f"{row['en_minus_zh_accuracy'] * 100:+.2f} pp | "
            f"{_pct(row['prediction_agreement'])} | {row['zh_only_correct']} | "
            f"{row['en_only_correct']} | {row['exact_mcnemar_p_two_sided']:.4f} |"
        )
    lines.extend(
        [
            "",
            f"Across all {aggregate['paired_predictions']} model-item pairs, English scored "
            f"{aggregate['en_correct']}/{aggregate['paired_predictions']} "
            f"({_pct(aggregate['en_accuracy'])}) and Chinese scored "
            f"{aggregate['zh_correct']}/{aggregate['paired_predictions']} "
            f"({_pct(aggregate['zh_accuracy'])}); the aggregate difference is "
            f"{aggregate['en_minus_zh_accuracy'] * 100:+.2f} pp. The pooled exact McNemar "
            f"p-value is {aggregate['exact_mcnemar_p_two_sided']:.4f}.",
            "",
            f"On the strict visual subset ({strict['paired_predictions']} model-item pairs; "
            f"{digest_control['strict_visual_pair_items_per_model']} items per model), English scored {strict['en_correct']}/"
            f"{strict['paired_predictions']} ({_pct(strict['en_accuracy'])}) and Chinese "
            f"scored {strict['zh_correct']}/{strict['paired_predictions']} "
            f"({_pct(strict['zh_accuracy'])}); the difference is "
            f"{strict['en_minus_zh_accuracy'] * 100:+.2f} pp and exact McNemar "
            f"p={strict['exact_mcnemar_p_two_sided']:.4f}.",
            "",
            "McNemar p-values are exploratory and uncorrected. The 108 items come from only seven videos, so language differences must not be treated as population-level conclusions.",
            "",
        ]
    )
    return "\n".join(lines)


def _pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def _repo_path(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


if __name__ == "__main__":
    raise SystemExit(main())
