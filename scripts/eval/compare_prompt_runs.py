"""Compare two completed stateless runs item by item."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from usvqa.eval.config import load_jsonl, load_run_config  # noqa: E402
from usvqa.eval.aggregation import aggregate_entries  # noqa: E402
from usvqa.runtime.benchmark_loader import BenchmarkLoader  # noqa: E402
from usvqa.runtime.permutation import build_choice_permutation  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-run", type=Path, required=True)
    parser.add_argument("--new-run", type=Path, required=True)
    parser.add_argument(
        "--source-root",
        type=Path,
        default=REPO_ROOT,
        help="Repository-like root containing the evaluator source snapshot.",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Omit the per-item changed-prediction listing.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    old_dir = _repo_path(args.old_run)
    new_dir = _repo_path(args.new_run)
    old_config = load_run_config(REPO_ROOT, old_dir)
    new_config = load_run_config(REPO_ROOT, new_dir)
    if {
        key: old_config["benchmark"][key]
        for key in ("name", "version")
    } != {
        key: new_config["benchmark"][key]
        for key in ("name", "version")
    }:
        raise ValueError("Runs use different benchmark name/version")
    old_selection = dict(old_config["selection"])
    new_selection = dict(new_config["selection"])
    old_selection.pop("pilot_manifest", None)
    new_selection.pop("pilot_manifest", None)
    if old_selection != new_selection:
        raise ValueError("Runs use different selections")
    if old_config["benchmark"].get("qa_source_digest") != new_config["benchmark"].get("qa_source_digest"):
        print("warning=qa_source_digest differs; scoring uses the current evaluator source")
    old_items = load_jsonl(old_dir / "compiled_inputs.jsonl")
    new_items = load_jsonl(new_dir / "compiled_inputs.jsonl")
    old_predictions = {
        str(row["item_id"]): row for row in load_jsonl(old_dir / "predictions.jsonl")
    }
    new_predictions = {
        str(row["item_id"]): row for row in load_jsonl(new_dir / "predictions.jsonl")
    }
    old_by_id = {str(row["item_id"]): row for row in old_items}
    new_by_id = {str(row["item_id"]): row for row in new_items}
    if set(old_by_id) != set(new_by_id):
        raise ValueError("Runs do not contain the same item IDs")

    source_root = args.source_root.resolve()
    loader = BenchmarkLoader(
        source_root,
        str(old_config["benchmark"]["version"]),
        str(old_config["prompt"]["language"]),
    )
    if loader.qa_source_digest() != old_config["benchmark"].get("qa_source_digest"):
        raise ValueError("Evaluator source snapshot does not match the old run digest")
    sources = loader.records_by_qa_id(old_config["selection"]["datasets"])
    rows: list[dict[str, object]] = []
    for item_id, old_item in old_by_id.items():
        new_item = new_by_id[item_id]
        if old_item["qa_id"] != new_item["qa_id"]:
            raise ValueError(f"QA mismatch for {item_id}")
        source = sources[str(old_item["qa_id"])]
        policy = old_config["input_policy"]["choice_permutation"]
        permutation = build_choice_permutation(
            source.data,
            benchmark_version=str(old_config["benchmark"]["version"]),
            enabled=bool(policy["enabled"]),
            algorithm=str(policy["algorithm"]),
            version=str(policy["version"]),
            global_seed=str(policy["global_seed"]),
        )
        gold = permutation.displayed_answer(str(source.data["answer"]))
        old_pred = _prediction(old_predictions.get(item_id))
        new_pred = _prediction(new_predictions.get(item_id))
        old_correct = old_pred == gold
        new_correct = new_pred == gold
        rows.append(
            {
                "item_id": item_id,
                "qa_id": str(old_item["qa_id"]),
                "dataset": str(old_item["routing"]["dataset"]),
                "protocol": str(old_item["routing"]["protocol"]),
                "stage": str(old_item["routing"]["stage"]),
                "template_id": str(source.data["template_id"]),
                "question": str(old_item["model_input"]["question"]),
                "choices": dict(old_item["model_input"]["choices"]),
                "gold": gold,
                "old": old_pred,
                "new": new_pred,
                "old_correct": old_correct,
                "new_correct": new_correct,
            }
        )

    print(f"old_run={old_config['run_id']}")
    print(f"new_run={new_config['run_id']}")
    print(f"items={len(rows)}")
    _print_counts(rows)
    for label, field in (("old", "old"), ("new", "new")):
        _, metrics = aggregate_entries(
            [
                {
                    "gold": row["gold"],
                    "predicted": row[field],
                    "correct": row[f"{field}_correct"],
                    "failure_kind": None if row[field] is not None else "missing",
                    "prediction": row[field],
                }
                for row in rows
            ]
        )
        print(f"{label}_macro_f1={metrics['macro_f1']:.4f}")
    for dimension in ("dataset", "protocol", "stage"):
        print(f"\n[{dimension}]")
        groups: dict[str, list[dict[str, object]]] = defaultdict(list)
        for row in rows:
            groups[str(row[dimension])].append(row)
        for value in sorted(groups):
            group = groups[value]
            old_correct = sum(bool(row["old_correct"]) for row in group)
            new_correct = sum(bool(row["new_correct"]) for row in group)
            flips = Counter(_flip(row) for row in group)
            print(
                f"{value}: n={len(group)} old={old_correct}/{len(group)} "
                f"new={new_correct}/{len(group)} delta={new_correct-old_correct:+d} "
                f"w2c={flips['old_wrong_new_correct']} "
                f"c2w={flips['old_correct_new_wrong']}"
            )

    if not args.summary_only:
        print("\n[changed_items]")
        for row in rows:
            if row["old"] != row["new"]:
                choices = row["choices"]
                print(
                    f"{row['qa_id']} | {row['dataset']} | {row['protocol']} | {row['stage']} | "
                    f"gold={row['gold']} old={row['old']} new={row['new']} | "
                    f"{_flip(row)}"
                )
                print(f"  Q: {row['question']}")
                print(f"  gold: {choices[row['gold']]}")
                print(f"  old: {choices[row['old']]}")
                print(f"  new: {choices[row['new']]}")
    return 0


def _print_counts(rows: list[dict[str, object]]) -> None:
    old_correct = sum(bool(row["old_correct"]) for row in rows)
    new_correct = sum(bool(row["new_correct"]) for row in rows)
    flips = Counter(_flip(row) for row in rows)
    print(f"old_correct={old_correct}/{len(rows)} accuracy={old_correct/len(rows):.4f}")
    print(f"new_correct={new_correct}/{len(rows)} accuracy={new_correct/len(rows):.4f}")
    print(f"delta_correct={new_correct-old_correct:+d} delta_accuracy={(new_correct-old_correct)/len(rows):+.4f}")
    print(f"old_wrong_new_correct={flips['old_wrong_new_correct']}")
    print(f"old_correct_new_wrong={flips['old_correct_new_wrong']}")
    print(
        "mcnemar_exact_two_sided_p="
        f"{_mcnemar_exact_p(flips['old_wrong_new_correct'], flips['old_correct_new_wrong']):.6g}"
    )
    print(f"unchanged_correct={flips['both_correct']} unchanged_wrong={flips['both_wrong']}")
    print(f"prediction_changed={sum(row['old'] != row['new'] for row in rows)}")


def _flip(row: dict[str, object]) -> str:
    if row["old_correct"] and row["new_correct"]:
        return "both_correct"
    if not row["old_correct"] and not row["new_correct"]:
        return "both_wrong"
    if not row["old_correct"] and row["new_correct"]:
        return "old_wrong_new_correct"
    return "old_correct_new_wrong"


def _mcnemar_exact_p(wrong_to_correct: int, correct_to_wrong: int) -> float:
    discordant = wrong_to_correct + correct_to_wrong
    if discordant == 0:
        return 1.0
    tail = sum(
        math.comb(discordant, k) for k in range(min(wrong_to_correct, correct_to_wrong) + 1)
    ) / (2**discordant)
    return min(1.0, 2.0 * tail)


def _prediction(row: dict[str, object] | None) -> str | None:
    if row is None or row.get("status") != "completed" or row.get("parse_status") != "ok":
        return None
    value = row.get("prediction")
    return None if value is None else str(value)


def _repo_path(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


if __name__ == "__main__":
    raise SystemExit(main())
