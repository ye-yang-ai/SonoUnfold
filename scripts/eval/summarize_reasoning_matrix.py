"""Combine three stateless comparison reports into one reasoning-mode matrix."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
MODES = ("direct", "model_conditioned", "gold_conditioned")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    for mode in MODES:
        parser.add_argument(f"--{mode.replace('_', '-')}-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report_dirs = {
        mode: _repo_path(getattr(args, f"{mode}_dir")) for mode in MODES
    }
    output_dir = _repo_path(args.output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Reasoning matrix output directory already exists: {output_dir}")

    reports = {
        mode: json.loads((directory / "comparison.json").read_text(encoding="utf-8"))
        for mode, directory in report_dirs.items()
    }
    rows = _combine(reports)
    payload = {
        "schema_version": "1.0",
        "benchmark_version": reports["direct"]["benchmark_version"],
        "design": {
            "comparison_scope": "downstream_only",
            "stages": {"P1": ["S2", "S3", "S4"], "P2": ["S2", "S3", "S4", "S5"], "P3": ["S2", "S3", "S4", "S5"]},
            "models": len(rows),
            "reasoning_modes": list(MODES),
            "total_predictions": sum(
                row["modes"][mode]["total"] for row in rows for mode in MODES
            ),
        },
        "models": rows,
    }
    output_dir.mkdir(parents=True)
    (output_dir / "comparison.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    _write_csv(output_dir / "comparison.csv", rows)
    (output_dir / "report.md").write_text(_render_markdown(payload), encoding="utf-8")
    print(f"models={len(rows)}")
    print("comparison_scope=downstream_only")
    print(f"total_predictions={payload['design']['total_predictions']}")
    print(f"output_dir={output_dir}")
    return 0


def _combine(reports: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    benchmark_versions = {report["benchmark_version"] for report in reports.values()}
    if len(benchmark_versions) != 1:
        raise ValueError("Comparison reports do not describe the same benchmark version")
    for mode, report in reports.items():
        if report["design"]["reasoning_mode"] != mode:
            raise ValueError(f"Expected {mode} report, got {report['design']['reasoning_mode']}")

    by_mode = {
        mode: {row["model"]: row for row in report["models"]}
        for mode, report in reports.items()
    }
    model_sets = {frozenset(rows) for rows in by_mode.values()}
    if len(model_sets) != 1:
        raise ValueError("Comparison reports do not contain the same models")

    result = []
    for model in sorted(by_mode["direct"]):
        mode_metrics = {
            mode: {
                "correct": int(by_mode[mode][model]["reasoning_downstream"]["correct"]),
                "total": int(by_mode[mode][model]["reasoning_downstream"]["total"]),
                "accuracy": float(by_mode[mode][model]["reasoning_downstream"]["accuracy"]),
                "macro_f1": float(by_mode[mode][model]["reasoning_downstream"]["macro_f1"]),
                "format_compliance_rate": float(
                    by_mode[mode][model]["format_compliance_rate"]
                ),
                "parse_failures": int(by_mode[mode][model]["parse_failures"]),
                "api_failures": int(by_mode[mode][model]["api_failures"]),
                "missing_predictions": int(
                    by_mode[mode][model]["missing_predictions"]
                ),
                "by_protocol": by_mode[mode][model]["reasoning_downstream"]["by_protocol"],
                "by_protocol_stage": by_mode[mode][model]["reasoning_downstream"]["by_protocol_stage"],
            }
            for mode in MODES
        }
        direct_accuracy = mode_metrics["direct"]["accuracy"]
        totals = {mode_metrics[mode]["total"] for mode in MODES}
        if len(totals) != 1:
            raise ValueError(
                f"Downstream comparison cohorts differ across modes for {model}: {sorted(totals)}"
            )
        cohort_signatures = {
            mode: _cohort_signature(mode_metrics[mode]["by_protocol_stage"])
            for mode in MODES
        }
        if any(
            cohort_signatures[mode] != cohort_signatures["direct"]
            for mode in MODES[1:]
        ):
            raise ValueError(
                f"Protocol-stage downstream cohorts differ across modes for {model}"
            )
        result.append(
            {
                "model": model,
                "modes": mode_metrics,
                "accuracy_delta_vs_direct": {
                    mode: mode_metrics[mode]["accuracy"] - direct_accuracy
                    for mode in MODES[1:]
                },
            }
        )
    result.sort(key=lambda row: -row["modes"]["direct"]["accuracy"])
    return result


def _cohort_signature(by_protocol_stage: dict[str, Any]) -> dict[str, int]:
    return {
        f"{protocol}:{stage}": int(values["total"])
        for protocol, stages in sorted(by_protocol_stage.items())
        for stage, values in sorted(stages.items())
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = ["model"]
    for mode in MODES:
        fieldnames.extend(
            [f"{mode}_correct", f"{mode}_accuracy", f"{mode}_macro_f1"]
        )
    fieldnames.extend(["model_conditioned_delta", "gold_conditioned_delta"])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            flat: dict[str, Any] = {"model": row["model"]}
            for mode in MODES:
                flat[f"{mode}_correct"] = row["modes"][mode]["correct"]
                flat[f"{mode}_accuracy"] = row["modes"][mode]["accuracy"]
                flat[f"{mode}_macro_f1"] = row["modes"][mode]["macro_f1"]
            flat["model_conditioned_delta"] = row["accuracy_delta_vs_direct"][
                "model_conditioned"
            ]
            flat["gold_conditioned_delta"] = row["accuracy_delta_vs_direct"][
                "gold_conditioned"
            ]
            writer.writerow(flat)


def _render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# P1/P2/P3 downstream reasoning-mode matrix",
        "",
        (
            "All cells use only stages that receive prior information: P1 S2-S4 and "
            "P2/P3 S2-S5. Direct is restricted to the same downstream cohort."
        ),
        "Model-conditioned uses the model's own prior answers; gold-conditioned is an evaluator-only diagnostic oracle.",
        "",
        "| Model | Direct Acc./F1 | Model-cond. Acc./F1 (delta) | Gold-cond. Acc./F1 (delta) |",
        "|---|---:|---:|---:|",
    ]
    for row in payload["models"]:
        direct = row["modes"]["direct"]
        model = row["modes"]["model_conditioned"]
        gold = row["modes"]["gold_conditioned"]
        lines.append(
            f"| {row['model']} | {direct['correct']}/{direct['total']} "
            f"({_pct(direct['accuracy'])}) / {_pct(direct['macro_f1'])} | "
            f"{model['correct']}/{model['total']} ({_pct(model['accuracy'])}) / "
            f"{_pct(model['macro_f1'])} ({_pp(row['accuracy_delta_vs_direct']['model_conditioned'])}) | "
            f"{gold['correct']}/{gold['total']} ({_pct(gold['accuracy'])}) / "
            f"{_pct(gold['macro_f1'])} ({_pp(row['accuracy_delta_vs_direct']['gold_conditioned'])}) |"
        )
    lines.extend(
        [
            "",
            "Accuracy deltas are relative to each model's direct run. Gold-conditioned results are not deployable end-to-end scores.",
            "",
        ]
    )
    return "\n".join(lines)


def _pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def _pp(value: float) -> str:
    return f"{value * 100:+.2f} pp"


def _repo_path(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


if __name__ == "__main__":
    raise SystemExit(main())
