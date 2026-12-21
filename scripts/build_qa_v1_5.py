#!/usr/bin/env python3
"""Build the audited final UTEval 1.5 QA corpus in an isolated directory.

This command never publishes a split manifest or release. It derives bilingual
P3 plans, builds static P1/P2/P4 QA, audits the complete final QA set in a new
``outputs/.qa_v1_5_build_*`` root, then atomically publishes that directory as
``data/annotations/benchmark_v1.5``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import sys
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Callable


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from scripts.build_p3_plans_v1_5 import (  # noqa: E402
    DATASET_CONFIG as P3_DATASET_CONFIG,
    build_plans,
)
from usvqa.datasets.brachial_plexus_us.qa import build_brachial_qa  # noqa: E402
from usvqa.datasets.busv_breastvid.qa import build_busv_qa  # noqa: E402
from usvqa.datasets.covid_blues.qa import build_covid_blues_qa  # noqa: E402
from usvqa.datasets.covidx_us.qa import build_covidx_us_qa  # noqa: E402
from usvqa.datasets.maternal_fetal_iugc2024.qa import build_iugc_qa  # noqa: E402
from usvqa.datasets.pocovid_pocus.qa import build_pocovid_pocus_qa  # noqa: E402
from usvqa.datasets.thyroid_cine_clip.qa import build_thyroid_qa  # noqa: E402
from usvqa.qa.frozen_splits import frozen_splits  # noqa: E402
from usvqa.qa.jsonl import read_jsonl  # noqa: E402
from usvqa.qa.unified_15 import assemble_final_qa  # noqa: E402


LANGUAGES = ("en", "zh")
DATASETS = (
    "brachial_plexus_us",
    "busv_breastvid",
    "covid_blues",
    "covidx_us",
    "maternal_fetal_iugc2024",
    "pocovid_pocus",
    "thyroid_cine_clip",
)
LUNG_BUILDERS: dict[str, Callable[..., dict[str, Any]]] = {
    "covid_blues": build_covid_blues_qa,
    "covidx_us": build_covidx_us_qa,
    "pocovid_pocus": build_pocovid_pocus_qa,
}
BASE_EVIDENCE = {
    dataset: Path(f"data/annotations/benchmark_v1.4/_build_artifacts/{dataset}/evidence.jsonl")
    for dataset in DATASETS
}
BASE_EVIDENCE["brachial_plexus_us"] = Path(
    "data/annotations/benchmark_v1.4/_build_artifacts/brachial_plexus_us/evidence.jsonl"
)
BRACHIAL_DERIVED_EVIDENCE = Path(
    "data/annotations/benchmark_v1.4/_build_artifacts/brachial_plexus_us/derived_evidence.jsonl"
)
ASSIGNMENT_PATH = Path("data/annotations/benchmark_v1.4/split_assignments.jsonl")
ASSIGNMENT_SHA256 = "5211c15ff694db457e10f56f1cb848e83804bf9d06504f973fd3598a85a20b91"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--dataset", action="append", choices=DATASETS, dest="datasets")
    parser.add_argument("--limit-videos", type=int)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--staging-root", type=Path)
    parser.add_argument("--publish-root", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.limit_videos is not None and args.limit_videos <= 0:
        raise ValueError("--limit-videos must be positive")
    write_paths_supplied = args.staging_root is not None or args.publish_root is not None
    if args.write:
        if args.staging_root is None or args.publish_root is None:
            raise ValueError(
                "Final QA generation requires --write, --staging-root, and --publish-root"
            )
    elif write_paths_supplied:
        raise ValueError("Write paths require --write")
    repo_root = args.repo_root.resolve()
    selected = list(dict.fromkeys(args.datasets or DATASETS))
    _preflight(repo_root, selected)
    if not args.write:
        print(
            json.dumps(
                {
                    "action": "preflight_only",
                    "benchmark_version": "1.5",
                    "datasets": selected,
                    "languages": list(LANGUAGES),
                    "writes": False,
                },
                indent=2,
            )
        )
        return 0

    staging_root = _staging_root(repo_root, args.staging_root)
    publish_root = _publish_root(repo_root, args.publish_root)
    if staging_root.exists():
        raise FileExistsError(f"Refusing to replace final QA staging root: {staging_root}")
    if publish_root.exists():
        raise FileExistsError(f"Refusing to replace published final QA: {publish_root}")
    staging_root.mkdir(parents=True)
    try:
        result = build_final_qa(
            repo_root,
            output_root=staging_root,
            datasets=selected,
            limit_videos=args.limit_videos,
        )
        _rebase_publish_paths(
            result,
            repo_root=repo_root,
            staging_root=staging_root,
            publish_root=publish_root,
        )
        _validate_staged_publish_layout(
            result,
            repo_root=repo_root,
            staging_root=staging_root,
            publish_root=publish_root,
        )
        _write_final_qa(result, staging_root)
        _atomic_publish(staging_root, publish_root)
        if set(result["datasets"]) == set(DATASETS) and args.limit_videos is None:
            _sync_benchmark_scale_docs(repo_root, publish_root)
    except Exception as error:
        if staging_root.exists():
            _atomic_json(
                staging_root / "BUILD_FAILED.json",
                {
                    "benchmark_version": "1.5",
                    "artifact_stage": "qa_final",
                    "status": "failed",
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "release_issued": False,
                },
            )
        raise
    print(
        json.dumps(
            {
                "action": "qa_final_written",
                "output_root": publish_root.relative_to(repo_root).as_posix(),
                "qa_counts": result["audit"]["qa_counts"],
                "p3_instances": result["audit"]["p3_instances"],
                "release_issued": False,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def build_final_qa(
    repo_root: Path,
    *,
    output_root: Path,
    datasets: list[str],
    limit_videos: int | None,
) -> dict[str, Any]:
    dynamic_datasets = [dataset for dataset in datasets if dataset in P3_DATASET_CONFIG]
    plans_by_language: dict[str, dict[str, list[dict[str, Any]]]] = {}
    plan_reports: dict[str, dict[str, Any]] = {}
    for language in LANGUAGES:
        if dynamic_datasets:
            plans, report = build_plans(
                repo_root,
                language=language,
                datasets=dynamic_datasets,
                limit_videos=limit_videos,
            )
        else:
            plans = {}
            report = {
                "schema_version": "p3_plan_build_report.v1",
                "benchmark_version": "1.5",
                "language": language,
                "execution_tracks": ["model_triggered"],
                "instance_count": 0,
                "counts_by_dataset": {},
                "counts_by_policy": {},
                "excluded": {},
                "status": "passed",
            }
        plans_by_language[language] = plans
        plan_reports[language] = report

    raw_qa: dict[str, list[dict[str, Any]]] = {language: [] for language in LANGUAGES}
    build_reports: dict[str, dict[str, Any]] = {language: {} for language in LANGUAGES}
    exclusions: dict[str, dict[str, list[dict[str, Any]]]] = {
        language: {} for language in LANGUAGES
    }
    extra_evidence: dict[str, list[dict[str, Any]]] = {}
    semantic_assets_by_language: dict[str, dict[str, dict[str, Any]]] = {
        language: {} for language in LANGUAGES
    }
    for language in LANGUAGES:
        for dataset in datasets:
            built = _build_dataset(
                repo_root,
                output_root=output_root,
                dataset=dataset,
                language=language,
                p3_plans=plans_by_language[language].get(dataset, []),
                limit_videos=limit_videos,
            )
            errors = list(built.get("errors") or [])
            if errors:
                raise ValueError(
                    f"{dataset}/{language} generator failed: "
                    + json.dumps(errors[:10], ensure_ascii=False)
                )
            raw_qa[language].extend(built["records"])
            build_reports[language][dataset] = built["report"]
            exclusions[language][dataset] = list(built.get("skipped") or [])
            for asset_row in built.get("asset_index") or []:
                asset_set_id = asset_row.get("overlay_set_id")
                if not asset_set_id:
                    continue
                existing = semantic_assets_by_language[language].get(str(asset_set_id))
                if existing is not None and existing != asset_row:
                    raise ValueError(
                        f"{dataset}/{language} has conflicting semantic asset metadata: "
                        f"{asset_set_id}"
                    )
                semantic_assets_by_language[language][str(asset_set_id)] = asset_row
            if language == "en" and built.get("derived_evidence"):
                extra_evidence[dataset] = list(built["derived_evidence"])
    if semantic_assets_by_language["en"] != semantic_assets_by_language["zh"]:
        raise ValueError("Bilingual semantic asset provenance differs")

    videos, evidence = _source_indexes(repo_root, datasets, extra_evidence)
    generated_assets = sorted(
        path.relative_to(repo_root).as_posix()
        for path in (output_root / "assets").rglob("*")
        if path.is_file()
    )
    combined_plans = {
        language: [
            plan
            for dataset in dynamic_datasets
            for plan in plans_by_language[language][dataset]
        ]
        for language in LANGUAGES
    }
    assembled = assemble_final_qa(
        repo_root=repo_root,
        qa_by_language=raw_qa,
        p3_by_language=combined_plans,
        videos=videos,
        evidence=evidence,
        generated_assets=generated_assets,
        semantic_assets=list(semantic_assets_by_language["en"].values()),
        assignment_path=repo_root / ASSIGNMENT_PATH,
        assignment_digest=ASSIGNMENT_SHA256,
    )
    return {
        **assembled,
        "datasets": datasets,
        "plan_reports": plan_reports,
        "build_reports": build_reports,
        "generator_exclusions": exclusions,
    }


def _build_dataset(
    repo_root: Path,
    *,
    output_root: Path,
    dataset: str,
    language: str,
    p3_plans: list[dict[str, Any]],
    limit_videos: int | None,
) -> dict[str, Any]:
    common = {
        "language": language,
        "splits": {"train", "test"},
        "limit_videos": limit_videos,
    }
    if dataset in LUNG_BUILDERS:
        return LUNG_BUILDERS[dataset](repo_root, **common)
    asset_root = (output_root / "assets" / dataset).relative_to(repo_root)
    dynamic = {**common, "p3_plans": p3_plans, "asset_root": asset_root}
    if dataset == "busv_breastvid":
        return build_busv_qa(repo_root, **dynamic)
    if dataset == "thyroid_cine_clip":
        return build_thyroid_qa(repo_root, **dynamic)
    if dataset == "brachial_plexus_us":
        return build_brachial_qa(repo_root, **dynamic)
    if dataset == "maternal_fetal_iugc2024":
        records: list[dict[str, Any]] = []
        skipped: list[dict[str, Any]] = []
        errors: list[dict[str, Any]] = []
        asset_index: list[dict[str, Any]] = []
        reports = []
        for profile_id, split in (
            ("iugc_train_sparse_annotation_5s_v2", "train"),
            ("iugc_val_test_5s3w_v2", "test"),
        ):
            built = build_iugc_qa(
                repo_root,
                language=language,
                splits={split},
                profile_id=profile_id,
                limit_videos=limit_videos,
                p3_plans=p3_plans,
                asset_root=asset_root,
            )
            records.extend(built["records"])
            skipped.extend(built["skipped"])
            errors.extend(built["errors"])
            asset_index.extend(built.get("asset_index") or [])
            reports.append(built["report"])
        return {
            "records": records,
            "skipped": skipped,
            "errors": errors,
            "asset_index": asset_index,
            "report": {"dataset": dataset, "language": language, "profiles": reports},
        }
    raise ValueError(f"Unsupported dataset: {dataset}")


def _source_indexes(
    repo_root: Path,
    datasets: list[str],
    extra_evidence: dict[str, list[dict[str, Any]]],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    videos: dict[str, dict[str, Any]] = {}
    evidence: dict[str, dict[str, Any]] = {}
    for dataset in datasets:
        video_path = repo_root / f"data/manifests/frames_v1/{dataset}/videos.jsonl"
        rows = read_jsonl(video_path)
        assignments = {
            row["video_id"]: row["split"]
            for row in frozen_splits(repo_root, dataset, rows)
        }
        for row in rows:
            value = {
                **row,
                "dataset_id": dataset,
                "split": assignments[str(row["video_id"])],
            }
            _insert_unique(videos, str(row["video_id"]), value, "video")
        evidence_paths = [BASE_EVIDENCE[dataset]]
        if dataset == "brachial_plexus_us":
            evidence_paths.append(BRACHIAL_DERIVED_EVIDENCE)
        for path in evidence_paths:
            for row in read_jsonl(repo_root / path):
                _insert_unique(evidence, str(row["evidence_id"]), row, "evidence")
        for row in extra_evidence.get(dataset, []):
            _insert_unique(evidence, str(row["evidence_id"]), row, "evidence")
    return videos, evidence


def _insert_unique(
    index: dict[str, dict[str, Any]], key: str, value: dict[str, Any], kind: str
) -> None:
    existing = index.get(key)
    if existing is not None and existing != value:
        raise ValueError(f"Conflicting duplicate {kind} ID: {key}")
    index[key] = value


P3_STAGE_PATTERN = re.compile(r"(?:^|_)s([1-5])(?:_|$)")
SCALE_COLUMNS = (
    "p1_s1", "p1_s2", "p1_s3", "p1_s4",
    "p2_s1", "p2_s2", "p2_s3", "p2_s4", "p2_s5",
    "p3_s0", "p3_s1", "p3_s2", "p3_s3", "p3_s4", "p3_s5",
    "p4_w1", "p4_w2", "p4_w3",
)
SCALE_FIELDNAMES = (
    "dataset_id", "language_scope", *SCALE_COLUMNS,
    "total_registered_qa_pairs", "count_status", "qa_build_digest",
)
DATASET_DISPLAY_NAMES = {
    "maternal_fetal_iugc2024": "Maternal-Fetal IUGC2024",
    "busv_breastvid": "BUSV BreastVid",
    "thyroid_cine_clip": "Thyroid Cine-clip",
    "brachial_plexus_us": "Brachial Plexus US",
    "covid_blues": "COVID-BLUeS",
    "pocovid_pocus": "POCOVID POCUS",
    "covidx_us": "COVIDx-US",
}


def _p3_registered_counts(
    plans: list[dict[str, Any]],
) -> tuple[Counter[str], Counter[str], Counter[str]]:
    by_dataset: Counter[str] = Counter()
    by_stage: Counter[str] = Counter()
    by_cell: Counter[str] = Counter()
    for plan in plans:
        dataset = str(plan["video_id"]).split("__", 1)[0]
        by_dataset[dataset] += 1
        by_stage["S0"] += 1
        by_cell[f"{dataset}:p3_s0"] += 1
        for template_id in plan.get("s_chain_template_ids") or []:
            match = P3_STAGE_PATTERN.search(str(template_id).lower())
            if match is None:
                raise ValueError(f"P3 template has no registered stage: {template_id}")
            stage = f"S{match.group(1)}"
            by_dataset[dataset] += 1
            by_stage[stage] += 1
            by_cell[f"{dataset}:p3_{stage.lower()}"] += 1
    return by_dataset, by_stage, by_cell


def _registered_statistics(result: dict[str, Any]) -> dict[str, Any]:
    statistics: dict[str, Any] = {}
    for language in LANGUAGES:
        static_rows = result["qa"][language]
        plans = result["p3_plans"][language]
        static_by_dataset = Counter(str(row["dataset_id"]) for row in static_rows)
        static_by_protocol = Counter(str(row["protocol"]) for row in static_rows)
        static_by_stage = Counter(str(row["stage"]) for row in static_rows)
        p3_by_dataset, p3_by_stage, _ = _p3_registered_counts(plans)
        registered_by_dataset = static_by_dataset + p3_by_dataset
        registered_by_protocol = Counter(static_by_protocol)
        p3_dynamic = sum(p3_by_stage.values()) - p3_by_stage["S0"]
        p3_registered = sum(p3_by_stage.values())
        registered_by_protocol["P3"] = p3_registered
        registered_by_stage = static_by_stage + p3_by_stage
        statistics[language] = {
            "total": len(static_rows) + p3_registered,
            "total_registered_qa": len(static_rows) + p3_registered,
            "materialized_static_qa_total": len(static_rows),
            "p3_instance_total": len(plans),
            "p3_s0_registered": p3_by_stage["S0"],
            "p3_dynamic_qa_registered": p3_dynamic,
            "p3_registered_total": p3_registered,
            "by_dataset": dict(sorted(registered_by_dataset.items())),
            "by_protocol": dict(sorted(registered_by_protocol.items())),
            "by_stage": dict(sorted(registered_by_stage.items())),
            "materialized_static": {
                "by_dataset": dict(sorted(static_by_dataset.items())),
                "by_protocol": dict(sorted(static_by_protocol.items())),
                "by_stage": dict(sorted(static_by_stage.items())),
            },
            "p3_registered": {
                "by_dataset": dict(sorted(p3_by_dataset.items())),
                "by_stage": dict(sorted(p3_by_stage.items())),
            },
        }
    if statistics["en"] != statistics["zh"]:
        raise ValueError("Bilingual registered QA statistics differ")
    return statistics


def _qa_build_digest(output_root: Path) -> str:
    digest = hashlib.sha256()
    for relative in (Path("qa/qa.en.jsonl"), Path("p3/p3_instances.en.jsonl")):
        payload = (output_root / relative).read_bytes()
        digest.update(relative.as_posix().encode("ascii") + b"\0")
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    return digest.hexdigest()


def _benchmark_scale_rows(
    result: dict[str, Any], build_digest: str
) -> list[dict[str, Any]]:
    rows_by_language: dict[str, list[dict[str, Any]]] = {}
    for language in LANGUAGES:
        cells: Counter[str] = Counter()
        for qa in result["qa"][language]:
            protocol = str(qa["protocol"]).lower()
            stage = str(qa["stage"]).lower()
            cell = f"{protocol}_{stage}"
            if cell not in SCALE_COLUMNS:
                raise ValueError(f"QA is outside the authoritative scale table: {cell}")
            cells[f"{qa['dataset_id']}:{cell}"] += 1
        _, _, p3_cells = _p3_registered_counts(result["p3_plans"][language])
        cells.update(p3_cells)
        language_rows = []
        for dataset in result["datasets"]:
            row: dict[str, Any] = {
                "dataset_id": dataset,
                "language_scope": "per_language",
                **{column: cells[f"{dataset}:{column}"] for column in SCALE_COLUMNS},
                "count_status": "final",
                "qa_build_digest": build_digest,
            }
            row["total_registered_qa_pairs"] = sum(row[column] for column in SCALE_COLUMNS)
            language_rows.append(row)
        rows_by_language[language] = language_rows
    if rows_by_language["en"] != rows_by_language["zh"]:
        raise ValueError("Bilingual authoritative scale cells differ")
    rows = rows_by_language["en"]
    total: dict[str, Any] = {
        "dataset_id": "__total__",
        "language_scope": "per_language",
        **{column: sum(row[column] for row in rows) for column in SCALE_COLUMNS},
        "count_status": "final",
        "qa_build_digest": build_digest,
    }
    total["total_registered_qa_pairs"] = sum(total[column] for column in SCALE_COLUMNS)
    return [*rows, total]


def _benchmark_scale_csv(rows: list[dict[str, Any]]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=SCALE_FIELDNAMES, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def _sync_benchmark_scale_docs(repo_root: Path, publish_root: Path) -> None:
    source = publish_root / "reports" / "benchmark_qa_scale.csv"
    csv_bytes = source.read_bytes()
    reader = csv.DictReader(io.StringIO(csv_bytes.decode("utf-8")))
    rows = list(reader)
    if not rows or rows[-1].get("dataset_id") != "__total__":
        raise ValueError("Published benchmark scale report has no total row")
    _atomic_write(repo_root / "docs/benchmark/tables/benchmark_qa_scale.csv", csv_bytes)

    header = [
        "Dataset", "P1 S1", "P1 S2", "P1 S3", "P1 S4",
        "P2 S1", "P2 S2", "P2 S3", "P2 S4", "P2 S5",
        "P3 S0", "P3 S1", "P3 S2", "P3 S3", "P3 S4", "P3 S5",
        "P4 W1", "P4 W2", "P4 W3", "Total", "Status",
    ]
    lines = [
        "| " + " | ".join(header) + " |",
        "| --- | " + " | ".join(["---:"] * 19 + ["---"]) + " |",
    ]
    for row in rows:
        dataset = str(row["dataset_id"])
        name = (
            "**Total per language**"
            if dataset == "__total__"
            else DATASET_DISPLAY_NAMES[dataset]
        )
        values = [str(row[column]) for column in SCALE_COLUMNS]
        lines.append(
            "| " + " | ".join(
                [name, *values, str(row["total_registered_qa_pairs"]), str(row["count_status"])]
            ) + " |"
        )
    table = "\n".join(lines) + "\n\n"
    doc_path = repo_root / "docs/benchmark/05_data_sources_and_scale.md"
    document = doc_path.read_text(encoding="utf-8")
    pattern = re.compile(
        r"^\| Dataset \| P1 S1 .*?^\| \*\*Total per language\*\* .*?\|\s*$\n",
        flags=re.MULTILINE | re.DOTALL,
    )
    updated, replacements = pattern.subn(table, document, count=1)
    if replacements != 1:
        raise ValueError("Could not locate benchmark QA scale Markdown table")
    _atomic_write(doc_path, updated.encode("utf-8"))


def _write_final_qa(result: dict[str, Any], output_root: Path) -> None:
    for language in LANGUAGES:
        all_rows = sorted(result["qa"][language], key=lambda row: str(row["qa_id"]))
        _atomic_jsonl(output_root / "qa" / f"qa.{language}.jsonl", all_rows)
        for dataset in result["datasets"]:
            rows = [row for row in all_rows if row["dataset_id"] == dataset]
            _atomic_jsonl(output_root / "qa" / dataset / f"qa.{language}.jsonl", rows)
        plans = sorted(
            result["p3_plans"][language], key=lambda row: str(row["p3_instance_id"])
        )
        _atomic_jsonl(output_root / "p3" / f"p3_instances.{language}.jsonl", plans)
        for dataset in result["datasets"]:
            rows = [
                row
                for row in plans
                if str(row["video_id"]).startswith(f"{dataset}__")
            ]
            if rows:
                _atomic_jsonl(
                    output_root / "p3" / dataset / f"p3_instances.{language}.jsonl",
                    rows,
                )
    _atomic_json(output_root / "reports" / "plan_reports.json", result["plan_reports"])
    _atomic_json(output_root / "reports" / "generation_reports.json", result["build_reports"])
    _atomic_json(output_root / "reports" / "generator_exclusions.json", result["generator_exclusions"])
    _atomic_json(output_root / "reports" / "p4_exclusions.json", result["p4_exclusions"])
    _atomic_json(output_root / "reports" / "qa_audit.json", result["audit"])
    _atomic_json(
        output_root / "reports" / "asset_provenance.json",
        result["asset_provenance_audit"],
    )
    _atomic_json(
        output_root / "reports" / "bilingual_pairing.json",
        {
            "status": "passed",
            "qa_identity_count": result["audit"]["qa_counts"]["en"],
            "p3_instance_count": result["audit"]["p3_instances"],
        },
    )
    _atomic_json(
        output_root / "reports" / "causal_leakage.json",
        {
            "status": "passed",
            "p2_boundary_checks": "passed_by_qa_audit",
            "p3_static_qa_count": 0,
            "p3_execution_tracks": ["model_triggered"],
            "p4_future_visibility": "evaluator_only",
        },
    )
    _atomic_jsonl(output_root / "asset_index.jsonl", result["asset_index"])
    _atomic_jsonl(
        output_root / "asset_semantic_index.jsonl",
        result["asset_semantic_index"],
    )
    stats = _registered_statistics(result)
    _atomic_json(output_root / "reports" / "statistics.json", stats)
    build_digest = _qa_build_digest(output_root)
    _atomic_write(
        output_root / "reports" / "benchmark_qa_scale.csv",
        _benchmark_scale_csv(_benchmark_scale_rows(result, build_digest)),
    )
    artifacts = {}
    for path in sorted(output_root.rglob("*")):
        if not path.is_file() or path.name in {"qa_manifest.json", "BUILD_FAILED.json"}:
            continue
        content = path.read_bytes()
        artifacts[path.relative_to(output_root).as_posix()] = {
            "bytes": len(content),
            "sha256": hashlib.sha256(content).hexdigest(),
        }
    _atomic_json(
        output_root / "qa_manifest.json",
        {
            "schema_version": "uteval_qa_manifest.v1",
            "benchmark_version": "1.5",
            "artifact_stage": "qa_final",
            "status": "qa_final_audited",
            "qa_content_frozen": True,
            "release_eligible": False,
            "split_manifest_issued": False,
            "release_issued": False,
            "datasets": result["datasets"],
            "languages": list(LANGUAGES),
            "artifacts": artifacts,
        },
    )


def _preflight(repo_root: Path, datasets: list[str]) -> None:
    assignment = repo_root / ASSIGNMENT_PATH
    if not assignment.is_file():
        raise FileNotFoundError(assignment)
    if hashlib.sha256(assignment.read_bytes()).hexdigest() != ASSIGNMENT_SHA256:
        raise ValueError("Frozen split assignment digest mismatch")
    for dataset in datasets:
        required = [
            repo_root / f"data/manifests/frames_v1/{dataset}/videos.jsonl",
            repo_root / BASE_EVIDENCE[dataset],
            repo_root / f"configs/datasets/{dataset}/qa_templates.json",
            repo_root / f"configs/datasets/{dataset}/qa_profiles.json",
        ]
        for path in required:
            if not path.is_file():
                raise FileNotFoundError(path)


def _staging_root(repo_root: Path, value: Path) -> Path:
    root = (value if value.is_absolute() else repo_root / value).resolve()
    outputs = (repo_root / "outputs").resolve()
    if (
        root == outputs
        or not root.is_relative_to(outputs)
        or not root.name.startswith(".qa_v1_5_build_")
    ):
        raise ValueError(
            "--staging-root must be a distinct outputs/.qa_v1_5_build_* directory"
        )
    return root


def _publish_root(repo_root: Path, value: Path) -> Path:
    root = (value if value.is_absolute() else repo_root / value).resolve()
    expected = (repo_root / "data/annotations/benchmark_v1.5").resolve()
    if root != expected:
        raise ValueError("--publish-root must be data/annotations/benchmark_v1.5")
    return root


def _atomic_publish(staging_root: Path, publish_root: Path) -> None:
    if publish_root.exists():
        raise FileExistsError(f"Refusing to replace published final QA: {publish_root}")
    publish_root.parent.mkdir(parents=True, exist_ok=True)
    if staging_root.stat().st_dev != publish_root.parent.stat().st_dev:
        raise ValueError("Staging and publish roots must be on the same filesystem")
    staging_root.replace(publish_root)


def _rebase_publish_paths(
    value: Any,
    *,
    repo_root: Path,
    staging_root: Path,
    publish_root: Path,
) -> Any:
    staging_prefix = staging_root.relative_to(repo_root).as_posix()
    publish_prefix = publish_root.relative_to(repo_root).as_posix()

    def rebase(item: Any) -> Any:
        if isinstance(item, str):
            if item == staging_prefix:
                return publish_prefix
            if item.startswith(f"{staging_prefix}/"):
                return f"{publish_prefix}/{item[len(staging_prefix) + 1:]}"
            return item
        if isinstance(item, list):
            return [rebase(child) for child in item]
        if isinstance(item, dict):
            return {key: rebase(child) for key, child in item.items()}
        return item

    if not isinstance(value, dict):
        raise TypeError("Final QA build result must be an object")
    rebased = rebase(value)
    value.clear()
    value.update(rebased)
    return value


def _validate_staged_publish_layout(
    result: dict[str, Any],
    *,
    repo_root: Path,
    staging_root: Path,
    publish_root: Path,
) -> None:
    staging_prefix = staging_root.relative_to(repo_root).as_posix()
    publish_prefix = publish_root.relative_to(repo_root).as_posix()
    if staging_prefix in json.dumps(result, ensure_ascii=False):
        raise ValueError("Final QA metadata still contains staging paths")

    actual: dict[str, Path] = {}
    for path in sorted((staging_root / "assets").rglob("*")):
        if path.is_file():
            suffix = path.relative_to(staging_root).as_posix()
            actual[f"{publish_prefix}/{suffix}"] = path
    if set(result["generated_assets"]) != set(actual):
        raise ValueError("Rebased generated asset inventory differs from staging files")

    asset_index = {str(row["path"]): row for row in result["asset_index"]}
    if len(asset_index) != len(result["asset_index"]):
        raise ValueError("Rebased asset index contains duplicate paths")
    missing_generated = set(actual) - set(asset_index)
    if missing_generated:
        raise ValueError(
            f"Rebased asset index omits generated assets: {sorted(missing_generated)[:5]}"
        )
    for asset_path, row in asset_index.items():
        staged_path = actual.get(asset_path)
        if staged_path is not None:
            resolved = staged_path
        else:
            path = Path(asset_path)
            resolved = (repo_root.resolve() / path).resolve()
            if (
                path.is_absolute()
                or not resolved.is_relative_to(repo_root.resolve())
                or not resolved.is_file()
            ):
                raise ValueError(
                    f"Indexed source asset is missing or outside workspace: {asset_path}"
                )
        digest = hashlib.sha256(resolved.read_bytes()).hexdigest()
        if row.get("content_digest") != digest:
            raise ValueError(f"Rebased asset digest mismatch: {asset_path}")

    referenced: set[str] = set()
    for rows in result["qa"].values():
        for row in rows:
            referenced.update(str(path) for path in (row.get("choice_assets") or {}).values())
            reference = row.get("reference_asset")
            if isinstance(reference, str) and reference:
                referenced.add(reference)
    if referenced != set(asset_index):
        raise ValueError("Rebased QA asset references differ from the asset index")

    semantic_rows = result.get("asset_semantic_index") or []
    semantic_by_id = {
        str(row["overlay_set_id"]): row for row in semantic_rows
    }
    if len(semantic_by_id) != len(semantic_rows):
        raise ValueError("Rebased semantic asset index contains duplicate set IDs")
    visual_set_ids: set[str] = set()
    for rows in result["qa"].values():
        for row in rows:
            choices = row.get("choice_assets") or {}
            if not choices:
                continue
            set_ids = {Path(str(path)).parent.name for path in choices.values()}
            if len(set_ids) != 1:
                raise ValueError("Rebased visual QA spans multiple asset sets")
            asset_set_id = next(iter(set_ids))
            visual_set_ids.add(asset_set_id)
            semantic = semantic_by_id.get(asset_set_id)
            if semantic is None or semantic.get("choice_assets") != choices:
                raise ValueError("Rebased visual QA differs from semantic asset index")
            for choice, path in choices.items():
                if semantic["choice_asset_digests"].get(choice) != asset_index[str(path)]["content_digest"]:
                    raise ValueError(f"Rebased semantic asset digest mismatch: {path}")
                provenance = asset_index[str(path)].get("semantic_provenance") or []
                if not any(
                    item.get("asset_set_id") == asset_set_id
                    and item.get("choice_id") == choice
                    for item in provenance
                ):
                    raise ValueError(f"Rebased asset path lost semantic provenance: {path}")
    if visual_set_ids != set(semantic_by_id):
        raise ValueError("Rebased semantic asset index differs from visual QA usage")


def _atomic_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    content = b"".join(
        (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        for row in rows
    )
    _atomic_write(path, content)


def _atomic_json(path: Path, value: Any) -> None:
    _atomic_write(
        path,
        (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
    )


def _atomic_write(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_bytes(content)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
