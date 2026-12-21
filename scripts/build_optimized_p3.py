#!/usr/bin/env python3
"""Build and audit the optimized P3 component used by Benchmark v1.4."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import uuid


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from usvqa.qa.p3_optimized_build import (  # noqa: E402
    DATASETS,
    RELEASE_ROOT,
    RELEASE_VERSION,
    audit_optimized_p3,
    build_optimized_p3,
    render_jsonl,
    sha256_bytes,
)


def _atomic_write(path: Path, content: bytes, *, replace: bool) -> None:
    if path.exists() and not replace:
        raise FileExistsError(f"Refusing to replace existing P3 artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_bytes(content)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _artifact_payloads(repo_root: Path, languages: list[str]) -> tuple[dict[Path, bytes], dict[str, object]]:
    payloads: dict[Path, bytes] = {}
    language_reports: dict[str, object] = {}
    release_root = repo_root / RELEASE_ROOT
    for language in languages:
        artifacts = build_optimized_p3(repo_root, language)
        audit = audit_optimized_p3(repo_root, artifacts)
        combined_instances = [row for dataset in DATASETS for row in artifacts[dataset].instances]
        combined_qa = [row for dataset in DATASETS for row in artifacts[dataset].qa]
        combined_instances.sort(key=lambda row: (str(row["video_id"]), str(row["p3_instance_id"])))
        combined_qa.sort(key=lambda row: (str(row["video_id"]), str(row["chain_id"]), int(row["step"]), str(row["qa_id"])))
        payloads[release_root / f"p3_instances.{language}.jsonl"] = render_jsonl(combined_instances)
        payloads[release_root / f"p3_qa.{language}.jsonl"] = render_jsonl(combined_qa)
        for dataset in DATASETS:
            item = artifacts[dataset]
            dataset_root = release_root / dataset
            payloads[dataset_root / f"p3_instances.{language}.jsonl"] = render_jsonl(item.instances)
            payloads[dataset_root / f"p3_qa.{language}.jsonl"] = render_jsonl(item.qa)
            if language == languages[0]:
                artifact_root = release_root / "_build_artifacts" / dataset
                payloads[artifact_root / "p3_qa_asset_index.jsonl"] = render_jsonl(item.asset_index)
                payloads[artifact_root / "p3_trigger_audit.jsonl"] = render_jsonl(item.trigger_audit)
        language_reports[language] = audit

    artifact_report = {
        path.relative_to(repo_root).as_posix(): {
            "bytes": len(content),
            "sha256": sha256_bytes(content),
        }
        for path, content in sorted(payloads.items(), key=lambda item: item[0].as_posix())
    }
    report = {
        "schema_version": "p3_optimized_build_report.v1",
        "benchmark_version": RELEASE_VERSION,
        "scope": "P3_only",
        "status": "passed",
        "negative_stream_policy": "excluded",
        "languages": languages,
        "language_reports": language_reports,
        "artifacts": artifact_report,
        "legacy_release_mutation": False,
    }
    payloads[release_root / "_build_artifacts" / "global" / "p3_build_report.json"] = (
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    ).encode("utf-8")
    return payloads, report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--language", action="append", choices=("zh", "en"), dest="languages")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--replace", action="store_true")
    parser.add_argument("--check", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.replace and not args.write:
        raise SystemExit("--replace requires --write")
    repo_root = args.repo_root.resolve()
    languages = list(dict.fromkeys(args.languages or ["en", "zh"]))
    raise SystemExit(
        "Blocked: this legacy P3 builder writes assets even without --write; "
        "a 1.5 isolated builder/check is required before execution."
    )
    payloads, report = _artifact_payloads(repo_root, languages)
    if args.check:
        mismatches = [
            path.relative_to(repo_root).as_posix()
            for path, content in payloads.items()
            if not path.is_file() or path.read_bytes() != content
        ]
        if mismatches:
            raise ValueError(f"Published optimized P3 artifacts differ: {mismatches[:10]}")
        action = "match"
    elif args.write:
        for path, content in payloads.items():
            _atomic_write(path, content, replace=args.replace)
        action = "written"
    else:
        action = "dry_run_passed"
    print(json.dumps({"artifacts": action, **report}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
