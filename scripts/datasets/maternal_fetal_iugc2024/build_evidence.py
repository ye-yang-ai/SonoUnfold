"""Build or dry-run IUGC evidence mappings."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from usvqa.datasets.maternal_fetal_iugc2024.evidence import (  # noqa: E402
    DEFAULT_ERRORS_RELATIVE_PATH,
    DEFAULT_OUTPUT_RELATIVE_PATH,
    DEFAULT_REPORT_RELATIVE_PATH,
    build_iugc_evidence,
    write_errors,
    write_jsonl,
    write_report,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build provenance-rich IUGC evidence records.")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--write", action="store_true", help="Write evidence.jsonl after validation.")
    parser.add_argument("--output", type=Path, default=None, help="Override evidence.jsonl output path.")
    parser.add_argument("--report", type=Path, default=None, help="Override dry-run/build report path.")
    parser.add_argument("--errors", type=Path, default=None, help="Override mapping error log path.")
    return parser.parse_args()


def resolve_path(repo_root: Path, value: Path | None, default: Path) -> Path:
    path = value or default
    return path if path.is_absolute() else repo_root / path


def main() -> int:
    args = parse_args()
    repo_root = args.repo_root.resolve()
    result = build_iugc_evidence(repo_root)
    mode = "write" if args.write else "dry-run"
    report_path = resolve_path(repo_root, args.report, DEFAULT_REPORT_RELATIVE_PATH)
    errors_path = resolve_path(repo_root, args.errors, DEFAULT_ERRORS_RELATIVE_PATH)
    write_report(report_path, result, mode=mode)
    write_errors(errors_path, result)
    print(f"mode={mode}")
    print(f"evidence={len(result.evidence)}")
    print(f"errors={len(result.errors)}")
    print(f"warnings={len(result.warnings)}")
    print(f"counts_by_type={result.counts}")
    print(f"report={report_path}")
    print(f"errors_log={errors_path}")
    if result.errors:
        return 1
    if args.write:
        output_path = resolve_path(repo_root, args.output, DEFAULT_OUTPUT_RELATIVE_PATH)
        write_jsonl(output_path, result.evidence)
        print(f"output={output_path}")
    else:
        print("dry-run complete; evidence.jsonl was not written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
