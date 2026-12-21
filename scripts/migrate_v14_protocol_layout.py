#!/usr/bin/env python3
"""Migrate Benchmark v1.4 assets and QA shards to protocol-grouped names."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any


DATASETS = (
    "brachial_plexus_us",
    "busv_breastvid",
    "covid_blues",
    "covidx_us",
    "maternal_fetal_iugc2024",
    "pocovid_pocus",
    "thyroid_cine_clip",
)
LANGUAGES = ("en", "zh")
P124_PROTOCOLS = {"P1", "P2", "P4"}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number} is not an object")
            rows.append(value)
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def move_directory(source: Path, target: Path) -> None:
    if not source.exists():
        return
    if target.exists():
        raise FileExistsError(f"Target directory already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(source), str(target))


def rewrite_paths(root: Path) -> int:
    replacements = {
        "/assets/p124/overlays/": "/assets/P1_P2_P4/overlays/",
        "/assets/p124/future_candidates/": "/assets/P1_P2_P4/P4_future_candidates/",
    }
    replacements["/assets/overlays/"] = "/assets/P3/overlays/"

    changed = 0
    release_root = root / "data/annotations/benchmark_v1.4"
    for path in release_root.rglob("*"):
        if not path.is_file() or path.suffix not in {".json", ".jsonl", ".md"}:
            continue
        text = path.read_text(encoding="utf-8")
        updated = text
        for old, new in replacements.items():
            updated = updated.replace(old, new)
        # The generic root overlay path is only meaningful for P3.  Restrict
        # this replacement to dataset-qualified v1.4 paths.
        for dataset in DATASETS:
            updated = updated.replace(
                f"data/annotations/benchmark_v1.4/{dataset}/assets/overlays/",
                f"data/annotations/benchmark_v1.4/{dataset}/assets/P3/overlays/",
            )
        if updated != text:
            path.write_text(updated, encoding="utf-8")
            changed += 1
    return changed


def rename_protocol_sources(release_root: Path) -> int:
    renamed = 0
    for dataset in DATASETS:
        dataset_root = release_root / dataset
        for suffix in ("en.jsonl", "zh.jsonl"):
            old = dataset_root / f"p124_qa_candidates.{suffix}"
            new = dataset_root / f"p1_p2_p4_qa.{suffix}"
            if old.exists():
                if new.exists():
                    raise FileExistsError(f"Target file already exists: {new}")
                old.rename(new)
                renamed += 1
        old_index = dataset_root / "p124_qa_asset_index.jsonl"
        new_index = release_root / "_build_artifacts" / dataset / "p1_p2_p4_qa_asset_index.jsonl"
        if old_index.exists():
            if new_index.exists():
                raise FileExistsError(f"Target file already exists: {new_index}")
            old_index.rename(new_index)
            renamed += 1
    return renamed


def build_protocol_shards(release_root: Path) -> int:
    written = 0
    for dataset in DATASETS:
        dataset_root = release_root / dataset
        for language in LANGUAGES:
            merged = {
                split: read_jsonl(dataset_root / f"qa.{language}.{split}.jsonl")
                for split in ("train", "test")
            }
            for protocol_name, protocols in (
                ("p1_p2_p4", P124_PROTOCOLS),
                ("p3", {"P3"}),
            ):
                source = read_jsonl(dataset_root / f"p1_p2_p4_qa.{language}.jsonl") if protocol_name == "p1_p2_p4" else read_jsonl(dataset_root / f"p3_qa.{language}.jsonl")
                if source:
                    write_jsonl(dataset_root / f"{protocol_name}_qa.{language}.jsonl", source)
                    written += 1
                for split, rows in merged.items():
                    selected = [row for row in rows if str(row.get("protocol")) in protocols]
                    if selected:
                        write_jsonl(dataset_root / f"{protocol_name}_qa.{language}.{split}.jsonl", selected)
                        written += 1

    for language in LANGUAGES:
        merged_train = read_jsonl(release_root / f"qa.{language}.train.jsonl")
        merged_test = read_jsonl(release_root / f"qa.{language}.test.jsonl")
        for protocol_name, protocols in (
            ("p1_p2_p4", P124_PROTOCOLS),
            ("p3", {"P3"}),
        ):
            source_rows: list[dict[str, Any]] = []
            for dataset in DATASETS:
                source_rows.extend(read_jsonl(release_root / dataset / f"{protocol_name}_qa.{language}.jsonl"))
            write_jsonl(release_root / f"{protocol_name}_qa.{language}.jsonl", source_rows)
            written += 1
            for split, rows in (("train", merged_train), ("test", merged_test)):
                write_jsonl(
                    release_root / f"{protocol_name}_qa.{language}.{split}.jsonl",
                    [row for row in rows if str(row.get("protocol")) in protocols],
                )
                written += 1
    return written


def migrate(root: Path) -> dict[str, int]:
    release_root = root / "data/annotations/benchmark_v1.4"
    moved = 0
    for dataset in DATASETS:
        assets = release_root / dataset / "assets"
        move_pairs = (
            (assets / "p124" / "overlays", assets / "P1_P2_P4" / "overlays"),
            (assets / "p124" / "future_candidates", assets / "P1_P2_P4" / "P4_future_candidates"),
            (assets / "overlays", assets / "P3" / "overlays"),
        )
        for source, target in move_pairs:
            if source.exists():
                move_directory(source, target)
                moved += 1
        p124 = assets / "p124"
        if p124.exists() and not any(p124.iterdir()):
            p124.rmdir()
    path_files = rewrite_paths(root)
    renamed = rename_protocol_sources(release_root)
    shards = build_protocol_shards(release_root)
    return {"directories_moved": moved, "path_files_rewritten": path_files, "files_renamed": renamed, "protocol_shards_written": shards}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(json.dumps(migrate(args.repo_root.resolve()), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
