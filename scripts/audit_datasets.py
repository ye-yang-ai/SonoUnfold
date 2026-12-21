"""Create a lightweight inventory for local ultrasound video datasets."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


VIDEO_EXTENSIONS = {
    ".avi",
    ".mp4",
    ".mov",
    ".mkv",
    ".wmv",
    ".mpg",
    ".mpeg",
}

MEDICAL_EXTENSIONS = {
    ".dcm",
    ".dicom",
    ".mhd",
    ".raw",
    ".h5",
    ".hdf5",
    ".nii",
    ".gz",
}


@dataclass
class DatasetInventory:
    dataset_name: str
    relative_path: str
    total_files: int
    total_bytes: int
    video_files: int
    medical_files: int
    top_extensions: str


def summarize_dataset(dataset_dir: Path, root: Path) -> DatasetInventory:
    total_files = 0
    total_bytes = 0
    video_files = 0
    medical_files = 0
    extensions: Counter[str] = Counter()

    for path in dataset_dir.rglob("*"):
        if not path.is_file():
            continue
        total_files += 1
        try:
            total_bytes += path.stat().st_size
        except OSError:
            pass

        suffix = path.suffix.lower()
        extensions[suffix or "<no_ext>"] += 1
        if suffix in VIDEO_EXTENSIONS:
            video_files += 1
        if suffix in MEDICAL_EXTENSIONS:
            medical_files += 1

    top_extensions = ";".join(
        f"{extension}:{count}" for extension, count in extensions.most_common(10)
    )

    return DatasetInventory(
        dataset_name=dataset_dir.name,
        relative_path=str(dataset_dir.relative_to(root.parent)),
        total_files=total_files,
        total_bytes=total_bytes,
        video_files=video_files,
        medical_files=medical_files,
        top_extensions=top_extensions,
    )


def write_inventory(rows: list[DatasetInventory], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "dataset_name",
                "relative_path",
                "total_files",
                "total_bytes",
                "video_files",
                "medical_files",
                "top_extensions",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row.__dict__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit first-level dataset folders and write a CSV inventory."
    )
    parser.add_argument(
        "--root",
        default="Ultrasound video dataset",
        help="Directory containing first-level dataset folders.",
    )
    parser.add_argument(
        "--out",
        default="data/manifests/local_dataset_inventory.csv",
        help="Output CSV path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.root).resolve()
    output_path = Path(args.out)

    if not root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Dataset root is not a directory: {root}")

    dataset_dirs = sorted(path for path in root.iterdir() if path.is_dir())
    rows = [summarize_dataset(dataset_dir, root) for dataset_dir in dataset_dirs]
    write_inventory(rows, output_path)

    print(f"Wrote {len(rows)} dataset summaries to {output_path}")


if __name__ == "__main__":
    main()
