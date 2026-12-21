"""Backward-compatible wrapper for the dataset-scoped evidence entry point."""

from pathlib import Path
import runpy


if __name__ == "__main__":
    runpy.run_path(
        str(Path(__file__).resolve().parent / "datasets" / "maternal_fetal_iugc2024" / "build_evidence.py"),
        run_name="__main__",
    )
