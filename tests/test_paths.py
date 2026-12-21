from pathlib import Path

from usvqa.paths import repository_path


def test_repository_path_accepts_posix_metadata_paths(tmp_path: Path) -> None:
    assert repository_path(tmp_path, "data/raw/sample/000001.png") == (
        tmp_path / "data" / "raw" / "sample" / "000001.png"
    )


def test_repository_path_accepts_legacy_backslashes(tmp_path: Path) -> None:
    assert repository_path(tmp_path, r"data\raw\sample\000001.png") == (
        tmp_path / "data" / "raw" / "sample" / "000001.png"
    )
