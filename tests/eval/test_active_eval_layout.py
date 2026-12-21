from __future__ import annotations

import subprocess
import sys
import json
import shutil
from pathlib import Path

import pytest

from usvqa.eval.experiment import update_experiment_run_status


REPO_ROOT = Path(__file__).resolve().parents[2]


def test_active_eval_layout_audit_passes():
    result = subprocess.run(
        [sys.executable, "scripts/eval/audit_config_layout.py"],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "active_eval_layout=ok" in result.stdout


def test_formal_entries_are_release_only():
    for relative in (
        "scripts/eval/prepare_release_run.py",
        "scripts/eval/run_release_p3_gate.py",
        "scripts/eval/run_batch.py",
        "scripts/eval/score_run.py",
    ):
        source = (REPO_ROOT / relative).read_text(encoding="utf-8")
        assert "ReleaseLoader" in source or "ReleaseP3Loader" in source
        assert "BenchmarkLoader" not in source
        assert "P3BenchmarkLoader" not in source
        assert "data/annotations" not in source


def test_legacy_configs_are_physically_segregated():
    eval_root = REPO_ROOT / "configs/eval"
    assert (eval_root / "legacy/README.md").is_file()
    assert not list((eval_root / "models").glob("*.yaml"))
    for retired in ("pilots", "prompts", "closed"):
        assert not (eval_root / retired).exists()


def test_active_artifact_schemas_accept_only_active_model_profiles():
    for relative in (
        "configs/eval/schemas/run_config.schema.json",
        "configs/eval/schemas/experiment_manifest.schema.json",
    ):
        source = (REPO_ROOT / relative).read_text(encoding="utf-8")
        assert "configs/eval/legacy/models/" not in source
        assert "configs/eval/models/" in source


@pytest.mark.parametrize(
    "experiment_relative",
    (
        Path("outputs/experiments/example"),
        Path("outputs/closedv1.5/experiments/example"),
    ),
)
def test_experiment_status_updates_from_manifest_owned_run(
    tmp_path, experiment_relative
):
    schema_source = REPO_ROOT / "configs/eval/schemas/experiment_manifest.schema.json"
    schema_target = tmp_path / "configs/eval/schemas/experiment_manifest.schema.json"
    schema_target.parent.mkdir(parents=True)
    shutil.copy2(schema_source, schema_target)
    run_relative = experiment_relative / "runs/model/P1/direct/attempt-01"
    run_dir = tmp_path / run_relative
    run_dir.mkdir(parents=True)
    identity = {
        "benchmark_version": "1.5",
        "git_commit": "a" * 40,
        "data_release_digest": "b" * 64,
        "schema_digest": "c" * 64,
        "prompt_bundle_digest": "d" * 64,
        "selection_digest": "e" * 64,
        "scorer_digest": "f" * 64,
    }
    manifest = {
        "schema_version": "uteval.experiment.v1",
        "experiment_id": "example",
        "created_at": "2026-10-30T00:00:00Z",
        "updated_at": "2026-10-30T00:00:00Z",
        "status": "prepared",
        "purpose": "smoke",
        "suite_manifest": "configs/eval/suites/smoke.yaml",
        "release_root": "data/releases/example",
        "release_status": "release_candidate",
        "identity": identity,
        "selection_manifest": (experiment_relative / "selection.json").as_posix(),
        "selection_digest": "e" * 64,
        "runs": [{
            "run_id": "example-run",
            "path": run_relative.as_posix(),
            "model_profile": "configs/eval/models/open_source/model.yaml",
            "protocol": "P1",
            "reasoning_mode": "direct",
            "status": "prepared",
        }],
    }
    manifest_path = tmp_path / experiment_relative / "experiment_manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    (run_dir / "run_manifest.json").write_text(
        json.dumps({"run_id": "example-run", "status": "prepared"}),
        encoding="utf-8",
    )
    running = update_experiment_run_status(
        repo_root=tmp_path, run_dir=run_dir, status="running"
    )
    assert running["status"] == "running"
    completed = update_experiment_run_status(
        repo_root=tmp_path, run_dir=run_dir, status="completed"
    )
    assert completed["status"] == "completed"
    assert completed["runs"][0]["status"] == "completed"
