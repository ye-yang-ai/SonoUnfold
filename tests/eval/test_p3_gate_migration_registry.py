from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import yaml

from usvqa.eval.p3_gate_migrations import (
    load_p3_gate_migration_registry,
    resolve_migrated_p3_gate,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
MIGRATED_MODELS = {
    "glm_4_6v_flash",
    "huatuogpt_vision_7b",
    "internvl3_5_8b",
    "lingshu_i_8b",
    "llava_med_7b",
    "minicpm_v_4_5",
    "qwen2_5_vl_7b",
    "qwen3_vl_8b_instruct",
}
PUBLIC_REGISTRY_PATH = Path(
    "configs/eval/migrations/p3_gate_v14_to_v15_test_public.yaml"
)


def test_project_registry_freezes_eight_completed_migrations() -> None:
    registry = load_p3_gate_migration_registry(REPO_ROOT)

    assert {entry["model_id"] for entry in registry["models"]} == MIGRATED_MODELS
    assert {entry["status"] for entry in registry["models"]} == {
        "completed_migrated"
    }
    assert {entry["instance_count"] for entry in registry["models"]} == {447}
    assert registry["execution_policy"] == {
        "allow_gate_retest": False,
        "reuse_for_s_chain": True,
        "schedule_only_unregistered_or_incomplete": True,
        "missing_artifact_action": "block_and_restore",
    }


def test_public_registry_reuses_only_the_frozen_154_instances() -> None:
    registry = load_p3_gate_migration_registry(
        REPO_ROOT, PUBLIC_REGISTRY_PATH
    )

    assert {entry["model_id"] for entry in registry["models"]} == MIGRATED_MODELS
    assert {entry["instance_count"] for entry in registry["models"]} == {154}
    assert registry["target"] == {
        "benchmark_version": "1.5",
        "release_id": "uteval_v1.5_test_public",
        "data_release_digest": (
            "6b00b069ba541f8c7e24aed6520a02612c641892cd18950f522209377ca90e5c"
        ),
        "selection_digest": (
            "436ad3dcc4a6ca28cedc6c93865af6855b73451fda471cb262fb2fe18a166c05"
        ),
        "split": "test",
        "language": "en",
    }


def test_resolver_blocks_missing_artifact_then_accepts_completed_artifact(
    tmp_path: Path,
) -> None:
    schema_source = (
        REPO_ROOT
        / "configs/eval/schemas/p3_gate_migration_registry.schema.json"
    )
    schema_target = (
        tmp_path
        / "configs/eval/schemas/p3_gate_migration_registry.schema.json"
    )
    schema_target.parent.mkdir(parents=True)
    shutil.copy2(schema_source, schema_target)

    profile_relative = Path("configs/eval/models/open_source/model.yaml")
    profile = tmp_path / profile_relative
    profile.parent.mkdir(parents=True)
    profile.write_text("model_id: model\n", encoding="utf-8")
    gate_relative = Path(
        "outputs/experiments/migrated/runs/model/P3/gate/attempt-01"
    )
    registry_relative = Path("configs/eval/migrations/p3_gate_v14_to_v15.yaml")
    registry_path = tmp_path / registry_relative
    registry_path.parent.mkdir(parents=True)
    digest = "a" * 64
    registry = {
        "schema_version": "uteval.p3_gate_migration_registry.v1",
        "migration_policy_id": "migration-policy",
        "decision": "adopt_completed_v1_4_gate_predictions_without_retesting",
        "target": {
            "benchmark_version": "1.5",
            "release_id": "release",
            "data_release_digest": digest,
            "selection_digest": "b" * 64,
            "split": "test",
            "language": "en",
        },
        "source": {
            "benchmark_version": "1.4",
            "scope": "en_test_1",
            "compatibility_override": "explicit_project_decision",
        },
        "experiment": {
            "experiment_id": "migrated",
            "root": "outputs/experiments/migrated",
            "manifest": "outputs/experiments/migrated/experiment_manifest.json",
            "report": "outputs/experiments/migrated/migration_report.json",
        },
        "execution_policy": {
            "allow_gate_retest": False,
            "reuse_for_s_chain": True,
            "schedule_only_unregistered_or_incomplete": True,
            "missing_artifact_action": "block_and_restore",
        },
        "models": [
            {
                "model_id": "model",
                "model_profile": profile_relative.as_posix(),
                "status": "completed_migrated",
                "instance_count": 1,
                "gate_run": gate_relative.as_posix(),
                "source_prefix": "source",
                "source_report": "outputs/reports/source.gate.json",
                "source_report_digest": "c" * 64,
            }
        ],
    }
    registry_path.write_text(
        yaml.safe_dump(registry, sort_keys=False), encoding="utf-8"
    )

    kwargs = {
        "model_id": "model",
        "model_profile": profile,
        "release_id": "release",
        "data_release_digest": digest,
        "selection_digest": "b" * 64,
        "split": "test",
        "language": "en",
        "registry_path": registry_relative,
    }
    with pytest.raises(FileNotFoundError, match="do not schedule a retest"):
        resolve_migrated_p3_gate(tmp_path, **kwargs)

    gate_dir = tmp_path / gate_relative
    gate_dir.mkdir(parents=True)
    (gate_dir / "run_manifest.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "model_profile": profile_relative.as_posix(),
                "selection_digest": "b" * 64,
                "instance_count": 1,
                "identity": {
                    "benchmark_version": "1.5",
                    "data_release_digest": digest,
                    "selection_digest": "b" * 64,
                },
            }
        ),
        encoding="utf-8",
    )

    resolved = resolve_migrated_p3_gate(tmp_path, **kwargs)
    assert resolved is not None
    assert resolved.gate_dir == gate_dir
    assert resolved.migration_policy_id == "migration-policy"


def test_resolver_ignores_unregistered_model() -> None:
    resolved = resolve_migrated_p3_gate(
        REPO_ROOT,
        model_id="qwen3_vl_30b_a3b_instruct",
        model_profile=(
            REPO_ROOT
            / "configs/eval/models/open_source/qwen3_vl_30b_a3b_instruct.yaml"
        ),
        release_id="uteval_v1.5_test",
        data_release_digest=(
            "77e98c92ffeeb036873f8ddeca042bd62195972c47bd554d402a7529b5c54a88"
        ),
        selection_digest=(
            "1e1993ad39a1d62313cdc934bf3d45194a8a14e1b9b959eeb7b9b200dc49ca1f"
        ),
        split="test",
        language="en",
    )
    assert resolved is None
