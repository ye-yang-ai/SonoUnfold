from __future__ import annotations

import json
from pathlib import Path

from jsonschema import Draft202012Validator


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = REPO_ROOT / "configs/benchmark_v1.4"
ANNOTATION_ROOT = REPO_ROOT / "data/annotations/benchmark_v1.4"
P3_DATASETS = (
    "brachial_plexus_us",
    "busv_breastvid",
    "maternal_fetal_iugc2024",
    "thyroid_cine_clip",
)


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def test_trigger_registry_matches_frozen_policy_schema() -> None:
    validator = Draft202012Validator(_json(CONFIG_ROOT / "trigger_policy_schema_v2.json"))
    registry = _json(CONFIG_ROOT / "trigger_policies_v2.json")
    policies = list(registry["protocol_defaults"].values())
    policies.extend(
        policy
        for dataset_policies in registry["p3_dataset_policies"].values()
        for policy in dataset_policies
    )

    for policy in policies:
        assert list(validator.iter_errors(policy)) == [], policy["policy_id"]


def test_committed_p3_instances_match_frozen_schema() -> None:
    schema = _json(CONFIG_ROOT / "p3_instance_schema_v1.json")
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)

    for dataset in P3_DATASETS:
        rows = _jsonl(ANNOTATION_ROOT / dataset / "p3_instances.zh.jsonl")
        assert rows, dataset
        for row in rows:
            assert list(validator.iter_errors(row)) == [], row["p3_instance_id"]
