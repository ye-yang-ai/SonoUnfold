from __future__ import annotations

from pathlib import Path

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
PROMPT_ROOT = REPO_ROOT / "configs/eval/legacy/prompts"
REGISTRY_PATH = PROMPT_ROOT / "registry.yaml"
ALLOWED_STATUSES = {"active", "frozen", "compatibility_alias", "validation"}


def _load_yaml(path: Path) -> dict:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(value, dict), path
    return value


def _prompt_configs() -> dict[str, dict]:
    configs = {}
    for path in PROMPT_ROOT.rglob("*.yaml"):
        if path == REGISTRY_PATH or path.name == "manifest.yaml":
            continue
        value = _load_yaml(path)
        if "template_id" not in value or "template_path" not in value:
            continue
        relative = path.relative_to(REPO_ROOT).as_posix()
        configs[relative] = value
    return configs


def test_prompt_registry_covers_every_prompt_config() -> None:
    registry = _load_yaml(REGISTRY_PATH)
    rows = registry["prompts"]
    assert isinstance(rows, list) and rows
    registered_paths = [str(row["config_path"]) for row in rows]

    assert len(registered_paths) == len(set(registered_paths))
    assert set(registered_paths) == set(_prompt_configs())


def test_prompt_registry_metadata_and_paths_are_current() -> None:
    registry = _load_yaml(REGISTRY_PATH)
    configs = _prompt_configs()
    canonical_ids = set()

    for row in registry["prompts"]:
        config_path = str(row["config_path"])
        config = configs[config_path]
        assert row["status"] in ALLOWED_STATUSES
        assert config["template_id"] == row["template_id"]
        assert config["template_path"] == row["template_path"]
        assert config["language"] == row["language"]
        assert config["answer_format"] == row["answer_format"]
        assert (REPO_ROOT / config_path).is_file()
        assert (REPO_ROOT / str(row["template_path"])).is_file()

        if row["status"] == "compatibility_alias":
            assert row.get("alias_of") in configs
        else:
            assert row["template_id"] not in canonical_ids
            canonical_ids.add(row["template_id"])


def test_canonical_binary_label_protocol_has_local_manifest() -> None:
    protocol_root = PROMPT_ROOT / "p3_gate/binary_label/en/v1"
    manifest = _load_yaml(protocol_root / "manifest.yaml")

    assert manifest["protocol_id"] == "p3_gate_binary_label_en_v1"
    assert manifest["answer_format"] == "binary_gate_label_v1"
    assert (protocol_root / "README.md").is_file()
    assert set(path.name for path in protocol_root.glob("*.yaml")) == {
        "brachial.yaml",
        "busv_multi.yaml",
        "busv_single.yaml",
        "iugc.yaml",
        "manifest.yaml",
        "thyroid.yaml",
    }


def test_canonical_binary_choice_protocol_has_local_manifest() -> None:
    protocol_root = PROMPT_ROOT / "p3_gate/binary_choice/en/v1"
    manifest = _load_yaml(protocol_root / "manifest.yaml")

    assert manifest["protocol_id"] == "p3_gate_binary_choice_en_v1"
    assert manifest["answer_format"] == "binary_gate_choice_id_v1"
    assert manifest["choice_mapping"] == {"A": "No", "B": "Yes"}
    assert (protocol_root / "README.md").is_file()
    assert set(path.name for path in protocol_root.glob("*.yaml")) == {
        "brachial.yaml",
        "busv_multi.yaml",
        "busv_single.yaml",
        "iugc.yaml",
        "manifest.yaml",
        "thyroid.yaml",
    }


def test_canonical_binary_choice_xy_protocol_has_local_manifest() -> None:
    protocol_root = PROMPT_ROOT / "p3_gate/binary_choice_xy/en/v1"
    manifest = _load_yaml(protocol_root / "manifest.yaml")

    assert manifest["protocol_id"] == "p3_gate_binary_choice_xy_en_v1"
    assert manifest["answer_format"] == "binary_gate_choice_xy_id_v1"
    assert manifest["choice_mapping"] == {"X": "No", "Y": "Yes"}
    assert (protocol_root / "README.md").is_file()
    assert set(path.name for path in protocol_root.glob("*.yaml")) == {
        "brachial.yaml",
        "busv_multi.yaml",
        "busv_single.yaml",
        "iugc.yaml",
        "manifest.yaml",
        "thyroid.yaml",
    }
