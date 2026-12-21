from __future__ import annotations

from pathlib import Path
import importlib.util
import sys

import pytest

from usvqa.eval.config import load_p3_gate_prompt, load_yaml_object


REPO_ROOT = Path(__file__).resolve().parents[2]
PROMPT_ROOT = REPO_ROOT / "configs/eval/legacy/prompts/p3_gate/binary_label/en/v1"
CHOICE_PROMPT_ROOT = REPO_ROOT / "configs/eval/legacy/prompts/p3_gate/binary_choice/en/v1"
CHOICE_XY_PROMPT_ROOT = REPO_ROOT / "configs/eval/legacy/prompts/p3_gate/binary_choice_xy/en/v1"
OUTPUT_INSTRUCTION = (
    "Output exactly one label: No or Yes. Do not output JSON, an explanation, "
    "a probability, or any other text."
)
PROMPT_PAIRS = (
    ("p3_gate_brachial_en_v1.txt", "brachial", "p3_gate_brachial_en_binary_label_v1"),
    ("p3_gate_busv_single_en_v1.txt", "busv_single", "p3_gate_busv_single_en_binary_label_v1"),
    ("p3_gate_busv_multi_en_v1.txt", "busv_multi", "p3_gate_busv_multi_en_binary_label_v1"),
    ("p3_gate_iugc_en_v2.txt", "iugc", "p3_gate_iugc_en_binary_label_v1"),
    ("p3_gate_thyroid_en_v1.txt", "thyroid", "p3_gate_thyroid_en_binary_label_v1"),
)


@pytest.mark.parametrize(("parent_name", "variant_stem", "_template_id"), PROMPT_PAIRS)
def test_binary_label_prompt_changes_only_the_output_instruction(
    parent_name: str,
    variant_stem: str,
    _template_id: str,
) -> None:
    parent = (REPO_ROOT / "configs/eval/legacy/prompts" / parent_name).read_text(
        encoding="utf-8"
    ).splitlines()
    variant = (PROMPT_ROOT / f"{variant_stem}.txt").read_text(
        encoding="utf-8"
    ).splitlines()

    assert variant[:-1] == parent[:-1]
    assert variant[-1] == OUTPUT_INSTRUCTION


@pytest.mark.parametrize(("_parent_name", "variant_stem", "template_id"), PROMPT_PAIRS)
def test_binary_label_prompt_metadata_matches_constrained_decoder(
    _parent_name: str,
    variant_stem: str,
    template_id: str,
) -> None:
    config_path = PROMPT_ROOT / f"{variant_stem}.yaml"
    prompt = load_p3_gate_prompt(REPO_ROOT, config_path)

    assert prompt.template_id == template_id
    assert prompt.answer_format == "binary_gate_label_v1"
    assert prompt.language == "en"


def test_binary_label_suite_is_isolated_to_the_three_collapsed_models() -> None:
    suite = load_yaml_object(
        REPO_ROOT
        / "configs/eval/legacy/pilots/p3_test_447_collapsed_models_en_binary_label_v1.yaml"
    )
    registry = load_yaml_object(REPO_ROOT / suite["model_registry"])

    assert {model["slug"] for model in registry["models"]} == {
        "glm-4-6v-flash",
        "huatuogpt-vision-7b",
        "llava-med-7b",
    }
    assert "binary-label-v1" in suite["run_prefix_template"]
    assert "p3_v1_4_en_binary_label_v1" in suite["selection_path"]
    assert all(
        "p3_gate/binary_label/en/v1" in path
        for path in suite["gate_prompts"].values()
    )


@pytest.mark.parametrize(("_parent_name", "variant_stem", "_template_id"), PROMPT_PAIRS)
def test_binary_choice_prompt_changes_only_the_output_instruction(
    _parent_name: str,
    variant_stem: str,
    _template_id: str,
) -> None:
    parent = (PROMPT_ROOT / f"{variant_stem}.txt").read_text(
        encoding="utf-8"
    ).splitlines()
    variant = (CHOICE_PROMPT_ROOT / f"{variant_stem}.txt").read_text(
        encoding="utf-8"
    ).splitlines()

    assert variant[:-1] == parent[:-1]
    assert variant[-1] == (
        "Select exactly one choice: A = No, B = Yes. Output only A or B, "
        "with no JSON, explanation, probability, or other text."
    )


def test_binary_choice_suite_uses_isolated_artifacts() -> None:
    suite = load_yaml_object(
        REPO_ROOT
        / "configs/eval/legacy/pilots/p3_test_447_collapsed_models_en_binary_choice_v1.yaml"
    )

    assert "binary-choice-v1" in suite["run_prefix_template"]
    assert "p3_v1_4_en_binary_choice_v1" in suite["selection_path"]
    assert all(
        "p3_gate/binary_choice/en/v1" in path
        for path in suite["gate_prompts"].values()
    )


@pytest.mark.parametrize(("_parent_name", "variant_stem", "_template_id"), PROMPT_PAIRS)
def test_binary_choice_xy_prompt_changes_only_the_output_instruction(
    _parent_name: str,
    variant_stem: str,
    _template_id: str,
) -> None:
    parent = (CHOICE_PROMPT_ROOT / f"{variant_stem}.txt").read_text(
        encoding="utf-8"
    ).splitlines()
    variant = (CHOICE_XY_PROMPT_ROOT / f"{variant_stem}.txt").read_text(
        encoding="utf-8"
    ).splitlines()

    assert variant[:-1] == parent[:-1]
    assert variant[-1] == (
        "Select exactly one choice: X = No, Y = Yes. Output only X or Y, "
        "with no JSON, explanation, probability, or other text."
    )


def test_binary_choice_xy_suite_uses_isolated_artifacts() -> None:
    suite = load_yaml_object(
        REPO_ROOT
        / "configs/eval/legacy/pilots/p3_test_447_huatuo_en_binary_choice_xy_v1.yaml"
    )

    assert "binary-choice-xy-v1" in suite["run_prefix_template"]
    assert "p3_v1_4_en_binary_choice_xy_v1" in suite["selection_path"]
    assert all(
        "p3_gate/binary_choice_xy/en/v1" in path
        for path in suite["gate_prompts"].values()
    )


def test_result_builder_quarantines_invalid_gate_runs() -> None:
    script_path = REPO_ROOT / "scripts/reporting/build_results_workbook.py"
    spec = importlib.util.spec_from_file_location("build_results_workbook", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    assert module.invalid_p3_gate_run_prefixes() == {
        "p3-glm-4-6v-flash-v1-4-en-test-447-20261022-01",
        "p3-huatuogpt-vision-7b-v1-4-en-test-447-20261022-01",
        "p3-llava-med-7b-v1-4-en-test-447-20261022-01",
    }
    assert {
        report["data"]["run_group_id"] for report in module.discover_p3_gate_reports()
    }.isdisjoint(module.invalid_p3_gate_run_prefixes())
    assert {
        row["run_group"].removesuffix("-s-chain")
        for row in module.discover_p3_chains()
    }.isdisjoint(module.invalid_p3_gate_run_prefixes())
