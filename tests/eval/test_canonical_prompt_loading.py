from pathlib import Path

import pytest

from usvqa.eval.config import (
    load_yaml_object,
    prompt_for_run_config,
    suite_prompt_config_path,
)
from usvqa.eval.config_layout import load_suite_config
from usvqa.eval.prompts import PromptTemplate, _media_context


ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("language", ["en", "zh"])
@pytest.mark.parametrize("mode", ["direct", "model_conditioned", "gold_conditioned"])
def test_canonical_prompt_can_load_and_resume(language, mode):
    family = "direct" if mode == "direct" else "conditioned"
    name = "prompt" if mode == "direct" else mode
    config = load_yaml_object(ROOT / "configs/prompts/qa" / family / language / (name + ".yaml"))
    template = PromptTemplate.load(config["template_id"], ROOT / config["template_path"], language, mode)
    run_config = {"prompt": {"template_id": template.template_id, "template_digest": template.digest, "language": language, "reasoning_mode": mode}}
    assert prompt_for_run_config(ROOT, run_config).digest == template.digest


def test_conditioned_template_requires_prior_context(tmp_path):
    path = tmp_path / "prompt.txt"
    path.write_text("{question} {media_context}", encoding="utf-8")
    with pytest.raises(ValueError, match="prior_context"):
        PromptTemplate.load("test", path, "en", "model_conditioned")


@pytest.mark.parametrize(
    ("mode", "relative_config"),
    [
        ("direct", "configs/prompts/p4/direct/en/prompt.yaml"),
        (
            "model_conditioned",
            "configs/prompts/p4/conditioned/en/model_conditioned.yaml",
        ),
    ],
)
def test_p4_forecast_prompt_can_load(mode, relative_config):
    config = load_yaml_object(ROOT / relative_config)
    template = PromptTemplate.load(
        config["template_id"], ROOT / config["template_path"], "en", mode
    )
    assert config["protocol"] == "P4"
    assert "future-forecasting" in template.content
    run_config = {
        "prompt": {
            "template_id": template.template_id,
            "template_digest": template.digest,
            "language": "en",
            "reasoning_mode": mode,
        }
    }
    assert prompt_for_run_config(ROOT, run_config).digest == template.digest


@pytest.mark.parametrize(
    ("mode", "relative_config"),
    [
        ("direct", "configs/prompts/p4/direct/zh/prompt.yaml"),
        (
            "model_conditioned",
            "configs/prompts/p4/conditioned/zh/model_conditioned.yaml",
        ),
    ],
)
def test_p4_forecast_zh_prompt_can_load_and_resume(mode, relative_config):
    config = load_yaml_object(ROOT / relative_config)
    template = PromptTemplate.load(
        config["template_id"], ROOT / config["template_path"], "zh", mode
    )
    assert config["protocol"] == "P4"
    assert "未来预测" in template.content
    run_config = {
        "prompt": {
            "template_id": template.template_id,
            "template_digest": template.digest,
            "language": "zh",
            "reasoning_mode": mode,
        }
    }
    assert prompt_for_run_config(ROOT, run_config).digest == template.digest


def test_suite_prompt_override_is_isolated_to_p4():
    suite = {
        "prompts": {
            "direct": "configs/prompts/qa/direct/en/prompt.yaml",
            "model_conditioned": (
                "configs/prompts/qa/conditioned/en/model_conditioned.yaml"
            ),
            "protocol_overrides": {
                "P4": {
                    "direct": "configs/prompts/p4/direct/en/prompt.yaml",
                    "model_conditioned": (
                        "configs/prompts/p4/conditioned/en/model_conditioned.yaml"
                    ),
                }
            },
        }
    }
    assert suite_prompt_config_path(suite, "P1", "direct").startswith(
        "configs/prompts/qa/"
    )
    assert suite_prompt_config_path(suite, "P2", "direct").startswith(
        "configs/prompts/qa/"
    )
    assert suite_prompt_config_path(suite, "P4", "direct").startswith(
        "configs/prompts/p4/"
    )


def test_formal_suite_uses_p4_override_without_changing_p1_p2():
    suite = load_suite_config(
        ROOT,
        ROOT / "configs/eval/suites/formal.yaml",
    )
    assert suite_prompt_config_path(suite, "P4", "direct") == (
        "configs/prompts/p4/direct/en/prompt.yaml"
    )
    assert suite_prompt_config_path(suite, "P1", "direct") == (
        "configs/prompts/qa/direct/en/prompt.yaml"
    )
    assert suite_prompt_config_path(suite, "P2", "model_conditioned") == (
        "configs/prompts/qa/conditioned/en/model_conditioned.yaml"
    )


def _media_item(protocol):
    return {
        "routing": {"protocol": protocol},
        "audit": {"input_condition": "causal_video"},
        "model_input": {
            "media": [
                {
                    "media_id": "frame-1",
                    "mime_type": "image/png",
                    "role": "current",
                    "upload_name": "frame_000001.png",
                    "relative_timestamp_seconds": None,
                }
            ],
            "visibility": {
                "time_metadata_visible_to_model": False,
                "end_of_stream": False,
            },
            "conditioned_context": None,
        },
    }


def test_p4_media_context_forecasts_while_p1_stays_observation_only():
    p4_context = _media_context(_media_item("P4"), "en")
    p1_context = _media_context(_media_item("P1"), "en")
    assert "Forecast the unseen future" in p4_context
    assert "do not infer unseen future frames" not in p4_context
    assert "do not infer unseen future frames" in p1_context
