from __future__ import annotations

from pathlib import Path

import pytest

from usvqa.models.providers.chatanywhere import ChatAnywhereP3Adapter
from usvqa.models.registry import create_adapter


def _run_config(tmp_path: Path) -> dict:
    return {
        "output_dir": tmp_path.as_posix(),
        "cache": {"enabled": False},
        "model": {
            "provider": "chatanywhere",
            "name": "qwen3.5-plus",
            "credential_env_var": "CHATANYWHERE_API_KEY",
            "timeout_seconds": 120,
            "max_cost_ca": 2.0,
            "video_fps": 2.0,
            "max_output_tokens": 64,
            "temperature": 0.0,
            "pricing": {
                "input_per_million_tokens": 0.56,
                "cached_input_per_million_tokens": 0.56,
                "output_per_million_tokens": 3.36,
            },
        },
    }


def test_registry_builds_chatanywhere_native_video_adapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CHATANYWHERE_API_KEY", "sk-test-secret-value")

    adapter = create_adapter(_run_config(tmp_path), repo_root=tmp_path)

    assert isinstance(adapter, ChatAnywhereP3Adapter)
    assert adapter.model == "qwen3.5-plus"
    assert adapter.api_dialect == "chat_completions"
    assert adapter.cache_enabled is False
    assert adapter.max_cost_ca == 2.0
    assert adapter.video_fps == 2.0
    assert adapter.temperature == 0.0


def test_registry_requires_closed_model_credential(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CHATANYWHERE_API_KEY", raising=False)

    with pytest.raises(ValueError, match="CHATANYWHERE_API_KEY is not set"):
        create_adapter(_run_config(tmp_path), repo_root=tmp_path)
