"""Construct model adapters from a validated RunConfig."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from .base import ModelAdapter
from .providers.chatanywhere import ChatAnywhereP3Adapter
from .providers.local_transformers import LocalTransformersAdapter
from .providers.mock import MockAdapter


def create_adapter(run_config: dict[str, Any], *, repo_root: Path | None = None) -> ModelAdapter:
    model = run_config["model"]
    provider = str(model["provider"])
    if provider == "mock":
        return MockAdapter(model=str(model["name"]))
    if provider == "local_transformers":
        if repo_root is None:
            raise ValueError("repo_root is required for local_transformers")
        return LocalTransformersAdapter(repo_root=repo_root, model_config=model)
    if provider == "chatanywhere":
        if repo_root is None:
            raise ValueError("repo_root is required for chatanywhere")
        credential_env_var = str(model["credential_env_var"])
        api_key = os.environ.get(credential_env_var)
        if not api_key:
            raise ValueError(f"{credential_env_var} is not set")
        pricing = model["pricing"]
        input_rate = float(pricing["input_per_million_tokens"])
        cached_rate = pricing.get("cached_input_per_million_tokens")
        output_dir = repo_root / str(run_config["output_dir"])
        return ChatAnywhereP3Adapter(
            repo_root=repo_root,
            api_key=api_key,
            ledger_path=output_dir / "provider_ledger.jsonl",
            model=str(model["name"]),
            timeout_seconds=float(model["timeout_seconds"]),
            max_cost_ca=float(model.get("max_cost_ca", 50.0)),
            input_rate=input_rate,
            cache_read_rate=float(cached_rate if cached_rate is not None else input_rate),
            cache_write_rate=input_rate * 1.25,
            output_rate=float(pricing["output_per_million_tokens"]),
            max_completion_tokens=int(model["max_output_tokens"]),
            api_dialect="chat_completions",
            cache_enabled=bool(run_config["cache"]["enabled"]),
            enforce_cost_limit=bool(model.get("enforce_cost_limit", False)),
            video_fps=float(model.get("video_fps", 2.0)),
            p3_gate_video_crf=model.get("p3_gate_video_crf"),
            p3_gate_video_crf_max=model.get("p3_gate_video_crf_max"),
            p3_gate_retry_http_525_only=model.get("p3_gate_retry_http_525_only", False),
            p3_gate_retry_http_503=model.get("p3_gate_retry_http_503", False),
            temperature=float(model["temperature"]),
        )
    raise ValueError(f"Provider is not registered: {provider}")
