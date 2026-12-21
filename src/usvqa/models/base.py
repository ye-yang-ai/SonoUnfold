"""Provider-neutral model request and response interfaces."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ModelRequest:
    item_id: str
    prompt: str
    allowed_choice_ids: tuple[str, ...]
    media: tuple[dict[str, Any], ...]
    decoding_policy: str = "free_text_v1"
    language: str = "zh"


@dataclass(frozen=True)
class AdapterResponse:
    raw_response: str
    model_version: str | None = None
    confidence: float | None = None
    usage: dict[str, int | None] = field(default_factory=dict)
    provider_request_id: str | None = None


class AdapterError(RuntimeError):
    def __init__(self, message: str, *, code: str = "adapter_error", retryable: bool = False) -> None:
        super().__init__(message)
        self.code = code
        self.retryable = retryable


class ModelAdapter(ABC):
    provider: str
    model: str

    @abstractmethod
    def generate(self, request: ModelRequest) -> AdapterResponse:
        """Return one raw response without inspecting benchmark gold."""
