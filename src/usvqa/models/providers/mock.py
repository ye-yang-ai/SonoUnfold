"""Deterministic no-network adapter used by Phase 1 tests."""

from __future__ import annotations

import json

from usvqa.models.base import AdapterError, AdapterResponse, ModelAdapter, ModelRequest


class MockAdapter(ModelAdapter):
    provider = "mock"

    def __init__(
        self,
        model: str = "mock-first-choice",
        *,
        fail_item_ids: set[str] | None = None,
        invalid_item_ids: set[str] | None = None,
        answers_by_item_id: dict[str, str] | None = None,
    ) -> None:
        self.model = model
        self.fail_item_ids = fail_item_ids or set()
        self.invalid_item_ids = invalid_item_ids or set()
        self.answers_by_item_id = answers_by_item_id or {}

    def generate(self, request: ModelRequest) -> AdapterResponse:
        if request.item_id in self.fail_item_ids:
            raise AdapterError("Configured mock failure", code="mock_failure", retryable=False)
        if request.item_id in self.invalid_item_ids:
            return AdapterResponse(raw_response="not a valid choice", model_version="phase1")
        if not request.allowed_choice_ids:
            raise AdapterError("Mock request has no choices", code="invalid_request", retryable=False)
        answer = self.answers_by_item_id.get(request.item_id, request.allowed_choice_ids[0])
        if answer not in request.allowed_choice_ids:
            raise AdapterError(
                f"Configured mock answer is not allowed: {answer}",
                code="invalid_mock_answer",
                retryable=False,
            )
        raw = json.dumps({"answer": answer}, separators=(",", ":"))
        return AdapterResponse(
            raw_response=raw,
            model_version="phase1",
            usage={
                "input_tokens": None,
                "output_tokens": None,
                "total_tokens": None,
                "cached_input_tokens": None,
            },
        )
