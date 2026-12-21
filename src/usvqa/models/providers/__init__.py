"""Concrete model provider adapters."""

from .local_transformers import LocalTransformersAdapter
from .mock import MockAdapter

__all__ = ["LocalTransformersAdapter", "MockAdapter"]
