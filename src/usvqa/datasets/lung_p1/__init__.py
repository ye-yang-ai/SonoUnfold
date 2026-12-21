"""Shared rule-derived P1 generation for lung-ultrasound datasets."""

from .qa import LungP1Spec, build_lung_p1_qa

__all__ = ["LungP1Spec", "build_lung_p1_qa"]
