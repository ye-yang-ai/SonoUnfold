"""Deterministic lesion-mask overlay assets for thyroid cine-clip QA."""

from __future__ import annotations

import hashlib
import random
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


OVERLAY_COLOR = (255, 214, 10, 104)


def _seed(value: str) -> int:
    return int(hashlib.sha256(value.encode("utf-8")).hexdigest()[:16], 16)


def _load_binary_mask(path: Path, threshold: int) -> np.ndarray:
    with Image.open(path) as source:
        array = np.asarray(source.convert("L")) >= threshold
    if not array.any():
        raise ValueError(f"Mask is empty after binarization: {path}")
    return array


def _shift(mask: np.ndarray, dx: int, dy: int) -> np.ndarray:
    height, width = mask.shape
    result = np.zeros_like(mask)
    source_x0, source_x1 = max(0, -dx), min(width, width - dx)
    source_y0, source_y1 = max(0, -dy), min(height, height - dy)
    target_x0, target_y0 = max(0, dx), max(0, dy)
    if source_x1 > source_x0 and source_y1 > source_y0:
        result[
            target_y0 : target_y0 + source_y1 - source_y0,
            target_x0 : target_x0 + source_x1 - source_x0,
        ] = mask[source_y0:source_y1, source_x0:source_x1]
    return result


def _scale_about_centroid(mask: np.ndarray, factor: float) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    center_x, center_y = float(xs.mean()), float(ys.mean())
    height, width = mask.shape
    source = Image.fromarray(mask.astype(np.uint8) * 255, mode="L")
    resized = source.resize(
        (max(1, round(width * factor)), max(1, round(height * factor))),
        Image.Resampling.NEAREST,
    )
    result = Image.new("L", (width, height), 0)
    result.paste(resized, (round(center_x * (1 - factor)), round(center_y * (1 - factor))))
    return np.asarray(result) >= 128


def _iou(left: np.ndarray, right: np.ndarray) -> float:
    union = np.logical_or(left, right).sum()
    return float(np.logical_and(left, right).sum() / union) if union else 0.0


def _overlay(base: Image.Image, mask: np.ndarray) -> Image.Image:
    rgba = base.convert("RGBA")
    layer = Image.new("RGBA", rgba.size, OVERLAY_COLOR)
    layer.putalpha(Image.fromarray(mask.astype(np.uint8) * OVERLAY_COLOR[3], mode="L"))
    return Image.alpha_composite(rgba, layer).convert("RGB")


def _wrong_masks(mask: np.ndarray, maximum_iou: float) -> list[tuple[str, np.ndarray, float]]:
    height, width = mask.shape
    dx, dy = max(8, round(width * 0.18)), max(8, round(height * 0.14))
    candidates = [
        ("shift_right_up", _shift(mask, dx, -dy)),
        ("shift_left_down", _shift(mask, -dx, dy)),
        ("shift_right_down", _shift(mask, dx, dy)),
        ("horizontal_mirror", np.fliplr(mask)),
        ("vertical_mirror", np.flipud(mask)),
        ("scale_60pct_about_centroid", _scale_about_centroid(mask, 0.60)),
        ("scale_45pct_about_centroid", _scale_about_centroid(mask, 0.45)),
    ]
    selected: list[tuple[str, np.ndarray, float]] = []
    seen = {hashlib.sha256(mask.tobytes()).hexdigest()}
    for name, candidate in candidates:
        if not candidate.any():
            continue
        digest = hashlib.sha256(candidate.tobytes()).hexdigest()
        overlap = _iou(mask, candidate)
        if digest in seen or overlap > maximum_iou:
            continue
        selected.append((name, candidate, overlap))
        seen.add(digest)
        if len(selected) == 3:
            return selected
    raise ValueError("Could not construct three distinct low-IoU overlay distractors")


def generate_lesion_overlay_set(
    *,
    repo_root: Path,
    overlay_set_id: str,
    frame_path: Path,
    mask_path: Path,
    output_dir: Path,
    seed_key: str,
    threshold: int = 128,
    maximum_wrong_iou: float = 0.85,
) -> tuple[dict[str, str], str, dict[str, str], dict[str, float]]:
    """Generate one correct overlay and one deterministic difficult distractor."""
    with Image.open(frame_path) as source:
        base = source.convert("RGB")
    mask = _load_binary_mask(mask_path, threshold)
    if mask.shape != (base.height, base.width):
        raise ValueError(f"Frame and mask dimensions differ: {frame_path} / {mask_path}")

    wrong = max(_wrong_masks(mask, maximum_wrong_iou), key=lambda item: item[2])
    variants: list[tuple[str, np.ndarray, float]] = [("correct", mask, 1.0), wrong]
    random.Random(_seed(seed_key)).shuffle(variants)
    output_dir.mkdir(parents=True, exist_ok=True)
    assets: dict[str, str] = {}
    variant_by_choice: dict[str, str] = {}
    iou_by_choice: dict[str, float] = {}
    correct_choice = ""
    for choice, (variant, variant_mask, overlap) in zip(("A", "B"), variants):
        output_path = output_dir / f"{choice}.png"
        if not output_path.is_file():
            _overlay(base, variant_mask).save(output_path, format="PNG", compress_level=3)
        assets[choice] = output_path.resolve().relative_to(repo_root.resolve()).as_posix()
        variant_by_choice[choice] = variant
        iou_by_choice[choice] = round(overlap, 6)
        if variant == "correct":
            correct_choice = choice
    if not correct_choice:
        raise ValueError(f"Overlay set {overlay_set_id} has no correct choice")
    return assets, correct_choice, variant_by_choice, iou_by_choice


def asset_row(
    *,
    overlay_set_id: str,
    video_id: str,
    frame: int,
    asset_type: str,
    reference_asset: str,
    source_evidence_ids: list[str],
    correct_choice: str,
    variant_by_choice: dict[str, str],
    iou_by_choice: dict[str, float],
) -> dict[str, Any]:
    return {
        "overlay_set_id": overlay_set_id,
        "video_id": video_id,
        "frame": frame,
        "asset_type": asset_type,
        "reference_asset": reference_asset,
        "source_evidence_ids": source_evidence_ids,
        "generator_version": "thyroid_lesion_overlay_v1",
        "correct_choice": correct_choice,
        "variant_by_choice": variant_by_choice,
        "mask_iou_with_gold_by_choice": iou_by_choice,
        "validation_status": "passed",
    }
